#![forbid(unsafe_code)]

//! Standalone zero-dependency proof-carrying receipt verifier CLI (`platonic-verify`). Research prototype, not independently audited.
//!
//! Usage:
//!   platonic-verify --help
//!   platonic-verify --self-test [--json]
//!   platonic-verify verify --weights <path.pcrw> --receipt <path.pcr> [--pubkey <hex64>] [--min-epoch <u64>] [--monotonic-epochs --state-file <state.json>] [--max-frame-bytes <usize>] [--json] [--repeat <N>]
//!   platonic-verify verify --keyring <keyring.json> --receipt <path.pcr> [--min-epoch <u64>] [--monotonic-epochs --state-file <state.json>] [--max-frame-bytes <usize>] [--json] [--repeat <N>]
//!   platonic-verify stream --weights <path.pcrw> [--pubkey <hex64>] [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]
//!   platonic-verify stream --keyring <keyring.json> [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]
//!
//! Exit codes of `--self-test` and one-shot `verify` (`stream` reports a code per frame in its verdict line; its own exit status is 0 at a clean end of input, even if every frame was rejected, and 1 when start-up fails (a bad flag, or a weights, keyring or state file that cannot be read or is invalid) or when the input ends inside a length header or a frame, or cannot be read). Without `--pubkey` or `--keyring` a signed receipt is checked only against the key it carries, so code 0 then shows a self-consistent receipt and not who produced it:
//!   0 (`EXIT_OK`)                : Commitments/signatures + exact `i128` + `u256`/`u512` replay verified
//!   1 (`EXIT_TAMPER_OR_CORRUPT`) : CLI usage/IO error, corrupt framing/varint, SHA-256/Ed25519/epoch/pubkey/keyring/state-file failure, or wrong weights
//!   2 (`EXIT_DECISION_MISMATCH`) : Valid framing & auth, but claimed decision/slot/code disagrees with replay
//!   3 (`EXIT_OVERFLOW`)          : Valid framing & auth, but `i128`/`u512` overflowed during exact replay. Any other code is a crash, e.g. 101 (Rust panic) when one-shot `verify` cannot write its verdict to stdout because stdout is a pipe or socket whose reader has gone away. With descriptor 1 closed outright nothing is written to stdout and the exit code is the normal one.

use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process;

use platonic_fastcert_rs::receipt::{
    hex_decode_32, hex_encode_32, run_self_test, verify_decoded_receipt_kernel,
    verify_decoded_receipt_v2_kernel, verify_receipt_any_timed, DecodedReceipt, DecodedReceiptV2,
    EpochRatchetStore, ReceiptVerifyError, ReceiptVerifyPolicy, StreamVerifyScratch,
    VerifiedKeyring, VerifiedReceiptSummary, VerifiedWeightsBundle, EXIT_OK,
    EXIT_TAMPER_OR_CORRUPT, MAX_STREAM_FRAME_BYTES, PCR2_MAGIC, PCR_MAGIC,
};

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn format_i128_slice_json(vals: &[i128]) -> String {
    let mut out = String::from("[");
    for (idx, v) in vals.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&v.to_string());
    }
    out.push(']');
    out
}

fn format_summary_json(s: &VerifiedReceiptSummary) -> String {
    let halted_json = match s.halted_slot {
        Some(idx) => idx.to_string(),
        None => "null".to_string(),
    };
    let mut slots_json = String::from("[");
    for (idx, name) in s.slot_decisions.iter().enumerate() {
        if idx > 0 {
            slots_json.push(',');
        }
        slots_json.push('"');
        slots_json.push_str(&json_escape(name));
        slots_json.push('"');
    }
    slots_json.push(']');

    let code_json = match &s.code {
        Some(c) => format_i128_slice_json(c),
        None => "null".to_string(),
    };
    let packet_json = match &s.packet {
        Some(rows) => {
            let mut p = String::from("[");
            for (idx, row) in rows.iter().enumerate() {
                if idx > 0 {
                    p.push(',');
                }
                p.push_str(&format_i128_slice_json(row));
            }
            p.push(']');
            p
        }
        None => "null".to_string(),
    };
    let pubkey_json = match &s.producer_pubkey_hex {
        Some(pk) => format!("\"{}\"", json_escape(pk)),
        None => "null".to_string(),
    };
    let spoke_json = match &s.spoke_id {
        Some(sid) => format!("\"{}\"", json_escape(sid)),
        None => "null".to_string(),
    };

    format!(
        "{{\"verified\":true,\"exit_code\":0,\"format_version\":{},\"mode\":\"{}\",\"decision\":\"{}\",\"halted_slot\":{},\"n_slots\":{},\"d2\":{},\"k\":{},\"epoch_id\":{},\"ed25519_verified\":{},\"spoke_id\":{},\"producer_pubkey\":{},\"slot_decisions\":{},\"code\":{},\"packet\":{},\"weights_sha256\":\"{}\",\"receipt_sha256\":\"{}\",\"verify_us\":{:.3},\"verify_kernel_us\":{:.3},\"verify_with_sha256_us\":{:.3}}}",
        s.format_version,
        json_escape(s.mode_str),
        json_escape(s.decision),
        halted_json,
        s.n_slots,
        s.d2,
        s.k,
        s.epoch_id,
        s.ed25519_verified,
        spoke_json,
        pubkey_json,
        slots_json,
        code_json,
        packet_json,
        json_escape(&s.weights_sha256_hex),
        json_escape(&s.receipt_sha256_hex),
        s.verify_kernel_us,
        s.verify_kernel_us,
        s.verify_with_sha256_us,
    )
}

fn emit_error(json_mode: bool, exit_code: i32, err_msg: &str) -> i32 {
    if json_mode {
        println!(
            "{{\"verified\":false,\"exit_code\":{},\"error\":\"{}\"}}",
            exit_code,
            json_escape(err_msg)
        );
    } else {
        eprintln!("[platonic-verify] FAIL (exit {}): {}", exit_code, err_msg);
    }
    exit_code
}

enum HeaderRead {
    Eof,
    Truncated,
    FrameLen(u32),
}

fn read_u32_frame_header<R: Read>(reader: &mut R) -> io::Result<HeaderRead> {
    let mut hdr = [0_u8; 4];
    let mut read_total = 0usize;
    while read_total < 4 {
        match reader.read(&mut hdr[read_total..]) {
            Ok(0) => {
                if read_total == 0 {
                    return Ok(HeaderRead::Eof);
                }
                return Ok(HeaderRead::Truncated);
            }
            Ok(n) => {
                read_total += n;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(HeaderRead::FrameLen(u32::from_le_bytes(hdr)))
}

fn read_receipt_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>, &'static str> {
    let file = fs::File::open(path).map_err(|_| "ERR_IO_READ_RECEIPT")?;
    let meta = file.metadata().map_err(|_| "ERR_IO_READ_RECEIPT")?;
    if meta.is_dir() {
        return Err("ERR_IO_READ_RECEIPT");
    }
    if meta.file_type().is_file() && meta.len() > (max_bytes as u64) {
        return Err("ERR_PCR2_FRAME_TOO_LARGE");
    }
    let init_cap = if meta.file_type().is_file() {
        (meta.len() as usize).min(max_bytes).min(65_536)
    } else {
        4096.min(max_bytes)
    };
    let mut buf = Vec::with_capacity(init_cap);
    let read_limit = (max_bytes as u64).saturating_add(1);
    file.take(read_limit)
        .read_to_end(&mut buf)
        .map_err(|_| "ERR_IO_READ_RECEIPT")?;
    if buf.len() > max_bytes {
        return Err("ERR_PCR2_FRAME_TOO_LARGE");
    }
    Ok(buf)
}

fn run_stream_daemon(
    verified_weights: &VerifiedWeightsBundle,
    initial_policy: &ReceiptVerifyPolicy,
    monotonic_epochs: bool,
    mut ratchet: Option<&mut EpochRatchetStore>,
    max_frame_bytes: usize,
    json_mode: bool,
) -> i32 {
    let mut policy = *initial_policy;
    let mut exhausted_u64_max = false;
    let weights_sha_hex = hex_encode_32(&verified_weights.file_sha256);
    let max_slots = verified_weights.op.n_heads().max(4);
    let mut scratch = StreamVerifyScratch::with_capacity_for(verified_weights, max_slots);
    scratch.max_frame_bytes = max_frame_bytes;
    let mut frame_buf: Vec<u8> = Vec::with_capacity(32_768);
    let mut line_buf = String::with_capacity(512);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::with_capacity(262_144, stdin.lock());
    let mut writer = BufWriter::with_capacity(262_144, stdout.lock());

    loop {
        match read_u32_frame_header(&mut reader) {
            Ok(HeaderRead::Eof) => {
                let _ = writer.flush();
                return EXIT_OK;
            }
            Ok(HeaderRead::Truncated) => {
                let _ = writeln!(
                    writer,
                    "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_TRUNCATED_LEN_HEADER\"}}",
                    EXIT_TAMPER_OR_CORRUPT
                );
                let _ = writer.flush();
                return EXIT_TAMPER_OR_CORRUPT;
            }
            Ok(HeaderRead::FrameLen(0)) => {
                if json_mode {
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_EMPTY_FRAME\"}}",
                        EXIT_TAMPER_OR_CORRUPT
                    );
                } else {
                    let _ = writeln!(writer, "FAIL exit=1 error=ERR_STREAM_EMPTY_FRAME");
                }
                let _ = writer.flush();
            }
            Ok(HeaderRead::FrameLen(raw_len)) if (raw_len as usize) > max_frame_bytes => {
                if json_mode {
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_FRAME_TOO_LARGE\"}}",
                        EXIT_TAMPER_OR_CORRUPT
                    );
                } else {
                    let _ = writeln!(writer, "FAIL exit=1 error=ERR_STREAM_FRAME_TOO_LARGE");
                }
                let _ = writer.flush();
            }
            Ok(HeaderRead::FrameLen(raw_len)) => {
                let frame_len = raw_len as usize;
                frame_buf.resize(frame_len, 0_u8);
                if let Err(err) = reader.read_exact(&mut frame_buf[..frame_len]) {
                    let code_str = if err.kind() == io::ErrorKind::UnexpectedEof {
                        "ERR_STREAM_TRUNCATED_FRAME"
                    } else {
                        "ERR_STREAM_IO_READ"
                    };
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"{}\"}}",
                        EXIT_TAMPER_OR_CORRUPT, code_str
                    );
                    let _ = writer.flush();
                    return EXIT_TAMPER_OR_CORRUPT;
                }

                let frame_slice = &frame_buf[..frame_len];
                let verify_res = if ratchet.is_none() && monotonic_epochs && exhausted_u64_max {
                    Err(ReceiptVerifyError::Corrupt("ERR_PCR2_STALE_EPOCH"))
                } else if ratchet.is_some()
                    && frame_slice.len() >= 8
                    && &frame_slice[0..8] == PCR_MAGIC
                {
                    Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSIGNED_DOWNGRADE"))
                } else if monotonic_epochs
                    && frame_slice.len() >= 8
                    && &frame_slice[0..8] == PCR_MAGIC
                {
                    Err(ReceiptVerifyError::Corrupt("ERR_PCR_STALE_EPOCH"))
                } else {
                    scratch
                        .verify_frame(verified_weights, frame_slice, &policy)
                        .and_then(|verdict| {
                            if let Some(store) = ratchet.as_deref_mut() {
                                let pk = verdict.producer_pubkey.ok_or(
                                    ReceiptVerifyError::Corrupt("ERR_PCR2_MISSING_SIGNATURE"),
                                )?;
                                store.advance_and_commit_atomic(&pk, verdict.epoch_id)?;
                            }
                            Ok(verdict)
                        })
                };

                match verify_res {
                    Ok(verdict) => {
                        if ratchet.is_none() && monotonic_epochs {
                            if verdict.epoch_id == u64::MAX {
                                exhausted_u64_max = true;
                            } else if verdict.epoch_id + 1 > policy.min_epoch {
                                policy.min_epoch = verdict.epoch_id + 1;
                            }
                        }
                        if json_mode {
                            scratch.format_verdict_json_into(
                                &verdict,
                                &weights_sha_hex,
                                &mut line_buf,
                            );
                            let _ = writer.write_all(line_buf.as_bytes());
                            let _ = writer.write_all(b"\n");
                        } else {
                            let _ = writeln!(
                                writer,
                                "OK mode={} decision={} epoch_id={} verify_us={:.3}",
                                verdict.mode_str,
                                verdict.decision,
                                verdict.epoch_id,
                                verdict.verify_us
                            );
                        }
                        if reader.buffer().is_empty() {
                            let _ = writer.flush();
                        }
                    }
                    Err(v_err) => {
                        if json_mode {
                            let _ = writeln!(
                                writer,
                                "{{\"verified\":false,\"exit_code\":{},\"error\":\"{}\"}}",
                                v_err.exit_code(),
                                json_escape(v_err.code_str())
                            );
                        } else {
                            let _ = writeln!(
                                writer,
                                "FAIL exit={} error={}",
                                v_err.exit_code(),
                                v_err.code_str()
                            );
                        }
                        let _ = writer.flush();
                    }
                }
            }
            Err(_) => {
                let _ = writeln!(
                    writer,
                    "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_IO_READ\"}}",
                    EXIT_TAMPER_OR_CORRUPT
                );
                let _ = writer.flush();
                return EXIT_TAMPER_OR_CORRUPT;
            }
        }
    }
}

fn run_keyring_stream_daemon(
    keyring: &mut VerifiedKeyring,
    mut ratchet: Option<&mut EpochRatchetStore>,
    max_frame_bytes: usize,
    json_mode: bool,
) -> i32 {
    let mut scratch = StreamVerifyScratch::with_capacity_for_keyring(keyring, 4);
    scratch.max_frame_bytes = max_frame_bytes;
    let mut frame_buf: Vec<u8> = Vec::with_capacity(32_768);
    let mut line_buf = String::with_capacity(640);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::with_capacity(262_144, stdin.lock());
    let mut writer = BufWriter::with_capacity(262_144, stdout.lock());

    loop {
        match read_u32_frame_header(&mut reader) {
            Ok(HeaderRead::Eof) => {
                let _ = writer.flush();
                return EXIT_OK;
            }
            Ok(HeaderRead::Truncated) => {
                let _ = writeln!(
                    writer,
                    "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_TRUNCATED_LEN_HEADER\"}}",
                    EXIT_TAMPER_OR_CORRUPT
                );
                let _ = writer.flush();
                return EXIT_TAMPER_OR_CORRUPT;
            }
            Ok(HeaderRead::FrameLen(0)) => {
                if json_mode {
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_EMPTY_FRAME\"}}",
                        EXIT_TAMPER_OR_CORRUPT
                    );
                } else {
                    let _ = writeln!(writer, "FAIL exit=1 error=ERR_STREAM_EMPTY_FRAME");
                }
                let _ = writer.flush();
            }
            Ok(HeaderRead::FrameLen(raw_len)) if (raw_len as usize) > max_frame_bytes => {
                if json_mode {
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_FRAME_TOO_LARGE\"}}",
                        EXIT_TAMPER_OR_CORRUPT
                    );
                } else {
                    let _ = writeln!(writer, "FAIL exit=1 error=ERR_STREAM_FRAME_TOO_LARGE");
                }
                let _ = writer.flush();
            }
            Ok(HeaderRead::FrameLen(raw_len)) => {
                let frame_len = raw_len as usize;
                frame_buf.resize(frame_len, 0_u8);
                if let Err(err) = reader.read_exact(&mut frame_buf[..frame_len]) {
                    let code_str = if err.kind() == io::ErrorKind::UnexpectedEof {
                        "ERR_STREAM_TRUNCATED_FRAME"
                    } else {
                        "ERR_STREAM_IO_READ"
                    };
                    let _ = writeln!(
                        writer,
                        "{{\"verified\":false,\"exit_code\":{},\"error\":\"{}\"}}",
                        EXIT_TAMPER_OR_CORRUPT, code_str
                    );
                    let _ = writer.flush();
                    return EXIT_TAMPER_OR_CORRUPT;
                }

                match scratch.verify_frame_keyring_with_ratchet(
                    keyring,
                    ratchet.as_deref_mut(),
                    &frame_buf[..frame_len],
                ) {
                    Ok(verdict) => {
                        if json_mode {
                            scratch.format_keyring_verdict_json_into(
                                keyring,
                                &verdict,
                                &mut line_buf,
                            );
                            let _ = writer.write_all(line_buf.as_bytes());
                            let _ = writer.write_all(b"\n");
                        } else {
                            let spoke_name = verdict
                                .spoke_idx
                                .map(|(pi, _)| keyring.producers[pi].spoke_id.as_str())
                                .unwrap_or("unknown");
                            let _ = writeln!(
                                writer,
                                "OK spoke={} mode={} decision={} epoch_id={} verify_us={:.3}",
                                spoke_name,
                                verdict.mode_str,
                                verdict.decision,
                                verdict.epoch_id,
                                verdict.verify_us
                            );
                        }
                        if reader.buffer().is_empty() {
                            let _ = writer.flush();
                        }
                    }
                    Err(v_err) => {
                        if json_mode {
                            let _ = writeln!(
                                writer,
                                "{{\"verified\":false,\"exit_code\":{},\"error\":\"{}\"}}",
                                v_err.exit_code(),
                                json_escape(v_err.code_str())
                            );
                        } else {
                            let _ = writeln!(
                                writer,
                                "FAIL exit={} error={}",
                                v_err.exit_code(),
                                v_err.code_str()
                            );
                        }
                        let _ = writer.flush();
                    }
                }
            }
            Err(_) => {
                let _ = writeln!(
                    writer,
                    "{{\"verified\":false,\"exit_code\":{},\"error\":\"ERR_STREAM_IO_READ\"}}",
                    EXIT_TAMPER_OR_CORRUPT
                );
                let _ = writer.flush();
                return EXIT_TAMPER_OR_CORRUPT;
            }
        }
    }
}

fn run_cli() -> i32 {
    let args: Vec<String> = env::args().skip(1).collect();
    let json_mode = args.iter().any(|a| a == "--json");

    if args.is_empty() {
        return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_ARGS");
    }

    // Help and self-test exit with 0 and verify nothing, so they count only where no option value can
    // stand: help as the first word or right after the command, the self-test on its own or with `--json`.
    // Anywhere else the same word may be a file name that the sender of a receipt has chosen.
    let after_command = match args[0].as_str() {
        "verify" | "stream" => args.get(1),
        _ => args.first(),
    };
    if matches!(after_command.map(String::as_str), Some("--help" | "-h")) {
        println!(
            "Usage:\n  platonic-verify --self-test [--json]\n  platonic-verify verify --weights <path.pcrw> --receipt <path.pcr> [--pubkey <hex64>] [--min-epoch <u64>] [--monotonic-epochs --state-file <state.json>] [--max-frame-bytes <usize>] [--json] [--repeat <N>]\n  platonic-verify verify --keyring <keyring.json> --receipt <path.pcr> [--min-epoch <u64>] [--monotonic-epochs --state-file <state.json>] [--max-frame-bytes <usize>] [--json] [--repeat <N>]\n  platonic-verify stream --weights <path.pcrw> [--pubkey <hex64>] [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]\n  platonic-verify stream --keyring <keyring.json> [--min-epoch <u64>] [--monotonic-epochs] [--state-file <state.json>] [--max-frame-bytes <usize>] [--json]"
        );
        return EXIT_OK;
    }

    if args.iter().any(|a| a == "--self-test")
        && args.iter().all(|a| a == "--self-test" || a == "--json")
    {
        match run_self_test() {
            Ok(checks) => {
                if json_mode {
                    println!(
                        "{{\"self_test\":true,\"checks\":{},\"exit_code\":0}}",
                        checks
                    );
                } else {
                    println!(
                        "[platonic-verify] OK: self-test passed ({} deterministic checks)",
                        checks
                    );
                }
                return EXIT_OK;
            }
            Err(msg) => {
                if json_mode {
                    println!(
                        "{{\"self_test\":false,\"exit_code\":1,\"error\":\"{}\"}}",
                        json_escape(&msg)
                    );
                } else {
                    eprintln!("[platonic-verify] SELF-TEST FAILED: {}", msg);
                }
                return EXIT_TAMPER_OR_CORRUPT;
            }
        }
    }

    let mut is_stream = false;
    let mut weights_path: Option<String> = None;
    let mut keyring_path: Option<String> = None;
    let mut receipt_path: Option<String> = None;
    let mut pubkey_hex: Option<String> = None;
    let mut state_file_path: Option<String> = None;
    let mut min_epoch: u64 = 0;
    let mut monotonic_epochs = false;
    let mut max_frame_bytes: usize = MAX_STREAM_FRAME_BYTES;
    let mut repeat: usize = 1;

    let mut idx = 0usize;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "verify" && idx == 0 {
            idx += 1;
        } else if arg == "stream" && idx == 0 {
            is_stream = true;
            idx += 1;
        } else if arg == "--json" {
            idx += 1;
        } else if arg == "--monotonic-epochs" {
            monotonic_epochs = true;
            idx += 1;
        } else if arg == "--weights" {
            if idx + 1 >= args.len() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_WEIGHTS_PATH",
                );
            }
            weights_path = Some(args[idx + 1].clone());
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--weights=") {
            weights_path = Some(val.to_string());
            idx += 1;
        } else if arg == "--keyring" {
            if idx + 1 >= args.len() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_KEYRING_PATH",
                );
            }
            keyring_path = Some(args[idx + 1].clone());
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--keyring=") {
            keyring_path = Some(val.to_string());
            idx += 1;
        } else if arg == "--receipt" {
            if idx + 1 >= args.len() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_RECEIPT_PATH",
                );
            }
            receipt_path = Some(args[idx + 1].clone());
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--receipt=") {
            receipt_path = Some(val.to_string());
            idx += 1;
        } else if arg == "--pubkey" {
            if idx + 1 >= args.len() {
                return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_PUBKEY");
            }
            pubkey_hex = Some(args[idx + 1].clone());
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--pubkey=") {
            pubkey_hex = Some(val.to_string());
            idx += 1;
        } else if arg == "--state-file" {
            if idx + 1 >= args.len() || args[idx + 1].is_empty() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_STATE_FILE",
                );
            }
            state_file_path = Some(args[idx + 1].clone());
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--state-file=") {
            if val.is_empty() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_STATE_FILE",
                );
            }
            state_file_path = Some(val.to_string());
            idx += 1;
        } else if arg == "--min-epoch" {
            if idx + 1 >= args.len() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_MISSING_MIN_EPOCH",
                );
            }
            min_epoch = match args[idx + 1].parse::<u64>() {
                Ok(n) => n,
                Err(_) => {
                    return emit_error(
                        json_mode,
                        EXIT_TAMPER_OR_CORRUPT,
                        "ERR_CLI_INVALID_MIN_EPOCH",
                    )
                }
            };
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--min-epoch=") {
            min_epoch = match val.parse::<u64>() {
                Ok(n) => n,
                Err(_) => {
                    return emit_error(
                        json_mode,
                        EXIT_TAMPER_OR_CORRUPT,
                        "ERR_CLI_INVALID_MIN_EPOCH",
                    )
                }
            };
            idx += 1;
        } else if arg == "--max-frame-bytes" {
            if idx + 1 >= args.len() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_INVALID_MAX_FRAME_BYTES",
                );
            }
            max_frame_bytes = match args[idx + 1].parse::<usize>() {
                Ok(n) if n > 0 && n <= MAX_STREAM_FRAME_BYTES => n,
                _ => {
                    return emit_error(
                        json_mode,
                        EXIT_TAMPER_OR_CORRUPT,
                        "ERR_CLI_INVALID_MAX_FRAME_BYTES",
                    )
                }
            };
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--max-frame-bytes=") {
            max_frame_bytes = match val.parse::<usize>() {
                Ok(n) if n > 0 && n <= MAX_STREAM_FRAME_BYTES => n,
                _ => {
                    return emit_error(
                        json_mode,
                        EXIT_TAMPER_OR_CORRUPT,
                        "ERR_CLI_INVALID_MAX_FRAME_BYTES",
                    )
                }
            };
            idx += 1;
        } else if arg == "--repeat" {
            if idx + 1 >= args.len() {
                return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_REPEAT");
            }
            repeat = match args[idx + 1].parse::<usize>() {
                Ok(n) if n >= 1 => n,
                _ => {
                    return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_INVALID_REPEAT")
                }
            };
            idx += 2;
        } else if let Some(val) = arg.strip_prefix("--repeat=") {
            repeat = match val.parse::<usize>() {
                Ok(n) if n >= 1 => n,
                _ => {
                    return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_INVALID_REPEAT")
                }
            };
            idx += 1;
        } else {
            return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_UNKNOWN_ARG");
        }
    }

    if let Some(ref kr_p) = keyring_path {
        if kr_p.is_empty() {
            return emit_error(
                json_mode,
                EXIT_TAMPER_OR_CORRUPT,
                "ERR_CLI_MISSING_KEYRING_PATH",
            );
        }
        if weights_path.is_some() || pubkey_hex.is_some() {
            return emit_error(
                json_mode,
                EXIT_TAMPER_OR_CORRUPT,
                "ERR_CLI_KEYRING_CONFLICTS_WITH_SINGLE_WEIGHTS",
            );
        }
        let mut keyring =
            match VerifiedKeyring::from_json_file(Path::new(kr_p), min_epoch, monotonic_epochs) {
                Ok(kr) => kr,
                Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
            };

        if !is_stream && (monotonic_epochs || keyring.monotonic_epochs) && state_file_path.is_none()
        {
            return emit_error(
                json_mode,
                EXIT_TAMPER_OR_CORRUPT,
                "ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE",
            );
        }

        let mut ratchet_opt = match state_file_path {
            Some(ref sf) => match EpochRatchetStore::load_locked(Path::new(sf)) {
                Ok(store) => Some(store),
                Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
            },
            None => None,
        };

        if is_stream {
            if receipt_path.is_some() {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_CLI_UNEXPECTED_RECEIPT_IN_STREAM",
                );
            }
            let _ = json_mode;
            return run_keyring_stream_daemon(
                &mut keyring,
                ratchet_opt.as_mut(),
                max_frame_bytes,
                true,
            );
        }

        let r_path = match receipt_path {
            Some(p) if !p.is_empty() => p,
            _ => return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_RECEIPT"),
        };
        let r_bytes = match read_receipt_bounded(Path::new(&r_path), max_frame_bytes) {
            Ok(b) => b,
            Err(code_str) => {
                return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, code_str)
            }
        };

        let mut summary = match keyring.verify_receipt_stateless(&r_bytes) {
            Ok(s) => s,
            Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
        };

        if let Some(ref mut store) = ratchet_opt {
            let Some(pk) = summary.producer_pubkey else {
                return emit_error(
                    json_mode,
                    EXIT_TAMPER_OR_CORRUPT,
                    "ERR_PCR2_MISSING_SIGNATURE",
                );
            };
            if let Err(err) = store.check_epoch(&pk, summary.epoch_id) {
                return emit_error(json_mode, err.exit_code(), err.code_str());
            }
        }

        if repeat > 1 {
            let mut kernel_samples = Vec::with_capacity(repeat);
            let mut full_samples = Vec::with_capacity(repeat);
            for _ in 0..repeat {
                let s = match keyring.verify_receipt_stateless(&r_bytes) {
                    Ok(v) => v,
                    Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
                };
                kernel_samples.push(s.verify_kernel_us);
                full_samples.push(s.verify_with_sha256_us);
            }
            kernel_samples.sort_by(|a, b| a.total_cmp(b));
            full_samples.sort_by(|a, b| a.total_cmp(b));
            summary.verify_kernel_us = kernel_samples[repeat / 2];
            summary.verify_with_sha256_us = full_samples[repeat / 2];
        }

        if let Some(ref mut store) = ratchet_opt {
            if let Some(pk) = summary.producer_pubkey {
                if let Err(err) = store.advance_and_commit_atomic(&pk, summary.epoch_id) {
                    return emit_error(json_mode, err.exit_code(), err.code_str());
                }
            }
        }

        if json_mode {
            println!("{}", format_summary_json(&summary));
        } else {
            println!(
                "[platonic-verify] OK: spoke={} format=v{} mode={} decision={} epoch_id={} verify_kernel_us={:.3} verify_with_sha256_us={:.3}",
                summary.spoke_id.as_deref().unwrap_or("unknown"),
                summary.format_version,
                summary.mode_str,
                summary.decision,
                summary.epoch_id,
                summary.verify_kernel_us,
                summary.verify_with_sha256_us,
            );
        }
        return EXIT_OK;
    }

    if (state_file_path.is_some() || monotonic_epochs) && pubkey_hex.is_none() {
        return emit_error(
            json_mode,
            EXIT_TAMPER_OR_CORRUPT,
            "ERR_CLI_RATCHET_REQUIRES_PINNED_KEY",
        );
    }
    if !is_stream && monotonic_epochs && state_file_path.is_none() {
        return emit_error(
            json_mode,
            EXIT_TAMPER_OR_CORRUPT,
            "ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE",
        );
    }

    let required_pubkey = match pubkey_hex {
        None => None,
        Some(ref hex_s) => match hex_decode_32(hex_s) {
            Ok(pk) => Some(pk),
            Err(err) => return emit_error(json_mode, err.exit_code(), "ERR_CLI_INVALID_PUBKEY"),
        },
    };
    let policy = ReceiptVerifyPolicy {
        required_pubkey,
        min_epoch,
    };

    let w_path = match weights_path {
        Some(p) if !p.is_empty() => p,
        _ => return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_WEIGHTS"),
    };
    let w_bytes = match fs::read(&w_path) {
        Ok(b) => b,
        Err(_) => return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_IO_READ_WEIGHTS"),
    };
    let verified_weights = match VerifiedWeightsBundle::from_bytes(&w_bytes) {
        Ok(w) => w,
        Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
    };

    let mut ratchet_opt = match state_file_path {
        Some(ref sf) => match EpochRatchetStore::load_locked(Path::new(sf)) {
            Ok(store) => Some(store),
            Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
        },
        None => None,
    };

    if is_stream {
        if receipt_path.is_some() {
            return emit_error(
                json_mode,
                EXIT_TAMPER_OR_CORRUPT,
                "ERR_CLI_UNEXPECTED_RECEIPT_IN_STREAM",
            );
        }
        let _ = json_mode;
        return run_stream_daemon(
            &verified_weights,
            &policy,
            monotonic_epochs,
            ratchet_opt.as_mut(),
            max_frame_bytes,
            true,
        );
    }

    let r_path = match receipt_path {
        Some(p) if !p.is_empty() => p,
        _ => return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, "ERR_CLI_MISSING_RECEIPT"),
    };
    let r_bytes = match read_receipt_bounded(Path::new(&r_path), max_frame_bytes) {
        Ok(b) => b,
        Err(code_str) => return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, code_str),
    };

    let mut summary = match verify_receipt_any_timed(&verified_weights, &r_bytes, &policy) {
        Ok(s) => s,
        Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
    };

    if let Some(ref mut store) = ratchet_opt {
        let Some(pk) = summary.producer_pubkey else {
            let code_str = if summary.format_version == 1 {
                "ERR_PCR_UNSIGNED_DOWNGRADE"
            } else {
                "ERR_PCR2_MISSING_SIGNATURE"
            };
            return emit_error(json_mode, EXIT_TAMPER_OR_CORRUPT, code_str);
        };
        if let Err(err) = store.check_epoch(&pk, summary.epoch_id) {
            return emit_error(json_mode, err.exit_code(), err.code_str());
        }
    }

    if repeat > 1 {
        let mut kernel_samples = Vec::with_capacity(repeat);
        let mut full_samples = Vec::with_capacity(repeat);
        if r_bytes.len() >= 8 && &r_bytes[0..8] == PCR2_MAGIC {
            let decoded = match DecodedReceiptV2::from_bytes_verified_with_weights(
                &r_bytes,
                &policy,
                Some(&verified_weights),
            ) {
                Ok(d) => d,
                Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
            };
            for _ in 0..repeat {
                let ks = match verify_decoded_receipt_v2_kernel(&verified_weights, &decoded) {
                    Ok(s) => s,
                    Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
                };
                kernel_samples.push(ks.verify_kernel_us);
                let fs_res = match verify_receipt_any_timed(&verified_weights, &r_bytes, &policy) {
                    Ok(s) => s,
                    Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
                };
                full_samples.push(fs_res.verify_with_sha256_us);
            }
        } else {
            let decoded = match DecodedReceipt::from_bytes_verified_sha(&r_bytes) {
                Ok(d) => d,
                Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
            };
            for _ in 0..repeat {
                let ks = match verify_decoded_receipt_kernel(&verified_weights, &decoded) {
                    Ok(s) => s,
                    Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
                };
                kernel_samples.push(ks.verify_kernel_us);
                let fs_res = match verify_receipt_any_timed(&verified_weights, &r_bytes, &policy) {
                    Ok(s) => s,
                    Err(err) => return emit_error(json_mode, err.exit_code(), err.code_str()),
                };
                full_samples.push(fs_res.verify_with_sha256_us);
            }
        }
        kernel_samples.sort_by(|a, b| a.total_cmp(b));
        full_samples.sort_by(|a, b| a.total_cmp(b));
        summary.verify_kernel_us = kernel_samples[repeat / 2];
        summary.verify_with_sha256_us = full_samples[repeat / 2];
    }

    if let Some(ref mut store) = ratchet_opt {
        if let Some(pk) = summary.producer_pubkey {
            if let Err(err) = store.advance_and_commit_atomic(&pk, summary.epoch_id) {
                return emit_error(json_mode, err.exit_code(), err.code_str());
            }
        }
    }

    if json_mode {
        println!("{}", format_summary_json(&summary));
    } else {
        println!(
            "[platonic-verify] OK: format=v{} mode={} decision={} epoch_id={} verify_kernel_us={:.3} verify_with_sha256_us={:.3}",
            summary.format_version,
            summary.mode_str,
            summary.decision,
            summary.epoch_id,
            summary.verify_kernel_us,
            summary.verify_with_sha256_us,
        );
    }
    EXIT_OK
}

fn main() {
    process::exit(run_cli());
}
