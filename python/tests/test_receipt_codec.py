#!/usr/bin/env python3
"""Unit, cryptographic, wire-framing, and adversarial CLI exit-code tests for `.pcrw`/`.pcr` (`platonic.receipt_codec`)."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys

import pytest

from platonic import dual_shift_cert
from platonic.fast_cert import fast_sha256
from platonic.receipt_codec import (
    EXIT_DECISION_MISMATCH,
    EXIT_OK,
    EXIT_OVERFLOW,
    EXIT_TAMPER_OR_CORRUPT,
    MULTI_OVERALL_HALTED_SLOT,
    NO_HALTED_SLOT,
    PCR_MODE_MULTISLOT,
    PCR_MODE_SINGLE_SLOT,
    SLOT_DECISION_ABSTAIN_MARGIN,
    SLOT_DECISION_PASS_QUANTIZED,
    decode_receipt_pcr,
    decode_weights_pcrw,
    encode_receipt_pcr,
    encode_receipt_pcr_raw,
    encode_weights_pcrw,
    ensure_platonic_verify_cli,
    mint_multislot_receipt_pcr,
    mint_single_slot_receipt_pcr,
    verify_receipt_cli,
    verify_receipt_python,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CRATE_DIR = REPO_ROOT / "runtime" / "platonic_fastcert_rs"
RECEIPT_CODEC_PY = REPO_ROOT / "python" / "platonic" / "receipt_codec.py"


@contextmanager
def _at_most(seconds: int) -> Iterator[None]:
    """End a call that would wait for ever, for example because the program no longer refuses a frame size."""

    def stop(*_: object) -> None:
        raise TimeoutError(f"no answer within {seconds} s")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


# The strict wall-clock bound below is asserted only when PLATONIC_STRICT_TIMING is set to something other
# than "0": it depends on machine speed and on load. The default run asserts a guard ten times looser.
STRICT_TIMING = os.environ.get("PLATONIC_STRICT_TIMING", "0") not in ("", "0")
# Strict bound (microseconds) on the median kernel time of `platonic-verify verify --repeat 25` for the
# `d2=2560, k=16` fixture.
KERNEL_US_STRICT_BOUND = 25.0
# Ten times the strict bound. Per-call work that belongs outside the kernel (for example hashing the
# `.pcrw` file again on every repeat) costs more than this for the fixture below; a slowdown that stays
# under it is caught only with PLATONIC_STRICT_TIMING.
KERNEL_US_REGRESSION_GUARD = 10.0 * KERNEL_US_STRICT_BOUND
# Largest accepted ratio of the kernel time to the time of the full verification it is part of, both taken
# from the same `--repeat 25` run. The full verification also decodes the 20841-byte receipt and hashes all
# of it but the 32-byte digest at its end (20809 bytes), so the ratio does not depend on machine speed in
# the way the two bounds above do. Measured for the fixture below on one Apple Silicon machine: 0.06 to 0.11
# over 120 samples, median 0.10; with a second hash of 20809 bytes planted in the kernel, a median of 0.51.
# Not measured on other hardware.
KERNEL_SHARE_BOUND = 0.3


def test_safe_core_forbid_unsafe_and_zero_dependencies() -> None:
    """Verify `#![forbid(unsafe_code)]` on line 1 of four Rust files (all but `lib.rs`), empty `[dependencies]`, and stdlib-only imports in `receipt_codec.py`."""
    for rel in ("src/arith.rs", "src/ed25519.rs", "src/receipt.rs", "src/bin/platonic_verify.rs"):
        rs_path = CRATE_DIR / rel
        first_line = rs_path.read_text(encoding="utf-8").splitlines()[0].strip()
        assert first_line == "#![forbid(unsafe_code)]", f"{rel} line 1 was {first_line!r}"

    cargo_toml = (CRATE_DIR / "Cargo.toml").read_text(encoding="utf-8")
    in_deps = False
    dep_lines: list[str] = []
    for raw_line in cargo_toml.splitlines():
        line = raw_line.strip()
        if line.startswith("["):
            in_deps = line == "[dependencies]"
            continue
        if in_deps and line and not line.startswith("#"):
            dep_lines.append(line)
    assert dep_lines == [], f"Cargo.toml [dependencies] must be empty, found {dep_lines}"

    src_py = RECEIPT_CODEC_PY.read_text(encoding="utf-8")
    tree = ast.parse(src_py, filename=str(RECEIPT_CODEC_PY))
    stdlib_names = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top != "numpy" and top in stdlib_names
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top = node.module.split(".")[0]
            assert top != "numpy" and top in stdlib_names


def test_fips_180_4_sha256_nist_and_block_boundaries() -> None:
    """Verify Rust `platonic_sha256` matches `hashlib.sha256` across NIST vectors and padding boundaries."""
    nist_cases = [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (b"a" * 1_000_000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
    ]
    for msg, expected_hex in nist_cases:
        got = fast_sha256(msg).hex()
        assert got == expected_hex == hashlib.sha256(msg).hexdigest()

    rng = random.Random(2026111409)
    boundary_lens = [
        0,
        1,
        2,
        54,
        55,
        56,
        57,
        62,
        63,
        64,
        65,
        118,
        119,
        120,
        121,
        127,
        128,
        129,
        256,
        1024,
        4097,
    ]
    for n in boundary_lens:
        payload = rng.randbytes(n)
        assert fast_sha256(payload) == hashlib.sha256(payload).digest()

    with pytest.raises(ValueError, match="ERR_INVALID_BYTES"):
        fast_sha256("not-bytes")  # type: ignore[arg-type]


def test_platonic_verify_cli_self_test() -> None:
    """Verify `runtime/build/platonic-verify --self-test --json` exits 0 with >= 14 deterministic checks."""
    cli_bin = ensure_platonic_verify_cli()
    assert cli_bin.is_file() and not cli_bin.is_symlink()
    proc = subprocess.run(
        [str(cli_bin), "--self-test", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_OK, proc.stderr
    parsed = json.loads(proc.stdout.strip())
    assert parsed["self_test"] is True
    assert parsed["exit_code"] == EXIT_OK
    assert parsed["checks"] >= 14


def test_pcrw_and_pcr_four_regime_and_multislot_roundtrip() -> None:
    """Verify `.pcrw` and `.pcr` round-trip across all 4 regimes (`d2=2560, k=16`) and `L_lat=4` multi-slot packets.

    The kernel time reported by the CLI must be positive, must not exceed `KERNEL_SHARE_BOUND` times the
    time of the full verification it is part of, and must stay below `KERNEL_US_REGRESSION_GUARD`. The
    strict bound `KERNEL_US_STRICT_BOUND` is asserted only with `PLATONIC_STRICT_TIMING=1`.
    """
    d2 = 2560
    k = 16
    r = 4
    r_span = 4
    scale = 1000
    s_mah = 100
    s_span = 10
    q_step = 50

    Q = [[(scale if i == j else 0) for j in range(k)] for i in range(d2)]
    W = [[(s_mah if i == j else 0) for j in range(k)] for i in range(r)]
    W_span = [[(10 if i == j else 0) for j in range(k)] for i in range(r_span)]
    mu_span = [200_000 if j == 0 else 0 for j in range(k)]
    h = [10 if j == 0 else (2 if j == 1 else 0) for j in range(k)]
    g = [10, 2, 0, 0]
    tau = 100_000
    eps_mah_sq = 1_000
    eps_iso_sq = 1_000
    eps_null_sq = (scale**4) * 500
    eps_span_sq = (10 * s_span * scale * 40) ** 2  # allows |z2[0] - 20| <= 40

    pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        h=h,
        g=g,
        tau=tau,
        s=scale,
        s_mah=s_mah,
        s_span=s_span,
        q=q_step,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    w_dec = decode_weights_pcrw(pcrw)
    assert w_dec["d2"] == d2 and w_dec["k"] == k and w_dec["n_heads"] == 1

    z_pass = [20 if i == 0 else 0 for i in range(d2)]
    z_abstain = [5 if i == 0 else 0 for i in range(d2)]
    z_span_shift = [90 if i == 0 else 0 for i in range(d2)]
    z_null_anom = [90 if i == 0 else (30 if i == k + 2 else 0) for i in range(d2)]

    for z_vec, expected_dec in [
        (z_pass, "PassQuantized"),
        (z_abstain, "AbstainMargin"),
        (z_span_shift, "RejectInSpanShift"),
        (z_null_anom, "RejectNullAnomaly"),
    ]:
        ref_dec, ref_code = dual_shift_cert.evaluate_dual_firewall(
            Q,
            W,
            W_span,
            mu_span,
            h,
            g,
            scale,
            s_mah,
            s_span,
            q_step,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z_vec,
        )
        assert ref_dec == expected_dec

        pcr = mint_single_slot_receipt_pcr(pcrw, z_vec)
        assert pcr == encode_receipt_pcr(pcrw, z2=z_vec)
        py_res = verify_receipt_python(pcrw, pcr)
        cli_res = verify_receipt_cli(pcrw, pcr, repeat=25)

        assert py_res["verified"] is True and py_res["exit_code"] == EXIT_OK
        assert cli_res["verified"] is True and cli_res["exit_code"] == EXIT_OK
        assert py_res["decision"] == cli_res["decision"] == expected_dec
        assert py_res["code"] == cli_res["code"] == ref_code
        kernel_us = cli_res["verify_kernel_us"]
        full_us = cli_res["verify_with_sha256_us"]
        assert 0.0 < kernel_us <= KERNEL_SHARE_BOUND * full_us, (
            f"{expected_dec}: verify_kernel_us={kernel_us} is more than {KERNEL_SHARE_BOUND} times "
            f"verify_with_sha256_us={full_us}"
        )
        assert kernel_us < KERNEL_US_REGRESSION_GUARD, (
            f"{expected_dec}: verify_kernel_us={kernel_us} is not below the regression guard "
            f"{KERNEL_US_REGRESSION_GUARD} (ten times the strict bound)"
        )
        if STRICT_TIMING:
            assert kernel_us < KERNEL_US_STRICT_BOUND, (
                f"{expected_dec}: verify_kernel_us={kernel_us} exceeds the strict bound "
                f"{KERNEL_US_STRICT_BOUND} (PLATONIC_STRICT_TIMING is set)"
            )

    # Multi-slot L_lat = 4 (PassPacket + HaltedSlot at slot 2)
    multi_pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        H_slots=[h[:] for _ in range(4)],
        G_slots=[g[:] for _ in range(4)],
        tau_slots=[tau] * 4,
        s=scale,
        s_mah=s_mah,
        s_span=s_span,
        q=q_step,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    slots_ok = [z_pass[:] for _ in range(4)]
    pcr_multi_ok = mint_multislot_receipt_pcr(multi_pcrw, slots_ok)
    py_multi_ok = verify_receipt_python(multi_pcrw, pcr_multi_ok)
    cli_multi_ok = verify_receipt_cli(multi_pcrw, pcr_multi_ok)
    assert py_multi_ok["verified"] is True and cli_multi_ok["verified"] is True
    assert py_multi_ok["decision"] == cli_multi_ok["decision"] == "PassPacket"
    assert py_multi_ok["halted_slot"] is None and cli_multi_ok["halted_slot"] is None
    assert len(cli_multi_ok["packet"]) == 4

    slots_halt = [z_pass[:], z_pass[:], z_span_shift[:], z_pass[:]]
    pcr_multi_halt = mint_multislot_receipt_pcr(multi_pcrw, slots_halt)
    py_multi_halt = verify_receipt_python(multi_pcrw, pcr_multi_halt)
    cli_multi_halt = verify_receipt_cli(multi_pcrw, pcr_multi_halt)
    assert py_multi_halt["verified"] is True and cli_multi_halt["verified"] is True
    assert py_multi_halt["decision"] == cli_multi_halt["decision"] == "HaltedSlot"
    assert py_multi_halt["halted_slot"] == cli_multi_halt["halted_slot"] == 2
    assert cli_multi_halt["slot_decisions"] == [
        "PassQuantized",
        "PassQuantized",
        "RejectInSpanShift",
        "UnevaluatedAfterHalt",
    ]


def test_adversarial_tamper_wrong_weights_forged_decision_and_overflow_exit_codes(
    tmp_path: Path,
) -> None:
    """Verify fail-closed exit codes 1 (tamper/corrupt/wrong-weights), 2 (decision/code mismatch), and 3 (overflow)."""
    d2 = 16
    k = 2
    Q = [[1 if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[10, 0], [0, 10]]
    W_span = [[1, 0], [0, 1]]
    mu_span = [200, 100]
    h = [1, 0]
    g = [1, 0]

    pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        h=h,
        g=g,
        tau=14,
        s=1,
        s_mah=10,
        s_span=10,
        q=2,
        eps_mah_sq=16,
        eps_iso_sq=16,
        eps_null_sq=5,
        eps_span_sq=10_000,
    )
    w_dec = decode_weights_pcrw(pcrw)
    z_clean = [20, 10, 1, -1] + [0] * (d2 - 4)
    clean_pcr = mint_single_slot_receipt_pcr(pcrw, z_clean)
    assert verify_receipt_cli(pcrw, clean_pcr)["exit_code"] == EXIT_OK

    # 1. Single-bit flips across header, payload, and SHA-256 footer of `.pcr` -> exit 1
    for byte_offset in (0, 9, 13, 45, 72, 85, len(clean_pcr) - 17, len(clean_pcr) - 1):
        mutated = bytearray(clean_pcr)
        mutated[byte_offset] ^= 0x01
        mut_bytes = bytes(mutated)
        assert verify_receipt_python(pcrw, mut_bytes)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert verify_receipt_cli(pcrw, mut_bytes)["exit_code"] == EXIT_TAMPER_OR_CORRUPT

    # 2. Single-bit flip in `.pcrw` -> exit 1
    mut_w = bytearray(pcrw)
    mut_w[len(mut_w) // 2] ^= 0x04
    assert verify_receipt_python(bytes(mut_w), clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
    assert verify_receipt_cli(bytes(mut_w), clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT

    # 3. Truncation & trailing byte on `.pcr` and `.pcrw` -> exit 1
    for bad_pcr in (clean_pcr[:10], clean_pcr[:-1], clean_pcr + b"\x00"):
        assert verify_receipt_python(pcrw, bad_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert verify_receipt_cli(pcrw, bad_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
    for bad_w in (pcrw[:20], pcrw[:-1], pcrw + b"\xff"):
        assert verify_receipt_python(bad_w, clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert verify_receipt_cli(bad_w, clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT

    # 4. Re-hashed `.pcr` with nonzero reserved bits -> exit 1
    bad_reserved_body = bytearray(clean_pcr[:-32])
    bad_reserved_body[14] = 1
    bad_reserved_pcr = bytes(bad_reserved_body) + hashlib.sha256(bad_reserved_body).digest()
    assert verify_receipt_python(pcrw, bad_reserved_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
    assert verify_receipt_cli(pcrw, bad_reserved_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT

    # 5. Wrong operator `.pcrw` with a correct digest (`tau = 15` instead of `14`) -> exit 1
    other_pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        h=h,
        g=g,
        tau=15,
        s=1,
        s_mah=10,
        s_span=10,
        q=2,
        eps_mah_sq=16,
        eps_iso_sq=16,
        eps_null_sq=5,
        eps_span_sq=10_000,
    )
    assert verify_receipt_python(other_pcrw, clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT
    assert verify_receipt_cli(other_pcrw, clean_pcr)["exit_code"] == EXIT_TAMPER_OR_CORRUPT

    # 6. Missing file on CLI -> exit 1
    cli_bin = ensure_platonic_verify_cli()
    proc_missing = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(tmp_path / "missing.pcrw"),
            "--receipt",
            str(tmp_path / "missing.pcr"),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == EXIT_TAMPER_OR_CORRUPT

    # 7. Forged decision, digest recomputed (`PassQuantized` claimed on pure in-span OOD vector) -> exit 2
    z_ood = [80, 10, 1, -1] + [0] * (d2 - 4)
    forged_decision_pcr = encode_receipt_pcr_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=NO_HALTED_SLOT,
        d2=d2,
        k=k,
        n_slots=1,
        weights_sha256=w_dec["file_sha256"],
        slot_decisions=[SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=z_ood,
        claimed_codes=[40, 5],
    )
    assert decode_receipt_pcr(forged_decision_pcr)["d2"] == d2  # SHA-256 framing is valid!
    assert (
        verify_receipt_python(pcrw, forged_decision_pcr)["exit_code"] == EXIT_DECISION_MISMATCH
    )
    assert verify_receipt_cli(pcrw, forged_decision_pcr)["exit_code"] == EXIT_DECISION_MISMATCH

    # 8. Forged quantized code, digest recomputed (`[11, 5]` instead of `[10, 5]` on clean vector) -> exit 2
    forged_code_pcr = encode_receipt_pcr_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=NO_HALTED_SLOT,
        d2=d2,
        k=k,
        n_slots=1,
        weights_sha256=w_dec["file_sha256"],
        slot_decisions=[SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=z_clean,
        claimed_codes=[11, 5],
    )
    assert verify_receipt_python(pcrw, forged_code_pcr)["exit_code"] == EXIT_DECISION_MISMATCH
    assert verify_receipt_cli(pcrw, forged_code_pcr)["exit_code"] == EXIT_DECISION_MISMATCH

    # 9. Forged multi-slot `HaltedSlot` index, digest recomputed -> exit 2
    forged_multi_pcr = encode_receipt_pcr_raw(
        mode=PCR_MODE_MULTISLOT,
        overall_decision=MULTI_OVERALL_HALTED_SLOT,
        halted_slot=0,  # actually slot 0 passed and slot 1 halted!
        d2=d2,
        k=k,
        n_slots=2,
        weights_sha256=w_dec["file_sha256"],
        slot_decisions=[SLOT_DECISION_PASS_QUANTIZED, SLOT_DECISION_ABSTAIN_MARGIN],
        z2_slots=z_clean + z_ood,
        claimed_codes=[10, 5, 0, 0],
    )
    assert verify_receipt_python(pcrw, forged_multi_pcr)["exit_code"] == EXIT_DECISION_MISMATCH
    assert verify_receipt_cli(pcrw, forged_multi_pcr)["exit_code"] == EXIT_DECISION_MISMATCH

    # 10. `i128` overflow receipt with a correct digest (`d2=512, s=10^6, z2=[10^6]*512`) -> exit 3
    d_ov = 512
    s_ov = 1_000_000
    Q_ov = [[s_ov if i == j else 0 for j in range(k)] for i in range(d_ov)]
    ov_pcrw = encode_weights_pcrw(
        Q=Q_ov,
        W=[[1, 0]],
        W_span=[[1, 0]],
        mu_span=[0, 0],
        h=[1, 0],
        g=[1],
        tau=0,
        s=s_ov,
        s_mah=1,
        s_span=1,
        q=4,
        eps_mah_sq=10,
        eps_iso_sq=10,
        eps_null_sq=1 << 120,
        eps_span_sq=1 << 120,
    )
    ov_w_dec = decode_weights_pcrw(ov_pcrw)
    ov_pcr = encode_receipt_pcr_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=SLOT_DECISION_ABSTAIN_MARGIN,
        halted_slot=0,
        d2=d_ov,
        k=k,
        n_slots=1,
        weights_sha256=ov_w_dec["file_sha256"],
        slot_decisions=[SLOT_DECISION_ABSTAIN_MARGIN],
        z2_slots=[1_000_000] * d_ov,
        claimed_codes=[0, 0],
    )
    assert verify_receipt_python(ov_pcrw, ov_pcr)["exit_code"] == EXIT_OVERFLOW
    assert verify_receipt_cli(ov_pcrw, ov_pcr)["exit_code"] == EXIT_OVERFLOW


# ---------------------------------------------------------------------------
# v0.5 PLATPCR2 (Zigzag-LEB128 + RFC 8032 Ed25519 + Epoch Policy) & Stream Daemon
# ---------------------------------------------------------------------------


def test_v05_zigzag_leb128_canonical_roundtrip_and_overlong_overflow_rejection() -> None:
    """Verify canonical <=10-byte i64 and <=19-byte i128 zigzag-LEB128 + overlong/overflow rejection."""
    from platonic.receipt_codec import (
        EXIT_TAMPER_OR_CORRUPT,
        ReceiptFormatError,
        decode_zigzag_leb128_i128,
        decode_zigzag_leb128_i64,
        encode_zigzag_leb128_i128,
        encode_zigzag_leb128_i64,
    )

    i64_cases = [
        0,
        -1,
        1,
        -2,
        2,
        -64,
        63,
        -65,
        64,
        -8192,
        8191,
        -(1 << 31),
        (1 << 31) - 1,
        -(1 << 62),
        (1 << 62) - 1,
        -(1 << 63),
        (1 << 63) - 1,
    ]
    stream = bytearray()
    for v in i64_cases:
        enc = encode_zigzag_leb128_i64(v)
        assert 1 <= len(enc) <= 10
        if -64 <= v <= 63:
            assert len(enc) == 1
        dec, nxt = decode_zigzag_leb128_i64(enc, 0)
        assert dec == v and nxt == len(enc)
        stream.extend(enc)

    cur = 0
    for v in i64_cases:
        dec, cur = decode_zigzag_leb128_i64(stream, cur)
        assert dec == v
    assert cur == len(stream)

    # 1. Reject 11-byte varint (continuation bit set on 10th byte)
    with pytest.raises(ReceiptFormatError, match="ERR_PCR2_VARINT_OVERFLOW_LEN") as ei1:
        decode_zigzag_leb128_i64(bytes([0x80] * 10 + [0x01]), 0)
    assert ei1.value.exit_code == EXIT_TAMPER_OR_CORRUPT

    # 2. Reject 10th byte > 0x01 (`u64` overflow above bit 63)
    with pytest.raises(ReceiptFormatError, match="ERR_PCR2_VARINT_OVERFLOW_BITS"):
        decode_zigzag_leb128_i64(bytes([0xFF] * 9 + [0x02]), 0)

    # 3. Reject non-canonical overlong encodings (`[0x80, 0x00]` for 0; `[0x82, 0x80, 0x00]` for 1)
    for overlong in (b"\x80\x00", b"\x82\x80\x00"):
        with pytest.raises(ReceiptFormatError, match="ERR_PCR2_NONCANONICAL_VARINT"):
            decode_zigzag_leb128_i64(overlong, 0)
        with pytest.raises(ReceiptFormatError, match="ERR_PCR2_NONCANONICAL_VARINT"):
            decode_zigzag_leb128_i128(overlong, 0)

    # 4. Reject truncated varint
    with pytest.raises(ReceiptFormatError, match="ERR_PCR2_TRUNCATED_VARINT"):
        decode_zigzag_leb128_i64(b"\x81\x82", 0)

    # 5. i128 roundtrip + 20-byte / 19th-byte > 0x03 rejection
    for v128 in (0, -1, 1, -(1 << 100), 1 << 100, -(1 << 127), (1 << 127) - 1):
        enc128 = encode_zigzag_leb128_i128(v128)
        assert 1 <= len(enc128) <= 19
        dec128, nxt128 = decode_zigzag_leb128_i128(enc128, 0)
        assert dec128 == v128 and nxt128 == len(enc128)

    with pytest.raises(ReceiptFormatError, match="ERR_PCR2_VARINT128_OVERFLOW_LEN"):
        decode_zigzag_leb128_i128(bytes([0x80] * 19 + [0x01]), 0)
    with pytest.raises(ReceiptFormatError, match="ERR_PCR2_VARINT128_OVERFLOW_BITS"):
        decode_zigzag_leb128_i128(bytes([0xFF] * 18 + [0x04]), 0)


def test_v05_platpcr2_ed25519_tamper_epoch_downgrade_and_stream_daemon_parity() -> None:
    """Python, the one-shot CLI and the stream give the same answers; the SDK signs the same bytes as the encoder.

    Refused are a malleable, missing or foreign signature, a format 1 receipt, a stale or changed epoch,
    a forged decision, and frames that are empty or longer than 64 MiB.
    """
    from platonic.receipt_codec import (
        MAX_STREAM_FRAME_BYTES,
        PCR2_HEADER_LEN,
        StreamReceiptVerifier,
        decode_receipt_pcr_v2,
        ed25519_pubkey_from_seed_py,
        encode_receipt_pcr_v2,
        encode_receipt_pcr_v2_raw,
        make_malleable_sig_s_plus_l_py,
        mint_multislot_receipt_pcr_v2,
        mint_single_slot_receipt_pcr_v2,
    )
    from platonic.sdk import PcrV2Signer

    # 2560-D operator to also verify `< 0.35x` JSON wire size compression
    d2 = 2560
    k = 8
    r = 4
    r_span = 4
    scale = 100
    s_mah = 10
    s_span = 10
    q_step = 20

    Q = [[(scale if i == j else 0) for j in range(k)] for i in range(d2)]
    W = [[(s_mah if i == j else 0) for j in range(k)] for i in range(r)]
    W_span = [[(10 if i == j else 0) for j in range(k)] for i in range(r_span)]
    mu_span = [20_000 if j == 0 else 0 for j in range(k)]
    h = [10 if j == 0 else (2 if j == 1 else 0) for j in range(k)]
    g = [10, 2, 0, 0]
    tau = 10_000
    eps_mah_sq = 1_000
    eps_iso_sq = 1_000
    eps_null_sq = (scale**4) * 2_000_000
    eps_span_sq = (10 * s_span * scale * 50) ** 2

    pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        h=h,
        g=g,
        tau=tau,
        s=scale,
        s_mah=s_mah,
        s_span=s_span,
        q=q_step,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    w_dec = decode_weights_pcrw(pcrw)

    seed = bytes(range(1, 33))
    pubkey = ed25519_pubkey_from_seed_py(seed)
    signer = PcrV2Signer(pcrw, seed, initial_epoch=42)
    assert signer.pubkey == pubkey

    # Quantized 2560-D vector (`[-31, 31]` 6-bit ints -> 1 byte per coord in zigzag-LEB128!)
    z_pass = [20 if i == 0 else (((i * 17) % 63) - 31) for i in range(d2)]
    z_ood = [120 if i == 0 else (((i * 17) % 63) - 31) for i in range(d2)]

    pcr2_py = mint_single_slot_receipt_pcr_v2(pcrw, z_pass, epoch_id=42, signing_seed=seed)
    pcr2_sdk = signer.sign_single_slot(z_pass, epoch_id=42)
    assert pcr2_py == pcr2_sdk
    assert pcr2_py == encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=42, signing_seed=seed)

    # Wire size ratio check against compact JSON representation
    dec_v2 = decode_receipt_pcr_v2(pcr2_py, pubkey=pubkey, min_epoch=42)
    json_equiv = json.dumps(
        {
            "format_version": 2,
            "mode": "single_slot",
            "decision": "PassQuantized",
            "epoch_id": 42,
            "weights_sha256": w_dec["file_sha256"].hex(),
            "producer_pubkey": pubkey.hex(),
            "ed25519_sig": dec_v2["ed25519_sig"].hex(),
            "z2": z_pass,
            "code": dec_v2["claimed_codes_flat"],
            "receipt_sha256": dec_v2["receipt_sha256"].hex(),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    assert len(pcr2_py) < 0.35 * len(json_equiv)

    # Python and the one-shot CLI give the same answer on a valid receipt; the stream follows below
    res_py = verify_receipt_python(pcrw, pcr2_py, pubkey=pubkey, min_epoch=42)
    res_cli = verify_receipt_cli(pcrw, pcr2_py, pubkey=pubkey, min_epoch=42)
    assert res_py["verified"] is True and res_cli["verified"] is True
    assert res_py["ed25519_verified"] is True and res_cli["ed25519_verified"] is True
    assert res_py["epoch_id"] == res_cli["epoch_id"] == 42
    assert res_py["decision"] == res_cli["decision"] == "PassQuantized"
    assert res_py["code"] == res_cli["code"]

    # Multi-slot PLATPCR2 check
    multi_pcrw = encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span=mu_span,
        H_slots=[h[:] for _ in range(4)],
        G_slots=[g[:] for _ in range(4)],
        tau_slots=[tau] * 4,
        s=scale,
        s_mah=s_mah,
        s_span=s_span,
        q=q_step,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    pcr2_multi = mint_multislot_receipt_pcr_v2(
        multi_pcrw, [z_pass, z_pass, z_ood, z_pass], epoch_id=50, signing_seed=seed
    )
    m_py = verify_receipt_python(multi_pcrw, pcr2_multi, pubkey=pubkey, min_epoch=50)
    m_cli = verify_receipt_cli(multi_pcrw, pcr2_multi, pubkey=pubkey, min_epoch=50)
    assert m_py["verified"] is True and m_cli["verified"] is True
    assert m_py["decision"] == m_cli["decision"] == "HaltedSlot"
    assert m_py["halted_slot"] == m_cli["halted_slot"] == 2

    # Construct adversarial tamper suite:
    # (a) S + L malleable signature with recomputed trailing SHA-256 -> exit 1
    mal_body = bytearray(pcr2_py[:-32])
    mal_sig = make_malleable_sig_s_plus_l_py(bytes(mal_body[112:176]))
    mal_body[112:176] = mal_sig
    mal_pcr2 = bytes(mal_body) + hashlib.sha256(mal_body).digest()

    # (b) Unsigned PLATPCR2 when pubkey policy is active -> exit 1
    unsigned_pcr2 = mint_single_slot_receipt_pcr_v2(pcrw, z_pass, epoch_id=42, signing_seed=None)

    # (c) PLATPCR1 downgrade when pubkey policy is active -> exit 1
    downgrade_pcr1 = mint_single_slot_receipt_pcr(pcrw, z_pass)

    # (d) Stale epoch (`epoch_id = 41 < min_epoch = 42`) -> exit 1
    stale_pcr2 = mint_single_slot_receipt_pcr_v2(pcrw, z_pass, epoch_id=41, signing_seed=seed)

    # (e) Wrong signer key (`seed2 != seed`) -> exit 1
    wrong_key_pcr2 = mint_single_slot_receipt_pcr_v2(
        pcrw, z_pass, epoch_id=42, signing_seed=bytes([99] * 32)
    )

    # (f) Re-hashed epoch bump without valid Ed25519 re-sign -> exit 1
    rehashed_ep_body = bytearray(stale_pcr2[:-32])
    rehashed_ep_body[40:48] = (99).to_bytes(8, "little")
    rehashed_ep_pcr2 = bytes(rehashed_ep_body) + hashlib.sha256(rehashed_ep_body).digest()

    # (g) Legitimately signed forged decision (`PassQuantized` on OOD vector) -> exit 2
    forged_signed_pcr2 = encode_receipt_pcr_v2_raw(
        mode=PCR_MODE_SINGLE_SLOT,
        overall_decision=SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=NO_HALTED_SLOT,
        d2=d2,
        k=k,
        n_slots=1,
        epoch_id=42,
        weights_sha256=w_dec["file_sha256"],
        signing_seed=seed,
        slot_decisions=[SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=z_ood,
        claimed_codes=dec_v2["claimed_codes_flat"],
    )

    with StreamReceiptVerifier(pcrw, pubkey=pubkey, min_epoch=42) as stream:
        assert stream.is_alive
        v_ok = stream.verify_frame(pcr2_py)
        assert v_ok["verified"] is True and v_ok["exit_code"] == EXIT_OK
        assert v_ok["decision"] == "PassQuantized" and v_ok["ed25519_verified"] is True

        for bad_frame in (
            mal_pcr2,
            unsigned_pcr2,
            downgrade_pcr1,
            stale_pcr2,
            wrong_key_pcr2,
            rehashed_ep_pcr2,
        ):
            assert (
                verify_receipt_python(pcrw, bad_frame, pubkey=pubkey, min_epoch=42)["exit_code"]
                == EXIT_TAMPER_OR_CORRUPT
            )
            assert (
                verify_receipt_cli(pcrw, bad_frame, pubkey=pubkey, min_epoch=42)["exit_code"]
                == EXIT_TAMPER_OR_CORRUPT
            )
            st_bad = stream.verify_frame(bad_frame)
            assert st_bad["verified"] is False and st_bad["exit_code"] == EXIT_TAMPER_OR_CORRUPT

        # Exit code 2 parity on forged signed decision
        assert (
            verify_receipt_python(pcrw, forged_signed_pcr2, pubkey=pubkey, min_epoch=42)[
                "exit_code"
            ]
            == EXIT_DECISION_MISMATCH
        )
        assert (
            verify_receipt_cli(pcrw, forged_signed_pcr2, pubkey=pubkey, min_epoch=42)["exit_code"]
            == EXIT_DECISION_MISMATCH
        )
        st_mismatch = stream.verify_frame(forged_signed_pcr2)
        assert st_mismatch["verified"] is False and st_mismatch["exit_code"] == EXIT_DECISION_MISMATCH

        # Oversized (> 64 MiB) and 0-byte frame headers rejected without crashing stream!
        with _at_most(60):
            ov_hdr = stream.send_raw_length_header_only(MAX_STREAM_FRAME_BYTES + 1)
        assert ov_hdr["verified"] is False and ov_hdr["error"] == "ERR_STREAM_FRAME_TOO_LARGE"
        with _at_most(60):
            max_u32_hdr = stream.send_raw_length_header_only(0xFFFFFFFF)
        assert max_u32_hdr["verified"] is False and max_u32_hdr["error"] == "ERR_STREAM_FRAME_TOO_LARGE"
        empty_hdr = stream.verify_frame(b"")
        assert empty_hdr["verified"] is False and empty_hdr["error"] == "ERR_STREAM_EMPTY_FRAME"
        assert stream.is_alive

        # Stream immediately recovers and verifies valid frames afterward!
        pipelined = stream.verify_frames([pcr2_py, mal_pcr2, pcr2_py])
        assert [r["exit_code"] for r in pipelined] == [EXIT_OK, EXIT_TAMPER_OR_CORRUPT, EXIT_OK]

    # Verify unsigned/PLATPCR1 stream works cleanly when pubkey=None, min_epoch=0
    with StreamReceiptVerifier(pcrw) as open_stream:
        r_v1 = open_stream.verify_frame(downgrade_pcr1)
        r_v2_u = open_stream.verify_frame(unsigned_pcr2)
        assert r_v1["verified"] is True and r_v1["format_version"] == 1
        assert r_v2_u["verified"] is True and r_v2_u["format_version"] == 2
        assert r_v2_u["ed25519_verified"] is False
    assert PCR2_HEADER_LEN == 176


def test_v06_multi_producer_keyring_heterogeneous_parity_spoofing_and_monotonic_epochs(
    tmp_path: Path,
) -> None:
    """Verify v0.6 `--keyring` across 6 heterogeneous spokes (`1024..8192`-D), spoofing, strict JSON, and monotonic epochs."""
    from platonic.receipt_codec import (
        KEYRING_SCHEMA_VERSION,
        KeyringStreamReceiptVerifier,
        MAX_STREAM_FRAME_BYTES,
        StreamReceiptVerifier,
        ed25519_pubkey_from_seed_py,
        encode_receipt_pcr_v2,
        encode_receipt_pcr_v2_raw,
        verify_receipt_keyring_cli,
        verify_receipt_keyring_python,
        write_keyring_bundle_dir,
    )

    assert KEYRING_SCHEMA_VERSION == "platonic_keyring_v1"
    cli_bin = ensure_platonic_verify_cli()

    spoke_defs = [
        ("qwen3_0_6b", 1024, bytes.fromhex("11" * 32), 10),
        ("llama32_1b", 2048, bytes.fromhex("22" * 32), 20),
        ("qwen3_4b", 2560, bytes.fromhex("33" * 32), 30),
        ("qwen3_8b", 4096, bytes.fromhex("44" * 32), 40),
        ("qwen3_32b", 5120, bytes.fromhex("55" * 32), 50),
        ("qwen25_72b", 8192, bytes.fromhex("66" * 32), 60),
    ]
    k = 8
    r = 4
    r_span = 4

    spoke_specs: list[dict] = []
    pcrw_by_spoke: dict[str, bytes] = {}
    seed_by_spoke: dict[str, bytes] = {}
    pk_by_spoke: dict[str, str] = {}
    z_by_spoke: dict[str, list[int]] = {}

    for sid, dim_d, seed_b, min_ep in spoke_defs:
        q_mat = [[(100 if i == j else 0) for j in range(k)] for i in range(dim_d)]
        w_mat = [[(100 if i == j else 0) for j in range(k)] for i in range(r)]
        ws_mat = [[(10 if i == j else 0) for j in range(k)] for i in range(r_span)]
        mu = [0] * k
        h_vec = [20 if j == 0 else 5 for j in range(k)]
        g_vec = h_vec[:r]
        pcrw = encode_weights_pcrw(
            Q=q_mat,
            W=w_mat,
            W_span=ws_mat,
            mu_span=mu,
            h=h_vec,
            g=g_vec,
            tau=500,
            s=100,
            s_mah=100,
            s_span=10,
            q=8,
            eps_mah_sq=400,
            eps_iso_sq=400,
            eps_null_sq=(100**4) * dim_d * 100,
            eps_span_sq=10**12,
        )
        pk_hex = ed25519_pubkey_from_seed_py(seed_b).hex()
        pcrw_by_spoke[sid] = pcrw
        seed_by_spoke[sid] = seed_b
        pk_by_spoke[sid] = pk_hex
        z_by_spoke[sid] = [40 if i == 0 else (2 if i < 8 else 0) for i in range(dim_d)]

        if sid == "qwen3_0_6b":
            # Exercise multi-weights authorization (`weights_pcrw_paths` + `allowed_weights_sha256`) on spoke 0!
            pcrw_alt = encode_weights_pcrw(
                Q=q_mat,
                W=w_mat,
                W_span=ws_mat,
                mu_span=mu,
                h=h_vec,
                g=g_vec,
                tau=600,
                s=100,
                s_mah=100,
                s_span=10,
                q=8,
                eps_mah_sq=400,
                eps_iso_sq=400,
                eps_null_sq=(100**4) * dim_d * 100,
                eps_span_sq=10**12,
            )
            spoke_specs.append(
                {
                    "spoke_id": sid,
                    "pubkey": pk_hex,
                    "weights_pcrw_list": [pcrw, pcrw_alt],
                    "min_epoch": min_ep,
                }
            )
        else:
            spoke_specs.append(
                {
                    "spoke_id": sid,
                    "pubkey": pk_hex,
                    "weights_pcrw": pcrw,
                    "min_epoch": min_ep,
                }
            )

    kr_dir = tmp_path / "keyring_bundle"
    kr_path = write_keyring_bundle_dir(kr_dir, spoke_specs, monotonic_epochs=False)

    # 1. Positive parity across all 6 heterogeneous spokes (Python == CLI == Stream)
    valid_frames: dict[str, bytes] = {}
    for sid, _dim_d, seed_b, min_ep in spoke_defs:
        fr = encode_receipt_pcr_v2(
            pcrw_by_spoke[sid],
            z2=z_by_spoke[sid],
            signing_seed=seed_b,
            epoch_id=min_ep,
        )
        valid_frames[sid] = fr
        py_ok = verify_receipt_keyring_python(kr_path, fr)
        cli_ok = verify_receipt_keyring_cli(kr_path, fr)
        assert py_ok["verified"] is True and py_ok["exit_code"] == EXIT_OK
        assert cli_ok["verified"] is True and cli_ok["exit_code"] == EXIT_OK
        assert py_ok["spoke_id"] == sid and cli_ok["spoke_id"] == sid
        assert py_ok["decision"] == "PassQuantized" and cli_ok["decision"] == "PassQuantized"
        assert py_ok["code"] == cli_ok["code"]

    with KeyringStreamReceiptVerifier(kr_path) as kr_stream:
        batch_verdicts = kr_stream.verify_frames([valid_frames[s[0]] for s in spoke_defs])
        assert [v["spoke_id"] for v in batch_verdicts] == [s[0] for s in spoke_defs]
        assert all(v["verified"] is True and v["exit_code"] == EXIT_OK for v in batch_verdicts)

        # A receipt under the second weights file of spoke 0 is accepted too
        alt_frame = encode_receipt_pcr_v2(
            pcrw_alt,
            z2=z_by_spoke["qwen3_0_6b"],
            signing_seed=seed_by_spoke["qwen3_0_6b"],
            epoch_id=10,
        )
        for res in (
            verify_receipt_keyring_python(kr_path, alt_frame),
            verify_receipt_keyring_cli(kr_path, alt_frame),
            kr_stream.verify_frame(alt_frame),
        ):
            assert res["verified"] is True and res["exit_code"] == EXIT_OK
            assert res["spoke_id"] == "qwen3_0_6b" and res["decision"] == "PassQuantized"
            assert res["weights_sha256"] == hashlib.sha256(pcrw_alt).hexdigest()

        # 2. Cross-spoke `(pubkey_A, weights_B)` spoofing MUST fail with `ERR_KEYRING_WEIGHTS_UNAUTHORIZED` (exit 1)!
        w_b_sha = hashlib.sha256(pcrw_by_spoke["llama32_1b"]).digest()
        spoof_frame = encode_receipt_pcr_v2_raw(
            mode=PCR_MODE_SINGLE_SLOT,
            overall_decision=SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=NO_HALTED_SLOT,
            d2=2048,
            k=k,
            n_slots=1,
            epoch_id=100,
            weights_sha256=w_b_sha,
            signing_seed=seed_by_spoke["qwen25_72b"],  # registered key, wrong weights!
            slot_decisions=[SLOT_DECISION_PASS_QUANTIZED],
            z2_slots=z_by_spoke["llama32_1b"],
            claimed_codes=[500] + [0] * (k - 1),
        )
        for res in (
            verify_receipt_keyring_python(kr_path, spoof_frame),
            verify_receipt_keyring_cli(kr_path, spoof_frame),
            kr_stream.verify_frame(spoof_frame),
        ):
            assert res["verified"] is False
            assert res["exit_code"] == EXIT_TAMPER_OR_CORRUPT
            assert res["error"] == "ERR_KEYRING_WEIGHTS_UNAUTHORIZED"

        # 3. Unknown pubkey, unsigned PLATPCR2, and PLATPCR1 downgrade rejected (exit 1)
        unknown_pk_frame = encode_receipt_pcr_v2(
            pcrw_by_spoke["qwen3_4b"],
            z2=z_by_spoke["qwen3_4b"],
            signing_seed=bytes.fromhex("ff" * 32),
            epoch_id=100,
        )
        unsigned_pcr2 = encode_receipt_pcr_v2(
            pcrw_by_spoke["qwen3_4b"],
            z2=z_by_spoke["qwen3_4b"],
            signing_seed=None,
            epoch_id=100,
        )
        downgrade_pcr1 = encode_receipt_pcr(
            pcrw_by_spoke["qwen3_4b"],
            z2=z_by_spoke["qwen3_4b"],
        )
        for bad_fr, exp_err in (
            (unknown_pk_frame, "ERR_KEYRING_UNKNOWN_PUBKEY"),
            (unsigned_pcr2, "ERR_PCR2_MISSING_SIGNATURE"),
            (downgrade_pcr1, "ERR_PCR_UNSIGNED_DOWNGRADE"),
        ):
            for res in (
                verify_receipt_keyring_python(kr_path, bad_fr),
                verify_receipt_keyring_cli(kr_path, bad_fr),
                kr_stream.verify_frame(bad_fr),
            ):
                assert res["verified"] is False
                assert res["exit_code"] == EXIT_TAMPER_OR_CORRUPT
                assert res["error"] == exp_err

        # 4. Signed forged decision by authorized spoke rejected with EXIT_DECISION_MISMATCH (exit 2)
        w_4b_sha = hashlib.sha256(pcrw_by_spoke["qwen3_4b"]).digest()
        forged_decision_frame = encode_receipt_pcr_v2_raw(
            mode=PCR_MODE_SINGLE_SLOT,
            overall_decision=SLOT_DECISION_ABSTAIN_MARGIN,
            halted_slot=0,
            d2=2560,
            k=k,
            n_slots=1,
            epoch_id=100,
            weights_sha256=w_4b_sha,
            signing_seed=seed_by_spoke["qwen3_4b"],
            slot_decisions=[SLOT_DECISION_ABSTAIN_MARGIN],
            z2_slots=z_by_spoke["qwen3_4b"],
            claimed_codes=[0] * k,
        )
        for res in (
            verify_receipt_keyring_python(kr_path, forged_decision_frame),
            verify_receipt_keyring_cli(kr_path, forged_decision_frame),
            kr_stream.verify_frame(forged_decision_frame),
        ):
            assert res["verified"] is False
            assert res["exit_code"] == EXIT_DECISION_MISMATCH

        # 5. Stream framing recovery on empty / >64MiB frames
        assert kr_stream.verify_frame(b"")["error"] == "ERR_STREAM_EMPTY_FRAME"
        with _at_most(60):
            too_large = kr_stream.send_raw_length_header_only(MAX_STREAM_FRAME_BYTES + 1)
        assert too_large["error"] == "ERR_STREAM_FRAME_TOO_LARGE"
        assert kr_stream.verify_frame(valid_frames["qwen25_72b"])["exit_code"] == EXIT_OK

    # 6. Independent per-producer `--monotonic-epochs` replay protection + `u64::MAX` saturation
    fr_a_60 = valid_frames["qwen25_72b"]  # epoch 60
    fr_a_61 = encode_receipt_pcr_v2(
        pcrw_by_spoke["qwen25_72b"],
        z2=z_by_spoke["qwen25_72b"],
        signing_seed=seed_by_spoke["qwen25_72b"],
        epoch_id=61,
    )
    fr_a_max = encode_receipt_pcr_v2(
        pcrw_by_spoke["qwen25_72b"],
        z2=z_by_spoke["qwen25_72b"],
        signing_seed=seed_by_spoke["qwen25_72b"],
        epoch_id=(1 << 64) - 1,
    )
    fr_b_20 = valid_frames["llama32_1b"]  # epoch 20 (< 60, independent producer!)

    with KeyringStreamReceiptVerifier(kr_path, monotonic_epochs=True) as mono_kr:
        assert mono_kr.verify_frame(fr_a_60)["exit_code"] == EXIT_OK
        # Replay of epoch 60 on spoke A MUST fail with ERR_PCR2_STALE_EPOCH!
        rep_a = mono_kr.verify_frame(fr_a_60)
        assert rep_a["exit_code"] == EXIT_TAMPER_OR_CORRUPT and rep_a["error"] == "ERR_PCR2_STALE_EPOCH"
        # Spoke B at epoch 20 succeeds because per-producer epoch state is independent!
        assert mono_kr.verify_frame(fr_b_20)["exit_code"] == EXIT_OK
        assert mono_kr.verify_frame(fr_b_20)["error"] == "ERR_PCR2_STALE_EPOCH"
        # Spoke A advances to 61, then u64::MAX, then saturates fail-closed on a second u64::MAX!
        assert mono_kr.verify_frame(fr_a_61)["exit_code"] == EXIT_OK
        assert mono_kr.verify_frame(fr_a_max)["exit_code"] == EXIT_OK
        sat_a = mono_kr.verify_frame(fr_a_max)
        assert sat_a["exit_code"] == EXIT_TAMPER_OR_CORRUPT and sat_a["error"] == "ERR_PCR2_STALE_EPOCH"

    # Single-weights `StreamReceiptVerifier(monotonic_epochs=True)` parity check
    with StreamReceiptVerifier(
        pcrw_by_spoke["qwen3_0_6b"],
        pubkey=pk_by_spoke["qwen3_0_6b"],
        min_epoch=10,
        monotonic_epochs=True,
    ) as single_mono:
        assert single_mono.verify_frame(valid_frames["qwen3_0_6b"])["exit_code"] == EXIT_OK
        assert single_mono.verify_frame(valid_frames["qwen3_0_6b"])["error"] == "ERR_PCR2_STALE_EPOCH"

    # 7. CLI `--keyring` + `--weights` mutual exclusion and strict JSON negative controls
    w_tmp = tmp_path / "dummy.pcrw"
    r_tmp = tmp_path / "dummy.pcr"
    w_tmp.write_bytes(pcrw_by_spoke["qwen3_0_6b"])
    r_tmp.write_bytes(valid_frames["qwen3_0_6b"])
    conflict_proc = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--weights",
            str(w_tmp),
            "--receipt",
            str(r_tmp),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert conflict_proc.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(conflict_proc.stdout)["error"] == "ERR_CLI_KEYRING_CONFLICTS_WITH_SINGLE_WEIGHTS"

    bad_manifests = [
        (
            '{"schema_version":"platonic_keyring_v1","schema_version":"platonic_keyring_v1","spokes":[]}',
            "ERR_KEYRING_DUPLICATE_JSON_KEY",
        ),
        (
            '{"schema_version":"platonic_keyring_v1","monotonic_epochs":false,"spokes":[{"spoke_id":"s0","pubkey":"'
            + pk_by_spoke["qwen3_0_6b"]
            + '","weights_pcrw_path":"dummy.pcrw","min_epoch":1.5}]}',
            "ERR_KEYRING_FLOAT_FORBIDDEN",
        ),
        (
            json.dumps(
                {
                    "schema_version": "platonic_keyring_v1",
                    "spokes": [
                        {
                            "spoke_id": "s0",
                            "pubkey": pk_by_spoke["qwen3_0_6b"],
                            "weights_pcrw_path": str(w_tmp),
                            "weights_sha256": "00" * 32,
                        }
                    ],
                }
            ),
            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
        ),
    ]
    for idx_m, (bad_json_text, exp_code) in enumerate(bad_manifests):
        bad_kr_file = tmp_path / f"bad_keyring_{idx_m}.json"
        bad_kr_file.write_text(bad_json_text, encoding="utf-8")
        py_bad = verify_receipt_keyring_python(bad_kr_file, valid_frames["qwen3_0_6b"])
        cli_bad = verify_receipt_keyring_cli(bad_kr_file, valid_frames["qwen3_0_6b"])
        assert py_bad["exit_code"] == EXIT_TAMPER_OR_CORRUPT and py_bad["error"] == exp_code
        assert cli_bad["exit_code"] == EXIT_TAMPER_OR_CORRUPT and cli_bad["error"] == exp_code


