#![forbid(unsafe_code)]

//! FIPS 180-4 SHA-256, deterministic little-endian `.pcrw` / `.pcr` receipt codec, and offline receipt
//! verification kernel, in safe Rust. Research prototype, not independently audited. The SHA-256 code was written for this project (with AI coding-assistant support) from FIPS 180-4; see `NOTICE` and `SECURITY.md`.
//!
//! Enforces strict little-endian fixed-width framing, exact payload length validation
//! prior to buffer slicing, constant-length 32-byte digest comparisons, and fail-closed
//! exit code mapping:
//! - `0` ([`EXIT_OK`]): SHA-256 commitments valid and exact `i128` + `u256`/`u512` replay matches
//!   claimed decision and quantized code(s) bit-for-bit.
//! - `1` ([`EXIT_TAMPER_OR_CORRUPT`]): Bad magic/version/reserved bits, truncated or trailing bytes,
//!   SHA-256 digest mismatch, or operator `weights_sha256` commitment mismatch.
//! - `2` ([`EXIT_DECISION_MISMATCH`]): Valid framing and SHA-256 commitments, but recomputed
//!   firewall/bus decision, `halted_slot`, or quantized code disagrees with receipt claim.
//! - `3` ([`EXIT_OVERFLOW`]): Valid framing and SHA-256 commitments, but `i128` / `u512` bounds
//!   overflowed during exact replay (fail-closed).

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::arith::{DualFirewallOutcome, FastCertError, PrecomputedDualOperator};
use crate::ed25519::{
    ed25519_pubkey_from_seed, ed25519_sign_slices, ed25519_verify_strict_slices,
    is_small_order_pubkey, is_valid_canonical_pubkey, make_malleable_sig_s_plus_l,
    run_ed25519_self_test, PrecomputedEd25519Pubkey,
};

pub const PCRW_MAGIC: &[u8; 8] = b"PLATWT01";
pub const PCR_MAGIC: &[u8; 8] = b"PLATPCR1";
pub const PCR2_MAGIC: &[u8; 8] = b"PLATPCR2";
pub const PCRW_FORMAT_VERSION: u32 = 2;
pub const FORMAT_VERSION_V1: u32 = 1;
pub const FORMAT_VERSION_V2: u32 = 2;

pub const PCRW_HEADER_LEN: usize = 40;
pub const PCRW_SCALARS_LEN: usize = 120;
pub const PCR_HEADER_LEN: usize = 72;
pub const PCR2_HEADER_LEN: usize = 176;
pub const SHA256_LEN: usize = 32;
pub const ED25519_PUBKEY_LEN: usize = 32;
pub const ED25519_SIG_LEN: usize = 64;

pub const PCR2_AUTH_UNSIGNED: u8 = 0;
pub const PCR2_AUTH_ED25519: u8 = 1;
pub const PCR2_SIG_DOMAIN: &[u8; 16] = b"PLATPCR2-SIG-V1\0";
pub const MAX_PCR_SLOTS: usize = 4096;
pub const MAX_STREAM_FRAME_BYTES: usize = 64 * 1024 * 1024;

pub const PCR_MODE_SINGLE_SLOT: u8 = 0;
pub const PCR_MODE_MULTISLOT: u8 = 1;

pub const SLOT_DECISION_PASS_QUANTIZED: u8 = 0;
pub const SLOT_DECISION_ABSTAIN_MARGIN: u8 = 1;
pub const SLOT_DECISION_REJECT_NULL_ANOMALY: u8 = 2;
pub const SLOT_DECISION_REJECT_IN_SPAN_SHIFT: u8 = 3;
pub const SLOT_DECISION_UNEVALUATED: u8 = 0xFF;

pub const MULTI_OVERALL_PASS_PACKET: u8 = 0;
pub const MULTI_OVERALL_HALTED_SLOT: u8 = 1;

pub const NO_HALTED_SLOT: u32 = 0xFFFF_FFFF;

pub const EXIT_OK: i32 = 0;
pub const EXIT_TAMPER_OR_CORRUPT: i32 = 1;
pub const EXIT_DECISION_MISMATCH: i32 = 2;
pub const EXIT_OVERFLOW: i32 = 3;

/// Structured error returned by `.pcrw` / `.pcr` decoding and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReceiptVerifyError {
    Corrupt(&'static str),
    DigestMismatch(&'static str),
    WeightsCommitmentMismatch,
    DecisionMismatch(&'static str),
    Overflow,
}

impl ReceiptVerifyError {
    #[inline]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Corrupt(_) | Self::DigestMismatch(_) | Self::WeightsCommitmentMismatch => {
                EXIT_TAMPER_OR_CORRUPT
            }
            Self::DecisionMismatch(_) => EXIT_DECISION_MISMATCH,
            Self::Overflow => EXIT_OVERFLOW,
        }
    }

    #[inline]
    pub fn code_str(&self) -> &'static str {
        match self {
            Self::Corrupt(msg) | Self::DigestMismatch(msg) | Self::DecisionMismatch(msg) => msg,
            Self::WeightsCommitmentMismatch => "ERR_WEIGHTS_SHA256_MISMATCH",
            Self::Overflow => "ERR_ARITHMETIC_OVERFLOW",
        }
    }
}

// ---------------------------------------------------------------------------
// 1. FIPS 180-4 SHA-256 in safe Rust (written for this project; not independently audited)
// ---------------------------------------------------------------------------

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

macro_rules! sha256_round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
        let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
        let ch = ($e & $f) ^ ((!$e) & $g);
        let temp1 = $h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add($k)
            .wrapping_add($w);
        let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
        let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
        $d = $d.wrapping_add(temp1);
        $h = temp1.wrapping_add(s0.wrapping_add(maj));
    }};
}

macro_rules! sha256_sched {
    ($w:ident, $j:expr) => {{
        let v15 = $w[($j + 1) & 15];
        let s0 = v15.rotate_right(7) ^ v15.rotate_right(18) ^ (v15 >> 3);
        let v2 = $w[($j + 14) & 15];
        let s1 = v2.rotate_right(17) ^ v2.rotate_right(19) ^ (v2 >> 10);
        let next = $w[$j & 15]
            .wrapping_add(s0)
            .wrapping_add($w[($j + 9) & 15])
            .wrapping_add(s1);
        $w[$j & 15] = next;
        next
    }};
}

macro_rules! sha256_pass16_sched {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:ident, $base:expr) => {{
        sha256_round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base], sha256_sched!($w, 0));
        sha256_round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 1], sha256_sched!($w, 1));
        sha256_round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 2], sha256_sched!($w, 2));
        sha256_round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 3], sha256_sched!($w, 3));
        sha256_round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 4], sha256_sched!($w, 4));
        sha256_round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 5], sha256_sched!($w, 5));
        sha256_round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 6], sha256_sched!($w, 6));
        sha256_round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 7], sha256_sched!($w, 7));
        sha256_round!($a, $b, $c, $d, $e, $f, $g, $h, SHA256_K[$base + 8], sha256_sched!($w, 8));
        sha256_round!($h, $a, $b, $c, $d, $e, $f, $g, SHA256_K[$base + 9], sha256_sched!($w, 9));
        sha256_round!($g, $h, $a, $b, $c, $d, $e, $f, SHA256_K[$base + 10], sha256_sched!($w, 10));
        sha256_round!($f, $g, $h, $a, $b, $c, $d, $e, SHA256_K[$base + 11], sha256_sched!($w, 11));
        sha256_round!($e, $f, $g, $h, $a, $b, $c, $d, SHA256_K[$base + 12], sha256_sched!($w, 12));
        sha256_round!($d, $e, $f, $g, $h, $a, $b, $c, SHA256_K[$base + 13], sha256_sched!($w, 13));
        sha256_round!($c, $d, $e, $f, $g, $h, $a, $b, SHA256_K[$base + 14], sha256_sched!($w, 14));
        sha256_round!($b, $c, $d, $e, $f, $g, $h, $a, SHA256_K[$base + 15], sha256_sched!($w, 15));
    }};
}

#[inline(always)]
#[allow(unused_assignments)]
fn sha256_compress_block(state: &mut [u32; 8], block: &[u8]) {
    debug_assert_eq!(block.len(), 64);
    let mut w = [0_u32; 16];
    for i in 0..16 {
        let base = i * 4;
        w[i] = u32::from_be_bytes([block[base], block[base + 1], block[base + 2], block[base + 3]]);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    sha256_round!(a, b, c, d, e, f, g, h, SHA256_K[0], w[0]);
    sha256_round!(h, a, b, c, d, e, f, g, SHA256_K[1], w[1]);
    sha256_round!(g, h, a, b, c, d, e, f, SHA256_K[2], w[2]);
    sha256_round!(f, g, h, a, b, c, d, e, SHA256_K[3], w[3]);
    sha256_round!(e, f, g, h, a, b, c, d, SHA256_K[4], w[4]);
    sha256_round!(d, e, f, g, h, a, b, c, SHA256_K[5], w[5]);
    sha256_round!(c, d, e, f, g, h, a, b, SHA256_K[6], w[6]);
    sha256_round!(b, c, d, e, f, g, h, a, SHA256_K[7], w[7]);
    sha256_round!(a, b, c, d, e, f, g, h, SHA256_K[8], w[8]);
    sha256_round!(h, a, b, c, d, e, f, g, SHA256_K[9], w[9]);
    sha256_round!(g, h, a, b, c, d, e, f, SHA256_K[10], w[10]);
    sha256_round!(f, g, h, a, b, c, d, e, SHA256_K[11], w[11]);
    sha256_round!(e, f, g, h, a, b, c, d, SHA256_K[12], w[12]);
    sha256_round!(d, e, f, g, h, a, b, c, SHA256_K[13], w[13]);
    sha256_round!(c, d, e, f, g, h, a, b, SHA256_K[14], w[14]);
    sha256_round!(b, c, d, e, f, g, h, a, SHA256_K[15], w[15]);

    sha256_pass16_sched!(a, b, c, d, e, f, g, h, w, 16);
    sha256_pass16_sched!(a, b, c, d, e, f, g, h, w, 32);
    sha256_pass16_sched!(a, b, c, d, e, f, g, h, w, 48);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Compute exact FIPS 180-4 SHA-256 digest with zero heap allocations.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        sha256_compress_block(&mut state, chunk);
    }

    let rem = chunks.remainder();
    let bit_len: u64 = (data.len() as u64).wrapping_mul(8);
    let mut tail = [0_u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    if rem.len() <= 55 {
        tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block(&mut state, &tail);
    } else {
        sha256_compress_block(&mut state, &tail);
        let mut tail2 = [0_u8; 64];
        tail2[56..64].copy_from_slice(&bit_len.to_be_bytes());
        sha256_compress_block(&mut state, &tail2);
    }

    let mut digest = [0_u8; 32];
    for (idx, &word) in state.iter().enumerate() {
        digest[idx * 4..(idx + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// Format a 32-byte digest or public key as lowercase 64-character hex.
pub fn hex_encode_32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Parse a strict 64-character hex string into a 32-byte array.
pub fn hex_decode_32(hex_str: &str) -> Result<[u8; 32], ReceiptVerifyError> {
    if hex_str.len() != 64 {
        return Err(ReceiptVerifyError::Corrupt("ERR_HEX32_LEN"));
    }
    let bytes = hex_str.as_bytes();
    let mut out = [0_u8; 32];
    for i in 0..32 {
        let hi = match bytes[2 * i] {
            b'0'..=b'9' => bytes[2 * i] - b'0',
            b'a'..=b'f' => bytes[2 * i] - b'a' + 10,
            b'A'..=b'F' => bytes[2 * i] - b'A' + 10,
            _ => return Err(ReceiptVerifyError::Corrupt("ERR_HEX32_CHAR")),
        };
        let lo = match bytes[2 * i + 1] {
            b'0'..=b'9' => bytes[2 * i + 1] - b'0',
            b'a'..=b'f' => bytes[2 * i + 1] - b'a' + 10,
            b'A'..=b'F' => bytes[2 * i + 1] - b'A' + 10,
            _ => return Err(ReceiptVerifyError::Corrupt("ERR_HEX32_CHAR")),
        };
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

/// Constant-length 32-byte digest comparison (`diff |= a[i] ^ b[i]`).
#[inline]
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for idx in 0..32 {
        diff |= a[idx] ^ b[idx];
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// 2. Little-Endian Wire Helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, ReceiptVerifyError> {
    let end = offset
        .checked_add(4)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
    let slice = buf
        .get(offset..end)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_TRUNCATED_U32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, ReceiptVerifyError> {
    let end = offset
        .checked_add(8)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
    let slice = buf
        .get(offset..end)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_TRUNCATED_U64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
fn read_i64_le(buf: &[u8], offset: usize) -> Result<i64, ReceiptVerifyError> {
    Ok(read_u64_le(buf, offset)? as i64)
}

#[inline]
fn read_i128_le(buf: &[u8], offset: usize) -> Result<i128, ReceiptVerifyError> {
    let end = offset
        .checked_add(16)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
    let s = buf
        .get(offset..end)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_TRUNCATED_I128"))?;
    Ok(i128::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13],
        s[14], s[15],
    ]))
}

#[inline]
pub fn slot_decision_name(tag: u8) -> &'static str {
    match tag {
        SLOT_DECISION_PASS_QUANTIZED => "PassQuantized",
        SLOT_DECISION_ABSTAIN_MARGIN => "AbstainMargin",
        SLOT_DECISION_REJECT_NULL_ANOMALY => "RejectNullAnomaly",
        SLOT_DECISION_REJECT_IN_SPAN_SHIFT => "RejectInSpanShift",
        SLOT_DECISION_UNEVALUATED => "UnevaluatedAfterHalt",
        _ => "Unknown",
    }
}

#[inline]
fn outcome_to_tag_and_code(outcome: DualFirewallOutcome, k: usize) -> (u8, Vec<i128>) {
    match outcome {
        DualFirewallOutcome::PassQuantized(c) => (SLOT_DECISION_PASS_QUANTIZED, c),
        DualFirewallOutcome::AbstainMargin => (SLOT_DECISION_ABSTAIN_MARGIN, vec![0_i128; k]),
        DualFirewallOutcome::RejectNullAnomaly => {
            (SLOT_DECISION_REJECT_NULL_ANOMALY, vec![0_i128; k])
        }
        DualFirewallOutcome::RejectInSpanShift => {
            (SLOT_DECISION_REJECT_IN_SPAN_SHIFT, vec![0_i128; k])
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Operator Weights Bundle (`.pcrw`, magic `b"PLATWT01"`)
// ---------------------------------------------------------------------------

/// Specification for encoding a canonical `.pcrw` operator weights bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightsBundleSpec {
    pub d2: usize,
    pub k: usize,
    pub r: usize,
    pub r_span: usize,
    pub n_heads: usize,
    pub s: i64,
    pub s_mah: i128,
    pub s_span: i128,
    pub q_step: i128,
    pub eps_mah_sq: i128,
    pub eps_iso_sq: i128,
    pub eps_null_sq: i128,
    pub eps_span_sq: i128,
    pub q_flat: Vec<i64>,
    pub w_flat: Vec<i64>,
    pub w_span: Vec<i64>,
    pub mu_span_heads: Vec<i128>,
    pub h_heads: Vec<i64>,
    pub g_heads: Vec<i64>,
    pub tau_heads: Vec<i128>,
}

#[inline]
pub fn expected_pcrw_payload_len(
    d2: usize,
    k: usize,
    r: usize,
    r_span: usize,
    n_heads: usize,
) -> Option<usize> {
    let q_bytes = d2.checked_mul(k)?.checked_mul(8)?;
    let w_bytes = r.checked_mul(k)?.checked_mul(8)?;
    let ws_bytes = r_span.checked_mul(k)?.checked_mul(8)?;
    let mu_bytes = if r_span == 0 {
        0
    } else {
        n_heads.checked_mul(k)?.checked_mul(16)?
    };
    let h_bytes = n_heads.checked_mul(k)?.checked_mul(8)?;
    let g_bytes = n_heads.checked_mul(r)?.checked_mul(8)?;
    let tau_bytes = n_heads.checked_mul(16)?;
    PCRW_SCALARS_LEN
        .checked_add(q_bytes)?
        .checked_add(w_bytes)?
        .checked_add(ws_bytes)?
        .checked_add(mu_bytes)?
        .checked_add(h_bytes)?
        .checked_add(g_bytes)?
        .checked_add(tau_bytes)
}

/// Encode a canonical little-endian `.pcrw` weights bundle with trailing SHA-256 digest.
pub fn encode_weights_pcrw(spec: &WeightsBundleSpec) -> Result<Vec<u8>, ReceiptVerifyError> {
    if spec.d2 == 0 || spec.k == 0 || spec.n_heads == 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_INVALID_PCRW_DIMS"));
    }
    let d2_u32 = u32::try_from(spec.d2)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCRW_DIM_U32_OVERFLOW"))?;
    let k_u32 = u32::try_from(spec.k)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCRW_DIM_U32_OVERFLOW"))?;
    let r_u32 = u32::try_from(spec.r)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCRW_DIM_U32_OVERFLOW"))?;
    let rs_u32 = u32::try_from(spec.r_span)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCRW_DIM_U32_OVERFLOW"))?;
    let nh_u32 = u32::try_from(spec.n_heads)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCRW_DIM_U32_OVERFLOW"))?;

    let payload_len =
        expected_pcrw_payload_len(spec.d2, spec.k, spec.r, spec.r_span, spec.n_heads)
            .ok_or(ReceiptVerifyError::Corrupt("ERR_PCRW_PAYLOAD_OVERFLOW"))?;

    let mu_valid = if spec.r_span == 0 {
        spec.mu_span_heads.is_empty()
            || (spec.mu_span_heads.len() == spec.n_heads * spec.k
                && spec.mu_span_heads.iter().all(|&v| v == 0))
    } else {
        spec.mu_span_heads.len() == spec.n_heads * spec.k
    };
    if spec.q_flat.len() != spec.d2 * spec.k
        || spec.w_flat.len() != spec.r * spec.k
        || spec.w_span.len() != spec.r_span * spec.k
        || !mu_valid
        || spec.h_heads.len() != spec.n_heads * spec.k
        || spec.g_heads.len() != spec.n_heads * spec.r
        || spec.tau_heads.len() != spec.n_heads
    {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_TENSOR_LEN_MISMATCH"));
    }

    let total_len = PCRW_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(SHA256_LEN))
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCRW_TOTAL_OVERFLOW"))?;
    let mut out = Vec::with_capacity(total_len);

    // 40-byte header
    out.extend_from_slice(PCRW_MAGIC);
    out.extend_from_slice(&PCRW_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&d2_u32.to_le_bytes());
    out.extend_from_slice(&k_u32.to_le_bytes());
    out.extend_from_slice(&r_u32.to_le_bytes());
    out.extend_from_slice(&rs_u32.to_le_bytes());
    out.extend_from_slice(&nh_u32.to_le_bytes());
    out.extend_from_slice(&(payload_len as u64).to_le_bytes());
    debug_assert_eq!(out.len(), PCRW_HEADER_LEN);

    // 120-byte scalars
    out.extend_from_slice(&spec.s.to_le_bytes());
    out.extend_from_slice(&spec.s_mah.to_le_bytes());
    out.extend_from_slice(&spec.s_span.to_le_bytes());
    out.extend_from_slice(&spec.q_step.to_le_bytes());
    out.extend_from_slice(&spec.eps_mah_sq.to_le_bytes());
    out.extend_from_slice(&spec.eps_iso_sq.to_le_bytes());
    out.extend_from_slice(&spec.eps_null_sq.to_le_bytes());
    out.extend_from_slice(&spec.eps_span_sq.to_le_bytes());

    for &v in &spec.q_flat {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &spec.w_flat {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &spec.w_span {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if spec.r_span > 0 {
        for &v in &spec.mu_span_heads {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for &v in &spec.h_heads {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &spec.g_heads {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &spec.tau_heads {
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), PCRW_HEADER_LEN + payload_len);

    let body_sha = sha256_bytes(&out);
    out.extend_from_slice(&body_sha);
    Ok(out)
}

/// Checked `.pcrw` operator bundle (layout and SHA-256 integrity trailer) with precomputed tables, reused across repeated `.pcr` receipt verifications.
pub struct VerifiedWeightsBundle {
    pub file_sha256: [u8; 32],
    pub op: PrecomputedDualOperator,
}

impl VerifiedWeightsBundle {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, ReceiptVerifyError> {
        let min_len = PCRW_HEADER_LEN + PCRW_SCALARS_LEN + SHA256_LEN;
        if buf.len() < min_len {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_TRUNCATED_HEADER"));
        }
        if &buf[0..8] != PCRW_MAGIC {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_BAD_MAGIC"));
        }
        let version = read_u32_le(buf, 8)?;
        if version != PCRW_FORMAT_VERSION {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_UNSUPPORTED_VERSION"));
        }
        let d2 = read_u32_le(buf, 12)? as usize;
        let k = read_u32_le(buf, 16)? as usize;
        let r = read_u32_le(buf, 20)? as usize;
        let r_span = read_u32_le(buf, 24)? as usize;
        let n_heads = read_u32_le(buf, 28)? as usize;
        if d2 == 0 || k == 0 || n_heads == 0 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_ZERO_DIM"));
        }
        let header_payload_len = read_u64_le(buf, 32)?;
        let expected_payload_len = expected_pcrw_payload_len(d2, k, r, r_span, n_heads)
            .ok_or(ReceiptVerifyError::Corrupt("ERR_PCRW_PAYLOAD_OVERFLOW"))?;
        if header_payload_len != (expected_payload_len as u64) {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_PAYLOAD_LEN_MISMATCH"));
        }
        let expected_total = PCRW_HEADER_LEN
            .checked_add(expected_payload_len)
            .and_then(|n| n.checked_add(SHA256_LEN))
            .ok_or(ReceiptVerifyError::Corrupt("ERR_PCRW_TOTAL_OVERFLOW"))?;
        if buf.len() != expected_total {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCRW_EXACT_LEN_MISMATCH"));
        }

        let body_end = PCRW_HEADER_LEN + expected_payload_len;
        let mut claimed_body_sha = [0_u8; 32];
        claimed_body_sha.copy_from_slice(&buf[body_end..expected_total]);
        let computed_body_sha = sha256_bytes(&buf[..body_end]);
        if !constant_time_eq_32(&computed_body_sha, &claimed_body_sha) {
            return Err(ReceiptVerifyError::DigestMismatch(
                "ERR_PCRW_SHA256_MISMATCH",
            ));
        }

        let file_sha256 = sha256_bytes(buf);

        let mut cursor = PCRW_HEADER_LEN;
        let s = read_i64_le(buf, cursor)?;
        cursor += 8;
        let s_mah = read_i128_le(buf, cursor)?;
        cursor += 16;
        let s_span = read_i128_le(buf, cursor)?;
        cursor += 16;
        let q_step = read_i128_le(buf, cursor)?;
        cursor += 16;
        let eps_mah_sq = read_i128_le(buf, cursor)?;
        cursor += 16;
        let eps_iso_sq = read_i128_le(buf, cursor)?;
        cursor += 16;
        let eps_null_sq = read_i128_le(buf, cursor)?;
        cursor += 16;
        let eps_span_sq = read_i128_le(buf, cursor)?;
        cursor += 16;

        let q_len = d2 * k;
        let mut q_flat = Vec::with_capacity(q_len);
        for _ in 0..q_len {
            q_flat.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let w_len = r * k;
        let mut w_flat = Vec::with_capacity(w_len);
        for _ in 0..w_len {
            w_flat.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let ws_len = r_span * k;
        let mut w_span = Vec::with_capacity(ws_len);
        for _ in 0..ws_len {
            w_span.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let hk_len = n_heads * k;
        let mu_span_heads = if r_span == 0 {
            vec![0_i128; hk_len]
        } else {
            let mut mu = Vec::with_capacity(hk_len);
            for _ in 0..hk_len {
                mu.push(read_i128_le(buf, cursor)?);
                cursor += 16;
            }
            mu
        };
        let mut h_heads = Vec::with_capacity(hk_len);
        for _ in 0..hk_len {
            h_heads.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let gr_len = n_heads * r;
        let mut g_heads = Vec::with_capacity(gr_len);
        for _ in 0..gr_len {
            g_heads.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let mut tau_heads = Vec::with_capacity(n_heads);
        for _ in 0..n_heads {
            tau_heads.push(read_i128_le(buf, cursor)?);
            cursor += 16;
        }
        debug_assert_eq!(cursor, body_end);

        let op = PrecomputedDualOperator::build(
            d2,
            r,
            r_span,
            k,
            n_heads,
            s,
            s_mah,
            s_span,
            q_step,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            q_flat,
            w_flat,
            w_span,
            mu_span_heads,
            h_heads,
            g_heads,
            tau_heads,
        )
        .map_err(|e| match e {
            FastCertError::InvalidArg => ReceiptVerifyError::Corrupt("ERR_PCRW_INVALID_OPERATOR"),
            FastCertError::Overflow => ReceiptVerifyError::Overflow,
        })?;

        Ok(Self { file_sha256, op })
    }
}

// ---------------------------------------------------------------------------
// 4. Proof-Carrying Receipt (`.pcr`, magic `b"PLATPCR1"`)
// ---------------------------------------------------------------------------

/// Decoded `.pcr` receipt structure whose trailing SHA-256 integrity digest was checked (a digest anyone can recompute; it identifies no producer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedReceipt {
    pub mode: u8,
    pub overall_decision: u8,
    pub halted_slot: u32,
    pub d2: usize,
    pub k: usize,
    pub n_slots: usize,
    pub weights_sha256: [u8; 32],
    pub slot_decisions: Vec<u8>,
    pub z2_slots: Vec<i64>,
    pub claimed_codes: Vec<i128>,
    pub receipt_sha256: [u8; 32],
}

#[inline]
pub fn expected_pcr_payload_len(d2: usize, k: usize, n_slots: usize) -> Option<usize> {
    let z_bytes = n_slots.checked_mul(d2)?.checked_mul(8)?;
    let code_bytes = n_slots.checked_mul(k)?.checked_mul(16)?;
    n_slots.checked_add(z_bytes)?.checked_add(code_bytes)
}

/// Encode a `.pcr` receipt from explicit header/payload fields and compute trailing SHA-256.
#[allow(clippy::too_many_arguments)]
pub fn encode_receipt_pcr_raw(
    mode: u8,
    overall_decision: u8,
    halted_slot: u32,
    d2: usize,
    k: usize,
    n_slots: usize,
    weights_sha256: &[u8; 32],
    slot_decisions: &[u8],
    z2_slots: &[i64],
    claimed_codes: &[i128],
) -> Result<Vec<u8>, ReceiptVerifyError> {
    if d2 == 0 || k == 0 || n_slots == 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_ZERO_DIM"));
    }
    if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_MODE"));
    }
    if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_SINGLE_SLOT_COUNT"));
    }
    let d2_u32 =
        u32::try_from(d2).map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR_DIM_U32_OVERFLOW"))?;
    let k_u32 =
        u32::try_from(k).map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR_DIM_U32_OVERFLOW"))?;
    let ns_u32 = u32::try_from(n_slots)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR_DIM_U32_OVERFLOW"))?;

    let payload_len = expected_pcr_payload_len(d2, k, n_slots)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_PAYLOAD_OVERFLOW"))?;
    if slot_decisions.len() != n_slots
        || z2_slots.len() != n_slots * d2
        || claimed_codes.len() != n_slots * k
    {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_SLICE_LEN_MISMATCH"));
    }

    let total_len = PCR_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(SHA256_LEN))
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_TOTAL_OVERFLOW"))?;
    let mut out = Vec::with_capacity(total_len);

    // 72-byte header
    out.extend_from_slice(PCR_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION_V1.to_le_bytes());
    out.push(mode);
    out.push(overall_decision);
    out.extend_from_slice(&0_u16.to_le_bytes()); // reserved = 0
    out.extend_from_slice(&halted_slot.to_le_bytes());
    out.extend_from_slice(&d2_u32.to_le_bytes());
    out.extend_from_slice(&k_u32.to_le_bytes());
    out.extend_from_slice(&ns_u32.to_le_bytes());
    out.extend_from_slice(&(payload_len as u64).to_le_bytes());
    out.extend_from_slice(weights_sha256);
    debug_assert_eq!(out.len(), PCR_HEADER_LEN);

    out.extend_from_slice(slot_decisions);
    for &z in z2_slots {
        out.extend_from_slice(&z.to_le_bytes());
    }
    for &c in claimed_codes {
        out.extend_from_slice(&c.to_le_bytes());
    }
    debug_assert_eq!(out.len(), PCR_HEADER_LEN + payload_len);

    let receipt_sha = sha256_bytes(&out);
    out.extend_from_slice(&receipt_sha);
    Ok(out)
}

/// Mint a canonical single-slot 4-regime `.pcr` receipt from a verified `.pcrw` bundle and `z2`.
pub fn mint_single_slot_receipt_pcr(
    weights: &VerifiedWeightsBundle,
    z2: &[i64],
) -> Result<Vec<u8>, ReceiptVerifyError> {
    let d2 = weights.op.d2();
    let k = weights.op.k();
    if z2.len() != d2 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_Z2_DIM_MISMATCH"));
    }
    let outcome = weights.op.evaluate_head(0, z2).map_err(|e| match e {
        FastCertError::InvalidArg => ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG"),
        FastCertError::Overflow => ReceiptVerifyError::Overflow,
    })?;
    let (tag, code) = outcome_to_tag_and_code(outcome, k);
    let halted_slot = if tag == SLOT_DECISION_PASS_QUANTIZED {
        NO_HALTED_SLOT
    } else {
        0
    };
    encode_receipt_pcr_raw(
        PCR_MODE_SINGLE_SLOT,
        tag,
        halted_slot,
        d2,
        k,
        1,
        &weights.file_sha256,
        &[tag],
        z2,
        &code,
    )
}

/// Mint a canonical multi-slot (`L_lat`) `.pcr` receipt from a verified `.pcrw` bundle and `z2_slots`.
pub fn mint_multislot_receipt_pcr(
    weights: &VerifiedWeightsBundle,
    n_slots: usize,
    z2_slots: &[i64],
) -> Result<Vec<u8>, ReceiptVerifyError> {
    let d2 = weights.op.d2();
    let k = weights.op.k();
    let nh = weights.op.n_heads();
    if n_slots == 0 || z2_slots.len() != n_slots.saturating_mul(d2) {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_MULTISLOT_DIM"));
    }
    if nh != n_slots && nh != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_HEAD_COUNT_MISMATCH"));
    }

    let mut slot_decisions = vec![SLOT_DECISION_UNEVALUATED; n_slots];
    let mut claimed_codes = vec![0_i128; n_slots * k];
    let mut halted_at: Option<u32> = None;

    for slot_idx in 0..n_slots {
        let head_idx = if nh == 1 { 0 } else { slot_idx };
        let z_row = &z2_slots[slot_idx * d2..(slot_idx + 1) * d2];
        let outcome = weights
            .op
            .evaluate_head(head_idx, z_row)
            .map_err(|e| match e {
                FastCertError::InvalidArg => {
                    ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                }
                FastCertError::Overflow => ReceiptVerifyError::Overflow,
            })?;
        let (tag, code) = outcome_to_tag_and_code(outcome, k);
        slot_decisions[slot_idx] = tag;
        if tag == SLOT_DECISION_PASS_QUANTIZED {
            claimed_codes[slot_idx * k..(slot_idx + 1) * k].copy_from_slice(&code);
        } else {
            halted_at = Some(slot_idx as u32);
            break;
        }
    }

    let (overall, halted_slot) = match halted_at {
        None => (MULTI_OVERALL_PASS_PACKET, NO_HALTED_SLOT),
        Some(idx) => (MULTI_OVERALL_HALTED_SLOT, idx),
    };
    encode_receipt_pcr_raw(
        PCR_MODE_MULTISLOT,
        overall,
        halted_slot,
        d2,
        k,
        n_slots,
        &weights.file_sha256,
        &slot_decisions,
        z2_slots,
        &claimed_codes,
    )
}

impl DecodedReceipt {
    /// Strict little-endian decode + trailing SHA-256 verification.
    pub fn from_bytes_verified_sha(buf: &[u8]) -> Result<Self, ReceiptVerifyError> {
        if buf.len() > MAX_STREAM_FRAME_BYTES {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_FRAME_TOO_LARGE"));
        }
        let min_len = PCR_HEADER_LEN + SHA256_LEN;
        if buf.len() < min_len {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_TRUNCATED_HEADER"));
        }
        if &buf[0..8] != PCR_MAGIC {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_BAD_MAGIC"));
        }
        let version = read_u32_le(buf, 8)?;
        if version != FORMAT_VERSION_V1 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSUPPORTED_VERSION"));
        }
        let mode = buf[12];
        let overall_decision = buf[13];
        let reserved = u16::from_le_bytes([buf[14], buf[15]]);
        if reserved != 0 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_NONZERO_RESERVED"));
        }
        let halted_slot = read_u32_le(buf, 16)?;
        let d2 = read_u32_le(buf, 20)? as usize;
        let k = read_u32_le(buf, 24)? as usize;
        let n_slots = read_u32_le(buf, 28)? as usize;
        if d2 == 0 || k == 0 || n_slots == 0 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_ZERO_DIM"));
        }
        if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_MODE"));
        }
        if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_SINGLE_SLOT_COUNT"));
        }
        if n_slots > MAX_PCR_SLOTS {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_DIM_MISMATCH"));
        }

        let header_payload_len = read_u64_le(buf, 32)?;
        let expected_payload_len = expected_pcr_payload_len(d2, k, n_slots)
            .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_PAYLOAD_OVERFLOW"))?;
        if header_payload_len != (expected_payload_len as u64) {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_PAYLOAD_LEN_MISMATCH"));
        }
        let expected_total = PCR_HEADER_LEN
            .checked_add(expected_payload_len)
            .and_then(|n| n.checked_add(SHA256_LEN))
            .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_TOTAL_OVERFLOW"))?;
        if buf.len() != expected_total {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_EXACT_LEN_MISMATCH"));
        }

        let body_end = PCR_HEADER_LEN + expected_payload_len;
        let mut receipt_sha256 = [0_u8; 32];
        receipt_sha256.copy_from_slice(&buf[body_end..expected_total]);
        let computed_sha = sha256_bytes(&buf[..body_end]);
        if !constant_time_eq_32(&computed_sha, &receipt_sha256) {
            return Err(ReceiptVerifyError::DigestMismatch(
                "ERR_PCR_SHA256_MISMATCH",
            ));
        }

        if mode == PCR_MODE_SINGLE_SLOT && overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_DECISION_TAG"));
        }
        if mode == PCR_MODE_MULTISLOT && overall_decision > MULTI_OVERALL_HALTED_SLOT {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_MULTI_TAG"));
        }

        let mut weights_sha256 = [0_u8; 32];
        weights_sha256.copy_from_slice(&buf[40..72]);

        let mut cursor = PCR_HEADER_LEN;
        let slot_decisions = buf[cursor..cursor + n_slots].to_vec();
        cursor += n_slots;
        for &sd in &slot_decisions {
            if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT && sd != SLOT_DECISION_UNEVALUATED {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_SLOT_TAG"));
            }
        }

        let z_count = n_slots * d2;
        let mut z2_slots = Vec::with_capacity(z_count);
        for _ in 0..z_count {
            z2_slots.push(read_i64_le(buf, cursor)?);
            cursor += 8;
        }
        let code_count = n_slots * k;
        let mut claimed_codes = Vec::with_capacity(code_count);
        for _ in 0..code_count {
            claimed_codes.push(read_i128_le(buf, cursor)?);
            cursor += 16;
        }
        debug_assert_eq!(cursor, body_end);

        Ok(Self {
            mode,
            overall_decision,
            halted_slot,
            d2,
            k,
            n_slots,
            weights_sha256,
            slot_decisions,
            z2_slots,
            claimed_codes,
            receipt_sha256,
        })
    }
}

/// Summary returned upon successful `.pcr` (`PLATPCR1` or `PLATPCR2`) receipt verification.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedReceiptSummary {
    pub format_version: u32,
    pub mode_str: &'static str,
    pub decision: &'static str,
    pub halted_slot: Option<usize>,
    pub n_slots: usize,
    pub d2: usize,
    pub k: usize,
    pub epoch_id: u64,
    pub ed25519_verified: bool,
    pub producer_pubkey: Option<[u8; 32]>,
    pub producer_pubkey_hex: Option<String>,
    pub spoke_id: Option<String>,
    pub slot_decisions: Vec<&'static str>,
    pub code: Option<Vec<i128>>,
    pub packet: Option<Vec<Vec<i128>>>,
    pub weights_sha256_hex: String,
    pub receipt_sha256_hex: String,
    pub verify_kernel_us: f64,
    pub verify_with_sha256_us: f64,
}

/// Core commitment check (fixed-length 32-byte comparison of public digests) + exact `i128` + `u256`/`u512` replay kernel.
pub fn verify_decoded_receipt_kernel(
    weights: &VerifiedWeightsBundle,
    receipt: &DecodedReceipt,
) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
    let t_kernel = Instant::now();

    if !constant_time_eq_32(&receipt.weights_sha256, &weights.file_sha256) {
        return Err(ReceiptVerifyError::WeightsCommitmentMismatch);
    }
    if receipt.d2 != weights.op.d2() || receipt.k != weights.op.k() {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_WEIGHTS_DIM_MISMATCH"));
    }

    let k = receipt.k;
    let d2 = receipt.d2;

    if receipt.mode == PCR_MODE_SINGLE_SLOT {
        let outcome = weights
            .op
            .evaluate_head(0, &receipt.z2_slots)
            .map_err(|e| match e {
                FastCertError::InvalidArg => {
                    ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                }
                FastCertError::Overflow => ReceiptVerifyError::Overflow,
            })?;
        let (expected_tag, expected_code) = outcome_to_tag_and_code(outcome, k);
        let expected_halted = if expected_tag == SLOT_DECISION_PASS_QUANTIZED {
            NO_HALTED_SLOT
        } else {
            0
        };
        if receipt.overall_decision != expected_tag
            || receipt.slot_decisions[0] != expected_tag
            || receipt.halted_slot != expected_halted
            || receipt.claimed_codes != expected_code
        {
            return Err(ReceiptVerifyError::DecisionMismatch(
                "ERR_PCR_DECISION_OR_CODE_MISMATCH",
            ));
        }

        let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
        let dec_name = slot_decision_name(expected_tag);
        let code_opt = if expected_tag == SLOT_DECISION_PASS_QUANTIZED {
            Some(expected_code)
        } else {
            None
        };
        return Ok(VerifiedReceiptSummary {
            format_version: FORMAT_VERSION_V1,
            mode_str: "single_slot",
            decision: dec_name,
            halted_slot: if expected_halted == NO_HALTED_SLOT {
                None
            } else {
                Some(0)
            },
            n_slots: 1,
            d2,
            k,
            epoch_id: 0,
            ed25519_verified: false,
            producer_pubkey: None,
            producer_pubkey_hex: None,
            spoke_id: None,
            slot_decisions: vec![dec_name],
            code: code_opt,
            packet: None,
            weights_sha256_hex: hex_encode_32(&weights.file_sha256),
            receipt_sha256_hex: hex_encode_32(&receipt.receipt_sha256),
            verify_kernel_us: kernel_us,
            verify_with_sha256_us: kernel_us,
        });
    }

    // Multi-slot mode (`mode == PCR_MODE_MULTISLOT`)
    let nh = weights.op.n_heads();
    if nh != receipt.n_slots && nh != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_HEAD_COUNT_MISMATCH"));
    }

    let mut expected_slot_tags = vec![SLOT_DECISION_UNEVALUATED; receipt.n_slots];
    let mut expected_codes = vec![0_i128; receipt.n_slots * k];
    let mut packet_rows: Vec<Vec<i128>> = Vec::with_capacity(receipt.n_slots);
    let mut halted_at: Option<usize> = None;

    for slot_idx in 0..receipt.n_slots {
        let head_idx = if nh == 1 { 0 } else { slot_idx };
        let z_row = &receipt.z2_slots[slot_idx * d2..(slot_idx + 1) * d2];
        let outcome = weights
            .op
            .evaluate_head(head_idx, z_row)
            .map_err(|e| match e {
                FastCertError::InvalidArg => {
                    ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                }
                FastCertError::Overflow => ReceiptVerifyError::Overflow,
            })?;
        let (tag, code) = outcome_to_tag_and_code(outcome, k);
        expected_slot_tags[slot_idx] = tag;
        if tag == SLOT_DECISION_PASS_QUANTIZED {
            expected_codes[slot_idx * k..(slot_idx + 1) * k].copy_from_slice(&code);
            packet_rows.push(code);
        } else {
            halted_at = Some(slot_idx);
            break;
        }
    }

    let (expected_overall, expected_halted) = match halted_at {
        None => (MULTI_OVERALL_PASS_PACKET, NO_HALTED_SLOT),
        Some(idx) => (MULTI_OVERALL_HALTED_SLOT, idx as u32),
    };
    if receipt.overall_decision != expected_overall
        || receipt.halted_slot != expected_halted
        || receipt.slot_decisions != expected_slot_tags
        || receipt.claimed_codes != expected_codes
    {
        return Err(ReceiptVerifyError::DecisionMismatch(
            "ERR_PCR_MULTISLOT_DECISION_MISMATCH",
        ));
    }

    let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
    let slot_names: Vec<&'static str> = expected_slot_tags
        .iter()
        .map(|&t| slot_decision_name(t))
        .collect();
    let (dec_str, pkt_opt) = match halted_at {
        None => ("PassPacket", Some(packet_rows)),
        Some(_) => ("HaltedSlot", None),
    };
    Ok(VerifiedReceiptSummary {
        format_version: FORMAT_VERSION_V1,
        mode_str: "multislot",
        decision: dec_str,
        halted_slot: halted_at,
        n_slots: receipt.n_slots,
        d2,
        k,
        epoch_id: 0,
        ed25519_verified: false,
        producer_pubkey: None,
        producer_pubkey_hex: None,
        spoke_id: None,
        slot_decisions: slot_names,
        code: None,
        packet: pkt_opt,
        weights_sha256_hex: hex_encode_32(&weights.file_sha256),
        receipt_sha256_hex: hex_encode_32(&receipt.receipt_sha256),
        verify_kernel_us: kernel_us,
        verify_with_sha256_us: kernel_us,
    })
}

/// Decode, check trailing SHA-256, check `weights_sha256`, and replay exact arithmetic.
pub fn verify_receipt_bytes_timed(
    weights: &VerifiedWeightsBundle,
    pcr_bytes: &[u8],
) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
    let t_total = Instant::now();
    let decoded = DecodedReceipt::from_bytes_verified_sha(pcr_bytes)?;
    let mut summary = verify_decoded_receipt_kernel(weights, &decoded)?;
    summary.verify_with_sha256_us = t_total.elapsed().as_secs_f64() * 1e6;
    Ok(summary)
}

// ---------------------------------------------------------------------------
// 4B. Canonical Zigzag-LEB128 Varints & Signed `PLATPCR2` (`.pcr v2`) Protocol
// ---------------------------------------------------------------------------

/// Bijective zigzag mapping `i64 -> u64` (`0 -> 0, -1 -> 1, 1 -> 2, i64::MIN -> u64::MAX`).
#[inline(always)]
pub fn zigzag_encode_i64(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

/// Bijective inverse zigzag mapping `u64 -> i64`.
#[inline(always)]
pub fn zigzag_decode_u64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

/// Bijective zigzag mapping `i128 -> u128`.
#[inline(always)]
pub fn zigzag_encode_i128(x: i128) -> u128 {
    ((x as u128) << 1) ^ ((x >> 127) as u128)
}

/// Bijective inverse zigzag mapping `u128 -> i128`.
#[inline(always)]
pub fn zigzag_decode_u128(u: u128) -> i128 {
    ((u >> 1) as i128) ^ (-((u & 1) as i128))
}

/// Encode `x: i64` as canonical `1..=10`-byte zigzag-LEB128 (`byte10 <= 0x01`, zero overlong padding).
#[inline]
pub fn encode_zigzag_leb128_i64(x: i64, out: &mut Vec<u8>) {
    let mut u = zigzag_encode_i64(x);
    while u >= 0x80 {
        out.push(((u as u8) & 0x7F) | 0x80);
        u >>= 7;
    }
    out.push(u as u8);
}

/// Decode canonical `1..=10`-byte zigzag-LEB128 `i64` at `offset`.
///
/// Rejects truncated inputs, `> 10`-byte varints, 10th-byte overflow bits (`byte10 > 0x01`),
/// and non-minimal overlong encodings with trailing `0x00`.
#[inline]
pub fn decode_zigzag_leb128_i64(
    buf: &[u8],
    offset: usize,
) -> Result<(i64, usize), ReceiptVerifyError> {
    let len = buf.len();
    if offset >= len {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_VARINT"));
    }
    let b0 = buf[offset];
    if (b0 & 0x80) == 0 {
        return Ok((zigzag_decode_u64(b0 as u64), offset + 1));
    }
    if offset + 1 < len {
        let b1 = buf[offset + 1];
        if (b1 & 0x80) == 0 {
            if b1 == 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NONCANONICAL_VARINT"));
            }
            let acc = ((b0 & 0x7F) as u64) | ((b1 as u64) << 7);
            return Ok((zigzag_decode_u64(acc), offset + 2));
        }
    }

    let mut acc: u64 = 0;
    for idx in 0..10usize {
        let pos = offset
            .checked_add(idx)
            .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
        if pos >= len {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_VARINT"));
        }
        let byte = buf[pos];
        if idx == 9 {
            if (byte & 0x80) != 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_VARINT_OVERFLOW_LEN"));
            }
            if byte > 0x01 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_VARINT_OVERFLOW_BITS"));
            }
        }
        if (byte & 0x80) == 0 {
            if idx > 0 && byte == 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NONCANONICAL_VARINT"));
            }
            acc |= ((byte & 0x7F) as u64) << (7 * idx);
            return Ok((zigzag_decode_u64(acc), pos + 1));
        }
        acc |= ((byte & 0x7F) as u64) << (7 * idx);
    }
    Err(ReceiptVerifyError::Corrupt("ERR_PCR2_VARINT_OVERFLOW_LEN"))
}

/// Encode `x: i128` as canonical `1..=19`-byte zigzag-LEB128 (`byte19 <= 0x03`, zero overlong padding).
#[inline]
pub fn encode_zigzag_leb128_i128(x: i128, out: &mut Vec<u8>) {
    let mut u = zigzag_encode_i128(x);
    while u >= 0x80 {
        out.push(((u as u8) & 0x7F) | 0x80);
        u >>= 7;
    }
    out.push(u as u8);
}

/// Decode canonical `1..=19`-byte zigzag-LEB128 `i128` at `offset`.
#[inline]
pub fn decode_zigzag_leb128_i128(
    buf: &[u8],
    offset: usize,
) -> Result<(i128, usize), ReceiptVerifyError> {
    let len = buf.len();
    if offset >= len {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_VARINT"));
    }
    let b0 = buf[offset];
    if (b0 & 0x80) == 0 {
        return Ok((zigzag_decode_u128(b0 as u128), offset + 1));
    }

    let mut acc: u128 = 0;
    for idx in 0..19usize {
        let pos = offset
            .checked_add(idx)
            .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
        if pos >= len {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_VARINT"));
        }
        let byte = buf[pos];
        if idx == 18 {
            if (byte & 0x80) != 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_VARINT128_OVERFLOW_LEN"));
            }
            if byte > 0x03 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_VARINT128_OVERFLOW_BITS"));
            }
        }
        if (byte & 0x80) == 0 {
            if idx > 0 && byte == 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NONCANONICAL_VARINT"));
            }
            acc |= ((byte & 0x7F) as u128) << (7 * idx);
            return Ok((zigzag_decode_u128(acc), pos + 1));
        }
        acc |= ((byte & 0x7F) as u128) << (7 * idx);
    }
    Err(ReceiptVerifyError::Corrupt(
        "ERR_PCR2_VARINT128_OVERFLOW_LEN",
    ))
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn build_pcr2_sig_prefix(
    weights_sha256: &[u8; 32],
    epoch_id: u64,
    mode: u8,
    overall_decision: u8,
    halted_slot: u32,
    d2_u32: u32,
    k_u32: u32,
    ns_u32: u32,
) -> [u8; 74] {
    let mut prefix = [0_u8; 74];
    prefix[0..16].copy_from_slice(PCR2_SIG_DOMAIN);
    prefix[16..48].copy_from_slice(weights_sha256);
    prefix[48..56].copy_from_slice(&epoch_id.to_le_bytes());
    prefix[56] = mode;
    prefix[57] = overall_decision;
    prefix[58..62].copy_from_slice(&halted_slot.to_le_bytes());
    prefix[62..66].copy_from_slice(&d2_u32.to_le_bytes());
    prefix[66..70].copy_from_slice(&k_u32.to_le_bytes());
    prefix[70..74].copy_from_slice(&ns_u32.to_le_bytes());
    prefix
}

/// Optional signature and epoch policy for `.pcr` / `.pcr v2` verification. With `required_pubkey: None` a signed receipt is checked only against the key it carries, which shows self-consistency and not who produced it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReceiptVerifyPolicy {
    pub required_pubkey: Option<[u8; 32]>,
    pub min_epoch: u64,
}

/// Decoded `PLATPCR2` receipt structure whose SHA-256 trailer, epoch floor and (when signed) Ed25519 signature were checked under the caller's policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedReceiptV2 {
    pub mode: u8,
    pub overall_decision: u8,
    pub auth_flags: u8,
    pub halted_slot: u32,
    pub d2: usize,
    pub k: usize,
    pub n_slots: usize,
    pub epoch_id: u64,
    pub weights_sha256: [u8; 32],
    pub producer_pubkey: [u8; 32],
    pub ed25519_sig: [u8; 64],
    pub slot_decisions: Vec<u8>,
    pub z2_slots: Vec<i64>,
    pub claimed_codes: Vec<i128>,
    pub receipt_sha256: [u8; 32],
}

/// Encode a `PLATPCR2` receipt (optionally Ed25519-signed with `signing_seed`) and trailing SHA-256.
#[allow(clippy::too_many_arguments)]
pub fn encode_receipt_pcr_v2_raw(
    mode: u8,
    overall_decision: u8,
    halted_slot: u32,
    d2: usize,
    k: usize,
    n_slots: usize,
    epoch_id: u64,
    weights_sha256: &[u8; 32],
    signing_seed: Option<&[u8; 32]>,
    slot_decisions: &[u8],
    z2_slots: &[i64],
    claimed_codes: &[i128],
) -> Result<Vec<u8>, ReceiptVerifyError> {
    if d2 == 0 || k == 0 || n_slots == 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_ZERO_DIM"));
    }
    if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_MODE"));
    }
    if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SINGLE_SLOT_COUNT"));
    }
    let d2_u32 = u32::try_from(d2)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_U32_OVERFLOW"))?;
    let k_u32 = u32::try_from(k)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_U32_OVERFLOW"))?;
    let ns_u32 = u32::try_from(n_slots)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_U32_OVERFLOW"))?;

    let z_len = n_slots
        .checked_mul(d2)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_PAYLOAD_OVERFLOW"))?;
    let c_len = n_slots
        .checked_mul(k)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_PAYLOAD_OVERFLOW"))?;
    if slot_decisions.len() != n_slots || z2_slots.len() != z_len || claimed_codes.len() != c_len {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SLICE_LEN_MISMATCH"));
    }

    let mut payload = Vec::with_capacity(n_slots + z_len * 2 + c_len * 2);
    payload.extend_from_slice(slot_decisions);
    for &z in z2_slots {
        encode_zigzag_leb128_i64(z, &mut payload);
    }
    for &c in claimed_codes {
        encode_zigzag_leb128_i128(c, &mut payload);
    }
    let payload_len = payload.len();

    let (auth_flags, pubkey, sig) = match signing_seed {
        None => (PCR2_AUTH_UNSIGNED, [0_u8; 32], [0_u8; 64]),
        Some(seed) => {
            let pk = ed25519_pubkey_from_seed(seed);
            let sig_prefix = build_pcr2_sig_prefix(
                weights_sha256,
                epoch_id,
                mode,
                overall_decision,
                halted_slot,
                d2_u32,
                k_u32,
                ns_u32,
            );
            let signature = ed25519_sign_slices(seed, &[&sig_prefix, &payload]);
            (PCR2_AUTH_ED25519, pk, signature)
        }
    };

    let total_len = PCR2_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(SHA256_LEN))
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_TOTAL_OVERFLOW"))?;
    let mut out = Vec::with_capacity(total_len);

    // 176-byte little-endian header
    out.extend_from_slice(PCR2_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
    out.push(mode);
    out.push(overall_decision);
    out.push(auth_flags);
    out.push(0_u8); // reserved = 0
    out.extend_from_slice(&halted_slot.to_le_bytes());
    out.extend_from_slice(&d2_u32.to_le_bytes());
    out.extend_from_slice(&k_u32.to_le_bytes());
    out.extend_from_slice(&ns_u32.to_le_bytes());
    out.extend_from_slice(&(payload_len as u64).to_le_bytes());
    out.extend_from_slice(&epoch_id.to_le_bytes());
    out.extend_from_slice(weights_sha256);
    out.extend_from_slice(&pubkey);
    out.extend_from_slice(&sig);
    debug_assert_eq!(out.len(), PCR2_HEADER_LEN);

    out.extend_from_slice(&payload);
    let receipt_sha = sha256_bytes(&out);
    out.extend_from_slice(&receipt_sha);
    Ok(out)
}

/// Mint a canonical single-slot `PLATPCR2` receipt from verified `.pcrw` weights and `z2`.
pub fn mint_single_slot_receipt_pcr_v2(
    weights: &VerifiedWeightsBundle,
    z2: &[i64],
    epoch_id: u64,
    signing_seed: Option<&[u8; 32]>,
) -> Result<Vec<u8>, ReceiptVerifyError> {
    let d2 = weights.op.d2();
    let k = weights.op.k();
    if z2.len() != d2 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_Z2_DIM_MISMATCH"));
    }
    let outcome = weights.op.evaluate_head(0, z2).map_err(|e| match e {
        FastCertError::InvalidArg => ReceiptVerifyError::Corrupt("ERR_PCR2_EVAL_INVALID_ARG"),
        FastCertError::Overflow => ReceiptVerifyError::Overflow,
    })?;
    let (tag, code) = outcome_to_tag_and_code(outcome, k);
    let halted_slot = if tag == SLOT_DECISION_PASS_QUANTIZED {
        NO_HALTED_SLOT
    } else {
        0
    };
    encode_receipt_pcr_v2_raw(
        PCR_MODE_SINGLE_SLOT,
        tag,
        halted_slot,
        d2,
        k,
        1,
        epoch_id,
        &weights.file_sha256,
        signing_seed,
        &[tag],
        z2,
        &code,
    )
}

/// Mint a canonical multi-slot (`L_lat`) `PLATPCR2` receipt from verified `.pcrw` weights and `z2_slots`.
pub fn mint_multislot_receipt_pcr_v2(
    weights: &VerifiedWeightsBundle,
    n_slots: usize,
    z2_slots: &[i64],
    epoch_id: u64,
    signing_seed: Option<&[u8; 32]>,
) -> Result<Vec<u8>, ReceiptVerifyError> {
    let d2 = weights.op.d2();
    let k = weights.op.k();
    let nh = weights.op.n_heads();
    if n_slots == 0 || z2_slots.len() != n_slots.saturating_mul(d2) {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_MULTISLOT_DIM"));
    }
    if nh != n_slots && nh != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_HEAD_COUNT_MISMATCH"));
    }

    let mut slot_decisions = vec![SLOT_DECISION_UNEVALUATED; n_slots];
    let mut claimed_codes = vec![0_i128; n_slots * k];
    let mut halted_at: Option<u32> = None;

    for slot_idx in 0..n_slots {
        let head_idx = if nh == 1 { 0 } else { slot_idx };
        let z_row = &z2_slots[slot_idx * d2..(slot_idx + 1) * d2];
        let outcome = weights
            .op
            .evaluate_head(head_idx, z_row)
            .map_err(|e| match e {
                FastCertError::InvalidArg => {
                    ReceiptVerifyError::Corrupt("ERR_PCR2_EVAL_INVALID_ARG")
                }
                FastCertError::Overflow => ReceiptVerifyError::Overflow,
            })?;
        let (tag, code) = outcome_to_tag_and_code(outcome, k);
        slot_decisions[slot_idx] = tag;
        if tag == SLOT_DECISION_PASS_QUANTIZED {
            claimed_codes[slot_idx * k..(slot_idx + 1) * k].copy_from_slice(&code);
        } else {
            halted_at = Some(slot_idx as u32);
            break;
        }
    }

    let (overall, halted_slot) = match halted_at {
        None => (MULTI_OVERALL_PASS_PACKET, NO_HALTED_SLOT),
        Some(idx) => (MULTI_OVERALL_HALTED_SLOT, idx),
    };
    encode_receipt_pcr_v2_raw(
        PCR_MODE_MULTISLOT,
        overall,
        halted_slot,
        d2,
        k,
        n_slots,
        epoch_id,
        &weights.file_sha256,
        signing_seed,
        &slot_decisions,
        z2_slots,
        &claimed_codes,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_pcr2_into_buffers(
    buf: &[u8],
    policy: &ReceiptVerifyPolicy,
    expected_weights: Option<&VerifiedWeightsBundle>,
    slot_decisions_out: &mut Vec<u8>,
    z2_slots_out: &mut Vec<i64>,
    claimed_codes_out: &mut Vec<i128>,
) -> Result<
    (
        u8,
        u8,
        u8,
        u32,
        usize,
        usize,
        usize,
        u64,
        [u8; 32],
        [u8; 32],
        [u8; 64],
        [u8; 32],
    ),
    ReceiptVerifyError,
> {
    if buf.len() > MAX_STREAM_FRAME_BYTES {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_FRAME_TOO_LARGE"));
    }
    let min_len = PCR2_HEADER_LEN + SHA256_LEN;
    if buf.len() < min_len {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_HEADER"));
    }
    if &buf[0..8] != PCR2_MAGIC {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_BAD_MAGIC"));
    }
    let version = read_u32_le(buf, 8)?;
    if version != FORMAT_VERSION_V2 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_UNSUPPORTED_VERSION"));
    }
    let mode = buf[12];
    let overall_decision = buf[13];
    let auth_flags = buf[14];
    let reserved = buf[15];
    if reserved != 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NONZERO_RESERVED"));
    }
    if auth_flags != PCR2_AUTH_UNSIGNED && auth_flags != PCR2_AUTH_ED25519 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_AUTH_FLAGS"));
    }

    let halted_slot = read_u32_le(buf, 16)?;
    let d2_u32 = read_u32_le(buf, 20)?;
    let k_u32 = read_u32_le(buf, 24)?;
    let ns_u32 = read_u32_le(buf, 28)?;
    let d2 = d2_u32 as usize;
    let k = k_u32 as usize;
    let n_slots = ns_u32 as usize;
    if d2 == 0 || k == 0 || n_slots == 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_ZERO_DIM"));
    }
    if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_MODE"));
    }
    if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SINGLE_SLOT_COUNT"));
    }

    let header_payload_len_u64 = read_u64_le(buf, 32)?;
    let payload_len = usize::try_from(header_payload_len_u64)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR2_PAYLOAD_OVERFLOW"))?;
    let expected_total = PCR2_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(SHA256_LEN))
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_TOTAL_OVERFLOW"))?;
    if buf.len() != expected_total {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_EXACT_LEN_MISMATCH"));
    }

    let body_end = PCR2_HEADER_LEN + payload_len;
    let mut receipt_sha256 = [0_u8; 32];
    receipt_sha256.copy_from_slice(&buf[body_end..expected_total]);
    let computed_sha = sha256_bytes(&buf[..body_end]);
    if !constant_time_eq_32(&computed_sha, &receipt_sha256) {
        return Err(ReceiptVerifyError::DigestMismatch(
            "ERR_PCR2_SHA256_MISMATCH",
        ));
    }

    if mode == PCR_MODE_SINGLE_SLOT && overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_DECISION_TAG"));
    }
    if mode == PCR_MODE_MULTISLOT && overall_decision > MULTI_OVERALL_HALTED_SLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_MULTI_TAG"));
    }

    let epoch_id = read_u64_le(buf, 40)?;
    if epoch_id < policy.min_epoch {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_STALE_EPOCH"));
    }

    let mut weights_sha256 = [0_u8; 32];
    weights_sha256.copy_from_slice(&buf[48..80]);
    let mut producer_pubkey = [0_u8; 32];
    producer_pubkey.copy_from_slice(&buf[80..112]);
    let mut ed25519_sig = [0_u8; 64];
    ed25519_sig.copy_from_slice(&buf[112..176]);

    let payload_slice = &buf[PCR2_HEADER_LEN..body_end];
    if auth_flags == PCR2_AUTH_UNSIGNED {
        if producer_pubkey != [0_u8; 32] || ed25519_sig != [0_u8; 64] {
            return Err(ReceiptVerifyError::Corrupt(
                "ERR_PCR2_UNSIGNED_NONZERO_AUTH",
            ));
        }
        if let Some(ref req_pk) = policy.required_pubkey {
            if is_small_order_pubkey(req_pk) {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
            }
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_MISSING_SIGNATURE"));
        }
    } else {
        if is_small_order_pubkey(&producer_pubkey) {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
        }
        if let Some(ref req_pk) = policy.required_pubkey {
            if is_small_order_pubkey(req_pk) {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
            }
            if !constant_time_eq_32(&producer_pubkey, req_pk) {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_PUBKEY_MISMATCH"));
            }
        }
        let sig_prefix = build_pcr2_sig_prefix(
            &weights_sha256,
            epoch_id,
            mode,
            overall_decision,
            halted_slot,
            d2_u32,
            k_u32,
            ns_u32,
        );
        if !ed25519_verify_strict_slices(
            &producer_pubkey,
            &[&sig_prefix, payload_slice],
            &ed25519_sig,
        ) {
            return Err(ReceiptVerifyError::DigestMismatch(
                "ERR_PCR2_ED25519_VERIFY_FAILED",
            ));
        }
    }

    if let Some(w) = expected_weights {
        if !constant_time_eq_32(&weights_sha256, &w.file_sha256) {
            return Err(ReceiptVerifyError::WeightsCommitmentMismatch);
        }
        if d2 != w.op.d2() || k != w.op.k() {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"));
        }
    }
    if n_slots > MAX_PCR_SLOTS {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"));
    }

    let z_count = n_slots
        .checked_mul(d2)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"))?;
    let code_count = n_slots
        .checked_mul(k)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"))?;

    let sd_end = PCR2_HEADER_LEN
        .checked_add(n_slots)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
    if sd_end > body_end {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_PAYLOAD"));
    }
    let rem_body = body_end.saturating_sub(sd_end);
    if z_count > rem_body
        || code_count > rem_body
        || z_count.saturating_add(code_count) > rem_body
    {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_PAYLOAD"));
    }
    slot_decisions_out.clear();
    slot_decisions_out.extend_from_slice(&buf[PCR2_HEADER_LEN..sd_end]);
    for &sd in slot_decisions_out.iter() {
        if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT && sd != SLOT_DECISION_UNEVALUATED {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_SLOT_TAG"));
        }
    }

    let body = &buf[..body_end];
    let mut cursor = sd_end;
    z2_slots_out.resize(z_count, 0_i64);
    let mut z_idx = 0usize;
    while z_idx + 16 <= z_count && cursor + 16 <= body_end {
        let s = &body[cursor..cursor + 16];
        let w0 = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let w1 = u64::from_le_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
            let dst = &mut z2_slots_out[z_idx..z_idx + 16];
            dst[0] = zigzag_decode_u64(s[0] as u64);
            dst[1] = zigzag_decode_u64(s[1] as u64);
            dst[2] = zigzag_decode_u64(s[2] as u64);
            dst[3] = zigzag_decode_u64(s[3] as u64);
            dst[4] = zigzag_decode_u64(s[4] as u64);
            dst[5] = zigzag_decode_u64(s[5] as u64);
            dst[6] = zigzag_decode_u64(s[6] as u64);
            dst[7] = zigzag_decode_u64(s[7] as u64);
            dst[8] = zigzag_decode_u64(s[8] as u64);
            dst[9] = zigzag_decode_u64(s[9] as u64);
            dst[10] = zigzag_decode_u64(s[10] as u64);
            dst[11] = zigzag_decode_u64(s[11] as u64);
            dst[12] = zigzag_decode_u64(s[12] as u64);
            dst[13] = zigzag_decode_u64(s[13] as u64);
            dst[14] = zigzag_decode_u64(s[14] as u64);
            dst[15] = zigzag_decode_u64(s[15] as u64);
            cursor += 16;
            z_idx += 16;
        } else {
            let (val, next_cur) = decode_zigzag_leb128_i64(body, cursor)?;
            z2_slots_out[z_idx] = val;
            cursor = next_cur;
            z_idx += 1;
        }
    }
    while z_idx < z_count {
        let (val, next_cur) = decode_zigzag_leb128_i64(body, cursor)?;
        z2_slots_out[z_idx] = val;
        cursor = next_cur;
        z_idx += 1;
    }

    claimed_codes_out.clear();
    claimed_codes_out.reserve(code_count);
    for _ in 0..code_count {
        let (val, next_cur) = decode_zigzag_leb128_i128(body, cursor)?;
        claimed_codes_out.push(val);
        cursor = next_cur;
    }

    if cursor != body_end {
        return Err(ReceiptVerifyError::Corrupt(
            "ERR_PCR2_PAYLOAD_TRAILING_BYTES",
        ));
    }

    Ok((
        mode,
        overall_decision,
        auth_flags,
        halted_slot,
        d2,
        k,
        n_slots,
        epoch_id,
        weights_sha256,
        producer_pubkey,
        ed25519_sig,
        receipt_sha256,
    ))
}

impl DecodedReceiptV2 {
    /// Strictly decode a `PLATPCR2` buffer and check its SHA-256 trailer, epoch floor and signature under `policy`. Without known weights, payload buffers are sized from header fields bounded only by the frame length (up to 16 bytes of `i128` per payload byte).
    pub fn from_bytes_verified(
        buf: &[u8],
        policy: &ReceiptVerifyPolicy,
    ) -> Result<Self, ReceiptVerifyError> {
        Self::from_bytes_verified_with_weights(buf, policy, None)
    }

    /// Strictly decode a `PLATPCR2` buffer and check its SHA-256 trailer, epoch floor and signature under `policy`, checking
    /// `expected_weights` commitments and dimensions before allocating payload buffers.
    pub fn from_bytes_verified_with_weights(
        buf: &[u8],
        policy: &ReceiptVerifyPolicy,
        expected_weights: Option<&VerifiedWeightsBundle>,
    ) -> Result<Self, ReceiptVerifyError> {
        let mut slot_decisions = Vec::new();
        let mut z2_slots = Vec::new();
        let mut claimed_codes = Vec::new();
        let (
            mode,
            overall_decision,
            auth_flags,
            halted_slot,
            d2,
            k,
            n_slots,
            epoch_id,
            weights_sha256,
            producer_pubkey,
            ed25519_sig,
            receipt_sha256,
        ) = decode_pcr2_into_buffers(
            buf,
            policy,
            expected_weights,
            &mut slot_decisions,
            &mut z2_slots,
            &mut claimed_codes,
        )?;
        Ok(Self {
            mode,
            overall_decision,
            auth_flags,
            halted_slot,
            d2,
            k,
            n_slots,
            epoch_id,
            weights_sha256,
            producer_pubkey,
            ed25519_sig,
            slot_decisions,
            z2_slots,
            claimed_codes,
            receipt_sha256,
        })
    }
}

/// Core exact arithmetic replay kernel for `DecodedReceiptV2`.
pub fn verify_decoded_receipt_v2_kernel(
    weights: &VerifiedWeightsBundle,
    receipt: &DecodedReceiptV2,
) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
    let fake_v1 = DecodedReceipt {
        mode: receipt.mode,
        overall_decision: receipt.overall_decision,
        halted_slot: receipt.halted_slot,
        d2: receipt.d2,
        k: receipt.k,
        n_slots: receipt.n_slots,
        weights_sha256: receipt.weights_sha256,
        slot_decisions: receipt.slot_decisions.clone(),
        z2_slots: receipt.z2_slots.clone(),
        claimed_codes: receipt.claimed_codes.clone(),
        receipt_sha256: receipt.receipt_sha256,
    };
    let mut summary = verify_decoded_receipt_kernel(weights, &fake_v1)?;
    summary.format_version = FORMAT_VERSION_V2;
    summary.epoch_id = receipt.epoch_id;
    summary.ed25519_verified = receipt.auth_flags == PCR2_AUTH_ED25519;
    summary.producer_pubkey = if receipt.auth_flags == PCR2_AUTH_ED25519 {
        Some(receipt.producer_pubkey)
    } else {
        None
    };
    summary.producer_pubkey_hex = if receipt.auth_flags == PCR2_AUTH_ED25519 {
        Some(hex_encode_32(&receipt.producer_pubkey))
    } else {
        None
    };
    Ok(summary)
}

/// Auto-detect `PLATPCR1` vs `PLATPCR2`, enforce `policy`, and replay exact arithmetic.
pub fn verify_receipt_any_timed(
    weights: &VerifiedWeightsBundle,
    pcr_bytes: &[u8],
    policy: &ReceiptVerifyPolicy,
) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
    if pcr_bytes.len() < 8 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_TRUNCATED_HEADER"));
    }
    if &pcr_bytes[0..8] == PCR_MAGIC {
        if let Some(ref req_pk) = policy.required_pubkey {
            if is_small_order_pubkey(req_pk) {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
            }
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSIGNED_DOWNGRADE"));
        }
        if policy.min_epoch > 0 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_STALE_EPOCH"));
        }
        return verify_receipt_bytes_timed(weights, pcr_bytes);
    }
    if &pcr_bytes[0..8] == PCR2_MAGIC {
        let t_total = Instant::now();
        let decoded =
            DecodedReceiptV2::from_bytes_verified_with_weights(pcr_bytes, policy, Some(weights))?;
        let mut summary = verify_decoded_receipt_v2_kernel(weights, &decoded)?;
        summary.verify_with_sha256_us = t_total.elapsed().as_secs_f64() * 1e6;
        return Ok(summary);
    }
    Err(ReceiptVerifyError::Corrupt("ERR_PCR_BAD_MAGIC"))
}

/// Reusable pre-allocated scratch buffers for per-frame `platonic-verify stream` replay.
pub struct StreamVerifyScratch {
    pub max_frame_bytes: usize,
    slot_decisions: Vec<u8>,
    z2_slots: Vec<i64>,
    claimed_codes: Vec<i128>,
    expected_slot_tags: Vec<u8>,
    expected_codes: Vec<i128>,
    z_i32_scratch: Vec<i32>,
    u2_scratch: Vec<i128>,
    diff_scratch: Vec<i128>,
    single_code_scratch: Vec<i128>,
}

/// Zero-overhead stream frame verdict returned by [`StreamVerifyScratch::verify_frame`]
/// and [`StreamVerifyScratch::verify_frame_keyring`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamFrameVerdict {
    pub format_version: u32,
    pub mode_str: &'static str,
    pub decision: &'static str,
    pub halted_slot: Option<usize>,
    pub n_slots: usize,
    pub d2: usize,
    pub k: usize,
    pub epoch_id: u64,
    pub ed25519_verified: bool,
    pub producer_pubkey: Option<[u8; 32]>,
    pub spoke_idx: Option<(usize, usize)>,
    pub receipt_sha256: [u8; 32],
    pub verify_kernel_us: f64,
    pub verify_us: f64,
}

impl StreamVerifyScratch {
    pub fn with_capacity_for(weights: &VerifiedWeightsBundle, max_slots: usize) -> Self {
        let d2 = weights.op.d2();
        let k = weights.op.k();
        let slots = max_slots.max(1);
        Self {
            max_frame_bytes: MAX_STREAM_FRAME_BYTES,
            slot_decisions: Vec::with_capacity(slots),
            z2_slots: Vec::with_capacity(slots * d2),
            claimed_codes: Vec::with_capacity(slots * k),
            expected_slot_tags: Vec::with_capacity(slots),
            expected_codes: Vec::with_capacity(slots * k),
            z_i32_scratch: vec![0_i32; d2],
            u2_scratch: vec![0_i128; k],
            diff_scratch: vec![0_i128; k],
            single_code_scratch: Vec::with_capacity(k),
        }
    }

    /// Verify a single `PLATPCR1` or `PLATPCR2` frame in-place using pre-allocated buffers.
    pub fn verify_frame(
        &mut self,
        weights: &VerifiedWeightsBundle,
        frame: &[u8],
        policy: &ReceiptVerifyPolicy,
    ) -> Result<StreamFrameVerdict, ReceiptVerifyError> {
        let t_total = Instant::now();
        if frame.len() > self.max_frame_bytes {
            return Err(ReceiptVerifyError::Corrupt("ERR_STREAM_FRAME_TOO_LARGE"));
        }
        if frame.len() < 8 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_TRUNCATED_HEADER"));
        }

        let (
            format_version,
            mode,
            overall_decision,
            halted_slot,
            d2,
            k,
            n_slots,
            epoch_id,
            ed25519_verified,
            producer_pubkey,
            weights_sha256,
            receipt_sha256,
        ) = if &frame[0..8] == PCR2_MAGIC {
            let (m, od, af, hs, d2_v, k_v, ns, ep, w_sha, pk, _sig, r_sha) =
                decode_pcr2_into_buffers(
                    frame,
                    policy,
                    Some(weights),
                    &mut self.slot_decisions,
                    &mut self.z2_slots,
                    &mut self.claimed_codes,
                )?;
            (
                FORMAT_VERSION_V2,
                m,
                od,
                hs,
                d2_v,
                k_v,
                ns,
                ep,
                af == PCR2_AUTH_ED25519,
                if af == PCR2_AUTH_ED25519 {
                    Some(pk)
                } else {
                    None
                },
                w_sha,
                r_sha,
            )
        } else if &frame[0..8] == PCR_MAGIC {
            if let Some(ref req_pk) = policy.required_pubkey {
                if is_small_order_pubkey(req_pk) {
                    return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
                }
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSIGNED_DOWNGRADE"));
            }
            if policy.min_epoch > 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_STALE_EPOCH"));
            }
            let min_len = PCR_HEADER_LEN + SHA256_LEN;
            if frame.len() < min_len {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_TRUNCATED_HEADER"));
            }
            let version = read_u32_le(frame, 8)?;
            if version != FORMAT_VERSION_V1 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSUPPORTED_VERSION"));
            }
            let mode = frame[12];
            let overall_decision = frame[13];
            let reserved = u16::from_le_bytes([frame[14], frame[15]]);
            if reserved != 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_NONZERO_RESERVED"));
            }
            let halted_slot = read_u32_le(frame, 16)?;
            let d2 = read_u32_le(frame, 20)? as usize;
            let k = read_u32_le(frame, 24)? as usize;
            let n_slots = read_u32_le(frame, 28)? as usize;
            if d2 == 0 || k == 0 || n_slots == 0 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_ZERO_DIM"));
            }
            if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_MODE"));
            }
            if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_SINGLE_SLOT_COUNT"));
            }
            if n_slots > MAX_PCR_SLOTS {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_DIM_MISMATCH"));
            }
            let header_payload_len = read_u64_le(frame, 32)?;
            let expected_payload_len = expected_pcr_payload_len(d2, k, n_slots)
                .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_PAYLOAD_OVERFLOW"))?;
            if header_payload_len != (expected_payload_len as u64) {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_PAYLOAD_LEN_MISMATCH"));
            }
            let expected_total = PCR_HEADER_LEN
                .checked_add(expected_payload_len)
                .and_then(|n| n.checked_add(SHA256_LEN))
                .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR_TOTAL_OVERFLOW"))?;
            if frame.len() != expected_total {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_EXACT_LEN_MISMATCH"));
            }
            let body_end = PCR_HEADER_LEN + expected_payload_len;
            let mut r_sha = [0_u8; 32];
            r_sha.copy_from_slice(&frame[body_end..expected_total]);
            let computed_sha = sha256_bytes(&frame[..body_end]);
            if !constant_time_eq_32(&computed_sha, &r_sha) {
                return Err(ReceiptVerifyError::DigestMismatch(
                    "ERR_PCR_SHA256_MISMATCH",
                ));
            }
            if mode == PCR_MODE_SINGLE_SLOT && overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT
            {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_DECISION_TAG"));
            }
            if mode == PCR_MODE_MULTISLOT && overall_decision > MULTI_OVERALL_HALTED_SLOT {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_MULTI_TAG"));
            }
            let mut w_sha = [0_u8; 32];
            w_sha.copy_from_slice(&frame[40..72]);
            if !constant_time_eq_32(&w_sha, &weights.file_sha256) {
                return Err(ReceiptVerifyError::WeightsCommitmentMismatch);
            }
            if d2 != weights.op.d2() || k != weights.op.k() {
                return Err(ReceiptVerifyError::Corrupt("ERR_PCR_WEIGHTS_DIM_MISMATCH"));
            }

            let mut cursor = PCR_HEADER_LEN;
            self.slot_decisions.clear();
            self.slot_decisions
                .extend_from_slice(&frame[cursor..cursor + n_slots]);
            cursor += n_slots;
            for &sd in &self.slot_decisions {
                if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT && sd != SLOT_DECISION_UNEVALUATED {
                    return Err(ReceiptVerifyError::Corrupt("ERR_PCR_INVALID_SLOT_TAG"));
                }
            }
            let z_count = n_slots * d2;
            self.z2_slots.clear();
            self.z2_slots.reserve(z_count);
            for _ in 0..z_count {
                self.z2_slots.push(read_i64_le(frame, cursor)?);
                cursor += 8;
            }
            let code_count = n_slots * k;
            self.claimed_codes.clear();
            self.claimed_codes.reserve(code_count);
            for _ in 0..code_count {
                self.claimed_codes.push(read_i128_le(frame, cursor)?);
                cursor += 16;
            }
            debug_assert_eq!(cursor, body_end);
            (
                FORMAT_VERSION_V1,
                mode,
                overall_decision,
                halted_slot,
                d2,
                k,
                n_slots,
                0_u64,
                false,
                None,
                w_sha,
                r_sha,
            )
        } else {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_BAD_MAGIC"));
        };

        let t_kernel = Instant::now();
        if !constant_time_eq_32(&weights_sha256, &weights.file_sha256) {
            return Err(ReceiptVerifyError::WeightsCommitmentMismatch);
        }
        if d2 != weights.op.d2() || k != weights.op.k() {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_WEIGHTS_DIM_MISMATCH"));
        }

        if mode == PCR_MODE_SINGLE_SLOT {
            let expected_tag = weights
                .op
                .evaluate_head_into(
                    0,
                    &self.z2_slots,
                    &mut self.z_i32_scratch,
                    &mut self.u2_scratch,
                    &mut self.diff_scratch,
                    &mut self.single_code_scratch,
                )
                .map_err(|e| match e {
                    FastCertError::InvalidArg => {
                        ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                    }
                    FastCertError::Overflow => ReceiptVerifyError::Overflow,
                })?;
            let (expected_halted, code_matches) = if expected_tag == SLOT_DECISION_PASS_QUANTIZED {
                (
                    NO_HALTED_SLOT,
                    self.claimed_codes == self.single_code_scratch,
                )
            } else {
                (0, self.claimed_codes.iter().all(|&c| c == 0))
            };
            if overall_decision != expected_tag
                || self.slot_decisions[0] != expected_tag
                || halted_slot != expected_halted
                || !code_matches
            {
                return Err(ReceiptVerifyError::DecisionMismatch(
                    "ERR_PCR_DECISION_OR_CODE_MISMATCH",
                ));
            }
            let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
            let total_us = t_total.elapsed().as_secs_f64() * 1e6;
            return Ok(StreamFrameVerdict {
                format_version,
                mode_str: "single_slot",
                decision: slot_decision_name(expected_tag),
                halted_slot: if expected_halted == NO_HALTED_SLOT {
                    None
                } else {
                    Some(0)
                },
                n_slots: 1,
                d2,
                k,
                epoch_id,
                ed25519_verified,
                producer_pubkey,
                spoke_idx: None,
                receipt_sha256,
                verify_kernel_us: kernel_us,
                verify_us: total_us,
            });
        }

        let nh = weights.op.n_heads();
        if nh != n_slots && nh != 1 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_HEAD_COUNT_MISMATCH"));
        }
        self.expected_slot_tags.clear();
        self.expected_slot_tags
            .resize(n_slots, SLOT_DECISION_UNEVALUATED);
        self.expected_codes.clear();
        self.expected_codes.resize(n_slots * k, 0_i128);
        let mut halted_at: Option<usize> = None;

        for slot_idx in 0..n_slots {
            let head_idx = if nh == 1 { 0 } else { slot_idx };
            let z_row = &self.z2_slots[slot_idx * d2..(slot_idx + 1) * d2];
            let tag = weights
                .op
                .evaluate_head_into(
                    head_idx,
                    z_row,
                    &mut self.z_i32_scratch,
                    &mut self.u2_scratch,
                    &mut self.diff_scratch,
                    &mut self.single_code_scratch,
                )
                .map_err(|e| match e {
                    FastCertError::InvalidArg => {
                        ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                    }
                    FastCertError::Overflow => ReceiptVerifyError::Overflow,
                })?;
            self.expected_slot_tags[slot_idx] = tag;
            if tag == SLOT_DECISION_PASS_QUANTIZED {
                self.expected_codes[slot_idx * k..(slot_idx + 1) * k]
                    .copy_from_slice(&self.single_code_scratch);
            } else {
                halted_at = Some(slot_idx);
                break;
            }
        }
        let (expected_overall, expected_halted) = match halted_at {
            None => (MULTI_OVERALL_PASS_PACKET, NO_HALTED_SLOT),
            Some(idx) => (MULTI_OVERALL_HALTED_SLOT, idx as u32),
        };
        if overall_decision != expected_overall
            || halted_slot != expected_halted
            || self.slot_decisions != self.expected_slot_tags
            || self.claimed_codes != self.expected_codes
        {
            return Err(ReceiptVerifyError::DecisionMismatch(
                "ERR_PCR_MULTISLOT_DECISION_MISMATCH",
            ));
        }

        let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        Ok(StreamFrameVerdict {
            format_version,
            mode_str: "multislot",
            decision: if halted_at.is_none() {
                "PassPacket"
            } else {
                "HaltedSlot"
            },
            halted_slot: halted_at,
            n_slots,
            d2,
            k,
            epoch_id,
            ed25519_verified,
            producer_pubkey,
            spoke_idx: None,
            receipt_sha256,
            verify_kernel_us: kernel_us,
            verify_us: total_us,
        })
    }

    /// Format a verified [`StreamFrameVerdict`] into a single JSON line (without trailing `\n`)
    /// reusing `out` with zero intermediate heap allocations.
    pub fn format_verdict_json_into(
        &self,
        verdict: &StreamFrameVerdict,
        weights_sha256_hex: &str,
        out: &mut String,
    ) {
        use std::fmt::Write as _;
        const HEX: &[u8; 16] = b"0123456789abcdef";

        out.clear();
        let _ = write!(
            out,
            "{{\"verified\":true,\"exit_code\":0,\"format_version\":{},\"mode\":\"{}\",\"decision\":\"{}\",\"halted_slot\":",
            verdict.format_version, verdict.mode_str, verdict.decision
        );
        match verdict.halted_slot {
            Some(idx) => {
                let _ = write!(out, "{}", idx);
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"n_slots\":{},\"d2\":{},\"k\":{},\"epoch_id\":{},\"ed25519_verified\":{},\"slot_decisions\":[",
            verdict.n_slots, verdict.d2, verdict.k, verdict.epoch_id, verdict.ed25519_verified
        );
        for (idx, &tag) in self.slot_decisions.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(slot_decision_name(tag));
            out.push('"');
        }
        out.push_str("],\"code\":");
        if verdict.mode_str == "single_slot" && verdict.decision == "PassQuantized" {
            out.push('[');
            for (idx, &c) in self.claimed_codes.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}", c);
            }
            out.push(']');
        } else {
            out.push_str("null");
        }
        out.push_str(",\"packet\":");
        if verdict.mode_str == "multislot" && verdict.decision == "PassPacket" {
            out.push('[');
            for s_idx in 0..verdict.n_slots {
                if s_idx > 0 {
                    out.push(',');
                }
                out.push('[');
                let row = &self.claimed_codes[s_idx * verdict.k..(s_idx + 1) * verdict.k];
                for (c_idx, &c) in row.iter().enumerate() {
                    if c_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{}", c);
                }
                out.push(']');
            }
            out.push(']');
        } else {
            out.push_str("null");
        }
        out.push_str(",\"weights_sha256\":\"");
        out.push_str(weights_sha256_hex);
        out.push_str("\",\"receipt_sha256\":\"");
        for &b in &verdict.receipt_sha256 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        let _ = write!(
            out,
            "\",\"verify_us\":{:.3},\"verify_kernel_us\":{:.3},\"verify_with_sha256_us\":{:.3}}}",
            verdict.verify_us, verdict.verify_kernel_us, verdict.verify_us
        );
    }

    /// Format a keyring-verified [`StreamFrameVerdict`] into a single JSON line (without trailing `\n`)
    /// reusing `out` with zero intermediate heap allocations.
    pub fn format_keyring_verdict_json_into(
        &self,
        keyring: &VerifiedKeyring,
        verdict: &StreamFrameVerdict,
        out: &mut String,
    ) {
        use std::fmt::Write as _;
        const HEX: &[u8; 16] = b"0123456789abcdef";

        let (p_idx, w_idx) = verdict.spoke_idx.unwrap_or((0, 0));
        let prod = &keyring.producers[p_idx];
        let aw = &prod.authorized_weights[w_idx];

        out.clear();
        let _ = write!(
            out,
            "{{\"verified\":true,\"exit_code\":0,\"format_version\":{},\"mode\":\"{}\",\"decision\":\"{}\",\"halted_slot\":",
            verdict.format_version, verdict.mode_str, verdict.decision
        );
        match verdict.halted_slot {
            Some(idx) => {
                let _ = write!(out, "{}", idx);
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"n_slots\":{},\"d2\":{},\"k\":{},\"epoch_id\":{},\"ed25519_verified\":{},\"spoke_id\":\"{}\",\"producer_pubkey\":\"{}\",\"slot_decisions\":[",
            verdict.n_slots,
            verdict.d2,
            verdict.k,
            verdict.epoch_id,
            verdict.ed25519_verified,
            prod.spoke_id_escaped,
            prod.pubkey_hex
        );
        for (idx, &tag) in self.slot_decisions.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(slot_decision_name(tag));
            out.push('"');
        }
        out.push_str("],\"code\":");
        if verdict.mode_str == "single_slot" && verdict.decision == "PassQuantized" {
            out.push('[');
            for (idx, &c) in self.claimed_codes.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}", c);
            }
            out.push(']');
        } else {
            out.push_str("null");
        }
        out.push_str(",\"packet\":");
        if verdict.mode_str == "multislot" && verdict.decision == "PassPacket" {
            out.push('[');
            for s_idx in 0..verdict.n_slots {
                if s_idx > 0 {
                    out.push(',');
                }
                out.push('[');
                let row = &self.claimed_codes[s_idx * verdict.k..(s_idx + 1) * verdict.k];
                for (c_idx, &c) in row.iter().enumerate() {
                    if c_idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{}", c);
                }
                out.push(']');
            }
            out.push(']');
        } else {
            out.push_str("null");
        }
        out.push_str(",\"weights_sha256\":\"");
        out.push_str(&aw.weights_sha256_hex);
        out.push_str("\",\"receipt_sha256\":\"");
        for &b in &verdict.receipt_sha256 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        let _ = write!(
            out,
            "\",\"verify_us\":{:.3},\"verify_kernel_us\":{:.3},\"verify_with_sha256_us\":{:.3}}}",
            verdict.verify_us, verdict.verify_kernel_us, verdict.verify_us
        );
    }
}

// ---------------------------------------------------------------------------
// 4C. Multi-Producer Ed25519 Keyring (`--keyring`) & Zero-Dependency JSON Parser
// ---------------------------------------------------------------------------

pub const KEYRING_SCHEMA_VERSION: &str = "platonic_keyring_v1";
const MAX_JSON_DEPTH: usize = 16;

fn json_escape_string(input: &str) -> String {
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i128),
    Str(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ReceiptVerifyError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
        }
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self.bytes[self.pos];
            self.pos += 1;
            let nib = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON")),
            };
            val = (val << 4) | nib;
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, ReceiptVerifyError> {
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code1) {
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err(ReceiptVerifyError::Corrupt(
                                    "ERR_KEYRING_INVALID_JSON",
                                ));
                            }
                            self.pos += 2;
                            let code2 = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&code2) {
                                return Err(ReceiptVerifyError::Corrupt(
                                    "ERR_KEYRING_INVALID_JSON",
                                ));
                            }
                            let combined = 0x10000_u32
                                + (((code1 - 0xD800) as u32) << 10)
                                + ((code2 - 0xDC00) as u32);
                            let ch = char::from_u32(combined).ok_or(
                                ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"),
                            )?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code1) {
                            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                        } else {
                            let ch = char::from_u32(code1 as u32).ok_or(
                                ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"),
                            )?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON")),
                }
            } else if b < 0x20 {
                return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
            } else {
                // Advance one full UTF-8 codepoint from `src: &str`
                let rest = core::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))
    }

    fn parse_int(&mut self) -> Result<i128, ReceiptVerifyError> {
        let neg = if self.pos < self.bytes.len() && self.bytes[self.pos] == b'-' {
            self.pos += 1;
            true
        } else {
            false
        };
        if self.pos >= self.bytes.len() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
        }
        let first = self.bytes[self.pos];
        if !first.is_ascii_digit() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
        }
        if first == b'0' {
            self.pos += 1;
            if self.pos < self.bytes.len() {
                let nxt = self.bytes[self.pos];
                if nxt == b'.' || nxt == b'e' || nxt == b'E' {
                    return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_FLOAT_FORBIDDEN"));
                }
                if nxt.is_ascii_digit() {
                    return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                }
            }
            return Ok(0);
        }

        let mut acc: i128 = 0;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() {
                let d = (b - b'0') as i128;
                acc = acc
                    .checked_mul(10)
                    .and_then(|v| {
                        if neg {
                            v.checked_sub(d)
                        } else {
                            v.checked_add(d)
                        }
                    })
                    .ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_NUMBER_OVERFLOW"))?;
                self.pos += 1;
            } else if b == b'.' || b == b'e' || b == b'E' {
                return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_FLOAT_FORBIDDEN"));
            } else {
                break;
            }
        }
        Ok(acc)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, ReceiptVerifyError> {
        if depth > MAX_JSON_DEPTH {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_JSON_DEPTH"));
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
        }
        match self.bytes[self.pos] {
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"))
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    items.push(self.parse_value(depth + 1)?);
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                    }
                    match self.bytes[self.pos] {
                        b',' => {
                            self.pos += 1;
                        }
                        b']' => {
                            self.pos += 1;
                            return Ok(JsonValue::Array(items));
                        }
                        _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON")),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut pairs: Vec<(String, JsonValue)> = Vec::new();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    return Ok(JsonValue::Object(pairs));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    if pairs.iter().any(|(k, _)| k == &key) {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_DUPLICATE_JSON_KEY",
                        ));
                    }
                    self.skip_ws();
                    if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                        return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                    }
                    self.pos += 1;
                    let val = self.parse_value(depth + 1)?;
                    pairs.push((key, val));
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
                    }
                    match self.bytes[self.pos] {
                        b',' => {
                            self.pos += 1;
                        }
                        b'}' => {
                            self.pos += 1;
                            return Ok(JsonValue::Object(pairs));
                        }
                        _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON")),
                    }
                }
            }
            b'-' | b'0'..=b'9' => Ok(JsonValue::Int(self.parse_int()?)),
            _ => Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON")),
        }
    }
}

fn parse_json_strict(src: &str) -> Result<JsonValue, ReceiptVerifyError> {
    let mut parser = JsonParser::new(src);
    let root = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_JSON"));
    }
    Ok(root)
}

/// Input specification for a single registered producer spoke inside a [`VerifiedKeyring`].
pub struct KeyringSpokeInput {
    pub spoke_id: String,
    pub pubkey: [u8; 32],
    pub weights_bundles: Vec<VerifiedWeightsBundle>,
    pub min_epoch: u64,
}

pub struct KeyringAuthorizedWeights {
    pub bundle: VerifiedWeightsBundle,
    pub weights_sha256_hex: String,
}

pub struct KeyringProducer {
    pub spoke_id: String,
    pub spoke_id_escaped: String,
    pub pubkey: [u8; 32],
    pub pubkey_hex: String,
    pub ed25519_key: PrecomputedEd25519Pubkey,
    pub authorized_weights: Vec<KeyringAuthorizedWeights>,
    pub initial_min_epoch: u64,
    pub current_min_epoch: u64,
    pub exhausted_u64_max: bool,
}

/// Multi-producer Ed25519 keyring binding each canonical 32-byte `producer_pubkey`
/// to its authorized `.pcrw` weight commitment(s) and independent per-producer `min_epoch` state.
pub struct VerifiedKeyring {
    pub producers: Vec<KeyringProducer>,
    pub monotonic_epochs: bool,
    pub global_min_epoch: u64,
}

impl VerifiedKeyring {
    /// Construct and cryptographically prewarm a [`VerifiedKeyring`] from in-memory spoke specs.
    pub fn from_spokes(
        spokes: Vec<KeyringSpokeInput>,
        global_min_epoch: u64,
        monotonic_epochs: bool,
    ) -> Result<Self, ReceiptVerifyError> {
        if spokes.is_empty() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_EMPTY_SPOKES"));
        }
        let mut producers: Vec<KeyringProducer> = Vec::with_capacity(spokes.len());
        for spoke in spokes {
            if spoke.spoke_id.is_empty() {
                return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_EMPTY_SPOKE_ID"));
            }
            if producers.iter().any(|p| p.spoke_id == spoke.spoke_id) {
                return Err(ReceiptVerifyError::Corrupt(
                    "ERR_KEYRING_DUPLICATE_SPOKE_ID",
                ));
            }
            if producers
                .iter()
                .any(|p| constant_time_eq_32(&p.pubkey, &spoke.pubkey))
            {
                return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_DUPLICATE_PUBKEY"));
            }
            let ed25519_key = PrecomputedEd25519Pubkey::from_bytes(&spoke.pubkey)
                .ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_PUBKEY"))?;
            if spoke.weights_bundles.is_empty() {
                return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_EMPTY_WEIGHTS"));
            }
            let mut authorized_weights = Vec::with_capacity(spoke.weights_bundles.len());
            for wb in spoke.weights_bundles {
                if authorized_weights
                    .iter()
                    .any(|aw: &KeyringAuthorizedWeights| {
                        constant_time_eq_32(&aw.bundle.file_sha256, &wb.file_sha256)
                    })
                {
                    return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_DUPLICATE_WEIGHTS"));
                }
                let w_hex = hex_encode_32(&wb.file_sha256);
                authorized_weights.push(KeyringAuthorizedWeights {
                    bundle: wb,
                    weights_sha256_hex: w_hex,
                });
            }
            let eff_min = spoke.min_epoch.max(global_min_epoch);
            let spoke_id_escaped = json_escape_string(&spoke.spoke_id);
            let pubkey_hex = hex_encode_32(&spoke.pubkey);
            producers.push(KeyringProducer {
                spoke_id: spoke.spoke_id,
                spoke_id_escaped,
                pubkey: spoke.pubkey,
                pubkey_hex,
                ed25519_key,
                authorized_weights,
                initial_min_epoch: eff_min,
                current_min_epoch: eff_min,
                exhausted_u64_max: false,
            });
        }
        Ok(Self {
            producers,
            monotonic_epochs,
            global_min_epoch,
        })
    }

    /// Parse a strict `platonic_keyring_v1` JSON manifest and load/verify every `.pcrw` via `load_pcrw`.
    pub fn from_json_str_with_loader<F>(
        json_text: &str,
        cli_min_epoch: u64,
        force_monotonic: bool,
        mut load_pcrw: F,
    ) -> Result<Self, ReceiptVerifyError>
    where
        F: FnMut(&str) -> Result<Vec<u8>, ReceiptVerifyError>,
    {
        let root = parse_json_strict(json_text)?;
        let root_obj = match root {
            JsonValue::Object(pairs) => pairs,
            _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_ROOT_NOT_OBJECT")),
        };

        let mut manifest_monotonic = false;
        let mut spokes_arr: Option<Vec<JsonValue>> = None;

        for (k, v) in root_obj {
            match k.as_str() {
                "schema_version" => match v {
                    JsonValue::Str(s) if s == KEYRING_SCHEMA_VERSION => {}
                    _ => {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_BAD_SCHEMA_VERSION",
                        ))
                    }
                },
                "monotonic_epochs" => match v {
                    JsonValue::Bool(b) => manifest_monotonic = b,
                    _ => {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_INVALID_FIELD_TYPE",
                        ))
                    }
                },
                "spokes" => match v {
                    JsonValue::Array(arr) => spokes_arr = Some(arr),
                    _ => {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_INVALID_FIELD_TYPE",
                        ))
                    }
                },
                _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_UNKNOWN_FIELD")),
            }
        }

        let raw_spokes =
            spokes_arr.ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_MISSING_SPOKES"))?;
        if raw_spokes.is_empty() {
            return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_EMPTY_SPOKES"));
        }

        let mut parsed_spokes = Vec::with_capacity(raw_spokes.len());
        for item in raw_spokes {
            let pairs = match item {
                JsonValue::Object(p) => p,
                _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_SPOKE_NOT_OBJECT")),
            };

            let mut spoke_id: Option<String> = None;
            let mut pubkey_str: Option<String> = None;
            let mut single_path: Option<String> = None;
            let mut multi_paths: Option<Vec<String>> = None;
            let mut single_sha_pin: Option<String> = None;
            let mut multi_sha_pins: Option<Vec<String>> = None;
            let mut min_epoch: u64 = 0;

            for (fk, fv) in pairs {
                match fk.as_str() {
                    "spoke_id" => match fv {
                        JsonValue::Str(s) if !s.is_empty() => spoke_id = Some(s),
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_MISSING_SPOKE_ID",
                            ))
                        }
                    },
                    "pubkey" => match fv {
                        JsonValue::Str(s) => pubkey_str = Some(s),
                        _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_PUBKEY")),
                    },
                    "weights_pcrw_path" => match fv {
                        JsonValue::Str(s) if !s.is_empty() => single_path = Some(s),
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                            ))
                        }
                    },
                    "weights_pcrw_paths" => match fv {
                        JsonValue::Array(arr) if !arr.is_empty() => {
                            let mut paths = Vec::with_capacity(arr.len());
                            for elem in arr {
                                match elem {
                                    JsonValue::Str(s) if !s.is_empty() => paths.push(s),
                                    _ => {
                                        return Err(ReceiptVerifyError::Corrupt(
                                            "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                                        ))
                                    }
                                }
                            }
                            multi_paths = Some(paths);
                        }
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                            ))
                        }
                    },
                    "weights_sha256" => match fv {
                        JsonValue::Str(s) => single_sha_pin = Some(s),
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
                            ))
                        }
                    },
                    "allowed_weights_sha256" => match fv {
                        JsonValue::Array(arr) if !arr.is_empty() => {
                            let mut pins = Vec::with_capacity(arr.len());
                            for elem in arr {
                                match elem {
                                    JsonValue::Str(s) => pins.push(s),
                                    _ => {
                                        return Err(ReceiptVerifyError::Corrupt(
                                            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
                                        ))
                                    }
                                }
                            }
                            multi_sha_pins = Some(pins);
                        }
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
                            ))
                        }
                    },
                    "min_epoch" => match fv {
                        JsonValue::Int(n) => {
                            min_epoch = u64::try_from(n).map_err(|_| {
                                ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_MIN_EPOCH")
                            })?;
                        }
                        _ => {
                            return Err(ReceiptVerifyError::Corrupt(
                                "ERR_KEYRING_INVALID_MIN_EPOCH",
                            ))
                        }
                    },
                    _ => return Err(ReceiptVerifyError::Corrupt("ERR_KEYRING_UNKNOWN_FIELD")),
                }
            }

            let sid =
                spoke_id.ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_MISSING_SPOKE_ID"))?;
            let pk_hex =
                pubkey_str.ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_PUBKEY"))?;
            let pk = hex_decode_32(&pk_hex)
                .map_err(|_| ReceiptVerifyError::Corrupt("ERR_KEYRING_INVALID_PUBKEY"))?;

            let paths: Vec<String> = match (single_path, multi_paths) {
                (Some(p), None) => vec![p],
                (None, Some(ps)) => {
                    if single_sha_pin.is_some() {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                        ));
                    }
                    ps
                }
                _ => {
                    return Err(ReceiptVerifyError::Corrupt(
                        "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                    ))
                }
            };

            if single_sha_pin.is_some() && multi_sha_pins.is_some() {
                return Err(ReceiptVerifyError::Corrupt(
                    "ERR_KEYRING_INVALID_WEIGHTS_SPEC",
                ));
            }
            let expected_pins: Option<Vec<[u8; 32]>> = if let Some(pin_s) = single_sha_pin {
                let d = hex_decode_32(&pin_s).map_err(|_| {
                    ReceiptVerifyError::Corrupt("ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH")
                })?;
                Some(vec![d])
            } else if let Some(pins_v) = multi_sha_pins {
                if pins_v.len() != paths.len() {
                    return Err(ReceiptVerifyError::Corrupt(
                        "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
                    ));
                }
                let mut decoded_pins = Vec::with_capacity(pins_v.len());
                for pin_s in pins_v {
                    let d = hex_decode_32(&pin_s).map_err(|_| {
                        ReceiptVerifyError::Corrupt("ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH")
                    })?;
                    decoded_pins.push(d);
                }
                Some(decoded_pins)
            } else {
                None
            };

            let mut bundles = Vec::with_capacity(paths.len());
            for (idx, rel_or_abs) in paths.iter().enumerate() {
                let raw_bytes = load_pcrw(rel_or_abs)?;
                let verified_wb = VerifiedWeightsBundle::from_bytes(&raw_bytes)?;
                if let Some(ref pins) = expected_pins {
                    if !constant_time_eq_32(&verified_wb.file_sha256, &pins[idx]) {
                        return Err(ReceiptVerifyError::Corrupt(
                            "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH",
                        ));
                    }
                }
                bundles.push(verified_wb);
            }

            parsed_spokes.push(KeyringSpokeInput {
                spoke_id: sid,
                pubkey: pk,
                weights_bundles: bundles,
                min_epoch,
            });
        }

        Self::from_spokes(
            parsed_spokes,
            cli_min_epoch,
            manifest_monotonic || force_monotonic,
        )
    }

    /// Load a `platonic_keyring_v1` JSON manifest from disk, resolving relative `.pcrw` paths
    /// against `keyring_path.parent()`.
    pub fn from_json_file(
        keyring_path: &Path,
        cli_min_epoch: u64,
        force_monotonic: bool,
    ) -> Result<Self, ReceiptVerifyError> {
        let json_text = fs::read_to_string(keyring_path)
            .map_err(|_| ReceiptVerifyError::Corrupt("ERR_IO_READ_KEYRING"))?;
        let base_dir = keyring_path.parent();
        Self::from_json_str_with_loader(&json_text, cli_min_epoch, force_monotonic, |p_str| {
            let p = Path::new(p_str);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(parent) = base_dir {
                parent.join(p)
            } else {
                p.to_path_buf()
            };
            fs::read(&resolved).map_err(|_| ReceiptVerifyError::Corrupt("ERR_IO_READ_WEIGHTS"))
        })
    }

    #[inline]
    pub fn max_dimensions(&self) -> (usize, usize, usize) {
        let mut max_d2 = 1usize;
        let mut max_k = 1usize;
        let mut max_heads = 1usize;
        for prod in &self.producers {
            for aw in &prod.authorized_weights {
                max_d2 = max_d2.max(aw.bundle.op.d2());
                max_k = max_k.max(aw.bundle.op.k());
                max_heads = max_heads.max(aw.bundle.op.n_heads());
            }
        }
        (max_d2, max_k, max_heads)
    }

    /// Verify a single `PLATPCR2` buffer statelessly against the keyring (used by one-shot `verify`).
    pub fn verify_receipt_stateless(
        &self,
        pcr_bytes: &[u8],
    ) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
        let mut scratch = StreamVerifyScratch::with_capacity_for_keyring(self, 4);
        scratch.verify_receipt_keyring_summary_impl(self, None, pcr_bytes)
    }

    /// Verify a single `PLATPCR2` buffer against the keyring and ratchet per-producer `min_epoch`
    /// if `monotonic_epochs` is active.
    pub fn verify_receipt_stateful(
        &mut self,
        pcr_bytes: &[u8],
    ) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
        let mut scratch = StreamVerifyScratch::with_capacity_for_keyring(self, 4);
        let (summary, p_idx, epoch_id) =
            scratch.verify_receipt_keyring_summary_raw(self, pcr_bytes)?;
        self.commit_epoch_ratchet(p_idx, epoch_id);
        Ok(summary)
    }

    #[inline]
    fn commit_epoch_ratchet(&mut self, producer_idx: usize, epoch_id: u64) {
        if self.monotonic_epochs {
            let prod = &mut self.producers[producer_idx];
            if epoch_id == u64::MAX {
                prod.exhausted_u64_max = true;
            } else if epoch_id + 1 > prod.current_min_epoch {
                prod.current_min_epoch = epoch_id + 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_pcr2_keyring_into_buffers(
    buf: &[u8],
    keyring: &VerifiedKeyring,
    slot_decisions_out: &mut Vec<u8>,
    z2_slots_out: &mut Vec<i64>,
    claimed_codes_out: &mut Vec<i128>,
) -> Result<
    (
        usize,
        usize,
        u8,
        u8,
        u32,
        usize,
        usize,
        usize,
        u64,
        [u8; 32],
    ),
    ReceiptVerifyError,
> {
    if buf.len() > MAX_STREAM_FRAME_BYTES {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_FRAME_TOO_LARGE"));
    }
    if buf.len() < 8 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_TRUNCATED_HEADER"));
    }
    if &buf[0..8] == PCR_MAGIC {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_UNSIGNED_DOWNGRADE"));
    }
    let min_len = PCR2_HEADER_LEN + SHA256_LEN;
    if &buf[0..8] != PCR2_MAGIC {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR_BAD_MAGIC"));
    }
    if buf.len() < min_len {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_HEADER"));
    }
    let version = read_u32_le(buf, 8)?;
    if version != FORMAT_VERSION_V2 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_UNSUPPORTED_VERSION"));
    }
    let mode = buf[12];
    let overall_decision = buf[13];
    let auth_flags = buf[14];
    let reserved = buf[15];
    if reserved != 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NONZERO_RESERVED"));
    }
    if auth_flags != PCR2_AUTH_UNSIGNED && auth_flags != PCR2_AUTH_ED25519 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_AUTH_FLAGS"));
    }

    let halted_slot = read_u32_le(buf, 16)?;
    let d2_u32 = read_u32_le(buf, 20)?;
    let k_u32 = read_u32_le(buf, 24)?;
    let ns_u32 = read_u32_le(buf, 28)?;
    let d2 = d2_u32 as usize;
    let k = k_u32 as usize;
    let n_slots = ns_u32 as usize;
    if d2 == 0 || k == 0 || n_slots == 0 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_ZERO_DIM"));
    }
    if mode != PCR_MODE_SINGLE_SLOT && mode != PCR_MODE_MULTISLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_MODE"));
    }
    if mode == PCR_MODE_SINGLE_SLOT && n_slots != 1 {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SINGLE_SLOT_COUNT"));
    }

    let header_payload_len_u64 = read_u64_le(buf, 32)?;
    let payload_len = usize::try_from(header_payload_len_u64)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_PCR2_PAYLOAD_OVERFLOW"))?;
    let expected_total = PCR2_HEADER_LEN
        .checked_add(payload_len)
        .and_then(|n| n.checked_add(SHA256_LEN))
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_TOTAL_OVERFLOW"))?;
    if buf.len() != expected_total {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_EXACT_LEN_MISMATCH"));
    }

    let body_end = PCR2_HEADER_LEN + payload_len;
    let mut receipt_sha256 = [0_u8; 32];
    receipt_sha256.copy_from_slice(&buf[body_end..expected_total]);
    let computed_sha = sha256_bytes(&buf[..body_end]);
    if !constant_time_eq_32(&computed_sha, &receipt_sha256) {
        return Err(ReceiptVerifyError::DigestMismatch(
            "ERR_PCR2_SHA256_MISMATCH",
        ));
    }

    if mode == PCR_MODE_SINGLE_SLOT && overall_decision > SLOT_DECISION_REJECT_IN_SPAN_SHIFT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_DECISION_TAG"));
    }
    if mode == PCR_MODE_MULTISLOT && overall_decision > MULTI_OVERALL_HALTED_SLOT {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_MULTI_TAG"));
    }

    let epoch_id = read_u64_le(buf, 40)?;
    let mut weights_sha256 = [0_u8; 32];
    weights_sha256.copy_from_slice(&buf[48..80]);
    let mut producer_pubkey = [0_u8; 32];
    producer_pubkey.copy_from_slice(&buf[80..112]);
    let mut ed25519_sig = [0_u8; 64];
    ed25519_sig.copy_from_slice(&buf[112..176]);

    if auth_flags == PCR2_AUTH_UNSIGNED {
        if producer_pubkey != [0_u8; 32] || ed25519_sig != [0_u8; 64] {
            return Err(ReceiptVerifyError::Corrupt(
                "ERR_PCR2_UNSIGNED_NONZERO_AUTH",
            ));
        }
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_MISSING_SIGNATURE"));
    }
    if is_small_order_pubkey(&producer_pubkey) {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_SMALL_ORDER_PUBKEY"));
    }

    // Scan every registered keyring producer without early exit (the keys compared are public)
    let mut matched_p_idx: Option<usize> = None;
    for (idx, prod) in keyring.producers.iter().enumerate() {
        if constant_time_eq_32(&prod.pubkey, &producer_pubkey) {
            matched_p_idx = Some(idx);
        }
    }
    let p_idx = matched_p_idx.ok_or(ReceiptVerifyError::Corrupt("ERR_KEYRING_UNKNOWN_PUBKEY"))?;
    let prod = &keyring.producers[p_idx];

    let payload_slice = &buf[PCR2_HEADER_LEN..body_end];
    let sig_prefix = build_pcr2_sig_prefix(
        &weights_sha256,
        epoch_id,
        mode,
        overall_decision,
        halted_slot,
        d2_u32,
        k_u32,
        ns_u32,
    );
    if !prod
        .ed25519_key
        .verify_strict_slices(&[&sig_prefix, payload_slice], &ed25519_sig)
    {
        return Err(ReceiptVerifyError::DigestMismatch(
            "ERR_PCR2_ED25519_VERIFY_FAILED",
        ));
    }

    // Enforce strict `(producer_pubkey, weights_sha256)` authorization binding
    let mut matched_w_idx: Option<usize> = None;
    for (w_i, aw) in prod.authorized_weights.iter().enumerate() {
        if constant_time_eq_32(&aw.bundle.file_sha256, &weights_sha256) {
            matched_w_idx = Some(w_i);
        }
    }
    let w_idx = matched_w_idx.ok_or(ReceiptVerifyError::Corrupt(
        "ERR_KEYRING_WEIGHTS_UNAUTHORIZED",
    ))?;

    if prod.exhausted_u64_max || epoch_id < prod.current_min_epoch {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_STALE_EPOCH"));
    }

    let matched_weights = &prod.authorized_weights[w_idx].bundle;
    if d2 != matched_weights.op.d2() || k != matched_weights.op.k() {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"));
    }
    if n_slots > MAX_PCR_SLOTS {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"));
    }

    let z_count = n_slots
        .checked_mul(d2)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"))?;
    let code_count = n_slots
        .checked_mul(k)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_PCR2_DIM_MISMATCH"))?;

    let sd_end = PCR2_HEADER_LEN
        .checked_add(n_slots)
        .ok_or(ReceiptVerifyError::Corrupt("ERR_OFFSET_OVERFLOW"))?;
    if sd_end > body_end {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_PAYLOAD"));
    }
    let rem_body = body_end.saturating_sub(sd_end);
    if z_count > rem_body
        || code_count > rem_body
        || z_count.saturating_add(code_count) > rem_body
    {
        return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_TRUNCATED_PAYLOAD"));
    }
    slot_decisions_out.clear();
    slot_decisions_out.extend_from_slice(&buf[PCR2_HEADER_LEN..sd_end]);
    for &sd in slot_decisions_out.iter() {
        if sd > SLOT_DECISION_REJECT_IN_SPAN_SHIFT && sd != SLOT_DECISION_UNEVALUATED {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_INVALID_SLOT_TAG"));
        }
    }

    let body = &buf[..body_end];
    let mut cursor = sd_end;
    z2_slots_out.resize(z_count, 0_i64);
    let mut z_idx = 0usize;
    while z_idx + 16 <= z_count && cursor + 16 <= body_end {
        let s = &body[cursor..cursor + 16];
        let w0 = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let w1 = u64::from_le_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        if ((w0 | w1) & 0x8080_8080_8080_8080) == 0 {
            let dst = &mut z2_slots_out[z_idx..z_idx + 16];
            dst[0] = zigzag_decode_u64(s[0] as u64);
            dst[1] = zigzag_decode_u64(s[1] as u64);
            dst[2] = zigzag_decode_u64(s[2] as u64);
            dst[3] = zigzag_decode_u64(s[3] as u64);
            dst[4] = zigzag_decode_u64(s[4] as u64);
            dst[5] = zigzag_decode_u64(s[5] as u64);
            dst[6] = zigzag_decode_u64(s[6] as u64);
            dst[7] = zigzag_decode_u64(s[7] as u64);
            dst[8] = zigzag_decode_u64(s[8] as u64);
            dst[9] = zigzag_decode_u64(s[9] as u64);
            dst[10] = zigzag_decode_u64(s[10] as u64);
            dst[11] = zigzag_decode_u64(s[11] as u64);
            dst[12] = zigzag_decode_u64(s[12] as u64);
            dst[13] = zigzag_decode_u64(s[13] as u64);
            dst[14] = zigzag_decode_u64(s[14] as u64);
            dst[15] = zigzag_decode_u64(s[15] as u64);
            cursor += 16;
            z_idx += 16;
        } else {
            let (val, next_cur) = decode_zigzag_leb128_i64(body, cursor)?;
            z2_slots_out[z_idx] = val;
            cursor = next_cur;
            z_idx += 1;
        }
    }
    while z_idx < z_count {
        let (val, next_cur) = decode_zigzag_leb128_i64(body, cursor)?;
        z2_slots_out[z_idx] = val;
        cursor = next_cur;
        z_idx += 1;
    }

    claimed_codes_out.clear();
    claimed_codes_out.reserve(code_count);
    for _ in 0..code_count {
        let (val, next_cur) = decode_zigzag_leb128_i128(body, cursor)?;
        claimed_codes_out.push(val);
        cursor = next_cur;
    }

    if cursor != body_end {
        return Err(ReceiptVerifyError::Corrupt(
            "ERR_PCR2_PAYLOAD_TRAILING_BYTES",
        ));
    }

    Ok((
        p_idx,
        w_idx,
        mode,
        overall_decision,
        halted_slot,
        d2,
        k,
        n_slots,
        epoch_id,
        receipt_sha256,
    ))
}

impl StreamVerifyScratch {
    /// Pre-allocate reusable stream scratch buffers sized to the maximum `(d2, k, n_heads)`
    /// across every spoke registered in `keyring`.
    pub fn with_capacity_for_keyring(keyring: &VerifiedKeyring, min_slots: usize) -> Self {
        let (max_d2, max_k, max_heads) = keyring.max_dimensions();
        let slots = min_slots.max(max_heads).max(1);
        Self {
            max_frame_bytes: MAX_STREAM_FRAME_BYTES,
            slot_decisions: Vec::with_capacity(slots),
            z2_slots: Vec::with_capacity(slots * max_d2),
            claimed_codes: Vec::with_capacity(slots * max_k),
            expected_slot_tags: Vec::with_capacity(slots),
            expected_codes: Vec::with_capacity(slots * max_k),
            z_i32_scratch: vec![0_i32; max_d2],
            u2_scratch: vec![0_i128; max_k],
            diff_scratch: vec![0_i128; max_k],
            single_code_scratch: Vec::with_capacity(max_k),
        }
    }

    fn verify_frame_keyring_inner(
        &mut self,
        keyring: &VerifiedKeyring,
        frame: &[u8],
    ) -> Result<(StreamFrameVerdict, usize, u64), ReceiptVerifyError> {
        let t_total = Instant::now();
        if frame.len() > self.max_frame_bytes {
            return Err(ReceiptVerifyError::Corrupt("ERR_STREAM_FRAME_TOO_LARGE"));
        }
        let (
            p_idx,
            w_idx,
            mode,
            overall_decision,
            halted_slot,
            d2,
            k,
            n_slots,
            epoch_id,
            receipt_sha256,
        ) = decode_pcr2_keyring_into_buffers(
            frame,
            keyring,
            &mut self.slot_decisions,
            &mut self.z2_slots,
            &mut self.claimed_codes,
        )?;

        let weights = &keyring.producers[p_idx].authorized_weights[w_idx].bundle;
        let t_kernel = Instant::now();
        if d2 != weights.op.d2() || k != weights.op.k() {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_WEIGHTS_DIM_MISMATCH"));
        }

        if mode == PCR_MODE_SINGLE_SLOT {
            let expected_tag = weights
                .op
                .evaluate_head_into(
                    0,
                    &self.z2_slots,
                    &mut self.z_i32_scratch,
                    &mut self.u2_scratch,
                    &mut self.diff_scratch,
                    &mut self.single_code_scratch,
                )
                .map_err(|e| match e {
                    FastCertError::InvalidArg => {
                        ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                    }
                    FastCertError::Overflow => ReceiptVerifyError::Overflow,
                })?;
            let (expected_halted, code_matches) = if expected_tag == SLOT_DECISION_PASS_QUANTIZED {
                (
                    NO_HALTED_SLOT,
                    self.claimed_codes == self.single_code_scratch,
                )
            } else {
                (0, self.claimed_codes.iter().all(|&c| c == 0))
            };
            if overall_decision != expected_tag
                || self.slot_decisions[0] != expected_tag
                || halted_slot != expected_halted
                || !code_matches
            {
                return Err(ReceiptVerifyError::DecisionMismatch(
                    "ERR_PCR_DECISION_OR_CODE_MISMATCH",
                ));
            }
            let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
            let total_us = t_total.elapsed().as_secs_f64() * 1e6;
            return Ok((
                StreamFrameVerdict {
                    format_version: FORMAT_VERSION_V2,
                    mode_str: "single_slot",
                    decision: slot_decision_name(expected_tag),
                    halted_slot: if expected_halted == NO_HALTED_SLOT {
                        None
                    } else {
                        Some(0)
                    },
                    n_slots: 1,
                    d2,
                    k,
                    epoch_id,
                    ed25519_verified: true,
                    producer_pubkey: Some(keyring.producers[p_idx].pubkey),
                    spoke_idx: Some((p_idx, w_idx)),
                    receipt_sha256,
                    verify_kernel_us: kernel_us,
                    verify_us: total_us,
                },
                p_idx,
                epoch_id,
            ));
        }

        let nh = weights.op.n_heads();
        if nh != n_slots && nh != 1 {
            return Err(ReceiptVerifyError::Corrupt("ERR_PCR_HEAD_COUNT_MISMATCH"));
        }
        self.expected_slot_tags.clear();
        self.expected_slot_tags
            .resize(n_slots, SLOT_DECISION_UNEVALUATED);
        self.expected_codes.clear();
        self.expected_codes.resize(n_slots * k, 0_i128);
        let mut halted_at: Option<usize> = None;

        for slot_idx in 0..n_slots {
            let head_idx = if nh == 1 { 0 } else { slot_idx };
            let z_row = &self.z2_slots[slot_idx * d2..(slot_idx + 1) * d2];
            let tag = weights
                .op
                .evaluate_head_into(
                    head_idx,
                    z_row,
                    &mut self.z_i32_scratch,
                    &mut self.u2_scratch,
                    &mut self.diff_scratch,
                    &mut self.single_code_scratch,
                )
                .map_err(|e| match e {
                    FastCertError::InvalidArg => {
                        ReceiptVerifyError::Corrupt("ERR_PCR_EVAL_INVALID_ARG")
                    }
                    FastCertError::Overflow => ReceiptVerifyError::Overflow,
                })?;
            self.expected_slot_tags[slot_idx] = tag;
            if tag == SLOT_DECISION_PASS_QUANTIZED {
                self.expected_codes[slot_idx * k..(slot_idx + 1) * k]
                    .copy_from_slice(&self.single_code_scratch);
            } else {
                halted_at = Some(slot_idx);
                break;
            }
        }
        let (expected_overall, expected_halted) = match halted_at {
            None => (MULTI_OVERALL_PASS_PACKET, NO_HALTED_SLOT),
            Some(idx) => (MULTI_OVERALL_HALTED_SLOT, idx as u32),
        };
        if overall_decision != expected_overall
            || halted_slot != expected_halted
            || self.slot_decisions != self.expected_slot_tags
            || self.claimed_codes != self.expected_codes
        {
            return Err(ReceiptVerifyError::DecisionMismatch(
                "ERR_PCR_MULTISLOT_DECISION_MISMATCH",
            ));
        }

        let kernel_us = t_kernel.elapsed().as_secs_f64() * 1e6;
        let total_us = t_total.elapsed().as_secs_f64() * 1e6;
        Ok((
            StreamFrameVerdict {
                format_version: FORMAT_VERSION_V2,
                mode_str: "multislot",
                decision: if halted_at.is_none() {
                    "PassPacket"
                } else {
                    "HaltedSlot"
                },
                halted_slot: halted_at,
                n_slots,
                d2,
                k,
                epoch_id,
                ed25519_verified: true,
                producer_pubkey: Some(keyring.producers[p_idx].pubkey),
                spoke_idx: Some((p_idx, w_idx)),
                receipt_sha256,
                verify_kernel_us: kernel_us,
                verify_us: total_us,
            },
            p_idx,
            epoch_id,
        ))
    }

    /// Verify a `PLATPCR2` stream frame against a mutable [`VerifiedKeyring`], enforcing
    /// `(producer_pubkey, weights_sha256)` authorization and per-producer `min_epoch` ratcheting.
    pub fn verify_frame_keyring(
        &mut self,
        keyring: &mut VerifiedKeyring,
        frame: &[u8],
    ) -> Result<StreamFrameVerdict, ReceiptVerifyError> {
        self.verify_frame_keyring_with_ratchet(keyring, None, frame)
    }

    /// Verify a `PLATPCR2` stream frame against `keyring` and an optional persistent
    /// [`EpochRatchetStore`], committing on-disk state atomically before advancing in-memory state.
    pub fn verify_frame_keyring_with_ratchet(
        &mut self,
        keyring: &mut VerifiedKeyring,
        ratchet: Option<&mut EpochRatchetStore>,
        frame: &[u8],
    ) -> Result<StreamFrameVerdict, ReceiptVerifyError> {
        let (verdict, p_idx, epoch_id) = self.verify_frame_keyring_inner(keyring, frame)?;
        let pk = keyring.producers[p_idx].pubkey;
        if let Some(store) = ratchet {
            store.advance_and_commit_atomic(&pk, epoch_id)?;
        }
        keyring.commit_epoch_ratchet(p_idx, epoch_id);
        Ok(verdict)
    }

    fn verify_receipt_keyring_summary_raw(
        &mut self,
        keyring: &VerifiedKeyring,
        pcr_bytes: &[u8],
    ) -> Result<(VerifiedReceiptSummary, usize, u64), ReceiptVerifyError> {
        let (verdict, p_idx, epoch_id) = self.verify_frame_keyring_inner(keyring, pcr_bytes)?;
        let (_, w_idx) = verdict.spoke_idx.unwrap_or((p_idx, 0));
        let prod = &keyring.producers[p_idx];
        let aw = &prod.authorized_weights[w_idx];
        let slot_names: Vec<&'static str> = self
            .slot_decisions
            .iter()
            .map(|&t| slot_decision_name(t))
            .collect();
        let code_opt = if verdict.mode_str == "single_slot" && verdict.decision == "PassQuantized" {
            Some(self.claimed_codes.clone())
        } else {
            None
        };
        let packet_opt = if verdict.mode_str == "multislot" && verdict.decision == "PassPacket" {
            let mut rows = Vec::with_capacity(verdict.n_slots);
            for s_idx in 0..verdict.n_slots {
                rows.push(
                    self.claimed_codes[s_idx * verdict.k..(s_idx + 1) * verdict.k].to_vec(),
                );
            }
            Some(rows)
        } else {
            None
        };
        let summary = VerifiedReceiptSummary {
            format_version: verdict.format_version,
            mode_str: verdict.mode_str,
            decision: verdict.decision,
            halted_slot: verdict.halted_slot,
            n_slots: verdict.n_slots,
            d2: verdict.d2,
            k: verdict.k,
            epoch_id: verdict.epoch_id,
            ed25519_verified: verdict.ed25519_verified,
            producer_pubkey: Some(prod.pubkey),
            producer_pubkey_hex: Some(prod.pubkey_hex.clone()),
            spoke_id: Some(prod.spoke_id.clone()),
            slot_decisions: slot_names,
            code: code_opt,
            packet: packet_opt,
            weights_sha256_hex: aw.weights_sha256_hex.clone(),
            receipt_sha256_hex: hex_encode_32(&verdict.receipt_sha256),
            verify_kernel_us: verdict.verify_kernel_us,
            verify_with_sha256_us: verdict.verify_us,
        };
        Ok((summary, p_idx, epoch_id))
    }

    fn verify_receipt_keyring_summary_impl(
        &mut self,
        keyring: &VerifiedKeyring,
        _unused: Option<()>,
        pcr_bytes: &[u8],
    ) -> Result<VerifiedReceiptSummary, ReceiptVerifyError> {
        let (summary, _, _) = self.verify_receipt_keyring_summary_raw(keyring, pcr_bytes)?;
        Ok(summary)
    }
}

// ---------------------------------------------------------------------------
// 4D. Persistent Atomic Per-Producer Epoch Ratchet (`EpochRatchetStore`, R2)
// ---------------------------------------------------------------------------

pub const EPOCH_RATCHET_STATE_VERSION: i128 = 1;

static RATCHET_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
struct RatchetProducerEntry {
    pubkey: [u8; 32],
    pubkey_hex: String,
    last_epoch: u64,
}

#[cfg(unix)]
#[inline]
const fn unix_o_nofollow_flag() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    ))]
    {
        0x0100
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "sparc64",
        ),
    ))]
    {
        0x20000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        ),
    ))]
    {
        0x8000
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "sparc64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            ),
        ),
    )))]
    {
        compile_error!(
            "Unsupported Unix OS/arch for O_NOFOLLOW; add explicit architecture constant to unix_o_nofollow_flag"
        );
        0
    }
}

#[inline]
fn is_nofollow_or_nonregular_open_error(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        if let Some(code) = err.raw_os_error() {
            // EISDIR (21), ELOOP (40 Linux, 62 BSD/macOS, 90 Linux-SPARC),
            // FreeBSD O_NOFOLLOW EMLINK (31), NetBSD/OpenBSD O_NOFOLLOW EFTYPE (79).
            if matches!(code, 21 | 31 | 40 | 62 | 79 | 90) {
                return true;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = err;
    }
    false
}

#[inline]
fn open_lock_file_nofollow(lock_path: &Path) -> Result<File, ReceiptVerifyError> {
    let mut lock_opts = OpenOptions::new();
    lock_opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        lock_opts.custom_flags(unix_o_nofollow_flag());
    }
    let lock_file = lock_opts.open(lock_path).map_err(|e| {
        if is_nofollow_or_nonregular_open_error(&e) {
            ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")
        } else {
            ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO")
        }
    })?;
    let fmeta = lock_file
        .metadata()
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO"))?;
    if !fmeta.file_type().is_file() {
        return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
    }
    Ok(lock_file)
}

#[inline]
fn read_state_file_nofollow(path: &Path) -> Result<Option<String>, ReceiptVerifyError> {
    let mut state_opts = OpenOptions::new();
    state_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        state_opts.custom_flags(unix_o_nofollow_flag());
    }
    let mut state_file = match state_opts.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if is_nofollow_or_nonregular_open_error(&e) => {
            return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
        }
        Err(_) => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO")),
    };
    let fmeta = state_file
        .metadata()
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO"))?;
    if !fmeta.file_type().is_file() {
        return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
    }
    let mut raw_bytes = Vec::new();
    state_file
        .read_to_end(&mut raw_bytes)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?;
    let raw_text = String::from_utf8(raw_bytes)
        .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?;
    Ok(Some(raw_text))
}

/// Persistent per-producer epoch ratchet backed by an OS-level exclusive advisory
/// file lock (`std::fs::File::try_lock` on `<path>.lock`, which needs Rust 1.89 or later) and
/// temp-file + `sync_all` + `fs::rename` commits (errors from the best-effort parent-directory sync after the rename are ignored).
///
/// Because advisory kernel locks are automatically released on file close/drop,
/// process exit, `SIGTERM`, or `SIGKILL`, the `.lock` file is never unlinked
/// (preventing concurrent-opener races and post-`SIGKILL` lockouts).
///
/// Security requirement: `--state-file`'s parent directory must be owned by and
/// restricted to trusted principals and must not be writable by untrusted users. The file has no integrity protection of its own, and a missing file loads as an empty ratchet: deleting or losing it re-opens replay of every epoch accepted so far.
/// On supported Unix targets (`macos`, `freebsd`, `netbsd`, `openbsd`, `dragonfly` with
/// `O_NOFOLLOW = 0x0100`; `linux` and `android` on `x86_64`, `x86`, `riscv64`, `s390x`,
/// `sparc64` with `0x20000`, and on `aarch64`, `arm`, `powerpc`, `powerpc64` with `0x8000`;
/// any other Unix OS/arch fails compilation via `compile_error!`), both `<path>.lock` and
/// `<path>` are opened with `O_NOFOLLOW` (`std::os::unix::fs::OpenOptionsExt::custom_flags`)
/// in addition to `symlink_metadata` pre-checks, so that a symlink put in place after the pre-check is refused at open. Other targets run only the pre-checks, which leaves a window between check and
/// open.
///
/// On-disk JSON format:
/// `{ "version": 1, "producers": { "<pubkey_hex>": <u64> } }`
pub struct EpochRatchetStore {
    path: PathBuf,
    _lock_file: File,
    producers: Vec<RatchetProducerEntry>,
}

impl EpochRatchetStore {
    /// Acquire OS-level exclusive advisory lock on `<path>.lock` and load/validate `path` if present; if `path` does not exist the store starts empty (no epoch recorded for any producer).
    ///
    /// Never overwrites or truncates a corrupt/malformed state file: returns
    /// `Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))` and releases the
    /// kernel advisory lock automatically when the `File` handle drops.
    pub fn load_locked(path: &Path) -> Result<Self, ReceiptVerifyError> {
        if path.as_os_str().is_empty() {
            return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_PATH"));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.is_dir() {
                return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO"));
            }
        }
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() || meta.is_dir() {
                return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
            }
        }

        let mut lock_os = path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);

        if let Ok(lmeta) = fs::symlink_metadata(&lock_path) {
            if lmeta.file_type().is_symlink() || lmeta.file_type().is_dir() {
                return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
            }
        }

        let lock_file = open_lock_file_nofollow(&lock_path)?;

        let mut acquired = false;
        for attempt in 0..50_u32 {
            match lock_file.try_lock() {
                Ok(()) => {
                    acquired = true;
                    break;
                }
                Err(TryLockError::WouldBlock) if attempt + 1 < 50 => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(TryLockError::WouldBlock) => {
                    return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_LOCKED"));
                }
                Err(TryLockError::Error(_)) => {
                    return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO"));
                }
            }
        }
        if !acquired {
            return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_LOCKED"));
        }

        let mut store = Self {
            path: path.to_path_buf(),
            _lock_file: lock_file,
            producers: Vec::new(),
        };

        match fs::symlink_metadata(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(store),
            Err(_) => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_IO")),
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
                }
            }
        }

        let raw_text = match read_state_file_nofollow(path)? {
            None => return Ok(store),
            Some(txt) => txt,
        };
        let root = parse_json_strict(&raw_text)
            .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?;
        let root_pairs = match root {
            JsonValue::Object(p) => p,
            _ => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")),
        };

        let mut saw_version = false;
        let mut prod_pairs_opt: Option<Vec<(String, JsonValue)>> = None;
        for (k, v) in root_pairs {
            match k.as_str() {
                "version" => match v {
                    JsonValue::Int(n) if n == EPOCH_RATCHET_STATE_VERSION => {
                        saw_version = true;
                    }
                    _ => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")),
                },
                "producers" => match v {
                    JsonValue::Object(ps) => prod_pairs_opt = Some(ps),
                    _ => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")),
                },
                _ => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")),
            }
        }

        if !saw_version {
            return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
        }
        let prod_pairs =
            prod_pairs_opt.ok_or(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?;

        let mut entries = Vec::with_capacity(prod_pairs.len());
        for (pk_hex_raw, ep_val) in prod_pairs {
            let pk = hex_decode_32(&pk_hex_raw)
                .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?;
            if !is_valid_canonical_pubkey(&pk) {
                return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
            }
            if entries
                .iter()
                .any(|e: &RatchetProducerEntry| constant_time_eq_32(&e.pubkey, &pk))
            {
                return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"));
            }
            let last_epoch = match ep_val {
                JsonValue::Int(n) => u64::try_from(n)
                    .map_err(|_| ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT"))?,
                _ => return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")),
            };
            entries.push(RatchetProducerEntry {
                pubkey: pk,
                pubkey_hex: hex_encode_32(&pk),
                last_epoch,
            });
        }
        entries.sort_by(|a, b| a.pubkey_hex.cmp(&b.pubkey_hex));
        store.producers = entries;
        Ok(store)
    }

    /// Require `epoch_id > prev_epoch` for `pubkey` if previously recorded.
    #[inline]
    pub fn check_epoch(&self, pubkey: &[u8; 32], epoch_id: u64) -> Result<(), ReceiptVerifyError> {
        for entry in &self.producers {
            if constant_time_eq_32(&entry.pubkey, pubkey) {
                if epoch_id <= entry.last_epoch {
                    return Err(ReceiptVerifyError::Corrupt("ERR_PCR2_NON_MONOTONIC_EPOCH"));
                }
                break;
            }
        }
        Ok(())
    }

    fn upsert_entry(entries: &mut Vec<RatchetProducerEntry>, pubkey: &[u8; 32], epoch_id: u64) {
        for entry in entries.iter_mut() {
            if constant_time_eq_32(&entry.pubkey, pubkey) {
                entry.last_epoch = epoch_id;
                return;
            }
        }
        entries.push(RatchetProducerEntry {
            pubkey: *pubkey,
            pubkey_hex: hex_encode_32(pubkey),
            last_epoch: epoch_id,
        });
        entries.sort_by(|a, b| a.pubkey_hex.cmp(&b.pubkey_hex));
    }

    fn write_producers_atomic(
        path: &Path,
        entries: &[RatchetProducerEntry],
    ) -> Result<(), ReceiptVerifyError> {
        use std::fmt::Write as _;

        let mut payload = String::with_capacity(64 + entries.len() * 88);
        payload.push_str("{\"version\":1,\"producers\":{");
        for (idx, entry) in entries.iter().enumerate() {
            if idx > 0 {
                payload.push(',');
            }
            let _ = write!(payload, "\"{}\":{}", entry.pubkey_hex, entry.last_epoch);
        }
        payload.push_str("}}\n");

        let seq = RATCHET_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}.{}", std::process::id(), seq));
        let tmp_path = PathBuf::from(tmp_os);

        let write_res = (|| -> io::Result<()> {
            let mut tf = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            tf.write_all(payload.as_bytes())?;
            tf.sync_all()?;
            drop(tf);
            fs::rename(&tmp_path, path)?;
            if let Some(parent) = path.parent() {
                let dir_path = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                if let Ok(df) = fs::File::open(dir_path) {
                    let _ = df.sync_all();
                }
            }
            Ok(())
        })();

        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
            return Err(ReceiptVerifyError::Corrupt("ERR_STATE_FILE_COMMIT"));
        }
        Ok(())
    }

    /// Stage candidate producer state, atomically write + `sync_all` + `fs::rename` over `self.path`,
    /// and mutate `self.producers` in memory **only after** `fs::rename` succeeds.
    pub fn advance_and_commit_atomic(
        &mut self,
        pubkey: &[u8; 32],
        epoch_id: u64,
    ) -> Result<(), ReceiptVerifyError> {
        self.check_epoch(pubkey, epoch_id)?;
        let mut candidate = self.producers.clone();
        Self::upsert_entry(&mut candidate, pubkey, epoch_id);
        Self::write_producers_atomic(&self.path, &candidate)?;
        self.producers = candidate;
        Ok(())
    }

    /// Atomically persist `{ "version": 1, "producers": { ... } }` via temp file + `sync_all` + `fs::rename`.
    pub fn commit_atomic(&self) -> Result<(), ReceiptVerifyError> {
        Self::write_producers_atomic(&self.path, &self.producers)
    }
}

// ---------------------------------------------------------------------------
// 5. Built-In Deterministic Self-Test (`platonic-verify --self-test` & `cargo test`)
// ---------------------------------------------------------------------------

pub fn run_self_test() -> Result<usize, String> {
    let mut checks: usize = 0;

    // 1. NIST FIPS 180-4 SHA-256 test vectors
    let nist_vectors: &[(&[u8], &str)] = &[
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for &(msg, expected_hex) in nist_vectors {
        let got = hex_encode_32(&sha256_bytes(msg));
        if got != expected_hex {
            return Err(format!("NIST SHA-256 mismatch: got {got}, expected {expected_hex}"));
        }
        checks += 1;
    }
    // 1,000,000 'a's NIST vector
    let million_a = vec![b'a'; 1_000_000];
    let got_million = hex_encode_32(&sha256_bytes(&million_a));
    if got_million != "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0" {
        return Err(format!("NIST 1M 'a' SHA-256 mismatch: got {got_million}"));
    }
    checks += 1;

    // 2. Single-slot 4-regime `.pcrw` + `.pcr` round-trip
    let spec = WeightsBundleSpec {
        d2: 6,
        k: 2,
        r: 2,
        r_span: 2,
        n_heads: 1,
        s: 1,
        s_mah: 10,
        s_span: 10,
        q_step: 2,
        eps_mah_sq: 16,
        eps_iso_sq: 16,
        eps_null_sq: 5,
        eps_span_sq: 10_000,
        q_flat: vec![1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        w_flat: vec![10, 0, 0, 10],
        w_span: vec![1, 0, 0, 1],
        mu_span_heads: vec![200, 100],
        h_heads: vec![1, 0],
        g_heads: vec![1, 0],
        tau_heads: vec![14],
    };
    let pcrw_bytes = encode_weights_pcrw(&spec).map_err(|e| format!("{e:?}"))?;
    let verified_w = VerifiedWeightsBundle::from_bytes(&pcrw_bytes).map_err(|e| format!("{e:?}"))?;

    let four_cases: &[([i64; 6], &str)] = &[
        ([20, 10, 1, -1, 0, 1], "PassQuantized"),
        ([12, 10, 1, -1, 0, 0], "AbstainMargin"),
        ([80, 10, 1, -1, 0, 1], "RejectInSpanShift"),
        ([80, 10, 5, -5, 0, 1], "RejectNullAnomaly"),
    ];
    let mut clean_pcr = Vec::new();
    for (z_arr, exp_dec) in four_cases {
        let pcr = mint_single_slot_receipt_pcr(&verified_w, z_arr).map_err(|e| format!("{e:?}"))?;
        if *exp_dec == "PassQuantized" {
            clean_pcr = pcr.clone();
        }
        let summary = verify_receipt_bytes_timed(&verified_w, &pcr).map_err(|e| format!("{e:?}"))?;
        if summary.decision != *exp_dec {
            return Err(format!(
                "4-regime self-test mismatch: got {}, expected {}",
                summary.decision, exp_dec
            ));
        }
        checks += 1;
    }

    // 3. Multi-slot L_lat = 4 PassPacket & HaltedSlot round-trip
    let multi_spec = WeightsBundleSpec {
        n_heads: 4,
        mu_span_heads: vec![200, 100, 200, 100, 200, 100, 200, 100],
        h_heads: vec![1, 0, 0, 1, 1, 0, 1, 0],
        g_heads: vec![1, 0, 0, 1, 1, 0, 1, 0],
        tau_heads: vec![14, 4, 14, 14],
        ..spec.clone()
    };
    let multi_pcrw = encode_weights_pcrw(&multi_spec).map_err(|e| format!("{e:?}"))?;
    let multi_w = VerifiedWeightsBundle::from_bytes(&multi_pcrw).map_err(|e| format!("{e:?}"))?;
    let mut z_slots_pass = Vec::new();
    for _ in 0..4 {
        z_slots_pass.extend_from_slice(&[20_i64, 10, 1, -1, 0, 1]);
    }
    let multi_pass_pcr =
        mint_multislot_receipt_pcr(&multi_w, 4, &z_slots_pass).map_err(|e| format!("{e:?}"))?;
    let multi_pass_sum =
        verify_receipt_bytes_timed(&multi_w, &multi_pass_pcr).map_err(|e| format!("{e:?}"))?;
    if multi_pass_sum.decision != "PassPacket" || multi_pass_sum.halted_slot.is_some() {
        return Err("Multi-slot PassPacket verification failed".to_string());
    }
    checks += 1;

    let mut z_slots_halt = z_slots_pass.clone();
    z_slots_halt[2 * 6] = 80; // Pure in-span shift on slot 2
    let multi_halt_pcr =
        mint_multislot_receipt_pcr(&multi_w, 4, &z_slots_halt).map_err(|e| format!("{e:?}"))?;
    let multi_halt_sum =
        verify_receipt_bytes_timed(&multi_w, &multi_halt_pcr).map_err(|e| format!("{e:?}"))?;
    if multi_halt_sum.decision != "HaltedSlot" || multi_halt_sum.halted_slot != Some(2) {
        return Err("Multi-slot HaltedSlot(2) verification failed".to_string());
    }
    checks += 1;

    // 4. Tamper, truncation, wrong-weights, forged decision, and overflow exit codes
    // 4a. 1-bit flip in `.pcr` -> EXIT_TAMPER_OR_CORRUPT (1)
    let mut flipped_pcr = clean_pcr.clone();
    let mid = flipped_pcr.len() / 2;
    flipped_pcr[mid] ^= 0x01;
    match verify_receipt_bytes_timed(&verified_w, &flipped_pcr) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on 1-bit flip, got {other:?}")),
    }

    // 4b. Truncated `.pcr` & trailing byte -> EXIT_TAMPER_OR_CORRUPT (1)
    let trunc_pcr = &clean_pcr[..clean_pcr.len() - 1];
    match verify_receipt_bytes_timed(&verified_w, trunc_pcr) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on truncated pcr, got {other:?}")),
    }
    let mut extra_pcr = clean_pcr.clone();
    extra_pcr.push(0x00);
    match verify_receipt_bytes_timed(&verified_w, &extra_pcr) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on trailing byte, got {other:?}")),
    }

    // 4c. Wrong operator weights SHA-256 -> EXIT_TAMPER_OR_CORRUPT (1)
    let mut other_spec = spec.clone();
    other_spec.tau_heads = vec![15];
    let other_pcrw = encode_weights_pcrw(&other_spec).map_err(|e| format!("{e:?}"))?;
    let other_w = VerifiedWeightsBundle::from_bytes(&other_pcrw).map_err(|e| format!("{e:?}"))?;
    match verify_receipt_bytes_timed(&other_w, &clean_pcr) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on wrong weights, got {other:?}")),
    }

    // 4d. Re-signed forged decision (`PassQuantized` claimed on pure in-span OOD vector) -> EXIT_DECISION_MISMATCH (2)
    let forged_pcr = encode_receipt_pcr_raw(
        PCR_MODE_SINGLE_SLOT,
        SLOT_DECISION_PASS_QUANTIZED,
        NO_HALTED_SLOT,
        6,
        2,
        1,
        &verified_w.file_sha256,
        &[SLOT_DECISION_PASS_QUANTIZED],
        &[80, 10, 1, -1, 0, 1],
        &[40, 5],
    )
    .map_err(|e| format!("{e:?}"))?;
    match verify_receipt_bytes_timed(&verified_w, &forged_pcr) {
        Err(e) if e.exit_code() == EXIT_DECISION_MISMATCH => checks += 1,
        other => return Err(format!("Expected exit 2 on forged decision, got {other:?}")),
    }

    // 4e. Validly signed `i128` overflow receipt -> EXIT_OVERFLOW (3)
    let d_ov = 512usize;
    let k_ov = 2usize;
    let s_ov = 1_000_000_i64;
    let mut q_ov = vec![0_i64; d_ov * k_ov];
    q_ov[0] = s_ov;
    q_ov[k_ov + 1] = s_ov;
    let ov_spec = WeightsBundleSpec {
        d2: d_ov,
        k: k_ov,
        r: 1,
        r_span: 1,
        n_heads: 1,
        s: s_ov,
        s_mah: 1,
        s_span: 1,
        q_step: 4,
        eps_mah_sq: 10,
        eps_iso_sq: 10,
        eps_null_sq: 1_i128 << 120,
        eps_span_sq: 1_i128 << 120,
        q_flat: q_ov,
        w_flat: vec![1, 0],
        w_span: vec![1, 0],
        mu_span_heads: vec![0, 0],
        h_heads: vec![1, 0],
        g_heads: vec![1],
        tau_heads: vec![0],
    };
    let ov_pcrw = encode_weights_pcrw(&ov_spec).map_err(|e| format!("{e:?}"))?;
    let ov_w = VerifiedWeightsBundle::from_bytes(&ov_pcrw).map_err(|e| format!("{e:?}"))?;
    let ov_z = vec![1_000_000_i64; d_ov];
    let ov_pcr = encode_receipt_pcr_raw(
        PCR_MODE_SINGLE_SLOT,
        SLOT_DECISION_ABSTAIN_MARGIN,
        0,
        d_ov,
        k_ov,
        1,
        &ov_w.file_sha256,
        &[SLOT_DECISION_ABSTAIN_MARGIN],
        &ov_z,
        &[0, 0],
    )
    .map_err(|e| format!("{e:?}"))?;
    match verify_receipt_bytes_timed(&ov_w, &ov_pcr) {
        Err(e) if e.exit_code() == EXIT_OVERFLOW => checks += 1,
        other => return Err(format!("Expected exit 3 on i128 overflow, got {other:?}")),
    }

    // 5. FIPS 180-4 SHA-512 + RFC 8032 Ed25519 + canonical malleability self-tests
    let ed_checks = run_ed25519_self_test()?;
    checks += ed_checks;

    // 6. Canonical zigzag-LEB128 i64/i128 round-trip & malformed varint rejection
    let i64_edges: &[i64] = &[
        0,
        -1,
        1,
        -64,
        63,
        -65,
        64,
        -8192,
        8191,
        i32::MIN as i64,
        i32::MAX as i64,
        i64::MIN,
        i64::MAX,
    ];
    for &v in i64_edges {
        let mut enc = Vec::new();
        encode_zigzag_leb128_i64(v, &mut enc);
        if enc.len() > 10 {
            return Err(format!("i64 varint exceeded 10 bytes: len={}", enc.len()));
        }
        let (dec, next) = decode_zigzag_leb128_i64(&enc, 0).map_err(|e| format!("{e:?}"))?;
        if dec != v || next != enc.len() {
            return Err(format!("i64 varint mismatch on {v}: got ({dec}, {next})"));
        }
    }
    checks += 1;

    let i128_edges: &[i128] = &[0, -1, 1, -10_000, 10_000, i128::MIN, i128::MAX];
    for &v in i128_edges {
        let mut enc = Vec::new();
        encode_zigzag_leb128_i128(v, &mut enc);
        if enc.len() > 19 {
            return Err(format!("i128 varint exceeded 19 bytes: len={}", enc.len()));
        }
        let (dec, next) = decode_zigzag_leb128_i128(&enc, 0).map_err(|e| format!("{e:?}"))?;
        if dec != v || next != enc.len() {
            return Err(format!("i128 varint mismatch on {v}: got ({dec}, {next})"));
        }
    }
    checks += 1;

    // Reject overlong non-canonical `[0x80, 0x00]`, 11-byte varint, and 10th-byte overflow `0x02`
    let bad_varints: &[&[u8]] = &[
        &[0x80, 0x00],
        &[0x81, 0x80, 0x00],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
        &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02],
    ];
    for &bv in bad_varints {
        match decode_zigzag_leb128_i64(bv, 0) {
            Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
            other => return Err(format!("Expected exit 1 on malformed varint, got {other:?}")),
        }
    }

    // 7. Signed & unsigned `PLATPCR2` round-trip, `S + L` malleability, wrong-pubkey, & stale-epoch
    let seed_honest = [0x42_u8; 32];
    let pk_honest = ed25519_pubkey_from_seed(&seed_honest);
    let seed_other = [0x99_u8; 32];
    let pk_other = ed25519_pubkey_from_seed(&seed_other);

    let pcr2_signed =
        mint_single_slot_receipt_pcr_v2(&verified_w, &[20, 10, 1, -1, 0, 1], 7, Some(&seed_honest))
            .map_err(|e| format!("{e:?}"))?;
    let pol_strict = ReceiptVerifyPolicy {
        required_pubkey: Some(pk_honest),
        min_epoch: 7,
    };
    let sum_v2 = verify_receipt_any_timed(&verified_w, &pcr2_signed, &pol_strict)
        .map_err(|e| format!("{e:?}"))?;
    if sum_v2.format_version != 2
        || sum_v2.epoch_id != 7
        || !sum_v2.ed25519_verified
        || sum_v2.decision != "PassQuantized"
    {
        return Err(format!("Unexpected PLATPCR2 summary: {sum_v2:?}"));
    }
    checks += 1;

    // 7a. Malleable `S + L` signature with valid recomputed trailing SHA-256 -> exit 1
    let mut mal_pcr2 = pcr2_signed.clone();
    let mut orig_sig = [0_u8; 64];
    orig_sig.copy_from_slice(&mal_pcr2[112..176]);
    let mal_sig = make_malleable_sig_s_plus_l(&orig_sig);
    mal_pcr2[112..176].copy_from_slice(&mal_sig);
    let body_end_v2 = mal_pcr2.len() - SHA256_LEN;
    let new_sha = sha256_bytes(&mal_pcr2[..body_end_v2]);
    mal_pcr2[body_end_v2..].copy_from_slice(&new_sha);
    match verify_receipt_any_timed(&verified_w, &mal_pcr2, &pol_strict) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on S+L malleable PLATPCR2, got {other:?}")),
    }

    // 7b. Wrong producer public key -> exit 1
    let pol_wrong_pk = ReceiptVerifyPolicy {
        required_pubkey: Some(pk_other),
        min_epoch: 0,
    };
    match verify_receipt_any_timed(&verified_w, &pcr2_signed, &pol_wrong_pk) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on wrong pubkey, got {other:?}")),
    }

    // 7c. Stale epoch_id < min_epoch -> exit 1
    let pol_stale = ReceiptVerifyPolicy {
        required_pubkey: Some(pk_honest),
        min_epoch: 8,
    };
    match verify_receipt_any_timed(&verified_w, &pcr2_signed, &pol_stale) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on stale epoch_id, got {other:?}")),
    }

    // 7d. Unsigned PLATPCR2 or PLATPCR1 downgrade rejected when pubkey required -> exit 1
    let pcr2_unsigned =
        mint_single_slot_receipt_pcr_v2(&verified_w, &[20, 10, 1, -1, 0, 1], 7, None)
            .map_err(|e| format!("{e:?}"))?;
    match verify_receipt_any_timed(&verified_w, &pcr2_unsigned, &pol_strict) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on unsigned PLATPCR2 with pubkey policy, got {other:?}")),
    }
    match verify_receipt_any_timed(&verified_w, &clean_pcr, &pol_strict) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on PLATPCR1 downgrade, got {other:?}")),
    }

    // 7e. Multi-slot PLATPCR2 + StreamVerifyScratch parity
    let multi_v2 = mint_multislot_receipt_pcr_v2(
        &multi_w,
        4,
        &z_slots_pass,
        11,
        Some(&seed_honest),
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut scratch = StreamVerifyScratch::with_capacity_for(&multi_w, 4);
    let stream_verdict = scratch
        .verify_frame(
            &multi_w,
            &multi_v2,
            &ReceiptVerifyPolicy {
                required_pubkey: Some(pk_honest),
                min_epoch: 11,
            },
        )
        .map_err(|e| format!("{e:?}"))?;
    if stream_verdict.decision != "PassPacket"
        || stream_verdict.epoch_id != 11
        || !stream_verdict.ed25519_verified
    {
        return Err(format!("Unexpected stream verdict: {stream_verdict:?}"));
    }
    checks += 1;

    // 8. v0.6 Multi-producer Ed25519 keyring (`platonic_keyring_v1`), cross-spoke spoofing,
    //    and independent per-producer `--monotonic-epochs` enforcement
    let spec_b = WeightsBundleSpec {
        d2: 8,
        q_flat: vec![1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ..spec.clone()
    };
    let spec_c = WeightsBundleSpec {
        d2: 12,
        q_flat: vec![
            1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        ..spec.clone()
    };
    let pcrw_b = encode_weights_pcrw(&spec_b).map_err(|e| format!("{e:?}"))?;
    let pcrw_c = encode_weights_pcrw(&spec_c).map_err(|e| format!("{e:?}"))?;
    let verified_w_b = VerifiedWeightsBundle::from_bytes(&pcrw_b).map_err(|e| format!("{e:?}"))?;
    let verified_w_c = VerifiedWeightsBundle::from_bytes(&pcrw_c).map_err(|e| format!("{e:?}"))?;

    let seed_b = [0x55_u8; 32];
    let pk_b = ed25519_pubkey_from_seed(&seed_b);
    let seed_c = [0x66_u8; 32];
    let pk_c = ed25519_pubkey_from_seed(&seed_c);

    let keyring_json = format!(
        "{{\"schema_version\":\"platonic_keyring_v1\",\"monotonic_epochs\":true,\"spokes\":[\
         {{\"spoke_id\":\"spoke_a\",\"pubkey\":\"{}\",\"weights_pcrw_path\":\"a.pcrw\",\"weights_sha256\":\"{}\",\"min_epoch\":10}},\
         {{\"spoke_id\":\"spoke_b\",\"pubkey\":\"{}\",\"weights_pcrw_path\":\"b.pcrw\",\"weights_sha256\":\"{}\",\"min_epoch\":1}},\
         {{\"spoke_id\":\"spoke_c\",\"pubkey\":\"{}\",\"weights_pcrw_paths\":[\"c.pcrw\"],\"allowed_weights_sha256\":[\"{}\"],\"min_epoch\":50}}\
         ]}}",
        hex_encode_32(&pk_honest),
        hex_encode_32(&verified_w.file_sha256),
        hex_encode_32(&pk_b),
        hex_encode_32(&verified_w_b.file_sha256),
        hex_encode_32(&pk_c),
        hex_encode_32(&verified_w_c.file_sha256),
    );
    let mut keyring = VerifiedKeyring::from_json_str_with_loader(&keyring_json, 0, false, |path| {
        match path {
            "a.pcrw" => Ok(pcrw_bytes.clone()),
            "b.pcrw" => Ok(pcrw_b.clone()),
            "c.pcrw" => Ok(pcrw_c.clone()),
            _ => Err(ReceiptVerifyError::Corrupt("ERR_IO_READ_WEIGHTS")),
        }
    })
    .map_err(|e| format!("{e:?}"))?;

    let mut kr_scratch = StreamVerifyScratch::with_capacity_for_keyring(&keyring, 4);
    let f_a10 =
        mint_single_slot_receipt_pcr_v2(&verified_w, &[20, 10, 1, -1, 0, 1], 10, Some(&seed_honest))
            .map_err(|e| format!("{e:?}"))?;
    let f_b1 = mint_single_slot_receipt_pcr_v2(
        &verified_w_b,
        &[20, 10, 1, -1, 0, 1, 0, 0],
        1,
        Some(&seed_b),
    )
    .map_err(|e| format!("{e:?}"))?;
    let f_c50 = mint_single_slot_receipt_pcr_v2(
        &verified_w_c,
        &[20, 10, 1, -1, 0, 1, 0, 0, 0, 0, 0, 0],
        50,
        Some(&seed_c),
    )
    .map_err(|e| format!("{e:?}"))?;

    // Valid heterogeneous frames across all 3 spokes
    let va = kr_scratch
        .verify_frame_keyring(&mut keyring, &f_a10)
        .map_err(|e| format!("{e:?}"))?;
    let vb = kr_scratch
        .verify_frame_keyring(&mut keyring, &f_b1)
        .map_err(|e| format!("{e:?}"))?;
    let vc = kr_scratch
        .verify_frame_keyring(&mut keyring, &f_c50)
        .map_err(|e| format!("{e:?}"))?;
    if va.d2 != 6 || vb.d2 != 8 || vc.d2 != 12 {
        return Err("Heterogeneous keyring d2 dispatch mismatch".to_string());
    }
    checks += 1;

    // 8a. Replay of spoke_a epoch 10 under monotonic_epochs=true -> ERR_PCR2_STALE_EPOCH (exit 1)
    match kr_scratch.verify_frame_keyring(&mut keyring, &f_a10) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT && e.code_str() == "ERR_PCR2_STALE_EPOCH" => {
            checks += 1;
        }
        other => return Err(format!("Expected ERR_PCR2_STALE_EPOCH on monotonic replay, got {other:?}")),
    }

    // 8b. Spoke_b epoch 2 still succeeds independently even though spoke_a is at min_epoch=11 and spoke_c at 51!
    let f_b2 = mint_single_slot_receipt_pcr_v2(
        &verified_w_b,
        &[20, 10, 1, -1, 0, 1, 0, 0],
        2,
        Some(&seed_b),
    )
    .map_err(|e| format!("{e:?}"))?;
    kr_scratch
        .verify_frame_keyring(&mut keyring, &f_b2)
        .map_err(|e| format!("{e:?}"))?;
    checks += 1;

    // 8c. Cross-spoke spoofing: spoke_a private key validly signs a receipt claiming spoke_b's `.pcrw`!
    let spoof_ab = mint_single_slot_receipt_pcr_v2(
        &verified_w_b,
        &[20, 10, 1, -1, 0, 1, 0, 0],
        99,
        Some(&seed_honest),
    )
    .map_err(|e| format!("{e:?}"))?;
    match kr_scratch.verify_frame_keyring(&mut keyring, &spoof_ab) {
        Err(e)
            if e.exit_code() == EXIT_TAMPER_OR_CORRUPT
                && e.code_str() == "ERR_KEYRING_WEIGHTS_UNAUTHORIZED" =>
        {
            checks += 1;
        }
        other => {
            return Err(format!(
                "Expected ERR_KEYRING_WEIGHTS_UNAUTHORIZED on cross-spoke spoof, got {other:?}"
            ))
        }
    }

    // 8d. Unknown producer pubkey (`seed_other`) -> ERR_KEYRING_UNKNOWN_PUBKEY (exit 1)
    let unknown_pk_frame =
        mint_single_slot_receipt_pcr_v2(&verified_w, &[20, 10, 1, -1, 0, 1], 99, Some(&seed_other))
            .map_err(|e| format!("{e:?}"))?;
    match kr_scratch.verify_frame_keyring(&mut keyring, &unknown_pk_frame) {
        Err(e)
            if e.exit_code() == EXIT_TAMPER_OR_CORRUPT
                && e.code_str() == "ERR_KEYRING_UNKNOWN_PUBKEY" =>
        {
            checks += 1;
        }
        other => {
            return Err(format!(
                "Expected ERR_KEYRING_UNKNOWN_PUBKEY on unregistered signer, got {other:?}"
            ))
        }
    }

    // 8e. PLATPCR1 & unsigned PLATPCR2 downgrade rejected under keyring -> exit 1
    match kr_scratch.verify_frame_keyring(&mut keyring, &clean_pcr) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on PLATPCR1 keyring downgrade, got {other:?}")),
    }
    match kr_scratch.verify_frame_keyring(&mut keyring, &pcr2_unsigned) {
        Err(e) if e.exit_code() == EXIT_TAMPER_OR_CORRUPT => checks += 1,
        other => return Err(format!("Expected exit 1 on unsigned PLATPCR2 keyring downgrade, got {other:?}")),
    }

    // 8f. Strict JSON parser duplicate-key and float-forbidden negative controls
    match parse_json_strict("{\"a\":1,\"a\":2}") {
        Err(e) if e.code_str() == "ERR_KEYRING_DUPLICATE_JSON_KEY" => checks += 1,
        other => return Err(format!("Expected ERR_KEYRING_DUPLICATE_JSON_KEY, got {other:?}")),
    }
    match parse_json_strict("{\"min_epoch\":1.5}") {
        Err(e) if e.code_str() == "ERR_KEYRING_FLOAT_FORBIDDEN" => checks += 1,
        other => return Err(format!("Expected ERR_KEYRING_FLOAT_FORBIDDEN, got {other:?}")),
    }

    // 9. v2.0 `r = 0, r_span = 0` 0-byte `mu_span` `.pcrw` wire encoding & pre-alloc guard
    let zero_rank_spec = WeightsBundleSpec {
        d2: 4,
        k: 2,
        r: 0,
        r_span: 0,
        n_heads: 1,
        s: 1,
        s_mah: 10,
        s_span: 0,
        q_step: 2,
        eps_mah_sq: 16,
        eps_iso_sq: 16,
        eps_null_sq: 5,
        eps_span_sq: 0,
        q_flat: vec![1, 0, 0, 1, 0, 0, 0, 0],
        w_flat: vec![],
        w_span: vec![],
        mu_span_heads: vec![],
        h_heads: vec![1, 0],
        g_heads: vec![],
        tau_heads: vec![2],
    };
    let zr_pcrw = encode_weights_pcrw(&zero_rank_spec).map_err(|e| format!("{e:?}"))?;
    if zr_pcrw.len() != PCRW_HEADER_LEN + PCRW_SCALARS_LEN + 64 + 16 + 16 + SHA256_LEN {
        return Err(format!("Unexpected r=0, r_span=0 .pcrw length: {}", zr_pcrw.len()));
    }
    let zr_w = VerifiedWeightsBundle::from_bytes(&zr_pcrw).map_err(|e| format!("{e:?}"))?;
    let zr_pcr = mint_single_slot_receipt_pcr_v2(&zr_w, &[20, 10, 0, 0], 1, Some(&seed_honest))
        .map_err(|e| format!("{e:?}"))?;
    let zr_sum = verify_receipt_any_timed(&zr_w, &zr_pcr, &ReceiptVerifyPolicy::default())
        .map_err(|e| format!("{e:?}"))?;
    if zr_sum.decision != "PassQuantized" {
        return Err(format!("Unexpected r=0, r_span=0 decision: {}", zr_sum.decision));
    }
    checks += 1;

    // Pre-alloc rejection on crafted `(n_slots=1, d2=0xFFFFFFFF)` unsigned PLATPCR2 frame
    let mut huge_frame = Vec::with_capacity(PCR2_HEADER_LEN + 3 + SHA256_LEN);
    huge_frame.extend_from_slice(PCR2_MAGIC);
    huge_frame.extend_from_slice(&FORMAT_VERSION_V2.to_le_bytes());
    huge_frame.push(PCR_MODE_SINGLE_SLOT);
    huge_frame.push(SLOT_DECISION_PASS_QUANTIZED);
    huge_frame.push(PCR2_AUTH_UNSIGNED);
    huge_frame.push(0_u8);
    huge_frame.extend_from_slice(&NO_HALTED_SLOT.to_le_bytes());
    huge_frame.extend_from_slice(&0xFFFF_FFFF_u32.to_le_bytes());
    huge_frame.extend_from_slice(&2_u32.to_le_bytes());
    huge_frame.extend_from_slice(&1_u32.to_le_bytes());
    huge_frame.extend_from_slice(&3_u64.to_le_bytes());
    huge_frame.extend_from_slice(&1_u64.to_le_bytes());
    huge_frame.extend_from_slice(&verified_w.file_sha256);
    huge_frame.extend_from_slice(&[0_u8; 32]);
    huge_frame.extend_from_slice(&[0_u8; 64]);
    huge_frame.extend_from_slice(&[0_u8; 3]);
    let huge_sha = sha256_bytes(&huge_frame);
    huge_frame.extend_from_slice(&huge_sha);
    match verify_receipt_any_timed(&verified_w, &huge_frame, &ReceiptVerifyPolicy::default()) {
        Err(e) if e.code_str() == "ERR_PCR2_DIM_MISMATCH" => checks += 1,
        other => return Err(format!("Expected ERR_PCR2_DIM_MISMATCH on huge header, got {other:?}")),
    }
    match DecodedReceiptV2::from_bytes_verified(&huge_frame, &ReceiptVerifyPolicy::default()) {
        Err(e) if e.code_str() == "ERR_PCR2_TRUNCATED_PAYLOAD" => checks += 1,
        other => return Err(format!("Expected ERR_PCR2_TRUNCATED_PAYLOAD on standalone huge header, got {other:?}")),
    }

    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_receipt_codec_and_sha256_self_test() {
        let count = run_self_test().expect("self-test must pass");
        assert!(count >= 30, "expected >= 30 self-test checks, got {count}");
    }

    #[test]
    fn test_epoch_ratchet_store_rollback_on_commit_failure() {
        use crate::ed25519::ed25519_pubkey_from_seed;

        let dir = std::env::temp_dir().join(format!(
            "platonic_ratchet_unit_{}_{}",
            std::process::id(),
            RATCHET_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");

        let state_path = dir.join("ratchet.json");
        let pk_a = ed25519_pubkey_from_seed(&[0x91_u8; 32]);
        let pk_b = ed25519_pubkey_from_seed(&[0x92_u8; 32]);

        let test_res = (|| -> Result<(), String> {
            let mut store =
                EpochRatchetStore::load_locked(&state_path).map_err(|e| format!("{e:?}"))?;
            store
                .advance_and_commit_atomic(&pk_a, 7)
                .map_err(|e| format!("{e:?}"))?;
            let saved = fs::read(&state_path).map_err(|e| format!("{e:?}"))?;

            // Replace regular file with an empty directory so `fs::rename` fails (`EISDIR`).
            fs::remove_file(&state_path).map_err(|e| format!("{e:?}"))?;
            fs::create_dir(&state_path).map_err(|e| format!("{e:?}"))?;

            match store.advance_and_commit_atomic(&pk_a, 8) {
                Err(e) if e.code_str() == "ERR_STATE_FILE_COMMIT" => {}
                other => return Err(format!("expected ERR_STATE_FILE_COMMIT, got {other:?}")),
            }

            // In-memory `producers` MUST still have `pk_a: 7`, NOT `8`.
            store
                .check_epoch(&pk_a, 8)
                .map_err(|e| format!("failed commit mutated in-memory state: {e:?}"))?;

            // Restore regular file and commit `pk_b: 3`; persisted JSON must preserve `pk_a: 7`.
            fs::remove_dir(&state_path).map_err(|e| format!("{e:?}"))?;
            fs::write(&state_path, &saved).map_err(|e| format!("{e:?}"))?;
            store
                .advance_and_commit_atomic(&pk_b, 3)
                .map_err(|e| format!("{e:?}"))?;

            drop(store);
            let reloaded =
                EpochRatchetStore::load_locked(&state_path).map_err(|e| format!("{e:?}"))?;
            reloaded
                .check_epoch(&pk_a, 8)
                .map_err(|e| format!("persisted state leaked failed epoch 8: {e:?}"))?;
            if reloaded.check_epoch(&pk_a, 7).is_ok() {
                return Err("expected epoch 7 replay to be rejected".to_string());
            }
            if reloaded.check_epoch(&pk_b, 3).is_ok() {
                return Err("expected pk_b epoch 3 replay to be rejected".to_string());
            }
            Ok(())
        })();

        let _ = fs::remove_dir_all(&dir);
        if let Err(msg) = test_res {
            panic!("{msg}");
        }
    }

    #[test]
    fn test_pcrw_rejects_v1_header_version() {
        let spec = WeightsBundleSpec {
            d2: 4,
            k: 2,
            r: 0,
            r_span: 0,
            n_heads: 1,
            s: 1,
            s_mah: 10,
            s_span: 0,
            q_step: 2,
            eps_mah_sq: 16,
            eps_iso_sq: 16,
            eps_null_sq: 5,
            eps_span_sq: 0,
            q_flat: vec![1, 0, 0, 1, 0, 0, 0, 0],
            w_flat: vec![],
            w_span: vec![],
            mu_span_heads: vec![],
            h_heads: vec![1, 0],
            g_heads: vec![],
            tau_heads: vec![2],
        };
        let pcrw_v2 = encode_weights_pcrw(&spec).expect("encode v2 weights");
        assert_eq!(
            read_u32_le(&pcrw_v2, 8).expect("version field"),
            PCRW_FORMAT_VERSION
        );
        VerifiedWeightsBundle::from_bytes(&pcrw_v2).expect("v2 weights must decode");

        let mut pcrw_v1 = pcrw_v2.clone();
        pcrw_v1[8..12].copy_from_slice(&FORMAT_VERSION_V1.to_le_bytes());
        let body_end = pcrw_v1.len() - SHA256_LEN;
        let new_sha = sha256_bytes(&pcrw_v1[..body_end]);
        pcrw_v1[body_end..].copy_from_slice(&new_sha);
        match VerifiedWeightsBundle::from_bytes(&pcrw_v1) {
            Err(ReceiptVerifyError::Corrupt(code)) => {
                assert_eq!(code, "ERR_PCRW_UNSUPPORTED_VERSION");
            }
            Ok(_) => panic!("expected ERR_PCRW_UNSUPPORTED_VERSION for v1 .pcrw"),
            Err(other) => panic!("unexpected error for v1 .pcrw: {other:?}"),
        }
    }

    #[test]
    fn test_epoch_ratchet_advisory_lock_contention_release_and_corrupt_lock() {
        let dir = std::env::temp_dir().join(format!(
            "platonic_ratchet_adv_lock_{}_{}",
            std::process::id(),
            RATCHET_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp lock test dir");

        let state_path = dir.join("ratchet.json");
        let lock_path = dir.join("ratchet.json.lock");

        let store1 = EpochRatchetStore::load_locked(&state_path).expect("acquire initial lock");
        assert!(lock_path.is_file(), "advisory lock file should exist");

        // Concurrent acquisition on the same state file fails closed with ERR_STATE_FILE_LOCKED
        match EpochRatchetStore::load_locked(&state_path) {
            Err(ReceiptVerifyError::Corrupt(code)) => assert_eq!(code, "ERR_STATE_FILE_LOCKED"),
            Ok(_) => panic!("expected ERR_STATE_FILE_LOCKED while held"),
            Err(other) => panic!("unexpected lock contention error: {other:?}"),
        }

        // Dropping releases the kernel advisory lock immediately without unlinking lock_path
        drop(store1);
        assert!(
            lock_path.is_file(),
            "advisory lock file must not be unlinked on drop"
        );
        let store2 =
            EpochRatchetStore::load_locked(&state_path).expect("re-acquire after drop");
        drop(store2);

        // Directory at lock_path must fail closed with ERR_STATE_FILE_CORRUPT
        let bad_state_path = dir.join("dir_lock_state.json");
        let bad_lock_path = dir.join("dir_lock_state.json.lock");
        fs::create_dir(&bad_lock_path).expect("create dir at lock path");
        match EpochRatchetStore::load_locked(&bad_state_path) {
            Err(ReceiptVerifyError::Corrupt(code)) => assert_eq!(code, "ERR_STATE_FILE_CORRUPT"),
            Ok(_) => panic!("expected ERR_STATE_FILE_CORRUPT when lock_path is a directory"),
            Err(other) => panic!("unexpected dir-lock error: {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_epoch_ratchet_rejects_symlinks_on_lock_and_state_files() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!(
            "platonic_ratchet_nofollow_{}_{}",
            std::process::id(),
            RATCHET_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp nofollow test dir");

        let sentinel_bytes = b"sentinel_untouched_target\n";
        let target_file = dir.join("target_victim.txt");
        fs::write(&target_file, sentinel_bytes).expect("write target file");
        let missing_target = dir.join("nonexistent_dangling_target.txt");

        // 1. Symlink at `<state>.lock` (existing target and dangling target) rejected without touching target
        let state_a = dir.join("state_a.json");
        let lock_a = dir.join("state_a.json.lock");
        symlink(&target_file, &lock_a).expect("symlink lock_a -> target_file");
        assert_eq!(
            open_lock_file_nofollow(&lock_a).unwrap_err(),
            ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")
        );
        match EpochRatchetStore::load_locked(&state_a) {
            Err(ReceiptVerifyError::Corrupt(code)) => assert_eq!(code, "ERR_STATE_FILE_CORRUPT"),
            Ok(_) => panic!("expected symlink lock_a to be rejected"),
            Err(other) => panic!("unexpected error on symlink lock_a: {other:?}"),
        }
        assert_eq!(fs::read(&target_file).expect("read target"), sentinel_bytes);

        fs::remove_file(&lock_a).expect("remove lock_a symlink");
        symlink(&missing_target, &lock_a).expect("dangling symlink lock_a");
        assert_eq!(
            open_lock_file_nofollow(&lock_a).unwrap_err(),
            ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")
        );
        match EpochRatchetStore::load_locked(&state_a) {
            Err(ReceiptVerifyError::Corrupt(code)) => assert_eq!(code, "ERR_STATE_FILE_CORRUPT"),
            Ok(_) => panic!("expected dangling symlink lock_a to be rejected"),
            Err(other) => panic!("unexpected error on dangling lock_a: {other:?}"),
        }
        assert!(!missing_target.exists(), "dangling symlink target must not be created");

        // 2. Symlink at `<state>` (pointing to valid ratchet JSON or sentinel) rejected without following
        let valid_target = dir.join("valid_ratchet_target.json");
        fs::write(&valid_target, b"{\"version\":1,\"producers\":{}}\n")
            .expect("write valid ratchet target");
        let state_b = dir.join("state_b.json");
        symlink(&valid_target, &state_b).expect("symlink state_b -> valid_target");
        assert_eq!(
            read_state_file_nofollow(&state_b).unwrap_err(),
            ReceiptVerifyError::Corrupt("ERR_STATE_FILE_CORRUPT")
        );
        match EpochRatchetStore::load_locked(&state_b) {
            Err(ReceiptVerifyError::Corrupt(code)) => assert_eq!(code, "ERR_STATE_FILE_CORRUPT"),
            Ok(_) => panic!("expected symlink state_b to be rejected"),
            Err(other) => panic!("unexpected error on symlink state_b: {other:?}"),
        }
        assert_eq!(
            fs::read(&valid_target).expect("read valid_target"),
            b"{\"version\":1,\"producers\":{}}\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
