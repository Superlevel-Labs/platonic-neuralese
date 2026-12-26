#![forbid(unsafe_code)]

//! FIPS 180-4 SHA-512 and RFC 8032 Ed25519 (`GF(2^255 - 19)`) in safe Rust. Research prototype, not independently audited.
//! Origin: written for this project with AI coding-assistant support; not an original design; see `NOTICE` and `SECURITY.md`. The field arithmetic follows the public-domain curve25519-donna radix-2^51 scheme, the inversion uses the ref10 addition chain, and point arithmetic, decoding, signing and verification follow the formulas and procedure of RFC 8032.
//! No external crates and no `unsafe` blocks:
//! - Streaming FIPS 180-4 SHA-512 (`Sha512State`, `sha512_bytes`, `sha512_slices`)
//! - Radix-`2^51` `[u64; 5]` field arithmetic over `p = 2^255 - 19` using widened `u128` products
//! - Complete extended twisted Edwards `(X : Y : Z : T)` curve arithmetic (`-x^2 + y^2 = 1 + d x^2 y^2`)
//! - `OnceLock`-cached 4-bit radix-16 fixed-base table for `[s]B` and 4-bit windowed `[k]A`
//! - Exact 512-bit scalar reduction modulo `L = 2^252 + 27742317777372353535851937790883648493`
//! - Verification (`ed25519_verify_strict` / `ed25519_verify_strict_slices`) by the cofactorless RFC 8032 §5.1.7 equation `[S]B = R + [k]A`,
//!   rejecting `S >= L`, non-canonical encodings of `A` and `R` (`y >= 2^255 - 19`, negative-zero `x = -0`) and the 8 small-order public keys (`[8]A == neutral`);
//!   mixed-order public keys and small-order `R` are not rejected. Signing is not constant time and does not erase secrets: do not sign with a key that matters.

use std::sync::{Arc, Mutex, OnceLock};

// ---------------------------------------------------------------------------
// 1. FIPS 180-4 SHA-512
// ---------------------------------------------------------------------------

const SHA512_H0: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

macro_rules! sha512_round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
        let s1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
        let ch = ($e & $f) ^ ((!$e) & $g);
        let temp1 = $h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add($k)
            .wrapping_add($w);
        let s0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
        let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
        $d = $d.wrapping_add(temp1);
        $h = temp1.wrapping_add(s0.wrapping_add(maj));
    }};
}

macro_rules! sha512_sched {
    ($w:ident, $j:expr) => {{
        let v15 = $w[($j + 1) & 15];
        let s0 = v15.rotate_right(1) ^ v15.rotate_right(8) ^ (v15 >> 7);
        let v2 = $w[($j + 14) & 15];
        let s1 = v2.rotate_right(19) ^ v2.rotate_right(61) ^ (v2 >> 6);
        let next = $w[$j & 15]
            .wrapping_add(s0)
            .wrapping_add($w[($j + 9) & 15])
            .wrapping_add(s1);
        $w[$j & 15] = next;
        next
    }};
}

macro_rules! sha512_pass16_sched {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:ident, $base:expr) => {{
        sha512_round!($a, $b, $c, $d, $e, $f, $g, $h, SHA512_K[$base], sha512_sched!($w, 0));
        sha512_round!($h, $a, $b, $c, $d, $e, $f, $g, SHA512_K[$base + 1], sha512_sched!($w, 1));
        sha512_round!($g, $h, $a, $b, $c, $d, $e, $f, SHA512_K[$base + 2], sha512_sched!($w, 2));
        sha512_round!($f, $g, $h, $a, $b, $c, $d, $e, SHA512_K[$base + 3], sha512_sched!($w, 3));
        sha512_round!($e, $f, $g, $h, $a, $b, $c, $d, SHA512_K[$base + 4], sha512_sched!($w, 4));
        sha512_round!($d, $e, $f, $g, $h, $a, $b, $c, SHA512_K[$base + 5], sha512_sched!($w, 5));
        sha512_round!($c, $d, $e, $f, $g, $h, $a, $b, SHA512_K[$base + 6], sha512_sched!($w, 6));
        sha512_round!($b, $c, $d, $e, $f, $g, $h, $a, SHA512_K[$base + 7], sha512_sched!($w, 7));
        sha512_round!($a, $b, $c, $d, $e, $f, $g, $h, SHA512_K[$base + 8], sha512_sched!($w, 8));
        sha512_round!($h, $a, $b, $c, $d, $e, $f, $g, SHA512_K[$base + 9], sha512_sched!($w, 9));
        sha512_round!($g, $h, $a, $b, $c, $d, $e, $f, SHA512_K[$base + 10], sha512_sched!($w, 10));
        sha512_round!($f, $g, $h, $a, $b, $c, $d, $e, SHA512_K[$base + 11], sha512_sched!($w, 11));
        sha512_round!($e, $f, $g, $h, $a, $b, $c, $d, SHA512_K[$base + 12], sha512_sched!($w, 12));
        sha512_round!($d, $e, $f, $g, $h, $a, $b, $c, SHA512_K[$base + 13], sha512_sched!($w, 13));
        sha512_round!($c, $d, $e, $f, $g, $h, $a, $b, SHA512_K[$base + 14], sha512_sched!($w, 14));
        sha512_round!($b, $c, $d, $e, $f, $g, $h, $a, SHA512_K[$base + 15], sha512_sched!($w, 15));
    }};
}

#[inline(always)]
#[allow(unused_assignments)]
fn sha512_compress_block(state: &mut [u64; 8], block: &[u8]) {
    debug_assert_eq!(block.len(), 128);
    let mut w = [0_u64; 16];
    for i in 0..16 {
        let base = i * 8;
        w[i] = u64::from_be_bytes([
            block[base],
            block[base + 1],
            block[base + 2],
            block[base + 3],
            block[base + 4],
            block[base + 5],
            block[base + 6],
            block[base + 7],
        ]);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    sha512_round!(a, b, c, d, e, f, g, h, SHA512_K[0], w[0]);
    sha512_round!(h, a, b, c, d, e, f, g, SHA512_K[1], w[1]);
    sha512_round!(g, h, a, b, c, d, e, f, SHA512_K[2], w[2]);
    sha512_round!(f, g, h, a, b, c, d, e, SHA512_K[3], w[3]);
    sha512_round!(e, f, g, h, a, b, c, d, SHA512_K[4], w[4]);
    sha512_round!(d, e, f, g, h, a, b, c, SHA512_K[5], w[5]);
    sha512_round!(c, d, e, f, g, h, a, b, SHA512_K[6], w[6]);
    sha512_round!(b, c, d, e, f, g, h, a, SHA512_K[7], w[7]);
    sha512_round!(a, b, c, d, e, f, g, h, SHA512_K[8], w[8]);
    sha512_round!(h, a, b, c, d, e, f, g, SHA512_K[9], w[9]);
    sha512_round!(g, h, a, b, c, d, e, f, SHA512_K[10], w[10]);
    sha512_round!(f, g, h, a, b, c, d, e, SHA512_K[11], w[11]);
    sha512_round!(e, f, g, h, a, b, c, d, SHA512_K[12], w[12]);
    sha512_round!(d, e, f, g, h, a, b, c, SHA512_K[13], w[13]);
    sha512_round!(c, d, e, f, g, h, a, b, SHA512_K[14], w[14]);
    sha512_round!(b, c, d, e, f, g, h, a, SHA512_K[15], w[15]);

    sha512_pass16_sched!(a, b, c, d, e, f, g, h, w, 16);
    sha512_pass16_sched!(a, b, c, d, e, f, g, h, w, 32);
    sha512_pass16_sched!(a, b, c, d, e, f, g, h, w, 48);
    sha512_pass16_sched!(a, b, c, d, e, f, g, h, w, 64);

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Incremental FIPS 180-4 SHA-512 state.
#[derive(Clone)]
pub struct Sha512State {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bytes: u128,
}

impl Default for Sha512State {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512State {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: SHA512_H0,
            buf: [0_u8; 128],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u128);
        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            let block = self.buf;
            sha512_compress_block(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }

        let mut chunks = data.chunks_exact(128);
        for chunk in &mut chunks {
            sha512_compress_block(&mut self.state, chunk);
        }

        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len: u128 = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            for b in &mut self.buf[self.buf_len..128] {
                *b = 0;
            }
            let block = self.buf;
            sha512_compress_block(&mut self.state, &block);
            self.buf = [0_u8; 128];
        } else {
            for b in &mut self.buf[self.buf_len..112] {
                *b = 0;
            }
        }
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let last_block = self.buf;
        sha512_compress_block(&mut self.state, &last_block);

        let mut out = [0_u8; 64];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Compute FIPS 180-4 SHA-512 over a contiguous byte slice.
#[inline]
pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512State::new();
    h.update(data);
    h.finalize()
}

/// Compute FIPS 180-4 SHA-512 over segmented byte slices without intermediate allocation.
#[inline]
pub fn sha512_slices(slices: &[&[u8]]) -> [u8; 64] {
    let mut h = Sha512State::new();
    for s in slices {
        h.update(s);
    }
    h.finalize()
}

// ---------------------------------------------------------------------------
// 2. Prime Field GF(2^255 - 19) in Radix-2^51 (`[u64; 5]`)
// ---------------------------------------------------------------------------

const MASK51: u64 = (1_u64 << 51) - 1;

#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

const FE_ZERO: Fe = Fe([0, 0, 0, 0, 0]);
const FE_ONE: Fe = Fe([1, 0, 0, 0, 0]);

// d = -121665 / 121666 mod (2^255 - 19)
// Canonical LE hex: a3785913ca4deb75abd841414d0a700098e879777940c78c73fe6f2bee6c0352
const D_BYTES_LE: [u8; 32] = [
    0xa3, 0x78, 0x59, 0x13, 0xca, 0x4d, 0xeb, 0x75, 0xab, 0xd8, 0x41, 0x41, 0x4d, 0x0a, 0x70, 0x00,
    0x98, 0xe8, 0x79, 0x77, 0x79, 0x40, 0xc7, 0x8c, 0x73, 0xfe, 0x6f, 0x2b, 0xee, 0x6c, 0x03, 0x52,
];

// sqrt(-1) = 2^((p - 1) / 4) mod (2^255 - 19)
// Canonical LE hex: b0a00e4a271beec478e42fad0618432fa7d7fb3d99004d2b0bdfc14f8024832b
const SQRT_M1_BYTES_LE: [u8; 32] = [
    0xb0, 0xa0, 0x0e, 0x4a, 0x27, 0x1b, 0xee, 0xc4, 0x78, 0xe4, 0x2f, 0xad, 0x06, 0x18, 0x43, 0x2f,
    0xa7, 0xd7, 0xfb, 0x3d, 0x99, 0x00, 0x4d, 0x2b, 0x0b, 0xdf, 0xc1, 0x4f, 0x80, 0x24, 0x83, 0x2b,
];

// Basepoint B compressed LE encoding: y = 4 / 5 mod p, x_0 = 0
const BASEPOINT_BYTES_LE: [u8; 32] = [
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
];

#[inline]
const fn load_u64_le_const(s: &[u8; 32], off: usize) -> u64 {
    u64::from_le_bytes([
        s[off],
        s[off + 1],
        s[off + 2],
        s[off + 3],
        s[off + 4],
        s[off + 5],
        s[off + 6],
        s[off + 7],
    ])
}

#[inline]
fn load_u64_le(s: &[u8]) -> u64 {
    u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
}

#[inline]
const fn fe_from_bytes_unchecked(bytes: &[u8; 32]) -> Fe {
    let l0 = load_u64_le_const(bytes, 0) & MASK51;
    let l1 = (load_u64_le_const(bytes, 6) >> 3) & MASK51;
    let l2 = (load_u64_le_const(bytes, 12) >> 6) & MASK51;
    let l3 = (load_u64_le_const(bytes, 19) >> 1) & MASK51;
    let l4 = (load_u64_le_const(bytes, 24) >> 12) & MASK51;
    Fe([l0, l1, l2, l3, l4])
}

#[inline]
const fn fe_carry(a: Fe) -> Fe {
    let mut l0 = a.0[0];
    let mut l1 = a.0[1];
    let mut l2 = a.0[2];
    let mut l3 = a.0[3];
    let mut l4 = a.0[4];

    l1 += l0 >> 51;
    l0 &= MASK51;
    l2 += l1 >> 51;
    l1 &= MASK51;
    l3 += l2 >> 51;
    l2 &= MASK51;
    l4 += l3 >> 51;
    l3 &= MASK51;
    let c4 = l4 >> 51;
    l4 &= MASK51;
    l0 += 19 * c4;
    l1 += l0 >> 51;
    l0 &= MASK51;

    Fe([l0, l1, l2, l3, l4])
}

const CURVE_D: Fe = fe_from_bytes_unchecked(&D_BYTES_LE);
const CURVE_2D: Fe = fe_carry(Fe([
    CURVE_D.0[0] * 2,
    CURVE_D.0[1] * 2,
    CURVE_D.0[2] * 2,
    CURVE_D.0[3] * 2,
    CURVE_D.0[4] * 2,
]));
const SQRT_M1: Fe = fe_from_bytes_unchecked(&SQRT_M1_BYTES_LE);

#[inline]
fn fe_to_bytes(a: Fe) -> [u8; 32] {
    let r = fe_carry(a);
    let mut l0 = r.0[0];
    let mut l1 = r.0[1];
    let mut l2 = r.0[2];
    let mut l3 = r.0[3];
    let mut l4 = r.0[4];

    // Second carry pass ensures 0 <= l_i < 2^51 for all i = 0..5.
    l2 += l1 >> 51;
    l1 &= MASK51;
    l3 += l2 >> 51;
    l2 &= MASK51;
    l4 += l3 >> 51;
    l3 &= MASK51;
    l0 += 19 * (l4 >> 51);
    l4 &= MASK51;
    l1 += l0 >> 51;
    l0 &= MASK51;

    // Canonical reduction: q = 1 iff X >= 2^255 - 19 (i.e., X + 19 >= 2^255).
    let mut q = (l0 + 19) >> 51;
    q = (l1 + q) >> 51;
    q = (l2 + q) >> 51;
    q = (l3 + q) >> 51;
    q = (l4 + q) >> 51;

    l0 += 19 * q;
    l1 += l0 >> 51;
    l0 &= MASK51;
    l2 += l1 >> 51;
    l1 &= MASK51;
    l3 += l2 >> 51;
    l2 &= MASK51;
    l4 += l3 >> 51;
    l3 &= MASK51;
    l4 &= MASK51;

    let mut out = [0_u8; 32];
    let w0 = l0 | (l1 << 51);
    let w1 = (l1 >> 13) | (l2 << 38);
    let w2 = (l2 >> 26) | (l3 << 25);
    let w3 = (l3 >> 39) | (l4 << 12);
    out[0..8].copy_from_slice(&w0.to_le_bytes());
    out[8..16].copy_from_slice(&w1.to_le_bytes());
    out[16..24].copy_from_slice(&w2.to_le_bytes());
    out[24..32].copy_from_slice(&w3.to_le_bytes());
    out
}

/// Strictly decode canonical 255-bit field element `y < 2^255 - 19` (ignoring bit 255).
#[inline]
fn fe_from_bytes_strict(bytes: &[u8; 32]) -> Option<Fe> {
    let mut masked = *bytes;
    masked[31] &= 0x7F;
    let fe = fe_from_bytes_unchecked(&masked);
    let canonical = fe_to_bytes(fe);
    let mut diff: u8 = 0;
    for (&a, &b) in canonical.iter().zip(masked.iter()) {
        diff |= a ^ b;
    }
    if diff == 0 {
        Some(fe)
    } else {
        None
    }
}

#[inline]
fn fe_eq(a: Fe, b: Fe) -> bool {
    let ba = fe_to_bytes(a);
    let bb = fe_to_bytes(b);
    let mut diff: u8 = 0;
    for (&x, &y) in ba.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[inline]
fn fe_add(a: Fe, b: Fe) -> Fe {
    fe_carry(Fe([
        a.0[0] + b.0[0],
        a.0[1] + b.0[1],
        a.0[2] + b.0[2],
        a.0[3] + b.0[3],
        a.0[4] + b.0[4],
    ]))
}

#[inline]
fn fe_sub(a: Fe, b: Fe) -> Fe {
    // Add 4 * p so each limb stays strictly positive for any b.0[i] < 2^52.
    const P4_0: u64 = (1_u64 << 53) - 76;
    const P4_REST: u64 = (1_u64 << 53) - 4;
    fe_carry(Fe([
        (a.0[0] + P4_0) - b.0[0],
        (a.0[1] + P4_REST) - b.0[1],
        (a.0[2] + P4_REST) - b.0[2],
        (a.0[3] + P4_REST) - b.0[3],
        (a.0[4] + P4_REST) - b.0[4],
    ]))
}

#[inline]
fn fe_neg(a: Fe) -> Fe {
    fe_sub(FE_ZERO, a)
}

#[inline]
fn fe_mul(a: Fe, b: Fe) -> Fe {
    let a0 = a.0[0] as u128;
    let a1 = a.0[1] as u128;
    let a2 = a.0[2] as u128;
    let a3 = a.0[3] as u128;
    let a4 = a.0[4] as u128;

    let b0 = b.0[0] as u128;
    let b1 = b.0[1] as u128;
    let b2 = b.0[2] as u128;
    let b3 = b.0[3] as u128;
    let b4 = b.0[4] as u128;

    let b1_19 = 19 * b1;
    let b2_19 = 19 * b2;
    let b3_19 = 19 * b3;
    let b4_19 = 19 * b4;

    let t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
    let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
    let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
    let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
    let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

    let mut r0 = (t0 as u64) & MASK51;
    t1 += t0 >> 51;
    let mut r1 = (t1 as u64) & MASK51;
    t2 += t1 >> 51;
    let mut r2 = (t2 as u64) & MASK51;
    t3 += t2 >> 51;
    let r3 = (t3 as u64) & MASK51;
    t4 += t3 >> 51;
    let r4 = (t4 as u64) & MASK51;

    let c4 = t4 >> 51;
    let r0_wrap = (r0 as u128) + 19 * c4;
    r0 = (r0_wrap as u64) & MASK51;
    r1 += (r0_wrap >> 51) as u64;
    r2 += r1 >> 51;
    r1 &= MASK51;

    Fe([r0, r1, r2, r3, r4])
}

#[inline(always)]
fn fe_sq(a: Fe) -> Fe {
    let a0 = a.0[0] as u128;
    let a1 = a.0[1] as u128;
    let a2 = a.0[2] as u128;
    let a3 = a.0[3] as u128;
    let a4 = a.0[4] as u128;

    let d0 = 2 * a0;
    let d1 = 2 * a1;
    let a1_38 = 38 * a1;
    let a2_38 = 38 * a2;
    let a3_38 = 38 * a3;
    let a3_19 = 19 * a3;
    let a4_19 = 19 * a4;

    let t0 = a0 * a0 + a1_38 * a4 + a2_38 * a3;
    let mut t1 = d0 * a1 + a2_38 * a4 + a3_19 * a3;
    let mut t2 = d0 * a2 + a1 * a1 + a3_38 * a4;
    let mut t3 = d0 * a3 + d1 * a2 + a4_19 * a4;
    let mut t4 = d0 * a4 + d1 * a3 + a2 * a2;

    let mut r0 = (t0 as u64) & MASK51;
    t1 += t0 >> 51;
    let mut r1 = (t1 as u64) & MASK51;
    t2 += t1 >> 51;
    let mut r2 = (t2 as u64) & MASK51;
    t3 += t2 >> 51;
    let r3 = (t3 as u64) & MASK51;
    t4 += t3 >> 51;
    let r4 = (t4 as u64) & MASK51;

    let c4 = t4 >> 51;
    let r0_wrap = (r0 as u128) + 19 * c4;
    r0 = (r0_wrap as u64) & MASK51;
    r1 += (r0_wrap >> 51) as u64;
    r2 += r1 >> 51;
    r1 &= MASK51;

    Fe([r0, r1, r2, r3, r4])
}

#[inline]
fn fe_sq_n(mut a: Fe, n: usize) -> Fe {
    for _ in 0..n {
        a = fe_sq(a);
    }
    a
}

/// Returns `(z^(2^250 - 1), z^11)` via the addition chain of the public-domain `ref10` implementation.
fn fe_pow_2_250_minus_1(z: Fe) -> (Fe, Fe) {
    let z2 = fe_sq(z);
    let t0 = fe_sq_n(z2, 2);
    let z9 = fe_mul(z, t0);
    let z11 = fe_mul(z2, z9);
    let t1 = fe_sq(z11);
    let z_5_0 = fe_mul(z9, t1);

    let z_10_0 = fe_mul(fe_sq_n(z_5_0, 5), z_5_0);
    let z_20_0 = fe_mul(fe_sq_n(z_10_0, 10), z_10_0);
    let z_40_0 = fe_mul(fe_sq_n(z_20_0, 20), z_20_0);
    let z_50_0 = fe_mul(fe_sq_n(z_40_0, 10), z_10_0);
    let z_100_0 = fe_mul(fe_sq_n(z_50_0, 50), z_50_0);
    let z_200_0 = fe_mul(fe_sq_n(z_100_0, 100), z_100_0);
    let z_250_0 = fe_mul(fe_sq_n(z_200_0, 50), z_50_0);
    (z_250_0, z11)
}

/// Multiplicative inverse `z^(p - 2) = z^(2^255 - 21) mod p`.
fn fe_invert(z: Fe) -> Fe {
    let (z_250_0, z11) = fe_pow_2_250_minus_1(z);
    fe_mul(fe_sq_n(z_250_0, 5), z11)
}

/// Square-root exponentiation `z^((p - 5) / 8) = z^(2^252 - 3) mod p`.
fn fe_pow2523(z: Fe) -> Fe {
    let (z_250_0, _) = fe_pow_2_250_minus_1(z);
    fe_mul(fe_sq_n(z_250_0, 2), z)
}

// ---------------------------------------------------------------------------
// 3. Extended Twisted Edwards Curve (`-x^2 + y^2 = 1 + d x^2 y^2`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

const EXT_IDENTITY: ExtPoint = ExtPoint {
    x: FE_ZERO,
    y: FE_ONE,
    z: FE_ONE,
    t: FE_ZERO,
};

/// Complete unified extended twisted Edwards point addition (`add-2008-hwcd-3`, RFC 8032 §5.1.4).
#[inline(always)]
fn point_add(p1: &ExtPoint, p2: &ExtPoint) -> ExtPoint {
    let a = fe_mul(fe_sub(p1.y, p1.x), fe_sub(p2.y, p2.x));
    let b = fe_mul(fe_add(p1.y, p1.x), fe_add(p2.y, p2.x));
    let c = fe_mul(fe_mul(p1.t, CURVE_2D), p2.t);
    let z2_dbl = fe_add(p2.z, p2.z);
    let d = fe_mul(p1.z, z2_dbl);
    let e = fe_sub(b, a);
    let f = fe_sub(d, c);
    let g = fe_add(d, c);
    let h = fe_add(b, a);
    ExtPoint {
        x: fe_mul(e, f),
        y: fe_mul(g, h),
        t: fe_mul(e, h),
        z: fe_mul(f, g),
    }
}

/// Dedicated extended twisted Edwards point doubling (`dbl-2008-hwcd`, RFC 8032 §5.1.4).
#[inline(always)]
fn point_double(p: &ExtPoint) -> ExtPoint {
    let a = fe_sq(p.x);
    let b = fe_sq(p.y);
    let z_sq = fe_sq(p.z);
    let c = fe_add(z_sq, z_sq);
    let h = fe_add(a, b);
    let x_plus_y_sq = fe_sq(fe_add(p.x, p.y));
    let e = fe_sub(h, x_plus_y_sq);
    let g = fe_sub(a, b);
    let f = fe_add(c, g);
    ExtPoint {
        x: fe_mul(e, f),
        y: fe_mul(g, h),
        t: fe_mul(e, h),
        z: fe_mul(f, g),
    }
}

#[inline]
fn point_neg(p: &ExtPoint) -> ExtPoint {
    ExtPoint {
        x: fe_neg(p.x),
        y: p.y,
        z: p.z,
        t: fe_neg(p.t),
    }
}

/// Compress an extended point to canonical 32-byte RFC 8032 §5.1.2 encoding.
fn compress_edwards(p: &ExtPoint) -> [u8; 32] {
    let z_inv = fe_invert(p.z);
    let x = fe_mul(p.x, z_inv);
    let y = fe_mul(p.y, z_inv);
    let x_bytes = fe_to_bytes(x);
    let mut y_bytes = fe_to_bytes(y);
    y_bytes[31] |= (x_bytes[0] & 1) << 7;
    y_bytes
}

/// Strict canonical RFC 8032 §5.1.3 point decompression (`y < p`, valid root, `!(x == 0 && sign == 1)`).
fn decompress_edwards_strict(bytes: &[u8; 32]) -> Option<ExtPoint> {
    let x_sign = (bytes[31] >> 7) & 1;
    let y = fe_from_bytes_strict(bytes)?;
    let y2 = fe_sq(y);
    let u = fe_sub(y2, FE_ONE);
    let v = fe_add(fe_mul(CURVE_D, y2), FE_ONE);

    let v2 = fe_sq(v);
    let v3 = fe_mul(v2, v);
    let v7 = fe_mul(fe_sq(v3), v);
    let uv3 = fe_mul(u, v3);
    let uv7 = fe_mul(u, v7);
    let mut x = fe_mul(uv3, fe_pow2523(uv7));

    let vx2 = fe_mul(v, fe_sq(x));
    if !fe_eq(vx2, u) {
        if fe_eq(vx2, fe_neg(u)) {
            x = fe_mul(x, SQRT_M1);
        } else {
            return None;
        }
    }

    let x_bytes = fe_to_bytes(x);
    if x_bytes == [0_u8; 32] && x_sign == 1 {
        return None;
    }
    if (x_bytes[0] & 1) != x_sign {
        x = fe_neg(x);
    }

    Some(ExtPoint {
        x,
        y,
        z: FE_ONE,
        t: fe_mul(x, y),
    })
}

/// Check whether an extended curve point has small order, i.e. lies in the 8-torsion subgroup (`[8]P == (0 : 1 : 1 : 0)`).
#[inline]
fn is_small_order_point(p: &ExtPoint) -> bool {
    let p2 = point_double(p);
    let p4 = point_double(&p2);
    let p8 = point_double(&p4);
    fe_eq(p8.x, FE_ZERO) && fe_eq(p8.y, p8.z)
}

/// Return `true` iff `pk` canonically decompresses to one of the 8 small-order points (`[8]A == neutral`). A mixed-order key (prime-order point plus a small-order point) returns `false`.
#[inline]
pub fn is_small_order_pubkey(pk: &[u8; 32]) -> bool {
    match decompress_edwards_strict(pk) {
        Some(pt) => is_small_order_point(&pt),
        None => false,
    }
}

/// Return `true` iff `pk` is a canonical Edwards25519 point and is not one of the 8 small-order points. Mixed-order keys (keys with a torsion component) return `true`.
#[inline]
pub fn is_valid_canonical_pubkey(pk: &[u8; 32]) -> bool {
    match decompress_edwards_strict(pk) {
        Some(pt) => !is_small_order_point(&pt),
        None => false,
    }
}

/// Precomputed affine Niels coordinates `(y - x, y + x, 2 * d * x * y)` (`Z = 1`) for `7M` mixed addition.
#[derive(Clone, Copy, Debug)]
struct AffineNielsPoint {
    y_minus_x: Fe,
    y_plus_x: Fe,
    xy_2d: Fe,
}

const AFFINE_NIELS_IDENTITY: AffineNielsPoint = AffineNielsPoint {
    y_minus_x: FE_ONE,
    y_plus_x: FE_ONE,
    xy_2d: FE_ZERO,
};

#[inline(always)]
fn point_add_affine_niels(p1: &ExtPoint, p2: &AffineNielsPoint) -> ExtPoint {
    let a = fe_mul(fe_sub(p1.y, p1.x), p2.y_minus_x);
    let b = fe_mul(fe_add(p1.y, p1.x), p2.y_plus_x);
    let c = fe_mul(p1.t, p2.xy_2d);
    let d = fe_add(p1.z, p1.z);
    let e = fe_sub(b, a);
    let f = fe_sub(d, c);
    let g = fe_add(d, c);
    let h = fe_add(b, a);
    ExtPoint {
        x: fe_mul(e, f),
        y: fe_mul(g, h),
        t: fe_mul(e, h),
        z: fe_mul(f, g),
    }
}

/// Build a 64-window radix-16 affine Niels table using Montgomery's simultaneous inversion (`1` single `fe_invert`).
fn build_point_radix16_table(base_pt: &ExtPoint) -> Box<[[AffineNielsPoint; 16]; 64]> {
    let mut ext_pts = Vec::with_capacity(64 * 15);
    let mut cur_base = *base_pt;
    for win in 0..64 {
        let mut cur_mult = cur_base;
        ext_pts.push(cur_mult);
        for _ in 2..16 {
            cur_mult = point_add(&cur_mult, &cur_base);
            ext_pts.push(cur_mult);
        }
        if win + 1 < 64 {
            for _ in 0..4 {
                cur_base = point_double(&cur_base);
            }
        }
    }

    // Montgomery simultaneous inversion of all 960 non-zero projective Z coordinates (`Z != 0` on complete Edwards)
    let n = ext_pts.len();
    let mut prefix = Vec::with_capacity(n);
    prefix.push(ext_pts[0].z);
    for idx in 1..n {
        let prev = prefix[idx - 1];
        prefix.push(fe_mul(prev, ext_pts[idx].z));
    }
    let mut inv_acc = fe_invert(prefix[n - 1]);
    let mut z_invs = vec![FE_ONE; n];
    for idx in (1..n).rev() {
        z_invs[idx] = fe_mul(inv_acc, prefix[idx - 1]);
        inv_acc = fe_mul(inv_acc, ext_pts[idx].z);
    }
    z_invs[0] = inv_acc;

    let mut table = Box::new([[AFFINE_NIELS_IDENTITY; 16]; 64]);
    for win in 0..64 {
        table[win][0] = AFFINE_NIELS_IDENTITY;
        for j in 1..16 {
            let flat_idx = win * 15 + (j - 1);
            let p = &ext_pts[flat_idx];
            let z_inv = z_invs[flat_idx];
            let x = fe_mul(p.x, z_inv);
            let y = fe_mul(p.y, z_inv);
            let xy = fe_mul(x, y);
            table[win][j] = AffineNielsPoint {
                y_minus_x: fe_sub(y, x),
                y_plus_x: fe_add(y, x),
                xy_2d: fe_mul(xy, CURVE_2D),
            };
        }
    }
    table
}

/// Return all-ones `u64::MAX` iff `a == b`, else `0` (branchless).
#[inline(always)]
fn ct_eq_u8_mask(a: u8, b: u8) -> u64 {
    let diff = (a ^ b) as u64;
    let eq_bit = diff.wrapping_sub(1) >> 63;
    0_u64.wrapping_sub(eq_bit)
}

/// Branchless masked selection of `row[target]` across all 16 affine Niels entries (no secret-dependent branch or index in the source; the timing of the compiled code was not measured).
#[inline(always)]
fn ct_select_affine_niels(row: &[AffineNielsPoint; 16], target: u8) -> AffineNielsPoint {
    let mut ym = [0_u64; 5];
    let mut yp = [0_u64; 5];
    let mut xy = [0_u64; 5];
    for j in 0..16_u8 {
        let mask = ct_eq_u8_mask(j, target);
        let pt = &row[j as usize];
        ym[0] |= pt.y_minus_x.0[0] & mask;
        ym[1] |= pt.y_minus_x.0[1] & mask;
        ym[2] |= pt.y_minus_x.0[2] & mask;
        ym[3] |= pt.y_minus_x.0[3] & mask;
        ym[4] |= pt.y_minus_x.0[4] & mask;

        yp[0] |= pt.y_plus_x.0[0] & mask;
        yp[1] |= pt.y_plus_x.0[1] & mask;
        yp[2] |= pt.y_plus_x.0[2] & mask;
        yp[3] |= pt.y_plus_x.0[3] & mask;
        yp[4] |= pt.y_plus_x.0[4] & mask;

        xy[0] |= pt.xy_2d.0[0] & mask;
        xy[1] |= pt.xy_2d.0[1] & mask;
        xy[2] |= pt.xy_2d.0[2] & mask;
        xy[3] |= pt.xy_2d.0[3] & mask;
        xy[4] |= pt.xy_2d.0[4] & mask;
    }
    AffineNielsPoint {
        y_minus_x: Fe(ym),
        y_plus_x: Fe(yp),
        xy_2d: Fe(xy),
    }
}

/// Branchless masked selection across 16 extended curve points (no secret-dependent branch or index in the source; the timing of the compiled code was not measured).
#[inline(always)]
fn ct_select_ext_point(row: &[ExtPoint; 16], target: u8) -> ExtPoint {
    let mut x = [0_u64; 5];
    let mut y = [0_u64; 5];
    let mut z = [0_u64; 5];
    let mut t = [0_u64; 5];
    for j in 0..16_u8 {
        let mask = ct_eq_u8_mask(j, target);
        let pt = &row[j as usize];
        for limb in 0..5 {
            x[limb] |= pt.x.0[limb] & mask;
            y[limb] |= pt.y.0[limb] & mask;
            z[limb] |= pt.z.0[limb] & mask;
            t[limb] |= pt.t.0[limb] & mask;
        }
    }
    ExtPoint {
        x: Fe(x),
        y: Fe(y),
        z: Fe(z),
        t: Fe(t),
    }
}

#[inline]
fn scalar_mul_radix16(scalar_le: &[u8; 32], table: &[[AffineNielsPoint; 16]; 64]) -> ExtPoint {
    let mut acc = EXT_IDENTITY;
    for (byte_idx, &byte) in scalar_le.iter().enumerate() {
        let lo_pt = ct_select_affine_niels(&table[2 * byte_idx], byte & 0x0F);
        acc = point_add_affine_niels(&acc, &lo_pt);
        let hi_pt = ct_select_affine_niels(&table[2 * byte_idx + 1], byte >> 4);
        acc = point_add_affine_niels(&acc, &hi_pt);
    }
    acc
}

/// Simultaneous `[s]B + [k](-A)` double-base radix-16 accumulation using branchless `ct_select_affine_niels` and `7M` mixed additions.
#[inline]
fn double_scalar_mul_radix16(
    s_le: &[u8; 32],
    base_tbl: &[[AffineNielsPoint; 16]; 64],
    k_le: &[u8; 32],
    neg_a_tbl: &[[AffineNielsPoint; 16]; 64],
) -> ExtPoint {
    let mut acc = EXT_IDENTITY;
    for byte_idx in 0..32 {
        let sb = s_le[byte_idx];
        let kb = k_le[byte_idx];
        let s_lo = ct_select_affine_niels(&base_tbl[2 * byte_idx], sb & 0x0F);
        acc = point_add_affine_niels(&acc, &s_lo);
        let k_lo = ct_select_affine_niels(&neg_a_tbl[2 * byte_idx], kb & 0x0F);
        acc = point_add_affine_niels(&acc, &k_lo);
        let s_hi = ct_select_affine_niels(&base_tbl[2 * byte_idx + 1], sb >> 4);
        acc = point_add_affine_niels(&acc, &s_hi);
        let k_hi = ct_select_affine_niels(&neg_a_tbl[2 * byte_idx + 1], kb >> 4);
        acc = point_add_affine_niels(&acc, &k_hi);
    }
    acc
}

/// Cached 64-window radix-16 multiples `[j] * (16^w * B)` (`64 * 16` points) for `< 4 us` fixed-base `[s]B`.
fn basepoint_radix16_table() -> &'static [[AffineNielsPoint; 16]; 64] {
    static TABLE: OnceLock<Box<[[AffineNielsPoint; 16]; 64]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let b_pt = decompress_edwards_strict(&BASEPOINT_BYTES_LE)
            .expect("RFC 8032 basepoint B must decompress cleanly");
        build_point_radix16_table(&b_pt)
    })
}

/// Fixed-base scalar multiplication `[scalar]B` over a 32-byte little-endian unsigned scalar.
#[inline]
fn scalar_mul_base(scalar_le: &[u8; 32]) -> ExtPoint {
    scalar_mul_radix16(scalar_le, basepoint_radix16_table())
}

/// Variable-base 4-bit windowed scalar multiplication `[scalar]P` using branchless `ct_select_ext_point`.
fn scalar_mul_vartime(scalar_le: &[u8; 32], p: &ExtPoint) -> ExtPoint {
    let mut win_tbl = [EXT_IDENTITY; 16];
    win_tbl[1] = *p;
    for j in 2..16 {
        win_tbl[j] = point_add(&win_tbl[j - 1], p);
    }

    let mut acc = EXT_IDENTITY;
    for &byte in scalar_le.iter().rev() {
        for nib in [byte >> 4, byte & 0x0F] {
            acc = point_double(&acc);
            acc = point_double(&acc);
            acc = point_double(&acc);
            acc = point_double(&acc);
            let sel = ct_select_ext_point(&win_tbl, nib);
            acc = point_add(&acc, &sel);
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// 4. Scalar Arithmetic Modulo Group Order `L = 2^252 + 27742317777372353535851937790883648493`
// ---------------------------------------------------------------------------

// L in little-endian 64-bit words: L = 2^252 + 0x14def9dea2f79cd6_5812631a5cf5d3ed
const L_WORDS_LE: [u64; 4] = [
    0x5812631a5cf5d3ed,
    0x14def9dea2f79cd6,
    0x0000000000000000,
    0x1000000000000000,
];

#[inline]
fn words4_from_le_bytes(bytes: &[u8; 32]) -> [u64; 4] {
    [
        load_u64_le(&bytes[0..8]),
        load_u64_le(&bytes[8..16]),
        load_u64_le(&bytes[16..24]),
        load_u64_le(&bytes[24..32]),
    ]
}

#[inline]
fn words4_to_le_bytes(w: &[u64; 4]) -> [u8; 32] {
    let mut out = [0_u8; 32];
    out[0..8].copy_from_slice(&w[0].to_le_bytes());
    out[8..16].copy_from_slice(&w[1].to_le_bytes());
    out[16..24].copy_from_slice(&w[2].to_le_bytes());
    out[24..32].copy_from_slice(&w[3].to_le_bytes());
    out
}

/// Strict canonical check `S < L` (RFC 8032 §5.1.7).
#[inline]
pub fn is_canonical_scalar(s_bytes: &[u8; 32]) -> bool {
    let s = words4_from_le_bytes(s_bytes);
    for idx in (0..4).rev() {
        if s[idx] < L_WORDS_LE[idx] {
            return true;
        }
        if s[idx] > L_WORDS_LE[idx] {
            return false;
        }
    }
    false
}

#[inline]
fn words5_ge_l(acc: &[u64; 5]) -> bool {
    if acc[4] != 0 {
        return true;
    }
    for idx in (0..4).rev() {
        if acc[idx] > L_WORDS_LE[idx] {
            return true;
        }
        if acc[idx] < L_WORDS_LE[idx] {
            return false;
        }
    }
    true
}

#[inline]
fn words5_sub_l_in_place(acc: &mut [u64; 5]) {
    let mut borrow: u64 = 0;
    for idx in 0..4 {
        let (d1, b1) = acc[idx].overflowing_sub(L_WORDS_LE[idx]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        acc[idx] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    acc[4] = acc[4].wrapping_sub(borrow);
}

/// Reduce a 5-word (`< 2^317`) unsigned little-endian limb array modulo `L` into `[u64; 4]` (`< L`).
///
/// Soundness proof: let `hi = acc >> 252 < 2^65`. For `hi >= 2`, set `q = hi - 1` (`1 <= q < 2^65`).
/// Since `c = L - 2^252 < 2^125`, `(hi - 1) * c < 2^65 * 2^125 = 2^190 < 2^252`, whence
/// `q * L = hi * 2^252 - (2^252 - (hi - 1) * c) < hi * 2^252 <= acc` (zero underflow) and
/// `acc - q * L < (acc mod 2^252) + 2^252 < 2^253 < 2 * L`. At most two subtractions of `L` finish.
#[inline]
fn reduce_words5_mod_l(mut acc: [u64; 5]) -> [u64; 4] {
    let hi: u128 = ((acc[4] as u128) << 4) | ((acc[3] >> 60) as u128);
    if hi >= 2 {
        let q: u128 = hi - 1;
        // Compute q * L into 5 words (`q < 2^65`, `L < 2^253` => `q * L < 2^318`).
        let q_lo = (q & 0xFFFF_FFFF_FFFF_FFFF) as u128;
        let q_hi = q >> 64; // 0 or 1

        let mut ql = [0_u64; 5];
        let mut carry: u128 = 0;
        for idx in 0..4 {
            let prod = q_lo * (L_WORDS_LE[idx] as u128) + carry;
            ql[idx] = (prod & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = prod >> 64;
        }
        ql[4] = carry as u64;

        if q_hi != 0 {
            // Add (L << 64) when q >= 2^64.
            let mut c2: u128 = 0;
            for idx in 0..4 {
                let sum = (ql[idx + 1] as u128) + (L_WORDS_LE[idx] as u128) + c2;
                ql[idx + 1] = (sum & 0xFFFF_FFFF_FFFF_FFFF) as u64;
                c2 = sum >> 64;
            }
            debug_assert_eq!(c2, 0);
        }

        let mut borrow: u64 = 0;
        for idx in 0..5 {
            let (d1, b1) = acc[idx].overflowing_sub(ql[idx]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            acc[idx] = d2;
            borrow = u64::from(b1) + u64::from(b2);
        }
        debug_assert_eq!(borrow, 0);
    }

    while words5_ge_l(&acc) {
        words5_sub_l_in_place(&mut acc);
    }
    [acc[0], acc[1], acc[2], acc[3]]
}

fn reduce_words8_mod_l(w: &[u64; 8]) -> [u8; 32] {
    let mut rem = reduce_words5_mod_l([w[4], w[5], w[6], w[7], 0]);
    for &next_word in [w[3], w[2], w[1], w[0]].iter() {
        rem = reduce_words5_mod_l([next_word, rem[0], rem[1], rem[2], rem[3]]);
    }
    words4_to_le_bytes(&rem)
}

/// Reduce a 64-byte little-endian unsigned integer modulo `L` into canonical 32-byte LE form.
pub fn reduce_512_mod_l(hash64: &[u8; 64]) -> [u8; 32] {
    let mut w = [0_u64; 8];
    for i in 0..8 {
        w[i] = load_u64_le(&hash64[i * 8..(i + 1) * 8]);
    }
    reduce_words8_mod_l(&w)
}

/// Compute `(a * b + c) mod L` in canonical 32-byte LE form for 32-byte LE unsigned inputs.
///
/// Requires `a < L` (`< 2^253`) so `a * b + c < 2^253 * 2^256 + 2^256 < 2^510 < 2^512`.
fn mul_add_mod_l(a_le: &[u8; 32], b_le: &[u8; 32], c_le: &[u8; 32]) -> [u8; 32] {
    let a = words4_from_le_bytes(a_le);
    let b = words4_from_le_bytes(b_le);
    let c = words4_from_le_bytes(c_le);

    let mut prod = [0_u64; 8];
    prod[0] = c[0];
    prod[1] = c[1];
    prod[2] = c[2];
    prod[3] = c[3];

    for i in 0..4 {
        let ai = a[i] as u128;
        let mut carry: u128 = 0;
        for j in 0..4 {
            let acc = (prod[i + j] as u128) + ai * (b[j] as u128) + carry;
            prod[i + j] = (acc & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = acc >> 64;
        }
        let mut k = i + 4;
        while carry != 0 && k < 8 {
            let acc = (prod[k] as u128) + carry;
            prod[k] = (acc & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = acc >> 64;
            k += 1;
        }
    }
    reduce_words8_mod_l(&prod)
}

// ---------------------------------------------------------------------------
// 5. Public RFC 8032 Ed25519 API (`ed25519_pubkey_from_seed`, `ed25519_sign`, `ed25519_verify_strict`)
// ---------------------------------------------------------------------------

#[inline]
fn clamp_secret_scalar(hash_lo: &[u8]) -> [u8; 32] {
    let mut a = [0_u8; 32];
    a.copy_from_slice(&hash_lo[0..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    a
}

/// Derive canonical 32-byte RFC 8032 Ed25519 public key from a 32-byte secret seed.
pub fn ed25519_pubkey_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let h = sha512_bytes(seed);
    let a_clamped = clamp_secret_scalar(&h);
    let a_pt = scalar_mul_base(&a_clamped);
    compress_edwards(&a_pt)
}

/// Deterministically sign segmented message slices under RFC 8032 PureEdDSA Ed25519. Not constant time (the arithmetic mod `L` branches on secret-derived values) and secrets are not erased: do not sign with a key that matters.
pub fn ed25519_sign_slices(seed: &[u8; 32], msg_slices: &[&[u8]]) -> [u8; 64] {
    let h = sha512_bytes(seed);
    let a_clamped = clamp_secret_scalar(&h);
    let prefix = &h[32..64];
    let pubkey = compress_edwards(&scalar_mul_base(&a_clamped));

    let mut r_hasher = Sha512State::new();
    r_hasher.update(prefix);
    for s in msg_slices {
        r_hasher.update(s);
    }
    let r_scalar = reduce_512_mod_l(&r_hasher.finalize());
    let r_encoded = compress_edwards(&scalar_mul_base(&r_scalar));

    let mut k_hasher = Sha512State::new();
    k_hasher.update(&r_encoded);
    k_hasher.update(&pubkey);
    for s in msg_slices {
        k_hasher.update(s);
    }
    let k_scalar = reduce_512_mod_l(&k_hasher.finalize());
    let s_scalar = mul_add_mod_l(&k_scalar, &a_clamped, &r_scalar);

    let mut sig = [0_u8; 64];
    sig[0..32].copy_from_slice(&r_encoded);
    sig[32..64].copy_from_slice(&s_scalar);
    sig
}

/// Deterministically sign `msg` under RFC 8032 PureEdDSA Ed25519. Same caveats as [`ed25519_sign_slices`]: not constant time, secrets not erased.
#[inline]
pub fn ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    ed25519_sign_slices(seed, &[msg])
}

const MAX_CACHED_PUBKEYS: usize = 32;

struct CachedVerifiedPubkey {
    pubkey: [u8; 32],
    neg_a: ExtPoint,
    radix16_tbl: Option<Arc<[[AffineNielsPoint; 16]; 64]>>,
}

enum NegADispatch {
    Radix16(Arc<[[AffineNielsPoint; 16]; 64]>),
    Point(ExtPoint),
}

fn verified_pubkey_cache() -> &'static Mutex<Vec<CachedVerifiedPubkey>> {
    static CACHE: OnceLock<Mutex<Vec<CachedVerifiedPubkey>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(MAX_CACHED_PUBKEYS)))
}

/// Precomputed canonical Edwards25519 public key + radix-16 `-A` verification table.
///
/// Owned directly by each producer entry in [`crate::receipt::VerifiedKeyring`] so
/// `--keyring` stream verification performs zero `Mutex` locks, zero cache lookups,
/// and zero `Arc` atomic reference-count operations per frame.
pub struct PrecomputedEd25519Pubkey {
    pubkey: [u8; 32],
    radix16_tbl: Box<[[AffineNielsPoint; 16]; 64]>,
}

impl PrecomputedEd25519Pubkey {
    /// Strictly validate `pubkey` (`y < 2^255 - 19`, valid curve root, `!(x == 0 && sign == 1)`,
    /// and non-small-order `[8]A != neutral`) and precompute the 64-window radix-16 `-A` table.
    pub fn from_bytes(pubkey: &[u8; 32]) -> Option<Self> {
        let a_point = decompress_edwards_strict(pubkey)?;
        if is_small_order_point(&a_point) {
            return None;
        }
        let neg_a = point_neg(&a_point);
        let radix16_tbl = build_point_radix16_table(&neg_a);
        Some(Self {
            pubkey: *pubkey,
            radix16_tbl,
        })
    }

    /// Alias of [`Self::from_bytes`] preserving backwards compatibility.
    #[inline]
    pub fn from_bytes_strict(pubkey: &[u8; 32]) -> Option<Self> {
        Self::from_bytes(pubkey)
    }

    /// Strictly verify an RFC 8032 Ed25519 signature over segmented message slices without
    /// locking or atomic refcount traffic.
    #[inline]
    pub fn verify_strict_slices(&self, msg_slices: &[&[u8]], sig: &[u8; 64]) -> bool {
        let mut r_bytes = [0_u8; 32];
        let mut s_bytes = [0_u8; 32];
        r_bytes.copy_from_slice(&sig[0..32]);
        s_bytes.copy_from_slice(&sig[32..64]);

        if !is_canonical_scalar(&s_bytes) {
            return false;
        }
        let Some(r_expected) = decompress_edwards_strict(&r_bytes) else {
            return false;
        };

        let mut k_hasher = Sha512State::new();
        k_hasher.update(&r_bytes);
        k_hasher.update(&self.pubkey);
        for s in msg_slices {
            k_hasher.update(s);
        }
        let k_scalar = reduce_512_mod_l(&k_hasher.finalize());

        let diff_pt = double_scalar_mul_radix16(
            &s_bytes,
            basepoint_radix16_table(),
            &k_scalar,
            &self.radix16_tbl,
        );

        let rx_z = fe_mul(r_expected.x, diff_pt.z);
        let ry_z = fe_mul(r_expected.y, diff_pt.z);
        fe_eq(diff_pt.x, rx_z) && fe_eq(diff_pt.y, ry_z)
    }
}

/// Strictly validate `pubkey` as a canonical Edwards25519 point and prewarm its
/// radix-16 fixed-point verification table inside the bounded multi-spoke cache.
///
/// Used at `--keyring` startup so heterogeneous multi-spoke streams hit the fast
/// radix-16 verification path from frame 0 without cold-miss jitter.
pub fn prewarm_verified_pubkey(pubkey: &[u8; 32]) -> bool {
    let mutex = verified_pubkey_cache();
    if let Ok(guard) = mutex.lock() {
        if let Some(entry) = guard.iter().find(|e| e.pubkey == *pubkey) {
            if entry.radix16_tbl.is_some() {
                return true;
            }
            let neg_a = entry.neg_a;
            drop(guard);
            let built: Arc<[[AffineNielsPoint; 16]; 64]> =
                Arc::from(build_point_radix16_table(&neg_a));
            if let Ok(mut wguard) = mutex.lock() {
                if let Some(cur) = wguard.iter_mut().find(|e| e.pubkey == *pubkey) {
                    if cur.radix16_tbl.is_none() {
                        cur.radix16_tbl = Some(built);
                    }
                } else {
                    if wguard.len() >= MAX_CACHED_PUBKEYS {
                        wguard.remove(0);
                    }
                    wguard.push(CachedVerifiedPubkey {
                        pubkey: *pubkey,
                        neg_a,
                        radix16_tbl: Some(built),
                    });
                }
            }
            return true;
        }
    }

    let a_point = match decompress_edwards_strict(pubkey) {
        Some(p) if !is_small_order_point(&p) => p,
        _ => return false,
    };
    let neg_a = point_neg(&a_point);
    let built: Arc<[[AffineNielsPoint; 16]; 64]> = Arc::from(build_point_radix16_table(&neg_a));
    if let Ok(mut wguard) = mutex.lock() {
        if let Some(cur) = wguard.iter_mut().find(|e| e.pubkey == *pubkey) {
            if cur.radix16_tbl.is_none() {
                cur.radix16_tbl = Some(built);
            }
        } else {
            if wguard.len() >= MAX_CACHED_PUBKEYS {
                wguard.remove(0);
            }
            wguard.push(CachedVerifiedPubkey {
                pubkey: *pubkey,
                neg_a,
                radix16_tbl: Some(built),
            });
        }
    }
    true
}

fn resolve_verified_neg_a(pubkey: &[u8; 32]) -> Option<NegADispatch> {
    let mutex = verified_pubkey_cache();

    if let Ok(guard) = mutex.lock() {
        if let Some(entry) = guard.iter().find(|e| e.pubkey == *pubkey) {
            if let Some(ref tbl) = entry.radix16_tbl {
                return Some(NegADispatch::Radix16(Arc::clone(tbl)));
            }
            let neg_a = entry.neg_a;
            drop(guard);
            let built: Arc<[[AffineNielsPoint; 16]; 64]> =
                Arc::from(build_point_radix16_table(&neg_a));
            if let Ok(mut wguard) = mutex.lock() {
                if let Some(cur) = wguard.iter_mut().find(|e| e.pubkey == *pubkey) {
                    if cur.radix16_tbl.is_none() {
                        cur.radix16_tbl = Some(Arc::clone(&built));
                    }
                } else {
                    if wguard.len() >= MAX_CACHED_PUBKEYS {
                        wguard.remove(0);
                    }
                    wguard.push(CachedVerifiedPubkey {
                        pubkey: *pubkey,
                        neg_a,
                        radix16_tbl: Some(Arc::clone(&built)),
                    });
                }
            }
            return Some(NegADispatch::Radix16(built));
        }
    }

    let a_point = decompress_edwards_strict(pubkey)?;
    if is_small_order_point(&a_point) {
        return None;
    }
    let neg_a = point_neg(&a_point);
    if let Ok(mut wguard) = mutex.lock() {
        if wguard.iter().all(|e| e.pubkey != *pubkey) {
            if wguard.len() >= MAX_CACHED_PUBKEYS {
                wguard.remove(0);
            }
            wguard.push(CachedVerifiedPubkey {
                pubkey: *pubkey,
                neg_a,
                radix16_tbl: None,
            });
        }
    }
    Some(NegADispatch::Point(neg_a))
}

/// Verify an RFC 8032 Ed25519 signature over segmented message slices (cofactorless equation plus the checks below).
///
/// Enforces:
/// 1. Canonical scalar `S < L` (rejects the `S + L` form of a valid signature),
/// 2. Canonical curve point decoding `y < 2^255 - 19` and `!(x == 0 && sign == 1)` on both `pubkey` and `R`, and `pubkey` not one of the 8 small-order points,
/// 3. Exact projective group identity `[S]B == R + [k]A` (`[S]B - [k]A == R`), with no multiplication by the cofactor 8. Mixed-order `pubkey` and small-order `R` are not rejected.
pub fn ed25519_verify_strict_slices(
    pubkey: &[u8; 32],
    msg_slices: &[&[u8]],
    sig: &[u8; 64],
) -> bool {
    let mut r_bytes = [0_u8; 32];
    let mut s_bytes = [0_u8; 32];
    r_bytes.copy_from_slice(&sig[0..32]);
    s_bytes.copy_from_slice(&sig[32..64]);

    if !is_canonical_scalar(&s_bytes) {
        return false;
    }
    let Some(neg_a_dispatch) = resolve_verified_neg_a(pubkey) else {
        return false;
    };
    let Some(r_expected) = decompress_edwards_strict(&r_bytes) else {
        return false;
    };

    let mut k_hasher = Sha512State::new();
    k_hasher.update(&r_bytes);
    k_hasher.update(pubkey);
    for s in msg_slices {
        k_hasher.update(s);
    }
    let k_scalar = reduce_512_mod_l(&k_hasher.finalize());

    let diff_pt = match neg_a_dispatch {
        NegADispatch::Radix16(ref tbl) => {
            double_scalar_mul_radix16(&s_bytes, basepoint_radix16_table(), &k_scalar, tbl)
        }
        NegADispatch::Point(ref neg_a) => {
            let sb = scalar_mul_base(&s_bytes);
            let neg_ka = scalar_mul_vartime(&k_scalar, neg_a);
            point_add(&sb, &neg_ka)
        }
    };

    // Since `r_expected.z == FE_ONE`, projective equality `(diff_pt.x / diff_pt.z, diff_pt.y / diff_pt.z) == (r_expected.x, r_expected.y)`
    // holds iff `diff_pt.x == r_expected.x * diff_pt.z && diff_pt.y == r_expected.y * diff_pt.z` (with `diff_pt.z != 0`, always true on complete Edwards).
    let rx_z = fe_mul(r_expected.x, diff_pt.z);
    let ry_z = fe_mul(r_expected.y, diff_pt.z);
    fe_eq(diff_pt.x, rx_z) && fe_eq(diff_pt.y, ry_z)
}

/// Verify an RFC 8032 Ed25519 signature over `msg` (same rule as [`ed25519_verify_strict_slices`]).
#[inline]
pub fn ed25519_verify_strict(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    ed25519_verify_strict_slices(pubkey, &[msg], sig)
}

/// Add group order `L` to the `S` scalar half of a 64-byte signature (`S + L`, used by tamper self-tests).
pub fn make_malleable_sig_s_plus_l(sig: &[u8; 64]) -> [u8; 64] {
    let mut s_words = words4_from_le_bytes(&[
        sig[32], sig[33], sig[34], sig[35], sig[36], sig[37], sig[38], sig[39],
        sig[40], sig[41], sig[42], sig[43], sig[44], sig[45], sig[46], sig[47],
        sig[48], sig[49], sig[50], sig[51], sig[52], sig[53], sig[54], sig[55],
        sig[56], sig[57], sig[58], sig[59], sig[60], sig[61], sig[62], sig[63],
    ]);
    let mut carry: u128 = 0;
    for idx in 0..4 {
        let sum = (s_words[idx] as u128) + (L_WORDS_LE[idx] as u128) + carry;
        s_words[idx] = (sum & 0xFFFF_FFFF_FFFF_FFFF) as u64;
        carry = sum >> 64;
    }
    let mut out = *sig;
    out[32..64].copy_from_slice(&words4_to_le_bytes(&s_words));
    out
}

/// Run deterministic FIPS 180-4 SHA-512 + RFC 8032 §7.1 Ed25519 + malleability self-tests.
pub fn run_ed25519_self_test() -> Result<usize, String> {
    let mut checks: usize = 0;

    let hex_to_vec = |hex: &str| -> Result<Vec<u8>, String> {
        if hex.len() % 2 != 0 {
            return Err("odd hex length".to_string());
        }
        let mut out = Vec::with_capacity(hex.len() / 2);
        let bytes = hex.as_bytes();
        for i in (0..bytes.len()).step_by(2) {
            let nib = |c: u8| -> Result<u8, String> {
                match c {
                    b'0'..=b'9' => Ok(c - b'0'),
                    b'a'..=b'f' => Ok(c - b'a' + 10),
                    b'A'..=b'F' => Ok(c - b'A' + 10),
                    _ => Err(format!("invalid hex byte {c}")),
                }
            };
            out.push((nib(bytes[i])? << 4) | nib(bytes[i + 1])?);
        }
        Ok(out)
    };

    // 1. SHA-512 known-answer vectors (empty message, "abc", and a 112-byte two-block message)
    let sha512_vectors: &[(&[u8], &str)] = &[
        (
            b"",
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
             47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e",
        ),
        (
            b"abc",
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
        ),
        (
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018\
             501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909",
        ),
    ];
    for &(msg, exp_hex) in sha512_vectors {
        let exp = hex_to_vec(exp_hex)?;
        let got = sha512_bytes(msg);
        if got.as_slice() != exp.as_slice() {
            return Err("SHA-512 NIST vector mismatch".to_string());
        }
        checks += 1;
    }

    // 2. Algebraic sanity checks on CURVE_D and SQRT_M1
    let c121665 = Fe([121665, 0, 0, 0, 0]);
    let c121666 = Fe([121666, 0, 0, 0, 0]);
    if !fe_eq(fe_mul(CURVE_D, c121666), fe_neg(c121665)) {
        return Err("Ed25519 curve constant d failed 121666 * d == -121665".to_string());
    }
    if !fe_eq(fe_sq(SQRT_M1), fe_neg(FE_ONE)) {
        return Err("SQRT_M1^2 != -1 mod p".to_string());
    }
    checks += 2;

    // 3. RFC 8032 §7.1 Ed25519 test vectors (TEST 1, TEST 2, TEST 3, TEST SHA(abc)): public key, signature, verification and `S + L` rejection
    let rfc8032_vectors: &[(&str, &str, &str, &str)] = &[
        // TEST 1 (empty message)
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        // TEST 2 (1-byte 0x72)
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        // TEST 3 (2-byte 0xaf82)
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
        // TEST SHA(abc) (64-byte message)
        (
            "833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42",
            "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
            "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b589\
             09351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17ad9bef1177331a704",
        ),
    ];

    for (idx, &(sk_hex, pk_hex, msg_hex, sig_hex)) in rfc8032_vectors.iter().enumerate() {
        let sk_v = hex_to_vec(sk_hex)?;
        let pk_v = hex_to_vec(pk_hex)?;
        let msg_v = hex_to_vec(msg_hex)?;
        let sig_v = hex_to_vec(sig_hex)?;

        let mut seed = [0_u8; 32];
        seed.copy_from_slice(&sk_v);
        let mut exp_pk = [0_u8; 32];
        exp_pk.copy_from_slice(&pk_v);
        let mut exp_sig = [0_u8; 64];
        exp_sig.copy_from_slice(&sig_v);

        let got_pk = ed25519_pubkey_from_seed(&seed);
        if got_pk != exp_pk {
            return Err(format!("RFC 8032 vector {idx} pubkey mismatch"));
        }
        let got_sig = ed25519_sign(&seed, &msg_v);
        if got_sig != exp_sig {
            return Err(format!("RFC 8032 vector {idx} signature mismatch"));
        }
        if !ed25519_verify_strict(&exp_pk, &msg_v, &exp_sig) {
            return Err(format!("RFC 8032 vector {idx} strict verify rejected valid sig"));
        }

        // Reject malleable S + L signature
        let mal_sig = make_malleable_sig_s_plus_l(&exp_sig);
        if ed25519_verify_strict(&exp_pk, &msg_v, &mal_sig) {
            return Err(format!("RFC 8032 vector {idx} accepted malleable S + L signature"));
        }
        checks += 1;
    }

    // 4. RFC 8032 §7.1 "TEST 1024" key pair (public key derivation only; the RFC's message and signature are not used), a synthetic 1024-byte message round trip, and non-canonical y >= p & negative-zero x = -0 rejections
    let seed_1024_v =
        hex_to_vec("f5e5767cf153319517630f226876b86c8160cc583bc013744c6bf255f5cc0ee5")?;
    let exp_pk_1024_v =
        hex_to_vec("278117fc144c72340f67d0f2316e8386ceffbf2b2428c9c51fef7c597f1d426e")?;
    let mut seed_1024 = [0_u8; 32];
    seed_1024.copy_from_slice(&seed_1024_v);
    let mut exp_pk_1024 = [0_u8; 32];
    exp_pk_1024.copy_from_slice(&exp_pk_1024_v);
    if ed25519_pubkey_from_seed(&seed_1024) != exp_pk_1024 {
        return Err("RFC 8032 1024-byte vector pubkey mismatch".to_string());
    }
    let msg_1024: Vec<u8> = (0..1024).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let sig_1024 = ed25519_sign(&seed_1024, &msg_1024);
    if !ed25519_verify_strict(&exp_pk_1024, &msg_1024, &sig_1024) {
        return Err("1024-byte Ed25519 round-trip verify failed".to_string());
    }
    let mut tampered_msg = msg_1024.clone();
    tampered_msg[512] ^= 0x01;
    if ed25519_verify_strict(&exp_pk_1024, &tampered_msg, &sig_1024) {
        return Err("1024-byte Ed25519 verify accepted tampered message".to_string());
    }

    // Non-canonical y = p = 2^255 - 19 (`ed ff ... ff 7f`) must be rejected
    let mut noncanon_pk = [0xFF_u8; 32];
    noncanon_pk[0] = 0xED;
    noncanon_pk[31] = 0x7F;
    if decompress_edwards_strict(&noncanon_pk).is_some() {
        return Err("Accepted non-canonical y == p".to_string());
    }
    // Negative zero (`y = 1, x_sign = 1` => `[0x01, 0, ..., 0, 0x80]`) must be rejected
    let mut neg_zero_pt = [0_u8; 32];
    neg_zero_pt[0] = 0x01;
    neg_zero_pt[31] = 0x80;
    if decompress_edwards_strict(&neg_zero_pt).is_some() {
        return Err("Accepted negative-zero x == -0 point".to_string());
    }
    checks += 3;

    // 5. All 8 small-order points (`[8]A == neutral`) must be rejected as public keys
    let small_order_hex: [&str; 8] = [
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "0100000000000000000000000000000000000000000000000000000000000000",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    ];
    let mut trivial_sig = [0_u8; 64];
    trivial_sig[0] = 0x01; // R = neutral (0, 1), S = 0
    for (idx, pk_hex) in small_order_hex.iter().enumerate() {
        let pk_v = hex_to_vec(pk_hex)?;
        let mut pk = [0_u8; 32];
        pk.copy_from_slice(&pk_v);
        if !is_small_order_pubkey(&pk) {
            return Err(format!("Torsion pubkey {idx} was not detected by is_small_order_pubkey"));
        }
        if PrecomputedEd25519Pubkey::from_bytes(&pk).is_some() {
            return Err(format!("PrecomputedEd25519Pubkey::from_bytes accepted torsion pubkey {idx}"));
        }
        if prewarm_verified_pubkey(&pk) {
            return Err(format!("prewarm_verified_pubkey accepted torsion pubkey {idx}"));
        }
        if ed25519_verify_strict(&pk, b"torsion-probe", &trivial_sig) {
            return Err(format!("ed25519_verify_strict accepted torsion pubkey {idx}"));
        }
        checks += 1;
    }
    if is_small_order_pubkey(&exp_pk_1024) {
        return Err("Honest RFC 8032 pubkey falsely flagged as small-order".to_string());
    }

    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha512_and_rfc8032_ed25519_vectors() {
        let count = run_ed25519_self_test().expect("Ed25519 + SHA-512 self-test must pass");
        assert!(count >= 12, "expected >= 12 checks, got {count}");
    }

    #[test]
    fn test_ed25519_segmented_slices_match_contiguous() {
        let seed = [0x42_u8; 32];
        let pk = ed25519_pubkey_from_seed(&seed);
        let p1 = b"PLATPCR2-SIG-V1\0";
        let p2 = &[0xAB_u8; 32][..];
        let p3 = &[0x01, 0x02, 0x03, 0x04, 0x05][..];

        let mut joined = Vec::new();
        joined.extend_from_slice(p1);
        joined.extend_from_slice(p2);
        joined.extend_from_slice(p3);

        let sig_a = ed25519_sign(&seed, &joined);
        let sig_b = ed25519_sign_slices(&seed, &[p1, p2, p3]);
        assert_eq!(sig_a, sig_b);
        assert!(ed25519_verify_strict_slices(&pk, &[p1, p2, p3], &sig_a));
        assert!(ed25519_verify_strict(&pk, &joined, &sig_b));

        // Wrong pubkey must fail
        let wrong_pk = ed25519_pubkey_from_seed(&[0x43_u8; 32]);
        assert!(!ed25519_verify_strict(&wrong_pk, &joined, &sig_a));

        // Scalar S == L must fail is_canonical_scalar
        let l_bytes = words4_to_le_bytes(&L_WORDS_LE);
        assert!(!is_canonical_scalar(&l_bytes));
        let mut l_minus_1 = L_WORDS_LE;
        l_minus_1[0] -= 1;
        assert!(is_canonical_scalar(&words4_to_le_bytes(&l_minus_1)));
    }

    #[test]
    fn test_multi_pubkey_radix16_prewarm_and_alternating_verify() {
        let mut pks = Vec::new();
        let mut sigs = Vec::new();
        for idx in 0_u8..8_u8 {
            let mut seed = [0_u8; 32];
            seed[0] = 0x90_u8.wrapping_add(idx);
            seed[31] = idx;
            let pk = ed25519_pubkey_from_seed(&seed);
            assert!(prewarm_verified_pubkey(&pk));
            let msg = [b'P', b'C', b'R', idx];
            let sig = ed25519_sign(&seed, &msg);
            pks.push((pk, msg));
            sigs.push(sig);
        }
        // Invalid non-canonical pubkey y = p must fail prewarm
        let mut bad_pk = [0xFF_u8; 32];
        bad_pk[0] = 0xED;
        bad_pk[31] = 0x7F;
        assert!(!prewarm_verified_pubkey(&bad_pk));

        // Alternating verification across all 8 spokes hits Radix16 cache cleanly
        for _round in 0..3 {
            for i in 0..8 {
                let (ref pk, ref msg) = pks[i];
                assert!(ed25519_verify_strict(pk, msg, &sigs[i]));
                let next = (i + 1) % 8;
                assert!(!ed25519_verify_strict(&pks[next].0, msg, &sigs[i]));
            }
        }
    }
}
