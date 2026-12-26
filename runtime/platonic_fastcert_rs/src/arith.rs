#![forbid(unsafe_code)]

//! Exact integer certificate arithmetic (`i128` + `[u64; 4]` `u256`).
//!
//! Every intermediate addition, subtraction, multiplication, negation, and Euclidean
//! division uses checked arithmetic so accumulator overflow is deterministically
//! reported as [`FastCertError::Overflow`] (`-2` across FFI) rather than wrapping or
//! panicking. Squared Cauchy-Schwarz margin inequalities `normSq(h) * epsAlignSq <= m * m`
//! (`m >= 0`) are decided in exact 256-bit unsigned limb arithmetic (`[u64; 4]`).

/// Errors returned by the arithmetic functions of this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastCertError {
    /// Null/misaligned buffer, non-positive quantization step in `ediv_i64`, or dimension mismatch.
    InvalidArg,
    /// Intermediate `i128` accumulator exceeded `[i128::MIN, i128::MAX]`.
    Overflow,
}

/// Exact 3-way outcome of [`evaluate_firewall`], matching `Platonic.QuantizedFirewall.FirewallDecision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FirewallOutcome {
    PassQuantized(Vec<i128>),
    AbstainMargin,
    RejectNullAnomaly,
}

/// Per-row status codes written by [`batch_evaluate_firewall_i64`].
pub const BATCH_FIREWALL_PASS_QUANTIZED: i32 = 0;
pub const BATCH_FIREWALL_ABSTAIN_MARGIN: i32 = 1;
pub const BATCH_FIREWALL_REJECT_NULL_ANOMALY: i32 = 2;
pub const FIREWALL_ROW_OVERFLOW: i32 = -2;

/// Per-row status codes written by [`batch_mahalanobis_polyhedral_i64`].
pub const BATCH_CERT_FALSE: i32 = 0;
pub const BATCH_CERT_TRUE: i32 = 1;
pub const MAHALANOBIS_ROW_OVERFLOW: i32 = -2;

/// Exact 4-way outcome of [`evaluate_dual_firewall_i128`], matching
/// `Platonic.DualShiftFirewall.DualFirewallDecision`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DualFirewallOutcome {
    PassQuantized(Vec<i128>),
    AbstainMargin,
    RejectNullAnomaly,
    RejectInSpanShift,
}

/// Per-row status codes written by [`batch_dual_firewall_mt_i64`].
pub const BATCH_DUAL_PASS_QUANTIZED: i32 = 0;
pub const BATCH_DUAL_ABSTAIN_MARGIN: i32 = 1;
pub const BATCH_DUAL_REJECT_NULL_ANOMALY: i32 = 2;
pub const BATCH_DUAL_REJECT_IN_SPAN_SHIFT: i32 = 3;
pub const ROW_STATUS_OVERFLOW: i32 = -2;

/// Reconstruct a signed `i128` from 64-bit `(lo, hi)` two's-complement words.
#[inline]
pub fn i128_from_parts(lo: u64, hi: i64) -> i128 {
    ((hi as i128) << 64) | (lo as i128)
}

/// Split a signed `i128` into 64-bit `(lo, hi)` two's-complement words.
#[inline]
pub fn i128_to_parts(val: i128) -> (u64, i64) {
    let lo = (val & 0xFFFF_FFFF_FFFF_FFFF) as u64;
    let hi = (val >> 64) as i64;
    (lo, hi)
}

/// Euclidean integer division matching Lean 4 `Int.ediv` for `q > 0`.
///
/// Examples:
/// - `ediv_i64(-1, 4) == Ok(-1)`
/// - `ediv_i64(-4, 4) == Ok(-1)`
/// - `ediv_i64(-5, 4) == Ok(-2)`
#[inline]
pub fn ediv_i64(x: i64, q: i64) -> Result<i64, FastCertError> {
    if q <= 0 {
        return Err(FastCertError::InvalidArg);
    }
    x.checked_div_euclid(q).ok_or(FastCertError::Overflow)
}

/// Euclidean `i128` integer division matching Lean 4 `Int.ediv` for `q > 0`.
#[inline]
pub fn ediv_i128(x: i128, q: i128) -> Result<i128, FastCertError> {
    if q <= 0 {
        return Err(FastCertError::InvalidArg);
    }
    x.checked_div_euclid(q).ok_or(FastCertError::Overflow)
}

/// Exact `u128 * u128 -> [u64; 4]` unsigned 256-bit multiplication in big-endian limb order
/// (`[msw, w1, w2, lsw]` representing `msw * 2^192 + w1 * 2^128 + w2 * 2^64 + lsw`).
///
/// Big-endian limb ordering ensures lexicographical comparison (`lhs <= rhs`) coincides
/// identically with exact 256-bit unsigned integer inequality.
#[inline]
pub fn u128_mul_u256(a: u128, b: u128) -> [u64; 4] {
    let mask64: u128 = 0xFFFF_FFFF_FFFF_FFFF;
    let a_lo = a & mask64;
    let a_hi = a >> 64;
    let b_lo = b & mask64;
    let b_hi = b >> 64;

    let p00 = a_lo * b_lo;
    let p01 = a_lo * b_hi;
    let p10 = a_hi * b_lo;
    let p11 = a_hi * b_hi;

    let w3 = (p00 & mask64) as u64;
    // Each of the 3 summands is <= 2^64 - 1, so col1 <= 3 * (2^64 - 1) << 2^128.
    let col1 = (p00 >> 64) + (p01 & mask64) + (p10 & mask64);
    let w2 = (col1 & mask64) as u64;

    // Each of the 4 summands is <= 2^64 - 1, so col2 <= 4 * (2^64 - 1) << 2^128.
    let col2 = (p11 & mask64) + (p01 >> 64) + (p10 >> 64) + (col1 >> 64);
    let w1 = (col2 & mask64) as u64;

    // Maximum value at u128::MAX * u128::MAX is (2^64 - 2) + 1 = 2^64 - 1.
    let col3 = (p11 >> 64) + (col2 >> 64);
    let w0 = col3 as u64;

    [w0, w1, w2, w3]
}

/// Exact lexicographical comparison of big-endian `[u64; 4]` 256-bit unsigned integers.
#[inline]
pub fn u256_le(lhs: [u64; 4], rhs: [u64; 4]) -> bool {
    lhs <= rhs
}

/// Widen a 128-bit unsigned integer into big-endian `[u64; 4]` 256-bit limbs.
#[inline]
pub fn u256_from_u128(val: u128) -> [u64; 4] {
    [
        0,
        0,
        (val >> 64) as u64,
        (val & 0xFFFF_FFFF_FFFF_FFFF) as u64,
    ]
}

/// Exact 256-bit unsigned addition returning `(sum_mod_2_256, carry_out)` in big-endian `[u64; 4]`.
#[inline]
pub fn u256_add_overflowing(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let mut out = [0_u64; 4];
    let mut carry: u128 = 0;
    for idx in (0..4).rev() {
        let sum = (a[idx] as u128) + (b[idx] as u128) + carry;
        out[idx] = (sum & 0xFFFF_FFFF_FFFF_FFFF) as u64;
        carry = sum >> 64;
    }
    (out, carry != 0)
}

/// Checked 256-bit unsigned subtraction `a - b` in big-endian `[u64; 4]` (`None` when `a < b`).
#[inline]
pub fn u256_sub_checked(a: [u64; 4], b: [u64; 4]) -> Option<[u64; 4]> {
    if a < b {
        return None;
    }
    let mut out = [0_u64; 4];
    let mut borrow: u64 = 0;
    for idx in (0..4).rev() {
        let (d1, b1) = a[idx].overflowing_sub(b[idx]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[idx] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    debug_assert_eq!(borrow, 0);
    Some(out)
}

/// Exact `[u64; 4] * [u64; 4] -> [u64; 8]` unsigned 512-bit multiplication in big-endian limb order.
#[inline]
pub fn u256_mul_u512(a: [u64; 4], b: [u64; 4]) -> [u64; 8] {
    let mut out = [0_u64; 8];
    for i in (0..4).rev() {
        let mut carry: u128 = 0;
        let ai = a[i] as u128;
        for j in (0..4).rev() {
            let pos = i + j + 1;
            let acc = (out[pos] as u128) + ai * (b[j] as u128) + carry;
            out[pos] = (acc & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = acc >> 64;
        }
        out[i] = carry as u64;
    }
    out
}

/// Checked 512-bit left shift by 2 bits (`4 * v`) in big-endian `[u64; 8]`.
#[inline]
pub fn u512_shl2(v: [u64; 8]) -> Option<[u64; 8]> {
    if (v[0] >> 62) != 0 {
        return None;
    }
    let mut out = [0_u64; 8];
    let mut carry: u64 = 0;
    for idx in (0..8).rev() {
        let next_carry = v[idx] >> 62;
        out[idx] = (v[idx] << 2) | carry;
        carry = next_carry;
    }
    Some(out)
}

/// Exact lexicographical comparison of big-endian `[u64; 8]` 512-bit unsigned integers.
#[inline]
pub fn u512_le(lhs: [u64; 8], rhs: [u64; 8]) -> bool {
    lhs <= rhs
}

/// Decide `(X + Y <= M_sq) && (4 * X * Y <= (M_sq - X - Y)^2)` for non-negative 256-bit `[u64; 4]` operands
/// using exact 512-bit `[u64; 8]` unsigned limb arithmetic.
#[inline]
pub fn two_term_sqrt_free_u256(
    x_sq: [u64; 4],
    y_sq: [u64; 4],
    m_sq: [u64; 4],
) -> Result<bool, FastCertError> {
    let (xy_sum, sum_overflow) = u256_add_overflowing(x_sq, y_sq);
    if sum_overflow {
        return Ok(false);
    }
    let Some(diff) = u256_sub_checked(m_sq, xy_sum) else {
        return Ok(false);
    };
    let xy_prod = u256_mul_u512(x_sq, y_sq);
    let four_xy = u512_shl2(xy_prod).ok_or(FastCertError::Overflow)?;
    let diff_sq = u256_mul_u512(diff, diff);
    Ok(u512_le(four_xy, diff_sq))
}

/// Exact decision procedure for `Platonic.MahalanobisCert.twoTermSqrtFreeCert`:
/// `0 <= m_bound && 0 <= x_sq && 0 <= y_sq && x_sq + y_sq <= m_bound^2 && 4 * x_sq * y_sq <= (m_bound^2 - x_sq - y_sq)^2`.
///
/// Evaluates `m_bound^2 - x_sq - y_sq` in `[u64; 4]` (`u256`) and `4 * x_sq * y_sq <= diff^2`
/// in `[u64; 8]` (`u512`), so it never overflows for any `i128` inputs.
#[inline]
pub fn two_term_sqrt_free_cert_i128(
    x_sq: i128,
    y_sq: i128,
    m_bound: i128,
) -> Result<bool, FastCertError> {
    if m_bound < 0 || x_sq < 0 || y_sq < 0 {
        return Ok(false);
    }
    let x_u256 = u256_from_u128(x_sq as u128);
    let y_u256 = u256_from_u128(y_sq as u128);
    let m_sq = u128_mul_u256(m_bound as u128, m_bound as u128);
    two_term_sqrt_free_u256(x_u256, y_u256, m_sq)
}

/// Decide `0 <= m` and `norm_sq_h * eps_align_sq <= m * m` without 128-bit overflow.
///
/// Requires `norm_sq_h >= 0`. When `m < 0`, returns `Ok(false)`. When `m >= 0` and
/// (`eps_align_sq <= 0` or `norm_sq_h == 0`), `norm_sq_h * eps_align_sq <= 0 <= m * m`
/// holds immediately (`Ok(true)`). Otherwise both products are evaluated in exact
/// 256-bit unsigned `[u64; 4]` arithmetic and compared lexicographically.
#[inline]
pub fn margin_dominates_u256(
    norm_sq_h: i128,
    eps_align_sq: i128,
    m: i128,
) -> Result<bool, FastCertError> {
    if norm_sq_h < 0 {
        return Err(FastCertError::InvalidArg);
    }
    if m < 0 {
        return Ok(false);
    }
    if eps_align_sq <= 0 || norm_sq_h == 0 {
        return Ok(true);
    }
    let lhs = u128_mul_u256(norm_sq_h as u128, eps_align_sq as u128);
    let rhs = u128_mul_u256(m as u128, m as u128);
    Ok(u256_le(lhs, rhs))
}

/// Checked squared Euclidean norm `sum_j h[j]^2` in `i128`.
#[inline]
pub fn norm_sq_i64(h: &[i64]) -> Result<i128, FastCertError> {
    let mut acc: i128 = 0;
    for &x_raw in h {
        let x = i128::from(x_raw);
        let sq = x.checked_mul(x).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Checked inner product `sum_j i128::from(h[j]) * u[j]` in `i128`.
#[inline]
pub fn dot_i64_i128(h: &[i64], u: &[i128]) -> Result<i128, FastCertError> {
    if h.len() != u.len() {
        return Err(FastCertError::InvalidArg);
    }
    let mut acc: i128 = 0;
    for (&hj, &uj) in h.iter().zip(u.iter()) {
        let prod = i128::from(hj)
            .checked_mul(uj)
            .ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(prod).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Compute `M^T z : Vec<i128>` for row-major `M : d x k` (`&[i64]`) and `z : &[i64]`.
pub fn mat_t_vec_i128(
    mat: &[i64],
    d: usize,
    k: usize,
    z: &[i64],
) -> Result<Vec<i128>, FastCertError> {
    if d == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_len = d.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if mat.len() != expected_len || z.len() != d {
        return Err(FastCertError::InvalidArg);
    }
    let mut u = vec![0_i128; k];
    for (row, &zi_raw) in mat.chunks_exact(k).zip(z.iter()) {
        let zi = i128::from(zi_raw);
        for (uj, &m_ij) in u.iter_mut().zip(row.iter()) {
            let prod = i128::from(m_ij)
                .checked_mul(zi)
                .ok_or(FastCertError::Overflow)?;
            *uj = uj.checked_add(prod).ok_or(FastCertError::Overflow)?;
        }
    }
    Ok(u)
}

/// Compute `ScaledStiefelDefectSq(s, P) = || P^T P - s^2 I_k ||_F^2` for row-major `P : d x k`.
pub fn frob_defect_sq(s: i64, p: &[i64], d: usize, k: usize) -> Result<i128, FastCertError> {
    if d == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_len = d.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if p.len() != expected_len {
        return Err(FastCertError::InvalidArg);
    }
    let kk = k.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let mut gram = vec![0_i128; kk];

    for row in p.chunks_exact(k) {
        for (i, &p_ri_raw) in row.iter().enumerate() {
            let p_ri = i128::from(p_ri_raw);
            let gram_row = &mut gram[i * k..(i + 1) * k];
            for (g_ij, &p_rj_raw) in gram_row.iter_mut().zip(row.iter()) {
                let prod = p_ri
                    .checked_mul(i128::from(p_rj_raw))
                    .ok_or(FastCertError::Overflow)?;
                *g_ij = g_ij.checked_add(prod).ok_or(FastCertError::Overflow)?;
            }
        }
    }

    let s_i128 = i128::from(s);
    let s_sq = s_i128.checked_mul(s_i128).ok_or(FastCertError::Overflow)?;

    let mut acc: i128 = 0;
    for i in 0..k {
        let gram_row = &gram[i * k..(i + 1) * k];
        for (j, &g_ij) in gram_row.iter().enumerate() {
            let target = if i == j { s_sq } else { 0_i128 };
            let diff = g_ij.checked_sub(target).ok_or(FastCertError::Overflow)?;
            let sq = diff.checked_mul(diff).ok_or(FastCertError::Overflow)?;
            acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
        }
    }
    Ok(acc)
}

/// Compute `AlignmentResidualSq(P, Q, z1, z2) = || P^T z1 - Q^T z2 ||_2^2`.
pub fn alignment_residual_sq(
    p: &[i64],
    d1: usize,
    q_mat: &[i64],
    d2: usize,
    k: usize,
    z1: &[i64],
    z2: &[i64],
) -> Result<i128, FastCertError> {
    let u1 = mat_t_vec_i128(p, d1, k, z1)?;
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;

    let mut acc: i128 = 0;
    for (&a, &b) in u1.iter().zip(u2.iter()) {
        let diff = a.checked_sub(b).ok_or(FastCertError::Overflow)?;
        let sq = diff.checked_mul(diff).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Compute both `NullResidualSq(s, Q, z2) = || s^2 z2 - Q(Q^T z2) ||_2^2` and `u2 = Q^T z2`.
pub fn null_residual_sq_and_proj(
    s: i64,
    q_mat: &[i64],
    d2: usize,
    k: usize,
    z2: &[i64],
) -> Result<(i128, Vec<i128>), FastCertError> {
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    let s_i128 = i128::from(s);
    let s_sq = s_i128.checked_mul(s_i128).ok_or(FastCertError::Overflow)?;

    // Fast path when all k projected coordinates u2[j] and s^2 fit in signed 64-bit integers:
    // widening two i64 operands to i128 lets LLVM emit native 64x64->128 hardware multiply
    // instructions instead of software 128x128 `__muloti4` calls while preserving checked bounds.
    if let Ok(s_sq_i64) = i64::try_from(s_sq) {
        let mut u2_i64 = Vec::with_capacity(k);
        let mut all_u2_i64 = true;
        for &uj in &u2 {
            if let Ok(v) = i64::try_from(uj) {
                u2_i64.push(v);
            } else {
                all_u2_i64 = false;
                break;
            }
        }
        if all_u2_i64 {
            let mut acc: i128 = 0;
            for (row, &zi_raw) in q_mat.chunks_exact(k).zip(z2.iter()) {
                let mut proj_i: i128 = 0;
                for (&q_ij_raw, &uj_raw) in row.iter().zip(u2_i64.iter()) {
                    let term = i128::from(q_ij_raw)
                        .checked_mul(i128::from(uj_raw))
                        .ok_or(FastCertError::Overflow)?;
                    proj_i = proj_i.checked_add(term).ok_or(FastCertError::Overflow)?;
                }
                let scaled_z = i128::from(s_sq_i64)
                    .checked_mul(i128::from(zi_raw))
                    .ok_or(FastCertError::Overflow)?;
                let res_i = scaled_z
                    .checked_sub(proj_i)
                    .ok_or(FastCertError::Overflow)?;
                let res_sq = if let Ok(r64) = i64::try_from(res_i) {
                    i128::from(r64)
                        .checked_mul(i128::from(r64))
                        .ok_or(FastCertError::Overflow)?
                } else {
                    res_i.checked_mul(res_i).ok_or(FastCertError::Overflow)?
                };
                acc = acc.checked_add(res_sq).ok_or(FastCertError::Overflow)?;
            }
            return Ok((acc, u2));
        }
    }

    let mut acc: i128 = 0;
    for (row, &zi_raw) in q_mat.chunks_exact(k).zip(z2.iter()) {
        let mut proj_i: i128 = 0;
        for (&q_ij_raw, &uj) in row.iter().zip(u2.iter()) {
            let term = i128::from(q_ij_raw)
                .checked_mul(uj)
                .ok_or(FastCertError::Overflow)?;
            proj_i = proj_i.checked_add(term).ok_or(FastCertError::Overflow)?;
        }
        let scaled_z = s_sq
            .checked_mul(i128::from(zi_raw))
            .ok_or(FastCertError::Overflow)?;
        let res_i = scaled_z
            .checked_sub(proj_i)
            .ok_or(FastCertError::Overflow)?;
        let res_sq = res_i.checked_mul(res_i).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(res_sq).ok_or(FastCertError::Overflow)?;
    }
    Ok((acc, u2))
}

/// Compute `NullResidualSq(s, Q, z2) = || s^2 z2 - Q(Q^T z2) ||_2^2`.
pub fn null_residual_sq(
    s: i64,
    q_mat: &[i64],
    d2: usize,
    k: usize,
    z2: &[i64],
) -> Result<i128, FastCertError> {
    let (acc, _) = null_residual_sq_and_proj(s, q_mat, d2, k, z2)?;
    Ok(acc)
}

/// Single-pass target-side halfspace certificate matching `Platonic.PolyhedralCert.singlePassHalfspaceCert`.
pub fn single_pass_halfspace_cert(
    q_mat: &[i64],
    d2: usize,
    k: usize,
    h: &[i64],
    tau: i128,
    eps_align_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if h.len() != k {
        return Err(FastCertError::InvalidArg);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    let dot_hu = dot_i64_i128(h, &u2)?;
    let m2 = dot_hu.checked_sub(tau).ok_or(FastCertError::Overflow)?;
    if m2 < 0 {
        return Ok(false);
    }
    let norm_sq_h = norm_sq_i64(h)?;
    margin_dominates_u256(norm_sq_h, eps_align_sq, m2)
}

/// Multi-facet polyhedral certificate matching `Platonic.PolyhedralCert.polyhedralCert`.
#[allow(clippy::too_many_arguments)]
pub fn polyhedral_cert(
    q_mat: &[i64],
    d2: usize,
    m: usize,
    k: usize,
    h_mat: &[i64],
    tau: &[i128],
    eps_align_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if q_mat.len() != expected_q || z2.len() != d2 || h_mat.len() != expected_h || tau.len() != m {
        return Err(FastCertError::InvalidArg);
    }
    if m == 0 {
        return Ok(true);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    for (h_row, &tau_r) in h_mat.chunks_exact(k).zip(tau.iter()) {
        let dot_hu = dot_i64_i128(h_row, &u2)?;
        let mr = dot_hu.checked_sub(tau_r).ok_or(FastCertError::Overflow)?;
        if mr < 0 {
            return Ok(false);
        }
        let norm_sq_hr = norm_sq_i64(h_row)?;
        if !margin_dominates_u256(norm_sq_hr, eps_align_sq, mr)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Overcomplete ReLU SAE encoder `max(0, dot(D[r], u) - bias[r])` matching `Platonic.PolyhedralCert.saeEncode`.
pub fn sae_encode(
    d_mat: &[i64],
    m: usize,
    k: usize,
    bias: &[i128],
    u: &[i128],
) -> Result<Vec<i128>, FastCertError> {
    let expected_d = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if d_mat.len() != expected_d || bias.len() != m || u.len() != k {
        return Err(FastCertError::InvalidArg);
    }
    let mut out = Vec::with_capacity(m);
    if m == 0 {
        return Ok(out);
    }
    if k == 0 {
        for &b in bias {
            let pre = 0_i128.checked_sub(b).ok_or(FastCertError::Overflow)?;
            out.push(if pre > 0 { pre } else { 0 });
        }
        return Ok(out);
    }
    for (d_row, &bias_r) in d_mat.chunks_exact(k).zip(bias.iter()) {
        let dot_du = dot_i64_i128(d_row, u)?;
        let pre = dot_du.checked_sub(bias_r).ok_or(FastCertError::Overflow)?;
        out.push(if pre > 0 { pre } else { 0 });
    }
    Ok(out)
}

/// Exact 3-way quantized steganography firewall matching `Platonic.QuantizedFirewall.evaluateFirewall`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_firewall(
    q_mat: &[i64],
    d2: usize,
    k: usize,
    h: &[i64],
    s: i64,
    q_step: i128,
    tau: i128,
    eps_align_sq: i128,
    eps_null_sq: i128,
    z2: &[i64],
) -> Result<FirewallOutcome, FastCertError> {
    if h.len() != k {
        return Err(FastCertError::InvalidArg);
    }
    let (null_sq, u2) = null_residual_sq_and_proj(s, q_mat, d2, k, z2)?;
    if null_sq > eps_null_sq {
        return Ok(FirewallOutcome::RejectNullAnomaly);
    }
    if q_step <= 0 {
        return Ok(FirewallOutcome::AbstainMargin);
    }

    let mut code = Vec::with_capacity(k);
    for &u2_j in &u2 {
        code.push(ediv_i128(u2_j, q_step)?);
    }

    let mut dot_hq: i128 = 0;
    let mut l1_h: i128 = 0;
    for (&hj_raw, &cj) in h.iter().zip(code.iter()) {
        let hj = i128::from(hj_raw);
        let qc = q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
        let term = hj.checked_mul(qc).ok_or(FastCertError::Overflow)?;
        dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;

        let abs_hj = hj.checked_abs().ok_or(FastCertError::Overflow)?;
        l1_h = l1_h.checked_add(abs_hj).ok_or(FastCertError::Overflow)?;
    }

    let slack = q_step.checked_mul(l1_h).ok_or(FastCertError::Overflow)?;
    let m_eff = dot_hq
        .checked_sub(slack)
        .ok_or(FastCertError::Overflow)?
        .checked_sub(tau)
        .ok_or(FastCertError::Overflow)?;

    if m_eff < 0 {
        return Ok(FirewallOutcome::AbstainMargin);
    }
    let norm_sq_h = norm_sq_i64(h)?;
    if margin_dominates_u256(norm_sq_h, eps_align_sq, m_eff)? {
        Ok(FirewallOutcome::PassQuantized(code))
    } else {
        Ok(FirewallOutcome::AbstainMargin)
    }
}

/// Checked squared Euclidean norm `sum_j v[j]^2` over an `i128` slice.
#[inline]
pub fn norm_sq_i128_slice(v: &[i128]) -> Result<i128, FastCertError> {
    let mut acc: i128 = 0;
    for &x in v {
        let sq = x.checked_mul(x).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Compute `WhitenedResidualSq(W, P, Q, z1, z2) = || W (P^T z1 - Q^T z2) ||_2^2`
/// matching `Platonic.MahalanobisCert.WhitenedResidualSq`.
#[allow(clippy::too_many_arguments)]
pub fn whitened_residual_sq_i128(
    w_mat: &[i64],
    r: usize,
    p: &[i64],
    d1: usize,
    q_mat: &[i64],
    d2: usize,
    k: usize,
    z1: &[i64],
    z2: &[i64],
) -> Result<i128, FastCertError> {
    if d1 == 0 || d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if w_mat.len() != expected_w {
        return Err(FastCertError::InvalidArg);
    }
    let u1 = mat_t_vec_i128(p, d1, k, z1)?;
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    let mut du = Vec::with_capacity(k);
    for (&a, &b) in u1.iter().zip(u2.iter()) {
        du.push(a.checked_sub(b).ok_or(FastCertError::Overflow)?);
    }
    if r == 0 {
        return Ok(0);
    }
    let mut acc: i128 = 0;
    for w_row in w_mat.chunks_exact(k) {
        let wl = dot_i64_i128(w_row, &du)?;
        let sq = wl.checked_mul(wl).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Compute `dualDecompResidual(s, W, h, g) = s * h - W^T g`
/// matching `Platonic.MahalanobisCert.dualDecompResidual`.
pub fn dual_decomp_residual_i128(
    s: i128,
    w_mat: &[i64],
    r: usize,
    k: usize,
    h: &[i64],
    g: &[i64],
) -> Result<Vec<i128>, FastCertError> {
    if k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if w_mat.len() != expected_w || h.len() != k || g.len() != r {
        return Err(FastCertError::InvalidArg);
    }
    let mut wt_g = vec![0_i128; k];
    for (w_row, &gl_raw) in w_mat.chunks_exact(k).zip(g.iter()) {
        let gl = i128::from(gl_raw);
        for (dst, &w_lj) in wt_g.iter_mut().zip(w_row.iter()) {
            let prod = i128::from(w_lj)
                .checked_mul(gl)
                .ok_or(FastCertError::Overflow)?;
            *dst = dst.checked_add(prod).ok_or(FastCertError::Overflow)?;
        }
    }
    let mut r_h = Vec::with_capacity(k);
    for (&hj_raw, &wt_j) in h.iter().zip(wt_g.iter()) {
        let sh_j = s
            .checked_mul(i128::from(hj_raw))
            .ok_or(FastCertError::Overflow)?;
        r_h.push(sh_j.checked_sub(wt_j).ok_or(FastCertError::Overflow)?);
    }
    Ok(r_h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_mahalanobis_facet_with_u2(
    u2: &[i128],
    h: &[i64],
    norm_sq_g: i128,
    norm_sq_rh: i128,
    s: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
) -> Result<bool, FastCertError> {
    let dot_hu = dot_i64_i128(h, u2)?;
    let m2 = dot_hu.checked_sub(tau).ok_or(FastCertError::Overflow)?;
    if m2 < 0 {
        return Ok(false);
    }
    let m_bound = s.checked_mul(m2).ok_or(FastCertError::Overflow)?;
    if m_bound < 0 {
        return Ok(false);
    }
    if norm_sq_g > 0 && eps_mah_sq < 0 {
        return Ok(false);
    }
    if norm_sq_rh > 0 && eps_iso_sq < 0 {
        return Ok(false);
    }
    let x_u256 = if norm_sq_g == 0 || eps_mah_sq == 0 {
        [0_u64; 4]
    } else {
        u128_mul_u256(norm_sq_g as u128, eps_mah_sq as u128)
    };
    let y_u256 = if norm_sq_rh == 0 || eps_iso_sq == 0 {
        [0_u64; 4]
    } else {
        u128_mul_u256(norm_sq_rh as u128, eps_iso_sq as u128)
    };
    let m_sq = u128_mul_u256(m_bound as u128, m_bound as u128);
    two_term_sqrt_free_u256(x_u256, y_u256, m_sq)
}

/// Single-facet Mahalanobis halfspace certificate matching `Platonic.MahalanobisCert.mahalanobisHalfspaceCert`.
#[allow(clippy::too_many_arguments)]
pub fn mahalanobis_halfspace_cert_i128(
    q_mat: &[i64],
    d2: usize,
    w_mat: &[i64],
    r: usize,
    k: usize,
    h: &[i64],
    g: &[i64],
    s: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if h.len() != k || g.len() != r {
        return Err(FastCertError::InvalidArg);
    }
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if w_mat.len() != expected_w {
        return Err(FastCertError::InvalidArg);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    let r_h = dual_decomp_residual_i128(s, w_mat, r, k, h, g)?;
    let norm_sq_g = norm_sq_i64(g)?;
    let norm_sq_rh = norm_sq_i128_slice(&r_h)?;
    eval_mahalanobis_facet_with_u2(
        &u2,
        h,
        norm_sq_g,
        norm_sq_rh,
        s,
        tau,
        eps_mah_sq,
        eps_iso_sq,
    )
}

/// Multi-facet Mahalanobis polyhedral cone certificate matching `Platonic.MahalanobisCert.mahalanobisPolyhedralCert`.
#[allow(clippy::too_many_arguments)]
pub fn mahalanobis_polyhedral_cert_i128(
    q_mat: &[i64],
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    w_mat: &[i64],
    h_mat: &[i64],
    g_mat: &[i64],
    s: i128,
    tau: &[i128],
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r).ok_or(FastCertError::InvalidArg)?;
    if q_mat.len() != expected_q
        || w_mat.len() != expected_w
        || h_mat.len() != expected_h
        || g_mat.len() != expected_g
        || tau.len() != m
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }
    if m == 0 {
        return Ok(true);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    for f_idx in 0..m {
        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_row = if r == 0 {
            &[][..]
        } else {
            &g_mat[f_idx * r..(f_idx + 1) * r]
        };
        let r_h = dual_decomp_residual_i128(s, w_mat, r, k, h_row, g_row)?;
        let norm_sq_g = norm_sq_i64(g_row)?;
        let norm_sq_rh = norm_sq_i128_slice(&r_h)?;
        if !eval_mahalanobis_facet_with_u2(
            &u2,
            h_row,
            norm_sq_g,
            norm_sq_rh,
            s,
            tau[f_idx],
            eps_mah_sq,
            eps_iso_sq,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
fn max_abs_u64(slice: &[i64]) -> u64 {
    let mut m: u64 = 0;
    for &x in slice {
        let a = x.unsigned_abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Transpose row-major `Q : d2 x k` into column-major `k x d2` for unit-stride SIMD dot products.
fn transpose_row_to_col_major(q_flat: &[i64], d2: usize, k: usize) -> Vec<i64> {
    let mut cols = vec![0_i64; d2 * k];
    for (i, row) in q_flat.chunks_exact(k).enumerate() {
        for (j, &val) in row.iter().enumerate() {
            cols[j * d2 + i] = val;
        }
    }
    cols
}

/// Transpose row-major `Q : d2 x k` (when `max_abs(Q) <= i32::MAX`) into `k` contiguous
/// `i32` columns of length `d2` for unit-stride widening `i32 * i32 -> i64` SIMD dot products.
fn transpose_q_to_cols_i32(q_flat: &[i64], d2: usize, k: usize) -> Vec<i32> {
    let mut cols = vec![0_i32; d2 * k];
    for (i, row) in q_flat.chunks_exact(k).enumerate() {
        for (j, &val) in row.iter().enumerate() {
            cols[j * d2 + i] = val as i32;
        }
    }
    cols
}

#[inline]
fn narrow_and_mask_i64_to_i32(src: &[i64], dst: &mut [i32]) -> u64 {
    let mut mask: u64 = 0;
    for (d, &x) in dst.iter_mut().zip(src.iter()) {
        mask |= (x ^ (x >> 63)) as u64;
        *d = x as i32;
    }
    mask
}

#[inline(never)]
fn dot_i32_to_i64(a: &[i32], b: &[i32]) -> i64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| i64::from(x).wrapping_mul(i64::from(y)))
        .fold(0_i64, i64::wrapping_add)
}

#[inline(never)]
fn dot_cols4_i32_to_i64(c0: &[i32], c1: &[i32], c2: &[i32], c3: &[i32], z: &[i32]) -> [i64; 4] {
    let n = z.len();
    let a0 = &c0[..n];
    let a1 = &c1[..n];
    let a2 = &c2[..n];
    let a3 = &c3[..n];
    let zv_sl = &z[..n];
    let mut s0: i64 = 0;
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    for i in 0..n {
        let zv = i64::from(zv_sl[i]);
        s0 = s0.wrapping_add(i64::from(a0[i]).wrapping_mul(zv));
        s1 = s1.wrapping_add(i64::from(a1[i]).wrapping_mul(zv));
        s2 = s2.wrapping_add(i64::from(a2[i]).wrapping_mul(zv));
        s3 = s3.wrapping_add(i64::from(a3[i]).wrapping_mul(zv));
    }
    [s0, s1, s2, s3]
}

#[inline(never)]
fn dot_col_tile4_i32_to_i64(
    q_col: &[i32],
    z0: &[i32],
    z1: &[i32],
    z2: &[i32],
    z3: &[i32],
) -> [i64; 4] {
    let n = q_col.len();
    let q = &q_col[..n];
    let a0 = &z0[..n];
    let a1 = &z1[..n];
    let a2 = &z2[..n];
    let a3 = &z3[..n];
    let mut s0: i64 = 0;
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let mut s3: i64 = 0;
    for i in 0..n {
        let qv = i64::from(q[i]);
        s0 = s0.wrapping_add(qv.wrapping_mul(i64::from(a0[i])));
        s1 = s1.wrapping_add(qv.wrapping_mul(i64::from(a1[i])));
        s2 = s2.wrapping_add(qv.wrapping_mul(i64::from(a2[i])));
        s3 = s3.wrapping_add(qv.wrapping_mul(i64::from(a3[i])));
    }
    [s0, s1, s2, s3]
}

/// Precompute Gram matrix `G = Q^T Q : k x k` using widening `i32 -> i64` SIMD when proven overflow-free,
/// falling back to checked `i128` accumulation otherwise.
fn precompute_gram_checked(
    q_flat: &[i64],
    q_cols_i32: Option<&[i32]>,
    d2: usize,
    k: usize,
    q_max: u64,
) -> Option<Vec<i128>> {
    let kk = k.checked_mul(k)?;
    if let Some(cols_i32) = q_cols_i32 {
        let can_i64 = (d2 as u128)
            .saturating_mul(q_max as u128)
            .saturating_mul(q_max as u128)
            <= (i64::MAX as u128);
        if can_i64 {
            let mut gram = vec![0_i128; kk];
            for j1 in 0..k {
                let c1 = &cols_i32[j1 * d2..(j1 + 1) * d2];
                for j2 in j1..k {
                    let c2 = &cols_i32[j2 * d2..(j2 + 1) * d2];
                    let val = i128::from(dot_i32_to_i64(c1, c2));
                    gram[j1 * k + j2] = val;
                    gram[j2 * k + j1] = val;
                }
            }
            return Some(gram);
        }
    }

    let mut gram = vec![0_i128; kk];
    for row in q_flat.chunks_exact(k) {
        for (j1, &v1_raw) in row.iter().enumerate() {
            let v1 = i128::from(v1_raw);
            let g_row = &mut gram[j1 * k..(j1 + 1) * k];
            for (g_dst, &v2_raw) in g_row.iter_mut().zip(row.iter()) {
                let prod = v1.checked_mul(i128::from(v2_raw))?;
                *g_dst = g_dst.checked_add(prod)?;
            }
        }
    }
    Some(gram)
}

/// Fast mathematically-guarded projection `u2 = Q^T z` and `||z||_2^2`.
///
/// Only called AFTER verifying `(d2 as u128) * (q_max as u128) * (z_max as u128) <= i64::MAX as u128`
/// and `(d2 as u128) * (z_max as u128) * (z_max as u128) <= i64::MAX as u128`, which proves
/// every intermediate product and partial sum stays strictly inside `[-i64::MAX, +i64::MAX]`.
#[inline]
fn project_and_norm_inbounds_i64(
    q_cols: &[i64],
    d2: usize,
    k: usize,
    z_row: &[i64],
    u2_out: &mut [i128],
) -> i128 {
    let mut z_norm_sq: i64 = 0;
    for &zi in z_row {
        z_norm_sq = z_norm_sq.wrapping_add(zi.wrapping_mul(zi));
    }

    let mut j = 0usize;
    while j + 4 <= k {
        let c0 = &q_cols[j * d2..(j + 1) * d2];
        let c1 = &q_cols[(j + 1) * d2..(j + 2) * d2];
        let c2 = &q_cols[(j + 2) * d2..(j + 3) * d2];
        let c3 = &q_cols[(j + 3) * d2..(j + 4) * d2];
        let mut s0: i64 = 0;
        let mut s1: i64 = 0;
        let mut s2: i64 = 0;
        let mut s3: i64 = 0;
        for ((((&zi, &v0), &v1), &v2), &v3) in z_row
            .iter()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            s0 = s0.wrapping_add(v0.wrapping_mul(zi));
            s1 = s1.wrapping_add(v1.wrapping_mul(zi));
            s2 = s2.wrapping_add(v2.wrapping_mul(zi));
            s3 = s3.wrapping_add(v3.wrapping_mul(zi));
        }
        u2_out[j] = i128::from(s0);
        u2_out[j + 1] = i128::from(s1);
        u2_out[j + 2] = i128::from(s2);
        u2_out[j + 3] = i128::from(s3);
        j += 4;
    }
    while j < k {
        let col = &q_cols[j * d2..(j + 1) * d2];
        let mut s0: i64 = 0;
        for (&zi, &v0) in z_row.iter().zip(col.iter()) {
            s0 = s0.wrapping_add(v0.wrapping_mul(zi));
        }
        u2_out[j] = i128::from(s0);
        j += 1;
    }
    i128::from(z_norm_sq)
}

/// Fast mathematically-guarded projection `u2 = Q^T z` (without `||z||_2^2`) when `(d2 * q_max * z_max) <= i64::MAX`.
#[inline]
fn project_only_inbounds_i64(q_cols: &[i64], d2: usize, k: usize, z_row: &[i64], u2_out: &mut [i128]) {
    let mut j = 0usize;
    while j + 4 <= k {
        let c0 = &q_cols[j * d2..(j + 1) * d2];
        let c1 = &q_cols[(j + 1) * d2..(j + 2) * d2];
        let c2 = &q_cols[(j + 2) * d2..(j + 3) * d2];
        let c3 = &q_cols[(j + 3) * d2..(j + 4) * d2];
        let mut s0: i64 = 0;
        let mut s1: i64 = 0;
        let mut s2: i64 = 0;
        let mut s3: i64 = 0;
        for ((((&zi, &v0), &v1), &v2), &v3) in z_row
            .iter()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            s0 = s0.wrapping_add(v0.wrapping_mul(zi));
            s1 = s1.wrapping_add(v1.wrapping_mul(zi));
            s2 = s2.wrapping_add(v2.wrapping_mul(zi));
            s3 = s3.wrapping_add(v3.wrapping_mul(zi));
        }
        u2_out[j] = i128::from(s0);
        u2_out[j + 1] = i128::from(s1);
        u2_out[j + 2] = i128::from(s2);
        u2_out[j + 3] = i128::from(s3);
        j += 4;
    }
    while j < k {
        let col = &q_cols[j * d2..(j + 1) * d2];
        let mut s0: i64 = 0;
        for (&zi, &v0) in z_row.iter().zip(col.iter()) {
            s0 = s0.wrapping_add(v0.wrapping_mul(zi));
        }
        u2_out[j] = i128::from(s0);
        j += 1;
    }
}

/// Evaluate exact `s^4 ||z2||_2^2 - 2 s^2 ||u2||_2^2 + u2^T (Q^T Q) u2` in checked `i128` (`None` on overflow).
#[inline]
fn gram_null_residual_checked(
    s_sq: i128,
    s_fourth: i128,
    gram: &[i128],
    k: usize,
    z_norm_sq: i128,
    u2: &[i128],
) -> Option<i128> {
    let t1 = s_fourth.checked_mul(z_norm_sq)?;
    let mut u2_norm_sq: i128 = 0;
    for &uj in u2 {
        u2_norm_sq = u2_norm_sq.checked_add(uj.checked_mul(uj)?)?;
    }
    let two_s_sq = 2_i128.checked_mul(s_sq)?;
    let t2 = two_s_sq.checked_mul(u2_norm_sq)?;

    let mut t3: i128 = 0;
    for (j1, &u_j1) in u2.iter().enumerate() {
        let g_row = &gram[j1 * k..(j1 + 1) * k];
        let mut row_dot: i128 = 0;
        for (&g_12, &u_j2) in g_row.iter().zip(u2.iter()) {
            row_dot = row_dot.checked_add(g_12.checked_mul(u_j2)?)?;
        }
        t3 = t3.checked_add(u_j1.checked_mul(row_dot)?)?;
    }
    t1.checked_sub(t2)?.checked_add(t3)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_firewall_from_null_and_u2(
    null_sq: i128,
    u2: &[i128],
    h: &[i64],
    norm_sq_h: i128,
    l1_h: i128,
    q_step: i128,
    tau: i128,
    eps_align_sq: i128,
    eps_null_sq: i128,
    out_code_row: &mut [i64],
) -> Result<i32, FastCertError> {
    if null_sq > eps_null_sq {
        return Ok(BATCH_FIREWALL_REJECT_NULL_ANOMALY);
    }
    if q_step <= 0 {
        return Ok(BATCH_FIREWALL_ABSTAIN_MARGIN);
    }

    let mut dot_hq: i128 = 0;
    for ((&hj_raw, &u2_j), dst_code) in h.iter().zip(u2.iter()).zip(out_code_row.iter_mut()) {
        let cj = ediv_i128(u2_j, q_step)?;
        let cj_i64 = i64::try_from(cj).map_err(|_| FastCertError::Overflow)?;
        *dst_code = cj_i64;
        let qc = q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
        let term = i128::from(hj_raw)
            .checked_mul(qc)
            .ok_or(FastCertError::Overflow)?;
        dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;
    }

    let slack = q_step.checked_mul(l1_h).ok_or(FastCertError::Overflow)?;
    let m_eff = dot_hq
        .checked_sub(slack)
        .ok_or(FastCertError::Overflow)?
        .checked_sub(tau)
        .ok_or(FastCertError::Overflow)?;

    if m_eff < 0 {
        return Ok(BATCH_FIREWALL_ABSTAIN_MARGIN);
    }
    if margin_dominates_u256(norm_sq_h, eps_align_sq, m_eff)? {
        Ok(BATCH_FIREWALL_PASS_QUANTIZED)
    } else {
        Ok(BATCH_FIREWALL_ABSTAIN_MARGIN)
    }
}

/// Contiguous row-major `i64` batch evaluator for `Platonic.QuantizedFirewall.evaluateFirewall`.
///
/// Marks any individual row whose `i128` accumulator or `i64` output code overflows with
/// [`FIREWALL_ROW_OVERFLOW`] (`-2`) without aborting valid rows, returning `Ok(rust_fastpath_count)`.
#[allow(clippy::too_many_arguments)]
pub fn batch_evaluate_firewall_i64(
    d2: usize,
    k: usize,
    n_batch: usize,
    q_flat: &[i64],
    h: &[i64],
    s: i64,
    step_q: i64,
    tau: i128,
    eps_align_sq: i128,
    eps_null_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
    out_codes: &mut [i64],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    let expected_codes = n_batch.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if q_flat.len() != expected_q
        || h.len() != k
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
        || out_codes.len() != expected_codes
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }

    let norm_sq_h = match norm_sq_i64(h) {
        Ok(v) => v,
        Err(FastCertError::Overflow) => {
            out_tags.fill(FIREWALL_ROW_OVERFLOW);
            return Ok(0);
        }
        Err(e) => return Err(e),
    };
    let mut l1_h: i128 = 0;
    for &hj_raw in h {
        let abs_h = match i128::from(hj_raw).checked_abs() {
            Some(v) => v,
            None => {
                out_tags.fill(FIREWALL_ROW_OVERFLOW);
                return Ok(0);
            }
        };
        l1_h = match l1_h.checked_add(abs_h) {
            Some(v) => v,
            None => {
                out_tags.fill(FIREWALL_ROW_OVERFLOW);
                return Ok(0);
            }
        };
    }

    let q_max = max_abs_u64(q_flat);
    let mut q_cols_lazy: Option<Vec<i64>> = None;
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let s_i128 = i128::from(s);
    let gram_bundle = s_i128
        .checked_mul(s_i128)
        .and_then(|s_sq| s_sq.checked_mul(s_sq).map(|s4| (s_sq, s4)))
        .and_then(|(s_sq, s4)| {
            precompute_gram_checked(q_flat, q_cols_i32_opt.as_deref(), d2, k, q_max)
                .map(|g| (s_sq, s4, g))
        });

    let q_step_i128 = i128::from(step_q);
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let d2_u128 = d2 as u128;
    let q_max_u128 = q_max as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;

    let mut b_base = 0usize;
    if let (Some(ref q_cols_i32), Some((s_sq, s_fourth, ref gram))) =
        (&q_cols_i32_opt, &gram_bundle)
    {
        while b_base + 4 <= n_batch {
            let z_slice = &z2_batch[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128
                && d2_u128.saturating_mul(z_bound).saturating_mul(z_bound) <= i64_max_u128;

            if tile_inbounds {
                let znorms = [
                    dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]),
                    dot_i32_to_i64(&z_tile_i32[1], &z_tile_i32[1]),
                    dot_i32_to_i64(&z_tile_i32[2], &z_tile_i32[2]),
                    dot_i32_to_i64(&z_tile_i32[3], &z_tile_i32[3]),
                ];
                for j in 0..k {
                    let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                    let dots = dot_col_tile4_i32_to_i64(
                        q_col,
                        &z_tile_i32[0],
                        &z_tile_i32[1],
                        &z_tile_i32[2],
                        &z_tile_i32[3],
                    );
                    u2_tile[0][j] = i128::from(dots[0]);
                    u2_tile[1][j] = i128::from(dots[1]);
                    u2_tile[2][j] = i128::from(dots[2]);
                    u2_tile[3][j] = i128::from(dots[3]);
                }

                let rows_arr = [z0, z1, z2, z3];
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    let dst_code = &mut out_codes[row_idx * k..(row_idx + 1) * k];
                    let z_norm_sq = i128::from(znorms[lane]);
                    let outcome = match gram_null_residual_checked(
                        *s_sq,
                        *s_fourth,
                        gram,
                        k,
                        z_norm_sq,
                        &u2_tile[lane],
                    ) {
                        Some(null_sq) => finish_firewall_from_null_and_u2(
                            null_sq,
                            &u2_tile[lane],
                            h,
                            norm_sq_h,
                            l1_h,
                            q_step_i128,
                            tau,
                            eps_align_sq,
                            eps_null_sq,
                            dst_code,
                        ),
                        None => match null_residual_sq_and_proj(s, q_flat, d2, k, rows_arr[lane]) {
                            Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                                null_sq,
                                &u2_exact,
                                h,
                                norm_sq_h,
                                l1_h,
                                q_step_i128,
                                tau,
                                eps_align_sq,
                                eps_null_sq,
                                dst_code,
                            ),
                            Err(e) => Err(e),
                        },
                    };
                    match outcome {
                        Ok(tag) => {
                            out_tags[row_idx] = tag;
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags[row_idx] = FIREWALL_ROW_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            let q_cols_opt: Option<&[i64]> =
                Some(q_cols_lazy.get_or_insert_with(|| transpose_row_to_col_major(q_flat, d2, k)));
            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_batch[row_idx * d2..(row_idx + 1) * d2];
                let dst_code = &mut out_codes[row_idx * k..(row_idx + 1) * k];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let z_in = d2_u128
                    .saturating_mul(z_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let fast_res = if q_in && z_in {
                    if z_max_u128 <= i32_max_u128 {
                        let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                        let zn = i128::from(dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]));
                        for j in 0..k {
                            let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                            u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                        }
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    h,
                                    norm_sq_h,
                                    l1_h,
                                    q_step_i128,
                                    tau,
                                    eps_align_sq,
                                    eps_null_sq,
                                    dst_code,
                                )
                            },
                        )
                    } else if let Some(q_cols) = q_cols_opt {
                        let zn = project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    h,
                                    norm_sq_h,
                                    l1_h,
                                    q_step_i128,
                                    tau,
                                    eps_align_sq,
                                    eps_null_sq,
                                    dst_code,
                                )
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                let row_outcome = match fast_res {
                    Some(res) => res,
                    None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                        Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                            null_sq,
                            &u2_exact,
                            h,
                            norm_sq_h,
                            l1_h,
                            q_step_i128,
                            tau,
                            eps_align_sq,
                            eps_null_sq,
                            dst_code,
                        ),
                        Err(e) => Err(e),
                    },
                };
                match row_outcome {
                    Ok(tag) => {
                        out_tags[row_idx] = tag;
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags[row_idx] = FIREWALL_ROW_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    if b_base < n_batch {
        let q_cols = q_cols_lazy.get_or_insert_with(|| transpose_row_to_col_major(q_flat, d2, k));
        for row_idx in b_base..n_batch {
            let z_row = &z2_batch[row_idx * d2..(row_idx + 1) * d2];
            let dst_code = &mut out_codes[row_idx * k..(row_idx + 1) * k];
            let z_max_u128 = max_abs_u64(z_row) as u128;
            let q_inbounds = d2_u128
                .saturating_mul(q_max_u128)
                .saturating_mul(z_max_u128)
                <= i64_max_u128;
            let z_inbounds = d2_u128
                .saturating_mul(z_max_u128)
                .saturating_mul(z_max_u128)
                <= i64_max_u128;

            let fast_res: Option<Result<i32, FastCertError>> = if q_inbounds && z_inbounds {
                if let Some((s_sq, s_fourth, ref gram)) = gram_bundle {
                    let z_norm_sq =
                        project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                    gram_null_residual_checked(s_sq, s_fourth, gram, k, z_norm_sq, &u2_buf).map(
                        |null_sq| {
                            finish_firewall_from_null_and_u2(
                                null_sq,
                                &u2_buf,
                                h,
                                norm_sq_h,
                                l1_h,
                                q_step_i128,
                                tau,
                                eps_align_sq,
                                eps_null_sq,
                                dst_code,
                            )
                        },
                    )
                } else {
                    None
                }
            } else {
                None
            };

            let row_outcome = match fast_res {
                Some(res) => res,
                None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                    Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                        null_sq,
                        &u2_exact,
                        h,
                        norm_sq_h,
                        l1_h,
                        q_step_i128,
                        tau,
                        eps_align_sq,
                        eps_null_sq,
                        dst_code,
                    ),
                    Err(e) => Err(e),
                },
            };

            match row_outcome {
                Ok(tag) => {
                    out_tags[row_idx] = tag;
                    fast_count += 1;
                }
                Err(FastCertError::Overflow) => {
                    out_tags[row_idx] = FIREWALL_ROW_OVERFLOW;
                }
                Err(e) => return Err(e),
            }
        }
    }
    Ok(fast_count)
}

/// Contiguous row-major `i64` batch evaluator for `Platonic.MahalanobisCert.mahalanobisPolyhedralCert`.
///
/// Writes `1` (`true`), `0` (`false`), or [`MAHALANOBIS_ROW_OVERFLOW`] (`-2`) into `out_tags`
/// and returns `Ok(rust_fastpath_count)`.
#[allow(clippy::too_many_arguments)]
pub fn batch_mahalanobis_polyhedral_i64(
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    n_batch: usize,
    q_flat: &[i64],
    w_flat: &[i64],
    h_mat: &[i64],
    g_mat: &[i64],
    s: i64,
    tau: &[i128],
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    if q_flat.len() != expected_q
        || w_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_mat.len() != expected_g
        || tau.len() != m
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }
    if m == 0 {
        out_tags.fill(BATCH_CERT_TRUE);
        return Ok(n_batch);
    }

    let s_i128 = i128::from(s);
    let mut facet_norms: Vec<(i128, i128)> = Vec::with_capacity(m);
    for f_idx in 0..m {
        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_row = if r == 0 {
            &[][..]
        } else {
            &g_mat[f_idx * r..(f_idx + 1) * r]
        };
        let norm_g = match norm_sq_i64(g_row) {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(MAHALANOBIS_ROW_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        let norm_rh = match dual_decomp_residual_i128(s_i128, w_flat, r, k, h_row, g_row)
            .and_then(|rh| norm_sq_i128_slice(&rh))
        {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(MAHALANOBIS_ROW_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        facet_norms.push((norm_g, norm_rh));
    }

    let q_max = max_abs_u64(q_flat);
    let mut q_cols_lazy: Option<Vec<i64>> = None;
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_max_u128 = q_max as u128;
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;

    let mut b_base = 0usize;
    if let Some(ref q_cols_i32) = q_cols_i32_opt {
        while b_base + 4 <= n_batch {
            let z_slice = &z2_batch[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128;

            if tile_inbounds {
                for j in 0..k {
                    let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                    let dots = dot_col_tile4_i32_to_i64(
                        q_col,
                        &z_tile_i32[0],
                        &z_tile_i32[1],
                        &z_tile_i32[2],
                        &z_tile_i32[3],
                    );
                    u2_tile[0][j] = i128::from(dots[0]);
                    u2_tile[1][j] = i128::from(dots[1]);
                    u2_tile[2][j] = i128::from(dots[2]);
                    u2_tile[3][j] = i128::from(dots[3]);
                }

                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    let mut row_res: Result<bool, FastCertError> = Ok(true);
                    for f_idx in 0..m {
                        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
                        let (norm_g, norm_rh) = facet_norms[f_idx];
                        match eval_mahalanobis_facet_with_u2(
                            &u2_tile[lane],
                            h_row,
                            norm_g,
                            norm_rh,
                            s_i128,
                            tau[f_idx],
                            eps_mah_sq,
                            eps_iso_sq,
                        ) {
                            Ok(true) => {}
                            Ok(false) => {
                                row_res = Ok(false);
                                break;
                            }
                            Err(e) => {
                                row_res = Err(e);
                                break;
                            }
                        }
                    }
                    match row_res {
                        Ok(ok_flag) => {
                            out_tags[row_idx] = if ok_flag {
                                BATCH_CERT_TRUE
                            } else {
                                BATCH_CERT_FALSE
                            };
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags[row_idx] = MAHALANOBIS_ROW_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            let q_cols_opt: Option<&[i64]> =
                Some(q_cols_lazy.get_or_insert_with(|| transpose_row_to_col_major(q_flat, d2, k)));
            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_batch[row_idx * d2..(row_idx + 1) * d2];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let u2_res: Result<(), FastCertError> = if q_in && z_max_u128 <= i32_max_u128 {
                    let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Ok(())
                } else if let (true, Some(q_cols)) = (q_in, q_cols_opt) {
                    project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                    Ok(())
                } else {
                    match mat_t_vec_i128(q_flat, d2, k, z_row) {
                        Ok(v) => {
                            u2_buf.copy_from_slice(&v);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                let mut row_result: Result<bool, FastCertError> = u2_res.map(|()| true);
                if row_result.is_ok() {
                    for f_idx in 0..m {
                        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
                        let (norm_g, norm_rh) = facet_norms[f_idx];
                        match eval_mahalanobis_facet_with_u2(
                            &u2_buf,
                            h_row,
                            norm_g,
                            norm_rh,
                            s_i128,
                            tau[f_idx],
                            eps_mah_sq,
                            eps_iso_sq,
                        ) {
                            Ok(true) => {}
                            Ok(false) => {
                                row_result = Ok(false);
                                break;
                            }
                            Err(e) => {
                                row_result = Err(e);
                                break;
                            }
                        }
                    }
                }
                match row_result {
                    Ok(ok_flag) => {
                        out_tags[row_idx] = if ok_flag {
                            BATCH_CERT_TRUE
                        } else {
                            BATCH_CERT_FALSE
                        };
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags[row_idx] = MAHALANOBIS_ROW_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    if b_base < n_batch {
        let q_cols = q_cols_lazy.get_or_insert_with(|| transpose_row_to_col_major(q_flat, d2, k));
        for row_idx in b_base..n_batch {
            let z_row = &z2_batch[row_idx * d2..(row_idx + 1) * d2];
            let dst_tag = &mut out_tags[row_idx];
            let z_max_u128 = max_abs_u64(z_row) as u128;
            let q_inbounds = d2_u128
                .saturating_mul(q_max_u128)
                .saturating_mul(z_max_u128)
                <= i64_max_u128;

            let u2_res: Result<(), FastCertError> = if q_inbounds {
                project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                Ok(())
            } else {
                match mat_t_vec_i128(q_flat, d2, k, z_row) {
                    Ok(v) => {
                        u2_buf.copy_from_slice(&v);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            };

            let mut row_result: Result<bool, FastCertError> = u2_res.map(|()| true);
            if row_result.is_ok() {
                for f_idx in 0..m {
                    let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
                    let (norm_g, norm_rh) = facet_norms[f_idx];
                    match eval_mahalanobis_facet_with_u2(
                        &u2_buf,
                        h_row,
                        norm_g,
                        norm_rh,
                        s_i128,
                        tau[f_idx],
                        eps_mah_sq,
                        eps_iso_sq,
                    ) {
                        Ok(true) => {}
                        Ok(false) => {
                            row_result = Ok(false);
                            break;
                        }
                        Err(e) => {
                            row_result = Err(e);
                            break;
                        }
                    }
                }
            }

            match row_result {
                Ok(ok_flag) => {
                    *dst_tag = if ok_flag {
                        BATCH_CERT_TRUE
                    } else {
                        BATCH_CERT_FALSE
                    };
                    fast_count += 1;
                }
                Err(FastCertError::Overflow) => {
                    *dst_tag = MAHALANOBIS_ROW_OVERFLOW;
                }
                Err(e) => return Err(e),
            }
        }
    }
    Ok(fast_count)
}

// ---------------------------------------------------------------------------
// v0.4: 4-Regime Dual-Shift Firewall, Per-Facet Cones, Taylor Pullback, &
//       `std::thread::scope` Multi-Core Batch Kernels
// ---------------------------------------------------------------------------

#[inline]
fn project_tile4_i32_cols(
    q_cols_i32: &[i32],
    d2: usize,
    k: usize,
    z_tile_i32: &[Vec<i32>; 4],
    u2_tile: &mut [Vec<i128>; 4],
) {
    for j in 0..k {
        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
        let dots = dot_col_tile4_i32_to_i64(
            q_col,
            &z_tile_i32[0],
            &z_tile_i32[1],
            &z_tile_i32[2],
            &z_tile_i32[3],
        );
        u2_tile[0][j] = i128::from(dots[0]);
        u2_tile[1][j] = i128::from(dots[1]);
        u2_tile[2][j] = i128::from(dots[2]);
        u2_tile[3][j] = i128::from(dots[3]);
    }
}

#[derive(Clone, Copy)]
struct PrecomputedTwoTermRhs {
    always_false: bool,
    xy_sum: [u64; 4],
    four_xy: [u64; 8],
    four_xy_overflow: bool,
}

impl PrecomputedTwoTermRhs {
    #[inline]
    fn build(norm_sq_g: i128, eps_mah_sq: i128, norm_sq_rh: i128, eps_iso_sq: i128) -> Self {
        if (norm_sq_g > 0 && eps_mah_sq < 0) || (norm_sq_rh > 0 && eps_iso_sq < 0) {
            return Self {
                always_false: true,
                xy_sum: [0; 4],
                four_xy: [0; 8],
                four_xy_overflow: false,
            };
        }
        let x_u256 = if norm_sq_g == 0 || eps_mah_sq == 0 {
            [0_u64; 4]
        } else {
            u128_mul_u256(norm_sq_g as u128, eps_mah_sq as u128)
        };
        let y_u256 = if norm_sq_rh == 0 || eps_iso_sq == 0 {
            [0_u64; 4]
        } else {
            u128_mul_u256(norm_sq_rh as u128, eps_iso_sq as u128)
        };
        let (xy_sum, sum_overflow) = u256_add_overflowing(x_u256, y_u256);
        if sum_overflow {
            return Self {
                always_false: true,
                xy_sum: [0; 4],
                four_xy: [0; 8],
                four_xy_overflow: false,
            };
        }
        let xy_prod = u256_mul_u512(x_u256, y_u256);
        match u512_shl2(xy_prod) {
            Some(four_xy) => Self {
                always_false: false,
                xy_sum,
                four_xy,
                four_xy_overflow: false,
            },
            None => Self {
                always_false: false,
                xy_sum,
                four_xy: [0; 8],
                four_xy_overflow: true,
            },
        }
    }

    #[inline]
    fn eval_m_bound(&self, m_bound: i128) -> Result<bool, FastCertError> {
        if m_bound < 0 || self.always_false {
            return Ok(false);
        }
        let m_sq = u128_mul_u256(m_bound as u128, m_bound as u128);
        let Some(diff) = u256_sub_checked(m_sq, self.xy_sum) else {
            return Ok(false);
        };
        if self.four_xy_overflow {
            return Err(FastCertError::Overflow);
        }
        let diff_sq = u256_mul_u512(diff, diff);
        Ok(u512_le(self.four_xy, diff_sq))
    }
}

#[inline]
fn in_span_shift_sq_from_u2_into(
    w_span: &[i64],
    r_span: usize,
    k: usize,
    mu_span: &[i128],
    s_span: i128,
    u2: &[i128],
    diff_buf: &mut [i128],
) -> Result<i128, FastCertError> {
    for ((dst, &u2_j), &mu_j) in diff_buf.iter_mut().zip(u2.iter()).zip(mu_span.iter()) {
        let scaled = s_span.checked_mul(u2_j).ok_or(FastCertError::Overflow)?;
        *dst = scaled.checked_sub(mu_j).ok_or(FastCertError::Overflow)?;
    }
    if r_span == 0 {
        return Ok(0);
    }
    let mut acc: i128 = 0;
    for w_row in w_span.chunks_exact(k) {
        let wl = dot_i64_i128(w_row, diff_buf)?;
        let sq = wl.checked_mul(wl).ok_or(FastCertError::Overflow)?;
        acc = acc.checked_add(sq).ok_or(FastCertError::Overflow)?;
    }
    Ok(acc)
}

/// Compute `InSpanShiftSq(W_span, mu_span, s_span, Q, z2) = || W_span (s_span * (Q^T z2) - mu_span) ||_2^2`
/// matching `Platonic.DualShiftFirewall.InSpanShiftSq`.
#[allow(clippy::too_many_arguments)]
pub fn in_span_shift_sq_i128(
    w_span: &[i64],
    r_span: usize,
    k: usize,
    mu_span: &[i128],
    s_span: i128,
    q_mat: &[i64],
    d2: usize,
    z2: &[i64],
) -> Result<i128, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_w = r_span.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if w_span.len() != expected_w
        || mu_span.len() != k
        || q_mat.len() != expected_q
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    let mut diff_buf = vec![0_i128; k];
    in_span_shift_sq_from_u2_into(w_span, r_span, k, mu_span, s_span, &u2, &mut diff_buf)
}

/// Exact 4-regime Dual-Shift Firewall matching `Platonic.DualShiftFirewall.evaluateDualFirewall`.
///
/// Priority ordering:
/// 1. `!(NullResidualSq(s, Q, z2) <= eps_null_sq)` -> `RejectNullAnomaly`
/// 2. `!(InSpanShiftSq(W_span, mu_span, s_span, Q, z2) <= eps_span_sq)` -> `RejectInSpanShift`
/// 3. `0 < q_step && 0 <= m_eff && twoTermSqrtFreeCert(||g||^2 * eps_mah_sq, ||r_h||^2 * eps_iso_sq, s_mah * m_eff)`
///    -> `PassQuantized(code)` else `AbstainMargin`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_dual_firewall_i128(
    q_mat: &[i64],
    d2: usize,
    w_mat: &[i64],
    r: usize,
    w_span: &[i64],
    r_span: usize,
    k: usize,
    mu_span: &[i128],
    h: &[i64],
    g: &[i64],
    s: i64,
    s_mah: i128,
    s_span: i128,
    q_step: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    eps_null_sq: i128,
    eps_span_sq: i128,
    z2: &[i64],
) -> Result<DualFirewallOutcome, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_ws = r_span.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if q_mat.len() != expected_q
        || w_mat.len() != expected_w
        || w_span.len() != expected_ws
        || mu_span.len() != k
        || h.len() != k
        || g.len() != r
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }

    let (null_sq, u2) = null_residual_sq_and_proj(s, q_mat, d2, k, z2)?;
    if null_sq > eps_null_sq {
        return Ok(DualFirewallOutcome::RejectNullAnomaly);
    }

    let mut diff_buf = vec![0_i128; k];
    let span_sq =
        in_span_shift_sq_from_u2_into(w_span, r_span, k, mu_span, s_span, &u2, &mut diff_buf)?;
    if span_sq > eps_span_sq {
        return Ok(DualFirewallOutcome::RejectInSpanShift);
    }

    if q_step <= 0 {
        return Ok(DualFirewallOutcome::AbstainMargin);
    }

    let mut code = Vec::with_capacity(k);
    let mut dot_hq: i128 = 0;
    let mut l1_h: i128 = 0;
    for (&hj_raw, &u2_j) in h.iter().zip(u2.iter()) {
        let cj = ediv_i128(u2_j, q_step)?;
        code.push(cj);
        let hj = i128::from(hj_raw);
        let qc = q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
        let term = hj.checked_mul(qc).ok_or(FastCertError::Overflow)?;
        dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;
        let abs_hj = hj.checked_abs().ok_or(FastCertError::Overflow)?;
        l1_h = l1_h.checked_add(abs_hj).ok_or(FastCertError::Overflow)?;
    }
    let slack = q_step.checked_mul(l1_h).ok_or(FastCertError::Overflow)?;
    let m_eff = dot_hq
        .checked_sub(slack)
        .ok_or(FastCertError::Overflow)?
        .checked_sub(tau)
        .ok_or(FastCertError::Overflow)?;

    let r_h = dual_decomp_residual_i128(s_mah, w_mat, r, k, h, g)?;
    let norm_sq_g = norm_sq_i64(g)?;
    let norm_sq_rh = norm_sq_i128_slice(&r_h)?;

    if m_eff < 0 {
        return Ok(DualFirewallOutcome::AbstainMargin);
    }
    let m_bound = s_mah.checked_mul(m_eff).ok_or(FastCertError::Overflow)?;
    let pre = PrecomputedTwoTermRhs::build(norm_sq_g, eps_mah_sq, norm_sq_rh, eps_iso_sq);
    if pre.eval_m_bound(m_bound)? {
        Ok(DualFirewallOutcome::PassQuantized(code))
    } else {
        Ok(DualFirewallOutcome::AbstainMargin)
    }
}

/// Per-facet Mahalanobis polyhedral cone certificate matching
/// `Platonic.DualShiftFirewall.perFacetMahalanobisCert`.
///
/// `w_facets_flat` has shape `m * r_f * k` (`m` facet whiteners of shape `r_f x k`),
/// `h_mat` has shape `m * k`, `g_facets_flat` has shape `m * r_f`, and `tau` / `eps_facet_mah_sq`
/// have length `m`.
#[allow(clippy::too_many_arguments)]
pub fn per_facet_mahalanobis_cert_i128(
    q_mat: &[i64],
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    w_facets_flat: &[i64],
    h_mat: &[i64],
    g_facets_flat: &[i64],
    s_mah: i128,
    tau: &[i128],
    eps_facet_mah_sq: &[i128],
    eps_iso_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let rk = r_f.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = m.checked_mul(rk).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r_f).ok_or(FastCertError::InvalidArg)?;
    if q_mat.len() != expected_q
        || w_facets_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_facets_flat.len() != expected_g
        || tau.len() != m
        || eps_facet_mah_sq.len() != m
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }
    if m == 0 {
        return Ok(true);
    }
    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    for f_idx in 0..m {
        let w_j = if rk == 0 {
            &[][..]
        } else {
            &w_facets_flat[f_idx * rk..(f_idx + 1) * rk]
        };
        let h_j = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_j = if r_f == 0 {
            &[][..]
        } else {
            &g_facets_flat[f_idx * r_f..(f_idx + 1) * r_f]
        };
        let r_hj = dual_decomp_residual_i128(s_mah, w_j, r_f, k, h_j, g_j)?;
        let norm_sq_gj = norm_sq_i64(g_j)?;
        let norm_sq_rhj = norm_sq_i128_slice(&r_hj)?;
        if !eval_mahalanobis_facet_with_u2(
            &u2,
            h_j,
            norm_sq_gj,
            norm_sq_rhj,
            s_mah,
            tau[f_idx],
            eps_facet_mah_sq[f_idx],
            eps_iso_sq,
        )? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Square-root-free finite-step Taylor-pullback target margin certificate matching
/// `Platonic.TaylorPullback.taylorSteerMarginCert`.
///
/// Evaluates `m_scaled = s_rem * (base_readout + alpha * <J^T gamma_w, M_pull (J^T gamma_w)> - tau_out)`
/// in exact `[u64; 4]` (`u256`) and `normSq(gamma_w) * eps_rem_sq <= m_scaled^2` in `[u64; 8]` (`u512`).
#[allow(clippy::too_many_arguments)]
pub fn taylor_steer_margin_cert_i128(
    m_pull: &[i64],
    d_in: usize,
    j_mat: &[i64],
    d_out: usize,
    gamma_w: &[i64],
    s_rem: i128,
    alpha: i128,
    base_readout: i128,
    tau_out: i128,
    eps_rem_sq: i128,
) -> Result<bool, FastCertError> {
    if d_in == 0 || d_out == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_m = d_in.checked_mul(d_in).ok_or(FastCertError::InvalidArg)?;
    let expected_j = d_out.checked_mul(d_in).ok_or(FastCertError::InvalidArg)?;
    if m_pull.len() != expected_m || j_mat.len() != expected_j || gamma_w.len() != d_out {
        return Err(FastCertError::InvalidArg);
    }
    let v_w = mat_t_vec_i128(j_mat, d_out, d_in, gamma_w)?;
    let mut quad_gain: i128 = 0;
    for (m_row, &vw_i) in m_pull.chunks_exact(d_in).zip(v_w.iter()) {
        let mv_i = dot_i64_i128(m_row, &v_w)?;
        let prod = vw_i.checked_mul(mv_i).ok_or(FastCertError::Overflow)?;
        quad_gain = quad_gain.checked_add(prod).ok_or(FastCertError::Overflow)?;
    }
    let lin_gain = alpha
        .checked_mul(quad_gain)
        .ok_or(FastCertError::Overflow)?;
    let lin_margin = base_readout
        .checked_add(lin_gain)
        .ok_or(FastCertError::Overflow)?
        .checked_sub(tau_out)
        .ok_or(FastCertError::Overflow)?;
    let norm_sq_gamma = norm_sq_i64(gamma_w)?;

    if s_rem <= 0 || lin_margin < 0 {
        return Ok(false);
    }
    if eps_rem_sq <= 0 || norm_sq_gamma == 0 {
        return Ok(true);
    }
    let m_scaled_u256 = u128_mul_u256(s_rem as u128, lin_margin as u128);
    let rhs_u512 = u256_mul_u512(m_scaled_u256, m_scaled_u256);
    let lhs_u256 = u128_mul_u256(norm_sq_gamma as u128, eps_rem_sq as u128);
    let lhs_u512 = [
        0,
        0,
        0,
        0,
        lhs_u256[0],
        lhs_u256[1],
        lhs_u256[2],
        lhs_u256[3],
    ];
    Ok(u512_le(lhs_u512, rhs_u512))
}

#[inline]
fn resolve_effective_threads(n_threads: usize, n_batch: usize) -> usize {
    if n_batch <= 1 {
        return 1;
    }
    let requested = if n_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        n_threads
    };
    requested.max(1).min(n_batch)
}

#[inline]
fn compute_aligned_chunk_rows(n_batch: usize, workers: usize) -> usize {
    if workers <= 1 {
        return n_batch.max(1);
    }
    let raw = (n_batch + workers - 1) / workers;
    if n_batch >= workers.saturating_mul(4) {
        ((raw + 3) & !3).max(4)
    } else {
        raw.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_firewall_chunk_i64(
    d2: usize,
    k: usize,
    q_flat: &[i64],
    q_cols_opt: Option<&[i64]>,
    q_cols_i32_opt: Option<&[i32]>,
    gram_bundle: Option<&(i128, i128, Vec<i128>)>,
    q_max_u128: u128,
    h: &[i64],
    norm_sq_h: i128,
    l1_h: i128,
    s: i64,
    q_step_i128: i128,
    tau: i128,
    eps_align_sq: i128,
    eps_null_sq: i128,
    z2_chunk: &[i64],
    out_tags_chunk: &mut [i32],
    out_codes_chunk: &mut [i64],
) -> Result<usize, FastCertError> {
    let chunk_n = out_tags_chunk.len();
    if chunk_n == 0 {
        return Ok(0);
    }
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let mut b_base = 0usize;

    if let (Some(q_cols_i32), Some((s_sq, s_fourth, ref gram))) = (q_cols_i32_opt, gram_bundle) {
        while b_base + 4 <= chunk_n {
            let z_slice = &z2_chunk[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128
                && d2_u128.saturating_mul(z_bound).saturating_mul(z_bound) <= i64_max_u128;

            if tile_inbounds {
                let znorms = [
                    dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]),
                    dot_i32_to_i64(&z_tile_i32[1], &z_tile_i32[1]),
                    dot_i32_to_i64(&z_tile_i32[2], &z_tile_i32[2]),
                    dot_i32_to_i64(&z_tile_i32[3], &z_tile_i32[3]),
                ];
                project_tile4_i32_cols(q_cols_i32, d2, k, &z_tile_i32, &mut u2_tile);

                let rows_arr = [z0, z1, z2, z3];
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
                    let z_norm_sq = i128::from(znorms[lane]);
                    let outcome = match gram_null_residual_checked(
                        *s_sq,
                        *s_fourth,
                        gram,
                        k,
                        z_norm_sq,
                        &u2_tile[lane],
                    ) {
                        Some(null_sq) => finish_firewall_from_null_and_u2(
                            null_sq,
                            &u2_tile[lane],
                            h,
                            norm_sq_h,
                            l1_h,
                            q_step_i128,
                            tau,
                            eps_align_sq,
                            eps_null_sq,
                            dst_code,
                        ),
                        None => match null_residual_sq_and_proj(s, q_flat, d2, k, rows_arr[lane]) {
                            Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                                null_sq,
                                &u2_exact,
                                h,
                                norm_sq_h,
                                l1_h,
                                q_step_i128,
                                tau,
                                eps_align_sq,
                                eps_null_sq,
                                dst_code,
                            ),
                            Err(e) => Err(e),
                        },
                    };
                    match outcome {
                        Ok(tag) => {
                            out_tags_chunk[row_idx] = tag;
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
                let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let z_in = d2_u128
                    .saturating_mul(z_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let fast_res = if q_in && z_in {
                    if z_max_u128 <= i32_max_u128 {
                        let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                        let zn = i128::from(dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]));
                        for j in 0..k {
                            let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                            u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                        }
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    h,
                                    norm_sq_h,
                                    l1_h,
                                    q_step_i128,
                                    tau,
                                    eps_align_sq,
                                    eps_null_sq,
                                    dst_code,
                                )
                            },
                        )
                    } else if let Some(q_cols) = q_cols_opt {
                        let zn = project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    h,
                                    norm_sq_h,
                                    l1_h,
                                    q_step_i128,
                                    tau,
                                    eps_align_sq,
                                    eps_null_sq,
                                    dst_code,
                                )
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                let row_outcome = match fast_res {
                    Some(res) => res,
                    None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                        Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                            null_sq,
                            &u2_exact,
                            h,
                            norm_sq_h,
                            l1_h,
                            q_step_i128,
                            tau,
                            eps_align_sq,
                            eps_null_sq,
                            dst_code,
                        ),
                        Err(e) => Err(e),
                    },
                };
                match row_outcome {
                    Ok(tag) => {
                        out_tags_chunk[row_idx] = tag;
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    for row_idx in b_base..chunk_n {
        let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
        let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
        let z_max_u128 = max_abs_u64(z_row) as u128;
        let q_inbounds = d2_u128
            .saturating_mul(q_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;
        let z_inbounds = d2_u128
            .saturating_mul(z_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;

        let fast_res: Option<Result<i32, FastCertError>> = if q_inbounds && z_inbounds {
            if let Some((s_sq, s_fourth, ref gram)) = gram_bundle {
                let maybe_zn: Option<i128> = if let (Some(q_cols_i32), true) =
                    (q_cols_i32_opt, z_max_u128 <= i32_max_u128)
                {
                    let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                    let zn = i128::from(dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]));
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Some(zn)
                } else {
                    q_cols_opt
                        .map(|q_cols| project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf))
                };
                maybe_zn.and_then(|z_norm_sq| {
                    gram_null_residual_checked(*s_sq, *s_fourth, gram, k, z_norm_sq, &u2_buf).map(
                        |null_sq| {
                            finish_firewall_from_null_and_u2(
                                null_sq,
                                &u2_buf,
                                h,
                                norm_sq_h,
                                l1_h,
                                q_step_i128,
                                tau,
                                eps_align_sq,
                                eps_null_sq,
                                dst_code,
                            )
                        },
                    )
                })
            } else {
                None
            }
        } else {
            None
        };

        let row_outcome = match fast_res {
            Some(res) => res,
            None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                Ok((null_sq, u2_exact)) => finish_firewall_from_null_and_u2(
                    null_sq,
                    &u2_exact,
                    h,
                    norm_sq_h,
                    l1_h,
                    q_step_i128,
                    tau,
                    eps_align_sq,
                    eps_null_sq,
                    dst_code,
                ),
                Err(e) => Err(e),
            },
        };
        match row_outcome {
            Ok(tag) => {
                out_tags_chunk[row_idx] = tag;
                fast_count += 1;
            }
            Err(FastCertError::Overflow) => {
                out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(fast_count)
}

/// Multi-threaded `std::thread::scope` batch evaluator for 3-regime `evaluateFirewall`.
///
/// `n_threads == 0` uses `std::thread::available_parallelism()`, `1` runs inline on the caller
/// thread, and `>= 2` partitions disjoint output slices via `chunks_mut`, preserving per-row
/// [`ROW_STATUS_OVERFLOW`] (`-2`) escalation deterministically across all thread counts.
#[allow(clippy::too_many_arguments)]
pub fn batch_evaluate_firewall_mt_i64(
    d2: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_flat: &[i64],
    h: &[i64],
    s: i64,
    step_q: i64,
    tau: i128,
    eps_align_sq: i128,
    eps_null_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
    out_codes: &mut [i64],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    let expected_codes = n_batch.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if q_flat.len() != expected_q
        || h.len() != k
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
        || out_codes.len() != expected_codes
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }

    let norm_sq_h = match norm_sq_i64(h) {
        Ok(v) => v,
        Err(FastCertError::Overflow) => {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        }
        Err(e) => return Err(e),
    };
    let mut l1_h: i128 = 0;
    for &hj_raw in h {
        let Some(abs_h) = i128::from(hj_raw).checked_abs() else {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        };
        let Some(next_l1) = l1_h.checked_add(abs_h) else {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        };
        l1_h = next_l1;
    }

    let q_max = max_abs_u64(q_flat);
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_cols_opt = if q_cols_i32_opt.is_none() {
        Some(transpose_row_to_col_major(q_flat, d2, k))
    } else {
        None
    };
    let s_i128 = i128::from(s);
    let gram_bundle = s_i128
        .checked_mul(s_i128)
        .and_then(|s_sq| s_sq.checked_mul(s_sq).map(|s4| (s_sq, s4)))
        .and_then(|(s_sq, s4)| {
            precompute_gram_checked(q_flat, q_cols_i32_opt.as_deref(), d2, k, q_max)
                .map(|g| (s_sq, s4, g))
        });

    let q_step_i128 = i128::from(step_q);
    let q_max_u128 = q_max as u128;
    let workers = resolve_effective_threads(n_threads, n_batch);
    if workers == 1 {
        return eval_firewall_chunk_i64(
            d2,
            k,
            q_flat,
            q_cols_opt.as_deref(),
            q_cols_i32_opt.as_deref(),
            gram_bundle.as_ref(),
            q_max_u128,
            h,
            norm_sq_h,
            l1_h,
            s,
            q_step_i128,
            tau,
            eps_align_sq,
            eps_null_sq,
            z2_batch,
            out_tags,
            out_codes,
        );
    }

    let chunk_rows = compute_aligned_chunk_rows(n_batch, workers);
    let q_cols_ref = q_cols_opt.as_deref();
    let q_cols_i32_ref = q_cols_i32_opt.as_deref();
    let gram_ref = gram_bundle.as_ref();

    std::thread::scope(|scope| {
        let mut z_iter = z2_batch.chunks(chunk_rows * d2);
        let mut t_iter = out_tags.chunks_mut(chunk_rows);
        let mut c_iter = out_codes.chunks_mut(chunk_rows * k);

        let first_z = z_iter.next().unwrap_or(&[]);
        let first_t = t_iter.next().unwrap_or(&mut []);
        let first_c = c_iter.next().unwrap_or(&mut []);

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for ((zc, tc), cc) in z_iter.zip(t_iter).zip(c_iter) {
            handles.push(scope.spawn(move || {
                eval_firewall_chunk_i64(
                    d2,
                    k,
                    q_flat,
                    q_cols_ref,
                    q_cols_i32_ref,
                    gram_ref,
                    q_max_u128,
                    h,
                    norm_sq_h,
                    l1_h,
                    s,
                    q_step_i128,
                    tau,
                    eps_align_sq,
                    eps_null_sq,
                    zc,
                    tc,
                    cc,
                )
            }));
        }

        let mut total_fast = eval_firewall_chunk_i64(
            d2,
            k,
            q_flat,
            q_cols_ref,
            q_cols_i32_ref,
            gram_ref,
            q_max_u128,
            h,
            norm_sq_h,
            l1_h,
            s,
            q_step_i128,
            tau,
            eps_align_sq,
            eps_null_sq,
            first_z,
            first_t,
            first_c,
        )?;
        for handle in handles {
            let cnt = handle.join().map_err(|_| FastCertError::InvalidArg)??;
            total_fast += cnt;
        }
        Ok(total_fast)
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_dual_firewall_from_null_and_u2(
    null_sq: i128,
    u2: &[i128],
    w_span: &[i64],
    r_span: usize,
    k: usize,
    mu_span: &[i128],
    s_span: i128,
    eps_span_sq: i128,
    h: &[i64],
    l1_h: i128,
    s_mah: i128,
    q_step: i128,
    tau: i128,
    eps_null_sq: i128,
    pre_mah: &PrecomputedTwoTermRhs,
    diff_buf: &mut [i128],
    out_code_row: &mut [i64],
) -> Result<i32, FastCertError> {
    if null_sq > eps_null_sq {
        return Ok(BATCH_DUAL_REJECT_NULL_ANOMALY);
    }
    let span_sq =
        in_span_shift_sq_from_u2_into(w_span, r_span, k, mu_span, s_span, u2, diff_buf)?;
    if span_sq > eps_span_sq {
        return Ok(BATCH_DUAL_REJECT_IN_SPAN_SHIFT);
    }
    if q_step <= 0 {
        return Ok(BATCH_DUAL_ABSTAIN_MARGIN);
    }

    let mut dot_hq: i128 = 0;
    for ((&hj_raw, &u2_j), dst_code) in h.iter().zip(u2.iter()).zip(out_code_row.iter_mut()) {
        let cj = ediv_i128(u2_j, q_step)?;
        let cj_i64 = i64::try_from(cj).map_err(|_| FastCertError::Overflow)?;
        *dst_code = cj_i64;
        let qc = q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
        let term = i128::from(hj_raw)
            .checked_mul(qc)
            .ok_or(FastCertError::Overflow)?;
        dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;
    }
    let slack = q_step.checked_mul(l1_h).ok_or(FastCertError::Overflow)?;
    let m_eff = dot_hq
        .checked_sub(slack)
        .ok_or(FastCertError::Overflow)?
        .checked_sub(tau)
        .ok_or(FastCertError::Overflow)?;
    if m_eff < 0 {
        return Ok(BATCH_DUAL_ABSTAIN_MARGIN);
    }
    let m_bound = s_mah.checked_mul(m_eff).ok_or(FastCertError::Overflow)?;
    if pre_mah.eval_m_bound(m_bound)? {
        Ok(BATCH_DUAL_PASS_QUANTIZED)
    } else {
        Ok(BATCH_DUAL_ABSTAIN_MARGIN)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dual_firewall_chunk_i64(
    d2: usize,
    k: usize,
    q_flat: &[i64],
    q_cols_opt: Option<&[i64]>,
    q_cols_i32_opt: Option<&[i32]>,
    gram_bundle: Option<&(i128, i128, Vec<i128>)>,
    q_max_u128: u128,
    w_span: &[i64],
    r_span: usize,
    mu_span: &[i128],
    s_span: i128,
    eps_span_sq: i128,
    h: &[i64],
    l1_h: i128,
    s: i64,
    s_mah: i128,
    q_step_i128: i128,
    tau: i128,
    eps_null_sq: i128,
    pre_mah: &PrecomputedTwoTermRhs,
    z2_chunk: &[i64],
    out_tags_chunk: &mut [i32],
    out_codes_chunk: &mut [i64],
) -> Result<usize, FastCertError> {
    let chunk_n = out_tags_chunk.len();
    if chunk_n == 0 {
        return Ok(0);
    }
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut diff_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let mut b_base = 0usize;

    if let (Some(q_cols_i32), Some((s_sq, s_fourth, ref gram))) = (q_cols_i32_opt, gram_bundle) {
        while b_base + 4 <= chunk_n {
            let z_slice = &z2_chunk[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128
                && d2_u128.saturating_mul(z_bound).saturating_mul(z_bound) <= i64_max_u128;

            if tile_inbounds {
                let znorms = [
                    dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]),
                    dot_i32_to_i64(&z_tile_i32[1], &z_tile_i32[1]),
                    dot_i32_to_i64(&z_tile_i32[2], &z_tile_i32[2]),
                    dot_i32_to_i64(&z_tile_i32[3], &z_tile_i32[3]),
                ];
                project_tile4_i32_cols(q_cols_i32, d2, k, &z_tile_i32, &mut u2_tile);

                let rows_arr = [z0, z1, z2, z3];
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
                    let z_norm_sq = i128::from(znorms[lane]);
                    let outcome = match gram_null_residual_checked(
                        *s_sq,
                        *s_fourth,
                        gram,
                        k,
                        z_norm_sq,
                        &u2_tile[lane],
                    ) {
                        Some(null_sq) => finish_dual_firewall_from_null_and_u2(
                            null_sq,
                            &u2_tile[lane],
                            w_span,
                            r_span,
                            k,
                            mu_span,
                            s_span,
                            eps_span_sq,
                            h,
                            l1_h,
                            s_mah,
                            q_step_i128,
                            tau,
                            eps_null_sq,
                            pre_mah,
                            &mut diff_buf,
                            dst_code,
                        ),
                        None => match null_residual_sq_and_proj(s, q_flat, d2, k, rows_arr[lane]) {
                            Ok((null_sq, u2_exact)) => finish_dual_firewall_from_null_and_u2(
                                null_sq,
                                &u2_exact,
                                w_span,
                                r_span,
                                k,
                                mu_span,
                                s_span,
                                eps_span_sq,
                                h,
                                l1_h,
                                s_mah,
                                q_step_i128,
                                tau,
                                eps_null_sq,
                                pre_mah,
                                &mut diff_buf,
                                dst_code,
                            ),
                            Err(e) => Err(e),
                        },
                    };
                    match outcome {
                        Ok(tag) => {
                            out_tags_chunk[row_idx] = tag;
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
                let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let z_in = d2_u128
                    .saturating_mul(z_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let fast_res = if q_in && z_in {
                    if z_max_u128 <= i32_max_u128 {
                        let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                        let zn = i128::from(dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]));
                        for j in 0..k {
                            let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                            u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                        }
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_dual_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    w_span,
                                    r_span,
                                    k,
                                    mu_span,
                                    s_span,
                                    eps_span_sq,
                                    h,
                                    l1_h,
                                    s_mah,
                                    q_step_i128,
                                    tau,
                                    eps_null_sq,
                                    pre_mah,
                                    &mut diff_buf,
                                    dst_code,
                                )
                            },
                        )
                    } else if let Some(q_cols) = q_cols_opt {
                        let zn = project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                        gram_null_residual_checked(*s_sq, *s_fourth, gram, k, zn, &u2_buf).map(
                            |nsq| {
                                finish_dual_firewall_from_null_and_u2(
                                    nsq,
                                    &u2_buf,
                                    w_span,
                                    r_span,
                                    k,
                                    mu_span,
                                    s_span,
                                    eps_span_sq,
                                    h,
                                    l1_h,
                                    s_mah,
                                    q_step_i128,
                                    tau,
                                    eps_null_sq,
                                    pre_mah,
                                    &mut diff_buf,
                                    dst_code,
                                )
                            },
                        )
                    } else {
                        None
                    }
                } else {
                    None
                };
                let row_outcome = match fast_res {
                    Some(res) => res,
                    None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                        Ok((null_sq, u2_exact)) => finish_dual_firewall_from_null_and_u2(
                            null_sq,
                            &u2_exact,
                            w_span,
                            r_span,
                            k,
                            mu_span,
                            s_span,
                            eps_span_sq,
                            h,
                            l1_h,
                            s_mah,
                            q_step_i128,
                            tau,
                            eps_null_sq,
                            pre_mah,
                            &mut diff_buf,
                            dst_code,
                        ),
                        Err(e) => Err(e),
                    },
                };
                match row_outcome {
                    Ok(tag) => {
                        out_tags_chunk[row_idx] = tag;
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    for row_idx in b_base..chunk_n {
        let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
        let dst_code = &mut out_codes_chunk[row_idx * k..(row_idx + 1) * k];
        let z_max_u128 = max_abs_u64(z_row) as u128;
        let q_inbounds = d2_u128
            .saturating_mul(q_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;
        let z_inbounds = d2_u128
            .saturating_mul(z_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;

        let fast_res: Option<Result<i32, FastCertError>> = if q_inbounds && z_inbounds {
            if let Some((s_sq, s_fourth, ref gram)) = gram_bundle {
                let maybe_zn: Option<i128> = if let (Some(q_cols_i32), true) =
                    (q_cols_i32_opt, z_max_u128 <= i32_max_u128)
                {
                    let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                    let zn = i128::from(dot_i32_to_i64(&z_tile_i32[0], &z_tile_i32[0]));
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Some(zn)
                } else {
                    q_cols_opt
                        .map(|q_cols| project_and_norm_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf))
                };
                maybe_zn.and_then(|z_norm_sq| {
                    gram_null_residual_checked(*s_sq, *s_fourth, gram, k, z_norm_sq, &u2_buf).map(
                        |null_sq| {
                            finish_dual_firewall_from_null_and_u2(
                                null_sq,
                                &u2_buf,
                                w_span,
                                r_span,
                                k,
                                mu_span,
                                s_span,
                                eps_span_sq,
                                h,
                                l1_h,
                                s_mah,
                                q_step_i128,
                                tau,
                                eps_null_sq,
                                pre_mah,
                                &mut diff_buf,
                                dst_code,
                            )
                        },
                    )
                })
            } else {
                None
            }
        } else {
            None
        };

        let row_outcome = match fast_res {
            Some(res) => res,
            None => match null_residual_sq_and_proj(s, q_flat, d2, k, z_row) {
                Ok((null_sq, u2_exact)) => finish_dual_firewall_from_null_and_u2(
                    null_sq,
                    &u2_exact,
                    w_span,
                    r_span,
                    k,
                    mu_span,
                    s_span,
                    eps_span_sq,
                    h,
                    l1_h,
                    s_mah,
                    q_step_i128,
                    tau,
                    eps_null_sq,
                    pre_mah,
                    &mut diff_buf,
                    dst_code,
                ),
                Err(e) => Err(e),
            },
        };
        match row_outcome {
            Ok(tag) => {
                out_tags_chunk[row_idx] = tag;
                fast_count += 1;
            }
            Err(FastCertError::Overflow) => {
                out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(fast_count)
}

/// Multi-threaded `std::thread::scope` batch evaluator for 4-regime `evaluateDualFirewall`.
#[allow(clippy::too_many_arguments)]
pub fn batch_dual_firewall_mt_i64(
    d2: usize,
    r: usize,
    r_span: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_flat: &[i64],
    w_flat: &[i64],
    w_span: &[i64],
    mu_span: &[i128],
    h: &[i64],
    g: &[i64],
    s: i64,
    s_mah: i128,
    s_span: i128,
    step_q: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    eps_null_sq: i128,
    eps_span_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
    out_codes: &mut [i64],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_ws = r_span.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    let expected_codes = n_batch.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if q_flat.len() != expected_q
        || w_flat.len() != expected_w
        || w_span.len() != expected_ws
        || mu_span.len() != k
        || h.len() != k
        || g.len() != r
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
        || out_codes.len() != expected_codes
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }

    let mut l1_h: i128 = 0;
    for &hj_raw in h {
        let Some(abs_h) = i128::from(hj_raw).checked_abs() else {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        };
        let Some(next_l1) = l1_h.checked_add(abs_h) else {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        };
        l1_h = next_l1;
    }
    let norm_sq_g = match norm_sq_i64(g) {
        Ok(v) => v,
        Err(FastCertError::Overflow) => {
            out_tags.fill(ROW_STATUS_OVERFLOW);
            return Ok(0);
        }
        Err(e) => return Err(e),
    };
    let norm_sq_rh =
        match dual_decomp_residual_i128(s_mah, w_flat, r, k, h, g).and_then(|rh| norm_sq_i128_slice(&rh)) {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
    let pre_mah = PrecomputedTwoTermRhs::build(norm_sq_g, eps_mah_sq, norm_sq_rh, eps_iso_sq);

    let q_max = max_abs_u64(q_flat);
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_cols_opt = if q_cols_i32_opt.is_none() {
        Some(transpose_row_to_col_major(q_flat, d2, k))
    } else {
        None
    };
    let s_i128 = i128::from(s);
    let gram_bundle = s_i128
        .checked_mul(s_i128)
        .and_then(|s_sq| s_sq.checked_mul(s_sq).map(|s4| (s_sq, s4)))
        .and_then(|(s_sq, s4)| {
            precompute_gram_checked(q_flat, q_cols_i32_opt.as_deref(), d2, k, q_max)
                .map(|gr| (s_sq, s4, gr))
        });

    let q_max_u128 = q_max as u128;
    let workers = resolve_effective_threads(n_threads, n_batch);
    if workers == 1 {
        return eval_dual_firewall_chunk_i64(
            d2,
            k,
            q_flat,
            q_cols_opt.as_deref(),
            q_cols_i32_opt.as_deref(),
            gram_bundle.as_ref(),
            q_max_u128,
            w_span,
            r_span,
            mu_span,
            s_span,
            eps_span_sq,
            h,
            l1_h,
            s,
            s_mah,
            step_q,
            tau,
            eps_null_sq,
            &pre_mah,
            z2_batch,
            out_tags,
            out_codes,
        );
    }

    let chunk_rows = compute_aligned_chunk_rows(n_batch, workers);
    let q_cols_ref = q_cols_opt.as_deref();
    let q_cols_i32_ref = q_cols_i32_opt.as_deref();
    let gram_ref = gram_bundle.as_ref();
    let pre_mah_ref = &pre_mah;

    std::thread::scope(|scope| {
        let mut z_iter = z2_batch.chunks(chunk_rows * d2);
        let mut t_iter = out_tags.chunks_mut(chunk_rows);
        let mut c_iter = out_codes.chunks_mut(chunk_rows * k);

        let first_z = z_iter.next().unwrap_or(&[]);
        let first_t = t_iter.next().unwrap_or(&mut []);
        let first_c = c_iter.next().unwrap_or(&mut []);

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for ((zc, tc), cc) in z_iter.zip(t_iter).zip(c_iter) {
            handles.push(scope.spawn(move || {
                eval_dual_firewall_chunk_i64(
                    d2,
                    k,
                    q_flat,
                    q_cols_ref,
                    q_cols_i32_ref,
                    gram_ref,
                    q_max_u128,
                    w_span,
                    r_span,
                    mu_span,
                    s_span,
                    eps_span_sq,
                    h,
                    l1_h,
                    s,
                    s_mah,
                    step_q,
                    tau,
                    eps_null_sq,
                    pre_mah_ref,
                    zc,
                    tc,
                    cc,
                )
            }));
        }

        let mut total_fast = eval_dual_firewall_chunk_i64(
            d2,
            k,
            q_flat,
            q_cols_ref,
            q_cols_i32_ref,
            gram_ref,
            q_max_u128,
            w_span,
            r_span,
            mu_span,
            s_span,
            eps_span_sq,
            h,
            l1_h,
            s,
            s_mah,
            step_q,
            tau,
            eps_null_sq,
            pre_mah_ref,
            first_z,
            first_t,
            first_c,
        )?;
        for handle in handles {
            let cnt = handle.join().map_err(|_| FastCertError::InvalidArg)??;
            total_fast += cnt;
        }
        Ok(total_fast)
    })
}

#[inline]
fn eval_facets_precomputed_with_u2(
    u2: &[i128],
    m: usize,
    k: usize,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
) -> Result<bool, FastCertError> {
    for f_idx in 0..m {
        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
        let dot_hu = dot_i64_i128(h_row, u2)?;
        let m2 = dot_hu.checked_sub(tau[f_idx]).ok_or(FastCertError::Overflow)?;
        if m2 < 0 {
            return Ok(false);
        }
        let m_bound = s_mah.checked_mul(m2).ok_or(FastCertError::Overflow)?;
        if !facet_pre[f_idx].eval_m_bound(m_bound)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn eval_per_facet_mahalanobis_chunk_i64(
    d2: usize,
    m: usize,
    k: usize,
    q_flat: &[i64],
    q_cols_opt: Option<&[i64]>,
    q_cols_i32_opt: Option<&[i32]>,
    q_max_u128: u128,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
    z2_chunk: &[i64],
    out_tags_chunk: &mut [i32],
) -> Result<usize, FastCertError> {
    let chunk_n = out_tags_chunk.len();
    if chunk_n == 0 {
        return Ok(0);
    }
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let mut b_base = 0usize;

    if let Some(q_cols_i32) = q_cols_i32_opt {
        while b_base + 4 <= chunk_n {
            let z_slice = &z2_chunk[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128;

            if tile_inbounds {
                project_tile4_i32_cols(q_cols_i32, d2, k, &z_tile_i32, &mut u2_tile);
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    match eval_facets_precomputed_with_u2(
                        &u2_tile[lane],
                        m,
                        k,
                        h_mat,
                        s_mah,
                        tau,
                        facet_pre,
                    ) {
                        Ok(ok_flag) => {
                            out_tags_chunk[row_idx] =
                                if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let u2_res: Result<(), FastCertError> = if q_in && z_max_u128 <= i32_max_u128 {
                    let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Ok(())
                } else if let (true, Some(q_cols)) = (q_in, q_cols_opt) {
                    project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                    Ok(())
                } else {
                    match mat_t_vec_i128(q_flat, d2, k, z_row) {
                        Ok(v) => {
                            u2_buf.copy_from_slice(&v);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                let row_res = u2_res.and_then(|()| {
                    eval_facets_precomputed_with_u2(&u2_buf, m, k, h_mat, s_mah, tau, facet_pre)
                });
                match row_res {
                    Ok(ok_flag) => {
                        out_tags_chunk[row_idx] =
                            if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    for row_idx in b_base..chunk_n {
        let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
        let z_max_u128 = max_abs_u64(z_row) as u128;
        let q_in = d2_u128
            .saturating_mul(q_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;
        let u2_res: Result<(), FastCertError> = if let (true, Some(q_cols_i32), true) =
            (q_in, q_cols_i32_opt, z_max_u128 <= i32_max_u128)
        {
            let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
            for j in 0..k {
                let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
            }
            Ok(())
        } else if let (true, Some(q_cols)) = (q_in, q_cols_opt) {
            project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
            Ok(())
        } else {
            match mat_t_vec_i128(q_flat, d2, k, z_row) {
                Ok(v) => {
                    u2_buf.copy_from_slice(&v);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        let row_res = u2_res.and_then(|()| {
            eval_facets_precomputed_with_u2(&u2_buf, m, k, h_mat, s_mah, tau, facet_pre)
        });
        match row_res {
            Ok(ok_flag) => {
                out_tags_chunk[row_idx] = if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                fast_count += 1;
            }
            Err(FastCertError::Overflow) => {
                out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(fast_count)
}

/// Multi-threaded `std::thread::scope` batch evaluator for `perFacetMahalanobisCert`.
#[allow(clippy::too_many_arguments)]
pub fn batch_per_facet_mahalanobis_mt_i64(
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_flat: &[i64],
    w_facets_flat: &[i64],
    h_mat: &[i64],
    g_facets_flat: &[i64],
    s_mah: i128,
    tau: &[i128],
    eps_facet_mah_sq: &[i128],
    eps_iso_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let rk = r_f.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = m.checked_mul(rk).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r_f).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    if q_flat.len() != expected_q
        || w_facets_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_facets_flat.len() != expected_g
        || tau.len() != m
        || eps_facet_mah_sq.len() != m
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }
    if m == 0 {
        out_tags.fill(BATCH_CERT_TRUE);
        return Ok(n_batch);
    }

    let mut facet_pre: Vec<PrecomputedTwoTermRhs> = Vec::with_capacity(m);
    for f_idx in 0..m {
        let w_j = if rk == 0 {
            &[][..]
        } else {
            &w_facets_flat[f_idx * rk..(f_idx + 1) * rk]
        };
        let h_j = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_j = if r_f == 0 {
            &[][..]
        } else {
            &g_facets_flat[f_idx * r_f..(f_idx + 1) * r_f]
        };
        let norm_g = match norm_sq_i64(g_j) {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        let norm_rh = match dual_decomp_residual_i128(s_mah, w_j, r_f, k, h_j, g_j)
            .and_then(|rh| norm_sq_i128_slice(&rh))
        {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        facet_pre.push(PrecomputedTwoTermRhs::build(
            norm_g,
            eps_facet_mah_sq[f_idx],
            norm_rh,
            eps_iso_sq,
        ));
    }

    let q_max = max_abs_u64(q_flat);
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_cols_opt = if q_cols_i32_opt.is_none() {
        Some(transpose_row_to_col_major(q_flat, d2, k))
    } else {
        None
    };
    let q_max_u128 = q_max as u128;
    let workers = resolve_effective_threads(n_threads, n_batch);
    if workers == 1 {
        return eval_per_facet_mahalanobis_chunk_i64(
            d2,
            m,
            k,
            q_flat,
            q_cols_opt.as_deref(),
            q_cols_i32_opt.as_deref(),
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            &facet_pre,
            z2_batch,
            out_tags,
        );
    }

    let chunk_rows = compute_aligned_chunk_rows(n_batch, workers);
    let q_cols_ref = q_cols_opt.as_deref();
    let q_cols_i32_ref = q_cols_i32_opt.as_deref();
    let facet_pre_ref = facet_pre.as_slice();

    std::thread::scope(|scope| {
        let mut z_iter = z2_batch.chunks(chunk_rows * d2);
        let mut t_iter = out_tags.chunks_mut(chunk_rows);

        let first_z = z_iter.next().unwrap_or(&[]);
        let first_t = t_iter.next().unwrap_or(&mut []);

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for (zc, tc) in z_iter.zip(t_iter) {
            handles.push(scope.spawn(move || {
                eval_per_facet_mahalanobis_chunk_i64(
                    d2,
                    m,
                    k,
                    q_flat,
                    q_cols_ref,
                    q_cols_i32_ref,
                    q_max_u128,
                    h_mat,
                    s_mah,
                    tau,
                    facet_pre_ref,
                    zc,
                    tc,
                )
            }));
        }

        let mut total_fast = eval_per_facet_mahalanobis_chunk_i64(
            d2,
            m,
            k,
            q_flat,
            q_cols_ref,
            q_cols_i32_ref,
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            facet_pre_ref,
            first_z,
            first_t,
        )?;
        for handle in handles {
            let cnt = handle.join().map_err(|_| FastCertError::InvalidArg)??;
            total_fast += cnt;
        }
        Ok(total_fast)
    })
}

/// Precomputed operator state for sub-10-us `.pcr` receipt verification (`platonic-verify`),
/// mathematically bit-identical to [`evaluate_dual_firewall_i128`].
pub struct PrecomputedDualOperator {
    d2: usize,
    r: usize,
    r_span: usize,
    k: usize,
    n_heads: usize,
    s: i64,
    s_mah: i128,
    s_span: i128,
    q_step: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    eps_null_sq: i128,
    eps_span_sq: i128,
    q_flat: Vec<i64>,
    q_cols_opt: Option<Vec<i64>>,
    q_cols_i32_opt: Option<Vec<i32>>,
    q_max_u128: u128,
    gram_bundle: Option<(i128, i128, Vec<i128>)>,
    w_flat: Vec<i64>,
    w_span: Vec<i64>,
    mu_span_heads: Vec<i128>,
    h_heads: Vec<i64>,
    g_heads: Vec<i64>,
    tau_heads: Vec<i128>,
    head_l1: Vec<i128>,
    head_pre: Vec<PrecomputedTwoTermRhs>,
    head_overflow: Vec<bool>,
}

impl PrecomputedDualOperator {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        d2: usize,
        r: usize,
        r_span: usize,
        k: usize,
        n_heads: usize,
        s: i64,
        s_mah: i128,
        s_span: i128,
        q_step: i128,
        eps_mah_sq: i128,
        eps_iso_sq: i128,
        eps_null_sq: i128,
        eps_span_sq: i128,
        q_flat: Vec<i64>,
        w_flat: Vec<i64>,
        w_span: Vec<i64>,
        mu_span_heads: Vec<i128>,
        h_heads: Vec<i64>,
        g_heads: Vec<i64>,
        tau_heads: Vec<i128>,
    ) -> Result<Self, FastCertError> {
        if d2 == 0 || k == 0 || n_heads == 0 {
            return Err(FastCertError::InvalidArg);
        }
        let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
        let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
        let expected_ws = r_span.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
        let expected_hk = n_heads.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
        let expected_gr = n_heads.checked_mul(r).ok_or(FastCertError::InvalidArg)?;
        if q_flat.len() != expected_q
            || w_flat.len() != expected_w
            || w_span.len() != expected_ws
            || mu_span_heads.len() != expected_hk
            || h_heads.len() != expected_hk
            || g_heads.len() != expected_gr
            || tau_heads.len() != n_heads
        {
            return Err(FastCertError::InvalidArg);
        }

        let q_max = max_abs_u64(&q_flat);
        let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
            Some(transpose_q_to_cols_i32(&q_flat, d2, k))
        } else {
            None
        };
        let q_cols_opt = if q_cols_i32_opt.is_none() {
            Some(transpose_row_to_col_major(&q_flat, d2, k))
        } else {
            None
        };
        let s_i128 = i128::from(s);
        let gram_bundle = s_i128
            .checked_mul(s_i128)
            .and_then(|s_sq| s_sq.checked_mul(s_sq).map(|s4| (s_sq, s4)))
            .and_then(|(s_sq, s4)| {
                precompute_gram_checked(&q_flat, q_cols_i32_opt.as_deref(), d2, k, q_max)
                    .map(|gr| (s_sq, s4, gr))
            });

        let mut head_l1 = Vec::with_capacity(n_heads);
        let mut head_pre = Vec::with_capacity(n_heads);
        let mut head_overflow = Vec::with_capacity(n_heads);
        for idx in 0..n_heads {
            let h_row = &h_heads[idx * k..(idx + 1) * k];
            let g_row = if r == 0 {
                &[][..]
            } else {
                &g_heads[idx * r..(idx + 1) * r]
            };
            let mut l1_acc: Option<i128> = Some(0);
            for &hj in h_row {
                l1_acc = l1_acc.and_then(|acc| i128::from(hj).checked_abs().and_then(|a| acc.checked_add(a)));
            }
            let ng = norm_sq_i64(g_row);
            let nrh = dual_decomp_residual_i128(s_mah, &w_flat, r, k, h_row, g_row)
                .and_then(|rh| norm_sq_i128_slice(&rh));
            match (l1_acc, ng, nrh) {
                (Some(l1), Ok(norm_g), Ok(norm_rh)) => {
                    head_l1.push(l1);
                    head_pre.push(PrecomputedTwoTermRhs::build(
                        norm_g, eps_mah_sq, norm_rh, eps_iso_sq,
                    ));
                    head_overflow.push(false);
                }
                _ => {
                    head_l1.push(0);
                    head_pre.push(PrecomputedTwoTermRhs::build(0, 0, 0, 0));
                    head_overflow.push(true);
                }
            }
        }

        Ok(Self {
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
            q_cols_opt,
            q_cols_i32_opt,
            q_max_u128: q_max as u128,
            gram_bundle,
            w_flat,
            w_span,
            mu_span_heads,
            h_heads,
            g_heads,
            tau_heads,
            head_l1,
            head_pre,
            head_overflow,
        })
    }

    pub fn d2(&self) -> usize {
        self.d2
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Evaluate exact `evaluateDualFirewall` on `z2` using head `head_idx`.
    pub fn evaluate_head(
        &self,
        head_idx: usize,
        z2: &[i64],
    ) -> Result<DualFirewallOutcome, FastCertError> {
        if head_idx >= self.n_heads || z2.len() != self.d2 {
            return Err(FastCertError::InvalidArg);
        }
        let mu_span = &self.mu_span_heads[head_idx * self.k..(head_idx + 1) * self.k];
        let h_row = &self.h_heads[head_idx * self.k..(head_idx + 1) * self.k];
        let g_row = if self.r == 0 {
            &[][..]
        } else {
            &self.g_heads[head_idx * self.r..(head_idx + 1) * self.r]
        };
        let tau = self.tau_heads[head_idx];

        if self.head_overflow[head_idx] {
            return evaluate_dual_firewall_i128(
                &self.q_flat,
                self.d2,
                &self.w_flat,
                self.r,
                &self.w_span,
                self.r_span,
                self.k,
                mu_span,
                h_row,
                g_row,
                self.s,
                self.s_mah,
                self.s_span,
                self.q_step,
                tau,
                self.eps_mah_sq,
                self.eps_iso_sq,
                self.eps_null_sq,
                self.eps_span_sq,
                z2,
            );
        }

        let d2_u128 = self.d2 as u128;
        let i64_max_u128 = i64::MAX as u128;
        let z_max_u128 = max_abs_u64(z2) as u128;
        let q_in = d2_u128
            .saturating_mul(self.q_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;
        let z_in = d2_u128
            .saturating_mul(z_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;

        let mut u2_buf = vec![0_i128; self.k];
        let null_sq_opt: Option<i128> = if q_in && z_in {
            if let Some((s_sq, s_fourth, ref gram)) = self.gram_bundle {
                let maybe_zn: Option<i128> = if let (Some(ref q_cols_i32), true) =
                    (&self.q_cols_i32_opt, z_max_u128 <= (i32::MAX as u128))
                {
                    let mut z_i32 = vec![0_i32; self.d2];
                    let _ = narrow_and_mask_i64_to_i32(z2, &mut z_i32);
                    let zn = i128::from(dot_i32_to_i64(&z_i32, &z_i32));
                    for j in 0..self.k {
                        let q_col = &q_cols_i32[j * self.d2..(j + 1) * self.d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_i32));
                    }
                    Some(zn)
                } else {
                    self.q_cols_opt.as_deref().map(|q_cols| {
                        project_and_norm_inbounds_i64(q_cols, self.d2, self.k, z2, &mut u2_buf)
                    })
                };
                maybe_zn.and_then(|zn| {
                    gram_null_residual_checked(s_sq, s_fourth, gram, self.k, zn, &u2_buf)
                })
            } else {
                None
            }
        } else {
            None
        };

        let null_sq = match null_sq_opt {
            Some(nsq) => nsq,
            None => {
                let (nsq, u2_exact) =
                    null_residual_sq_and_proj(self.s, &self.q_flat, self.d2, self.k, z2)?;
                u2_buf.copy_from_slice(&u2_exact);
                nsq
            }
        };

        if null_sq > self.eps_null_sq {
            return Ok(DualFirewallOutcome::RejectNullAnomaly);
        }

        let mut diff_buf = vec![0_i128; self.k];
        let span_sq = in_span_shift_sq_from_u2_into(
            &self.w_span,
            self.r_span,
            self.k,
            mu_span,
            self.s_span,
            &u2_buf,
            &mut diff_buf,
        )?;
        if span_sq > self.eps_span_sq {
            return Ok(DualFirewallOutcome::RejectInSpanShift);
        }

        if self.q_step <= 0 {
            return Ok(DualFirewallOutcome::AbstainMargin);
        }

        let mut code = Vec::with_capacity(self.k);
        let mut dot_hq: i128 = 0;
        for (&hj_raw, &u2_j) in h_row.iter().zip(u2_buf.iter()) {
            let cj = ediv_i128(u2_j, self.q_step)?;
            code.push(cj);
            let qc = self.q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
            let term = i128::from(hj_raw)
                .checked_mul(qc)
                .ok_or(FastCertError::Overflow)?;
            dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;
        }
        let slack = self
            .q_step
            .checked_mul(self.head_l1[head_idx])
            .ok_or(FastCertError::Overflow)?;
        let m_eff = dot_hq
            .checked_sub(slack)
            .ok_or(FastCertError::Overflow)?
            .checked_sub(tau)
            .ok_or(FastCertError::Overflow)?;
        if m_eff < 0 {
            return Ok(DualFirewallOutcome::AbstainMargin);
        }
        let m_bound = self
            .s_mah
            .checked_mul(m_eff)
            .ok_or(FastCertError::Overflow)?;
        if self.head_pre[head_idx].eval_m_bound(m_bound)? {
            Ok(DualFirewallOutcome::PassQuantized(code))
        } else {
            Ok(DualFirewallOutcome::AbstainMargin)
        }
    }

    /// Zero-allocation fast path for `platonic-verify stream` using caller-owned scratch buffers.
    ///
    /// Returns outcome tag (`0`: `PassQuantized` with `code_out[0..k]` populated,
    /// `1`: `AbstainMargin`, `2`: `RejectNullAnomaly`, `3`: `RejectInSpanShift`).
    #[inline]
    pub fn evaluate_head_into(
        &self,
        head_idx: usize,
        z2: &[i64],
        z_i32_scratch: &mut Vec<i32>,
        u2_scratch: &mut Vec<i128>,
        diff_scratch: &mut Vec<i128>,
        code_out: &mut Vec<i128>,
    ) -> Result<u8, FastCertError> {
        if head_idx >= self.n_heads || z2.len() != self.d2 {
            return Err(FastCertError::InvalidArg);
        }
        if self.head_overflow[head_idx] {
            return match self.evaluate_head(head_idx, z2)? {
                DualFirewallOutcome::PassQuantized(c) => {
                    code_out.clear();
                    code_out.extend_from_slice(&c);
                    Ok(0)
                }
                DualFirewallOutcome::AbstainMargin => Ok(1),
                DualFirewallOutcome::RejectNullAnomaly => Ok(2),
                DualFirewallOutcome::RejectInSpanShift => Ok(3),
            };
        }

        let mu_span = &self.mu_span_heads[head_idx * self.k..(head_idx + 1) * self.k];
        let h_row = &self.h_heads[head_idx * self.k..(head_idx + 1) * self.k];
        let tau = self.tau_heads[head_idx];

        let d2 = self.d2;
        let k = self.k;
        let d2_u128 = d2 as u128;
        let i64_max_u128 = i64::MAX as u128;
        if u2_scratch.len() != k {
            u2_scratch.resize(k, 0_i128);
        }

        let null_sq_opt: Option<i128> = if let Some((s_sq, s_fourth, ref gram)) = self.gram_bundle {
            if let Some(ref q_cols_i32) = self.q_cols_i32_opt {
                if z_i32_scratch.len() != d2 {
                    z_i32_scratch.resize(d2, 0_i32);
                }
                let or_mask = narrow_and_mask_i64_to_i32(z2, z_i32_scratch);
                let z_bound = (or_mask as u128) + 1;
                let inbounds = (or_mask <= (i32::MAX as u64))
                    && d2_u128
                        .saturating_mul(self.q_max_u128)
                        .saturating_mul(z_bound)
                        <= i64_max_u128
                    && d2_u128.saturating_mul(z_bound).saturating_mul(z_bound) <= i64_max_u128;
                if inbounds {
                    let z_sl = &z_i32_scratch[..d2];
                    let zn = i128::from(dot_i32_to_i64(z_sl, z_sl));
                    let mut j = 0usize;
                    while j + 4 <= k {
                        let c0 = &q_cols_i32[j * d2..(j + 1) * d2];
                        let c1 = &q_cols_i32[(j + 1) * d2..(j + 2) * d2];
                        let c2 = &q_cols_i32[(j + 2) * d2..(j + 3) * d2];
                        let c3 = &q_cols_i32[(j + 3) * d2..(j + 4) * d2];
                        let dots = dot_cols4_i32_to_i64(c0, c1, c2, c3, z_sl);
                        u2_scratch[j] = i128::from(dots[0]);
                        u2_scratch[j + 1] = i128::from(dots[1]);
                        u2_scratch[j + 2] = i128::from(dots[2]);
                        u2_scratch[j + 3] = i128::from(dots[3]);
                        j += 4;
                    }
                    while j < k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_scratch[j] = i128::from(dot_i32_to_i64(q_col, z_sl));
                        j += 1;
                    }
                    gram_null_residual_checked(s_sq, s_fourth, gram, k, zn, u2_scratch)
                } else {
                    let z_max_u128 = max_abs_u64(z2) as u128;
                    let q_in = d2_u128
                        .saturating_mul(self.q_max_u128)
                        .saturating_mul(z_max_u128)
                        <= i64_max_u128;
                    let z_in = d2_u128
                        .saturating_mul(z_max_u128)
                        .saturating_mul(z_max_u128)
                        <= i64_max_u128;
                    if q_in && z_in {
                        self.q_cols_opt
                            .as_deref()
                            .map(|q_cols| {
                                project_and_norm_inbounds_i64(q_cols, d2, k, z2, u2_scratch)
                            })
                            .and_then(|zn| {
                                gram_null_residual_checked(s_sq, s_fourth, gram, k, zn, u2_scratch)
                            })
                    } else {
                        None
                    }
                }
            } else {
                let z_max_u128 = max_abs_u64(z2) as u128;
                let q_in = d2_u128
                    .saturating_mul(self.q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let z_in = d2_u128
                    .saturating_mul(z_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                if q_in && z_in {
                    self.q_cols_opt
                        .as_deref()
                        .map(|q_cols| project_and_norm_inbounds_i64(q_cols, d2, k, z2, u2_scratch))
                        .and_then(|zn| {
                            gram_null_residual_checked(s_sq, s_fourth, gram, k, zn, u2_scratch)
                        })
                } else {
                    None
                }
            }
        } else {
            None
        };

        let null_sq = match null_sq_opt {
            Some(nsq) => nsq,
            None => {
                let (nsq, u2_exact) =
                    null_residual_sq_and_proj(self.s, &self.q_flat, d2, k, z2)?;
                u2_scratch.copy_from_slice(&u2_exact);
                nsq
            }
        };

        if null_sq > self.eps_null_sq {
            return Ok(2);
        }

        if diff_scratch.len() != k {
            diff_scratch.resize(k, 0_i128);
        }
        let span_sq = in_span_shift_sq_from_u2_into(
            &self.w_span,
            self.r_span,
            k,
            mu_span,
            self.s_span,
            u2_scratch,
            diff_scratch,
        )?;
        if span_sq > self.eps_span_sq {
            return Ok(3);
        }

        if self.q_step <= 0 {
            return Ok(1);
        }

        code_out.clear();
        code_out.reserve(k);
        let mut dot_hq: i128 = 0;
        for (&hj_raw, &u2_j) in h_row.iter().zip(u2_scratch.iter()) {
            let cj = ediv_i128(u2_j, self.q_step)?;
            code_out.push(cj);
            let qc = self.q_step.checked_mul(cj).ok_or(FastCertError::Overflow)?;
            let term = i128::from(hj_raw)
                .checked_mul(qc)
                .ok_or(FastCertError::Overflow)?;
            dot_hq = dot_hq.checked_add(term).ok_or(FastCertError::Overflow)?;
        }
        let slack = self
            .q_step
            .checked_mul(self.head_l1[head_idx])
            .ok_or(FastCertError::Overflow)?;
        let m_eff = dot_hq
            .checked_sub(slack)
            .ok_or(FastCertError::Overflow)?
            .checked_sub(tau)
            .ok_or(FastCertError::Overflow)?;
        if m_eff < 0 {
            return Ok(1);
        }
        let m_bound = self
            .s_mah
            .checked_mul(m_eff)
            .ok_or(FastCertError::Overflow)?;
        if self.head_pre[head_idx].eval_m_bound(m_bound)? {
            Ok(0)
        } else {
            Ok(1)
        }
    }
}

// ---------------------------------------------------------------------------
// v0.5: Distribution-Free Integer Online Conformal (`ACI`) & Active-Support
//       `m = 256` Sparse SAE Cone Evaluators (`std::thread::scope` Multi-Core)
// ---------------------------------------------------------------------------

/// Exact integer miscoverage indicator `1` iff `theta < score` else `0`
/// matching `Platonic.OnlineConformal.errInd`.
#[inline]
pub fn err_ind_i128(theta: i128, score: i128) -> i128 {
    if theta < score {
        1
    } else {
        0
    }
}

/// Exact integer Adaptive Conformal Inference step
/// `theta + gamma * (q_alpha * err_ind(theta, score) - p_alpha)`
/// matching `Platonic.OnlineConformal.aciStep`.
#[inline]
pub fn aci_step_i128(
    gamma: i128,
    p_alpha: i128,
    q_alpha: i128,
    theta: i128,
    score: i128,
) -> Result<i128, FastCertError> {
    let qe = if theta < score { q_alpha } else { 0_i128 };
    let diff = qe.checked_sub(p_alpha).ok_or(FastCertError::Overflow)?;
    let delta = gamma.checked_mul(diff).ok_or(FastCertError::Overflow)?;
    theta.checked_add(delta).ok_or(FastCertError::Overflow)
}

/// Clamped integer ACI step `min(theta_max, max(theta_min, aci_step(...)))`
/// matching `Platonic.OnlineConformal.aciStepClamped`.
#[inline]
pub fn aci_step_clamped_i128(
    theta_min: i128,
    theta_max: i128,
    gamma: i128,
    p_alpha: i128,
    q_alpha: i128,
    theta: i128,
    score: i128,
) -> Result<i128, FastCertError> {
    if theta_min > theta_max {
        return Err(FastCertError::InvalidArg);
    }
    let raw = aci_step_i128(gamma, p_alpha, q_alpha, theta, score)?;
    Ok(raw.max(theta_min).min(theta_max))
}

/// Sequential integer ACI stream evaluator over `scores: &[i64]`, writing post-step thresholds
/// to `out_thresholds_post` and returning `(final_theta, error_count)`.
#[allow(clippy::too_many_arguments)]
pub fn aci_run_stream_i64(
    theta0: i128,
    use_clamp: bool,
    theta_min: i128,
    theta_max: i128,
    gamma: i128,
    p_alpha: i128,
    q_alpha: i128,
    scores: &[i64],
    out_thresholds_post: &mut [i64],
) -> Result<(i128, usize), FastCertError> {
    if gamma <= 0 || p_alpha <= 0 || p_alpha >= q_alpha {
        return Err(FastCertError::InvalidArg);
    }
    if use_clamp && theta_min > theta_max {
        return Err(FastCertError::InvalidArg);
    }
    if out_thresholds_post.len() != scores.len() {
        return Err(FastCertError::InvalidArg);
    }

    let mut cur_theta = theta0;
    let mut err_count = 0usize;
    for (&sc_raw, dst_post) in scores.iter().zip(out_thresholds_post.iter_mut()) {
        let sc = i128::from(sc_raw);
        if cur_theta < sc {
            err_count += 1;
        }
        cur_theta = if use_clamp {
            aci_step_clamped_i128(theta_min, theta_max, gamma, p_alpha, q_alpha, cur_theta, sc)?
        } else {
            aci_step_i128(gamma, p_alpha, q_alpha, cur_theta, sc)?
        };
        *dst_post = i64::try_from(cur_theta).map_err(|_| FastCertError::Overflow)?;
    }
    Ok((cur_theta, err_count))
}

/// Active-support sparse wide-cone Mahalanobis certificate matching
/// `Platonic.SparseCone.sparseActiveConeCert`.
///
/// For each facet `j in 0..m`:
/// - `active_mask[j] == 1` (`true`): certifies `tau[j] <= <H[j], P^T z1>` via `margin = <H[j], u2> - tau[j]`
///   and `eps_active_mah_sq[j]`.
/// - `active_mask[j] == 0` (`false`): certifies dead-feature ReLU suppression `<H[j], P^T z1> <= tau[j]`
///   via `deficit = tau[j] - <H[j], u2>` and `eps_dead_mah_sq[j]`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_active_cone_cert_i128(
    active_mask: &[u8],
    q_mat: &[i64],
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    w_facets_flat: &[i64],
    h_mat: &[i64],
    g_facets_flat: &[i64],
    s_mah: i128,
    tau: &[i128],
    eps_active_mah_sq: &[i128],
    eps_dead_mah_sq: &[i128],
    eps_iso_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let rk = r_f.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = m.checked_mul(rk).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r_f).ok_or(FastCertError::InvalidArg)?;
    if active_mask.len() != m
        || q_mat.len() != expected_q
        || w_facets_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_facets_flat.len() != expected_g
        || tau.len() != m
        || eps_active_mah_sq.len() != m
        || eps_dead_mah_sq.len() != m
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }
    for &flag in active_mask {
        if flag > 1 {
            return Err(FastCertError::InvalidArg);
        }
    }
    if s_mah <= 0 {
        return Ok(false);
    }
    if m == 0 {
        return Ok(true);
    }

    let u2 = mat_t_vec_i128(q_mat, d2, k, z2)?;
    for f_idx in 0..m {
        let w_j = if rk == 0 {
            &[][..]
        } else {
            &w_facets_flat[f_idx * rk..(f_idx + 1) * rk]
        };
        let h_j = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_j = if r_f == 0 {
            &[][..]
        } else {
            &g_facets_flat[f_idx * r_f..(f_idx + 1) * r_f]
        };
        let r_hj = dual_decomp_residual_i128(s_mah, w_j, r_f, k, h_j, g_j)?;
        let norm_sq_gj = norm_sq_i64(g_j)?;
        let norm_sq_rhj = norm_sq_i128_slice(&r_hj)?;

        let dot_hu = dot_i64_i128(h_j, &u2)?;
        let is_active = active_mask[f_idx] != 0;
        let margin_signed = if is_active {
            dot_hu.checked_sub(tau[f_idx]).ok_or(FastCertError::Overflow)?
        } else {
            tau[f_idx].checked_sub(dot_hu).ok_or(FastCertError::Overflow)?
        };
        if margin_signed < 0 {
            return Ok(false);
        }
        let eps_j = if is_active {
            eps_active_mah_sq[f_idx]
        } else {
            eps_dead_mah_sq[f_idx]
        };
        let m_bound = s_mah
            .checked_mul(margin_signed)
            .ok_or(FastCertError::Overflow)?;
        let pre = PrecomputedTwoTermRhs::build(norm_sq_gj, eps_j, norm_sq_rhj, eps_iso_sq);
        if !pre.eval_m_bound(m_bound)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_facets_precomputed_with_u2(
    u2: &[i128],
    active_mask: &[u8],
    m: usize,
    k: usize,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
) -> Result<bool, FastCertError> {
    for f_idx in 0..m {
        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
        let dot_hu = dot_i64_i128(h_row, u2)?;
        let margin_signed = if active_mask[f_idx] != 0 {
            dot_hu.checked_sub(tau[f_idx]).ok_or(FastCertError::Overflow)?
        } else {
            tau[f_idx].checked_sub(dot_hu).ok_or(FastCertError::Overflow)?
        };
        if margin_signed < 0 {
            return Ok(false);
        }
        let m_bound = s_mah
            .checked_mul(margin_signed)
            .ok_or(FastCertError::Overflow)?;
        if !facet_pre[f_idx].eval_m_bound(m_bound)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn eval_sparse_active_cone_chunk_i64(
    active_mask: &[u8],
    d2: usize,
    m: usize,
    k: usize,
    q_flat: &[i64],
    q_cols_opt: Option<&[i64]>,
    q_cols_i32_opt: Option<&[i32]>,
    q_max_u128: u128,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
    z2_chunk: &[i64],
    out_tags_chunk: &mut [i32],
) -> Result<usize, FastCertError> {
    let chunk_n = out_tags_chunk.len();
    if chunk_n == 0 {
        return Ok(0);
    }
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let mut b_base = 0usize;

    if let Some(q_cols_i32) = q_cols_i32_opt {
        while b_base + 4 <= chunk_n {
            let z_slice = &z2_chunk[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = narrow_and_mask_i64_to_i32(z0, &mut z_tile_i32[0])
                | narrow_and_mask_i64_to_i32(z1, &mut z_tile_i32[1])
                | narrow_and_mask_i64_to_i32(z2, &mut z_tile_i32[2])
                | narrow_and_mask_i64_to_i32(z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128;

            if tile_inbounds {
                project_tile4_i32_cols(q_cols_i32, d2, k, &z_tile_i32, &mut u2_tile);
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    match eval_sparse_facets_precomputed_with_u2(
                        &u2_tile[lane],
                        active_mask,
                        m,
                        k,
                        h_mat,
                        s_mah,
                        tau,
                        facet_pre,
                    ) {
                        Ok(ok_flag) => {
                            out_tags_chunk[row_idx] =
                                if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
                let z_max_u128 = max_abs_u64(z_row) as u128;
                let q_in = d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_max_u128)
                    <= i64_max_u128;
                let u2_res: Result<(), FastCertError> = if q_in && z_max_u128 <= i32_max_u128 {
                    let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Ok(())
                } else if let (true, Some(q_cols)) = (q_in, q_cols_opt) {
                    project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
                    Ok(())
                } else {
                    match mat_t_vec_i128(q_flat, d2, k, z_row) {
                        Ok(v) => {
                            u2_buf.copy_from_slice(&v);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                let row_res = u2_res.and_then(|()| {
                    eval_sparse_facets_precomputed_with_u2(
                        &u2_buf,
                        active_mask,
                        m,
                        k,
                        h_mat,
                        s_mah,
                        tau,
                        facet_pre,
                    )
                });
                match row_res {
                    Ok(ok_flag) => {
                        out_tags_chunk[row_idx] =
                            if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    for row_idx in b_base..chunk_n {
        let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
        let z_max_u128 = max_abs_u64(z_row) as u128;
        let q_in = d2_u128
            .saturating_mul(q_max_u128)
            .saturating_mul(z_max_u128)
            <= i64_max_u128;
        let u2_res: Result<(), FastCertError> = if let (true, Some(q_cols_i32), true) =
            (q_in, q_cols_i32_opt, z_max_u128 <= i32_max_u128)
        {
            let _ = narrow_and_mask_i64_to_i32(z_row, &mut z_tile_i32[0]);
            for j in 0..k {
                let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
            }
            Ok(())
        } else if let (true, Some(q_cols)) = (q_in, q_cols_opt) {
            project_only_inbounds_i64(q_cols, d2, k, z_row, &mut u2_buf);
            Ok(())
        } else {
            match mat_t_vec_i128(q_flat, d2, k, z_row) {
                Ok(v) => {
                    u2_buf.copy_from_slice(&v);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        let row_res = u2_res.and_then(|()| {
            eval_sparse_facets_precomputed_with_u2(
                &u2_buf,
                active_mask,
                m,
                k,
                h_mat,
                s_mah,
                tau,
                facet_pre,
            )
        });
        match row_res {
            Ok(ok_flag) => {
                out_tags_chunk[row_idx] = if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                fast_count += 1;
            }
            Err(FastCertError::Overflow) => {
                out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(fast_count)
}

/// Multi-threaded `std::thread::scope` batch evaluator for `sparseActiveConeCert` (`m = 256`).
#[allow(clippy::too_many_arguments)]
pub fn batch_sparse_active_cone_mt_i64(
    active_mask: &[u8],
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_flat: &[i64],
    w_facets_flat: &[i64],
    h_mat: &[i64],
    g_facets_flat: &[i64],
    s_mah: i128,
    tau: &[i128],
    eps_active_mah_sq: &[i128],
    eps_dead_mah_sq: &[i128],
    eps_iso_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
) -> Result<usize, FastCertError> {
    if d2 == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let rk = r_f.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = m.checked_mul(rk).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r_f).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    if active_mask.len() != m
        || q_flat.len() != expected_q
        || w_facets_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_facets_flat.len() != expected_g
        || tau.len() != m
        || eps_active_mah_sq.len() != m
        || eps_dead_mah_sq.len() != m
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
    {
        return Err(FastCertError::InvalidArg);
    }
    for &flag in active_mask {
        if flag > 1 {
            return Err(FastCertError::InvalidArg);
        }
    }
    if n_batch == 0 {
        return Ok(0);
    }
    if s_mah <= 0 {
        out_tags.fill(BATCH_CERT_FALSE);
        return Ok(n_batch);
    }
    if m == 0 {
        out_tags.fill(BATCH_CERT_TRUE);
        return Ok(n_batch);
    }

    let mut facet_pre: Vec<PrecomputedTwoTermRhs> = Vec::with_capacity(m);
    for f_idx in 0..m {
        let w_j = if rk == 0 {
            &[][..]
        } else {
            &w_facets_flat[f_idx * rk..(f_idx + 1) * rk]
        };
        let h_j = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_j = if r_f == 0 {
            &[][..]
        } else {
            &g_facets_flat[f_idx * r_f..(f_idx + 1) * r_f]
        };
        let norm_g = match norm_sq_i64(g_j) {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        let norm_rh = match dual_decomp_residual_i128(s_mah, w_j, r_f, k, h_j, g_j)
            .and_then(|rh| norm_sq_i128_slice(&rh))
        {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        let eps_j = if active_mask[f_idx] != 0 {
            eps_active_mah_sq[f_idx]
        } else {
            eps_dead_mah_sq[f_idx]
        };
        facet_pre.push(PrecomputedTwoTermRhs::build(
            norm_g, norm_j_eps_check(eps_j), norm_rh, eps_iso_sq,
        ));
    }

    let q_max = max_abs_u64(q_flat);
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_cols_opt = if q_cols_i32_opt.is_none() {
        Some(transpose_row_to_col_major(q_flat, d2, k))
    } else {
        None
    };
    let q_max_u128 = q_max as u128;
    let workers = resolve_effective_threads(n_threads, n_batch);
    if workers == 1 {
        return eval_sparse_active_cone_chunk_i64(
            active_mask,
            d2,
            m,
            k,
            q_flat,
            q_cols_opt.as_deref(),
            q_cols_i32_opt.as_deref(),
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            &facet_pre,
            z2_batch,
            out_tags,
        );
    }

    let chunk_rows = compute_aligned_chunk_rows(n_batch, workers);
    let q_cols_ref = q_cols_opt.as_deref();
    let q_cols_i32_ref = q_cols_i32_opt.as_deref();
    let facet_pre_ref = facet_pre.as_slice();

    std::thread::scope(|scope| {
        let mut z_iter = z2_batch.chunks(chunk_rows * d2);
        let mut t_iter = out_tags.chunks_mut(chunk_rows);

        let first_z = z_iter.next().unwrap_or(&[]);
        let first_t = t_iter.next().unwrap_or(&mut []);

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for (zc, tc) in z_iter.zip(t_iter) {
            handles.push(scope.spawn(move || {
                eval_sparse_active_cone_chunk_i64(
                    active_mask,
                    d2,
                    m,
                    k,
                    q_flat,
                    q_cols_ref,
                    q_cols_i32_ref,
                    q_max_u128,
                    h_mat,
                    s_mah,
                    tau,
                    facet_pre_ref,
                    zc,
                    tc,
                )
            }));
        }

        let mut total_fast = eval_sparse_active_cone_chunk_i64(
            active_mask,
            d2,
            m,
            k,
            q_flat,
            q_cols_ref,
            q_cols_i32_ref,
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            facet_pre_ref,
            first_z,
            first_t,
        )?;
        for handle in handles {
            let cnt = handle.join().map_err(|_| FastCertError::InvalidArg)??;
            total_fast += cnt;
        }
        Ok(total_fast)
    })
}

#[inline]
fn norm_j_eps_check(eps_j: i128) -> i128 {
    eps_j
}

// ---------------------------------------------------------------------------
// 9. v0.6 Frontier `8192`-D Outlier-Gated Mahalanobis, MoE Router/Taylor, & Hub Kernels
// ---------------------------------------------------------------------------

/// Exact mathematical integer coordinate clamp `min(bound, max(-bound, x))` over `ℤ`
/// (`Platonic.OutlierMoE.clipCoord`), overflow-free even when `bound == i64::MIN`.
#[inline(always)]
pub fn clip_coord_i64(bound: i64, x: i64) -> i64 {
    if bound < 0 {
        bound
    } else {
        bound.min((-bound).max(x))
    }
}

/// Exact `i128` coordinate clamp `min(bound, max(-bound, x))` over `ℤ`,
/// overflow-free even when `bound == i128::MIN`.
#[inline(always)]
pub fn clip_coord_i128(bound: i128, x: i128) -> i128 {
    if bound < 0 {
        bound
    } else {
        bound.min((-bound).max(x))
    }
}

/// Coordinatewise massive-activation outlier clipping (`Platonic.OutlierMoE.clipVecOutliers`).
#[inline]
pub fn clip_vec_outliers_i64(
    clip_bounds: &[i64],
    z: &[i64],
    out: &mut [i64],
) -> Result<(), FastCertError> {
    if clip_bounds.len() != z.len() || out.len() != z.len() {
        return Err(FastCertError::InvalidArg);
    }
    for ((&b, &x), dst) in clip_bounds.iter().zip(z.iter()).zip(out.iter_mut()) {
        *dst = clip_coord_i64(b, x);
    }
    Ok(())
}

/// Strict `a < b` lexicographic comparison on big-endian 256-bit unsigned limbs `[u64; 4]`.
#[inline]
pub fn u256_lt(a: [u64; 4], b: [u64; 4]) -> bool {
    let mut i = 0;
    while i < 4 {
        if a[i] < b[i] {
            return true;
        }
        if a[i] > b[i] {
            return false;
        }
        i += 1;
    }
    false
}

/// Order of two MoE router logits (`Platonic.OutlierMoE.moeRouterMarginCert`). It fixes the whole
/// top-`k` set only if `router_lip_sq` covers every pair of a selected and an unselected expert:
/// `0 <= router_lip_sq && 0 <= step_norm_sq && 0 < gap && router_lip_sq * step_norm_sq < gap^2`.
#[inline]
pub fn moe_router_margin_cert_i128(
    logit_k: i128,
    logit_k_plus_1: i128,
    router_lip_sq: i128,
    step_norm_sq: i128,
) -> Result<bool, FastCertError> {
    if router_lip_sq < 0 || step_norm_sq < 0 {
        return Ok(false);
    }
    let gap = logit_k
        .checked_sub(logit_k_plus_1)
        .ok_or(FastCertError::Overflow)?;
    if gap <= 0 {
        return Ok(false);
    }
    let lhs = u128_mul_u256(router_lip_sq as u128, step_norm_sq as u128);
    let rhs = u128_mul_u256(gap as u128, gap as u128);
    Ok(u256_lt(lhs, rhs))
}

/// Piecewise smooth MoE Taylor target margin certificate (`Platonic.OutlierMoE.moePiecewiseTaylorCert`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn moe_piecewise_taylor_cert_i128(
    logit_k: i128,
    logit_k_plus_1: i128,
    router_lip_sq: i128,
    step_norm_sq: i128,
    margin: i128,
    target_gain: i128,
    s_lin: i128,
    eps_rem_sq: i128,
    norm_u_sq: i128,
) -> Result<bool, FastCertError> {
    if !moe_router_margin_cert_i128(logit_k, logit_k_plus_1, router_lip_sq, step_norm_sq)? {
        return Ok(false);
    }
    if s_lin <= 0 || eps_rem_sq < 0 || norm_u_sq < 0 {
        return Ok(false);
    }
    let sum_m = margin
        .checked_add(target_gain)
        .ok_or(FastCertError::Overflow)?;
    let m_scaled = s_lin.checked_mul(sum_m).ok_or(FastCertError::Overflow)?;
    if m_scaled < 0 {
        return Ok(false);
    }
    margin_dominates_u256(norm_u_sq, eps_rem_sq, m_scaled)
}

/// Hub-to-spoke Mahalanobis transport certificate (`Platonic.HubSwitchboard.hubSpokeTransportCert`),
/// enforcing `s_mah > 0`, `eps_mah_sq >= 0`, and `eps_combined_iso_sq >= 0`.
#[allow(clippy::too_many_arguments)]
pub fn hub_spoke_transport_cert_i128(
    q_dst: &[i64],
    d_dst: usize,
    w_mat: &[i64],
    r: usize,
    k_hub: usize,
    h: &[i64],
    g: &[i64],
    s_mah: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_combined_iso_sq: i128,
    z_dst: &[i64],
) -> Result<bool, FastCertError> {
    if d_dst == 0 || r == 0 || k_hub == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d_dst.checked_mul(k_hub).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k_hub).ok_or(FastCertError::InvalidArg)?;
    if q_dst.len() != expected_q
        || w_mat.len() != expected_w
        || h.len() != k_hub
        || g.len() != r
        || z_dst.len() != d_dst
    {
        return Err(FastCertError::InvalidArg);
    }
    if s_mah <= 0 || eps_mah_sq < 0 || eps_combined_iso_sq < 0 {
        return Ok(false);
    }
    mahalanobis_halfspace_cert_i128(
        q_dst,
        d_dst,
        w_mat,
        r,
        k_hub,
        h,
        g,
        s_mah,
        tau,
        eps_mah_sq,
        eps_combined_iso_sq,
        z_dst,
    )
}

#[inline]
fn mat_t_clipped_vec_i128(
    clip_bounds: &[i64],
    mat: &[i64],
    rows: usize,
    cols: usize,
    vec: &[i64],
) -> Result<Vec<i128>, FastCertError> {
    let mut out = vec![0_i128; cols];
    for i in 0..rows {
        let vi = i128::from(clip_coord_i64(clip_bounds[i], vec[i]));
        if vi == 0 {
            continue;
        }
        let row = &mat[i * cols..(i + 1) * cols];
        for j in 0..cols {
            let prod = i128::from(row[j])
                .checked_mul(vi)
                .ok_or(FastCertError::Overflow)?;
            out[j] = out[j].checked_add(prod).ok_or(FastCertError::Overflow)?;
        }
    }
    Ok(out)
}

/// Outlier-gated Mahalanobis halfspace safety certificate (`Platonic.OutlierMoE.outlierGatedMahalanobisCert`).
///
/// Applies coordinatewise clipping `z2_clip[i] = clip_coord_i64(clip_bounds[i], z2[i])` prior to
/// Stiefel projection `u2 = Q^T z2_clip`, matching `frontier_hub_cert.outlier_gated_mahalanobis_cert`
/// bit-for-bit including `s_mah <= 0`, `eps < 0`, and `clip_bounds[i] < 0` fail-closed guards.
#[allow(clippy::too_many_arguments)]
pub fn outlier_gated_mahalanobis_cert_i128(
    clip_bounds: &[i64],
    q_mat: &[i64],
    d2: usize,
    w_mat: &[i64],
    r: usize,
    k: usize,
    h: &[i64],
    g: &[i64],
    s_mah: i128,
    tau: i128,
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    z2: &[i64],
) -> Result<bool, FastCertError> {
    if d2 == 0 || r == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    if clip_bounds.len() != d2
        || q_mat.len() != expected_q
        || w_mat.len() != expected_w
        || h.len() != k
        || g.len() != r
        || z2.len() != d2
    {
        return Err(FastCertError::InvalidArg);
    }
    if s_mah <= 0 || eps_mah_sq < 0 || eps_iso_sq < 0 {
        return Ok(false);
    }
    if clip_bounds.iter().any(|&b| b < 0) {
        return Ok(false);
    }

    let u2 = mat_t_clipped_vec_i128(clip_bounds, q_mat, d2, k, z2)?;
    let dot_hu = dot_i64_i128(h, &u2)?;
    let m2 = dot_hu.checked_sub(tau).ok_or(FastCertError::Overflow)?;
    if m2 < 0 {
        return Ok(false);
    }
    let m_bound = s_mah.checked_mul(m2).ok_or(FastCertError::Overflow)?;
    let r_h = dual_decomp_residual_i128(s_mah, w_mat, r, k, h, g)?;
    let norm_sq_g = norm_sq_i64(g)?;
    let norm_sq_rh = norm_sq_i128_slice(&r_h)?;
    PrecomputedTwoTermRhs::build(norm_sq_g, eps_mah_sq, norm_sq_rh, eps_iso_sq)
        .eval_m_bound(m_bound)
}

#[inline(always)]
fn clip_and_narrow_i64_to_i32(clip_bounds: &[i64], src: &[i64], dst: &mut [i32]) -> u64 {
    debug_assert_eq!(clip_bounds.len(), src.len());
    debug_assert_eq!(src.len(), dst.len());
    let mut or_mask: u64 = 0;
    for ((&b, &x), d) in clip_bounds.iter().zip(src.iter()).zip(dst.iter_mut()) {
        let c = clip_coord_i64(b, x);
        or_mask |= (c ^ (c >> 63)) as u64;
        *d = c as i32;
    }
    or_mask
}

#[inline]
fn eval_outlier_mahalanobis_facets_with_u2(
    u2: &[i128],
    m: usize,
    k: usize,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
) -> Result<bool, FastCertError> {
    for f_idx in 0..m {
        let h_row = &h_mat[f_idx * k..(f_idx + 1) * k];
        let dot_hu = dot_i64_i128(h_row, u2)?;
        let m2 = dot_hu
            .checked_sub(tau[f_idx])
            .ok_or(FastCertError::Overflow)?;
        if m2 < 0 {
            return Ok(false);
        }
        let m_bound = s_mah.checked_mul(m2).ok_or(FastCertError::Overflow)?;
        if !facet_pre[f_idx].eval_m_bound(m_bound)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn eval_outlier_gated_mahalanobis_chunk_i64(
    clip_bounds: &[i64],
    d2: usize,
    m: usize,
    k: usize,
    q_flat: &[i64],
    q_cols_i32_opt: Option<&[i32]>,
    q_max_u128: u128,
    h_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    facet_pre: &[PrecomputedTwoTermRhs],
    z2_chunk: &[i64],
    out_tags_chunk: &mut [i32],
) -> Result<usize, FastCertError> {
    let chunk_n = out_tags_chunk.len();
    if chunk_n == 0 {
        return Ok(0);
    }
    let d2_u128 = d2 as u128;
    let i32_max_u128 = i32::MAX as u128;
    let i64_max_u128 = i64::MAX as u128;
    let mut u2_tile = [
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
        vec![0_i128; k],
    ];
    let mut z_tile_i32 = [
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
        vec![0_i32; d2],
    ];
    let mut u2_buf = vec![0_i128; k];
    let mut fast_count = 0usize;
    let mut b_base = 0usize;

    if let Some(q_cols_i32) = q_cols_i32_opt {
        while b_base + 4 <= chunk_n {
            let z_slice = &z2_chunk[b_base * d2..(b_base + 4) * d2];
            let (z01, z23) = z_slice.split_at(2 * d2);
            let (z0, z1) = z01.split_at(d2);
            let (z2, z3) = z23.split_at(d2);

            let or_mask = clip_and_narrow_i64_to_i32(clip_bounds, z0, &mut z_tile_i32[0])
                | clip_and_narrow_i64_to_i32(clip_bounds, z1, &mut z_tile_i32[1])
                | clip_and_narrow_i64_to_i32(clip_bounds, z2, &mut z_tile_i32[2])
                | clip_and_narrow_i64_to_i32(clip_bounds, z3, &mut z_tile_i32[3]);
            let z_bound = (or_mask as u128) + 1;
            let tile_inbounds = z_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(z_bound)
                    <= i64_max_u128;

            if tile_inbounds {
                project_tile4_i32_cols(q_cols_i32, d2, k, &z_tile_i32, &mut u2_tile);
                for lane in 0..4 {
                    let row_idx = b_base + lane;
                    match eval_outlier_mahalanobis_facets_with_u2(
                        &u2_tile[lane],
                        m,
                        k,
                        h_mat,
                        s_mah,
                        tau,
                        facet_pre,
                    ) {
                        Ok(ok_flag) => {
                            out_tags_chunk[row_idx] =
                                if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                            fast_count += 1;
                        }
                        Err(FastCertError::Overflow) => {
                            out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                        }
                        Err(e) => return Err(e),
                    }
                }
                b_base += 4;
                continue;
            }

            for row_idx in b_base..(b_base + 4) {
                let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
                let or_r = clip_and_narrow_i64_to_i32(clip_bounds, z_row, &mut z_tile_i32[0]);
                let zr_bound = (or_r as u128) + 1;
                let row_in = zr_bound <= i32_max_u128
                    && d2_u128
                        .saturating_mul(q_max_u128)
                        .saturating_mul(zr_bound)
                        <= i64_max_u128;
                let u2_res: Result<(), FastCertError> = if row_in {
                    for j in 0..k {
                        let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                        u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                    }
                    Ok(())
                } else {
                    match mat_t_clipped_vec_i128(clip_bounds, q_flat, d2, k, z_row) {
                        Ok(v) => {
                            u2_buf.copy_from_slice(&v);
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                };
                let row_res = u2_res.and_then(|()| {
                    eval_outlier_mahalanobis_facets_with_u2(
                        &u2_buf, m, k, h_mat, s_mah, tau, facet_pre,
                    )
                });
                match row_res {
                    Ok(ok_flag) => {
                        out_tags_chunk[row_idx] =
                            if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                        fast_count += 1;
                    }
                    Err(FastCertError::Overflow) => {
                        out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
                    }
                    Err(e) => return Err(e),
                }
            }
            b_base += 4;
        }
    }

    for row_idx in b_base..chunk_n {
        let z_row = &z2_chunk[row_idx * d2..(row_idx + 1) * d2];
        let u2_res: Result<(), FastCertError> = if let Some(q_cols_i32) = q_cols_i32_opt {
            let or_r = clip_and_narrow_i64_to_i32(clip_bounds, z_row, &mut z_tile_i32[0]);
            let zr_bound = (or_r as u128) + 1;
            let row_in = zr_bound <= i32_max_u128
                && d2_u128
                    .saturating_mul(q_max_u128)
                    .saturating_mul(zr_bound)
                    <= i64_max_u128;
            if row_in {
                for j in 0..k {
                    let q_col = &q_cols_i32[j * d2..(j + 1) * d2];
                    u2_buf[j] = i128::from(dot_i32_to_i64(q_col, &z_tile_i32[0]));
                }
                Ok(())
            } else {
                match mat_t_clipped_vec_i128(clip_bounds, q_flat, d2, k, z_row) {
                    Ok(v) => {
                        u2_buf.copy_from_slice(&v);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
        } else {
            match mat_t_clipped_vec_i128(clip_bounds, q_flat, d2, k, z_row) {
                Ok(v) => {
                    u2_buf.copy_from_slice(&v);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        };
        let row_res = u2_res.and_then(|()| {
            eval_outlier_mahalanobis_facets_with_u2(&u2_buf, m, k, h_mat, s_mah, tau, facet_pre)
        });
        match row_res {
            Ok(ok_flag) => {
                out_tags_chunk[row_idx] = if ok_flag { BATCH_CERT_TRUE } else { BATCH_CERT_FALSE };
                fast_count += 1;
            }
            Err(FastCertError::Overflow) => {
                out_tags_chunk[row_idx] = ROW_STATUS_OVERFLOW;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(fast_count)
}

/// Multi-threaded `std::thread::scope` batch evaluator for `outlierGatedMahalanobisCert`
/// across `n_batch` ambient `d2`-D vectors (`d2 = 8192` frontier models) and `m >= 1` facets.
#[allow(clippy::too_many_arguments)]
pub fn batch_outlier_gated_mahalanobis_mt_i64(
    clip_bounds: &[i64],
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_flat: &[i64],
    w_flat: &[i64],
    h_mat: &[i64],
    g_mat: &[i64],
    s_mah: i128,
    tau: &[i128],
    eps_mah_sq: i128,
    eps_iso_sq: i128,
    z2_batch: &[i64],
    out_tags: &mut [i32],
) -> Result<usize, FastCertError> {
    if d2 == 0 || r == 0 || k == 0 {
        return Err(FastCertError::InvalidArg);
    }
    let expected_q = d2.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_w = r.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_h = m.checked_mul(k).ok_or(FastCertError::InvalidArg)?;
    let expected_g = m.checked_mul(r).ok_or(FastCertError::InvalidArg)?;
    let expected_z = n_batch.checked_mul(d2).ok_or(FastCertError::InvalidArg)?;
    if clip_bounds.len() != d2
        || q_flat.len() != expected_q
        || w_flat.len() != expected_w
        || h_mat.len() != expected_h
        || g_mat.len() != expected_g
        || tau.len() != m
        || z2_batch.len() != expected_z
        || out_tags.len() != n_batch
    {
        return Err(FastCertError::InvalidArg);
    }
    if n_batch == 0 {
        return Ok(0);
    }
    if m == 0 {
        out_tags.fill(BATCH_CERT_TRUE);
        return Ok(n_batch);
    }
    if s_mah <= 0 || eps_mah_sq < 0 || eps_iso_sq < 0 || clip_bounds.iter().any(|&b| b < 0) {
        out_tags.fill(BATCH_CERT_FALSE);
        return Ok(n_batch);
    }

    let mut facet_pre: Vec<PrecomputedTwoTermRhs> = Vec::with_capacity(m);
    for f_idx in 0..m {
        let h_j = &h_mat[f_idx * k..(f_idx + 1) * k];
        let g_j = &g_mat[f_idx * r..(f_idx + 1) * r];
        let norm_g = match norm_sq_i64(g_j) {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        let norm_rh = match dual_decomp_residual_i128(s_mah, w_flat, r, k, h_j, g_j)
            .and_then(|rh| norm_sq_i128_slice(&rh))
        {
            Ok(v) => v,
            Err(FastCertError::Overflow) => {
                out_tags.fill(ROW_STATUS_OVERFLOW);
                return Ok(0);
            }
            Err(e) => return Err(e),
        };
        facet_pre.push(PrecomputedTwoTermRhs::build(
            norm_g, eps_mah_sq, norm_rh, eps_iso_sq,
        ));
    }

    let q_max = max_abs_u64(q_flat);
    let q_cols_i32_opt = if q_max <= (i32::MAX as u64) {
        Some(transpose_q_to_cols_i32(q_flat, d2, k))
    } else {
        None
    };
    let q_max_u128 = q_max as u128;
    let workers = resolve_effective_threads(n_threads, n_batch);
    if workers == 1 {
        return eval_outlier_gated_mahalanobis_chunk_i64(
            clip_bounds,
            d2,
            m,
            k,
            q_flat,
            q_cols_i32_opt.as_deref(),
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            &facet_pre,
            z2_batch,
            out_tags,
        );
    }

    let chunk_rows = compute_aligned_chunk_rows(n_batch, workers);
    let q_cols_i32_ref = q_cols_i32_opt.as_deref();
    let facet_pre_ref = facet_pre.as_slice();

    std::thread::scope(|scope| {
        let mut z_iter = z2_batch.chunks(chunk_rows * d2);
        let mut t_iter = out_tags.chunks_mut(chunk_rows);

        let first_z = z_iter.next().unwrap_or(&[]);
        let first_t = t_iter.next().unwrap_or(&mut []);

        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for (zc, tc) in z_iter.zip(t_iter) {
            handles.push(scope.spawn(move || {
                eval_outlier_gated_mahalanobis_chunk_i64(
                    clip_bounds,
                    d2,
                    m,
                    k,
                    q_flat,
                    q_cols_i32_ref,
                    q_max_u128,
                    h_mat,
                    s_mah,
                    tau,
                    facet_pre_ref,
                    zc,
                    tc,
                )
            }));
        }

        let mut total_fast = eval_outlier_gated_mahalanobis_chunk_i64(
            clip_bounds,
            d2,
            m,
            k,
            q_flat,
            q_cols_i32_ref,
            q_max_u128,
            h_mat,
            s_mah,
            tau,
            facet_pre_ref,
            first_z,
            first_t,
        )?;
        for handle in handles {
            let cnt = handle.join().map_err(|_| FastCertError::InvalidArg)??;
            total_fast += cnt;
        }
        Ok(total_fast)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ediv_negative_coordinates_match_lean_int_ediv() {
        assert_eq!(ediv_i64(-1, 4), Ok(-1));
        assert_eq!(ediv_i64(-4, 4), Ok(-1));
        assert_eq!(ediv_i64(-5, 4), Ok(-2));
        assert_eq!(ediv_i64(0, 4), Ok(0));
        assert_eq!(ediv_i64(3, 4), Ok(0));
        assert_eq!(ediv_i64(4, 4), Ok(1));
        assert_eq!(ediv_i64(5, 4), Ok(1));
        assert_eq!(ediv_i64(-5, 0), Err(FastCertError::InvalidArg));
        assert_eq!(ediv_i64(-5, -4), Err(FastCertError::InvalidArg));

        for q in [1_i64, 3, 4, 10] {
            for x in -17_i64..=17 {
                let quot = ediv_i64(x, q).unwrap();
                let rem = x - q * quot;
                assert!(0 <= rem && rem < q, "x={x}, q={q}, quot={quot}, rem={rem}");
            }
        }
    }

    #[test]
    fn test_i128_overflow_on_d4096_s1e6_null_residual() {
        let d = 4096usize;
        let k = 8usize;
        let s = 1_000_000_i64;
        let mut q_mat = vec![0_i64; d * k];
        for i in 0..k {
            q_mat[i * k + i] = s;
        }
        let z2 = vec![1_000_000_i64; d];
        assert_eq!(
            null_residual_sq(s, &q_mat, d, k, &z2),
            Err(FastCertError::Overflow)
        );
    }

    #[test]
    fn test_u256_squared_margin_boundary_above_2_pow_200() {
        let factor: i128 = (1_i128 << 100) + 7;
        // u128::MAX is ~3.4e38; factor * factor > 2^200 (~1.6e60)
        let m_sq = u128_mul_u256(factor as u128, factor as u128);
        assert!(m_sq[0] > 0, "product must occupy top limb above 2^192");

        // Exact equality m^2 <= m^2 -> true
        assert_eq!(margin_dominates_u256(factor, factor, factor), Ok(true));

        // (m - 1)(m + 1) = m^2 - 1 <= m^2 -> true, and m^2 <= m^2 - 1 -> false
        let m_sq_minus_1 = u128_mul_u256((factor - 1) as u128, (factor + 1) as u128);
        assert!(u256_le(m_sq_minus_1, m_sq));
        assert!(!u256_le(m_sq, m_sq_minus_1));
        assert_eq!(
            margin_dominates_u256(factor - 1, factor + 1, factor),
            Ok(true)
        );
        assert_eq!(margin_dominates_u256(factor, factor, factor - 1), Ok(false));

        // u128::MAX * u128::MAX does not overflow limb carry
        let max_prod = u128_mul_u256(u128::MAX, u128::MAX);
        assert_eq!(max_prod, [u64::MAX, u64::MAX - 1, 0, 1]);
    }

    #[test]
    fn test_i128_parts_roundtrip() {
        for v in [
            0_i128,
            1,
            -1,
            i64::MAX as i128,
            i64::MIN as i128,
            (1_i128 << 100) + 7,
            -((1_i128 << 100) + 7),
            i128::MAX,
            i128::MIN,
        ] {
            let (lo, hi) = i128_to_parts(v);
            assert_eq!(i128_from_parts(lo, hi), v);
        }
    }

    #[test]
    fn test_firewall_and_sae_basic() {
        let q_mat = vec![1_i64, 0, 0, 1, 0, 0, 0, 0];
        let h = vec![2_i64, -1];
        let z2 = vec![-1_i64, -5, 1, -2];
        let res = evaluate_firewall(&q_mat, 4, 2, &h, 1, 4, -20, 12, 10, &z2).unwrap();
        assert_eq!(res, FirewallOutcome::PassQuantized(vec![-1, -2]));

        let d_mat = vec![2_i64, -1, -3, 1, 1, 1];
        let bias = vec![0_i128, 10, 5];
        let u = vec![4_i128, 3];
        assert_eq!(sae_encode(&d_mat, 3, 2, &bias, &u), Ok(vec![5, 0, 2]));
    }

    #[test]
    fn test_u512_two_term_sqrt_free_exact_boundary_and_max_carry() {
        // Max u256 * u256 = (2^256 - 1)^2 = 2^512 - 2 * 2^256 + 1
        let max_u256 = [u64::MAX; 4];
        assert_eq!(
            u256_mul_u512(max_u256, max_u256),
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX - 1, 0, 0, 0, 1]
        );

        // Exact saturation `4 * a^2 * b^2 == (m^2 - a^2 - b^2)^2` with m^4 > 2^244 and m^4 > 2^257 (> u256::MAX)
        for (a, b) in [
            ((1_i128 << 60) + 3, (1_i128 << 60) + 5),
            (11_i128 * (1_i128 << 60) + 3, 11_i128 * (1_i128 << 60) + 5),
        ] {
            let x_sq = a * a;
            let y_sq = b * b;
            let m_bound = a + b;
            assert_eq!(two_term_sqrt_free_cert_i128(x_sq, y_sq, m_bound), Ok(true));
            assert_eq!(
                two_term_sqrt_free_cert_i128(x_sq + 1, y_sq, m_bound),
                Ok(false)
            );
            assert_eq!(
                two_term_sqrt_free_cert_i128(x_sq, y_sq + 1, m_bound),
                Ok(false)
            );
            assert_eq!(
                two_term_sqrt_free_cert_i128(x_sq, y_sq, m_bound - 1),
                Ok(false)
            );
        }

        // Direct u256-input > 2^402 boundary (`X, Y > 2^200`, `4*X*Y == D^2 > 2^402 > u256::MAX`)
        let a_big: u128 = (1_u128 << 100) + 9;
        let b_big: u128 = (1_u128 << 100) + 25;
        let m_big: u128 = a_big + b_big;
        let x_256 = u128_mul_u256(a_big, a_big);
        let y_256 = u128_mul_u256(b_big, b_big);
        let m_sq_256 = u128_mul_u256(m_big, m_big);
        assert_eq!(two_term_sqrt_free_u256(x_256, y_256, m_sq_256), Ok(true));
        let (x_plus_1, ov) = u256_add_overflowing(x_256, [0, 0, 0, 1]);
        assert!(!ov);
        assert_eq!(
            two_term_sqrt_free_u256(x_plus_1, y_256, m_sq_256),
            Ok(false)
        );

        // Negative guards
        assert_eq!(two_term_sqrt_free_cert_i128(-1, 0, 5), Ok(false));
        assert_eq!(two_term_sqrt_free_cert_i128(0, -1, 5), Ok(false));
        assert_eq!(two_term_sqrt_free_cert_i128(0, 0, -1), Ok(false));
    }

    #[test]
    fn test_mahalanobis_dilution_witness_and_overflow() {
        let k = 6usize;
        let mut p = vec![0_i64; k * k];
        let mut w = vec![0_i64; k * k];
        for i in 0..k {
            p[i * k + i] = 1;
            w[i * k + i] = if i == 0 { 100 } else { 1 };
        }
        let z1 = vec![20_i64, 50, -50, 50, -50, 50];
        let z2 = vec![21_i64, 0, 0, 0, 0, 0];
        let eps_iso_sq = alignment_residual_sq(&p, k, &p, k, k, &z1, &z2).unwrap();
        assert_eq!(eps_iso_sq, 12_501);
        let eps_mah_sq = whitened_residual_sq_i128(&w, k, &p, k, &p, k, k, &z1, &z2).unwrap();
        assert_eq!(eps_mah_sq, 22_500);

        let h = vec![10_i64, 0, 0, 0, 0, 0];
        let g = vec![10_i64, 1, 0, 0, 0, 0];
        assert_eq!(
            single_pass_halfspace_cert(&p, k, k, &h, 50, eps_iso_sq, &z2),
            Ok(false)
        );
        assert_eq!(
            mahalanobis_halfspace_cert_i128(
                &p, k, &w, k, k, &h, &g, 100, 50, eps_mah_sq, eps_iso_sq, &z2
            ),
            Ok(true)
        );

        // Overflow on `s * m2` > i128::MAX
        let q2 = vec![1_i64, 0, 0, 1];
        let z2_small = vec![1_i64, 0];
        assert_eq!(
            mahalanobis_halfspace_cert_i128(
                &q2,
                2,
                &q2,
                2,
                2,
                &[1, 0],
                &[1, 0],
                1_i128 << 40,
                -(1_i128 << 100),
                10,
                10,
                &z2_small,
            ),
            Err(FastCertError::Overflow)
        );
    }

    #[test]
    fn test_batch_firewall_and_mahalanobis_parity_and_row_overflow() {
        let d2 = 16usize;
        let k = 2usize;
        let s = 1_000_000_i64;
        let mut q_flat = vec![0_i64; d2 * k];
        q_flat[0] = s;
        q_flat[k + 1] = s;
        let h = vec![2_i64, -1];

        let row0 = vec![10_i64; d2];
        let row1 = vec![1_000_000_i64; d2]; // NullResidualSq = 14 * 10^36 -> fits? 1.4e37 < 1.7e38; use d2=512 below!
        let mut z_batch = Vec::new();
        z_batch.extend_from_slice(&row0);
        z_batch.extend_from_slice(&row1);

        let mut tags = vec![-99_i32; 2];
        let mut codes = vec![0_i64; 2 * k];
        let fast = batch_evaluate_firewall_i64(
            d2,
            k,
            2,
            &q_flat,
            &h,
            10,
            4,
            -10_000,
            500,
            1_000_000_000_000_000_000,
            &z_batch,
            &mut tags,
            &mut codes,
        )
        .unwrap();
        assert_eq!(fast, 2);
        for (idx, row) in [&row0, &row1].into_iter().enumerate() {
            let single =
                evaluate_firewall(&q_flat, d2, k, &h, 10, 4, -10_000, 500, 1_000_000_000_000_000, row)
                    .unwrap();
            match single {
                FirewallOutcome::PassQuantized(c) => {
                    assert_eq!(tags[idx], BATCH_FIREWALL_PASS_QUANTIZED);
                    assert_eq!(codes[idx * k], c[0] as i64);
                    assert_eq!(codes[idx * k + 1], c[1] as i64);
                }
                FirewallOutcome::AbstainMargin => {
                    assert_eq!(tags[idx], BATCH_FIREWALL_ABSTAIN_MARGIN);
                }
                FirewallOutcome::RejectNullAnomaly => {
                    assert_eq!(tags[idx], BATCH_FIREWALL_REJECT_NULL_ANOMALY);
                }
            }
        }

        // Row overflow at d2 = 512, s = 10^6 (NullResidualSq > 500 * 10^36 > i128::MAX)
        let d_big = 512usize;
        let mut q_big = vec![0_i64; d_big * k];
        q_big[0] = s;
        q_big[k + 1] = s;
        let mut z_ov_batch = vec![1_i64; 3 * d_big];
        for v in &mut z_ov_batch[d_big..2 * d_big] {
            *v = 1_000_000;
        }
        let mut ov_tags = vec![0_i32; 3];
        let mut ov_codes = vec![0_i64; 3 * k];
        let ov_fast = batch_evaluate_firewall_i64(
            d_big,
            k,
            3,
            &q_big,
            &h,
            s,
            4,
            0,
            100,
            1_i128 << 120,
            &z_ov_batch,
            &mut ov_tags,
            &mut ov_codes,
        )
        .unwrap();
        assert_eq!(ov_fast, 2);
        assert_eq!(ov_tags[1], FIREWALL_ROW_OVERFLOW);
        assert_ne!(ov_tags[0], FIREWALL_ROW_OVERFLOW);
        assert_ne!(ov_tags[2], FIREWALL_ROW_OVERFLOW);
    }

    #[test]
    fn test_dual_firewall_four_regime_priority_and_pure_in_span_shift() {
        // Exact scaled Stiefel frame Q : 6 x 2 with Q^T Q = I_2 (s = 1)
        let d2 = 6usize;
        let k = 2usize;
        let q_mat = vec![
            1_i64, 0, // row 0
            0, 1, // row 1
            0, 0, // row 2..5 (ker(Q^T))
            0, 0, 0, 0, 0, 0,
        ];
        let w_mat = vec![10_i64, 0, 0, 10]; // r = 2
        let w_span = vec![1_i64, 0, 0, 1]; // r_span = 2
        let mu_span = vec![200_i128, 100]; // s_span = 10 -> center at u2 = (20, 10)
        let h = vec![1_i64, 0];
        let g = vec![1_i64, 0];

        let z_clean = vec![20_i64, 10, 1, -1, 0, 1]; // u2 = (20, 10), NullResidualSq = 3 <= 5, InSpanShiftSq = 0 <= 400
        let z_abstain = vec![12_i64, 10, 1, -1, 0, 0]; // u2 = (12, 10), InSpanShiftSq = 6400? Keep within 10_000!
        let z_in_span_ood = vec![80_i64, 10, 1, -1, 0, 1]; // z_clean + Q * [60, 0]: NullResidualSq STILL 3!
        let z_both_bad = vec![80_i64, 10, 5, -5, 0, 1]; // BOTH NullResidualSq = 51 > 5 AND InSpanShiftSq > 10_000

        assert_eq!(
            null_residual_sq(1, &q_mat, d2, k, &z_clean).unwrap(),
            null_residual_sq(1, &q_mat, d2, k, &z_in_span_ood).unwrap()
        );
        // 3-regime v0.3 firewall is blind to pure in-span covariate shift:
        assert_eq!(
            evaluate_firewall(&q_mat, d2, k, &h, 1, 2, 14, 4, 5, &z_in_span_ood).unwrap(),
            FirewallOutcome::PassQuantized(vec![40, 5])
        );

        let pre_op = PrecomputedDualOperator::build(
            d2,
            2,
            2,
            k,
            1,
            1,
            10,
            10,
            2,
            16,
            16,
            5,
            10_000,
            q_mat.clone(),
            w_mat.clone(),
            w_span.clone(),
            mu_span.clone(),
            h.clone(),
            g.clone(),
            vec![14_i128],
        )
        .unwrap();

        for (z, expected) in [
            (&z_clean, DualFirewallOutcome::PassQuantized(vec![10, 5])),
            (&z_abstain, DualFirewallOutcome::AbstainMargin),
            (&z_in_span_ood, DualFirewallOutcome::RejectInSpanShift),
            (&z_both_bad, DualFirewallOutcome::RejectNullAnomaly),
        ] {
            let direct = evaluate_dual_firewall_i128(
                &q_mat, d2, &w_mat, 2, &w_span, 2, k, &mu_span, &h, &g, 1, 10, 10, 2, 14, 16, 16,
                5, 10_000, z,
            )
            .unwrap();
            assert_eq!(direct, expected);
            assert_eq!(pre_op.evaluate_head(0, z).unwrap(), expected);
        }
    }

    #[test]
    fn test_per_facet_mahalanobis_wide_cone_and_taylor_u512_margin() {
        // m = 8 facets over k = 6 dimensions (normals span all 6 axes)
        let k = 6usize;
        let m = 8usize;
        let mut q_id = vec![0_i64; k * k];
        for i in 0..k {
            q_id[i * k + i] = 1;
        }
        let mut h_mat = vec![0_i64; m * k];
        let mut w_facets = vec![0_i64; m * k]; // r_f = 1 per facet
        let g_facets = vec![10_i64; m];
        for f in 0..m {
            let axis = f % k;
            h_mat[f * k + axis] = 10;
            w_facets[f * k + axis] = 100; // s_mah = 100 -> r_h = 0!
        }
        let z2 = vec![20_i64; k];
        let tau = vec![100_i128; m];
        let eps_facet = vec![2_500_i128; m]; // per-axis whitened bound: (100 * 5)^2 = 250_000? Let's use 250_000: 100 * 250_000 = 2.5e7 <= (100 * 100)^2 = 1e8!
        let eps_facet_ok = vec![250_000_i128; m];
        let eps_iso_huge = 50_000_000_i128;

        // Shared full-rank W = 100 I_6 sees sum across all 6 axes = 6 * 250_000 = 1_500_000 -> normSq(g)*eps = 100 * 1.5e6 = 1.5e8 > (100 * 100)^2 = 1e8 -> FALSE!
        let mut w_shared = vec![0_i64; k * k];
        let mut g_shared = vec![0_i64; m * k];
        for i in 0..k {
            w_shared[i * k + i] = 100;
        }
        for f in 0..m {
            g_shared[f * k + (f % k)] = 10;
        }
        assert_eq!(
            mahalanobis_polyhedral_cert_i128(
                &q_id,
                k,
                m,
                k,
                k,
                &w_shared,
                &h_mat,
                &g_shared,
                100,
                &tau,
                1_500_000,
                eps_iso_huge,
                &z2
            ),
            Ok(false)
        );
        assert_eq!(
            per_facet_mahalanobis_cert_i128(
                &q_id,
                k,
                m,
                1,
                k,
                &w_facets,
                &h_mat,
                &g_facets,
                100,
                &tau,
                &eps_facet_ok,
                eps_iso_huge,
                &z2
            ),
            Ok(true)
        );
        let _ = eps_facet;

        // Taylor pullback u512 boundary: s_rem = 2^100 + 3, lin_margin = 2^100 + 3 => m_scaled > 2^200 > i128::MAX
        let m_pull = vec![1_i64, 0, 0, 1];
        let j_mat = vec![1_i64, 0, 0, 1];
        let gamma_w = vec![1_i64, 0]; // normSq = 1, quad_gain = 1
        let big_s: i128 = (1_i128 << 100) + 3;
        let big_base: i128 = (1_i128 << 100) + 2; // + alpha(1)*1 - tau(0) = 2^100 + 3
        assert_eq!(
            taylor_steer_margin_cert_i128(
                &m_pull,
                2,
                &j_mat,
                2,
                &gamma_w,
                big_s,
                1,
                big_base,
                0,
                i128::MAX
            ),
            Ok(true)
        );
        assert_eq!(
            taylor_steer_margin_cert_i128(&m_pull, 2, &j_mat, 2, &gamma_w, 0, 1, 10, 0, 1),
            Ok(false)
        );
    }

    #[test]
    fn test_mt_batch_determinism_and_row_overflow_across_threads_1_to_8() {
        let d2 = 512usize;
        let k = 4usize;
        let r = 2usize;
        let r_span = 2usize;
        let n_batch = 67usize; // prime > 64 to exercise non-multiple-of-4 tails across chunks
        let s = 1_000_000_i64;

        let mut q_flat = vec![0_i64; d2 * k];
        for j in 0..k {
            q_flat[j * k + j] = s;
        }
        let w_flat = vec![10_i64, 0, 0, 0, 0, 10, 0, 0];
        let w_span = vec![1_i64, 0, 0, 0, 0, 1, 0, 0];
        let mu_span = vec![20_000_000_i128, 10_000_000, 0, 0];
        let h = vec![2_i64, 1, 0, 0];
        let g = vec![2_i64, 1];

        let mut z2_batch = vec![0_i64; n_batch * d2];
        for row_idx in 0..n_batch {
            let row = &mut z2_batch[row_idx * d2..(row_idx + 1) * d2];
            match row_idx % 5 {
                0 => {
                    // Clean PassQuantized
                    row[0] = 20;
                    row[1] = 10;
                }
                1 => {
                    // AbstainMargin (in-span shift 2.5e13 <= 5e13, m_eff = -3e6 < 0)
                    row[0] = 15;
                    row[1] = 10;
                }
                2 => {
                    // Pure In-Span Shift
                    row[0] = 90;
                    row[1] = 10;
                }
                3 => {
                    // Null-space anomaly
                    row[0] = 20;
                    row[1] = 10;
                    row[k + 1] = 50;
                }
                _ => {
                    // Adversarial i128 overflow row (508 * (10^12 * 10^6)^2 > i128::MAX)
                    row.fill(1_000_000);
                }
            }
        }

        let eps_null_sq = 1_000_000_000_000_000_000_000_000_000_i128; // 1e27 (50^2 * 10^24 = 2.5e27 > 1e27)
        let eps_span_sq = 50_000_000_000_000_i128; // 5e13
        let tau = 40_000_000_i128;

        let mut ref_tags = vec![-99_i32; n_batch];
        let mut ref_codes = vec![0_i64; n_batch * k];
        let ref_fast = batch_dual_firewall_mt_i64(
            d2,
            r,
            r_span,
            k,
            n_batch,
            1,
            &q_flat,
            &w_flat,
            &w_span,
            &mu_span,
            &h,
            &g,
            s,
            10,
            1,
            1_000_000,
            tau,
            100,
            100,
            eps_null_sq,
            eps_span_sq,
            &z2_batch,
            &mut ref_tags,
            &mut ref_codes,
        )
        .unwrap();
        assert!(ref_tags.contains(&BATCH_DUAL_PASS_QUANTIZED));
        assert!(ref_tags.contains(&BATCH_DUAL_ABSTAIN_MARGIN));
        assert!(ref_tags.contains(&BATCH_DUAL_REJECT_IN_SPAN_SHIFT));
        assert!(ref_tags.contains(&BATCH_DUAL_REJECT_NULL_ANOMALY));
        assert!(ref_tags.contains(&ROW_STATUS_OVERFLOW));

        for nt in [0usize, 2, 3, 4, 8] {
            let mut tags = vec![-99_i32; n_batch];
            let mut codes = vec![0_i64; n_batch * k];
            let fast = batch_dual_firewall_mt_i64(
                d2,
                r,
                r_span,
                k,
                n_batch,
                nt,
                &q_flat,
                &w_flat,
                &w_span,
                &mu_span,
                &h,
                &g,
                s,
                10,
                1,
                1_000_000,
                tau,
                100,
                100,
                eps_null_sq,
                eps_span_sq,
                &z2_batch,
                &mut tags,
                &mut codes,
            )
            .unwrap();
            assert_eq!(fast, ref_fast, "n_threads={nt}");
            assert_eq!(tags, ref_tags, "n_threads={nt}");
            for idx in 0..n_batch {
                if tags[idx] == BATCH_DUAL_PASS_QUANTIZED {
                    assert_eq!(
                        &codes[idx * k..(idx + 1) * k],
                        &ref_codes[idx * k..(idx + 1) * k],
                        "n_threads={nt}, idx={idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_aci_telescoping_clamping_and_overflow() {
        let scores = [12_i64, 5, 18, 25, 3, 2, 1, 30, 8, 4];
        let mut post = [0_i64; 10];
        let (final_th, errs) =
            aci_run_stream_i64(10, false, 0, 0, 3, 1, 10, &scores, &mut post).unwrap();
        // Telescoping identity: final_th - theta0 == gamma * (q_alpha * errs - p_alpha * T)
        assert_eq!(
            final_th - 10,
            3 * (10 * (errs as i128) - (scores.len() as i128))
        );

        // Long clean sequence clamped at theta_min = 0 never dips negative
        let clean = [0_i64; 20];
        let mut post_clamped = [0_i64; 20];
        let (clamped_th, clamped_errs) =
            aci_run_stream_i64(5, true, 0, 100, 3, 1, 10, &clean, &mut post_clamped).unwrap();
        assert_eq!(clamped_th, 0);
        assert_eq!(clamped_errs, 0);
        assert!(post_clamped.iter().all(|&t| t >= 0));

        // Invalid clamp bounds theta_min > theta_max
        assert_eq!(
            aci_step_clamped_i128(10, 5, 1, 1, 10, 7, 3),
            Err(FastCertError::InvalidArg)
        );
        // Overflow escalation
        assert_eq!(
            aci_step_i128(i128::MAX, 1, 10, 0, 5),
            Err(FastCertError::Overflow)
        );
    }

    #[test]
    fn test_sparse_active_cone_m256_mt_and_row_overflow() {
        let d2 = 64usize;
        let k = 8usize;
        let m = 256usize;
        let r_f = 1usize;
        let n_batch = 35usize;
        let s_mah = 100_i128;

        let mut q_flat = vec![0_i64; d2 * k];
        for j in 0..k {
            q_flat[j * k + j] = 1_000_000;
        }
        let mut active_mask = vec![0_u8; m];
        let mut w_facets = vec![0_i64; m * r_f * k];
        let mut h_mat = vec![0_i64; m * k];
        let g_facets = vec![10_i64; m * r_f];
        let mut tau = vec![0_i128; m];
        let eps_active = vec![100_i128; m];
        let eps_dead = vec![400_i128; m];

        for j in 0..m {
            let axis = j % k;
            w_facets[j * k + axis] = 10;
            h_mat[j * k + axis] = 1;
            if j < 8 {
                active_mask[j] = 1;
                tau[j] = 5_000_000; // Active requires u2[axis] >= 5e6 + margin
            } else {
                active_mask[j] = 0;
                tau[j] = 50_000_000; // Dead requires u2[axis] <= 5e7 - margin
            }
        }

        let mut z2_batch = vec![0_i64; n_batch * d2];
        for row_idx in 0..n_batch {
            let row = &mut z2_batch[row_idx * d2..(row_idx + 1) * d2];
            match row_idx % 4 {
                0 => {
                    // Satisfies both active (>= 5e6) and dead (<= 5e7): u2 = 20e6
                    for j in 0..k {
                        row[j] = 20;
                    }
                }
                1 => {
                    // Violates active facet 0 (u2[0] = 2e6 < 5e6)
                    for j in 0..k {
                        row[j] = if j == 0 { 2 } else { 20 };
                    }
                }
                2 => {
                    // Violates dead facet 8 (u2[0] = 80e6 > 50e6)
                    for j in 0..k {
                        row[j] = if j == 0 { 80 } else { 20 };
                    }
                }
                _ => {
                    // Overflow row on u2 dot product (`64 * 10^6 * i64::MAX > i64::MAX`, check i128 overflow via huge s_mah or z)
                    row.fill(i64::MAX);
                }
            }
        }

        let mut ref_tags = vec![-99_i32; n_batch];
        let ref_fast = batch_sparse_active_cone_mt_i64(
            &active_mask,
            d2,
            m,
            r_f,
            k,
            n_batch,
            1,
            &q_flat,
            &w_facets,
            &h_mat,
            &g_facets,
            s_mah,
            &tau,
            &eps_active,
            &eps_dead,
            100,
            &z2_batch,
            &mut ref_tags,
        )
        .unwrap();

        for row_idx in 0..n_batch {
            let single = sparse_active_cone_cert_i128(
                &active_mask,
                &q_flat,
                d2,
                m,
                r_f,
                k,
                &w_facets,
                &h_mat,
                &g_facets,
                s_mah,
                &tau,
                &eps_active,
                &eps_dead,
                100,
                &z2_batch[row_idx * d2..(row_idx + 1) * d2],
            );
            match single {
                Ok(true) => assert_eq!(ref_tags[row_idx], BATCH_CERT_TRUE),
                Ok(false) => assert_eq!(ref_tags[row_idx], BATCH_CERT_FALSE),
                Err(FastCertError::Overflow) => assert_eq!(ref_tags[row_idx], ROW_STATUS_OVERFLOW),
                Err(e) => panic!("unexpected err {e:?}"),
            }
        }

        for nt in [0usize, 2, 4, 8] {
            let mut tags = vec![-99_i32; n_batch];
            let fast = batch_sparse_active_cone_mt_i64(
                &active_mask,
                d2,
                m,
                r_f,
                k,
                n_batch,
                nt,
                &q_flat,
                &w_facets,
                &h_mat,
                &g_facets,
                s_mah,
                &tau,
                &eps_active,
                &eps_dead,
                100,
                &z2_batch,
                &mut tags,
            )
            .unwrap();
            assert_eq!(fast, ref_fast, "n_threads={nt}");
            assert_eq!(tags, ref_tags, "n_threads={nt}");
        }
    }

    #[test]
    fn test_v06_frontier_8192_outlier_mahalanobis_moe_and_m1024_sparse_cone() {
        // 1. Exact clamp edge cases including i64::MIN / i128::MIN negative bounds
        assert_eq!(clip_coord_i64(10, 25), 10);
        assert_eq!(clip_coord_i64(10, -25), -10);
        assert_eq!(clip_coord_i64(10, 7), 7);
        assert_eq!(clip_coord_i64(0, -99), 0);
        assert_eq!(clip_coord_i64(i64::MIN, i64::MAX), i64::MIN);
        assert_eq!(clip_coord_i128(i128::MIN, i128::MAX), i128::MIN);

        // 2. MoE router margin & piecewise Taylor above 2^200 (u256 boundary)
        let big: i128 = (1_i128 << 100) + 5;
        assert_eq!(
            moe_router_margin_cert_i128(big + 10, 10, big - 1, big + 1),
            Ok(true) // (big-1)*(big+1) = big^2 - 1 < big^2
        );
        assert_eq!(
            moe_router_margin_cert_i128(big + 10, 10, big, big),
            Ok(false) // strict `<` rejects equality!
        );
        assert_eq!(
            moe_piecewise_taylor_cert_i128(big + 10, 10, big - 1, big + 1, big - 2, 2, 1, big, big),
            Ok(true)
        );

        // 3. Frontier d2 = 8192 outlier-gated Mahalanobis across 1..8 threads + i64::MAX spikes
        let d2 = 8192usize;
        let k = 8usize;
        let r = 4usize;
        let n_batch = 19usize;
        let mut q_flat = vec![0_i64; d2 * k];
        for j in 0..k {
            q_flat[j * k + j] = 100;
        }
        // Add a small coupling on ambient outlier coord 5000 into col 1
        q_flat[5000 * k + 1] = 1;

        let clip_bounds = vec![1_000_i64; d2];
        let mut w_flat = vec![0_i64; r * k];
        for j in 0..r {
            w_flat[j * k + j] = 100;
        }
        let h = vec![10_i64, 0, 0, 0, 0, 0, 0, 0];
        let g = vec![10_i64, 0, 0, 0];
        let s_mah = 100_i128;
        let tau = 5_000_i128;
        let eps_mah_sq = 10_000_i128;
        let eps_iso_sq = 10_000_i128;

        let mut z2_batch = vec![0_i64; n_batch * d2];
        for b_idx in 0..n_batch {
            let row = &mut z2_batch[b_idx * d2..(b_idx + 1) * d2];
            if b_idx % 2 == 0 {
                row[0] = 200; // u2[0] = 20_000 -> m2 = 195_000 -> certified TRUE
                row[5000] = i64::MAX; // massive spike clamped to +1000!
                row[5001] = i64::MIN;
            } else {
                row[0] = 0; // m2 = -5_000 < 0 -> FALSE
                row[5000] = i64::MAX;
            }
        }

        let mut ref_tags = vec![-99_i32; n_batch];
        let ref_fast = batch_outlier_gated_mahalanobis_mt_i64(
            &clip_bounds,
            d2,
            1,
            r,
            k,
            n_batch,
            1,
            &q_flat,
            &w_flat,
            &h,
            &g,
            s_mah,
            &[tau],
            eps_mah_sq,
            eps_iso_sq,
            &z2_batch,
            &mut ref_tags,
        )
        .unwrap();
        assert_eq!(ref_fast, n_batch);
        for b_idx in 0..n_batch {
            let single = outlier_gated_mahalanobis_cert_i128(
                &clip_bounds,
                &q_flat,
                d2,
                &w_flat,
                r,
                k,
                &h,
                &g,
                s_mah,
                tau,
                eps_mah_sq,
                eps_iso_sq,
                &z2_batch[b_idx * d2..(b_idx + 1) * d2],
            )
            .unwrap();
            assert_eq!(
                ref_tags[b_idx],
                if single {
                    BATCH_CERT_TRUE
                } else {
                    BATCH_CERT_FALSE
                }
            );
            assert_eq!(single, b_idx % 2 == 0);
        }

        for nt in [0usize, 2, 4, 8] {
            let mut tags = vec![-99_i32; n_batch];
            let fast = batch_outlier_gated_mahalanobis_mt_i64(
                &clip_bounds,
                d2,
                1,
                r,
                k,
                n_batch,
                nt,
                &q_flat,
                &w_flat,
                &h,
                &g,
                s_mah,
                &[tau],
                eps_mah_sq,
                eps_iso_sq,
                &z2_batch,
                &mut tags,
            )
            .unwrap();
            assert_eq!(fast, ref_fast);
            assert_eq!(tags, ref_tags);
        }

        // Negative clip bound fails closed to false
        let mut neg_bounds = clip_bounds.clone();
        neg_bounds[8191] = -1;
        assert_eq!(
            outlier_gated_mahalanobis_cert_i128(
                &neg_bounds,
                &q_flat,
                d2,
                &w_flat,
                r,
                k,
                &h,
                &g,
                s_mah,
                tau,
                eps_mah_sq,
                eps_iso_sq,
                &z2_batch[0..d2],
            ),
            Ok(false)
        );

        // 4. m = 1024, k = 32 sparse active cone at d2 = 8192
        let k32 = 32usize;
        let m1024 = 1024usize;
        let mut q32 = vec![0_i64; d2 * k32];
        for j in 0..k32 {
            q32[j * k32 + j] = 1_000;
        }
        let mut active_mask = vec![0_u8; m1024];
        let mut w_facets = vec![0_i64; m1024 * k32];
        let mut h_mat = vec![0_i64; m1024 * k32];
        let g_facets = vec![10_i64; m1024];
        let mut tau_cone = vec![0_i128; m1024];
        let eps_act = vec![100_i128; m1024];
        let eps_dead = vec![100_i128; m1024];
        for f in 0..m1024 {
            let ax = f % k32;
            w_facets[f * k32 + ax] = 10;
            h_mat[f * k32 + ax] = 1;
            if f < 32 {
                active_mask[f] = 1;
                tau_cone[f] = 5_000;
            } else {
                tau_cone[f] = 50_000;
            }
        }
        let mut z_cone = vec![0_i64; 9 * d2];
        for b_idx in 0..9 {
            for j in 0..k32 {
                z_cone[b_idx * d2 + j] = 20;
            }
        }
        let mut cone_tags = vec![-99_i32; 9];
        let cone_fast = batch_sparse_active_cone_mt_i64(
            &active_mask,
            d2,
            m1024,
            1,
            k32,
            9,
            4,
            &q32,
            &w_facets,
            &h_mat,
            &g_facets,
            10,
            &tau_cone,
            &eps_act,
            &eps_dead,
            100,
            &z_cone,
            &mut cone_tags,
        )
        .unwrap();
        assert_eq!(cone_fast, 9);
        assert!(cone_tags.iter().all(|&t| t == BATCH_CERT_TRUE));
    }
}
