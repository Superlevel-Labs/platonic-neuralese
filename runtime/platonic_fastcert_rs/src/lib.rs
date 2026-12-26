//! Thin `extern "C"` FFI boundary (`cdylib` shim) over the `#![forbid(unsafe_code)]` modules
//! [`arith`], [`ed25519`] and [`receipt`] (`src/bin/platonic_verify.rs` forbids `unsafe` as well; this file does not).
//!
//! # Status, Origin & C-FFI Caller Preconditions
//!
//! Research prototype. The SHA-256, SHA-512 and Ed25519 code in this crate was written for this project, with AI coding-assistant support, and has not been independently audited.
//! It is not an original design: it implements FIPS 180-4 and RFC 8032 and follows published public-domain implementations (the curve25519-donna radix-2^51 field arithmetic, the ref10 addition chain) and the RFC's formulas; the repository's `NOTICE` file lists these sources, and `SECURITY.md` says what a comparison with public implementations found and what it cannot show.
//! The signing routines are not constant time and do not erase secrets. Do not use this code to protect anything of value.
//! Arithmetic, hashing, Ed25519, wire parsing and the CLI/daemon live in `#![forbid(unsafe_code)]` modules with no external crates; `unsafe` appears only in this file, to bridge raw C pointers across the `extern "C"` entry points, so every in-process (`ctypes`) call from Python passes through `unsafe` code. The Python package also runs the `platonic-verify` binary as a child process; those runs call none of the functions defined in this file.
//!
//! Every exported symbol catches unwinding panics via [`std::panic::catch_unwind`], checks raw
//! pointer nullness, `align_of::<T>()` alignment, and `len * size_of::<T>() <= isize::MAX` byte
//! bounds before constructing Rust slices. It cannot check that a non-null aligned pointer is valid, so every entry point that takes a pointer is an `unsafe fn`, and every caller must uphold these C-FFI memory
//! preconditions:
//! 1. **Input Slice Validity:** Whenever an input length `len > 0` (or fixed-size `[u8; 32]` /
//!    `[u8; 64]` input pointer is passed), the non-null aligned pointer `ptr: *const T` must
//!    reference a single allocated object containing at least `len` initialized `T` values that
//!    remain valid and unmutated for the duration of the FFI call.
//! 2. **Output Pointer Validity & Non-Aliasing:** Every output pointer `out_*: *mut T` must be
//!    non-null, aligned to `align_of::<T>()`, point into a single allocated object with at least as
//!    many initialized, writable `T` values as the function writes, and be disjoint from every input
//!    slice and every other output slice for the duration of the FFI call. The counts are `1` for a
//!    scalar output, `n_batch` for `out_tags_ptr`, `n_batch * k` for `out_codes_ptr`, `n_steps` for
//!    `out_post_ptr`, `len` for `out_ptr`, `m` (`platonic_sae_encode`) or `k` for the `_lo_ptr` /
//!    `_hi_ptr` pairs, and `32` or `64` bytes for digests, keys and signatures.
//! 3. **Status Codes (unwinding panics are caught and returned as `-3` under the crate's `panic = "unwind"` profile; aborts such as allocation failure or stack overflow are not caught):**
//!    - `0` (`PLATONIC_OK`): success
//!    - `-1` (`PLATONIC_ERR_INVALID_ARG`): null/misaligned pointer, invalid step, or dimension mismatch
//!    - `-2` (`PLATONIC_ERR_OVERFLOW`): `i128` accumulator overflow (caller escalates to Python `int`)
//!    - `-3` (`PLATONIC_ERR_PANIC`): caught Rust panic across FFI boundary

#![deny(unsafe_op_in_unsafe_fn)]

pub mod arith;
pub mod ed25519;
pub mod receipt;

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::arith::{DualFirewallOutcome, FastCertError, FirewallOutcome};

pub const PLATONIC_OK: i32 = 0;
pub const PLATONIC_ERR_INVALID_ARG: i32 = -1;
pub const PLATONIC_ERR_OVERFLOW: i32 = -2;
pub const PLATONIC_ERR_PANIC: i32 = -3;

pub const FIREWALL_PASS_QUANTIZED: i32 = 0;
pub const FIREWALL_ABSTAIN_MARGIN: i32 = 1;
pub const FIREWALL_REJECT_NULL_ANOMALY: i32 = 2;
pub const FIREWALL_REJECT_IN_SPAN_SHIFT: i32 = 3;

#[inline]
fn map_err(err: FastCertError) -> i32 {
    match err {
        FastCertError::InvalidArg => PLATONIC_ERR_INVALID_ARG,
        FastCertError::Overflow => PLATONIC_ERR_OVERFLOW,
    }
}

#[inline]
fn check_mut_ptr<T>(ptr: *mut T) -> Result<(), i32> {
    if ptr.is_null() || (ptr as usize) % core::mem::align_of::<T>() != 0 {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    Ok(())
}

/// Safely construct a shared slice `&[T]` after validating pointer nullness, alignment, and byte size.
/// When `len == 0`, returns `&[]` without dereferencing or passing a null pointer to `from_raw_parts`,
/// while still rejecting non-null misaligned pointers.
#[inline]
unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    if !ptr.is_null() && (ptr as usize) % core::mem::align_of::<T>() != 0 {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    let byte_len = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(PLATONIC_ERR_INVALID_ARG)?;
    if byte_len > isize::MAX as usize {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
}

/// Safely construct a mutable slice `&mut [T]` after validating pointer nullness, alignment, and byte size.
#[inline]
unsafe fn slice_from_raw_mut<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    if !ptr.is_null() && (ptr as usize) % core::mem::align_of::<T>() != 0 {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    let byte_len = len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or(PLATONIC_ERR_INVALID_ARG)?;
    if byte_len > isize::MAX as usize {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
}

#[inline]
fn decode_i128_vec(lo_slice: &[u64], hi_slice: &[i64]) -> Result<Vec<i128>, i32> {
    if lo_slice.len() != hi_slice.len() {
        return Err(PLATONIC_ERR_INVALID_ARG);
    }
    let mut out = Vec::with_capacity(lo_slice.len());
    for (&lo, &hi) in lo_slice.iter().zip(hi_slice.iter()) {
        out.push(arith::i128_from_parts(lo, hi));
    }
    Ok(out)
}

#[inline]
unsafe fn write_i128_out(out_lo: *mut u64, out_hi: *mut i64, val: i128) -> Result<(), i32> {
    check_mut_ptr(out_lo)?;
    check_mut_ptr(out_hi)?;
    let (lo, hi) = arith::i128_to_parts(val);
    unsafe {
        *out_lo = lo;
        *out_hi = hi;
    }
    Ok(())
}

/// Euclidean `i64` division matching Lean `Int.ediv` for `q > 0`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_ediv_i64(x: i64, q: i64, out_val: *mut i64) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_val) {
            return code;
        }
        match arith::ediv_i64(x, q) {
            Ok(v) => {
                unsafe {
                    *out_val = v;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `ScaledStiefelDefectSq(s, P)` into `(out_lo, out_hi)` (`i128`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_frob_defect_sq(
    s: i64,
    p_ptr: *const i64,
    d: usize,
    k: usize,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let len = match d.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let p = match unsafe { slice_from_raw(p_ptr, len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match arith::frob_defect_sq(s, p, d, k) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `AlignmentResidualSq(P, Q, z1, z2)` into `(out_lo, out_hi)` (`i128`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_alignment_residual_sq(
    p_ptr: *const i64,
    d1: usize,
    q_ptr: *const i64,
    d2: usize,
    k: usize,
    z1_ptr: *const i64,
    z2_ptr: *const i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let p_len = match d1.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let p = match unsafe { slice_from_raw(p_ptr, p_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z1 = match unsafe { slice_from_raw(z1_ptr, d1) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match arith::alignment_residual_sq(p, d1, q_mat, d2, k, z1, z2) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `NullResidualSq(s, Q, z2)` into `(out_lo, out_hi)` (`i128`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_null_residual_sq(
    s: i64,
    q_ptr: *const i64,
    d2: usize,
    k: usize,
    z2_ptr: *const i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match arith::null_residual_sq(s, q_mat, d2, k, z2) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `singlePassHalfspaceCert(Q, h, tau, eps_align_sq, z2)` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_single_pass_halfspace_cert(
    q_ptr: *const i64,
    d2: usize,
    k: usize,
    h_ptr: *const i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_lo: u64,
    eps_hi: i64,
    z2_ptr: *const i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_align_sq = arith::i128_from_parts(eps_lo, eps_hi);
        match arith::single_pass_halfspace_cert(q_mat, d2, k, h, tau, eps_align_sq, z2) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `polyhedralCert(Q, H, tau, eps_align_sq, z2)` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_polyhedral_cert(
    q_ptr: *const i64,
    d2: usize,
    m: usize,
    k: usize,
    h_mat_ptr: *const i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_lo: u64,
    eps_hi: i64,
    z2_ptr: *const i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo_slice = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi_slice = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo_slice, tau_hi_slice) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_align_sq = arith::i128_from_parts(eps_lo, eps_hi);
        match arith::polyhedral_cert(q_mat, d2, m, k, h_mat, &tau, eps_align_sq, z2) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `saeEncode(D, bias, u)` into `(out_lo_ptr, out_hi_ptr)` of length `m`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_sae_encode(
    d_ptr: *const i64,
    m: usize,
    k: usize,
    bias_lo_ptr: *const u64,
    bias_hi_ptr: *const i64,
    u_lo_ptr: *const u64,
    u_hi_ptr: *const i64,
    out_lo_ptr: *mut u64,
    out_hi_ptr: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let d_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let d_mat = match unsafe { slice_from_raw(d_ptr, d_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let bias_lo = match unsafe { slice_from_raw(bias_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let bias_hi = match unsafe { slice_from_raw(bias_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let u_lo = match unsafe { slice_from_raw(u_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let u_hi = match unsafe { slice_from_raw(u_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_lo = match unsafe { slice_from_raw_mut(out_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_hi = match unsafe { slice_from_raw_mut(out_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let bias = match decode_i128_vec(bias_lo, bias_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let u = match decode_i128_vec(u_lo, u_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        match arith::sae_encode(d_mat, m, k, &bias, &u) {
            Ok(encoded) => {
                for ((dst_lo, dst_hi), val) in out_lo.iter_mut().zip(out_hi.iter_mut()).zip(encoded)
                {
                    let (lo, hi) = arith::i128_to_parts(val);
                    *dst_lo = lo;
                    *dst_hi = hi;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Evaluate `evaluateFirewall(Q, h, s, q, tau, eps_align_sq, eps_null_sq, z2)`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_evaluate_firewall(
    q_ptr: *const i64,
    d2: usize,
    k: usize,
    h_ptr: *const i64,
    s: i64,
    q_step_lo: u64,
    q_step_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_align_lo: u64,
    eps_align_hi: i64,
    eps_null_lo: u64,
    eps_null_hi: i64,
    z2_ptr: *const i64,
    out_decision: *mut i32,
    out_code_lo_ptr: *mut u64,
    out_code_hi_ptr: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_decision) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_code_lo = match unsafe { slice_from_raw_mut(out_code_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_code_hi = match unsafe { slice_from_raw_mut(out_code_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let q_step = arith::i128_from_parts(q_step_lo, q_step_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_align_sq = arith::i128_from_parts(eps_align_lo, eps_align_hi);
        let eps_null_sq = arith::i128_from_parts(eps_null_lo, eps_null_hi);

        match arith::evaluate_firewall(
            q_mat,
            d2,
            k,
            h,
            s,
            q_step,
            tau,
            eps_align_sq,
            eps_null_sq,
            z2,
        ) {
            Ok(FirewallOutcome::PassQuantized(code)) => {
                for ((dst_lo, dst_hi), val) in
                    out_code_lo.iter_mut().zip(out_code_hi.iter_mut()).zip(code)
                {
                    let (lo, hi) = arith::i128_to_parts(val);
                    *dst_lo = lo;
                    *dst_hi = hi;
                }
                unsafe {
                    *out_decision = FIREWALL_PASS_QUANTIZED;
                }
                PLATONIC_OK
            }
            Ok(FirewallOutcome::AbstainMargin) => {
                unsafe {
                    *out_decision = FIREWALL_ABSTAIN_MARGIN;
                }
                PLATONIC_OK
            }
            Ok(FirewallOutcome::RejectNullAnomaly) => {
                unsafe {
                    *out_decision = FIREWALL_REJECT_NULL_ANOMALY;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Self-test probe verifying `std::panic::catch_unwind` maps unwinding panics to `-3`.
#[no_mangle]
pub extern "C" fn platonic_test_catch_unwind(should_panic: i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if should_panic != 0 {
            panic!("intentional test panic inside catch_unwind probe");
        }
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `twoTermSqrtFreeCert(x_sq, y_sq, m_bound)` in exact `[u64; 8]` (`u512`) limb arithmetic.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_two_term_sqrt_free_cert(
    x_sq_lo: u64,
    x_sq_hi: i64,
    y_sq_lo: u64,
    y_sq_hi: i64,
    m_bound_lo: u64,
    m_bound_hi: i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let x_sq = arith::i128_from_parts(x_sq_lo, x_sq_hi);
        let y_sq = arith::i128_from_parts(y_sq_lo, y_sq_hi);
        let m_bound = arith::i128_from_parts(m_bound_lo, m_bound_hi);
        match arith::two_term_sqrt_free_cert_i128(x_sq, y_sq, m_bound) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `WhitenedResidualSq(W, P, Q, z1, z2)` into `(out_lo, out_hi)` (`i128`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_whitened_residual_sq(
    w_ptr: *const i64,
    r: usize,
    p_ptr: *const i64,
    d1: usize,
    q_ptr: *const i64,
    d2: usize,
    k: usize,
    z1_ptr: *const i64,
    z2_ptr: *const i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let p_len = match d1.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let p = match unsafe { slice_from_raw(p_ptr, p_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z1 = match unsafe { slice_from_raw(z1_ptr, d1) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match arith::whitened_residual_sq_i128(w_mat, r, p, d1, q_mat, d2, k, z1, z2) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute `dualDecompResidual(s, W, h, g) = s * h - W^T g` into `(out_lo_ptr, out_hi_ptr)` of length `k`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_dual_decomp_residual(
    s_lo: u64,
    s_hi: i64,
    w_ptr: *const i64,
    r: usize,
    k: usize,
    h_ptr: *const i64,
    g_ptr: *const i64,
    out_lo_ptr: *mut u64,
    out_hi_ptr: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if k == 0 {
            return PLATONIC_ERR_INVALID_ARG;
        }
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_lo = match unsafe { slice_from_raw_mut(out_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_hi = match unsafe { slice_from_raw_mut(out_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s = arith::i128_from_parts(s_lo, s_hi);
        match arith::dual_decomp_residual_i128(s, w_mat, r, k, h, g) {
            Ok(r_h) => {
                for ((dst_lo, dst_hi), val) in out_lo.iter_mut().zip(out_hi.iter_mut()).zip(r_h) {
                    let (lo, hi) = arith::i128_to_parts(val);
                    *dst_lo = lo;
                    *dst_hi = hi;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `mahalanobisHalfspaceCert(Q, W, h, g, s, tau, eps_mah_sq, eps_iso_sq, z2)` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_mahalanobis_halfspace_cert(
    q_ptr: *const i64,
    d2: usize,
    w_ptr: *const i64,
    r: usize,
    k: usize,
    h_ptr: *const i64,
    g_ptr: *const i64,
    s_lo: u64,
    s_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_ptr: *const i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s = arith::i128_from_parts(s_lo, s_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::mahalanobis_halfspace_cert_i128(
            q_mat,
            d2,
            w_mat,
            r,
            k,
            h,
            g,
            s,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            z2,
        ) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `mahalanobisPolyhedralCert(Q, W, H, G, s, tau, eps_mah_sq, eps_iso_sq, z2)` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_mahalanobis_polyhedral_cert(
    q_ptr: *const i64,
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    w_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_mat_ptr: *const i64,
    s_lo: u64,
    s_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_ptr: *const i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_mat = match unsafe { slice_from_raw(g_mat_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s = arith::i128_from_parts(s_lo, s_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::mahalanobis_polyhedral_cert_i128(
            q_mat,
            d2,
            m,
            r,
            k,
            w_mat,
            h_mat,
            g_mat,
            s,
            &tau,
            eps_mah_sq,
            eps_iso_sq,
            z2,
        ) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Contiguous row-major `i64` batch evaluator for `evaluateFirewall`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_evaluate_firewall_i64(
    d2: usize,
    k: usize,
    n_batch: usize,
    q_ptr: *const i64,
    h_ptr: *const i64,
    s: i64,
    step_q: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_align_lo: u64,
    eps_align_hi: i64,
    eps_null_lo: u64,
    eps_null_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_codes_ptr: *mut i64,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let codes_len = match n_batch.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_codes = match unsafe { slice_from_raw_mut(out_codes_ptr, codes_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_align_sq = arith::i128_from_parts(eps_align_lo, eps_align_hi);
        let eps_null_sq = arith::i128_from_parts(eps_null_lo, eps_null_hi);
        match arith::batch_evaluate_firewall_i64(
            d2,
            k,
            n_batch,
            q_flat,
            h,
            s,
            step_q,
            tau,
            eps_align_sq,
            eps_null_sq,
            z2_batch,
            out_tags,
            out_codes,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Contiguous row-major `i64` batch evaluator for `mahalanobisPolyhedralCert`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_mahalanobis_polyhedral_i64(
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    n_batch: usize,
    q_ptr: *const i64,
    w_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_mat_ptr: *const i64,
    s: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_flat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_mat = match unsafe { slice_from_raw(g_mat_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::batch_mahalanobis_polyhedral_i64(
            d2,
            m,
            r,
            k,
            n_batch,
            q_flat,
            w_flat,
            h_mat,
            g_mat,
            s,
            &tau,
            eps_mah_sq,
            eps_iso_sq,
            z2_batch,
            out_tags,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

// ---------------------------------------------------------------------------
// v0.4 FFI Entrypoints: Dual-Shift Firewall, Per-Facet Cones, Taylor Pullback,
//                       `std::thread::scope` Multi-Core Batches, & SHA-256
// ---------------------------------------------------------------------------

/// Compute `InSpanShiftSq(W_span, mu_span, s_span, Q, z2)` into `(*out_lo, *out_hi)`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_in_span_shift_sq(
    w_span_ptr: *const i64,
    r_span: usize,
    k: usize,
    mu_lo_ptr: *const u64,
    mu_hi_ptr: *const i64,
    s_span_lo: u64,
    s_span_hi: i64,
    q_ptr: *const i64,
    d2: usize,
    z2_ptr: *const i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo) {
            return code;
        }
        if let Err(code) = check_mut_ptr(out_hi) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let ws_len = match r_span.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_span = match unsafe { slice_from_raw(w_span_ptr, ws_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_lo = match unsafe { slice_from_raw(mu_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_hi = match unsafe { slice_from_raw(mu_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_span = match decode_i128_vec(mu_lo, mu_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s_span = arith::i128_from_parts(s_span_lo, s_span_hi);
        match arith::in_span_shift_sq_i128(w_span, r_span, k, &mu_span, s_span, q_mat, d2, z2) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Evaluate 4-regime `evaluateDualFirewall` into `*out_tag` (`0..=3`) and `(out_code_lo_ptr, out_code_hi_ptr)`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_evaluate_dual_firewall(
    q_ptr: *const i64,
    d2: usize,
    w_ptr: *const i64,
    r: usize,
    w_span_ptr: *const i64,
    r_span: usize,
    k: usize,
    mu_lo_ptr: *const u64,
    mu_hi_ptr: *const i64,
    h_ptr: *const i64,
    g_ptr: *const i64,
    s: i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    s_span_lo: u64,
    s_span_hi: i64,
    step_q_lo: u64,
    step_q_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    eps_null_lo: u64,
    eps_null_hi: i64,
    eps_span_lo: u64,
    eps_span_hi: i64,
    z2_ptr: *const i64,
    out_tag: *mut i32,
    out_code_lo_ptr: *mut u64,
    out_code_hi_ptr: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_tag) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let ws_len = match r_span.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_span = match unsafe { slice_from_raw(w_span_ptr, ws_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_lo = match unsafe { slice_from_raw(mu_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_hi = match unsafe { slice_from_raw(mu_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_span = match decode_i128_vec(mu_lo, mu_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_code_lo = match unsafe { slice_from_raw_mut(out_code_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_code_hi = match unsafe { slice_from_raw_mut(out_code_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let s_span = arith::i128_from_parts(s_span_lo, s_span_hi);
        let q_step = arith::i128_from_parts(step_q_lo, step_q_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        let eps_null_sq = arith::i128_from_parts(eps_null_lo, eps_null_hi);
        let eps_span_sq = arith::i128_from_parts(eps_span_lo, eps_span_hi);

        match arith::evaluate_dual_firewall_i128(
            q_mat,
            d2,
            w_mat,
            r,
            w_span,
            r_span,
            k,
            &mu_span,
            h,
            g,
            s,
            s_mah,
            s_span,
            q_step,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z2,
        ) {
            Ok(DualFirewallOutcome::PassQuantized(code)) => {
                for ((dst_lo, dst_hi), val) in
                    out_code_lo.iter_mut().zip(out_code_hi.iter_mut()).zip(code)
                {
                    let (lo, hi) = arith::i128_to_parts(val);
                    *dst_lo = lo;
                    *dst_hi = hi;
                }
                unsafe {
                    *out_tag = FIREWALL_PASS_QUANTIZED;
                }
                PLATONIC_OK
            }
            Ok(DualFirewallOutcome::AbstainMargin) => {
                unsafe {
                    *out_tag = FIREWALL_ABSTAIN_MARGIN;
                }
                PLATONIC_OK
            }
            Ok(DualFirewallOutcome::RejectNullAnomaly) => {
                unsafe {
                    *out_tag = FIREWALL_REJECT_NULL_ANOMALY;
                }
                PLATONIC_OK
            }
            Ok(DualFirewallOutcome::RejectInSpanShift) => {
                unsafe {
                    *out_tag = FIREWALL_REJECT_IN_SPAN_SHIFT;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `perFacetMahalanobisCert` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_per_facet_mahalanobis_cert(
    q_ptr: *const i64,
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    w_facets_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_facets_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_facet_lo_ptr: *const u64,
    eps_facet_hi_ptr: *const i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_ptr: *const i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match m.checked_mul(r_f).and_then(|mr| mr.checked_mul(k)) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r_f) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_facets = match unsafe { slice_from_raw(w_facets_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_facets = match unsafe { slice_from_raw(g_facets_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ef_lo = match unsafe { slice_from_raw(eps_facet_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ef_hi = match unsafe { slice_from_raw(eps_facet_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_facet_mah_sq = match decode_i128_vec(ef_lo, ef_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::per_facet_mahalanobis_cert_i128(
            q_mat,
            d2,
            m,
            r_f,
            k,
            w_facets,
            h_mat,
            g_facets,
            s_mah,
            &tau,
            &eps_facet_mah_sq,
            eps_iso_sq,
            z2,
        ) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Decide `taylorSteerMarginCert` into `*out_cert` (`0` or `1`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_taylor_steer_margin_cert(
    m_pull_ptr: *const i64,
    d_in: usize,
    j_mat_ptr: *const i64,
    d_out: usize,
    gamma_w_ptr: *const i64,
    s_rem_lo: u64,
    s_rem_hi: i64,
    alpha_lo: u64,
    alpha_hi: i64,
    base_lo: u64,
    base_hi: i64,
    tau_out_lo: u64,
    tau_out_hi: i64,
    eps_rem_lo: u64,
    eps_rem_hi: i64,
    out_cert: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_cert) {
            return code;
        }
        let m_len = match d_in.checked_mul(d_in) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let j_len = match d_out.checked_mul(d_in) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let m_pull = match unsafe { slice_from_raw(m_pull_ptr, m_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let j_mat = match unsafe { slice_from_raw(j_mat_ptr, j_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let gamma_w = match unsafe { slice_from_raw(gamma_w_ptr, d_out) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s_rem = arith::i128_from_parts(s_rem_lo, s_rem_hi);
        let alpha = arith::i128_from_parts(alpha_lo, alpha_hi);
        let base_readout = arith::i128_from_parts(base_lo, base_hi);
        let tau_out = arith::i128_from_parts(tau_out_lo, tau_out_hi);
        let eps_rem_sq = arith::i128_from_parts(eps_rem_lo, eps_rem_hi);

        match arith::taylor_steer_margin_cert_i128(
            m_pull,
            d_in,
            j_mat,
            d_out,
            gamma_w,
            s_rem,
            alpha,
            base_readout,
            tau_out,
            eps_rem_sq,
        ) {
            Ok(ok) => {
                unsafe {
                    *out_cert = u8::from(ok);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Multi-threaded `std::thread::scope` batch evaluator for 3-regime `evaluateFirewall`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_evaluate_firewall_mt_i64(
    d2: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_ptr: *const i64,
    h_ptr: *const i64,
    s: i64,
    step_q: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_align_lo: u64,
    eps_align_hi: i64,
    eps_null_lo: u64,
    eps_null_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_codes_ptr: *mut i64,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let codes_len = match n_batch.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_codes = match unsafe { slice_from_raw_mut(out_codes_ptr, codes_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_align_sq = arith::i128_from_parts(eps_align_lo, eps_align_hi);
        let eps_null_sq = arith::i128_from_parts(eps_null_lo, eps_null_hi);
        match arith::batch_evaluate_firewall_mt_i64(
            d2,
            k,
            n_batch,
            n_threads,
            q_flat,
            h,
            s,
            step_q,
            tau,
            eps_align_sq,
            eps_null_sq,
            z2_batch,
            out_tags,
            out_codes,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Multi-threaded `std::thread::scope` batch evaluator for 4-regime `evaluateDualFirewall`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_dual_firewall_mt_i64(
    d2: usize,
    r: usize,
    r_span: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_ptr: *const i64,
    w_ptr: *const i64,
    w_span_ptr: *const i64,
    mu_lo_ptr: *const u64,
    mu_hi_ptr: *const i64,
    h_ptr: *const i64,
    g_ptr: *const i64,
    s: i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    s_span_lo: u64,
    s_span_hi: i64,
    step_q_lo: u64,
    step_q_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    eps_null_lo: u64,
    eps_null_hi: i64,
    eps_span_lo: u64,
    eps_span_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_codes_ptr: *mut i64,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let ws_len = match r_span.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let codes_len = match n_batch.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };

        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_flat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_span = match unsafe { slice_from_raw(w_span_ptr, ws_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_lo = match unsafe { slice_from_raw(mu_lo_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_hi = match unsafe { slice_from_raw(mu_hi_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mu_span = match decode_i128_vec(mu_lo, mu_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_codes = match unsafe { slice_from_raw_mut(out_codes_ptr, codes_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let s_span = arith::i128_from_parts(s_span_lo, s_span_hi);
        let step_q = arith::i128_from_parts(step_q_lo, step_q_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        let eps_null_sq = arith::i128_from_parts(eps_null_lo, eps_null_hi);
        let eps_span_sq = arith::i128_from_parts(eps_span_lo, eps_span_hi);

        match arith::batch_dual_firewall_mt_i64(
            d2,
            r,
            r_span,
            k,
            n_batch,
            n_threads,
            q_flat,
            w_flat,
            w_span,
            &mu_span,
            h,
            g,
            s,
            s_mah,
            s_span,
            step_q,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z2_batch,
            out_tags,
            out_codes,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Multi-threaded `std::thread::scope` batch evaluator for `perFacetMahalanobisCert`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_per_facet_mahalanobis_mt_i64(
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_ptr: *const i64,
    w_facets_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_facets_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_facet_lo_ptr: *const u64,
    eps_facet_hi_ptr: *const i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match m.checked_mul(r_f).and_then(|mr| mr.checked_mul(k)) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r_f) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };

        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_facets = match unsafe { slice_from_raw(w_facets_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_facets = match unsafe { slice_from_raw(g_facets_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ef_lo = match unsafe { slice_from_raw(eps_facet_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ef_hi = match unsafe { slice_from_raw(eps_facet_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_facet_mah_sq = match decode_i128_vec(ef_lo, ef_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::batch_per_facet_mahalanobis_mt_i64(
            d2,
            m,
            r_f,
            k,
            n_batch,
            n_threads,
            q_flat,
            w_facets,
            h_mat,
            g_facets,
            s_mah,
            &tau,
            &eps_facet_mah_sq,
            eps_iso_sq,
            z2_batch,
            out_tags,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute FIPS 180-4 SHA-256 (this crate's own implementation, not independently audited) into `out_digest_ptr` (32 bytes).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_sha256(
    data_ptr: *const u8,
    data_len: usize,
    out_digest_ptr: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let data = match unsafe { slice_from_raw(data_ptr, data_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_digest = match unsafe { slice_from_raw_mut(out_digest_ptr, 32) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let digest = receipt::sha256_bytes(data);
        out_digest.copy_from_slice(&digest);
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Compute FIPS 180-4 SHA-512 (this crate's own implementation, not independently audited) into `out_digest_ptr` (64 bytes).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_sha512(
    data_ptr: *const u8,
    data_len: usize,
    out_digest_ptr: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let data = match unsafe { slice_from_raw(data_ptr, data_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_digest = match unsafe { slice_from_raw_mut(out_digest_ptr, 64) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let digest = ed25519::sha512_bytes(data);
        out_digest.copy_from_slice(&digest);
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Derive canonical 32-byte RFC 8032 Ed25519 public key from a 32-byte seed.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_ed25519_pubkey_from_seed(
    seed_ptr: *const u8,
    out_pubkey_ptr: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let seed_slice = match unsafe { slice_from_raw(seed_ptr, 32) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_pubkey = match unsafe { slice_from_raw_mut(out_pubkey_ptr, 32) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mut seed = [0_u8; 32];
        seed.copy_from_slice(seed_slice);
        let pubkey = ed25519::ed25519_pubkey_from_seed(&seed);
        out_pubkey.copy_from_slice(&pubkey);
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Deterministically sign `(msg_ptr, msg_len)` with a 32-byte RFC 8032 Ed25519 seed into `out_sig_ptr` (64 bytes). Not constant time; secrets are not erased.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_ed25519_sign(
    seed_ptr: *const u8,
    msg_ptr: *const u8,
    msg_len: usize,
    out_sig_ptr: *mut u8,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let seed_slice = match unsafe { slice_from_raw(seed_ptr, 32) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let msg = match unsafe { slice_from_raw(msg_ptr, msg_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_sig = match unsafe { slice_from_raw_mut(out_sig_ptr, 64) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mut seed = [0_u8; 32];
        seed.copy_from_slice(seed_slice);
        let sig = ed25519::ed25519_sign(&seed, msg);
        out_sig.copy_from_slice(&sig);
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Verify a 64-byte RFC 8032 Ed25519 signature (cofactorless equation, `S < L`, canonical `A` and `R`, small-order `A` rejected) into `*out_ok` (`1` or `0`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_ed25519_verify_strict(
    pubkey_ptr: *const u8,
    msg_ptr: *const u8,
    msg_len: usize,
    sig_ptr: *const u8,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let pk_slice = match unsafe { slice_from_raw(pubkey_ptr, 32) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let msg = match unsafe { slice_from_raw(msg_ptr, msg_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let sig_slice = match unsafe { slice_from_raw(sig_ptr, 64) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let mut pk = [0_u8; 32];
        pk.copy_from_slice(pk_slice);
        let mut sig = [0_u8; 64];
        sig.copy_from_slice(sig_slice);
        let ok = ed25519::ed25519_verify_strict(&pk, msg, &sig);
        unsafe {
            *out_ok = i32::from(ok);
        }
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Exact integer `aciStep` (`i128`) over `(gamma, p_alpha, q_alpha, theta, score)`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_aci_step(
    gamma_lo: u64,
    gamma_hi: i64,
    p_lo: u64,
    p_hi: i64,
    q_lo: u64,
    q_hi: i64,
    theta_lo: u64,
    theta_hi: i64,
    score_lo: u64,
    score_hi: i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let gamma = arith::i128_from_parts(gamma_lo, gamma_hi);
        let p_alpha = arith::i128_from_parts(p_lo, p_hi);
        let q_alpha = arith::i128_from_parts(q_lo, q_hi);
        let theta = arith::i128_from_parts(theta_lo, theta_hi);
        let score = arith::i128_from_parts(score_lo, score_hi);
        match arith::aci_step_i128(gamma, p_alpha, q_alpha, theta, score) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Exact integer `aciStepClamped` (`i128`) projecting `aciStep` onto `[theta_min, theta_max]`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_aci_step_clamped(
    tmin_lo: u64,
    tmin_hi: i64,
    tmax_lo: u64,
    tmax_hi: i64,
    gamma_lo: u64,
    gamma_hi: i64,
    p_lo: u64,
    p_hi: i64,
    q_lo: u64,
    q_hi: i64,
    theta_lo: u64,
    theta_hi: i64,
    score_lo: u64,
    score_hi: i64,
    out_lo: *mut u64,
    out_hi: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_lo).and_then(|()| check_mut_ptr(out_hi)) {
            return code;
        }
        let theta_min = arith::i128_from_parts(tmin_lo, tmin_hi);
        let theta_max = arith::i128_from_parts(tmax_lo, tmax_hi);
        let gamma = arith::i128_from_parts(gamma_lo, gamma_hi);
        let p_alpha = arith::i128_from_parts(p_lo, p_hi);
        let q_alpha = arith::i128_from_parts(q_lo, q_hi);
        let theta = arith::i128_from_parts(theta_lo, theta_hi);
        let score = arith::i128_from_parts(score_lo, score_hi);
        match arith::aci_step_clamped_i128(
            theta_min, theta_max, gamma, p_alpha, q_alpha, theta, score,
        ) {
            Ok(val) => match unsafe { write_i128_out(out_lo, out_hi, val) } {
                Ok(()) => PLATONIC_OK,
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Sequential integer ACI stream evaluator over `scores: &[i64]`.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_aci_run_stream_i64(
    theta0_lo: u64,
    theta0_hi: i64,
    use_clamp: i32,
    tmin_lo: u64,
    tmin_hi: i64,
    tmax_lo: u64,
    tmax_hi: i64,
    gamma_lo: u64,
    gamma_hi: i64,
    p_lo: u64,
    p_hi: i64,
    q_lo: u64,
    q_hi: i64,
    scores_ptr: *const i64,
    n_steps: usize,
    out_post_ptr: *mut i64,
    out_final_lo: *mut u64,
    out_final_hi: *mut i64,
    out_err_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_final_lo)
            .and_then(|()| check_mut_ptr(out_final_hi))
            .and_then(|()| check_mut_ptr(out_err_count))
        {
            return code;
        }
        if use_clamp != 0 && use_clamp != 1 {
            return PLATONIC_ERR_INVALID_ARG;
        }
        let scores = match unsafe { slice_from_raw(scores_ptr, n_steps) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_post = match unsafe { slice_from_raw_mut(out_post_ptr, n_steps) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let theta0 = arith::i128_from_parts(theta0_lo, theta0_hi);
        let theta_min = arith::i128_from_parts(tmin_lo, tmin_hi);
        let theta_max = arith::i128_from_parts(tmax_lo, tmax_hi);
        let gamma = arith::i128_from_parts(gamma_lo, gamma_hi);
        let p_alpha = arith::i128_from_parts(p_lo, p_hi);
        let q_alpha = arith::i128_from_parts(q_lo, q_hi);
        match arith::aci_run_stream_i64(
            theta0,
            use_clamp == 1,
            theta_min,
            theta_max,
            gamma,
            p_alpha,
            q_alpha,
            scores,
            out_post,
        ) {
            Ok((final_th, errs)) => match unsafe {
                write_i128_out(out_final_lo, out_final_hi, final_th)
            } {
                Ok(()) => {
                    unsafe {
                        *out_err_count = errs;
                    }
                    PLATONIC_OK
                }
                Err(code) => code,
            },
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Active-support sparse wide-cone certificate (`sparseActiveConeCert`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_sparse_active_cone_cert(
    active_mask_ptr: *const u8,
    q_ptr: *const i64,
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    w_facets_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_facets_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_active_lo_ptr: *const u64,
    eps_active_hi_ptr: *const i64,
    eps_dead_lo_ptr: *const u64,
    eps_dead_hi_ptr: *const i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_ptr: *const i64,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match m.checked_mul(r_f).and_then(|mr| mr.checked_mul(k)) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r_f) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };

        let active_mask = match unsafe { slice_from_raw(active_mask_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_facets = match unsafe { slice_from_raw(w_facets_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_facets = match unsafe { slice_from_raw(g_facets_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ea_lo = match unsafe { slice_from_raw(eps_active_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ea_hi = match unsafe { slice_from_raw(eps_active_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_active = match decode_i128_vec(ea_lo, ea_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ed_lo = match unsafe { slice_from_raw(eps_dead_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ed_hi = match unsafe { slice_from_raw(eps_dead_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_dead = match decode_i128_vec(ed_lo, ed_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::sparse_active_cone_cert_i128(
            active_mask,
            q_mat,
            d2,
            m,
            r_f,
            k,
            w_facets,
            h_mat,
            g_facets,
            s_mah,
            &tau,
            &eps_active,
            &eps_dead,
            eps_iso_sq,
            z2,
        ) {
            Ok(b) => {
                unsafe {
                    *out_ok = i32::from(b);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Multi-threaded `std::thread::scope` batch evaluator for `sparseActiveConeCert` (`m = 256`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_sparse_active_cone_mt_i64(
    active_mask_ptr: *const u8,
    d2: usize,
    m: usize,
    r_f: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_ptr: *const i64,
    w_facets_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_facets_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_active_lo_ptr: *const u64,
    eps_active_hi_ptr: *const i64,
    eps_dead_lo_ptr: *const u64,
    eps_dead_hi_ptr: *const i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) if n > 0 => n,
            _ => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match m.checked_mul(r_f).and_then(|mr| mr.checked_mul(k)) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r_f) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };

        let active_mask = match unsafe { slice_from_raw(active_mask_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_facets = match unsafe { slice_from_raw(w_facets_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_facets = match unsafe { slice_from_raw(g_facets_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ea_lo = match unsafe { slice_from_raw(eps_active_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ea_hi = match unsafe { slice_from_raw(eps_active_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_active = match decode_i128_vec(ea_lo, ea_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let ed_lo = match unsafe { slice_from_raw(eps_dead_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let ed_hi = match unsafe { slice_from_raw(eps_dead_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let eps_dead = match decode_i128_vec(ed_lo, ed_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::batch_sparse_active_cone_mt_i64(
            active_mask,
            d2,
            m,
            r_f,
            k,
            n_batch,
            n_threads,
            q_flat,
            w_facets,
            h_mat,
            g_facets,
            s_mah,
            &tau,
            &eps_active,
            &eps_dead,
            eps_iso_sq,
            z2_batch,
            out_tags,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Exact integer coordinate clamp `min(bound, max(-bound, x))` (`Platonic.OutlierMoE.clipCoord`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_clip_coord_i64(bound: i64, x: i64, out_val: *mut i64) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_val) {
            return code;
        }
        unsafe {
            *out_val = arith::clip_coord_i64(bound, x);
        }
        PLATONIC_OK
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Coordinatewise massive-activation outlier clipping (`Platonic.OutlierMoE.clipVecOutliers`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_clip_vec_outliers_i64(
    clip_bounds_ptr: *const i64,
    z_ptr: *const i64,
    len: usize,
    out_ptr: *mut i64,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        let clip_bounds = match unsafe { slice_from_raw(clip_bounds_ptr, len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z = match unsafe { slice_from_raw(z_ptr, len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out = match unsafe { slice_from_raw_mut(out_ptr, len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        match arith::clip_vec_outliers_i64(clip_bounds, z, out) {
            Ok(()) => PLATONIC_OK,
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Order of two MoE router logits (`Platonic.OutlierMoE.moeRouterMarginCert`). It fixes the whole
/// top-`k` set only if `router_lip_sq` covers every pair of a selected and an unselected expert.
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_moe_router_margin_cert(
    logit_k_lo: u64,
    logit_k_hi: i64,
    logit_k1_lo: u64,
    logit_k1_hi: i64,
    lip_lo: u64,
    lip_hi: i64,
    step_lo: u64,
    step_hi: i64,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let lk = arith::i128_from_parts(logit_k_lo, logit_k_hi);
        let lk1 = arith::i128_from_parts(logit_k1_lo, logit_k1_hi);
        let lip = arith::i128_from_parts(lip_lo, lip_hi);
        let step = arith::i128_from_parts(step_lo, step_hi);
        match arith::moe_router_margin_cert_i128(lk, lk1, lip, step) {
            Ok(flag) => {
                unsafe {
                    *out_ok = i32::from(flag);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Piecewise smooth MoE Taylor target margin certificate (`Platonic.OutlierMoE.moePiecewiseTaylorCert`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_moe_piecewise_taylor_cert(
    logit_k_lo: u64,
    logit_k_hi: i64,
    logit_k1_lo: u64,
    logit_k1_hi: i64,
    lip_lo: u64,
    lip_hi: i64,
    step_lo: u64,
    step_hi: i64,
    margin_lo: u64,
    margin_hi: i64,
    gain_lo: u64,
    gain_hi: i64,
    slin_lo: u64,
    slin_hi: i64,
    erem_lo: u64,
    erem_hi: i64,
    nu_lo: u64,
    nu_hi: i64,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let lk = arith::i128_from_parts(logit_k_lo, logit_k_hi);
        let lk1 = arith::i128_from_parts(logit_k1_lo, logit_k1_hi);
        let lip = arith::i128_from_parts(lip_lo, lip_hi);
        let step = arith::i128_from_parts(step_lo, step_hi);
        let m = arith::i128_from_parts(margin_lo, margin_hi);
        let g = arith::i128_from_parts(gain_lo, gain_hi);
        let sl = arith::i128_from_parts(slin_lo, slin_hi);
        let er = arith::i128_from_parts(erem_lo, erem_hi);
        let nu = arith::i128_from_parts(nu_lo, nu_hi);
        match arith::moe_piecewise_taylor_cert_i128(lk, lk1, lip, step, m, g, sl, er, nu) {
            Ok(flag) => {
                unsafe {
                    *out_ok = i32::from(flag);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Hub-to-spoke Mahalanobis transport certificate (`Platonic.HubSwitchboard.hubSpokeTransportCert`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_hub_spoke_transport_cert(
    q_dst_ptr: *const i64,
    d_dst: usize,
    w_ptr: *const i64,
    r: usize,
    k_hub: usize,
    h_ptr: *const i64,
    g_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_comb_iso_lo: u64,
    eps_comb_iso_hi: i64,
    z_dst_ptr: *const i64,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let q_len = match d_dst.checked_mul(k_hub) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k_hub) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let q_dst = match unsafe { slice_from_raw(q_dst_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k_hub) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z_dst = match unsafe { slice_from_raw(z_dst_ptr, d_dst) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_comb_iso_sq = arith::i128_from_parts(eps_comb_iso_lo, eps_comb_iso_hi);
        match arith::hub_spoke_transport_cert_i128(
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
            eps_comb_iso_sq,
            z_dst,
        ) {
            Ok(flag) => {
                unsafe {
                    *out_ok = i32::from(flag);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Outlier-gated Mahalanobis halfspace certificate (`Platonic.OutlierMoE.outlierGatedMahalanobisCert`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_outlier_gated_mahalanobis_cert(
    clip_bounds_ptr: *const i64,
    q_ptr: *const i64,
    d2: usize,
    w_ptr: *const i64,
    r: usize,
    k: usize,
    h_ptr: *const i64,
    g_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo: u64,
    tau_hi: i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_ptr: *const i64,
    out_ok: *mut i32,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_ok) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let clip_bounds = match unsafe { slice_from_raw(clip_bounds_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_mat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_mat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h = match unsafe { slice_from_raw(h_ptr, k) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g = match unsafe { slice_from_raw(g_ptr, r) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let z2 = match unsafe { slice_from_raw(z2_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let tau = arith::i128_from_parts(tau_lo, tau_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);
        match arith::outlier_gated_mahalanobis_cert_i128(
            clip_bounds,
            q_mat,
            d2,
            w_mat,
            r,
            k,
            h,
            g,
            s_mah,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            z2,
        ) {
            Ok(flag) => {
                unsafe {
                    *out_ok = i32::from(flag);
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

/// Multi-threaded `std::thread::scope` batch evaluator for `outlierGatedMahalanobisCert` (`d2 = 8192`).
///
/// # Safety
/// Every pointer must meet the memory preconditions at the top of this file.
#[no_mangle]
pub unsafe extern "C" fn platonic_batch_outlier_gated_mahalanobis_mt(
    clip_bounds_ptr: *const i64,
    d2: usize,
    m: usize,
    r: usize,
    k: usize,
    n_batch: usize,
    n_threads: usize,
    q_ptr: *const i64,
    w_ptr: *const i64,
    h_mat_ptr: *const i64,
    g_mat_ptr: *const i64,
    s_mah_lo: u64,
    s_mah_hi: i64,
    tau_lo_ptr: *const u64,
    tau_hi_ptr: *const i64,
    eps_mah_lo: u64,
    eps_mah_hi: i64,
    eps_iso_lo: u64,
    eps_iso_hi: i64,
    z2_batch_ptr: *const i64,
    out_tags_ptr: *mut i32,
    out_fast_count: *mut usize,
) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| -> i32 {
        if let Err(code) = check_mut_ptr(out_fast_count) {
            return code;
        }
        let q_len = match d2.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let w_len = match r.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let h_len = match m.checked_mul(k) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let g_len = match m.checked_mul(r) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };
        let z_len = match n_batch.checked_mul(d2) {
            Some(n) => n,
            None => return PLATONIC_ERR_INVALID_ARG,
        };

        let clip_bounds = match unsafe { slice_from_raw(clip_bounds_ptr, d2) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let q_flat = match unsafe { slice_from_raw(q_ptr, q_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let w_flat = match unsafe { slice_from_raw(w_ptr, w_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let h_mat = match unsafe { slice_from_raw(h_mat_ptr, h_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let g_mat = match unsafe { slice_from_raw(g_mat_ptr, g_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_lo = match unsafe { slice_from_raw(tau_lo_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau_hi = match unsafe { slice_from_raw(tau_hi_ptr, m) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let tau = match decode_i128_vec(tau_lo, tau_hi) {
            Ok(v) => v,
            Err(code) => return code,
        };
        let z2_batch = match unsafe { slice_from_raw(z2_batch_ptr, z_len) } {
            Ok(s) => s,
            Err(code) => return code,
        };
        let out_tags = match unsafe { slice_from_raw_mut(out_tags_ptr, n_batch) } {
            Ok(s) => s,
            Err(code) => return code,
        };

        let s_mah = arith::i128_from_parts(s_mah_lo, s_mah_hi);
        let eps_mah_sq = arith::i128_from_parts(eps_mah_lo, eps_mah_hi);
        let eps_iso_sq = arith::i128_from_parts(eps_iso_lo, eps_iso_hi);

        match arith::batch_outlier_gated_mahalanobis_mt_i64(
            clip_bounds,
            d2,
            m,
            r,
            k,
            n_batch,
            n_threads,
            q_flat,
            w_flat,
            h_mat,
            g_mat,
            s_mah,
            &tau,
            eps_mah_sq,
            eps_iso_sq,
            z2_batch,
            out_tags,
        ) {
            Ok(fast_cnt) => {
                unsafe {
                    *out_fast_count = fast_cnt;
                }
                PLATONIC_OK
            }
            Err(e) => map_err(e),
        }
    })) {
        Ok(code) => code,
        Err(_) => PLATONIC_ERR_PANIC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ffi_catch_unwind_and_null_guards() {
        assert_eq!(platonic_test_catch_unwind(0), PLATONIC_OK);
        assert_eq!(platonic_test_catch_unwind(1), PLATONIC_ERR_PANIC);

        let mut out_val = 0_i64;
        assert_eq!(unsafe { platonic_ediv_i64(-5, 4, &mut out_val) }, PLATONIC_OK);
        assert_eq!(out_val, -2);
        assert_eq!(
            unsafe { platonic_ediv_i64(-5, 0, &mut out_val) },
            PLATONIC_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { platonic_ediv_i64(-5, 4, core::ptr::null_mut()) },
            PLATONIC_ERR_INVALID_ARG
        );

        let mut lo = 0_u64;
        let mut hi = 0_i64;
        assert_eq!(
            unsafe { platonic_frob_defect_sq(1, core::ptr::null(), 2, 2, &mut lo, &mut hi) },
            PLATONIC_ERR_INVALID_ARG
        );

        let msg = b"abc";
        let mut digest = [0_u8; 32];
        assert_eq!(
            unsafe { platonic_sha256(msg.as_ptr(), msg.len(), digest.as_mut_ptr()) },
            PLATONIC_OK
        );
        assert_eq!(
            receipt::hex_encode_32(&digest),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            unsafe { platonic_sha256(msg.as_ptr(), msg.len(), core::ptr::null_mut()) },
            PLATONIC_ERR_INVALID_ARG
        );

        // RFC 8032 FFI round-trip + S+L malleability rejection
        let seed = [0x11_u8; 32];
        let mut pk = [0_u8; 32];
        let mut sig = [0_u8; 64];
        let mut ok_flag = -1_i32;
        assert_eq!(
            unsafe { platonic_ed25519_pubkey_from_seed(seed.as_ptr(), pk.as_mut_ptr()) },
            PLATONIC_OK
        );
        assert_eq!(
            unsafe { platonic_ed25519_sign(seed.as_ptr(), msg.as_ptr(), msg.len(), sig.as_mut_ptr()) },
            PLATONIC_OK
        );
        assert_eq!(
            unsafe {
                platonic_ed25519_verify_strict(
                    pk.as_ptr(),
                    msg.as_ptr(),
                    msg.len(),
                    sig.as_ptr(),
                    &mut ok_flag
                )
            },
            PLATONIC_OK
        );
        assert_eq!(ok_flag, 1);
        let mal = ed25519::make_malleable_sig_s_plus_l(&sig);
        assert_eq!(
            unsafe {
                platonic_ed25519_verify_strict(
                    pk.as_ptr(),
                    msg.as_ptr(),
                    msg.len(),
                    mal.as_ptr(),
                    &mut ok_flag
                )
            },
            PLATONIC_OK
        );
        assert_eq!(ok_flag, 0);
    }
}
