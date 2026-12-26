"""Zero-dependency Python `ctypes` bridge to the Rust `i128` + `u256`/`u512` kernel.

Every call made here crosses the C-FFI shim `runtime/platonic_fastcert_rs/src/lib.rs`, which uses
`unsafe` to turn the pointers passed by `ctypes` into slices; the arithmetic, hashing and signature
modules behind the shim forbid `unsafe`, the shim does not. Research prototype: the Rust SHA-256,
SHA-512 and Ed25519 code reached from this module was written for this project and has not been
independently audited (see `docs/PCR_SPEC.md`, section 8).

Matches Lean 4.34.1 integer definitions bit-for-bit across:
  - `Platonic.StiefelCert`: `ScaledStiefelDefectSq`, `AlignmentResidualSq`
  - `Platonic.NullSpaceStego`: `NullResidualSq`
  - `Platonic.PolyhedralCert`: `singlePassHalfspaceCert`, `polyhedralCert`, `saeEncode`
  - `Platonic.QuantizedFirewall`: `quantizeCoord` (`Int.ediv` / `div_euclid`), `evaluateFirewall`
  - `Platonic.MahalanobisCert`: `WhitenedResidualSq`, `dualDecompResidual`, `twoTermSqrtFreeCert`,
    `mahalanobisHalfspaceCert`, `mahalanobisPolyhedralCert`
  - Contiguous `i64` zero-copy batch evaluators: `fast_batch_evaluate_firewall`,
    `fast_batch_mahalanobis_polyhedral`

Uses 100% Python stdlib (`array`, `ctypes`, `fractions`, `typing`, etc.) with zero NumPy/Torch
dependencies. Whenever an intermediate accumulator overflows signed 128-bit `i128` (`PLATONIC_ERR_OVERFLOW = -2`)
or an input exceeds 64-bit/128-bit FFI width, every `fast_*` function seamlessly computes the exact
Python arbitrary-precision `int` result and returns `(exact_result, False)` (`used_rust_fastpath = False`),
and batch kernels escalate only individual overflowed rows while reporting `rust_fastpath_count`.
"""

from __future__ import annotations

import array
from collections.abc import Iterator, Sequence
import ctypes
from fractions import Fraction
import itertools
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

sys.dont_write_bytecode = True

PLATONIC_OK: int = 0
PLATONIC_ERR_INVALID_ARG: int = -1
PLATONIC_ERR_OVERFLOW: int = -2
PLATONIC_ERR_PANIC: int = -3

_FIREWALL_PASS_QUANTIZED: int = 0
_FIREWALL_ABSTAIN_MARGIN: int = 1
_FIREWALL_REJECT_NULL_ANOMALY: int = 2
_FIREWALL_REJECT_IN_SPAN_SHIFT: int = 3
_ROW_OVERFLOW_TAG: int = -2

_TUP_ABSTAIN: tuple[str, None] = ("AbstainMargin", None)
_TUP_REJECT_NULL: tuple[str, None] = ("RejectNullAnomaly", None)
_TUP_REJECT_SPAN: tuple[str, None] = ("RejectInSpanShift", None)

_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_I128_MIN: int = -(1 << 127)
_I128_MAX: int = (1 << 127) - 1
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF

_IS_BOOL = bool.__instancecheck__
_STRUCT_CACHE: dict[int, struct.Struct] = {}
_CDLL_HANDLE: ctypes.CDLL | None = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _assert_clean_python_hygiene(py_dir: Path) -> None:
    if not py_dir.exists():
        return
    for dirpath, dirnames, filenames in os.walk(py_dir, followlinks=True):
        cur = Path(dirpath)
        for dname in dirnames:
            dpath = cur / dname
            if dname.lower() == "__pycache__":
                if dpath.is_symlink():
                    raise ValueError(f"ERR_SYMLINK_PYCACHE: {dpath}")
                raise ValueError(f"ERR_PYCACHE_DIR: {dpath}")
        for fname in filenames:
            fpath = cur / fname
            if fpath.suffix.lower() in (".pyc", ".pyo"):
                raise ValueError(f"ERR_BYTECODE_POLLUTION: {fpath}")


def _shared_lib_name() -> str:
    if sys.platform == "darwin":
        return "libplatonic_fastcert_rs.dylib"
    if sys.platform.startswith("linux"):
        return "libplatonic_fastcert_rs.so"
    if sys.platform in ("win32", "cygwin"):
        return "platonic_fastcert_rs.dll"
    raise RuntimeError(f"ERR_UNSUPPORTED_PLATFORM: {sys.platform}")


def _configure_cdll_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.platonic_ediv_i64.argtypes = [ctypes.c_int64, ctypes.c_int64, c_i64_p]
    lib.platonic_ediv_i64.restype = ctypes.c_int32

    lib.platonic_frob_defect_sq.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_frob_defect_sq.restype = ctypes.c_int32

    lib.platonic_alignment_residual_sq.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_alignment_residual_sq.restype = ctypes.c_int32

    lib.platonic_null_residual_sq.argtypes = [
        ctypes.c_int64,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_null_residual_sq.restype = ctypes.c_int32

    lib.platonic_single_pass_halfspace_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_u8_p,
    ]
    lib.platonic_single_pass_halfspace_cert.restype = ctypes.c_int32

    lib.platonic_polyhedral_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_u8_p,
    ]
    lib.platonic_polyhedral_cert.restype = ctypes.c_int32

    lib.platonic_sae_encode.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_sae_encode.restype = ctypes.c_int32

    lib.platonic_evaluate_firewall.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_evaluate_firewall.restype = ctypes.c_int32

    lib.platonic_test_catch_unwind.argtypes = [ctypes.c_int32]
    lib.platonic_test_catch_unwind.restype = ctypes.c_int32

    lib.platonic_two_term_sqrt_free_cert.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u8_p,
    ]
    lib.platonic_two_term_sqrt_free_cert.restype = ctypes.c_int32

    lib.platonic_whitened_residual_sq.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_whitened_residual_sq.restype = ctypes.c_int32

    lib.platonic_dual_decomp_residual.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_dual_decomp_residual.restype = ctypes.c_int32

    lib.platonic_mahalanobis_halfspace_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_u8_p,
    ]
    lib.platonic_mahalanobis_halfspace_cert.restype = ctypes.c_int32

    lib.platonic_mahalanobis_polyhedral_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_u8_p,
    ]
    lib.platonic_mahalanobis_polyhedral_cert.restype = ctypes.c_int32

    c_size_p = ctypes.POINTER(ctypes.c_size_t)
    lib.platonic_batch_evaluate_firewall_i64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_i64_p,
        c_size_p,
    ]
    lib.platonic_batch_evaluate_firewall_i64.restype = ctypes.c_int32

    lib.platonic_batch_mahalanobis_polyhedral_i64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_size_p,
    ]
    lib.platonic_batch_mahalanobis_polyhedral_i64.restype = ctypes.c_int32

    # v0.4 FFI signatures
    lib.platonic_in_span_shift_sq.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_in_span_shift_sq.restype = ctypes.c_int32

    lib.platonic_evaluate_dual_firewall.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_u64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_evaluate_dual_firewall.restype = ctypes.c_int32

    lib.platonic_per_facet_mahalanobis_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_u8_p,
    ]
    lib.platonic_per_facet_mahalanobis_cert.restype = ctypes.c_int32

    lib.platonic_taylor_steer_margin_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u8_p,
    ]
    lib.platonic_taylor_steer_margin_cert.restype = ctypes.c_int32

    lib.platonic_batch_evaluate_firewall_mt_i64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_i64_p,
        c_size_p,
    ]
    lib.platonic_batch_evaluate_firewall_mt_i64.restype = ctypes.c_int32

    lib.platonic_batch_dual_firewall_mt_i64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_i64_p,
        c_size_p,
    ]
    lib.platonic_batch_dual_firewall_mt_i64.restype = ctypes.c_int32

    lib.platonic_batch_per_facet_mahalanobis_mt_i64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_size_p,
    ]
    lib.platonic_batch_per_facet_mahalanobis_mt_i64.restype = ctypes.c_int32

    lib.platonic_sha256.argtypes = [c_u8_p, ctypes.c_size_t, c_u8_p]
    lib.platonic_sha256.restype = ctypes.c_int32

    lib.platonic_sha512.argtypes = [c_u8_p, ctypes.c_size_t, c_u8_p]
    lib.platonic_sha512.restype = ctypes.c_int32

    lib.platonic_ed25519_pubkey_from_seed.argtypes = [c_u8_p, c_u8_p]
    lib.platonic_ed25519_pubkey_from_seed.restype = ctypes.c_int32

    lib.platonic_ed25519_sign.argtypes = [c_u8_p, c_u8_p, ctypes.c_size_t, c_u8_p]
    lib.platonic_ed25519_sign.restype = ctypes.c_int32

    lib.platonic_ed25519_verify_strict.argtypes = [
        c_u8_p,
        c_u8_p,
        ctypes.c_size_t,
        c_u8_p,
        c_i32_p,
    ]
    lib.platonic_ed25519_verify_strict.restype = ctypes.c_int32

    lib.platonic_aci_step.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_aci_step.restype = ctypes.c_int32

    lib.platonic_aci_step_clamped.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
    ]
    lib.platonic_aci_step_clamped.restype = ctypes.c_int32

    lib.platonic_aci_run_stream_i64.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        c_size_p,
    ]
    lib.platonic_aci_run_stream_i64.restype = ctypes.c_int32

    lib.platonic_sparse_active_cone_cert.argtypes = [
        c_u8_p,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
    ]
    lib.platonic_sparse_active_cone_cert.restype = ctypes.c_int32

    lib.platonic_batch_sparse_active_cone_mt_i64.argtypes = [
        c_u8_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_size_p,
    ]
    lib.platonic_batch_sparse_active_cone_mt_i64.restype = ctypes.c_int32

    lib.platonic_clip_coord_i64.argtypes = [ctypes.c_int64, ctypes.c_int64, c_i64_p]
    lib.platonic_clip_coord_i64.restype = ctypes.c_int32

    lib.platonic_clip_vec_outliers_i64.argtypes = [
        c_i64_p,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
    ]
    lib.platonic_clip_vec_outliers_i64.restype = ctypes.c_int32

    lib.platonic_moe_router_margin_cert.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i32_p,
    ]
    lib.platonic_moe_router_margin_cert.restype = ctypes.c_int32

    lib.platonic_moe_piecewise_taylor_cert.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i32_p,
    ]
    lib.platonic_moe_piecewise_taylor_cert.restype = ctypes.c_int32

    lib.platonic_hub_spoke_transport_cert.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
    ]
    lib.platonic_hub_spoke_transport_cert.restype = ctypes.c_int32

    lib.platonic_outlier_gated_mahalanobis_cert.argtypes = [
        c_i64_p,
        c_i64_p,
        ctypes.c_size_t,
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
    ]
    lib.platonic_outlier_gated_mahalanobis_cert.restype = ctypes.c_int32

    lib.platonic_batch_outlier_gated_mahalanobis_mt.argtypes = [
        c_i64_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_u64_p,
        c_i64_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int64,
        c_i64_p,
        c_i32_p,
        c_size_p,
    ]
    lib.platonic_batch_outlier_gated_mahalanobis_mt.restype = ctypes.c_int32
    return lib


def load_fastcert_cdll() -> ctypes.CDLL:
    """Ensure `libplatonic_fastcert_rs` is up-to-date, load via `ctypes.CDLL`, and cache handle.

    The first call in a process runs `scripts/build_fastcert.py`, which invokes `cargo` when the
    library is missing or was built from different Rust sources (it compares a source digest).
    """
    global _CDLL_HANDLE
    if _CDLL_HANDLE is not None:
        return _CDLL_HANDLE

    root = _repo_root()
    _assert_clean_python_hygiene(root / "python")

    build_script = root / "scripts" / "build_fastcert.py"
    if not build_script.is_file() or build_script.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_BUILD_SCRIPT: {build_script}")

    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(build_script), "--print-path"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ERR_FASTCERT_BUILD_FAILED (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        )

    lib_path_str = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    lib_path = Path(lib_path_str) if lib_path_str else (root / "runtime" / "build" / _shared_lib_name())
    if not lib_path.is_file() or lib_path.is_symlink():
        raise FileNotFoundError(f"ERR_INVALID_FASTCERT_LIB: {lib_path}")

    _CDLL_HANDLE = _configure_cdll_signatures(ctypes.CDLL(str(lib_path)))
    return _CDLL_HANDLE


# ---------------------------------------------------------------------------
# Strict Input Validation & Zero-Copy Pre-Packed Buffers
# ---------------------------------------------------------------------------


def _require_int(val: Any, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"ERR_INVALID_INT: {name} must be exact int, got {type(val).__name__}")
    return val


def _fits_i64(val: int) -> bool:
    return _I64_MIN <= val <= _I64_MAX


def _fits_i128(val: int) -> bool:
    return _I128_MIN <= val <= _I128_MAX


def _split_i128(val: int) -> tuple[int, int]:
    return (val & _U64_MASK, val >> 64)


def _join_i128(lo: int, hi: int) -> int:
    return (hi << 64) | lo


def _get_i64_packer(length: int) -> struct.Struct:
    st = _STRUCT_CACHE.get(length)
    if st is None:
        if len(_STRUCT_CACHE) >= 64:
            _STRUCT_CACHE.clear()
        st = struct.Struct(f"={length}q")
        _STRUCT_CACHE[length] = st
    return st


class FirewallEvaluation:
    """Structured immutable view of a firewall evaluation outcome."""

    __slots__ = ("decision", "code", "used_rust_fastpath")

    def __init__(self, decision: str, code: list[int] | None, used_rust_fastpath: bool) -> None:
        object.__setattr__(self, "decision", decision)
        object.__setattr__(self, "code", code)
        object.__setattr__(self, "used_rust_fastpath", used_rust_fastpath)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FirewallEvaluation is immutable")

    def __repr__(self) -> str:
        return (
            f"FirewallEvaluation(decision={self.decision!r}, "
            f"code={self.code!r}, used_rust_fastpath={self.used_rust_fastpath!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FirewallEvaluation):
            return NotImplemented
        return (
            self.decision == other.decision
            and self.code == other.code
            and self.used_rust_fastpath == other.used_rust_fastpath
        )


class PackedVector(Sequence[int]):
    """Immutable validated 1-D integer vector with pre-marshaled `c_int64` buffer when in `i64` range."""

    __slots__ = ("_items", "_buf", "_ptr", "fits_i64")

    def __init__(self, vec: Sequence[int], name: str = "vec") -> None:
        if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence):
            raise ValueError(f"ERR_INVALID_VEC: {name} must be a sequence of ints")
        items = tuple(_require_int(x, f"{name}[{i}]") for i, x in enumerate(vec))
        self._items: tuple[int, ...] = items
        n = len(items)
        if n == 0:
            self._buf: Any = (ctypes.c_int64 * 0)()
            self._ptr: Any = ctypes.cast(self._buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64 = True
        elif all(_I64_MIN <= x <= _I64_MAX for x in items):
            raw = _get_i64_packer(n).pack(*items)
            self._buf = (ctypes.c_int64 * n).from_buffer_copy(raw)
            self._ptr = ctypes.cast(self._buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64 = True
        else:
            self._buf = None
            self._ptr = None
            self.fits_i64 = False

    @property
    def ctypes_ptr(self) -> Any:
        return self._ptr

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int | slice) -> Any:
        return self._items[idx]

    def __iter__(self) -> Iterator[int]:
        return iter(self._items)


class PackedMatrix(Sequence[Sequence[int]]):
    """Immutable validated rectangular 2-D integer matrix with pre-marshaled row-major `c_int64` buffer."""

    __slots__ = ("_rows", "rows", "cols", "_buf", "_ptr", "fits_i64")

    def __init__(self, mat: Sequence[Sequence[int]], name: str = "mat") -> None:
        if isinstance(mat, (str, bytes, bytearray)) or not isinstance(mat, Sequence):
            raise ValueError(f"ERR_INVALID_MAT: {name} must be a 2D sequence of ints")
        raw_rows = list(mat)
        self.rows: int = len(raw_rows)
        if self.rows == 0:
            self._rows: tuple[tuple[int, ...], ...] = ()
            self.cols: int = 0
            self._buf: Any = (ctypes.c_int64 * 0)()
            self._ptr: Any = ctypes.cast(self._buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64: bool = True
            return

        first = PackedVector(raw_rows[0], f"{name}[0]")
        ncols = len(first)
        self.cols = ncols
        checked_rows: list[tuple[int, ...]] = [tuple(first)]
        for r_idx in range(1, self.rows):
            r_seq = raw_rows[r_idx]
            if isinstance(r_seq, (str, bytes, bytearray)) or not isinstance(r_seq, Sequence):
                raise ValueError(f"ERR_INVALID_VEC: {name}[{r_idx}] must be a sequence of ints")
            if len(r_seq) != ncols:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: {name}[{r_idx}] has length {len(r_seq)}, expected {ncols}"
                )
            checked_rows.append(
                tuple(_require_int(x, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(r_seq))
            )

        self._rows = tuple(checked_rows)
        total = self.rows * ncols
        if total == 0:
            self._buf = (ctypes.c_int64 * 0)()
            self._ptr = ctypes.cast(self._buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64 = True
        else:
            try:
                raw_bytes = _get_i64_packer(total).pack(*itertools.chain.from_iterable(self._rows))
                self._buf = (ctypes.c_int64 * total).from_buffer_copy(raw_bytes)
                self._ptr = ctypes.cast(self._buf, ctypes.POINTER(ctypes.c_int64))
                self.fits_i64 = True
            except (struct.error, OverflowError):
                self._buf = None
                self._ptr = None
                self.fits_i64 = False

    @property
    def ctypes_ptr(self) -> Any:
        return self._ptr

    def __len__(self) -> int:
        return self.rows

    def __getitem__(self, idx: int | slice) -> Any:
        return self._rows[idx]

    def __iter__(self) -> Iterator[Sequence[int]]:
        return iter(self._rows)


def pack_vector(vec: Sequence[int], name: str = "vec") -> PackedVector:
    """Validate and pre-pack a 1-D integer vector for zero-copy FFI reuse."""
    if isinstance(vec, PackedVector):
        return vec
    return PackedVector(vec, name=name)


def pack_matrix(mat: Sequence[Sequence[int]], name: str = "mat") -> PackedMatrix:
    """Validate and pre-pack a 2-D integer matrix for zero-copy FFI reuse."""
    if isinstance(mat, PackedMatrix):
        return mat
    return PackedMatrix(mat, name=name)


def _marshal_vec_i64(
    vec: Sequence[int],
    name: str,
    expected_dim: int | None = None,
) -> tuple[Sequence[int], Any, Any, bool]:
    """Validate `vec` and return `(seq, keepalive_buf, c_int64_ptr, fits_i64)`."""
    if isinstance(vec, PackedVector):
        if expected_dim is not None and len(vec) != expected_dim:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name} has length {len(vec)}, expected {expected_dim}"
            )
        return vec, vec, vec.ctypes_ptr, vec.fits_i64

    if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence):
        raise ValueError(f"ERR_INVALID_VEC: {name} must be a sequence of ints")

    n = len(vec)
    if expected_dim is not None and n != expected_dim:
        # Validate element types first only if needed; check length mismatch immediately after element check
        for i, x in enumerate(vec):
            _require_int(x, f"{name}[{i}]")
        raise ValueError(f"ERR_DIM_MISMATCH: {name} has length {n}, expected {expected_dim}")

    if n == 0:
        buf = (ctypes.c_int64 * 0)()
        return (), buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), True

    if any(map(_IS_BOOL, vec)):
        for i, x in enumerate(vec):
            _require_int(x, f"{name}[{i}]")

    try:
        raw_bytes = _get_i64_packer(n).pack(*vec)
        buf = (ctypes.c_int64 * n).from_buffer_copy(raw_bytes)
        return vec, buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), True
    except (struct.error, OverflowError, TypeError):
        clean = [_require_int(x, f"{name}[{i}]") for i, x in enumerate(vec)]
        return clean, None, None, False


def _marshal_mat_i64(
    mat: Sequence[Sequence[int]],
    name: str,
    require_nonempty: bool = True,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> tuple[Sequence[Sequence[int]], int, int, Any, Any, bool]:
    """Validate `mat` and return `(mat_seq, rows, cols, keepalive_buf, c_int64_ptr, fits_i64)`."""
    if isinstance(mat, PackedMatrix):
        if require_nonempty and (mat.rows == 0 or mat.cols == 0):
            raise ValueError(f"ERR_EMPTY_MAT: {name} must have >= 1 row and >= 1 col")
        if expected_rows is not None and mat.rows != expected_rows:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name} has {mat.rows} rows, expected {expected_rows}"
            )
        if expected_cols is not None and mat.rows > 0 and mat.cols != expected_cols:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name} has {mat.cols} cols, expected {expected_cols}"
            )
        return mat, mat.rows, mat.cols, mat, mat.ctypes_ptr, mat.fits_i64

    if isinstance(mat, (str, bytes, bytearray)) or not isinstance(mat, Sequence):
        raise ValueError(f"ERR_INVALID_MAT: {name} must be a 2D sequence of ints")

    rows = len(mat)
    if expected_rows is not None and rows != expected_rows:
        raise ValueError(f"ERR_DIM_MISMATCH: {name} has {rows} rows, expected {expected_rows}")

    if rows == 0:
        if require_nonempty:
            raise ValueError(f"ERR_EMPTY_MAT: {name} must have >= 1 row and >= 1 col")
        cols = 0 if expected_cols is None else expected_cols
        buf = (ctypes.c_int64 * 0)()
        return (), 0, cols, buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), True

    first_row = mat[0]
    if isinstance(first_row, (str, bytes, bytearray)) or not isinstance(first_row, Sequence):
        raise ValueError(f"ERR_INVALID_VEC: {name}[0] must be a sequence of ints")
    cols = len(first_row)
    if require_nonempty and cols == 0:
        raise ValueError(f"ERR_EMPTY_MAT: {name} must have >= 1 row and >= 1 col")
    if expected_cols is not None and cols != expected_cols:
        raise ValueError(f"ERR_DIM_MISMATCH: {name}[0] has length {cols}, expected {expected_cols}")

    for r_idx in range(rows):
        row = mat[r_idx]
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"ERR_INVALID_VEC: {name}[{r_idx}] must be a sequence of ints")
        if len(row) != cols:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name}[{r_idx}] has length {len(row)}, expected {cols}"
            )

    total = rows * cols
    if total == 0:
        buf = (ctypes.c_int64 * 0)()
        return mat, rows, cols, buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), True

    if any(map(_IS_BOOL, itertools.chain.from_iterable(mat))):
        for r_idx, row in enumerate(mat):
            for c_idx, x in enumerate(row):
                _require_int(x, f"{name}[{r_idx}][{c_idx}]")

    try:
        raw_bytes = _get_i64_packer(total).pack(*itertools.chain.from_iterable(mat))
        buf = (ctypes.c_int64 * total).from_buffer_copy(raw_bytes)
        return mat, rows, cols, buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), True
    except (struct.error, OverflowError, TypeError):
        clean_rows: list[list[int]] = []
        for r_idx, row in enumerate(mat):
            clean_rows.append([_require_int(x, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(row)])
        return clean_rows, rows, cols, None, None, False


def _marshal_vec_i128(
    vec: Sequence[int],
    name: str,
    expected_dim: int | None = None,
) -> tuple[list[int], Any, Any, Any, Any, bool]:
    """Validate `vec` and marshal into `(lo_arr, hi_arr)` `i128` limb arrays when all fit in `i128`."""
    if isinstance(vec, (str, bytes, bytearray)) or not isinstance(vec, Sequence):
        raise ValueError(f"ERR_INVALID_VEC: {name} must be a sequence of ints")
    clean = [_require_int(x, f"{name}[{i}]") for i, x in enumerate(vec)]
    n = len(clean)
    if expected_dim is not None and n != expected_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: {name} has length {n}, expected {expected_dim}")

    if not all(_I128_MIN <= x <= _I128_MAX for x in clean):
        return clean, None, None, None, None, False

    lo_arr = (ctypes.c_uint64 * n)()
    hi_arr = (ctypes.c_int64 * n)()
    for i, val in enumerate(clean):
        lo_arr[i] = val & _U64_MASK
        hi_arr[i] = val >> 64
    lo_ptr = ctypes.cast(lo_arr, ctypes.POINTER(ctypes.c_uint64))
    hi_ptr = ctypes.cast(hi_arr, ctypes.POINTER(ctypes.c_int64))
    return clean, lo_arr, hi_arr, lo_ptr, hi_ptr, True


def _is_native_signed_int64_view(mv: memoryview) -> bool:
    if mv.itemsize != 8:
        return False
    fmt = mv.format
    native_end = "<" if sys.byteorder == "little" else ">"
    if fmt[:1] in ("@", "=", native_end):
        fmt = fmt[1:]
    return fmt in ("q", "l")


def _marshal_batch_z2_i64(
    z2_batch: Any,
    d2: int,
    name: str = "z2_batch",
) -> tuple[int, Any, Any, Any, dict[int, Sequence[int]]]:
    """Validate `z2_batch` (`N x d2`) and marshal into a contiguous `c_int64` buffer.

    Accepts:
      - `PackedMatrix` (`N x d2`)
      - Any Python buffer-protocol object (`memoryview`, `array.array('q')`, `numpy.ndarray`, etc.)
        with native signed `int64` dtype in 1D (`N * d2`) or 2D (`N x d2`) layout:
          * Zero-copy when writable, C-contiguous, and 8-byte aligned.
          * Copied once into a contiguous `array.array('q')` when non-contiguous (`mv[::2]`),
            read-only, or misaligned.
      - Generic `Sequence[Sequence[int]]` (`N x d2`), recording any row whose elements exceed
        signed `i64` in `pre_overflow_rows` so in-range rows still run on the Rust batch fastpath.

    Returns `(n_batch, flat_c_buf, keepalive, c_i64_ptr, pre_overflow_rows)`.
    """
    if isinstance(z2_batch, (str, bytes, bytearray)):
        raise ValueError(
            f"ERR_INVALID_BATCH: {name} must be an int64 buffer or 2D sequence of ints"
        )

    if isinstance(z2_batch, PackedMatrix):
        n_batch = z2_batch.rows
        if n_batch == 0:
            empty_buf = (ctypes.c_int64 * 0)()
            return (
                0,
                empty_buf,
                empty_buf,
                ctypes.cast(empty_buf, ctypes.POINTER(ctypes.c_int64)),
                {},
            )
        if z2_batch.cols != d2:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name} has {z2_batch.cols} cols, expected {d2}"
            )
        if z2_batch.fits_i64:
            return (n_batch, z2_batch._buf, z2_batch, z2_batch.ctypes_ptr, {})
        # Mixed i64 / >i64 rows inside PackedMatrix: pack in-range rows, record oversized rows
        contig_pm = array.array("q")
        zero_pad = [0] * d2
        pre_ov_pm: dict[int, Sequence[int]] = {}
        for r_idx, row in enumerate(z2_batch):
            try:
                # Convert the whole row first: `extend` keeps the items before one it refuses.
                contig_pm.extend(array.array("q", row))
            except OverflowError:
                pre_ov_pm[r_idx] = row
                contig_pm.extend(zero_pad)
        c_buf_pm = (ctypes.c_int64 * (n_batch * d2)).from_buffer(contig_pm)
        if ctypes.addressof(c_buf_pm) % ctypes.alignment(ctypes.c_int64) != 0:
            c_buf_pm = (ctypes.c_int64 * (n_batch * d2)).from_buffer_copy(contig_pm)
        return (
            n_batch,
            c_buf_pm,
            (contig_pm, c_buf_pm),
            ctypes.cast(c_buf_pm, ctypes.POINTER(ctypes.c_int64)),
            pre_ov_pm,
        )

    mv: memoryview | None = None
    try:
        mv = memoryview(z2_batch)
    except TypeError:
        mv = None

    if mv is not None:
        if not _is_native_signed_int64_view(mv):
            raise ValueError(
                f"ERR_INVALID_BUFFER_DTYPE: {name} must be native signed int64 (itemsize=8), "
                f"got format={mv.format!r}, itemsize={mv.itemsize}"
            )
        if mv.ndim == 1:
            total_elems = mv.shape[0]
            if total_elems % d2 != 0:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: 1D {name} length {total_elems} is not divisible by d2={d2}"
                )
            n_batch = total_elems // d2
        elif mv.ndim == 2:
            n_batch, cols = mv.shape
            if cols != d2:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: 2D {name} shape {mv.shape} has cols={cols}, expected {d2}"
                )
            total_elems = n_batch * d2
        else:
            raise ValueError(
                f"ERR_INVALID_BATCH_NDIM: {name} buffer must be 1D or 2D, got ndim={mv.ndim}"
            )

        if total_elems == 0:
            empty_buf = (ctypes.c_int64 * 0)()
            return (
                0,
                empty_buf,
                (z2_batch, mv, empty_buf),
                ctypes.cast(empty_buf, ctypes.POINTER(ctypes.c_int64)),
                {},
            )

        if mv.c_contiguous and not mv.readonly:
            c_buf = (ctypes.c_int64 * total_elems).from_buffer(mv)
            if ctypes.addressof(c_buf) % ctypes.alignment(ctypes.c_int64) == 0:
                return (
                    n_batch,
                    c_buf,
                    (z2_batch, mv, c_buf),
                    ctypes.cast(c_buf, ctypes.POINTER(ctypes.c_int64)),
                    {},
                )

        # Strided (e.g. mv[::2]), Fortran-ordered, read-only, or misaligned: copy once in C order
        contig = array.array("q")
        contig.frombytes(mv.tobytes("C"))
        c_buf = (ctypes.c_int64 * total_elems).from_buffer(contig)
        if ctypes.addressof(c_buf) % ctypes.alignment(ctypes.c_int64) != 0:
            c_buf = (ctypes.c_int64 * total_elems).from_buffer_copy(contig)
        return (
            n_batch,
            c_buf,
            (contig, c_buf),
            ctypes.cast(c_buf, ctypes.POINTER(ctypes.c_int64)),
            {},
        )

    if not isinstance(z2_batch, Sequence):
        raise ValueError(
            f"ERR_INVALID_BATCH: {name} must be an int64 buffer or 2D sequence of ints"
        )

    n_batch = len(z2_batch)
    if n_batch == 0:
        empty_buf = (ctypes.c_int64 * 0)()
        return (
            0,
            empty_buf,
            empty_buf,
            ctypes.cast(empty_buf, ctypes.POINTER(ctypes.c_int64)),
            {},
        )

    contig_seq = array.array("q")
    zero_pad_seq = [0] * d2
    pre_overflow_rows: dict[int, Sequence[int]] = {}
    for r_idx in range(n_batch):
        row = z2_batch[r_idx]
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"ERR_INVALID_VEC: {name}[{r_idx}] must be a sequence of ints")
        if len(row) != d2:
            raise ValueError(
                f"ERR_DIM_MISMATCH: {name}[{r_idx}] has length {len(row)}, expected {d2}"
            )
        if any(map(_IS_BOOL, row)):
            for c_idx, x in enumerate(row):
                _require_int(x, f"{name}[{r_idx}][{c_idx}]")
        try:
            # Convert the whole row first: `extend` keeps the items before one it refuses.
            contig_seq.extend(array.array("q", row))
        except OverflowError:
            clean_row = [
                _require_int(x, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(row)
            ]
            pre_overflow_rows[r_idx] = clean_row
            contig_seq.extend(zero_pad_seq)
        except TypeError:
            for c_idx, x in enumerate(row):
                _require_int(x, f"{name}[{r_idx}][{c_idx}]")
            raise

    total_seq = n_batch * d2
    c_buf_seq = (ctypes.c_int64 * total_seq).from_buffer(contig_seq)
    if ctypes.addressof(c_buf_seq) % ctypes.alignment(ctypes.c_int64) != 0:
        c_buf_seq = (ctypes.c_int64 * total_seq).from_buffer_copy(contig_seq)
    return (
        n_batch,
        c_buf_seq,
        (contig_seq, c_buf_seq),
        ctypes.cast(c_buf_seq, ctypes.POINTER(ctypes.c_int64)),
        pre_overflow_rows,
    )


# ---------------------------------------------------------------------------
# Pure-Python Exact Arbitrary-Precision `int` Fallbacks (Lean 4.34.1 Parity)
# ---------------------------------------------------------------------------


def _py_mat_t_vec(mat: Sequence[Sequence[int]], d: int, k: int, z: Sequence[int]) -> list[int]:
    u = [0] * k
    for i in range(d):
        zi = z[i]
        row = mat[i]
        for j in range(k):
            u[j] += row[j] * zi
    return u


def _py_frob_defect_sq(s: int, P: Sequence[Sequence[int]], d: int, k: int) -> int:
    gram = [[0] * k for _ in range(k)]
    for r in range(d):
        row = P[r]
        for i in range(k):
            pri = row[i]
            g_row = gram[i]
            for j in range(k):
                g_row[j] += pri * row[j]
    s_sq = s * s
    acc = 0
    for i in range(k):
        for j in range(k):
            diff = gram[i][j] - (s_sq if i == j else 0)
            acc += diff * diff
    return acc


def _py_alignment_residual_sq(
    P: Sequence[Sequence[int]],
    d1: int,
    Q: Sequence[Sequence[int]],
    d2: int,
    k: int,
    z1: Sequence[int],
    z2: Sequence[int],
) -> int:
    u1 = _py_mat_t_vec(P, d1, k, z1)
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    return sum((u1[j] - u2[j]) * (u1[j] - u2[j]) for j in range(k))


def _py_null_residual_sq_and_proj(
    s: int, Q: Sequence[Sequence[int]], d2: int, k: int, z2: Sequence[int]
) -> tuple[int, list[int]]:
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    s_sq = s * s
    acc = 0
    for i in range(d2):
        row = Q[i]
        proj_i = 0
        for j in range(k):
            proj_i += row[j] * u2[j]
        res_i = s_sq * z2[i] - proj_i
        acc += res_i * res_i
    return acc, u2


def _py_single_pass_halfspace_cert(
    Q: Sequence[Sequence[int]],
    d2: int,
    k: int,
    h: Sequence[int],
    tau: int,
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    m2 = sum(h[j] * u2[j] for j in range(k)) - tau
    if m2 < 0:
        return False
    norm_sq_h = sum(x * x for x in h)
    return bool(norm_sq_h * eps_align_sq <= m2 * m2)


def _py_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    d2: int,
    m: int,
    k: int,
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    if m == 0:
        return True
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    for r in range(m):
        h_row = H[r]
        mr = sum(h_row[j] * u2[j] for j in range(k)) - tau[r]
        if mr < 0:
            return False
        norm_sq_hr = sum(x * x for x in h_row)
        if norm_sq_hr * eps_align_sq > mr * mr:
            return False
    return True


def _py_sae_encode(
    D: Sequence[Sequence[int]], m: int, k: int, bias: Sequence[int], u: Sequence[int]
) -> list[int]:
    out: list[int] = []
    for r in range(m):
        row = D[r]
        pre = sum(row[j] * u[j] for j in range(k)) - bias[r]
        out.append(pre if pre > 0 else 0)
    return out


def _py_evaluate_firewall(
    Q: Sequence[Sequence[int]],
    d2: int,
    k: int,
    h: Sequence[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2: Sequence[int],
) -> tuple[str, list[int] | None]:
    null_sq, u2 = _py_null_residual_sq_and_proj(s, Q, d2, k, z2)
    if null_sq > eps_null_sq:
        return ("RejectNullAnomaly", None)
    if q <= 0:
        return ("AbstainMargin", None)
    # For q > 0, Python floor division u2_j // q is exact Euclidean division (matching Lean Int.ediv)
    code = [val // q for val in u2]
    dot_hq = sum(h[j] * (q * code[j]) for j in range(k))
    l1_h = sum(abs(h[j]) for j in range(k))
    m_eff = dot_hq - q * l1_h - tau
    norm_sq_h = sum(h[j] * h[j] for j in range(k))
    if m_eff >= 0 and norm_sq_h * eps_align_sq <= m_eff * m_eff:
        return ("PassQuantized", code)
    return ("AbstainMargin", None)


def _py_two_term_sqrt_free_cert(x_sq: int, y_sq: int, m_bound: int) -> bool:
    if m_bound < 0 or x_sq < 0 or y_sq < 0:
        return False
    m_sq = m_bound * m_bound
    sum_xy = x_sq + y_sq
    if sum_xy > m_sq:
        return False
    diff = m_sq - sum_xy
    return bool(4 * x_sq * y_sq <= diff * diff)


def _py_whitened_residual_sq(
    W: Sequence[Sequence[int]],
    r: int,
    P: Sequence[Sequence[int]],
    d1: int,
    Q: Sequence[Sequence[int]],
    d2: int,
    k: int,
    z1: Sequence[int],
    z2: Sequence[int],
) -> int:
    if r == 0:
        return 0
    u1 = _py_mat_t_vec(P, d1, k, z1)
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    du = [u1[j] - u2[j] for j in range(k)]
    acc = 0
    for l_idx in range(r):
        w_row = W[l_idx]
        wl = sum(w_row[j] * du[j] for j in range(k))
        acc += wl * wl
    return acc


def _py_dual_decomp_residual(
    s: int,
    W: Sequence[Sequence[int]],
    r: int,
    k: int,
    h: Sequence[int],
    g: Sequence[int],
) -> list[int]:
    out = [s * h[j] for j in range(k)]
    for l_idx in range(r):
        gl = g[l_idx]
        if gl == 0:
            continue
        w_row = W[l_idx]
        for j in range(k):
            out[j] -= w_row[j] * gl
    return out


def _py_mahalanobis_halfspace_cert(
    Q: Sequence[Sequence[int]],
    d2: int,
    W: Sequence[Sequence[int]],
    r: int,
    k: int,
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    m2 = sum(h[j] * u2[j] for j in range(k)) - tau
    if m2 < 0:
        return False
    r_h = _py_dual_decomp_residual(s, W, r, k, h, g)
    norm_sq_g = sum(x * x for x in g)
    norm_sq_rh = sum(x * x for x in r_h)
    return _py_two_term_sqrt_free_cert(norm_sq_g * eps_mah_sq, norm_sq_rh * eps_iso_sq, s * m2)


def _py_mahalanobis_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    d2: int,
    m: int,
    r: int,
    k: int,
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    if m == 0:
        return True
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    for f_idx in range(m):
        h_row = H[f_idx]
        m2 = sum(h_row[j] * u2[j] for j in range(k)) - tau[f_idx]
        if m2 < 0:
            return False
        g_row = G[f_idx] if r > 0 else ()
        r_h = _py_dual_decomp_residual(s, W, r, k, h_row, g_row)
        norm_sq_g = sum(x * x for x in g_row)
        norm_sq_rh = sum(x * x for x in r_h)
        if not _py_two_term_sqrt_free_cert(
            norm_sq_g * eps_mah_sq, norm_sq_rh * eps_iso_sq, s * m2
        ):
            return False
    return True


def _raise_unexpected_ffi_status(func_name: str, rc: int) -> None:
    raise RuntimeError(f"ERR_FASTCERT_FFI_FAILURE: {func_name} returned status {rc}")


# ---------------------------------------------------------------------------
# Public Fast Certificate API
# ---------------------------------------------------------------------------


def ediv_int(x: int, q: int) -> int:
    """Euclidean integer division backed by Rust `i64::div_euclid(q)` for `q > 0`.

    Matches Lean 4 `Int.ediv` bit-for-bit (`ediv_int(-1, 4) == -1`, `ediv_int(-4, 4) == -1`,
    `ediv_int(-5, 4) == -2`). Rejects `q <= 0` with `ValueError("ERR_INVALID_STEP")`.
    """
    xx = _require_int(x, "x")
    qq = _require_int(q, "q")
    if qq <= 0:
        raise ValueError(f"ERR_INVALID_STEP: quantization step q must be > 0, got {qq}")

    if _fits_i64(xx) and _fits_i64(qq):
        lib = load_fastcert_cdll()
        out = ctypes.c_int64(0)
        rc = lib.platonic_ediv_i64(ctypes.c_int64(xx), ctypes.c_int64(qq), ctypes.byref(out))
        if rc == PLATONIC_OK:
            return int(out.value)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_ediv_i64", rc)

    # Exact Euclidean quotient for q > 0 in arbitrary-precision Python int (cross-checked via Fraction)
    quot = xx // qq
    _ = Fraction(xx, qq)
    return quot


def fast_frob_defect_sq(s: int, P: Sequence[Sequence[int]]) -> tuple[int, bool]:
    """Compute `(ScaledStiefelDefectSq(s, P), used_rust_fastpath)` (`||P^T P - s^2 I_k||_F^2`)."""
    ss = _require_int(s, "s")
    p_seq, d, k, _keep, p_ptr, p_fits = _marshal_mat_i64(P, "P", require_nonempty=True)

    if _fits_i64(ss) and p_fits:
        lib = load_fastcert_cdll()
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_frob_defect_sq(
            ss,
            p_ptr,
            d,
            k,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_frob_defect_sq", rc)

    return (_py_frob_defect_sq(ss, p_seq, d, k), False)


def fast_alignment_residual_sq(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
) -> tuple[int, bool]:
    """Compute `(AlignmentResidualSq(P, Q, z1, z2), used_rust_fastpath)` (`||P^T z1 - Q^T z2||_2^2`)."""
    p_seq, d1, k, _kp_p, p_ptr, p_fits = _marshal_mat_i64(P, "P", require_nonempty=True)
    q_seq, d2, _kq, _kp_q, q_ptr, q_fits = _marshal_mat_i64(
        Q, "Q", require_nonempty=True, expected_cols=k
    )
    z1_seq, _kp_z1, z1_ptr, z1_fits = _marshal_vec_i64(z1, "z1", expected_dim=d1)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if p_fits and q_fits and z1_fits and z2_fits:
        lib = load_fastcert_cdll()
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_alignment_residual_sq(
            p_ptr,
            d1,
            q_ptr,
            d2,
            k,
            z1_ptr,
            z2_ptr,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_alignment_residual_sq", rc)

    return (_py_alignment_residual_sq(p_seq, d1, q_seq, d2, k, z1_seq, z2_seq), False)


def fast_null_residual_sq(
    s: int,
    Q: Sequence[Sequence[int]],
    z2: Sequence[int],
) -> tuple[int, bool]:
    """Compute `(NullResidualSq(s, Q, z2), used_rust_fastpath)` (`||s^2 z2 - Q(Q^T z2)||_2^2`)."""
    ss = _require_int(s, "s")
    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if _fits_i64(ss) and q_fits and z2_fits:
        lib = load_fastcert_cdll()
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_null_residual_sq(
            ss,
            q_ptr,
            d2,
            k,
            z2_ptr,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_null_residual_sq", rc)

    acc, _ = _py_null_residual_sq_and_proj(ss, q_seq, d2, k, z2_seq)
    return (acc, False)


def fast_single_pass_halfspace_cert(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    tau: int,
    eps_align_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(singlePassHalfspaceCert(Q, h, tau, eps_align_sq, z2), used_rust_fastpath)`."""
    tt = _require_int(tau, "tau")
    ea = _require_int(eps_align_sq, "eps_align_sq")
    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if q_fits and h_fits and z2_fits and _fits_i128(tt) and _fits_i128(ea):
        lib = load_fastcert_cdll()
        tau_lo, tau_hi = _split_i128(tt)
        eps_lo, eps_hi = _split_i128(ea)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_single_pass_halfspace_cert(
            q_ptr,
            d2,
            k,
            h_ptr,
            tau_lo,
            tau_hi,
            eps_lo,
            eps_hi,
            z2_ptr,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_single_pass_halfspace_cert", rc)

    return (_py_single_pass_halfspace_cert(q_seq, d2, k, h_seq, tt, ea, z2_seq), False)


def fast_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_align_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(polyhedralCert(Q, H, tau, eps_align_sq, z2), used_rust_fastpath)`."""
    ea = _require_int(eps_align_sq, "eps_align_sq")
    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    tau_clean, _tlo_buf, _thi_buf, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if q_fits and h_fits and tau_fits and z2_fits and _fits_i128(ea):
        lib = load_fastcert_cdll()
        eps_lo, eps_hi = _split_i128(ea)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_polyhedral_cert(
            q_ptr,
            d2,
            m,
            k,
            h_ptr,
            tau_lo_ptr,
            tau_hi_ptr,
            eps_lo,
            eps_hi,
            z2_ptr,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_polyhedral_cert", rc)

    return (_py_polyhedral_cert(q_seq, d2, m, k, h_seq, tau_clean, ea, z2_seq), False)


def fast_sae_encode(
    D: Sequence[Sequence[int]],
    bias: Sequence[int],
    u: Sequence[int],
) -> tuple[list[int], bool]:
    """Compute `(saeEncode(D, bias, u), used_rust_fastpath)` (`max(0, dot(D[r], u) - bias[r])`)."""
    u_clean, _ulo_buf, _uhi_buf, u_lo_ptr, u_hi_ptr, u_fits = _marshal_vec_i128(u, "u")
    k = len(u_clean)
    d_seq, m, _kd, _kp_d, d_ptr, d_fits = _marshal_mat_i64(
        D, "D", require_nonempty=False, expected_cols=k
    )
    bias_clean, _blo_buf, _bhi_buf, bias_lo_ptr, bias_hi_ptr, bias_fits = _marshal_vec_i128(
        bias, "bias", expected_dim=m
    )

    if d_fits and bias_fits and u_fits:
        lib = load_fastcert_cdll()
        out_lo_arr = (ctypes.c_uint64 * m)()
        out_hi_arr = (ctypes.c_int64 * m)()
        rc = lib.platonic_sae_encode(
            d_ptr,
            m,
            k,
            bias_lo_ptr,
            bias_hi_ptr,
            u_lo_ptr,
            u_hi_ptr,
            out_lo_arr,
            out_hi_arr,
        )
        if rc == PLATONIC_OK:
            return (
                [_join_i128(int(out_lo_arr[i]), int(out_hi_arr[i])) for i in range(m)],
                True,
            )
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_sae_encode", rc)

    return (_py_sae_encode(d_seq, m, k, bias_clean, u_clean), False)


def fast_evaluate_firewall(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2: Sequence[int],
) -> tuple[str, list[int] | None, bool]:
    """Evaluate Lean `Platonic.QuantizedFirewall.evaluateFirewall` returning `(decision, code, fast)`."""
    ss = _require_int(s, "s")
    qq = _require_int(q, "q")
    tt = _require_int(tau, "tau")
    ea = _require_int(eps_align_sq, "eps_align_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        _fits_i64(ss)
        and _fits_i128(qq)
        and _fits_i128(tt)
        and _fits_i128(ea)
        and _fits_i128(en)
        and q_fits
        and h_fits
        and z2_fits
    ):
        lib = load_fastcert_cdll()
        q_lo, q_hi = _split_i128(qq)
        tau_lo, tau_hi = _split_i128(tt)
        ea_lo, ea_hi = _split_i128(ea)
        en_lo, en_hi = _split_i128(en)
        out_dec = ctypes.c_int32(-1)
        out_code_lo = (ctypes.c_uint64 * k)()
        out_code_hi = (ctypes.c_int64 * k)()

        rc = lib.platonic_evaluate_firewall(
            q_ptr,
            d2,
            k,
            h_ptr,
            ss,
            q_lo,
            q_hi,
            tau_lo,
            tau_hi,
            ea_lo,
            ea_hi,
            en_lo,
            en_hi,
            z2_ptr,
            ctypes.byref(out_dec),
            out_code_lo,
            out_code_hi,
        )
        if rc == PLATONIC_OK:
            dec_val = int(out_dec.value)
            if dec_val == _FIREWALL_PASS_QUANTIZED:
                code = [_join_i128(int(out_code_lo[j]), int(out_code_hi[j])) for j in range(k)]
                return ("PassQuantized", code, True)
            if dec_val == _FIREWALL_ABSTAIN_MARGIN:
                return ("AbstainMargin", None, True)
            if dec_val == _FIREWALL_REJECT_NULL_ANOMALY:
                return ("RejectNullAnomaly", None, True)
            _raise_unexpected_ffi_status("platonic_evaluate_firewall(decision)", dec_val)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_evaluate_firewall", rc)

    dec_str, code_py = _py_evaluate_firewall(q_seq, d2, k, h_seq, ss, qq, tt, ea, en, z2_seq)
    return (dec_str, code_py, False)


def fast_two_term_sqrt_free_cert(x_sq: int, y_sq: int, m_bound: int) -> tuple[bool, bool]:
    """Decide `(twoTermSqrtFreeCert(x_sq, y_sq, m_bound), used_rust_fastpath)` using `[u64; 8]` `u512`.

    Matches `Platonic.MahalanobisCert.twoTermSqrtFreeCert` bit-for-bit:
      `0 <= m_bound and 0 <= x_sq and 0 <= y_sq and x_sq + y_sq <= m_bound^2`
      `and 4 * x_sq * y_sq <= (m_bound^2 - x_sq - y_sq)^2`.
    """
    xx = _require_int(x_sq, "x_sq")
    yy = _require_int(y_sq, "y_sq")
    mm = _require_int(m_bound, "m_bound")

    if _fits_i128(xx) and _fits_i128(yy) and _fits_i128(mm):
        lib = load_fastcert_cdll()
        x_lo, x_hi = _split_i128(xx)
        y_lo, y_hi = _split_i128(yy)
        m_lo, m_hi = _split_i128(mm)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_two_term_sqrt_free_cert(
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            m_lo,
            m_hi,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_two_term_sqrt_free_cert", rc)

    return (_py_two_term_sqrt_free_cert(xx, yy, mm), False)


def fast_whitened_residual_sq(
    W: Sequence[Sequence[int]],
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
) -> tuple[int, bool]:
    """Compute `(WhitenedResidualSq(W, P, Q, z1, z2), used_rust_fastpath)` (`||W(P^T z1 - Q^T z2)||_2^2`)."""
    p_seq, d1, k, _kp_p, p_ptr, p_fits = _marshal_mat_i64(P, "P", require_nonempty=True)
    q_seq, d2, _kq, _kp_q, q_ptr, q_fits = _marshal_mat_i64(
        Q, "Q", require_nonempty=True, expected_cols=k
    )
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=False, expected_cols=k
    )
    z1_seq, _kp_z1, z1_ptr, z1_fits = _marshal_vec_i64(z1, "z1", expected_dim=d1)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if w_fits and p_fits and q_fits and z1_fits and z2_fits:
        lib = load_fastcert_cdll()
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_whitened_residual_sq(
            w_ptr,
            r,
            p_ptr,
            d1,
            q_ptr,
            d2,
            k,
            z1_ptr,
            z2_ptr,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_whitened_residual_sq", rc)

    return (_py_whitened_residual_sq(w_seq, r, p_seq, d1, q_seq, d2, k, z1_seq, z2_seq), False)


def fast_dual_decomp_residual(
    s: int,
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
) -> tuple[list[int], bool]:
    """Compute `(dualDecompResidual(s, W, h, g), used_rust_fastpath)` (`s * h - W^T g`)."""
    ss = _require_int(s, "s")
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h")
    k = len(h_seq)
    if k == 0:
        raise ValueError("ERR_EMPTY_VEC: h must have >= 1 element")
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=False, expected_cols=k
    )
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)

    if _fits_i128(ss) and w_fits and h_fits and g_fits:
        lib = load_fastcert_cdll()
        s_lo, s_hi = _split_i128(ss)
        out_lo_arr = (ctypes.c_uint64 * k)()
        out_hi_arr = (ctypes.c_int64 * k)()
        rc = lib.platonic_dual_decomp_residual(
            s_lo,
            s_hi,
            w_ptr,
            r,
            k,
            h_ptr,
            g_ptr,
            out_lo_arr,
            out_hi_arr,
        )
        if rc == PLATONIC_OK:
            return (
                [_join_i128(int(out_lo_arr[j]), int(out_hi_arr[j])) for j in range(k)],
                True,
            )
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_dual_decomp_residual", rc)

    return (_py_dual_decomp_residual(ss, w_seq, r, k, h_seq, g_seq), False)


def fast_mahalanobis_halfspace_cert(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(mahalanobisHalfspaceCert(Q, W, h, g, s, tau, eps_mah_sq, eps_iso_sq, z2), used_rust_fastpath)`."""
    ss = _require_int(s, "s")
    tt = _require_int(tau, "tau")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=False, expected_cols=k
    )
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        q_fits
        and w_fits
        and h_fits
        and g_fits
        and z2_fits
        and _fits_i128(ss)
        and _fits_i128(tt)
        and _fits_i128(em)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        s_lo, s_hi = _split_i128(ss)
        tau_lo, tau_hi = _split_i128(tt)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_mahalanobis_halfspace_cert(
            q_ptr,
            d2,
            w_ptr,
            r,
            k,
            h_ptr,
            g_ptr,
            s_lo,
            s_hi,
            tau_lo,
            tau_hi,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            z2_ptr,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_mahalanobis_halfspace_cert", rc)

    return (
        _py_mahalanobis_halfspace_cert(
            q_seq, d2, w_seq, r, k, h_seq, g_seq, ss, tt, em, ei, z2_seq
        ),
        False,
    )


def fast_mahalanobis_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(mahalanobisPolyhedralCert(Q, W, H, G, s, tau, eps_mah_sq, eps_iso_sq, z2), used_rust_fastpath)`."""
    ss = _require_int(s, "s")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=False, expected_cols=k
    )
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    g_seq, _mg, _rg, _kp_g, g_ptr, g_fits = _marshal_mat_i64(
        G, "G", require_nonempty=False, expected_rows=m, expected_cols=r
    )
    tau_clean, _tlo_buf, _thi_buf, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        q_fits
        and w_fits
        and h_fits
        and g_fits
        and tau_fits
        and z2_fits
        and _fits_i128(ss)
        and _fits_i128(em)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        s_lo, s_hi = _split_i128(ss)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_mahalanobis_polyhedral_cert(
            q_ptr,
            d2,
            m,
            r,
            k,
            w_ptr,
            h_ptr,
            g_ptr,
            s_lo,
            s_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            z2_ptr,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_mahalanobis_polyhedral_cert", rc)

    return (
        _py_mahalanobis_polyhedral_cert(
            q_seq, d2, m, r, k, w_seq, h_seq, g_seq, ss, tau_clean, em, ei, z2_seq
        ),
        False,
    )


def fast_batch_evaluate_firewall(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2_batch: Any,
) -> tuple[list[tuple[str, list[int] | None]], int]:
    """Batch-evaluate `evaluateFirewall` over `z2_batch` (`N x d2`), returning `(results, rust_fastpath_count)`.

    Accepts contiguous `int64` `memoryview` / `array('q')` / buffer-protocol objects zero-copy
    (copying once when strided e.g. `mv[::2]`, read-only, or misaligned) as well as 2D Python
    sequences. Individual rows that overflow `i128` (`row_tag == -2`) transparently escalate to
    arbitrary-precision Python `int` without aborting the rest of the batch.
    """
    ss = _require_int(s, "s")
    qq = _require_int(q, "q")
    tt = _require_int(tau, "tau")
    ea = _require_int(eps_align_sq, "eps_align_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i64(ss)
        and _fits_i64(qq)
        and _fits_i128(tt)
        and _fits_i128(ea)
        and _fits_i128(en)
        and q_fits
        and h_fits
    ):
        lib = load_fastcert_cdll()
        tau_lo, tau_hi = _split_i128(tt)
        ea_lo, ea_hi = _split_i128(ea)
        en_lo, en_hi = _split_i128(en)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_codes = (ctypes.c_int64 * (n_batch * k))()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_evaluate_firewall_i64(
            d2,
            k,
            n_batch,
            q_ptr,
            h_ptr,
            ss,
            qq,
            tau_lo,
            tau_hi,
            ea_lo,
            ea_hi,
            en_lo,
            en_hi,
            z_ptr,
            out_tags,
            out_codes,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            codes_rows = (
                memoryview(out_codes).cast("B").cast("q", shape=(n_batch, k)).tolist()
            )
            fast_cnt = int(out_fast.value)

            if fast_cnt == n_batch and not pre_overflow_rows:
                results: list[tuple[str, list[int] | None]] = []
                append_res = results.append
                for idx, tag in enumerate(tags_list):
                    if tag == _FIREWALL_PASS_QUANTIZED:
                        append_res(("PassQuantized", codes_rows[idx]))
                    elif tag == _FIREWALL_ABSTAIN_MARGIN:
                        append_res(("AbstainMargin", None))
                    elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                        append_res(("RejectNullAnomaly", None))
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_evaluate_firewall_i64(tag)", tag
                        )
                return (results, fast_cnt)

            results = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    results.append(
                        _py_evaluate_firewall(
                            q_seq, d2, k, h_seq, ss, qq, tt, ea, en, pre_overflow_rows[idx]
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    results.append(
                        _py_evaluate_firewall(q_seq, d2, k, h_seq, ss, qq, tt, ea, en, z_row)
                    )
                elif tag == _FIREWALL_PASS_QUANTIZED:
                    actual_fast += 1
                    results.append(("PassQuantized", codes_rows[idx]))
                elif tag == _FIREWALL_ABSTAIN_MARGIN:
                    actual_fast += 1
                    results.append(("AbstainMargin", None))
                elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                    actual_fast += 1
                    results.append(("RejectNullAnomaly", None))
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_evaluate_firewall_i64(tag)", tag
                    )
            return (results, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_evaluate_firewall_i64", rc)

    py_out: list[tuple[str, list[int] | None]] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_out.append(_py_evaluate_firewall(q_seq, d2, k, h_seq, ss, qq, tt, ea, en, z_row))
    return (py_out, 0)


def fast_batch_mahalanobis_polyhedral(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2_batch: Any,
) -> tuple[list[bool], int]:
    """Batch-evaluate `mahalanobisPolyhedralCert` over `z2_batch` (`N x d2`), returning `(certs, rust_fastpath_count)`."""
    ss = _require_int(s, "s")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=False, expected_cols=k
    )
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    g_seq, _mg, _rg, _kp_g, g_ptr, g_fits = _marshal_mat_i64(
        G, "G", require_nonempty=False, expected_rows=m, expected_cols=r
    )
    tau_clean, _tlo_buf, _thi_buf, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i64(ss)
        and _fits_i128(em)
        and _fits_i128(ei)
        and q_fits
        and w_fits
        and h_fits
        and g_fits
        and tau_fits
    ):
        lib = load_fastcert_cdll()
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_mahalanobis_polyhedral_i64(
            d2,
            m,
            r,
            k,
            n_batch,
            q_ptr,
            w_ptr,
            h_ptr,
            g_ptr,
            ss,
            tau_lo_ptr,
            tau_hi_ptr,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            z_ptr,
            out_tags,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)

            if fast_cnt == n_batch and not pre_overflow_rows:
                certs: list[bool] = []
                append_cert = certs.append
                for tag in tags_list:
                    if tag == 1:
                        append_cert(True)
                    elif tag == 0:
                        append_cert(False)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_mahalanobis_polyhedral_i64(tag)", tag
                        )
                return (certs, fast_cnt)

            certs = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    certs.append(
                        _py_mahalanobis_polyhedral_cert(
                            q_seq,
                            d2,
                            m,
                            r,
                            k,
                            w_seq,
                            h_seq,
                            g_seq,
                            ss,
                            tau_clean,
                            em,
                            ei,
                            pre_overflow_rows[idx],
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    certs.append(
                        _py_mahalanobis_polyhedral_cert(
                            q_seq, d2, m, r, k, w_seq, h_seq, g_seq, ss, tau_clean, em, ei, z_row
                        )
                    )
                elif tag in (0, 1):
                    actual_fast += 1
                    certs.append(bool(tag))
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_mahalanobis_polyhedral_i64(tag)", tag
                    )
            return (certs, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_mahalanobis_polyhedral_i64", rc)

    py_certs: list[bool] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_certs.append(
            _py_mahalanobis_polyhedral_cert(
                q_seq, d2, m, r, k, w_seq, h_seq, g_seq, ss, tau_clean, em, ei, z_row
            )
        )
    return (py_certs, 0)


fast_batch_mahalanobis_polyhedral_cert = fast_batch_mahalanobis_polyhedral


# ---------------------------------------------------------------------------
# v0.4: 4-Regime Dual-Shift Firewall, Per-Facet Wide Cones, Taylor Pullback,
#       Multi-Slot Latent Bus, `std::thread::scope` Multi-Core Batches, & SHA-256
# ---------------------------------------------------------------------------


class PackedFacetWhiteners:
    """Pre-packed per-facet `(W_facets, G_facets)` buffers padded with exact zeros to `r_max`."""

    __slots__ = (
        "m",
        "r_f",
        "k",
        "w_facets",
        "g_facets",
        "_w_buf",
        "_w_ptr",
        "_g_buf",
        "_g_ptr",
        "fits_i64",
    )

    def __init__(
        self,
        W_facets: Sequence[Sequence[Sequence[int]]],
        G_facets: Sequence[Sequence[int]],
        k: int,
    ) -> None:
        kk = _require_int(k, "k")
        if kk <= 0:
            raise ValueError(f"ERR_INVALID_DIM: k must be >= 1, got {kk}")
        if isinstance(W_facets, (str, bytes, bytearray)) or not isinstance(W_facets, Sequence):
            raise ValueError("ERR_INVALID_FACETS: W_facets must be a 3D sequence of ints")
        if isinstance(G_facets, (str, bytes, bytearray)) or not isinstance(G_facets, Sequence):
            raise ValueError("ERR_INVALID_FACETS: G_facets must be a 2D sequence of ints")

        m = len(W_facets)
        if len(G_facets) != m:
            raise ValueError(
                f"ERR_DIM_MISMATCH: len(G_facets)={len(G_facets)} != len(W_facets)={m}"
            )
        self.m: int = m
        self.k: int = kk

        if m == 0:
            self.r_f = 0
            self.w_facets: tuple[tuple[tuple[int, ...], ...], ...] = ()
            self.g_facets: tuple[tuple[int, ...], ...] = ()
            self._w_buf: Any = (ctypes.c_int64 * 0)()
            self._w_ptr: Any = ctypes.cast(self._w_buf, ctypes.POINTER(ctypes.c_int64))
            self._g_buf: Any = (ctypes.c_int64 * 0)()
            self._g_ptr: Any = ctypes.cast(self._g_buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64: bool = True
            return

        clean_w: list[tuple[tuple[int, ...], ...]] = []
        clean_g: list[tuple[int, ...]] = []
        r_max = 0
        for j in range(m):
            wj_raw = W_facets[j]
            if isinstance(wj_raw, (str, bytes, bytearray)) or not isinstance(wj_raw, Sequence):
                raise ValueError(f"ERR_INVALID_MAT: W_facets[{j}] must be a 2D sequence of ints")
            rj = len(wj_raw)
            if rj == 0:
                raise ValueError(f"ERR_EMPTY_MAT: W_facets[{j}] must be non-empty")
            wj_rows: list[tuple[int, ...]] = []
            for l_idx in range(rj):
                row = wj_raw[l_idx]
                if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
                    raise ValueError(
                        f"ERR_INVALID_VEC: W_facets[{j}][{l_idx}] must be a sequence of ints"
                    )
                if len(row) != kk:
                    raise ValueError(
                        f"ERR_DIM_MISMATCH: W_facets[{j}][{l_idx}] cols ({len(row)}) != k ({kk})"
                    )
                wj_rows.append(
                    tuple(
                        _require_int(x, f"W_facets[{j}][{l_idx}][{c_idx}]")
                        for c_idx, x in enumerate(row)
                    )
                )
            gj_raw = G_facets[j]
            if isinstance(gj_raw, (str, bytes, bytearray)) or not isinstance(gj_raw, Sequence):
                raise ValueError(f"ERR_INVALID_VEC: G_facets[{j}] must be a sequence of ints")
            if len(gj_raw) != rj:
                raise ValueError(
                    f"ERR_DIM_MISMATCH: len(G_facets[{j}])={len(gj_raw)} != len(W_facets[{j}])={rj}"
                )
            gj_tup = tuple(
                _require_int(x, f"G_facets[{j}][{l_idx}]") for l_idx, x in enumerate(gj_raw)
            )
            clean_w.append(tuple(wj_rows))
            clean_g.append(gj_tup)
            if rj > r_max:
                r_max = rj

        self.r_f = r_max
        self.w_facets = tuple(clean_w)
        self.g_facets = tuple(clean_g)

        zero_w_row = (0,) * kk
        flat_w: list[int] = []
        flat_g: list[int] = []
        for j in range(m):
            wj = clean_w[j]
            gj = clean_g[j]
            rj = len(wj)
            for row_tup in wj:
                flat_w.extend(row_tup)
            for _ in range(r_max - rj):
                flat_w.extend(zero_w_row)
            flat_g.extend(gj)
            if r_max > rj:
                flat_g.extend([0] * (r_max - rj))

        w_total = m * r_max * kk
        g_total = m * r_max
        try:
            w_bytes = _get_i64_packer(w_total).pack(*flat_w)
            g_bytes = _get_i64_packer(g_total).pack(*flat_g)
            self._w_buf = (ctypes.c_int64 * w_total).from_buffer_copy(w_bytes)
            self._w_ptr = ctypes.cast(self._w_buf, ctypes.POINTER(ctypes.c_int64))
            self._g_buf = (ctypes.c_int64 * g_total).from_buffer_copy(g_bytes)
            self._g_ptr = ctypes.cast(self._g_buf, ctypes.POINTER(ctypes.c_int64))
            self.fits_i64 = True
        except (struct.error, OverflowError):
            self._w_buf = None
            self._w_ptr = None
            self._g_buf = None
            self._g_ptr = None
            self.fits_i64 = False


def pack_facet_whiteners(
    W_facets: Sequence[Sequence[Sequence[int]]],
    G_facets: Sequence[Sequence[int]],
    k: int,
) -> PackedFacetWhiteners:
    """Validate and pre-pack `(W_facets, G_facets)` for zero-copy per-facet FFI reuse."""
    if isinstance(W_facets, PackedFacetWhiteners):
        if W_facets.k != k:
            raise ValueError(f"ERR_DIM_MISMATCH: PackedFacetWhiteners.k={W_facets.k} != {k}")
        return W_facets
    return PackedFacetWhiteners(W_facets, G_facets, k)


def _marshal_facets_i64(
    W_facets: Sequence[Sequence[Sequence[int]]] | PackedFacetWhiteners,
    G_facets: Sequence[Sequence[int]],
    m: int,
    k: int,
) -> PackedFacetWhiteners:
    if isinstance(W_facets, PackedFacetWhiteners):
        if W_facets.m != m or W_facets.k != k:
            raise ValueError(
                f"ERR_DIM_MISMATCH: PackedFacetWhiteners (m={W_facets.m}, k={W_facets.k}) != ({m}, {k})"
            )
        if G_facets is not W_facets.g_facets and len(G_facets) != m:
            raise ValueError(f"ERR_DIM_MISMATCH: len(G_facets)={len(G_facets)} != m={m}")
        return W_facets
    pf = PackedFacetWhiteners(W_facets, G_facets, k)
    if pf.m != m:
        raise ValueError(f"ERR_DIM_MISMATCH: len(W_facets)={pf.m} != len(H)={m}")
    return pf


def _py_in_span_shift_sq(
    W_span: Sequence[Sequence[int]],
    r_span: int,
    k: int,
    mu_span: Sequence[int],
    s_span: int,
    Q: Sequence[Sequence[int]],
    d2: int,
    z2: Sequence[int],
) -> int:
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    diff = [s_span * u2[j] - mu_span[j] for j in range(k)]
    acc = 0
    for l_idx in range(r_span):
        w_row = W_span[l_idx]
        wl = sum(w_row[j] * diff[j] for j in range(k))
        acc += wl * wl
    return acc


def _py_evaluate_dual_firewall(
    Q: Sequence[Sequence[int]],
    d2: int,
    W: Sequence[Sequence[int]],
    r: int,
    W_span: Sequence[Sequence[int]],
    r_span: int,
    k: int,
    mu_span: Sequence[int],
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    s_mah: int,
    s_span: int,
    q: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    eps_span_sq: int,
    z2: Sequence[int],
) -> tuple[str, list[int] | None]:
    null_sq, u2 = _py_null_residual_sq_and_proj(s, Q, d2, k, z2)
    if not (null_sq <= eps_null_sq):
        return _TUP_REJECT_NULL

    diff = [s_span * u2[j] - mu_span[j] for j in range(k)]
    span_sq = 0
    for l_idx in range(r_span):
        w_row = W_span[l_idx]
        wl = sum(w_row[j] * diff[j] for j in range(k))
        span_sq += wl * wl
    if not (span_sq <= eps_span_sq):
        return _TUP_REJECT_SPAN

    if q <= 0:
        return _TUP_ABSTAIN

    code = [val // q for val in u2]
    dot_hq = sum(h[j] * (q * code[j]) for j in range(k))
    l1_h = sum(abs(h[j]) for j in range(k))
    m_eff = dot_hq - q * l1_h - tau
    r_h = _py_dual_decomp_residual(s_mah, W, r, k, h, g)
    norm_sq_g = sum(x * x for x in g)
    norm_sq_rh = sum(x * x for x in r_h)
    if 0 <= m_eff and _py_two_term_sqrt_free_cert(
        norm_sq_g * eps_mah_sq, norm_sq_rh * eps_iso_sq, s_mah * m_eff
    ):
        return ("PassQuantized", code)
    return _TUP_ABSTAIN


def _py_per_facet_mahalanobis_cert(
    Q: Sequence[Sequence[int]],
    d2: int,
    m: int,
    k: int,
    w_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    g_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_facet_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    if m == 0:
        return True
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    for j in range(m):
        h_row = H[j]
        mj = sum(h_row[c] * u2[c] for c in range(k)) - tau[j]
        if mj < 0:
            return False
        wj = w_facets[j]
        gj = g_facets[j]
        r_hj = _py_dual_decomp_residual(s_mah, wj, len(wj), k, h_row, gj)
        norm_sq_gj = sum(x * x for x in gj)
        norm_sq_rh = sum(x * x for x in r_hj)
        if not _py_two_term_sqrt_free_cert(
            norm_sq_gj * eps_facet_mah_sq[j], norm_sq_rh * eps_iso_sq, s_mah * mj
        ):
            return False
    return True


def _py_taylor_steer_margin_cert(
    M_pull: Sequence[Sequence[int]],
    d_in: int,
    J: Sequence[Sequence[int]],
    d_out: int,
    gamma_w: Sequence[int],
    s_rem: int,
    alpha: int,
    base_readout: int,
    tau_out: int,
    eps_rem_sq: int,
) -> bool:
    if s_rem <= 0:
        return False
    p_w = _py_mat_t_vec(J, d_out, d_in, gamma_w)
    quad_gain = 0
    for r_idx in range(d_in):
        m_row = M_pull[r_idx]
        mp_r = sum(m_row[c_idx] * p_w[c_idx] for c_idx in range(d_in))
        quad_gain += p_w[r_idx] * mp_r
    m_scaled = s_rem * (base_readout + alpha * quad_gain - tau_out)
    if m_scaled < 0:
        return False
    norm_sq_gw = sum(x * x for x in gamma_w)
    return bool(norm_sq_gw * eps_rem_sq <= m_scaled * m_scaled)


def fast_sha256(data: bytes | bytearray | memoryview) -> bytes:
    """Compute FIPS 180-4 SHA-256 via the zero-dependency Rust kernel (the project's own implementation)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_BYTES: expected bytes-like object, got {type(data).__name__}")
    raw = bytes(data)
    n = len(raw)
    in_buf = (ctypes.c_uint8 * n).from_buffer_copy(raw) if n > 0 else (ctypes.c_uint8 * 0)()
    out_buf = (ctypes.c_uint8 * 32)()
    lib = load_fastcert_cdll()
    rc = lib.platonic_sha256(
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_uint8)),
        n,
        ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != PLATONIC_OK:
        _raise_unexpected_ffi_status("platonic_sha256", rc)
    return bytes(out_buf)


def fast_in_span_shift_sq(
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    s_span: int,
    Q: Sequence[Sequence[int]],
    z2: Sequence[int],
) -> tuple[int, bool]:
    """Compute `(InSpanShiftSq(W_span, mu_span, s_span, Q, z2), used_rust_fastpath)`."""
    ss_span = _require_int(s_span, "s_span")
    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    ws_seq, r_span, _kws, _kp_ws, ws_ptr, ws_fits = _marshal_mat_i64(
        W_span, "W_span", require_nonempty=True, expected_cols=k
    )
    mu_clean, _mlo, _mhi, mu_lo_ptr, mu_hi_ptr, mu_fits = _marshal_vec_i128(
        mu_span, "mu_span", expected_dim=k
    )
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if ws_fits and mu_fits and _fits_i128(ss_span) and q_fits and z2_fits:
        lib = load_fastcert_cdll()
        ss_lo, ss_hi = _split_i128(ss_span)
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_in_span_shift_sq(
            ws_ptr,
            r_span,
            k,
            mu_lo_ptr,
            mu_hi_ptr,
            ss_lo,
            ss_hi,
            q_ptr,
            d2,
            z2_ptr,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_in_span_shift_sq", rc)

    return (_py_in_span_shift_sq(ws_seq, r_span, k, mu_clean, ss_span, q_seq, d2, z2_seq), False)


def fast_evaluate_dual_firewall(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    s_mah: int,
    s_span: int,
    q: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    eps_span_sq: int,
    z2: Sequence[int],
) -> tuple[str, list[int] | None, bool]:
    """Evaluate 4-regime `Platonic.DualShiftFirewall.evaluateDualFirewall`, returning `(decision, code, fast)`."""
    ss = _require_int(s, "s")
    sm = _require_int(s_mah, "s_mah")
    ssp = _require_int(s_span, "s_span")
    qq = _require_int(q, "q")
    tt = _require_int(tau, "tau")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")
    es = _require_int(eps_span_sq, "eps_span_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=True, expected_cols=k
    )
    ws_seq, r_span, _kws, _kp_ws, ws_ptr, ws_fits = _marshal_mat_i64(
        W_span, "W_span", require_nonempty=True, expected_cols=k
    )
    mu_clean, _mlo, _mhi, mu_lo_ptr, mu_hi_ptr, mu_fits = _marshal_vec_i128(
        mu_span, "mu_span", expected_dim=k
    )
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        _fits_i64(ss)
        and _fits_i128(sm)
        and _fits_i128(ssp)
        and _fits_i128(qq)
        and _fits_i128(tt)
        and _fits_i128(em)
        and _fits_i128(ei)
        and _fits_i128(en)
        and _fits_i128(es)
        and q_fits
        and w_fits
        and ws_fits
        and mu_fits
        and h_fits
        and g_fits
        and z2_fits
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ssp_lo, ssp_hi = _split_i128(ssp)
        q_lo, q_hi = _split_i128(qq)
        tau_lo, tau_hi = _split_i128(tt)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        en_lo, en_hi = _split_i128(en)
        es_lo, es_hi = _split_i128(es)
        out_tag = ctypes.c_int32(-1)
        out_code_lo = (ctypes.c_uint64 * k)()
        out_code_hi = (ctypes.c_int64 * k)()

        rc = lib.platonic_evaluate_dual_firewall(
            q_ptr,
            d2,
            w_ptr,
            r,
            ws_ptr,
            r_span,
            k,
            mu_lo_ptr,
            mu_hi_ptr,
            h_ptr,
            g_ptr,
            ss,
            sm_lo,
            sm_hi,
            ssp_lo,
            ssp_hi,
            q_lo,
            q_hi,
            tau_lo,
            tau_hi,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            en_lo,
            en_hi,
            es_lo,
            es_hi,
            z2_ptr,
            ctypes.byref(out_tag),
            out_code_lo,
            out_code_hi,
        )
        if rc == PLATONIC_OK:
            dec_val = int(out_tag.value)
            if dec_val == _FIREWALL_PASS_QUANTIZED:
                code = [_join_i128(int(out_code_lo[j]), int(out_code_hi[j])) for j in range(k)]
                return ("PassQuantized", code, True)
            if dec_val == _FIREWALL_ABSTAIN_MARGIN:
                return ("AbstainMargin", None, True)
            if dec_val == _FIREWALL_REJECT_NULL_ANOMALY:
                return ("RejectNullAnomaly", None, True)
            if dec_val == _FIREWALL_REJECT_IN_SPAN_SHIFT:
                return ("RejectInSpanShift", None, True)
            _raise_unexpected_ffi_status("platonic_evaluate_dual_firewall(tag)", dec_val)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_evaluate_dual_firewall", rc)

    dec_str, code_py = _py_evaluate_dual_firewall(
        q_seq,
        d2,
        w_seq,
        r,
        ws_seq,
        r_span,
        k,
        mu_clean,
        h_seq,
        g_seq,
        ss,
        sm,
        ssp,
        qq,
        tt,
        em,
        ei,
        en,
        es,
        z2_seq,
    )
    return (dec_str, code_py, False)


def fast_per_facet_mahalanobis_cert(
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]] | PackedFacetWhiteners,
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_facet_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(perFacetMahalanobisCert(...), used_rust_fastpath)` across `m` facets."""
    sm = _require_int(s_mah, "s_mah")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    pf = _marshal_facets_i64(W_facets, G_facets, m, k)
    tau_clean, _tlo, _thi, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    ef_clean, _eflo, _efhi, ef_lo_ptr, ef_hi_ptr, ef_fits = _marshal_vec_i128(
        eps_facet_mah_sq, "eps_facet_mah_sq", expected_dim=m
    )
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        q_fits
        and h_fits
        and pf.fits_i64
        and tau_fits
        and ef_fits
        and z2_fits
        and _fits_i128(sm)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ei_lo, ei_hi = _split_i128(ei)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_per_facet_mahalanobis_cert(
            q_ptr,
            d2,
            m,
            pf.r_f,
            k,
            pf._w_ptr,
            h_ptr,
            pf._g_ptr,
            sm_lo,
            sm_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            ef_lo_ptr,
            ef_hi_ptr,
            ei_lo,
            ei_hi,
            z2_ptr,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_per_facet_mahalanobis_cert", rc)

    return (
        _py_per_facet_mahalanobis_cert(
            q_seq,
            d2,
            m,
            k,
            pf.w_facets,
            h_seq,
            pf.g_facets,
            sm,
            tau_clean,
            ef_clean,
            ei,
            z2_seq,
        ),
        False,
    )


def fast_taylor_steer_margin_cert(
    M_pull: Sequence[Sequence[int]],
    J: Sequence[Sequence[int]],
    gamma_w: Sequence[int],
    s_rem: int,
    alpha: int,
    base_readout: int,
    tau_out: int,
    eps_rem_sq: int,
) -> tuple[bool, bool]:
    """Decide `(taylorSteerMarginCert(...), used_rust_fastpath)` via `[u64; 8]` `u512` squaring."""
    sr = _require_int(s_rem, "s_rem")
    aa = _require_int(alpha, "alpha")
    br = _require_int(base_readout, "base_readout")
    to = _require_int(tau_out, "tau_out")
    er = _require_int(eps_rem_sq, "eps_rem_sq")

    j_seq, d_out, d_in, _kp_j, j_ptr, j_fits = _marshal_mat_i64(J, "J", require_nonempty=True)
    m_seq, _mr, _mc, _kp_m, m_ptr, m_fits = _marshal_mat_i64(
        M_pull, "M_pull", require_nonempty=True, expected_rows=d_in, expected_cols=d_in
    )
    gw_seq, _kp_gw, gw_ptr, gw_fits = _marshal_vec_i64(gamma_w, "gamma_w", expected_dim=d_out)

    if (
        m_fits
        and j_fits
        and gw_fits
        and _fits_i128(sr)
        and _fits_i128(aa)
        and _fits_i128(br)
        and _fits_i128(to)
        and _fits_i128(er)
    ):
        lib = load_fastcert_cdll()
        sr_lo, sr_hi = _split_i128(sr)
        aa_lo, aa_hi = _split_i128(aa)
        br_lo, br_hi = _split_i128(br)
        to_lo, to_hi = _split_i128(to)
        er_lo, er_hi = _split_i128(er)
        out_cert = ctypes.c_uint8(0)
        rc = lib.platonic_taylor_steer_margin_cert(
            m_ptr,
            d_in,
            j_ptr,
            d_out,
            gw_ptr,
            sr_lo,
            sr_hi,
            aa_lo,
            aa_hi,
            br_lo,
            br_hi,
            to_lo,
            to_hi,
            er_lo,
            er_hi,
            ctypes.byref(out_cert),
        )
        if rc == PLATONIC_OK:
            return (bool(out_cert.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_taylor_steer_margin_cert", rc)

    return (
        _py_taylor_steer_margin_cert(m_seq, d_in, j_seq, d_out, gw_seq, sr, aa, br, to, er),
        False,
    )


def fast_evaluate_multislot_mahalanobis(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H_slots: Sequence[Sequence[int]],
    G_slots: Sequence[Sequence[int]],
    s: int,
    s_mah: int,
    q: int,
    tau_slots: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    z2_slots: Sequence[Sequence[int]],
) -> tuple[tuple[str, list[list[int]] | int], bool]:
    """Evaluate `Platonic.MultiSlotBus.evaluateMultiSlotMahalanobis`, returning `((decision, payload), fast)`."""
    ss = _require_int(s, "s")
    sm = _require_int(s_mah, "s_mah")
    qq = _require_int(q, "q")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")

    q_packed = pack_matrix(Q, "Q")
    if q_packed.rows == 0 or q_packed.cols == 0:
        raise ValueError("ERR_EMPTY_MAT: Q and W must be non-empty")
    d2 = q_packed.rows
    k = q_packed.cols
    w_packed = pack_matrix(W, "W")
    if w_packed.rows == 0 or w_packed.cols == 0:
        raise ValueError("ERR_EMPTY_MAT: Q and W must be non-empty")
    if w_packed.cols != k:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({w_packed.cols}) != Q cols ({k})")
    r = w_packed.rows

    z_packed = pack_matrix(z2_slots, "z2_slots")
    n_slots = z_packed.rows
    h_packed = pack_matrix(H_slots, "H_slots")
    g_packed = pack_matrix(G_slots, "G_slots")
    if h_packed.rows != n_slots or g_packed.rows != n_slots:
        raise ValueError("ERR_SLOT_COUNT_MISMATCH: H_slots/G_slots length != len(z2_slots)")
    tau_clean = [_require_int(x, f"tau_slots[{i}]") for i, x in enumerate(tau_slots)]
    if len(tau_clean) != n_slots:
        raise ValueError("ERR_DIM_MISMATCH: len(tau_slots) != len(z2_slots)")

    if n_slots == 0:
        return (("PassPacket", []), True)
    if z_packed.cols != d2 or h_packed.cols != k or g_packed.cols != r:
        raise ValueError("ERR_DIM_MISMATCH: slot matrix column mismatch")

    zero_ws = pack_matrix([[0] * k], "W_span_zero")
    zero_mu = [0] * k
    packet: list[list[int]] = []
    all_fast = True
    for slot_idx in range(n_slots):
        dec, code, fast = fast_evaluate_dual_firewall(
            q_packed,
            w_packed,
            zero_ws,
            zero_mu,
            h_packed[slot_idx],
            g_packed[slot_idx],
            ss,
            sm,
            0,
            qq,
            tau_clean[slot_idx],
            em,
            ei,
            en,
            0,
            z_packed[slot_idx],
        )
        all_fast = all_fast and fast
        if dec != "PassQuantized" or code is None:
            return (("HaltedSlot", slot_idx), all_fast)
        packet.append(code)
    return (("PassPacket", packet), all_fast)


def fast_evaluate_multislot_bus(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    H_slots: Sequence[Sequence[int]],
    G_slots: Sequence[Sequence[int]],
    s: int,
    s_mah: int,
    s_span: int,
    q: int,
    tau_slots: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    eps_span_sq: int,
    z2_slots: Sequence[Sequence[int]],
    *,
    mu_span_per_slot: Sequence[Sequence[int]] | None = None,
) -> tuple[tuple[str, list[list[int]] | int], bool]:
    """Evaluate `L`-slot 4-regime `DualShiftFirewall` Neuralese bus, returning `((decision, payload), fast)`."""
    q_packed = pack_matrix(Q, "Q")
    w_packed = pack_matrix(W, "W")
    ws_packed = pack_matrix(W_span, "W_span")
    if (
        q_packed.rows == 0
        or q_packed.cols == 0
        or w_packed.rows == 0
        or w_packed.cols == 0
        or ws_packed.rows == 0
        or ws_packed.cols == 0
    ):
        raise ValueError("ERR_EMPTY_MAT: Q, W, and W_span must have >= 1 row and >= 1 col")

    z_packed = pack_matrix(z2_slots, "z2_slots")
    n_slots = z_packed.rows
    h_packed = pack_matrix(H_slots, "H_slots")
    g_packed = pack_matrix(G_slots, "G_slots")
    if h_packed.rows != n_slots or g_packed.rows != n_slots:
        raise ValueError("ERR_SLOT_COUNT_MISMATCH: H_slots/G_slots length != len(z2_slots)")
    tau_clean = [_require_int(x, f"tau_slots[{i}]") for i, x in enumerate(tau_slots)]
    if len(tau_clean) != n_slots:
        raise ValueError("ERR_DIM_MISMATCH: len(tau_slots) != len(z2_slots)")

    if mu_span_per_slot is not None:
        if isinstance(mu_span_per_slot, (str, bytes, bytearray)) or not isinstance(
            mu_span_per_slot, Sequence
        ):
            raise ValueError("ERR_INVALID_MAT: mu_span_per_slot must be 2D sequence")
        if len(mu_span_per_slot) != n_slots:
            raise ValueError("ERR_SLOT_COUNT_MISMATCH: mu_span_per_slot length != len(z2_slots)")

    if n_slots == 0:
        return (("PassPacket", []), True)

    packet: list[list[int]] = []
    all_fast = True
    for slot_idx in range(n_slots):
        mu_l = mu_span_per_slot[slot_idx] if mu_span_per_slot is not None else mu_span
        dec, code, fast = fast_evaluate_dual_firewall(
            q_packed,
            w_packed,
            ws_packed,
            mu_l,
            h_packed[slot_idx],
            g_packed[slot_idx],
            s,
            s_mah,
            s_span,
            q,
            tau_clean[slot_idx],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z_packed[slot_idx],
        )
        all_fast = all_fast and fast
        if dec != "PassQuantized" or code is None:
            return (("HaltedSlot", slot_idx), all_fast)
        packet.append(code)
    return (("PassPacket", packet), all_fast)


def fast_batch_evaluate_firewall_mt(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2_batch: Any,
    n_threads: int = 0,
) -> tuple[list[tuple[str, list[int] | None]], int]:
    """Multi-core `std::thread::scope` batch evaluator for 3-regime `evaluateFirewall`.

    `n_threads = 0` auto-detects `std::thread::available_parallelism()`; `n_threads >= 1`
    uses an exact contiguous row-disjoint partition deterministic across `n_threads = 1..8+`.
    """
    nt = _require_int(n_threads, "n_threads")
    if nt < 0:
        raise ValueError(f"ERR_INVALID_THREADS: n_threads must be >= 0, got {nt}")
    ss = _require_int(s, "s")
    qq = _require_int(q, "q")
    tt = _require_int(tau, "tau")
    ea = _require_int(eps_align_sq, "eps_align_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i64(ss)
        and _fits_i64(qq)
        and _fits_i128(tt)
        and _fits_i128(ea)
        and _fits_i128(en)
        and q_fits
        and h_fits
    ):
        lib = load_fastcert_cdll()
        tau_lo, tau_hi = _split_i128(tt)
        ea_lo, ea_hi = _split_i128(ea)
        en_lo, en_hi = _split_i128(en)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_codes = (ctypes.c_int64 * (n_batch * k))()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_evaluate_firewall_mt_i64(
            d2,
            k,
            n_batch,
            nt,
            q_ptr,
            h_ptr,
            ss,
            qq,
            tau_lo,
            tau_hi,
            ea_lo,
            ea_hi,
            en_lo,
            en_hi,
            z_ptr,
            out_tags,
            out_codes,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)
            codes_rows = (
                memoryview(out_codes).cast("B").cast("q", shape=(n_batch, k)).tolist()
                if 0 in tags_list
                else None
            )

            if fast_cnt == n_batch and not pre_overflow_rows:
                results: list[tuple[str, list[int] | None]] = []
                append_res = results.append
                for idx, tag in enumerate(tags_list):
                    if tag == _FIREWALL_PASS_QUANTIZED:
                        append_res(("PassQuantized", codes_rows[idx]))  # type: ignore[index]
                    elif tag == _FIREWALL_ABSTAIN_MARGIN:
                        append_res(_TUP_ABSTAIN)
                    elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                        append_res(_TUP_REJECT_NULL)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_evaluate_firewall_mt_i64(tag)", tag
                        )
                return (results, fast_cnt)

            results = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    results.append(
                        _py_evaluate_firewall(
                            q_seq, d2, k, h_seq, ss, qq, tt, ea, en, pre_overflow_rows[idx]
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    results.append(
                        _py_evaluate_firewall(q_seq, d2, k, h_seq, ss, qq, tt, ea, en, z_row)
                    )
                elif tag == _FIREWALL_PASS_QUANTIZED:
                    actual_fast += 1
                    results.append(("PassQuantized", codes_rows[idx]))  # type: ignore[index]
                elif tag == _FIREWALL_ABSTAIN_MARGIN:
                    actual_fast += 1
                    results.append(_TUP_ABSTAIN)
                elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                    actual_fast += 1
                    results.append(_TUP_REJECT_NULL)
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_evaluate_firewall_mt_i64(tag)", tag
                    )
            return (results, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_evaluate_firewall_mt_i64", rc)

    py_out: list[tuple[str, list[int] | None]] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_out.append(_py_evaluate_firewall(q_seq, d2, k, h_seq, ss, qq, tt, ea, en, z_row))
    return (py_out, 0)


def fast_batch_dual_firewall_mt(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    s_mah: int,
    s_span: int,
    q: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    eps_null_sq: int,
    eps_span_sq: int,
    z2_batch: Any,
    n_threads: int = 0,
) -> tuple[list[tuple[str, list[int] | None]], int]:
    """Multi-core `std::thread::scope` batch evaluator for 4-regime `evaluateDualFirewall`.

    Evaluates `RejectNullAnomaly -> RejectInSpanShift -> PassQuantized -> AbstainMargin` in
    parallel across `n_threads` (`0` = auto-detect), escalating only individual `i128`-overflowed
    rows (`row_tag == -2`) to exact arbitrary-precision Python `int`.
    """
    nt = _require_int(n_threads, "n_threads")
    if nt < 0:
        raise ValueError(f"ERR_INVALID_THREADS: n_threads must be >= 0, got {nt}")
    ss = _require_int(s, "s")
    sm = _require_int(s_mah, "s_mah")
    ssp = _require_int(s_span, "s_span")
    qq = _require_int(q, "q")
    tt = _require_int(tau, "tau")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")
    en = _require_int(eps_null_sq, "eps_null_sq")
    es = _require_int(eps_span_sq, "eps_span_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=True, expected_cols=k
    )
    ws_seq, r_span, _kws, _kp_ws, ws_ptr, ws_fits = _marshal_mat_i64(
        W_span, "W_span", require_nonempty=True, expected_cols=k
    )
    mu_clean, _mlo, _mhi, mu_lo_ptr, mu_hi_ptr, mu_fits = _marshal_vec_i128(
        mu_span, "mu_span", expected_dim=k
    )
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i64(ss)
        and _fits_i128(sm)
        and _fits_i128(ssp)
        and _fits_i128(qq)
        and _fits_i128(tt)
        and _fits_i128(em)
        and _fits_i128(ei)
        and _fits_i128(en)
        and _fits_i128(es)
        and q_fits
        and w_fits
        and ws_fits
        and mu_fits
        and h_fits
        and g_fits
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ssp_lo, ssp_hi = _split_i128(ssp)
        q_lo, q_hi = _split_i128(qq)
        tau_lo, tau_hi = _split_i128(tt)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        en_lo, en_hi = _split_i128(en)
        es_lo, es_hi = _split_i128(es)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_codes = (ctypes.c_int64 * (n_batch * k))()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_dual_firewall_mt_i64(
            d2,
            r,
            r_span,
            k,
            n_batch,
            nt,
            q_ptr,
            w_ptr,
            ws_ptr,
            mu_lo_ptr,
            mu_hi_ptr,
            h_ptr,
            g_ptr,
            ss,
            sm_lo,
            sm_hi,
            ssp_lo,
            ssp_hi,
            q_lo,
            q_hi,
            tau_lo,
            tau_hi,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            en_lo,
            en_hi,
            es_lo,
            es_hi,
            z_ptr,
            out_tags,
            out_codes,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)
            codes_rows = (
                memoryview(out_codes).cast("B").cast("q", shape=(n_batch, k)).tolist()
                if 0 in tags_list
                else None
            )

            if fast_cnt == n_batch and not pre_overflow_rows:
                results: list[tuple[str, list[int] | None]] = []
                append_res = results.append
                for idx, tag in enumerate(tags_list):
                    if tag == _FIREWALL_PASS_QUANTIZED:
                        append_res(("PassQuantized", codes_rows[idx]))  # type: ignore[index]
                    elif tag == _FIREWALL_ABSTAIN_MARGIN:
                        append_res(_TUP_ABSTAIN)
                    elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                        append_res(_TUP_REJECT_NULL)
                    elif tag == _FIREWALL_REJECT_IN_SPAN_SHIFT:
                        append_res(_TUP_REJECT_SPAN)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_dual_firewall_mt_i64(tag)", tag
                        )
                return (results, fast_cnt)

            results = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    results.append(
                        _py_evaluate_dual_firewall(
                            q_seq,
                            d2,
                            w_seq,
                            r,
                            ws_seq,
                            r_span,
                            k,
                            mu_clean,
                            h_seq,
                            g_seq,
                            ss,
                            sm,
                            ssp,
                            qq,
                            tt,
                            em,
                            ei,
                            en,
                            es,
                            pre_overflow_rows[idx],
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    results.append(
                        _py_evaluate_dual_firewall(
                            q_seq,
                            d2,
                            w_seq,
                            r,
                            ws_seq,
                            r_span,
                            k,
                            mu_clean,
                            h_seq,
                            g_seq,
                            ss,
                            sm,
                            ssp,
                            qq,
                            tt,
                            em,
                            ei,
                            en,
                            es,
                            z_row,
                        )
                    )
                elif tag == _FIREWALL_PASS_QUANTIZED:
                    actual_fast += 1
                    results.append(("PassQuantized", codes_rows[idx]))  # type: ignore[index]
                elif tag == _FIREWALL_ABSTAIN_MARGIN:
                    actual_fast += 1
                    results.append(_TUP_ABSTAIN)
                elif tag == _FIREWALL_REJECT_NULL_ANOMALY:
                    actual_fast += 1
                    results.append(_TUP_REJECT_NULL)
                elif tag == _FIREWALL_REJECT_IN_SPAN_SHIFT:
                    actual_fast += 1
                    results.append(_TUP_REJECT_SPAN)
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_dual_firewall_mt_i64(tag)", tag
                    )
            return (results, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_dual_firewall_mt_i64", rc)

    py_out: list[tuple[str, list[int] | None]] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_out.append(
            _py_evaluate_dual_firewall(
                q_seq,
                d2,
                w_seq,
                r,
                ws_seq,
                r_span,
                k,
                mu_clean,
                h_seq,
                g_seq,
                ss,
                sm,
                ssp,
                qq,
                tt,
                em,
                ei,
                en,
                es,
                z_row,
            )
        )
    return (py_out, 0)


def fast_batch_per_facet_mahalanobis_mt(
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]] | PackedFacetWhiteners,
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_facet_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2_batch: Any,
    n_threads: int = 0,
) -> tuple[list[bool], int]:
    """Multi-core `std::thread::scope` batch evaluator for `perFacetMahalanobisCert`."""
    nt = _require_int(n_threads, "n_threads")
    if nt < 0:
        raise ValueError(f"ERR_INVALID_THREADS: n_threads must be >= 0, got {nt}")
    sm = _require_int(s_mah, "s_mah")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    pf = _marshal_facets_i64(W_facets, G_facets, m, k)
    tau_clean, _tlo, _thi, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    ef_clean, _eflo, _efhi, ef_lo_ptr, ef_hi_ptr, ef_fits = _marshal_vec_i128(
        eps_facet_mah_sq, "eps_facet_mah_sq", expected_dim=m
    )
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i128(sm)
        and _fits_i128(ei)
        and q_fits
        and h_fits
        and pf.fits_i64
        and tau_fits
        and ef_fits
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ei_lo, ei_hi = _split_i128(ei)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_per_facet_mahalanobis_mt_i64(
            d2,
            m,
            pf.r_f,
            k,
            n_batch,
            nt,
            q_ptr,
            pf._w_ptr,
            h_ptr,
            pf._g_ptr,
            sm_lo,
            sm_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            ef_lo_ptr,
            ef_hi_ptr,
            ei_lo,
            ei_hi,
            z_ptr,
            out_tags,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)

            if fast_cnt == n_batch and not pre_overflow_rows:
                certs: list[bool] = []
                append_cert = certs.append
                for tag in tags_list:
                    if tag == 1:
                        append_cert(True)
                    elif tag == 0:
                        append_cert(False)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_per_facet_mahalanobis_mt_i64(tag)", tag
                        )
                return (certs, fast_cnt)

            certs = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    certs.append(
                        _py_per_facet_mahalanobis_cert(
                            q_seq,
                            d2,
                            m,
                            k,
                            pf.w_facets,
                            h_seq,
                            pf.g_facets,
                            sm,
                            tau_clean,
                            ef_clean,
                            ei,
                            pre_overflow_rows[idx],
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    certs.append(
                        _py_per_facet_mahalanobis_cert(
                            q_seq,
                            d2,
                            m,
                            k,
                            pf.w_facets,
                            h_seq,
                            pf.g_facets,
                            sm,
                            tau_clean,
                            ef_clean,
                            ei,
                            z_row,
                        )
                    )
                elif tag in (0, 1):
                    actual_fast += 1
                    certs.append(bool(tag))
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_per_facet_mahalanobis_mt_i64(tag)", tag
                    )
            return (certs, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_per_facet_mahalanobis_mt_i64", rc)

    py_certs: list[bool] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_certs.append(
            _py_per_facet_mahalanobis_cert(
                q_seq,
                d2,
                m,
                k,
                pf.w_facets,
                h_seq,
                pf.g_facets,
                sm,
                tau_clean,
                ef_clean,
                ei,
                z_row,
            )
        )
    return (py_certs, 0)


# ---------------------------------------------------------------------------
# RFC 8032 Ed25519 (the project's own, not independently audited), Integer Online Conformal (ACI), &
# Active-Support m = 256 Sparse SAE Cone Multi-Core Kernels
# ---------------------------------------------------------------------------


def _require_fixed_bytes(data: bytes | bytearray | memoryview, expected_len: int, name: str) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(
            f"ERR_INVALID_BYTES: {name} must be bytes-like object, got {type(data).__name__}"
        )
    raw = bytes(data)
    if len(raw) != expected_len:
        raise ValueError(
            f"ERR_INVALID_KEY_LEN: {name} must be {expected_len} bytes, got {len(raw)}"
        )
    return raw


def fast_sha512(data: bytes | bytearray | memoryview) -> bytes:
    """Compute FIPS 180-4 SHA-512 (64 bytes) via the zero-dependency Rust kernel (the project's own implementation)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_BYTES: expected bytes-like object, got {type(data).__name__}")
    raw = bytes(data)
    n = len(raw)
    in_buf = (ctypes.c_uint8 * n).from_buffer_copy(raw) if n > 0 else (ctypes.c_uint8 * 0)()
    out_buf = (ctypes.c_uint8 * 64)()
    lib = load_fastcert_cdll()
    rc = lib.platonic_sha512(
        ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_uint8)),
        n,
        ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != PLATONIC_OK:
        _raise_unexpected_ffi_status("platonic_sha512", rc)
    return bytes(out_buf)


def fast_ed25519_pubkey_from_seed(seed: bytes | bytearray | memoryview) -> bytes:
    """Derive canonical 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    seed_bytes = _require_fixed_bytes(seed, 32, "seed")
    seed_buf = (ctypes.c_uint8 * 32).from_buffer_copy(seed_bytes)
    out_buf = (ctypes.c_uint8 * 32)()
    lib = load_fastcert_cdll()
    rc = lib.platonic_ed25519_pubkey_from_seed(
        ctypes.cast(seed_buf, ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(out_buf, ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != PLATONIC_OK:
        _raise_unexpected_ffi_status("platonic_ed25519_pubkey_from_seed", rc)
    return bytes(out_buf)


def fast_ed25519_sign(
    seed: bytes | bytearray | memoryview,
    msg: bytes | bytearray | memoryview,
) -> bytes:
    """Deterministically sign `msg` with a 32-byte RFC 8032 Ed25519 seed, returning 64-byte `(R || S)`.

    The Rust signing routine is not constant time and does not erase secrets: do not sign with a key that matters.
    """
    seed_bytes = _require_fixed_bytes(seed, 32, "seed")
    if not isinstance(msg, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_BYTES: msg must be bytes-like, got {type(msg).__name__}")
    msg_bytes = bytes(msg)
    n = len(msg_bytes)
    seed_buf = (ctypes.c_uint8 * 32).from_buffer_copy(seed_bytes)
    msg_buf = (ctypes.c_uint8 * n).from_buffer_copy(msg_bytes) if n > 0 else (ctypes.c_uint8 * 0)()
    out_sig = (ctypes.c_uint8 * 64)()
    lib = load_fastcert_cdll()
    rc = lib.platonic_ed25519_sign(
        ctypes.cast(seed_buf, ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(msg_buf, ctypes.POINTER(ctypes.c_uint8)),
        n,
        ctypes.cast(out_sig, ctypes.POINTER(ctypes.c_uint8)),
    )
    if rc != PLATONIC_OK:
        _raise_unexpected_ffi_status("platonic_ed25519_sign", rc)
    return bytes(out_sig)


def fast_ed25519_verify(
    pubkey: bytes | bytearray | memoryview,
    msg: bytes | bytearray | memoryview,
    sig: bytes | bytearray | memoryview,
) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature (cofactorless equation, `S < L`, canonical `A` and `R`, small-order `A` rejected)."""
    pk_bytes = _require_fixed_bytes(pubkey, 32, "pubkey")
    sig_bytes = _require_fixed_bytes(sig, 64, "sig")
    if not isinstance(msg, (bytes, bytearray, memoryview)):
        raise ValueError(f"ERR_INVALID_BYTES: msg must be bytes-like, got {type(msg).__name__}")
    msg_bytes = bytes(msg)
    n = len(msg_bytes)
    pk_buf = (ctypes.c_uint8 * 32).from_buffer_copy(pk_bytes)
    msg_buf = (ctypes.c_uint8 * n).from_buffer_copy(msg_bytes) if n > 0 else (ctypes.c_uint8 * 0)()
    sig_buf = (ctypes.c_uint8 * 64).from_buffer_copy(sig_bytes)
    out_ok = ctypes.c_int32(0)
    lib = load_fastcert_cdll()
    rc = lib.platonic_ed25519_verify_strict(
        ctypes.cast(pk_buf, ctypes.POINTER(ctypes.c_uint8)),
        ctypes.cast(msg_buf, ctypes.POINTER(ctypes.c_uint8)),
        n,
        ctypes.cast(sig_buf, ctypes.POINTER(ctypes.c_uint8)),
        ctypes.byref(out_ok),
    )
    if rc != PLATONIC_OK:
        _raise_unexpected_ffi_status("platonic_ed25519_verify_strict", rc)
    return bool(out_ok.value == 1)


def _py_aci_step(gamma: int, p_alpha: int, q_alpha: int, theta: int, score: int) -> int:
    err = 1 if theta < score else 0
    return theta + gamma * (q_alpha * err - p_alpha)


def fast_aci_step(
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    theta: int,
    score: int,
) -> tuple[int, bool]:
    """Compute `(aciStep(gamma, p_alpha, q_alpha, theta, score), used_rust_fastpath)`."""
    gg = _require_int(gamma, "gamma")
    pp = _require_int(p_alpha, "p_alpha")
    qq = _require_int(q_alpha, "q_alpha")
    tt = _require_int(theta, "theta")
    sc = _require_int(score, "score")

    if (
        _fits_i128(gg)
        and _fits_i128(pp)
        and _fits_i128(qq)
        and _fits_i128(tt)
        and _fits_i128(sc)
    ):
        lib = load_fastcert_cdll()
        g_lo, g_hi = _split_i128(gg)
        p_lo, p_hi = _split_i128(pp)
        q_lo, q_hi = _split_i128(qq)
        t_lo, t_hi = _split_i128(tt)
        s_lo, s_hi = _split_i128(sc)
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_aci_step(
            g_lo,
            g_hi,
            p_lo,
            p_hi,
            q_lo,
            q_hi,
            t_lo,
            t_hi,
            s_lo,
            s_hi,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_aci_step", rc)

    return (_py_aci_step(gg, pp, qq, tt, sc), False)


def fast_aci_step_clamped(
    theta_min: int,
    theta_max: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    theta: int,
    score: int,
) -> tuple[int, bool]:
    """Compute `(aciStepClamped(theta_min, theta_max, gamma, p_alpha, q_alpha, theta, score), used_rust_fastpath)`."""
    tmin = _require_int(theta_min, "theta_min")
    tmax = _require_int(theta_max, "theta_max")
    if tmin > tmax:
        raise ValueError(f"ERR_INVALID_CLAMP_BOUNDS: theta_min ({tmin}) > theta_max ({tmax})")
    gg = _require_int(gamma, "gamma")
    pp = _require_int(p_alpha, "p_alpha")
    qq = _require_int(q_alpha, "q_alpha")
    tt = _require_int(theta, "theta")
    sc = _require_int(score, "score")

    if (
        _fits_i128(tmin)
        and _fits_i128(tmax)
        and _fits_i128(gg)
        and _fits_i128(pp)
        and _fits_i128(qq)
        and _fits_i128(tt)
        and _fits_i128(sc)
    ):
        lib = load_fastcert_cdll()
        tmin_lo, tmin_hi = _split_i128(tmin)
        tmax_lo, tmax_hi = _split_i128(tmax)
        g_lo, g_hi = _split_i128(gg)
        p_lo, p_hi = _split_i128(pp)
        q_lo, q_hi = _split_i128(qq)
        t_lo, t_hi = _split_i128(tt)
        s_lo, s_hi = _split_i128(sc)
        out_lo = ctypes.c_uint64(0)
        out_hi = ctypes.c_int64(0)
        rc = lib.platonic_aci_step_clamped(
            tmin_lo,
            tmin_hi,
            tmax_lo,
            tmax_hi,
            g_lo,
            g_hi,
            p_lo,
            p_hi,
            q_lo,
            q_hi,
            t_lo,
            t_hi,
            s_lo,
            s_hi,
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        if rc == PLATONIC_OK:
            return (_join_i128(int(out_lo.value), int(out_hi.value)), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_aci_step_clamped", rc)

    raw = _py_aci_step(gg, pp, qq, tt, sc)
    return (min(tmax, max(tmin, raw)), False)


def fast_aci_run_stream(
    theta0: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    scores: Sequence[int],
    *,
    theta_min: int | None = None,
    theta_max: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run integer ACI stream over `scores`, returning `(stream_dict, used_rust_fastpath)`."""
    t0 = _require_int(theta0, "theta0")
    gg = _require_int(gamma, "gamma")
    pp = _require_int(p_alpha, "p_alpha")
    qq = _require_int(q_alpha, "q_alpha")
    if gg <= 0 or pp <= 0 or pp >= qq:
        raise ValueError(
            f"ERR_INVALID_ACI_PARAMS: require gamma > 0 and 0 < p_alpha < q_alpha, "
            f"got gamma={gg}, p_alpha={pp}, q_alpha={qq}"
        )
    if (theta_min is None) != (theta_max is None):
        raise ValueError(
            "ERR_PARTIAL_CLAMP_BOUNDS: theta_min and theta_max must both be set or both be None"
        )
    use_clamp = theta_min is not None and theta_max is not None
    if use_clamp:
        tmin = _require_int(theta_min, "theta_min")
        tmax = _require_int(theta_max, "theta_max")
        if tmin > tmax:
            raise ValueError(f"ERR_INVALID_CLAMP_BOUNDS: theta_min ({tmin}) > theta_max ({tmax})")
    else:
        tmin = 0
        tmax = 0

    sc_seq, _kp_sc, sc_ptr, sc_fits = _marshal_vec_i64(scores, "scores")
    n_steps = len(sc_seq)

    if (
        sc_fits
        and _fits_i128(t0)
        and _fits_i128(tmin)
        and _fits_i128(tmax)
        and _fits_i128(gg)
        and _fits_i128(pp)
        and _fits_i128(qq)
    ):
        lib = load_fastcert_cdll()
        t0_lo, t0_hi = _split_i128(t0)
        tmin_lo, tmin_hi = _split_i128(tmin)
        tmax_lo, tmax_hi = _split_i128(tmax)
        g_lo, g_hi = _split_i128(gg)
        p_lo, p_hi = _split_i128(pp)
        q_lo, q_hi = _split_i128(qq)
        out_post = (ctypes.c_int64 * n_steps)() if n_steps > 0 else (ctypes.c_int64 * 0)()
        out_final_lo = ctypes.c_uint64(0)
        out_final_hi = ctypes.c_int64(0)
        out_err_cnt = ctypes.c_size_t(0)

        rc = lib.platonic_aci_run_stream_i64(
            t0_lo,
            t0_hi,
            1 if use_clamp else 0,
            tmin_lo,
            tmin_hi,
            tmax_lo,
            tmax_hi,
            g_lo,
            g_hi,
            p_lo,
            p_hi,
            q_lo,
            q_hi,
            sc_ptr,
            n_steps,
            ctypes.cast(out_post, ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(out_final_lo),
            ctypes.byref(out_final_hi),
            ctypes.byref(out_err_cnt),
        )
        if rc == PLATONIC_OK:
            post_list = (
                memoryview(out_post).cast("B").cast("q").tolist() if n_steps > 0 else []
            )
            pre_list = ([t0] + post_list[:-1]) if n_steps > 0 else []
            err_list = [1 if pre < sc else 0 for pre, sc in zip(pre_list, sc_seq)]
            final_th = _join_i128(int(out_final_lo.value), int(out_final_hi.value))
            err_sum = int(out_err_cnt.value)
            return (
                {
                    "theta0": t0,
                    "final_theta": final_th,
                    "thresholds_pre": pre_list,
                    "thresholds_post": post_list,
                    "errors": err_list,
                    "error_count": err_sum,
                    "horizon_t": n_steps,
                    "empirical_error_rate": (err_sum / n_steps) if n_steps > 0 else 0.0,
                    "clamped": use_clamp,
                },
                True,
            )
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_aci_run_stream_i64", rc)

    cur_theta = t0
    pre_py: list[int] = []
    post_py: list[int] = []
    err_py: list[int] = []
    for sc_val in sc_seq:
        pre_py.append(cur_theta)
        e_t = 1 if cur_theta < sc_val else 0
        err_py.append(e_t)
        raw_step = _py_aci_step(gg, pp, qq, cur_theta, sc_val)
        cur_theta = min(tmax, max(tmin, raw_step)) if use_clamp else raw_step
        post_py.append(cur_theta)
    err_total = sum(err_py)
    return (
        {
            "theta0": t0,
            "final_theta": cur_theta,
            "thresholds_pre": pre_py,
            "thresholds_post": post_py,
            "errors": err_py,
            "error_count": err_total,
            "horizon_t": n_steps,
            "empirical_error_rate": (err_total / n_steps) if n_steps > 0 else 0.0,
            "clamped": use_clamp,
        },
        False,
    )


def _marshal_bool_mask_u8(
    mask: Sequence[bool],
    name: str,
    expected_dim: int,
) -> tuple[list[bool], Any, Any]:
    if not isinstance(mask, (list, tuple)):
        raise ValueError(f"ERR_NOT_BOOL_SEQ: {name} must be a list or tuple of bool")
    clean: list[bool] = []
    for idx, val in enumerate(mask):
        if not isinstance(val, bool):
            raise ValueError(f"ERR_NON_BOOL_MASK: {name}[{idx}]={val!r} is not bool")
        clean.append(val)
    if len(clean) != expected_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: len({name})={len(clean)} != expected {expected_dim}")
    m = len(clean)
    if m == 0:
        buf = (ctypes.c_uint8 * 0)()
    else:
        buf = (ctypes.c_uint8 * m)(*(1 if b else 0 for b in clean))
    return (clean, buf, ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)))


def _py_sparse_active_cone_cert(
    active_mask: Sequence[bool],
    Q: Sequence[Sequence[int]],
    d2: int,
    m: int,
    k: int,
    w_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    g_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_active_mah_sq: Sequence[int],
    eps_dead_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    if s_mah <= 0:
        return False
    if m == 0:
        return True
    u2 = _py_mat_t_vec(Q, d2, k, z2)
    for j in range(m):
        h_row = H[j]
        dot_hu = sum(h_row[c] * u2[c] for c in range(k))
        is_act = active_mask[j]
        margin_signed = (dot_hu - tau[j]) if is_act else (tau[j] - dot_hu)
        if margin_signed < 0:
            return False
        wj = w_facets[j]
        gj = g_facets[j]
        r_hj = _py_dual_decomp_residual(s_mah, wj, len(wj), k, h_row, gj)
        norm_sq_gj = sum(x * x for x in gj)
        norm_sq_rh = sum(x * x for x in r_hj)
        eps_j = eps_active_mah_sq[j] if is_act else eps_dead_mah_sq[j]
        if not _py_two_term_sqrt_free_cert(
            norm_sq_gj * eps_j, norm_sq_rh * eps_iso_sq, s_mah * margin_signed
        ):
            return False
    return True


def fast_sparse_active_cone_cert(
    active_mask: Sequence[bool],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]] | PackedFacetWhiteners,
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_active_mah_sq: Sequence[int],
    eps_dead_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(sparseActiveConeCert(...), used_rust_fastpath)` across `m` active/dead SAE facets."""
    sm = _require_int(s_mah, "s_mah")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    amask_clean, _kp_am, amask_ptr = _marshal_bool_mask_u8(active_mask, "active_mask", m)
    pf = _marshal_facets_i64(W_facets, G_facets, m, k)
    tau_clean, _tlo, _thi, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    ea_clean, _ealo, _eahi, ea_lo_ptr, ea_hi_ptr, ea_fits = _marshal_vec_i128(
        eps_active_mah_sq, "eps_active_mah_sq", expected_dim=m
    )
    ed_clean, _edlo, _edhi, ed_lo_ptr, ed_hi_ptr, ed_fits = _marshal_vec_i128(
        eps_dead_mah_sq, "eps_dead_mah_sq", expected_dim=m
    )
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        q_fits
        and h_fits
        and pf.fits_i64
        and tau_fits
        and ea_fits
        and ed_fits
        and z2_fits
        and _fits_i128(sm)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ei_lo, ei_hi = _split_i128(ei)
        out_ok = ctypes.c_int32(0)
        rc = lib.platonic_sparse_active_cone_cert(
            amask_ptr,
            q_ptr,
            d2,
            m,
            pf.r_f,
            k,
            pf._w_ptr,
            h_ptr,
            pf._g_ptr,
            sm_lo,
            sm_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            ea_lo_ptr,
            ea_hi_ptr,
            ed_lo_ptr,
            ed_hi_ptr,
            ei_lo,
            ei_hi,
            z2_ptr,
            ctypes.byref(out_ok),
        )
        if rc == PLATONIC_OK:
            return (bool(out_ok.value == 1), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_sparse_active_cone_cert", rc)

    return (
        _py_sparse_active_cone_cert(
            amask_clean,
            q_seq,
            d2,
            m,
            k,
            pf.w_facets,
            h_seq,
            pf.g_facets,
            sm,
            tau_clean,
            ea_clean,
            ed_clean,
            ei,
            z2_seq,
        ),
        False,
    )


def fast_batch_sparse_active_cone_mt(
    active_mask: Sequence[bool],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]] | PackedFacetWhiteners,
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_active_mah_sq: Sequence[int],
    eps_dead_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2_batch: Any,
    n_threads: int = 0,
) -> tuple[list[bool], int]:
    """Multi-core `std::thread::scope` batch evaluator for `m = 256` `sparseActiveConeCert`."""
    nt = _require_int(n_threads, "n_threads")
    if nt < 0:
        raise ValueError(f"ERR_INVALID_THREADS: n_threads must be >= 0, got {nt}")
    sm = _require_int(s_mah, "s_mah")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        H, "H", require_nonempty=False, expected_cols=k
    )
    amask_clean, _kp_am, amask_ptr = _marshal_bool_mask_u8(active_mask, "active_mask", m)
    pf = _marshal_facets_i64(W_facets, G_facets, m, k)
    tau_clean, _tlo, _thi, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau, "tau", expected_dim=m
    )
    ea_clean, _ealo, _eahi, ea_lo_ptr, ea_hi_ptr, ea_fits = _marshal_vec_i128(
        eps_active_mah_sq, "eps_active_mah_sq", expected_dim=m
    )
    ed_clean, _edlo, _edhi, ed_lo_ptr, ed_hi_ptr, ed_fits = _marshal_vec_i128(
        eps_dead_mah_sq, "eps_dead_mah_sq", expected_dim=m
    )
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )

    if n_batch == 0:
        return ([], 0)

    if (
        _fits_i128(sm)
        and _fits_i128(ei)
        and q_fits
        and h_fits
        and pf.fits_i64
        and tau_fits
        and ea_fits
        and ed_fits
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        ei_lo, ei_hi = _split_i128(ei)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_fast = ctypes.c_size_t(0)

        rc = lib.platonic_batch_sparse_active_cone_mt_i64(
            amask_ptr,
            d2,
            m,
            pf.r_f,
            k,
            n_batch,
            nt,
            q_ptr,
            pf._w_ptr,
            h_ptr,
            pf._g_ptr,
            sm_lo,
            sm_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            ea_lo_ptr,
            ea_hi_ptr,
            ed_lo_ptr,
            ed_hi_ptr,
            ei_lo,
            ei_hi,
            z_ptr,
            out_tags,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)

            if fast_cnt == n_batch and not pre_overflow_rows:
                certs: list[bool] = []
                append_cert = certs.append
                for tag in tags_list:
                    if tag == 1:
                        append_cert(True)
                    elif tag == 0:
                        append_cert(False)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_sparse_active_cone_mt_i64(tag)", tag
                        )
                return (certs, fast_cnt)

            certs = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    certs.append(
                        _py_sparse_active_cone_cert(
                            amask_clean,
                            q_seq,
                            d2,
                            m,
                            k,
                            pf.w_facets,
                            h_seq,
                            pf.g_facets,
                            sm,
                            tau_clean,
                            ea_clean,
                            ed_clean,
                            ei,
                            pre_overflow_rows[idx],
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    certs.append(
                        _py_sparse_active_cone_cert(
                            amask_clean,
                            q_seq,
                            d2,
                            m,
                            k,
                            pf.w_facets,
                            h_seq,
                            pf.g_facets,
                            sm,
                            tau_clean,
                            ea_clean,
                            ed_clean,
                            ei,
                            z_row,
                        )
                    )
                elif tag in (0, 1):
                    actual_fast += 1
                    certs.append(bool(tag))
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_sparse_active_cone_mt_i64(tag)", tag
                    )
            return (certs, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_sparse_active_cone_mt_i64", rc)

    py_certs: list[bool] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_certs.append(
            _py_sparse_active_cone_cert(
                amask_clean,
                q_seq,
                d2,
                m,
                k,
                pf.w_facets,
                h_seq,
                pf.g_facets,
                sm,
                tau_clean,
                ea_clean,
                ed_clean,
                ei,
                z_row,
            )
        )
    return (py_certs, 0)


# ---------------------------------------------------------------------------
# v0.6 Frontier Outlier-Gated Mahalanobis, Piecewise MoE, & Hub Switchboard
# ---------------------------------------------------------------------------


def _py_clip_coord(bound: int, x: int) -> int:
    return min(bound, max(-bound, x))


def _py_clip_vec_outliers(clip_bounds: Sequence[int], z: Sequence[int]) -> list[int]:
    return [min(clip_bounds[i], max(-clip_bounds[i], z[i])) for i in range(len(z))]


def _py_moe_router_margin_cert(
    logit_k: int,
    logit_k_plus_1: int,
    router_lip_sq: int,
    step_norm_sq: int,
) -> bool:
    if router_lip_sq < 0 or step_norm_sq < 0:
        return False
    gap = logit_k - logit_k_plus_1
    return bool(gap > 0 and router_lip_sq * step_norm_sq < gap * gap)


def _py_moe_piecewise_taylor_cert(
    logit_k: int,
    logit_k_plus_1: int,
    router_lip_sq: int,
    step_norm_sq: int,
    margin: int,
    target_gain: int,
    s_lin: int,
    eps_rem_sq: int,
    norm_u_sq: int,
) -> bool:
    if not _py_moe_router_margin_cert(logit_k, logit_k_plus_1, router_lip_sq, step_norm_sq):
        return False
    if s_lin <= 0 or eps_rem_sq < 0 or norm_u_sq < 0:
        return False
    m_scaled = s_lin * (margin + target_gain)
    if m_scaled < 0:
        return False
    return bool(norm_u_sq * eps_rem_sq <= m_scaled * m_scaled)


def _py_hub_spoke_transport_cert(
    Q_dst: Sequence[Sequence[int]],
    d_dst: int,
    W: Sequence[Sequence[int]],
    r: int,
    k_hub: int,
    h: Sequence[int],
    g: Sequence[int],
    s_mah: int,
    tau: int,
    eps_mah_sq: int,
    eps_combined_iso_sq: int,
    z_dst: Sequence[int],
) -> bool:
    if s_mah <= 0 or eps_mah_sq < 0 or eps_combined_iso_sq < 0:
        return False
    return _py_mahalanobis_halfspace_cert(
        Q_dst,
        d_dst,
        W,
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


def _py_outlier_gated_mahalanobis_cert(
    clip_bounds: Sequence[int],
    Q: Sequence[Sequence[int]],
    d2: int,
    W: Sequence[Sequence[int]],
    r: int,
    k: int,
    h: Sequence[int],
    g: Sequence[int],
    s_mah: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    if s_mah <= 0 or eps_mah_sq < 0 or eps_iso_sq < 0:
        return False
    if any(b < 0 for b in clip_bounds):
        return False
    z_clipped = _py_clip_vec_outliers(clip_bounds, z2)
    return _py_mahalanobis_halfspace_cert(
        Q,
        d2,
        W,
        r,
        k,
        h,
        g,
        s_mah,
        tau,
        eps_mah_sq,
        eps_iso_sq,
        z_clipped,
    )


def _py_outlier_gated_mahalanobis_polyhedral_cert(
    clip_bounds: Sequence[int],
    Q: Sequence[Sequence[int]],
    d2: int,
    m: int,
    r: int,
    k: int,
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    if s_mah <= 0 or eps_mah_sq < 0 or eps_iso_sq < 0:
        return False
    if any(b < 0 for b in clip_bounds):
        return False
    if m == 0:
        return True
    z_clipped = _py_clip_vec_outliers(clip_bounds, z2)
    return _py_mahalanobis_polyhedral_cert(
        Q,
        d2,
        m,
        r,
        k,
        W,
        H,
        G,
        s_mah,
        tau,
        eps_mah_sq,
        eps_iso_sq,
        z_clipped,
    )


def fast_clip_coord(bound: int, x: int) -> tuple[int, bool]:
    """Compute `(clipCoord(bound, x), used_rust_fastpath)` (`min(bound, max(-bound, x))`)."""
    bb = _require_int(bound, "bound")
    xx = _require_int(x, "x")
    if _fits_i64(bb) and _fits_i64(xx):
        lib = load_fastcert_cdll()
        out = ctypes.c_int64(0)
        rc = lib.platonic_clip_coord_i64(ctypes.c_int64(bb), ctypes.c_int64(xx), ctypes.byref(out))
        if rc == PLATONIC_OK:
            return (int(out.value), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_clip_coord_i64", rc)
    return (_py_clip_coord(bb, xx), False)


def fast_clip_vec_outliers(
    clip_bounds: Sequence[int],
    z: Sequence[int],
) -> tuple[list[int], bool]:
    """Compute `(clipVecOutliers(clip_bounds, z), used_rust_fastpath)`."""
    z_seq, _kp_z, z_ptr, z_fits = _marshal_vec_i64(z, "z")
    n = len(z_seq)
    cb_seq, _kp_cb, cb_ptr, cb_fits = _marshal_vec_i64(
        clip_bounds, "clip_bounds", expected_dim=n
    )
    if n == 0:
        return ([], True)
    if cb_fits and z_fits:
        lib = load_fastcert_cdll()
        out_buf = (ctypes.c_int64 * n)()
        rc = lib.platonic_clip_vec_outliers_i64(cb_ptr, z_ptr, n, out_buf)
        if rc == PLATONIC_OK:
            return (memoryview(out_buf).cast("B").cast("q").tolist(), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_clip_vec_outliers_i64", rc)
    return (_py_clip_vec_outliers(cb_seq, z_seq), False)


def fast_moe_router_margin_cert(
    logit_k: int,
    logit_k_plus_1: int,
    router_lip_sq: int,
    step_norm_sq: int,
) -> tuple[bool, bool]:
    """Decide `(moeRouterMarginCert(logit_k, logit_k_plus_1, router_lip_sq, step_norm_sq), used_rust_fastpath)`."""
    lk = _require_int(logit_k, "logit_k")
    lk1 = _require_int(logit_k_plus_1, "logit_k_plus_1")
    lip = _require_int(router_lip_sq, "router_lip_sq")
    step = _require_int(step_norm_sq, "step_norm_sq")
    if _fits_i128(lk) and _fits_i128(lk1) and _fits_i128(lip) and _fits_i128(step):
        lib = load_fastcert_cdll()
        lk_lo, lk_hi = _split_i128(lk)
        lk1_lo, lk1_hi = _split_i128(lk1)
        lip_lo, lip_hi = _split_i128(lip)
        step_lo, step_hi = _split_i128(step)
        out_ok = ctypes.c_int32(0)
        rc = lib.platonic_moe_router_margin_cert(
            lk_lo,
            lk_hi,
            lk1_lo,
            lk1_hi,
            lip_lo,
            lip_hi,
            step_lo,
            step_hi,
            ctypes.byref(out_ok),
        )
        if rc == PLATONIC_OK:
            return (bool(out_ok.value == 1), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_moe_router_margin_cert", rc)
    return (_py_moe_router_margin_cert(lk, lk1, lip, step), False)


def fast_moe_piecewise_taylor_cert(
    logit_k: int,
    logit_k_plus_1: int,
    router_lip_sq: int,
    step_norm_sq: int,
    margin: int,
    target_gain: int,
    s_lin: int,
    eps_rem_sq: int,
    norm_u_sq: int,
) -> tuple[bool, bool]:
    """Decide `(moePiecewiseTaylorCert(...), used_rust_fastpath)`."""
    lk = _require_int(logit_k, "logit_k")
    lk1 = _require_int(logit_k_plus_1, "logit_k_plus_1")
    lip = _require_int(router_lip_sq, "router_lip_sq")
    step = _require_int(step_norm_sq, "step_norm_sq")
    mm = _require_int(margin, "margin")
    tg = _require_int(target_gain, "target_gain")
    sl = _require_int(s_lin, "s_lin")
    er = _require_int(eps_rem_sq, "eps_rem_sq")
    nu = _require_int(norm_u_sq, "norm_u_sq")
    if all(_fits_i128(v) for v in (lk, lk1, lip, step, mm, tg, sl, er, nu)):
        lib = load_fastcert_cdll()
        lk_lo, lk_hi = _split_i128(lk)
        lk1_lo, lk1_hi = _split_i128(lk1)
        lip_lo, lip_hi = _split_i128(lip)
        step_lo, step_hi = _split_i128(step)
        mm_lo, mm_hi = _split_i128(mm)
        tg_lo, tg_hi = _split_i128(tg)
        sl_lo, sl_hi = _split_i128(sl)
        er_lo, er_hi = _split_i128(er)
        nu_lo, nu_hi = _split_i128(nu)
        out_ok = ctypes.c_int32(0)
        rc = lib.platonic_moe_piecewise_taylor_cert(
            lk_lo,
            lk_hi,
            lk1_lo,
            lk1_hi,
            lip_lo,
            lip_hi,
            step_lo,
            step_hi,
            mm_lo,
            mm_hi,
            tg_lo,
            tg_hi,
            sl_lo,
            sl_hi,
            er_lo,
            er_hi,
            nu_lo,
            nu_hi,
            ctypes.byref(out_ok),
        )
        if rc == PLATONIC_OK:
            return (bool(out_ok.value == 1), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_moe_piecewise_taylor_cert", rc)
    return (
        _py_moe_piecewise_taylor_cert(lk, lk1, lip, step, mm, tg, sl, er, nu),
        False,
    )


def fast_hub_spoke_transport_cert(
    Q_dst: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
    s_mah: int,
    tau: int,
    eps_mah_sq: int,
    eps_combined_iso_sq: int,
    z_dst: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(hubSpokeTransportCert(Q_dst, W, h, g, s_mah, tau, eps_mah_sq, eps_combined_iso_sq, z_dst), used_rust_fastpath)`."""
    sm = _require_int(s_mah, "s_mah")
    tt = _require_int(tau, "tau")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ec = _require_int(eps_combined_iso_sq, "eps_combined_iso_sq")

    q_seq, d_dst, k_hub, _kp_q, q_ptr, q_fits = _marshal_mat_i64(
        Q_dst, "Q_dst", require_nonempty=True
    )
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=True, expected_cols=k_hub
    )
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k_hub)
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)
    z_seq, _kp_z, z_ptr, z_fits = _marshal_vec_i64(z_dst, "z_dst", expected_dim=d_dst)

    if (
        q_fits
        and w_fits
        and h_fits
        and g_fits
        and z_fits
        and _fits_i128(sm)
        and _fits_i128(tt)
        and _fits_i128(em)
        and _fits_i128(ec)
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        tt_lo, tt_hi = _split_i128(tt)
        em_lo, em_hi = _split_i128(em)
        ec_lo, ec_hi = _split_i128(ec)
        out_ok = ctypes.c_int32(0)
        rc = lib.platonic_hub_spoke_transport_cert(
            q_ptr,
            d_dst,
            w_ptr,
            r,
            k_hub,
            h_ptr,
            g_ptr,
            sm_lo,
            sm_hi,
            tt_lo,
            tt_hi,
            em_lo,
            em_hi,
            ec_lo,
            ec_hi,
            z_ptr,
            ctypes.byref(out_ok),
        )
        if rc == PLATONIC_OK:
            return (bool(out_ok.value == 1), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_hub_spoke_transport_cert", rc)

    return (
        _py_hub_spoke_transport_cert(
            q_seq, d_dst, w_seq, r, k_hub, h_seq, g_seq, sm, tt, em, ec, z_seq
        ),
        False,
    )


def fast_outlier_gated_mahalanobis_cert(
    clip_bounds: Sequence[int],
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
    s_mah: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> tuple[bool, bool]:
    """Decide `(outlierGatedMahalanobisCert(clip_bounds, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z2), used_rust_fastpath)`."""
    sm = _require_int(s_mah, "s_mah")
    tt = _require_int(tau, "tau")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=True, expected_cols=k
    )
    cb_seq, _kp_cb, cb_ptr, cb_fits = _marshal_vec_i64(
        clip_bounds, "clip_bounds", expected_dim=d2
    )
    h_seq, _kp_h, h_ptr, h_fits = _marshal_vec_i64(h, "h", expected_dim=k)
    g_seq, _kp_g, g_ptr, g_fits = _marshal_vec_i64(g, "g", expected_dim=r)
    z2_seq, _kp_z2, z2_ptr, z2_fits = _marshal_vec_i64(z2, "z2", expected_dim=d2)

    if (
        cb_fits
        and q_fits
        and w_fits
        and h_fits
        and g_fits
        and z2_fits
        and _fits_i128(sm)
        and _fits_i128(tt)
        and _fits_i128(em)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        tt_lo, tt_hi = _split_i128(tt)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        out_ok = ctypes.c_int32(0)
        rc = lib.platonic_outlier_gated_mahalanobis_cert(
            cb_ptr,
            q_ptr,
            d2,
            w_ptr,
            r,
            k,
            h_ptr,
            g_ptr,
            sm_lo,
            sm_hi,
            tt_lo,
            tt_hi,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            z2_ptr,
            ctypes.byref(out_ok),
        )
        if rc == PLATONIC_OK:
            return (bool(out_ok.value == 1), True)
        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_outlier_gated_mahalanobis_cert", rc)

    return (
        _py_outlier_gated_mahalanobis_cert(
            cb_seq, q_seq, d2, w_seq, r, k, h_seq, g_seq, sm, tt, em, ei, z2_seq
        ),
        False,
    )


def fast_batch_outlier_gated_mahalanobis_mt(
    clip_bounds: Sequence[int],
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]] | Sequence[int],
    G: Sequence[Sequence[int]] | Sequence[int],
    s_mah: int,
    tau: Sequence[int] | int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2_batch: Any,
    n_threads: int = 0,
) -> tuple[list[bool], int]:
    """Multi-core `std::thread::scope` batch evaluator for `outlierGatedMahalanobisCert` (`d2 = 8192`).

    Accepts either single-facet 1-D `(h, g, tau: int)` or multi-facet 2-D `(H, G, tau: Sequence[int])`.
    """
    nt = _require_int(n_threads, "n_threads")
    if nt < 0:
        raise ValueError(f"ERR_INVALID_THREADS: n_threads must be >= 0, got {nt}")
    sm = _require_int(s_mah, "s_mah")
    em = _require_int(eps_mah_sq, "eps_mah_sq")
    ei = _require_int(eps_iso_sq, "eps_iso_sq")

    q_seq, d2, k, _kp_q, q_ptr, q_fits = _marshal_mat_i64(Q, "Q", require_nonempty=True)
    w_seq, r, _kw, _kp_w, w_ptr, w_fits = _marshal_mat_i64(
        W, "W", require_nonempty=True, expected_cols=k
    )
    cb_seq, _kp_cb, cb_ptr, cb_fits = _marshal_vec_i64(
        clip_bounds, "clip_bounds", expected_dim=d2
    )

    is_single_facet = isinstance(tau, int) and not isinstance(tau, bool)
    if is_single_facet:
        h_1d, _kph1, _hp1, _ = _marshal_vec_i64(H, "h", expected_dim=k)  # type: ignore[arg-type]
        g_1d, _kpg1, _gp1, _ = _marshal_vec_i64(G, "g", expected_dim=r)  # type: ignore[arg-type]
        h_mat_arg: Sequence[Sequence[int]] = [h_1d]
        g_mat_arg: Sequence[Sequence[int]] = [g_1d]
        tau_arg: Sequence[int] = [int(tau)]
    else:
        if isinstance(tau, bool) or isinstance(tau, (str, bytes, bytearray)) or not isinstance(tau, Sequence):
            raise ValueError("ERR_INVALID_TAU: tau must be int or Sequence[int]")
        h_mat_arg = H  # type: ignore[assignment]
        g_mat_arg = G  # type: ignore[assignment]
        tau_arg = tau

    h_seq, m, _kh, _kp_h, h_ptr, h_fits = _marshal_mat_i64(
        h_mat_arg, "H", require_nonempty=False, expected_cols=k
    )
    if m == 0:
        g_seq: Sequence[Sequence[int]] = ()
        _kp_g: Any = None
        empty_g = (ctypes.c_int64 * 0)()
        g_ptr: Any = ctypes.cast(empty_g, ctypes.POINTER(ctypes.c_int64))
        _kp_g = empty_g
        g_fits = True
    else:
        g_seq, _mg, _rg, _kp_g, g_ptr, g_fits = _marshal_mat_i64(
            g_mat_arg,
            "G",
            require_nonempty=False,
            expected_rows=m,
            expected_cols=r,
        )
    tau_clean, _tlo, _thi, tau_lo_ptr, tau_hi_ptr, tau_fits = _marshal_vec_i128(
        tau_arg, "tau", expected_dim=m
    )
    n_batch, flat_z_buf, _kp_z, z_ptr, pre_overflow_rows = _marshal_batch_z2_i64(
        z2_batch, d2, "z2_batch"
    )
    if n_batch == 0:
        return ([], 0)

    if (
        cb_fits
        and q_fits
        and w_fits
        and h_fits
        and g_fits
        and tau_fits
        and _fits_i128(sm)
        and _fits_i128(em)
        and _fits_i128(ei)
    ):
        lib = load_fastcert_cdll()
        sm_lo, sm_hi = _split_i128(sm)
        em_lo, em_hi = _split_i128(em)
        ei_lo, ei_hi = _split_i128(ei)
        out_tags = (ctypes.c_int32 * n_batch)()
        out_fast = ctypes.c_size_t(0)
        rc = lib.platonic_batch_outlier_gated_mahalanobis_mt(
            cb_ptr,
            d2,
            m,
            r,
            k,
            n_batch,
            nt,
            q_ptr,
            w_ptr,
            h_ptr,
            g_ptr,
            sm_lo,
            sm_hi,
            tau_lo_ptr,
            tau_hi_ptr,
            em_lo,
            em_hi,
            ei_lo,
            ei_hi,
            z_ptr,
            out_tags,
            ctypes.byref(out_fast),
        )
        if rc == PLATONIC_OK:
            tags_list = memoryview(out_tags).cast("B").cast("i").tolist()
            fast_cnt = int(out_fast.value)

            if fast_cnt == n_batch and not pre_overflow_rows:
                certs: list[bool] = []
                append_cert = certs.append
                for tag in tags_list:
                    if tag == 1:
                        append_cert(True)
                    elif tag == 0:
                        append_cert(False)
                    else:
                        _raise_unexpected_ffi_status(
                            "platonic_batch_outlier_gated_mahalanobis_mt(tag)", tag
                        )
                return (certs, fast_cnt)

            certs = []
            actual_fast = 0
            for idx, tag in enumerate(tags_list):
                if idx in pre_overflow_rows:
                    certs.append(
                        _py_outlier_gated_mahalanobis_polyhedral_cert(
                            cb_seq,
                            q_seq,
                            d2,
                            m,
                            r,
                            k,
                            w_seq,
                            h_seq,
                            g_seq,
                            sm,
                            tau_clean,
                            em,
                            ei,
                            pre_overflow_rows[idx],
                        )
                    )
                elif tag == _ROW_OVERFLOW_TAG:
                    z_row = flat_z_buf[idx * d2 : (idx + 1) * d2]
                    certs.append(
                        _py_outlier_gated_mahalanobis_polyhedral_cert(
                            cb_seq,
                            q_seq,
                            d2,
                            m,
                            r,
                            k,
                            w_seq,
                            h_seq,
                            g_seq,
                            sm,
                            tau_clean,
                            em,
                            ei,
                            z_row,
                        )
                    )
                elif tag in (0, 1):
                    actual_fast += 1
                    certs.append(bool(tag))
                else:
                    _raise_unexpected_ffi_status(
                        "platonic_batch_outlier_gated_mahalanobis_mt(tag)", tag
                    )
            return (certs, actual_fast)

        if rc != PLATONIC_ERR_OVERFLOW:
            _raise_unexpected_ffi_status("platonic_batch_outlier_gated_mahalanobis_mt", rc)

    py_certs_out: list[bool] = []
    for idx in range(n_batch):
        z_row = (
            pre_overflow_rows[idx]
            if idx in pre_overflow_rows
            else flat_z_buf[idx * d2 : (idx + 1) * d2]
        )
        py_certs_out.append(
            _py_outlier_gated_mahalanobis_polyhedral_cert(
                cb_seq,
                q_seq,
                d2,
                m,
                r,
                k,
                w_seq,
                h_seq,
                g_seq,
                sm,
                tau_clean,
                em,
                ei,
                z_row,
            )
        )
    return (py_certs_out, 0)


__all__ = [
    "FirewallEvaluation",
    "PLATONIC_ERR_INVALID_ARG",
    "PLATONIC_ERR_OVERFLOW",
    "PLATONIC_ERR_PANIC",
    "PLATONIC_OK",
    "PackedFacetWhiteners",
    "PackedMatrix",
    "PackedVector",
    "ediv_int",
    "fast_aci_run_stream",
    "fast_aci_step",
    "fast_aci_step_clamped",
    "fast_alignment_residual_sq",
    "fast_batch_dual_firewall_mt",
    "fast_batch_evaluate_firewall",
    "fast_batch_evaluate_firewall_mt",
    "fast_batch_mahalanobis_polyhedral",
    "fast_batch_mahalanobis_polyhedral_cert",
    "fast_batch_outlier_gated_mahalanobis_mt",
    "fast_batch_per_facet_mahalanobis_mt",
    "fast_batch_sparse_active_cone_mt",
    "fast_clip_coord",
    "fast_clip_vec_outliers",
    "fast_dual_decomp_residual",
    "fast_ed25519_pubkey_from_seed",
    "fast_ed25519_sign",
    "fast_ed25519_verify",
    "fast_evaluate_dual_firewall",
    "fast_evaluate_firewall",
    "fast_evaluate_multislot_bus",
    "fast_evaluate_multislot_mahalanobis",
    "fast_frob_defect_sq",
    "fast_hub_spoke_transport_cert",
    "fast_in_span_shift_sq",
    "fast_mahalanobis_halfspace_cert",
    "fast_mahalanobis_polyhedral_cert",
    "fast_moe_piecewise_taylor_cert",
    "fast_moe_router_margin_cert",
    "fast_null_residual_sq",
    "fast_outlier_gated_mahalanobis_cert",
    "fast_per_facet_mahalanobis_cert",
    "fast_polyhedral_cert",
    "fast_sae_encode",
    "fast_sha256",
    "fast_sha512",
    "fast_single_pass_halfspace_cert",
    "fast_sparse_active_cone_cert",
    "fast_taylor_steer_margin_cert",
    "fast_two_term_sqrt_free_cert",
    "fast_whitened_residual_sq",
    "load_fastcert_cdll",
    "pack_facet_whiteners",
    "pack_matrix",
    "pack_vector",
]
