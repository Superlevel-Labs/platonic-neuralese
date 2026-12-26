#!/usr/bin/env python3
"""Unit and differential tests for the Rust `i128` + `u256` certificate kernel (`platonic.fast_cert`)."""

from __future__ import annotations

import array
import ast
import ctypes
from fractions import Fraction
import itertools
import math
import pathlib
import random
import sys
from types import ModuleType
from typing import Any

import pytest

from platonic import dual_shift_cert, fast_cert, rational_cert
from platonic.fast_cert import (
    FirewallEvaluation,
    PLATONIC_ERR_INVALID_ARG,
    PLATONIC_ERR_OVERFLOW,
    PLATONIC_ERR_PANIC,
    PLATONIC_OK,
    ediv_int,
    fast_alignment_residual_sq,
    fast_batch_dual_firewall_mt,
    fast_batch_evaluate_firewall,
    fast_batch_evaluate_firewall_mt,
    fast_batch_mahalanobis_polyhedral,
    fast_batch_per_facet_mahalanobis_mt,
    fast_dual_decomp_residual,
    fast_evaluate_dual_firewall,
    fast_evaluate_firewall,
    fast_evaluate_multislot_bus,
    fast_evaluate_multislot_mahalanobis,
    fast_frob_defect_sq,
    fast_in_span_shift_sq,
    fast_mahalanobis_halfspace_cert,
    fast_mahalanobis_polyhedral_cert,
    fast_null_residual_sq,
    fast_per_facet_mahalanobis_cert,
    fast_polyhedral_cert,
    fast_sae_encode,
    fast_single_pass_halfspace_cert,
    fast_taylor_steer_margin_cert,
    fast_two_term_sqrt_free_cert,
    fast_whitened_residual_sq,
    load_fastcert_cdll,
    pack_facet_whiteners,
    pack_matrix,
    pack_vector,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FAST_CERT_PATH = REPO_ROOT / "python" / "platonic" / "fast_cert.py"


def _lean_ediv_ref(x: int, q: int) -> int:
    """Exact reference for Lean 4 `Int.ediv` when `q > 0` (`floor(Fraction(x, q))`)."""
    assert q > 0
    f = Fraction(x, q)
    k = f.numerator // f.denominator
    assert 0 <= x - q * k < q
    return k


def _ref_single_pass_halfspace(
    Q: list[list[int]], h: list[int], tau: int, eps_align_sq: int, z2: list[int]
) -> bool:
    u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
    m2 = rational_cert.dot(h, u2) - tau
    return bool(0 <= m2 and rational_cert.normSq(h) * eps_align_sq <= m2 * m2)


def _ref_polyhedral(
    Q: list[list[int]],
    H: list[list[int]],
    tau: list[int],
    eps_align_sq: int,
    z2: list[int],
) -> bool:
    u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
    for r, h_row in enumerate(H):
        mr = rational_cert.dot(h_row, u2) - tau[r]
        if not (0 <= mr and rational_cert.normSq(h_row) * eps_align_sq <= mr * mr):
            return False
    return True


def _ref_sae_encode(D: list[list[int]], bias: list[int], u: list[int]) -> list[int]:
    return [max(0, rational_cert.dot(row, u) - bias[r]) for r, row in enumerate(D)]


def _ref_evaluate_firewall(
    Q: list[list[int]],
    h: list[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2: list[int],
) -> tuple[str, list[int] | None]:
    null_sq = rational_cert.NullResidualSq(s, Q, z2)
    if null_sq > eps_null_sq:
        return ("RejectNullAnomaly", None)
    if q <= 0:
        return ("AbstainMargin", None)
    u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
    code = [_lean_ediv_ref(val, q) for val in u2]
    scaled_code = [q * c for c in code]
    l1_h = sum(abs(x) for x in h)
    m_eff = rational_cert.dot(h, scaled_code) - q * l1_h - tau
    if 0 <= m_eff and rational_cert.normSq(h) * eps_align_sq <= m_eff * m_eff:
        return ("PassQuantized", code)
    return ("AbstainMargin", None)


def test_negative_coordinate_euclidean_quantization_parity() -> None:
    """Rust `i64::div_euclid` matches Lean `Int.ediv` on negative coordinates."""
    assert ediv_int(-1, 4) == -1
    assert ediv_int(-4, 4) == -1
    assert ediv_int(-5, 4) == -2
    assert ediv_int(0, 4) == 0
    assert ediv_int(3, 4) == 0
    assert ediv_int(4, 4) == 1

    for q in (1, 2, 3, 4, 7, 10, 16):
        for x in range(-35, 36):
            got = ediv_int(x, q)
            expected = _lean_ediv_ref(x, q)
            assert got == expected, f"ediv_int({x}, {q}) = {got} != {expected}"
            assert 0 <= x - q * got < q

    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    assert ediv_int(i64_min, 1) == i64_min
    assert ediv_int(i64_min, 4) == -(1 << 61)
    assert ediv_int(i64_min + 1, 4) == -(1 << 61)
    assert ediv_int(i64_max, 4) == (1 << 61) - 1
    huge_neg = -((1 << 100) + 1)
    assert ediv_int(huge_neg, 4) == _lean_ediv_ref(huge_neg, 4)

    for bad_q in (0, -1, -4):
        with pytest.raises(ValueError, match="ERR_INVALID_STEP"):
            ediv_int(-5, bad_q)


def test_i128_overflow_escalates_cleanly_to_exact_bigint() -> None:
    """d=4096, k=8, s=10^6 overflow in `i128` returns -2 over FFI and escalates cleanly."""
    d = 4096
    k = 8
    s = 10**6
    Q = [[s if i == j else 0 for j in range(k)] for i in range(d)]
    z2 = [10**6] * d

    lib = load_fastcert_cdll()
    q_packed = pack_matrix(Q)
    z_packed = pack_vector(z2)
    out_lo = ctypes.c_uint64(0)
    out_hi = ctypes.c_int64(0)
    rc = lib.platonic_null_residual_sq(
        ctypes.c_int64(s),
        q_packed.ctypes_ptr,
        ctypes.c_size_t(d),
        ctypes.c_size_t(k),
        z_packed.ctypes_ptr,
        ctypes.byref(out_lo),
        ctypes.byref(out_hi),
    )
    assert rc == PLATONIC_ERR_OVERFLOW

    val, fast = fast_null_residual_sq(s, Q, z2)
    assert fast is False
    expected = (d - k) * (10**36)
    assert expected > (1 << 127) - 1
    assert val == expected
    assert val == rational_cert.NullResidualSq(s, Q, z2)

    # Overflow escalation across all remaining entrypoints
    huge_entry = 1 << 62
    P_big = [[huge_entry, huge_entry] for _ in range(8)]
    def_val, def_fast = fast_frob_defect_sq(1, P_big)
    assert def_fast is False
    assert def_val == rational_cert.ScaledStiefelDefectSq(1, P_big)

    Q_big = [[-huge_entry, -huge_entry] for _ in range(8)]
    z_big = [huge_entry] * 8
    al_val, al_fast = fast_alignment_residual_sq(P_big, Q_big, z_big, z_big)
    assert al_fast is False
    assert al_val == rational_cert.AlignmentResidualSq(P_big, Q_big, z_big, z_big)

    sp_ok, sp_fast = fast_single_pass_halfspace_cert(
        P_big, [huge_entry, huge_entry], 0, 1, z_big
    )
    assert sp_fast is False
    assert sp_ok == _ref_single_pass_halfspace(P_big, [huge_entry, huge_entry], 0, 1, z_big)

    poly_ok, poly_fast = fast_polyhedral_cert(
        P_big, [[huge_entry, huge_entry]], [0], 1, z_big
    )
    assert poly_fast is False
    assert poly_ok == _ref_polyhedral(P_big, [[huge_entry, huge_entry]], [0], 1, z_big)

    sae_out, sae_fast = fast_sae_encode([[huge_entry, huge_entry]], [0], [1 << 120, 1 << 120])
    assert sae_fast is False
    assert sae_out == _ref_sae_encode([[huge_entry, huge_entry]], [0], [1 << 120, 1 << 120])

    fw_tag, fw_code, fw_fast = fast_evaluate_firewall(
        Q, [1] * k, s, 4, 0, 10, expected - 1, z2
    )
    assert fw_fast is False
    assert (fw_tag, fw_code) == ("RejectNullAnomaly", None)

    fw_tag2, fw_code2, fw_fast2 = fast_evaluate_firewall(
        Q, [1] * k, s, 4, 0, 10, expected + 100, z2
    )
    assert fw_fast2 is False
    assert (fw_tag2, fw_code2) == _ref_evaluate_firewall(
        Q, [1] * k, s, 4, 0, 10, expected + 100, z2
    )


def test_u256_squared_margin_boundary() -> None:
    """`normSq(h) * epsAlignSq <= m * m` with factors `(1 << 100) + 7` (> 2^200) on Rust fastpath."""
    factor = (1 << 100) + 7
    assert factor * factor > (1 << 200)

    h = [1 << 50, 2, 1, 1, 1]
    assert rational_cert.normSq(h) == factor

    Q = [[1, 0, 0, 0, 0]]
    z2 = [1 << 50]

    # 1. Exact equality: m = factor; LHS = factor^2 <= factor^2 -> True
    ok_eq, fast_eq = fast_single_pass_halfspace_cert(Q, h, -7, factor, z2)
    assert fast_eq is True
    assert ok_eq is True

    # 2. Reduce m by 1 (m' = factor - 1): LHS = factor^2 > (factor - 1)^2 -> False
    ok_lt, fast_lt = fast_single_pass_halfspace_cert(Q, h, -6, factor, z2)
    assert fast_lt is True
    assert ok_lt is False

    # 3. Distinguish m^2 - 1 vs m^2 directly: (factor - 1)(factor + 1) = factor^2 - 1 <= factor^2 -> True
    h_minus = [1 << 50, 2, 1, 1, 0]
    assert rational_cert.normSq(h_minus) == factor - 1
    ok_m2_minus_1, fast_m2_minus_1 = fast_single_pass_halfspace_cert(
        Q, h_minus, -7, factor + 1, z2
    )
    assert fast_m2_minus_1 is True
    assert ok_m2_minus_1 is True

    # 4. Increase eps_align_sq by 1 on h: LHS = factor * (factor + 1) > factor^2 -> False
    ok_exceed, fast_exceed = fast_single_pass_halfspace_cert(Q, h, -7, factor + 1, z2)
    assert fast_exceed is True
    assert ok_exceed is False

    # 5. Non-positive eps_align_sq <= 0 with m >= 0 is immediately True on Rust fastpath
    ok_neg_eps, fast_neg_eps = fast_single_pass_halfspace_cert(Q, h, -7, -999_999, z2)
    assert fast_neg_eps is True
    assert ok_neg_eps is True

    # 6. Polyhedral and firewall also use exact u256 limb comparison on the Rust fastpath
    H = [h, h_minus]
    ok_poly, fast_poly = fast_polyhedral_cert(Q, H, [-7, -7], factor, z2)
    assert fast_poly is True
    assert ok_poly is True

    ok_poly_fail, fast_poly_fail = fast_polyhedral_cert(Q, H, [-7, -6], factor + 1, z2)
    assert fast_poly_fail is True
    assert ok_poly_fail is False

    l1_h = (1 << 50) + 5
    tau_fw = (1 << 100) - l1_h - factor
    tag_pass, code_pass, fast_fw_pass = fast_evaluate_firewall(
        Q, h, 1, 1, tau_fw, factor, 1 << 120, z2
    )
    assert fast_fw_pass is True
    assert tag_pass == "PassQuantized"
    assert code_pass == [1 << 50, 0, 0, 0, 0]

    tag_abs, code_abs, fast_fw_abs = fast_evaluate_firewall(
        Q, h, 1, 1, tau_fw + 1, factor, 1 << 120, z2
    )
    assert fast_fw_abs is True
    assert tag_abs == "AbstainMargin"
    assert code_abs is None


def test_randomized_differential_parity_against_reference() -> None:
    """Randomized parity across Stiefel defect, alignment, null residual, polyhedral, SAE, and firewall."""
    rng = random.Random(20261114)
    for trial in range(40):
        d1 = rng.choice([1, 3, 6, 17])
        d2 = rng.choice([2, 4, 9, 19])
        k = rng.choice([1, 2, 5])
        m = rng.choice([0, 1, 3, 9])
        s = rng.choice([-10, -1, 0, 1, 7, 100])
        q = rng.choice([-3, 0, 1, 4, 9])

        P = [[rng.randint(-40, 40) for _ in range(k)] for _ in range(d1)]
        Q = [[rng.randint(-40, 40) for _ in range(k)] for _ in range(d2)]
        z1 = [rng.randint(-50, 50) for _ in range(d1)]
        z2 = [rng.randint(-50, 50) for _ in range(d2)]
        h = [rng.randint(-20, 20) for _ in range(k)]
        H = [[rng.randint(-20, 20) for _ in range(k)] for _ in range(m)]
        tau_vec = [rng.randint(-500, 500) for _ in range(m)]
        tau = rng.randint(-500, 500)
        eps_align_sq = rng.choice([-5, 0, 10, 5000, 500_000])
        null_ref = rational_cert.NullResidualSq(s, Q, z2)
        eps_null_sq = null_ref + rng.choice([-1, 0, 50])

        def_val, def_fast = fast_frob_defect_sq(s, P)
        assert def_fast is True, f"trial={trial}"
        assert def_val == rational_cert.ScaledStiefelDefectSq(s, P)

        al_val, al_fast = fast_alignment_residual_sq(P, Q, z1, z2)
        assert al_fast is True
        assert al_val == rational_cert.AlignmentResidualSq(P, Q, z1, z2)

        nr_val, nr_fast = fast_null_residual_sq(s, Q, z2)
        assert nr_fast is True
        assert nr_val == null_ref

        sp_val, sp_fast = fast_single_pass_halfspace_cert(Q, h, tau, eps_align_sq, z2)
        assert sp_fast is True
        assert sp_val == _ref_single_pass_halfspace(Q, h, tau, eps_align_sq, z2)

        poly_val, poly_fast = fast_polyhedral_cert(Q, H, tau_vec, eps_align_sq, z2)
        assert poly_fast is True
        assert poly_val == _ref_polyhedral(Q, H, tau_vec, eps_align_sq, z2)

        u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
        D = [[rng.randint(-15, 15) for _ in range(k)] for _ in range(m + 2)]
        bias = [rng.randint(-200, 200) for _ in range(m + 2)]
        sae_val, sae_fast = fast_sae_encode(D, bias, u2)
        assert sae_fast is True
        assert sae_val == _ref_sae_encode(D, bias, u2)

        fw_tag, fw_code, fw_fast = fast_evaluate_firewall(
            Q, h, s, q, tau, eps_align_sq, eps_null_sq, z2
        )
        assert fw_fast is True
        assert (fw_tag, fw_code) == _ref_evaluate_firewall(
            Q, h, s, q, tau, eps_align_sq, eps_null_sq, z2
        )


def test_firewall_three_regimes_and_lsb_invariance() -> None:
    """Verify PassQuantized, AbstainMargin, RejectNullAnomaly, and LSB ker(Q^T) invariance."""
    Q = [
        [1, 0],
        [0, 1],
        [0, 0],
        [0, 0],
    ]
    h = [2, -1]
    s = 1
    q = 4
    z2_clean = [-1, -5, 0, 0]
    tag_clean, code_clean, fast_clean = fast_evaluate_firewall(Q, h, s, q, -20, 12, 10, z2_clean)
    assert fast_clean is True
    assert tag_clean == "PassQuantized"
    assert code_clean == [-1, -2]

    ev = FirewallEvaluation(tag_clean, code_clean, fast_clean)
    assert ev.decision == "PassQuantized"
    assert ev.code == [-1, -2]
    assert ev.used_rust_fastpath is True
    with pytest.raises(AttributeError):
        ev.decision = "Other"  # type: ignore[misc]

    # Regime-2 sub-noise-floor LSB stego in ker(Q^T)
    z2_lsb_null = [-1, -5, 1, -2]
    tag_lsb, code_lsb, fast_lsb = fast_evaluate_firewall(Q, h, s, q, -20, 12, 10, z2_lsb_null)
    assert fast_lsb is True
    assert tag_lsb == "PassQuantized"
    assert code_lsb == code_clean

    # Regime-3 sub-quantum perturbation in span(Q)
    z2_subq = [-2, -6, 0, 0]
    tag_subq, code_subq, fast_subq = fast_evaluate_firewall(Q, h, s, q, -20, 12, 10, z2_subq)
    assert fast_subq is True
    assert tag_subq == "PassQuantized"
    assert code_subq == code_clean

    # Regime-1 suprathreshold null anomaly
    z2_supra = [-1, -5, 3, 2]
    tag_rej, code_rej, fast_rej = fast_evaluate_firewall(Q, h, s, q, -20, 12, 10, z2_supra)
    assert fast_rej is True
    assert (tag_rej, code_rej) == ("RejectNullAnomaly", None)

    # Margin abstention
    tag_abs, code_abs, fast_abs = fast_evaluate_firewall(Q, h, s, q, -20, 13, 10, z2_clean)
    assert fast_abs is True
    assert (tag_abs, code_abs) == ("AbstainMargin", None)

    # Priority: RejectNullAnomaly wins before checking q <= 0 (matching Lean evaluateFirewall)
    tag_prio, code_prio, fast_prio = fast_evaluate_firewall(Q, h, s, 0, -20, 12, 10, z2_supra)
    assert fast_prio is True
    assert (tag_prio, code_prio) == ("RejectNullAnomaly", None)

    tag_q0, code_q0, fast_q0 = fast_evaluate_firewall(Q, h, s, 0, -20, 12, 10, z2_clean)
    assert fast_q0 is True
    assert (tag_q0, code_q0) == ("AbstainMargin", None)


def test_ffi_status_codes_and_panic_catch_unwind() -> None:
    """Verify raw FFI returns 0 (OK), -1 (invalid arg/null), -2 (overflow), and -3 (caught panic)."""
    lib = load_fastcert_cdll()

    assert lib.platonic_test_catch_unwind(ctypes.c_int32(0)) == PLATONIC_OK
    assert lib.platonic_test_catch_unwind(ctypes.c_int32(1)) == PLATONIC_ERR_PANIC

    out_i64 = ctypes.c_int64(0)
    assert (
        lib.platonic_ediv_i64(ctypes.c_int64(-5), ctypes.c_int64(0), ctypes.byref(out_i64))
        == PLATONIC_ERR_INVALID_ARG
    )
    assert (
        lib.platonic_ediv_i64(ctypes.c_int64(-5), ctypes.c_int64(4), None)
        == PLATONIC_ERR_INVALID_ARG
    )

    out_lo = ctypes.c_uint64(0)
    out_hi = ctypes.c_int64(0)
    assert (
        lib.platonic_frob_defect_sq(
            ctypes.c_int64(1),
            None,
            ctypes.c_size_t(4),
            ctypes.c_size_t(2),
            ctypes.byref(out_lo),
            ctypes.byref(out_hi),
        )
        == PLATONIC_ERR_INVALID_ARG
    )


def test_validation_guards_packed_buffers_and_stdlib_hygiene() -> None:
    """Reject bools/floats/ragged inputs, test PackedMatrix/PackedVector, and enforce stdlib + bytecode hygiene."""
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        ediv_int(True, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        ediv_int(4, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_frob_defect_sq(False, [[1, 0], [0, 1]])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_frob_defect_sq(1, [[True, 0], [0, 1]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_frob_defect_sq(1, [[1.5, 0], [0, 1]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="ERR_INVALID_MAT"):
        fast_frob_defect_sq(1, "not_a_matrix")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_VEC"):
        fast_null_residual_sq(1, [[1, 0], [0, 1]], "ab")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_null_residual_sq(1, [[1, 0], [0, 1]], [True, 0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_single_pass_halfspace_cert([[1, 0]], [1, 0], True, 1, [1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_single_pass_halfspace_cert([[1, 0]], [1, 0], 0, False, [1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fast_evaluate_firewall([[1, 0]], [1, 0], 1, True, 0, 1, 1, [1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_EMPTY_MAT"):
        fast_frob_defect_sq(1, [])
    with pytest.raises(ValueError, match="ERR_EMPTY_MAT"):
        fast_frob_defect_sq(1, [[]])
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fast_frob_defect_sq(1, [[1, 2], [3]])
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fast_alignment_residual_sq([[1, 0]], [[1, 0, 0]], [1], [1])
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fast_null_residual_sq(1, [[1, 0], [0, 1]], [1])
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fast_polyhedral_cert([[1, 0], [0, 1]], [[1, 0]], [0, 0], 5, [1, 2])
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fast_sae_encode([[1, 0], [0, 1]], [0], [1, 2])

    # Empty facet / SAE edge cases (m = 0)
    assert fast_polyhedral_cert([[1, 0], [0, 1]], [], [], 5, [1, 2]) == (True, True)
    assert fast_sae_encode([], [], [1, 2]) == ([], True)
    assert fast_sae_encode([[], []], [-3, 4], []) == ([3, 0], True)

    # PackedMatrix / PackedVector zero-copy fastpath parity
    Q = [[3, -1], [2, 4], [-5, 1]]
    Qp = pack_matrix(Q)
    zp = pack_vector([7, -3, 2])
    hp = pack_vector([2, 1])
    assert fast_null_residual_sq(10, Qp, zp) == fast_null_residual_sq(10, Q, [7, -3, 2])
    assert fast_evaluate_firewall(Qp, hp, 10, 3, 5, 100, 10**9, zp) == fast_evaluate_firewall(
        Q, [2, 1], 10, 3, 5, 100, 10**9, [7, -3, 2]
    )

    src = FAST_CERT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(FAST_CERT_PATH))
    allowed = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.level == 0, "Relative imports disallowed for standalone exec(compile(...)) loading"
            assert node.module.split(".")[0] in allowed, f"Non-stdlib import: {node.module}"

    standalone_mod = ModuleType("platonic_fast_cert_standalone_probe")
    standalone_mod.__file__ = str(FAST_CERT_PATH)
    exec(compile(src, str(FAST_CERT_PATH), "exec"), standalone_mod.__dict__)
    assert standalone_mod.ediv_int(-5, 4) == -2

    rational_cert.assert_clean_bytecode(REPO_ROOT)


def _ref_whitened_residual_sq(
    W: list[list[int]],
    P: list[list[int]],
    Q: list[list[int]],
    z1: list[int],
    z2: list[int],
) -> int:
    u1 = rational_cert.matVec(rational_cert.transpose(P), z1)
    u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
    du = [u1[j] - u2[j] for j in range(len(u1))]
    w_du = rational_cert.matVec(W, du) if W else []
    return rational_cert.normSq(w_du)


def _ref_dual_decomp_residual(
    s: int, W: list[list[int]], h: list[int], g: list[int]
) -> list[int]:
    k = len(h)
    wt_g = [sum(W[l_idx][j] * g[l_idx] for l_idx in range(len(g))) for j in range(k)]
    return [s * h[j] - wt_g[j] for j in range(k)]


def _ref_two_term_sqrt_free_cert(x_sq: int, y_sq: int, m_bound: int) -> bool:
    if m_bound < 0 or x_sq < 0 or y_sq < 0:
        return False
    m_sq = m_bound * m_bound
    if x_sq + y_sq > m_sq:
        return False
    diff = m_sq - x_sq - y_sq
    return bool(4 * x_sq * y_sq <= diff * diff)


def _ref_mahalanobis_halfspace_cert(
    Q: list[list[int]],
    W: list[list[int]],
    h: list[int],
    g: list[int],
    s: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: list[int],
) -> bool:
    u2 = rational_cert.matVec(rational_cert.transpose(Q), z2)
    m2 = rational_cert.dot(h, u2) - tau
    if m2 < 0:
        return False
    r_h = _ref_dual_decomp_residual(s, W, h, g)
    norm_sq_g = rational_cert.normSq(g)
    norm_sq_rh = rational_cert.normSq(r_h)
    return _ref_two_term_sqrt_free_cert(norm_sq_g * eps_mah_sq, norm_sq_rh * eps_iso_sq, s * m2)


def _ref_mahalanobis_polyhedral_cert(
    Q: list[list[int]],
    W: list[list[int]],
    H: list[list[int]],
    G: list[list[int]],
    s: int,
    tau: list[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: list[int],
) -> bool:
    for f_idx in range(len(H)):
        if not _ref_mahalanobis_halfspace_cert(
            Q, W, H[f_idx], G[f_idx], s, tau[f_idx], eps_mah_sq, eps_iso_sq, z2
        ):
            return False
    return True


def test_u512_two_term_sqrt_free_exact_boundary() -> None:
    """Exact `4 * x_sq * y_sq <= (m_bound^2 - x_sq - y_sq)^2` in `[u64; 8]` `u512`."""
    # 1. Literal `(1 << 120) + 9` and `(1 << 120) + 25` probe near boundary
    x_lit = (1 << 120) + 9
    y_lit = (1 << 120) + 25
    two_xy_ceil = math.isqrt(4 * x_lit * y_lit - 1) + 1
    m_min_sq = x_lit + y_lit + two_xy_ceil
    m_lit = math.isqrt(m_min_sq - 1) + 1
    assert (m_lit * m_lit) ** 2 > (1 << 242)

    ok_lit, fast_lit = fast_two_term_sqrt_free_cert(x_lit, y_lit, m_lit)
    assert fast_lit is True
    assert ok_lit is True
    assert ok_lit == _ref_two_term_sqrt_free_cert(x_lit, y_lit, m_lit)

    ok_lit_lo, fast_lit_lo = fast_two_term_sqrt_free_cert(x_lit, y_lit, m_lit - 1)
    assert fast_lit_lo is True
    assert ok_lit_lo is False
    assert ok_lit_lo == _ref_two_term_sqrt_free_cert(x_lit, y_lit, m_lit - 1)

    # 2. Exact integer saturation `4 * X * Y == (M^2 - X - Y)^2` with M^4 > 2^244 and > 2^257 (> u256::MAX)
    for a, b in [
        ((1 << 60) + 3, (1 << 60) + 5),
        (11 * (1 << 60) + 3, 11 * (1 << 60) + 5),
    ]:
        x_sq = a * a
        y_sq = b * b
        m_bound = a + b
        diff = m_bound * m_bound - x_sq - y_sq
        assert 4 * x_sq * y_sq == diff * diff
        assert (m_bound * m_bound) ** 2 > (1 << 242)

        ok_sat, fast_sat = fast_two_term_sqrt_free_cert(x_sq, y_sq, m_bound)
        assert fast_sat is True
        assert ok_sat is True

        # +1 breach on x_sq or y_sq -> 4*(X+1)*Y > (D-1)^2 -> False
        ok_bx, fast_bx = fast_two_term_sqrt_free_cert(x_sq + 1, y_sq, m_bound)
        assert fast_bx is True
        assert ok_bx is False

        ok_by, fast_by = fast_two_term_sqrt_free_cert(x_sq, y_sq + 1, m_bound)
        assert fast_by is True
        assert ok_by is False

        ok_bm, fast_bm = fast_two_term_sqrt_free_cert(x_sq, y_sq, m_bound - 1)
        assert fast_bm is True
        assert ok_bm is False

    assert ((11 * (1 << 60) + 3 + 11 * (1 << 60) + 5) ** 4) > (1 << 256)

    # 3. Direct > u256::MAX `diff^2` (> 2^320) AND 402-bit `4*X*Y == D^2` inside Mahalanobis halfspace cert
    ok_huge_d, fast_huge_d = fast_two_term_sqrt_free_cert(x_lit, y_lit, (1 << 80) + 7)
    assert fast_huge_d is True
    assert ok_huge_d is True

    # In mahalanobis_halfspace_cert, normSq(g) * eps_mah_sq and normSq(r_h) * eps_iso_sq are u256 products (> 2^200),
    # so 4 * X * Y and D^2 are > 2^402 (> u256::MAX) with exact saturation!
    g_vec = [1 << 50, 3]  # normSq = 2^100 + 9
    eps_mah = (1 << 100) + 9
    # Choose s = 1, W = 0_{2x2}, h = [1 << 50, 5] => r_h = h, normSq(r_h) = 2^100 + 25
    W_zero = [[0, 0], [0, 0]]
    h_vec = [1 << 50, 5]
    eps_iso = (1 << 100) + 25
    m_target = ((1 << 100) + 9) + ((1 << 100) + 25)  # = 2^101 + 34
    Q_1 = [[1, 0]]
    z2_1 = [1 << 50]  # dot(h, Q^T z2) = 2^100 => tau = 2^100 - m_target
    tau_sat = (1 << 100) - m_target

    ok_mah_sat, fast_mah_sat = fast_mahalanobis_halfspace_cert(
        Q_1, W_zero, h_vec, g_vec, 1, tau_sat, eps_mah, eps_iso, z2_1
    )
    assert fast_mah_sat is True
    assert ok_mah_sat is True

    ok_mah_breach, fast_mah_breach = fast_mahalanobis_halfspace_cert(
        Q_1, W_zero, h_vec, g_vec, 1, tau_sat + 1, eps_mah, eps_iso, z2_1
    )
    assert fast_mah_breach is True
    assert ok_mah_breach is False

    # 4. Sign guards: negative x_sq, y_sq, or m_bound must return False on Rust fastpath
    assert fast_two_term_sqrt_free_cert(-1, 0, 10) == (False, True)
    assert fast_two_term_sqrt_free_cert(0, -1, 10) == (False, True)
    assert fast_two_term_sqrt_free_cert(0, 0, -1) == (False, True)
    assert fast_two_term_sqrt_free_cert(0, 0, 0) == (True, True)


def test_mahalanobis_polyhedral_cert_parity_and_overflow() -> None:
    """Check Mahalanobis certs (incl. k=6 dilution witness, r_h != 0, and s * m2 i128 overflow fallback)."""
    # 1. k = 6 dilution witness: coord 0 is tightly aligned (|du_0| <= 1), coords 1..5 have huge noise (du_j = 50)
    k = 6
    P = [row[:] for row in [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]]
    Q = [row[:] for row in P]
    z1 = [20, 50, -50, 50, -50, 50]
    z2 = [21, 0, 0, 0, 0, 0]
    # Isotropic residual = 1 + 5 * 2500 = 12501
    eps_iso_sq = 12501
    al_sq, al_fast = fast_alignment_residual_sq(P, Q, z1, z2)
    assert al_fast is True and al_sq == eps_iso_sq

    # Whitener W scales aligned coord 0 by 100 and downweights noisy coords 1..5 by 1:
    # W * du = [-100, 50, -50, 50, -50, 50] => WhitenedResidualSq = 10000 + 5*2500 = 22500
    W = [
        [100, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ]
    w_sq, w_fast = fast_whitened_residual_sq(W, P, Q, z1, z2)
    assert w_fast is True
    assert w_sq == _ref_whitened_residual_sq(W, P, Q, z1, z2) == 22500

    # Safety probe h = [10, 0, 0, 0, 0, 0], s = 100, g = [10, 0, 0, 0, 0, 0] + deliberate rounding defect:
    # Choose g = [10, 1, 0, 0, 0, 0] so r_h = s*h - W^T g = [0, -1, 0, 0, 0, 0] != 0!
    h = [10, 0, 0, 0, 0, 0]
    g = [10, 1, 0, 0, 0, 0]
    s = 100
    tau = 50  # m2 = 10 * 21 - 50 = 160; source dot(h, P^T z1) = 200 >= 50
    r_h, rh_fast = fast_dual_decomp_residual(s, W, h, g)
    assert rh_fast is True
    assert r_h == [0, -1, 0, 0, 0, 0] == _ref_dual_decomp_residual(s, W, h, g)

    # Isotropic singlePassHalfspaceCert FAILS due to orthogonal noise dilution (100 * 12501 = 1,250,100 > 160^2 = 25,600)
    iso_ok, iso_fast = fast_single_pass_halfspace_cert(Q, h, tau, eps_iso_sq, z2)
    assert iso_fast is True and iso_ok is False

    # Mahalanobis halfspace cert SUCCEEDS with nonzero dualDecompResidual!
    mah_ok, mah_fast = fast_mahalanobis_halfspace_cert(Q, W, h, g, s, tau, w_sq, eps_iso_sq, z2)
    assert mah_fast is True
    assert mah_ok is True
    assert mah_ok == _ref_mahalanobis_halfspace_cert(Q, W, h, g, s, tau, w_sq, eps_iso_sq, z2)

    # 2. Randomized parity across m-facet polyhedral Mahalanobis cones (including r != k and r_h != 0)
    rng = random.Random(2026111403)
    for _ in range(35):
        d1 = rng.choice([2, 5, 11])
        d2 = rng.choice([3, 7, 13])
        k_dim = rng.choice([1, 3, 6])
        r_dim = rng.choice([0, 1, k_dim, k_dim + 2])
        m_dim = rng.choice([0, 1, 4])
        s_val = rng.choice([-5, 0, 1, 10, 250])

        P_r = [[rng.randint(-15, 15) for _ in range(k_dim)] for _ in range(d1)]
        Q_r = [[rng.randint(-15, 15) for _ in range(k_dim)] for _ in range(d2)]
        W_r = [[rng.randint(-12, 12) for _ in range(k_dim)] for _ in range(r_dim)]
        z1_r = [rng.randint(-30, 30) for _ in range(d1)]
        z2_r = [rng.randint(-30, 30) for _ in range(d2)]
        H_r = [[rng.randint(-10, 10) for _ in range(k_dim)] for _ in range(m_dim)]
        G_r = [[rng.randint(-10, 10) for _ in range(r_dim)] for _ in range(m_dim)]
        tau_r = [rng.randint(-400, 400) for _ in range(m_dim)]
        eps_m = rng.choice([-3, 0, 50, 50_000])
        eps_i = rng.choice([-2, 0, 50, 50_000])

        wr_val, wr_fast = fast_whitened_residual_sq(W_r, P_r, Q_r, z1_r, z2_r)
        assert wr_fast is True
        assert wr_val == _ref_whitened_residual_sq(W_r, P_r, Q_r, z1_r, z2_r)

        mp_val, mp_fast = fast_mahalanobis_polyhedral_cert(
            Q_r, W_r, H_r, G_r, s_val, tau_r, eps_m, eps_i, z2_r
        )
        assert mp_fast is True
        assert mp_val == _ref_mahalanobis_polyhedral_cert(
            Q_r, W_r, H_r, G_r, s_val, tau_r, eps_m, eps_i, z2_r
        )

    # 3. Overflow when `s * m2` overflows `i128` -> FFI returns -2 and Python int fallback computes exact result
    Q_ov = [[1, 0], [0, 1]]
    W_ov = [[1, 0], [0, 1]]
    h_ov = [1, 0]
    g_ov = [1, 0]
    s_ov = 1 << 40
    tau_ov = -(1 << 100)  # m2 = 1 + 2^100 (fits in i128), but s * m2 > 2^140 overflows i128!
    z2_ov = [1, 0]

    ov_ok, ov_fast = fast_mahalanobis_halfspace_cert(
        Q_ov, W_ov, h_ov, g_ov, s_ov, tau_ov, 100, 100, z2_ov
    )
    assert ov_fast is False
    assert ov_ok is True
    assert ov_ok == _ref_mahalanobis_halfspace_cert(
        Q_ov, W_ov, h_ov, g_ov, s_ov, tau_ov, 100, 100, z2_ov
    )

    ov_poly_ok, ov_poly_fast = fast_mahalanobis_polyhedral_cert(
        Q_ov, W_ov, [h_ov], [g_ov], s_ov, [tau_ov], 100, 100, z2_ov
    )
    assert ov_poly_fast is False
    assert ov_poly_ok is True


def test_zero_copy_batch_firewall_and_mahalanobis_strided_safety() -> None:
    """N=64, d2=2560, k=8 zero-copy memoryview/array('q'), strided mv[::2], and -2 row escalation."""
    rng = random.Random(2026111404)
    n_batch = 64
    d2 = 2560
    k = 8
    m_facets = 3
    r_dim = 8
    scale = 10_000
    quant_step = 64

    Q = [[(scale if i == j else 0) + rng.randint(-6, 6) for j in range(k)] for i in range(d2)]
    W = [[(scale if i == j else 0) + rng.randint(-5, 5) for j in range(k)] for i in range(r_dim)]
    h = [rng.choice([-2500, 2000, 3500]) for _ in range(k)]
    H = [[rng.choice([-2000, 1500, 3000]) for _ in range(k)] for _ in range(m_facets)]
    G = [row[:] for row in H]
    tau_fw = -400_000_000
    tau_poly = [-400_000_000, 100_000_000, -200_000_000]
    eps_align_sq = 2_000_000_000_000
    eps_mah_sq = 2_000_000_000_000

    rows: list[list[int]] = []
    sample_nulls: list[int] = []
    for b_idx in range(n_batch):
        z = [rng.randint(-300, 300) for _ in range(d2)]
        for j in range(k):
            z[j] = rng.randint(-2000, 5000)
        if b_idx % 4 == 0:
            z[k + 1] += scale * 4  # suprathreshold null anomaly
        rows.append(z)
        if b_idx < 12 and b_idx % 4 != 0:
            sample_nulls.append(rational_cert.NullResidualSq(scale, Q, z))
    eps_null_sq = sorted(sample_nulls)[len(sample_nulls) // 2] * 2

    expected_fw = [
        fast_evaluate_firewall(Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, z)[:2]
        for z in rows
    ]
    expected_mah = [
        _ref_mahalanobis_polyhedral_cert(
            Q, W, H, G, scale, tau_poly, eps_mah_sq, eps_align_sq, z
        )
        for z in rows
    ]

    # 1. Contiguous `array('q')` and 2D `memoryview` zero-copy fastpath
    flat_arr = array.array("q")
    for z in rows:
        flat_arr.extend(z)
    mv_2d = memoryview(flat_arr).cast("B").cast("q", shape=(n_batch, d2))
    assert mv_2d.c_contiguous and mv_2d.itemsize == 8

    fw_arr_out, fw_arr_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, flat_arr
    )
    assert fw_arr_fast == n_batch
    assert fw_arr_out == expected_fw

    fw_mv_out, fw_mv_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, mv_2d
    )
    assert fw_mv_fast == n_batch
    assert fw_mv_out == expected_fw

    mah_mv_out, mah_mv_fast = fast_batch_mahalanobis_polyhedral(
        Q, W, H, G, scale, tau_poly, eps_mah_sq, eps_align_sq, mv_2d
    )
    assert mah_mv_fast == n_batch
    assert mah_mv_out == expected_mah

    # 2. Non-contiguous sliced 2D `mv[::2]` AND 1D `mv_interleaved[::2]` AND read-only `memoryview(bytes)`
    doubled_arr = array.array("q")
    sentinel = [999_999] * d2
    for z in rows:
        doubled_arr.extend(z)
        doubled_arr.extend(sentinel)
    mv_2d_strided = memoryview(doubled_arr).cast("B").cast("q", shape=(2 * n_batch, d2))[::2]
    assert not mv_2d_strided.c_contiguous

    fw_strided_out, fw_strided_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, mv_2d_strided
    )
    assert fw_strided_fast == n_batch
    assert fw_strided_out == expected_fw

    mah_strided_out, mah_strided_fast = fast_batch_mahalanobis_polyhedral(
        Q, W, H, G, scale, tau_poly, eps_mah_sq, eps_align_sq, mv_2d_strided
    )
    assert mah_strided_fast == n_batch
    assert mah_strided_out == expected_mah

    interleaved_1d = array.array("q")
    for x in flat_arr:
        interleaved_1d.append(x)
        interleaved_1d.append(-777_777)
    mv_1d_strided = memoryview(interleaved_1d)[::2]
    assert not mv_1d_strided.c_contiguous
    fw_1d_out, fw_1d_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, mv_1d_strided
    )
    assert fw_1d_fast == n_batch
    assert fw_1d_out == expected_fw

    ro_mv = memoryview(flat_arr.tobytes()).cast("q", shape=(n_batch, d2))
    assert ro_mv.readonly
    fw_ro_out, fw_ro_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, ro_mv
    )
    assert fw_ro_fast == n_batch
    assert fw_ro_out == expected_fw

    # 3. Single injected overflow row (`row_status == -2`) escalates ONLY that row to Python `int`
    s_ov = 10**6
    Q_ov = [[s_ov if i == j else 0 for j in range(k)] for i in range(d2)]
    rows_ov = [[rng.randint(-20, 20) for _ in range(d2)] for _ in range(n_batch)]
    overflow_idx = 17
    rows_ov[overflow_idx] = [10**6] * d2  # NullResidualSq > 2^127 at s=10^6, d2=2560!

    ov_arr = array.array("q")
    for z in rows_ov:
        ov_arr.extend(z)
    mv_ov = memoryview(ov_arr).cast("B").cast("q", shape=(n_batch, d2))

    fw_ov_out, fw_ov_fast = fast_batch_evaluate_firewall(
        Q_ov, h, s_ov, quant_step, 0, 100, 10**28, mv_ov
    )
    assert fw_ov_fast == n_batch - 1
    for idx in range(n_batch):
        ref_dec = _ref_evaluate_firewall(Q_ov, h, s_ov, quant_step, 0, 100, 10**28, rows_ov[idx])
        assert fw_ov_out[idx] == ref_dec

    # Mahalanobis batch single-row overflow (`s * m2` > i128::MAX on row 23 only)
    rows_mah_ov = [[rng.randint(-10, 10) for _ in range(d2)] for _ in range(n_batch)]
    rows_mah_ov[23][0] = 1 << 62
    Q_mah_ov = [
        [(1 << 35) if (i == 0 and j == 0) else (1 if i == j else 0) for j in range(k)]
        for i in range(d2)
    ]
    H_mah_ov = [[(1 << 29) if j == 0 else 1 for j in range(k)]]
    G_mah_ov = [[1 for _ in range(r_dim)]]
    mah_ov_arr = array.array("q")
    for z in rows_mah_ov:
        mah_ov_arr.extend(z)
    mah_ov_out, mah_ov_fast = fast_batch_mahalanobis_polyhedral(
        Q_mah_ov, W, H_mah_ov, G_mah_ov, 1 << 20, [0], 100, 100, mah_ov_arr
    )
    assert mah_ov_fast == n_batch - 1
    for idx in range(n_batch):
        assert mah_ov_out[idx] == _ref_mahalanobis_polyhedral_cert(
            Q_mah_ov, W, H_mah_ov, G_mah_ov, 1 << 20, [0], 100, 100, rows_mah_ov[idx]
        )

    # Shared facet dual-residual norm overflow (`(s * H[0][0])^2 > i128::MAX`) escalates all rows cleanly
    H_facet_ov = [[(1 << 35) if j == 0 else 1 for j in range(k)]]
    mah_all_ov_out, mah_all_ov_fast = fast_batch_mahalanobis_polyhedral(
        Q_mah_ov, W, H_facet_ov, G_mah_ov, 1 << 30, [0], 100, 100, mah_ov_arr
    )
    assert mah_all_ov_fast == 0
    for idx in range(n_batch):
        assert mah_all_ov_out[idx] == _ref_mahalanobis_polyhedral_cert(
            Q_mah_ov, W, H_facet_ov, G_mah_ov, 1 << 30, [0], 100, 100, rows_mah_ov[idx]
        )

    # 4. Raw FFI misaligned pointer check (`(ptr as usize) % align_of::<i64>() != 0` -> -1)
    lib = load_fastcert_cdll()
    raw_bytes = (ctypes.c_uint8 * 64)()
    misaligned_addr = ctypes.addressof(raw_bytes) + 1
    misaligned_i64_ptr = ctypes.cast(ctypes.c_void_p(misaligned_addr), ctypes.POINTER(ctypes.c_int64))
    out_tags = (ctypes.c_int32 * 1)()
    out_codes = (ctypes.c_int64 * k)()
    out_fast = ctypes.c_size_t(0)
    q_p = pack_matrix(Q)
    h_p = pack_vector(h)
    rc_misaligned = lib.platonic_batch_evaluate_firewall_i64(
        ctypes.c_size_t(d2),
        ctypes.c_size_t(k),
        ctypes.c_size_t(1),
        q_p.ctypes_ptr,
        h_p.ctypes_ptr,
        ctypes.c_int64(scale),
        ctypes.c_int64(quant_step),
        ctypes.c_uint64(0),
        ctypes.c_int64(0),
        ctypes.c_uint64(100),
        ctypes.c_int64(0),
        ctypes.c_uint64(1000),
        ctypes.c_int64(0),
        misaligned_i64_ptr,
        out_tags,
        out_codes,
        ctypes.byref(out_fast),
    )
    assert rc_misaligned == PLATONIC_ERR_INVALID_ARG

    # 5. Buffer dtype/ndim/type validation guards & Sequence out-of-i64 row escalation
    with pytest.raises(ValueError, match="ERR_INVALID_BUFFER_DTYPE"):
        fast_batch_evaluate_firewall(
            Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, array.array("d", [0.0] * d2)
        )
    with pytest.raises(ValueError, match="ERR_INVALID_BUFFER_DTYPE"):
        fast_batch_evaluate_firewall(
            Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, array.array("Q", [0] * d2)
        )
    mv_3d = memoryview(flat_arr).cast("B").cast("q", shape=(2, n_batch // 2, d2))
    with pytest.raises(ValueError, match="ERR_INVALID_BATCH_NDIM"):
        fast_batch_evaluate_firewall(
            Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, mv_3d
        )
    with pytest.raises(ValueError, match="ERR_INVALID_BATCH"):
        fast_batch_evaluate_firewall(
            Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, b"raw_bytes"
        )
    assert fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, []
    ) == ([], 0)

    seq_with_bigint = [row[:] for row in rows[:4]]
    seq_with_bigint[2][0] = 1 << 80
    seq_out, seq_fast = fast_batch_evaluate_firewall(
        Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, seq_with_bigint
    )
    assert seq_fast == 3
    for idx in range(4):
        assert seq_out[idx] == _ref_evaluate_firewall(
            Q, h, scale, quant_step, tau_fw, eps_align_sq, eps_null_sq, seq_with_bigint[idx]
        )


def test_v04_dual_firewall_priority_and_pure_in_span_detection() -> None:
    """Verify v0.4 4-regime `fast_evaluate_dual_firewall` and `fast_in_span_shift_sq` parity and overflow escalation."""
    s = 100
    s_mah = 100
    s_span = 10
    q_step = 4
    Q = [[100, 0], [0, 100], [0, 0], [0, 0]]
    W = [[100, 0], [0, 100]]
    W_span = [[10, 0], [0, 10]]
    mu_span = [0, 0]
    h = [10, 0]
    g = [10, 0]
    tau = 16_000
    eps_mah_sq = 4
    eps_iso_sq = 4
    eps_null_sq = 1_000_000
    eps_span_sq = 100_000_000_000

    # 1. Pure in-span shift z2 = [500, 0, 0, 0]: NullResidualSq == 0 (3-regime passes!), Dual rejects!
    z_shift = [500, 0, 0, 0]
    fw3_dec, _fw3_code, fw3_fast = fast_evaluate_firewall(
        Q, h, s, q_step, tau, 4, eps_null_sq, z_shift
    )
    assert fw3_dec == "PassQuantized" and fw3_fast is True

    span_val, span_fast = fast_in_span_shift_sq(W_span, mu_span, s_span, Q, z_shift)
    assert span_fast is True
    assert span_val == dual_shift_cert.in_span_shift_sq(W_span, mu_span, s_span, Q, z_shift)

    d_dec, d_code, d_fast = fast_evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_step,
        tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z_shift,
    )
    ref_shift = dual_shift_cert.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_step,
        tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z_shift,
    )
    assert d_fast is True
    assert (d_dec, d_code) == ref_shift == ("RejectInSpanShift", None)

    # 2. Simultaneous null + in-span anomaly -> Gate 1 (`RejectNullAnomaly`) strictly wins
    z_both = [500, 0, 50, 0]
    b_dec, b_code, b_fast = fast_evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_step,
        tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z_both,
    )
    assert b_fast is True
    assert (b_dec, b_code) == ("RejectNullAnomaly", None)

    # 3. Clean nominal pass and margin abstain (including q_step <= 0)
    for z_probe, q_probe, expected_dec in [
        ([20, -3, 0, 0], q_step, "PassQuantized"),
        ([15, 0, 0, 0], q_step, "AbstainMargin"),
        ([20, -3, 0, 0], 0, "AbstainMargin"),
    ]:
        ev_dec, ev_code, ev_fast = fast_evaluate_dual_firewall(
            Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_probe,
            tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z_probe,
        )
        ref = dual_shift_cert.evaluate_dual_firewall(
            Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_probe,
            tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z_probe,
        )
        assert ev_fast is True
        assert ev_dec == expected_dec
        assert (ev_dec, ev_code) == ref

    # 4. Intentional i128 overflow -> seamless Python bigint fallback (`used_rust_fastpath=False`)
    ov_dec, ov_code, ov_fast = fast_evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, 1_000_000_000, s_mah, s_span, q_step,
        tau, eps_mah_sq, eps_iso_sq, 1 << 200, eps_span_sq, [1 << 55, 0, 1, 0],
    )
    ref_ov = dual_shift_cert.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, 1_000_000_000, s_mah, s_span, q_step,
        tau, eps_mah_sq, eps_iso_sq, 1 << 200, eps_span_sq, [1 << 55, 0, 1, 0],
    )
    assert ov_fast is False
    assert (ov_dec, ov_code) == ref_ov


def test_v04_per_facet_wide_cone_taylor_pullback_and_multislot_bus() -> None:
    """Verify heterogeneous/wide per-facet cones, Taylor u512 margin pullback, and multi-slot bus parity."""
    rng = random.Random(20260403)

    # 1. Heterogeneous per-facet ranks r_j in {1, 2, 3} with zero-padded pack_facet_whiteners
    d2, k, m = 24, 6, 3
    Q_het = [[(100 if i == j else 0) + rng.randint(-3, 3) for j in range(k)] for i in range(d2)]
    H_het = [[rng.randint(-20, 20) for _ in range(k)] for _ in range(m)]
    W_het = [
        [[rng.randint(-50, 50) for _ in range(k)]],
        [[rng.randint(-50, 50) for _ in range(k)] for _ in range(2)],
        [[rng.randint(-50, 50) for _ in range(k)] for _ in range(3)],
    ]
    G_het = [[12], [-5, 9], [-8, 15, 7]]
    ef_het = [400, 900, 1600]
    pf_het = pack_facet_whiteners(W_het, G_het, k)
    assert pf_het.r_f == 3

    # At the exact boundary of each facet, where a misplaced row of zeros shows: the kernel must
    # certify the largest tau that the reference certifies, and refuse the next one
    far = 2_000_000  # -far is certified and far is refused, for every facet
    for _ in range(12):
        z_probe = [rng.randint(-40, 40) for _ in range(d2)]
        for facet in range(m):
            tau_het = [-far] * m
            lo, hi = -far, far
            while hi - lo > 1:
                tau_het[facet] = (lo + hi) // 2
                if dual_shift_cert.per_facet_mahalanobis_cert(
                    Q_het, W_het, H_het, G_het, 100, tau_het, ef_het, 500, z_probe
                ):
                    lo = tau_het[facet]
                else:
                    hi = tau_het[facet]
            assert -far < lo and hi < far
            for tau_facet, certified in ((lo, True), (hi, False)):
                tau_het[facet] = tau_facet
                assert fast_per_facet_mahalanobis_cert(
                    Q_het, pf_het, H_het, G_het, 100, tau_het, ef_het, 500, z_probe
                ) == (certified, True)

    # 2. Wide cone m = 64, k = 32, r_f = 2
    d_w, k_w, m_w, r_w = 64, 32, 64, 2
    Q_w = [[(100 if i == j else 0) for j in range(k_w)] for i in range(d_w)]
    W_w = [[[rng.randint(-40, 40) for _ in range(k_w)] for _ in range(r_w)] for _ in range(m_w)]
    H_w = [[rng.randint(-15, 15) for _ in range(k_w)] for _ in range(m_w)]
    G_w = [[rng.randint(-15, 15) for _ in range(r_w)] for _ in range(m_w)]
    z_w = [rng.randint(-25, 25) for _ in range(d_w)]
    for tau_val in (-2_000_000, 2_000_000):
        tau_vec = [tau_val] * m_w
        ef_vec = [1_000] * m_w
        ok_w, fast_w = fast_per_facet_mahalanobis_cert(
            Q_w, W_w, H_w, G_w, 100, tau_vec, ef_vec, 1_000, z_w
        )
        ref_w = dual_shift_cert.per_facet_mahalanobis_cert(
            Q_w, W_w, H_w, G_w, 100, tau_vec, ef_vec, 1_000, z_w
        )
        assert fast_w is True
        assert ok_w == ref_w

    # 3. Nonlinear Taylor steer margin pullback at exact u512 boundary
    M_pull = [[5, 0], [0, 3]]
    J_mat = [[1, 0], [0, 1], [0, 0]]
    gamma_w = [2, 0, 0]
    ok_t, fast_t = fast_taylor_steer_margin_cert(
        M_pull, J_mat, gamma_w, s_rem=10, alpha=3, base_readout=10, tau_out=60, eps_rem_sq=2_500
    )
    ref_t = dual_shift_cert.taylor_steer_margin_cert(
        M_pull, J_mat, gamma_w, 10, 3, 10, 60, 2_500
    )
    assert fast_t is True and ok_t is True and ok_t == ref_t

    ok_t_fail, fast_t_fail = fast_taylor_steer_margin_cert(
        M_pull, J_mat, gamma_w, s_rem=10, alpha=3, base_readout=10, tau_out=60, eps_rem_sq=2_501
    )
    ref_t_fail = dual_shift_cert.taylor_steer_margin_cert(
        M_pull, J_mat, gamma_w, 10, 3, 10, 60, 2_501
    )
    assert fast_t_fail is True and ok_t_fail is False and ok_t_fail == ref_t_fail

    ok_t_negs, fast_t_negs = fast_taylor_steer_margin_cert(
        M_pull, J_mat, gamma_w, s_rem=0, alpha=3, base_readout=10, tau_out=60, eps_rem_sq=2_500
    )
    assert fast_t_negs is True and ok_t_negs is False

    # 4. Multi-slot L_lat = 4 bus (`PassPacket` and `HaltedSlot` at slot 2)
    Q_ms = [[100, 0], [0, 100], [0, 0], [0, 0]]
    W_ms = [[100, 0], [0, 100]]
    H_ms = [[10, 0], [0, 10], [10, 10], [10, -10]]
    G_ms = [[10, 0], [0, 10], [10, 10], [10, -10]]
    tau_ms = [100, 100, 100, 100]
    slots_pass = [[25, 5, 0, 0], [5, 25, 0, 0], [20, 20, 0, 0], [30, -10, 0, 0]]
    res_pass, pass_fast = fast_evaluate_multislot_mahalanobis(
        Q_ms, W_ms, H_ms, G_ms, 100, 100, 4, tau_ms, 4, 4, 1_000_000, slots_pass
    )
    ref_pass = dual_shift_cert.evaluate_multislot_mahalanobis(
        Q_ms, W_ms, H_ms, G_ms, 100, 100, 4, tau_ms, 4, 4, 1_000_000, slots_pass
    )
    assert pass_fast is True and res_pass == ref_pass and res_pass[0] == "PassPacket"

    slots_halt = [[25, 5, 0, 0], [5, 25, 0, 0], [25, 5, 50, 0], [30, -10, 0, 0]]
    res_halt, halt_fast = fast_evaluate_multislot_mahalanobis(
        Q_ms, W_ms, H_ms, G_ms, 100, 100, 4, tau_ms, 4, 4, 1_000_000, slots_halt
    )
    ref_halt = dual_shift_cert.evaluate_multislot_mahalanobis(
        Q_ms, W_ms, H_ms, G_ms, 100, 100, 4, tau_ms, 4, 4, 1_000_000, slots_halt
    )
    assert halt_fast is True and res_halt == ref_halt == ("HaltedSlot", 2)

    Ws_ms = [[10, 0], [0, 10]]
    bus_pass, bus_fast = fast_evaluate_multislot_bus(
        Q_ms, W_ms, Ws_ms, [0, 0], H_ms, G_ms, 100, 100, 10, 4,
        tau_ms, 4, 4, 1_000_000, 1_000_000_000_000, slots_pass,
    )
    assert bus_fast is True and bus_pass[0] == "PassPacket"

    slots_shift_halt = [[25, 5, 0, 0], [500, 0, 0, 0], [20, 20, 0, 0], [30, -10, 0, 0]]
    bus_halt, bus_halt_fast = fast_evaluate_multislot_bus(
        Q_ms, W_ms, Ws_ms, [0, 0], H_ms, G_ms, 100, 100, 10, 4,
        tau_ms, 4, 4, 1_000_000, 1_000_000_000_000, slots_shift_halt,
    )
    assert bus_halt_fast is True and bus_halt == ("HaltedSlot", 1)


def test_v04_multicore_batch_determinism_and_overflow_across_threads() -> None:
    """Verify bit-for-bit identical results across `n_threads in {0, 1, 2, 3, 4, 7, 8}` including `-2` overflow rows."""
    rng = random.Random(20260404)
    d2, k, r, r_s, m = 48, 8, 4, 4, 6
    n_batch = 53  # non-multiple of 4 to exercise both 4-row tiles and scalar tail chunks
    s = 1_000
    s_mah = 1_000
    s_span = 10
    q_step = 16

    Q = [[(s if i == j else 0) + rng.randint(-3, 3) for j in range(k)] for i in range(d2)]
    W = [[(s_mah if i == j else 0) + rng.randint(-3, 3) for j in range(k)] for i in range(r)]
    W_span = [[(10 if i == j else 0) + rng.randint(-1, 1) for j in range(k)] for i in range(r_s)]
    mu_span = [0] * k
    h = [rng.choice([-40, 50, 80]) for _ in range(k)]
    g = h[:r]
    tau = -10_000
    eps_align_sq = 100_000_000
    eps_mah_sq = 100_000_000
    eps_iso_sq = 100_000_000
    eps_null_sq = (s**4) * (d2 * 80 * 80) * 2
    eps_span_sq = (10 * s_span * s * 1_500) ** 2

    rows: list[list[int]] = []
    for idx in range(n_batch):
        row = [rng.randint(-40, 40) for _ in range(d2)]
        if idx in (7, 29, 51):
            row[0] = 1 << 58  # triggers i128 overflow in NullResidualSq -> Python bigint fallback!
        elif idx % 5 == 0:
            row[0] = 3_000  # pure in-span shift
        elif idx % 5 == 1:
            row[k + 1] = 8_000  # null anomaly
        rows.append(row)

    ref_fw = [
        _ref_evaluate_firewall(Q, h, s, q_step, tau, eps_align_sq, eps_null_sq, r_vec)
        for r_vec in rows
    ]
    ref_dual = [
        dual_shift_cert.evaluate_dual_firewall(
            Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_step,
            tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, r_vec,
        )
        for r_vec in rows
    ]

    W_facets = [[[rng.randint(-30, 30) for _ in range(k)] for _ in range(2)] for _ in range(m)]
    H_facets = [[rng.randint(-20, 20) for _ in range(k)] for _ in range(m)]
    G_facets = [[rng.randint(-20, 20) for _ in range(2)] for _ in range(m)]
    tau_facets = [-500_000] * m
    ef_facets = [10_000] * m
    ref_pf = [
        dual_shift_cert.per_facet_mahalanobis_cert(
            Q, W_facets, H_facets, G_facets, s_mah, tau_facets, ef_facets, 10_000, r_vec
        )
        for r_vec in rows
    ]

    for nt in (0, 1, 2, 3, 4, 7, 8):
        out_fw, fast_fw = fast_batch_evaluate_firewall_mt(
            Q, h, s, q_step, tau, eps_align_sq, eps_null_sq, rows, n_threads=nt
        )
        assert fast_fw == n_batch - 3
        assert out_fw == ref_fw

        out_dual, fast_dual = fast_batch_dual_firewall_mt(
            Q, W, W_span, mu_span, h, g, s, s_mah, s_span, q_step,
            tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, rows, n_threads=nt,
        )
        assert fast_dual == n_batch - 3
        assert out_dual == ref_dual

        out_pf, fast_pf = fast_batch_per_facet_mahalanobis_mt(
            Q, W_facets, H_facets, G_facets, s_mah, tau_facets, ef_facets, 10_000, rows, n_threads=nt
        )
        assert out_pf == ref_pf
        assert fast_pf == n_batch


# ---------------------------------------------------------------------------
# Ed25519, Integer Online Conformal (ACI), & m = 256 Sparse Cones
# ---------------------------------------------------------------------------


def test_v05_forbid_unsafe_on_all_four_safe_core_rust_modules() -> None:
    """Verify `#![forbid(unsafe_code)]` on line 1 of arith.rs, ed25519.rs, receipt.rs, and bin/platonic_verify.rs."""
    crate_dir = REPO_ROOT / "runtime" / "platonic_fastcert_rs"
    for rel in (
        "src/arith.rs",
        "src/ed25519.rs",
        "src/receipt.rs",
        "src/bin/platonic_verify.rs",
    ):
        rs_path = crate_dir / rel
        assert rs_path.is_file(), f"missing {rs_path}"
        first_line = rs_path.read_text(encoding="utf-8").splitlines()[0].strip()
        assert first_line == "#![forbid(unsafe_code)]", f"{rel} line 1 was {first_line!r}"


def test_v05_sha512_and_rfc8032_ed25519_vectors_and_strict_malleability() -> None:
    """Verify FIPS 180-4 SHA-512 and RFC 8032 Ed25519 vectors + S+L / y>=p / -0 strict rejection."""
    import hashlib
    from platonic.fast_cert import (
        fast_ed25519_pubkey_from_seed,
        fast_ed25519_sign,
        fast_ed25519_verify,
        fast_sha512,
    )
    from platonic.receipt_codec import (
        _ED25519_L,
        _ED25519_P,
        _ed25519_clamp_seed,
        _ed25519_point_decompress_strict,
        ed25519_pubkey_from_seed_py,
        ed25519_sign_py,
        ed25519_verify_py,
        make_malleable_sig_s_plus_l_py,
    )

    for length in (0, 1, 3, 55, 111, 112, 113, 127, 128, 129, 256, 4096):
        payload = bytes(((i * 131) + 17) & 0xFF for i in range(length))
        assert fast_sha512(payload) == hashlib.sha512(payload).digest()

    # Official RFC 8032 Section 7.1 Vectors 1, 2, and 3
    rfc_vectors = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            b"",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            bytes.fromhex("72"),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            bytes.fromhex("af82"),
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
    ]
    for seed_hex, pk_hex, msg, sig_hex in rfc_vectors:
        seed = bytes.fromhex(seed_hex)
        exp_pk = bytes.fromhex(pk_hex)
        exp_sig = bytes.fromhex(sig_hex)
        assert fast_ed25519_pubkey_from_seed(seed) == exp_pk
        assert ed25519_pubkey_from_seed_py(seed) == exp_pk
        assert fast_ed25519_sign(seed, msg) == exp_sig
        assert ed25519_sign_py(seed, msg) == exp_sig
        assert fast_ed25519_verify(exp_pk, msg, exp_sig) is True
        assert ed25519_verify_py(exp_pk, msg, exp_sig) is True

        # Reject S + L malleability
        mal_sig = make_malleable_sig_s_plus_l_py(exp_sig)
        assert fast_ed25519_verify(exp_pk, msg, mal_sig) is False
        assert ed25519_verify_py(exp_pk, msg, mal_sig) is False

        # Reject flipped message or wrong pubkey
        assert fast_ed25519_verify(exp_pk, msg + b"\x01", exp_sig) is False
        other_pk = fast_ed25519_pubkey_from_seed(bytes([seed[0] ^ 0xFF]) + seed[1:])
        assert fast_ed25519_verify(other_pk, msg, exp_sig) is False

    # Reject all 40 non-canonical encodings: y >= p with either sign bit, and "-0" (x = 0, that is
    # y = 1 or y = p - 1, with the sign bit set)
    p, sign_bit = _ED25519_P, 1 << 255
    noncanonical = [y | s for y in range(p, sign_bit) for s in (0, sign_bit)]
    noncanonical += [1 | sign_bit, (p - 1) | sign_bit]
    assert len(noncanonical) == 40
    for number in noncanonical:
        assert _ed25519_point_decompress_strict(number.to_bytes(32, "little")) is None

    # With R = the neutral point (0, 1) and S = k * a the signature equation holds, so only the
    # decoder can refuse the three other ways to write that R
    seed, pk, msg = bytes.fromhex(rfc_vectors[1][0]), bytes.fromhex(rfc_vectors[1][1]), b"\x72"
    scalar_a = _ed25519_clamp_seed(seed)[0]
    for number, accepted in (
        (1, True),
        (1 | sign_bit, False),
        (p + 1, False),
        ((p + 1) | sign_bit, False),
    ):
        r_enc = number.to_bytes(32, "little")
        k = int.from_bytes(hashlib.sha512(r_enc + pk + msg).digest(), "little")
        sig = r_enc + (k * scalar_a % _ED25519_L).to_bytes(32, "little")
        assert fast_ed25519_verify(pk, msg, sig) is accepted
        assert ed25519_verify_py(pk, msg, sig) is accepted


def test_v05_fast_aci_step_clamped_stream_and_i128_overflow_fallback() -> None:
    """Verify exact parity of `fast_aci_step`, `fast_aci_step_clamped`, and `fast_aci_run_stream` with `online_hybrid_cert`."""
    from platonic import online_hybrid_cert
    from platonic.fast_cert import (
        fast_aci_run_stream,
        fast_aci_step,
        fast_aci_step_clamped,
    )

    rng = random.Random(20261115)
    scores = [rng.randint(0, 5000) for _ in range(120)] + [
        rng.randint(4000, 12000) for _ in range(120)
    ]

    # 1. Unclamped stream + telescoping identity
    res_fast, used_fast = fast_aci_run_stream(2500, 50, 1, 10, scores)
    res_ref = online_hybrid_cert.aci_run_stream(2500, 50, 1, 10, scores)
    assert used_fast is True
    assert res_fast == res_ref
    assert res_fast["final_theta"] - 2500 == 50 * (
        10 * res_fast["error_count"] - 1 * len(scores)
    )

    # 2. Clamped stream keeping squared threshold >= theta_min = 0 during long clean stretch
    clean_scores = [0] * 80 + [900] * 40
    clamped_fast, used_fast_c = fast_aci_run_stream(
        100, 30, 1, 10, clean_scores, theta_min=0, theta_max=2000
    )
    clamped_ref = online_hybrid_cert.aci_run_stream(
        100, 30, 1, 10, clean_scores, theta_min=0, theta_max=2000
    )
    assert used_fast_c is True
    assert clamped_fast == clamped_ref
    assert min(clamped_fast["thresholds_post"]) >= 0

    # 3. Single-step `i128` overflow fallback (`> 2^127`)
    huge_theta = (1 << 127) - 5
    step_val, step_fast = fast_aci_step(100, 1, 10, huge_theta, huge_theta + 10)
    assert step_fast is False
    assert step_val == online_hybrid_cert.aci_step(100, 1, 10, huge_theta, huge_theta + 10)

    clamp_val, clamp_fast = fast_aci_step_clamped(
        0, 1 << 140, 100, 1, 10, huge_theta, huge_theta + 10
    )
    assert clamp_fast is False
    assert clamp_val == online_hybrid_cert.aci_step_clamped(
        0, 1 << 140, 100, 1, 10, huge_theta, huge_theta + 10
    )

    # Stream threshold crossing `i64::MAX` escalates cleanly to Python `int`
    near_i64_max = (1 << 63) - 20
    ov_stream, ov_fast = fast_aci_run_stream(near_i64_max, 10, 1, 10, [near_i64_max + 5, 0])
    ov_ref = online_hybrid_cert.aci_run_stream(near_i64_max, 10, 1, 10, [near_i64_max + 5, 0])
    assert ov_fast is False
    assert ov_stream == ov_ref

    with pytest.raises(ValueError, match="ERR_INVALID_CLAMP_BOUNDS"):
        fast_aci_step_clamped(10, 5, 1, 1, 10, 0, 0)
    with pytest.raises(ValueError, match="ERR_PARTIAL_CLAMP_BOUNDS"):
        fast_aci_run_stream(100, 5, 1, 10, [1, 2], theta_min=0)


def test_v05_sparse_active_cone_m256_mt_parity_and_row_overflow() -> None:
    """Verify `fast_sparse_active_cone_cert` and `m = 256` `fast_batch_sparse_active_cone_mt` parity + `-2` row fallback."""
    from platonic import online_hybrid_cert
    from platonic.fast_cert import (
        fast_batch_sparse_active_cone_mt,
        fast_sparse_active_cone_cert,
        pack_facet_whiteners,
    )

    rng = random.Random(20261116)
    d2 = 64
    k = 16
    m = 256
    r_f = 2
    s_mah = 1 << 55

    Q = [[(100 if i == j else rng.randint(-2, 2)) for j in range(k)] for i in range(d2)]
    H = [
        [
            ((-20 if not active_mask_bit else 20) if c == (j % k) else (5 if c == ((j + 1) % k) else 0))
            for c in range(k)
        ]
        for j in range(m)
        for active_mask_bit in [(j % 8 == 0)]
    ]
    active_mask = [(j % 8 == 0) for j in range(m)]
    W_facets = [
        [[s_mah if c == ((j + l_idx) % k) else 0 for c in range(k)] for l_idx in range(r_f)]
        for j in range(m)
    ]
    G_facets = [[H[j][(j + l_idx) % k] for l_idx in range(r_f)] for j in range(m)]
    tau = [(500 if active_mask[j] else 50_000) for j in range(m)]
    eps_active = [2_500 for _ in range(m)]
    eps_dead = [25_000 for _ in range(m)]
    eps_iso_sq = 100

    z_pass = [500 if i < k else rng.randint(-3, 3) for i in range(d2)]
    z_fail_dead = [-4_000 if i == 1 else 500 if i < k else 0 for i in range(d2)]
    z_i128_ov = [(1 << 62) if i == 0 else 0 for i in range(d2)]
    z_gt_i64 = [(1 << 70) if i == 0 else 0 for i in range(d2)]

    batch = [
        z_pass if b % 3 == 0 else (z_fail_dead if b % 3 == 1 else [rng.randint(-50, 200) for _ in range(d2)])
        for b in range(28)
    ]
    batch.append(z_i128_ov)
    batch.append(z_gt_i64)

    ref_certs: list[bool] = []
    for idx, z_vec in enumerate(batch):
        ref_b = online_hybrid_cert.sparse_active_cone_cert(
            active_mask,
            Q,
            W_facets,
            H,
            G_facets,
            s_mah,
            tau,
            eps_active,
            eps_dead,
            eps_iso_sq,
            z_vec,
        )
        fast_b, used_fast = fast_sparse_active_cone_cert(
            active_mask,
            Q,
            W_facets,
            H,
            G_facets,
            s_mah,
            tau,
            eps_active,
            eps_dead,
            eps_iso_sq,
            z_vec,
        )
        assert fast_b == ref_b
        if idx < 28:
            assert used_fast is True
        else:
            assert used_fast is False
        ref_certs.append(ref_b)

    assert ref_certs[0] is True
    assert ref_certs[1] is False

    pf = pack_facet_whiteners(W_facets, G_facets, k)
    for nt in (0, 1, 2, 3, 4, 7, 8):
        mt_certs, fast_cnt = fast_batch_sparse_active_cone_mt(
            active_mask,
            Q,
            pf,
            H,
            G_facets,
            s_mah,
            tau,
            eps_active,
            eps_dead,
            eps_iso_sq,
            batch,
            n_threads=nt,
        )
        assert mt_certs == ref_certs
        assert fast_cnt == 28

    # Reject non-bool mask (`[1, 0, ...]`) strictly matching `online_hybrid_cert`
    with pytest.raises(ValueError, match="ERR_NON_BOOL_MASK"):
        fast_sparse_active_cone_cert(
            [1] * m,  # type: ignore[arg-type]
            Q,
            W_facets,
            H,
            G_facets,
            s_mah,
            tau,
            eps_active,
            eps_dead,
            eps_iso_sq,
            z_pass,
        )


# ---------------------------------------------------------------------------
# v0.6 Frontier 8192-D Outlier-Gated Mahalanobis, Piecewise MoE, & Hub Kernels
# ---------------------------------------------------------------------------


def test_v06_clip_coord_vec_moe_router_and_piecewise_taylor_parity() -> None:
    """Verify exact Lean/Python parity, >2^200 u256 strict `<` boundary, and i128 fallback for v0.6 MoE & clipping kernels."""
    from platonic import frontier_hub_cert
    from platonic.fast_cert import (
        fast_clip_coord,
        fast_clip_vec_outliers,
        fast_moe_piecewise_taylor_cert,
        fast_moe_router_margin_cert,
    )

    i64_min = -(1 << 63)
    i64_max = (1 << 63) - 1
    for bound, x in [
        (500, 0),
        (500, 999_999),
        (500, -999_999),
        (0, 42),
        (-10, 100),
        (i64_max, i64_min),
        (i64_min, i64_max),
    ]:
        val, used_fast = fast_clip_coord(bound, x)
        assert used_fast is True
        assert val == frontier_hub_cert.clip_coord(bound, x)

    val_big, fast_big = fast_clip_coord(1 << 80, -(1 << 90))
    assert fast_big is False
    assert val_big == -(1 << 80)

    cb_vec = [100, 2_000, 0, 50]
    z_vec = [i64_max, i64_min, -99, 12]
    clipped, fast_cv = fast_clip_vec_outliers(cb_vec, z_vec)
    assert fast_cv is True
    assert clipped == frontier_hub_cert.clip_vec_outliers(cb_vec, z_vec)

    clipped_big, fast_cv_big = fast_clip_vec_outliers(cb_vec, [1 << 75, -5_000, 5, 10])
    assert fast_cv_big is False
    assert clipped_big == frontier_hub_cert.clip_vec_outliers(cb_vec, [1 << 75, -5_000, 5, 10])

    # > 2^200 exact u256 strict `<` boundary for `moeRouterMarginCert`:
    # Choose gap = 2^105 (so gap^2 = 2^210 > 2^200).
    gap = 1 << 105
    lk = (1 << 110) + gap
    lk1 = 1 << 110
    # Case 1: lip * step = (2^105 - 1) * (2^105 + 1) = 2^210 - 1 < gap^2 -> True!
    ok_lt, f_lt = fast_moe_router_margin_cert(lk, lk1, gap - 1, gap + 1)
    assert f_lt is True and ok_lt is True
    assert ok_lt == frontier_hub_cert.moe_router_margin_cert(lk, lk1, gap - 1, gap + 1)

    # Case 2: lip * step = gap * gap == 2^210 -> strict `<` must return False!
    ok_eq, f_eq = fast_moe_router_margin_cert(lk, lk1, gap, gap)
    assert f_eq is True and ok_eq is False
    assert ok_eq == frontier_hub_cert.moe_router_margin_cert(lk, lk1, gap, gap)

    # Case 3: negative Lipschitz / step norm or non-positive gap -> False
    assert fast_moe_router_margin_cert(100, 50, -1, 10) == (False, True)
    assert fast_moe_router_margin_cert(100, 50, 10, -1) == (False, True)
    assert fast_moe_router_margin_cert(50, 50, 0, 0) == (False, True)

    # Case 4: i128 subtraction overflow (lk = 2^126, lk1 = -2^126 -> gap = 2^127 overflows i128!)
    ov_ok, ov_fast = fast_moe_router_margin_cert(1 << 126, -(1 << 126), 1 << 120, 1 << 120)
    assert ov_fast is False
    assert ov_ok == frontier_hub_cert.moe_router_margin_cert(
        1 << 126, -(1 << 126), 1 << 120, 1 << 120
    )

    # Piecewise MoE Taylor certificate parity + boundary + overflow fallback
    pt_ok, pt_fast = fast_moe_piecewise_taylor_cert(
        lk, lk1, gap - 1, gap + 1, 500, -100, 10, 160_000, 100
    )
    assert pt_fast is True and pt_ok is True
    assert pt_ok == frontier_hub_cert.moe_piecewise_taylor_cert(
        lk, lk1, gap - 1, gap + 1, 500, -100, 10, 160_000, 100
    )
    pt_fail, pt_fail_fast = fast_moe_piecewise_taylor_cert(
        lk, lk1, gap - 1, gap + 1, 500, -100, 10, 160_001, 100
    )
    assert pt_fail_fast is True and pt_fail is False
    assert fast_moe_piecewise_taylor_cert(100, 50, 1, 1, 10, 0, 0, 0, 0) == (False, True)

    pt_ov, pt_ov_fast = fast_moe_piecewise_taylor_cert(
        100, 50, 1, 1, 1 << 100, 0, 1 << 40, 10, 10
    )
    assert pt_ov_fast is False
    assert pt_ov == frontier_hub_cert.moe_piecewise_taylor_cert(
        100, 50, 1, 1, 1 << 100, 0, 1 << 40, 10, 10
    )


def test_v06_frontier_8192_outlier_gated_mahalanobis_hub_and_m1024_mt() -> None:
    """Verify 8192-D outlier-gated Mahalanobis, hub transport, i64::MAX SIMD clamping, -2 overflow, and m=1024 sparse cones."""
    from platonic import frontier_hub_cert, online_hybrid_cert
    from platonic.fast_cert import (
        fast_batch_outlier_gated_mahalanobis_mt,
        fast_batch_sparse_active_cone_mt,
        fast_hub_spoke_transport_cert,
        fast_outlier_gated_mahalanobis_cert,
        pack_facet_whiteners,
    )

    rng = random.Random(20260606)
    d2 = 8192
    k = 16
    r = 4
    s_mah = 1_000

    Q = [[(100 if i == j else (rng.choice([-1, 0, 1]) if i < 48 else 0)) for j in range(k)] for i in range(d2)]
    W = [[(s_mah if i == j else 0) for j in range(k)] for i in range(r)]
    h = [30 if j == 0 else (10 if j == 1 else 0) for j in range(k)]
    g = h[:r]
    tau = 20_000
    eps_mah_sq = 10_000
    eps_iso_sq = 10_000
    clip_bounds = [1_500] * d2

    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)

    # Row 0: massive-activation outlier spike on coordinate 500 (`i64::MAX`) clamped cleanly to 1500 -> PASS!
    z_pass_spike = [0] * d2
    z_pass_spike[0] = 1_000
    z_pass_spike[1] = 200
    z_pass_spike[500] = i64_max
    z_pass_spike[8191] = i64_min

    # Row 1: negative target coordinate -> FAIL!
    z_fail_spike = list(z_pass_spike)
    z_fail_spike[0] = -1_000

    # Row 2: > i64::MAX coordinate -> Python pre_overflow_rows fallback, still clipped identically!
    z_gt_i64 = list(z_pass_spike)
    z_gt_i64[500] = 1 << 80

    ok_p, fast_p = fast_outlier_gated_mahalanobis_cert(
        clip_bounds, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z_pass_spike
    )
    assert fast_p is True and ok_p is True
    assert ok_p == frontier_hub_cert.outlier_gated_mahalanobis_cert(
        clip_bounds, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z_pass_spike
    )

    # Guard checks: negative clip bound or non-positive s_mah or negative eps -> False
    neg_cb = list(clip_bounds)
    neg_cb[10] = -1
    assert fast_outlier_gated_mahalanobis_cert(
        neg_cb, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z_pass_spike
    ) == (False, True)
    assert fast_hub_spoke_transport_cert(
        Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z_fail_spike
    ) == (
        frontier_hub_cert.hub_spoke_transport_cert(
            Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, z_fail_spike
        ),
        True,
    )
    assert fast_hub_spoke_transport_cert(
        Q, W, h, g, 0, tau, eps_mah_sq, eps_iso_sq, z_pass_spike
    ) == (False, True)

    batch_rows = [
        z_pass_spike if b % 2 == 0 else z_fail_spike for b in range(17)
    ] + [z_gt_i64]
    ref_batch = [
        frontier_hub_cert.outlier_gated_mahalanobis_cert(
            clip_bounds, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, row
        )
        for row in batch_rows
    ]
    for nt in (0, 1, 2, 4, 8):
        mt_out, fast_cnt = fast_batch_outlier_gated_mahalanobis_mt(
            clip_bounds, Q, W, h, g, s_mah, tau, eps_mah_sq, eps_iso_sq, batch_rows, n_threads=nt
        )
        assert mt_out == ref_batch
        assert fast_cnt == 17  # 17 in-range i64 rows on Rust SIMD fastpath, 1 >i64 row on Python fallback!

    # Also test row-level `-2` i128 overflow inside Rust (`Q[0][0] = 1<<40`, `h[0] = 1<<35`, `s_mah = 1`)
    Q_ov = [[(1 << 40) if (i == 0 and j == 0) else 1 for j in range(2)] for i in range(8)]
    W_ov = [[1, 0], [0, 1]]
    cb_ov = [1 << 60] * 8
    h_ov = [1 << 35, 0]
    g_ov = [1 << 35, 0]
    rows_ov = [[10, 0, 0, 0, 0, 0, 0, 0], [1 << 60, 0, 0, 0, 0, 0, 0, 0]]
    ref_ov = [
        frontier_hub_cert.outlier_gated_mahalanobis_cert(
            cb_ov, Q_ov, W_ov, h_ov, g_ov, 1, 0, 10, 10, r_v
        )
        for r_v in rows_ov
    ]
    mt_ov, fast_ov = fast_batch_outlier_gated_mahalanobis_mt(
        cb_ov, Q_ov, W_ov, h_ov, g_ov, 1, 0, 10, 10, rows_ov, n_threads=2
    )
    assert mt_ov == ref_ov
    assert fast_ov == 1

    # Verify m = 1024, k = 32 sparse active cone at d2 = 8192 across threads
    m_sae, k_sae = 1024, 32
    Q_sae = [[(50 if i == j else 0) for j in range(k_sae)] for i in range(d2)]
    amask = [(j % 32 == 0) for j in range(m_sae)]
    H_sae = [[(10 if amask[j] else -10) if c == (j % k_sae) else 0 for c in range(k_sae)] for j in range(m_sae)]
    Wf_sae = [[[100 if c == (j % k_sae) else 0 for c in range(k_sae)]] for j in range(m_sae)]
    Gf_sae = [[10 if amask[j] else -10] for j in range(m_sae)]
    pf_sae = pack_facet_whiteners(Wf_sae, Gf_sae, k_sae)
    tau_sae = [(100 if amask[j] else 20_000) for j in range(m_sae)]
    ea_sae = [100] * m_sae
    ed_sae = [1_000] * m_sae
    sae_rows = [
        [200 if i < k_sae else 0 for i in range(d2)],
        [-200 if i == 0 else (200 if i < k_sae else 0) for i in range(d2)],
    ]
    ref_sae = [
        online_hybrid_cert.sparse_active_cone_cert(
            amask, Q_sae, Wf_sae, H_sae, Gf_sae, 100, tau_sae, ea_sae, ed_sae, 10, r_v
        )
        for r_v in sae_rows
    ]
    assert ref_sae == [True, False]
    for nt in (1, 4):
        mt_sae, f_sae = fast_batch_sparse_active_cone_mt(
            amask, Q_sae, pf_sae, H_sae, Gf_sae, 100, tau_sae, ea_sae, ed_sae, 10, sae_rows, n_threads=nt
        )
        assert mt_sae == ref_sae and f_sae == 2





@pytest.mark.parametrize("wrap", [list, fast_cert.pack_matrix], ids=["lists", "pack_matrix"])
def test_an_entry_outside_int64_does_not_change_the_other_rows_of_a_batch(wrap: Any) -> None:
    """All seven batch functions agree with the one-vector functions wherever the large entry sits.

    `array.extend` keeps the items it read before it refuses one. With a row of zeros appended
    after them, every later row would be read from the wrong place, and a vector that the gate
    rejects could come back as passed.
    """
    fc = fast_cert
    Q, W, h, g = [[1, 0], [0, 1], [0, 0], [0, 0]], [[1, 0], [0, 1]], [1, 0], [1, 0]
    H, G, tau, facets = [h, [0, 1]], [g, [0, 1]], [10, -5], [W, W]
    gate = (Q, h, 1, 5, 10, 25, 100)
    dual = (Q, W, W, [40, 0], h, g, 1, 1, 1, 5, 10, 25, 25, 100, 10_000)
    poly = (Q, W, H, G, 1, tau, 25, 25)
    per_facet = (Q, facets, H, G, 1, tau, [25, 25], 25)
    sparse = ([True, False], Q, facets, H, G, 1, [10, 500], [25, 25], [25, 25], 25)
    clipped = ([60, 60, 60, 60], Q, W, h, g, 1, 10, 25, 25)
    pairs = [
        (fc.fast_batch_evaluate_firewall, fc.fast_evaluate_firewall, gate),
        (fc.fast_batch_evaluate_firewall_mt, fc.fast_evaluate_firewall, gate),
        (fc.fast_batch_dual_firewall_mt, fc.fast_evaluate_dual_firewall, dual),
        (fc.fast_batch_mahalanobis_polyhedral, fc.fast_mahalanobis_polyhedral_cert, poly),
        (fc.fast_batch_per_facet_mahalanobis_mt, fc.fast_per_facet_mahalanobis_cert, per_facet),
        (fc.fast_batch_sparse_active_cone_mt, fc.fast_sparse_active_cone_cert, sparse),
        (fc.fast_batch_outlier_gated_mahalanobis_mt, fc.fast_outlier_gated_mahalanobis_cert, clipped),
    ]
    # One row that passes and two that the gate rejects or abstains on.
    rows = [[40, 3, 1, 0], [400, 3, 40, 3], [1, 0, 999, 999]]
    for batch_fn, one_fn, args in pairs:
        plain = [one_fn(*args, z)[:-1] for z in rows]
        assert len({repr(r) for r in plain}) > 1, batch_fn.__name__
        for row, col, value in itertools.product(range(3), range(4), (1 << 63, -(1 << 63) - 1, 1 << 80)):
            batch = [list(z) for z in rows]
            batch[row][col] = value
            want = [one_fn(*args, z)[:-1] for z in batch]
            got, n_fast = batch_fn(*args, wrap(batch))
            got = [r if isinstance(r, tuple) else (r,) for r in got]
            assert got == want, (batch_fn.__name__, row, col, value)
            assert n_fast == 2, (batch_fn.__name__, row, col, value)
