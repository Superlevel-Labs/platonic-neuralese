"""Unit and property tests for ``platonic.rational_cert``."""
from __future__ import annotations

from fractions import Fraction
import math
import pathlib
import random
import tempfile

import pytest

from platonic import rational_cert as rc


def test_nonzero_svd_orthogonality_defect_handled_soundly() -> None:
    """Perturbed Stiefel frames with large orthogonality defect still transport halfspaces soundly."""
    rng = random.Random(42)
    scale = rc.DEFAULT_SCALE  # 10000
    d1, d2, k = 10, 14, 4

    # Construct non-orthonormal frames (singular values ~ 0.44 to 1.35 for P and ~ 0.71 to 1.53 for Q
    # -> large Stiefel defect)
    P_float = [[rng.gauss(0.0, 0.35) for _ in range(k)] for _ in range(d1)]
    Q_float = [[rng.gauss(0.0, 0.35) for _ in range(k)] for _ in range(d2)]
    P_int = rc.scale_matrix(P_float, scale=scale)
    Q_int = rc.scale_matrix(Q_float, scale=scale)

    defect_p = rc.ScaledStiefelDefectSq(scale, P_int)
    defect_q = rc.ScaledStiefelDefectSq(scale, Q_int)
    assert defect_p > 0
    assert defect_q > 0

    h_int = rc.scale_vector([0.6, -0.4, 0.5, 0.3], scale=scale)
    for _ in range(80):
        z1_int = rc.scale_vector([rng.uniform(-0.5, 0.5) for _ in range(d1)], scale=scale)
        u1_int = rc.matVec(rc.transpose(P_int), z1_int)
        source_dot = rc.dot(h_int, u1_int)
        # Embed z1 and P in the target space, so that both projections are equal before the changes below
        z2_int = list(z1_int) + [0] * (d2 - d1)
        Q_mod = [list(P_int[i]) if i < d1 else [0] * k for i in range(d2)]
        # Add genuine cross-encoder discrepancy + Stiefel perturbation
        Q_mod[0][0] += 37
        z2_int[d1] = 2500
        defect_q_mod = rc.ScaledStiefelDefectSq(scale, Q_mod)
        assert defect_q_mod > 0

        align_sq = rc.AlignmentResidualSq(P_int, Q_mod, z1_int, z2_int)
        # The margin is just above the bound ||h|| * ||u1 - u2||, so every trial must certify
        min_margin = math.isqrt(rc.normSq(h_int) * align_sq) + 5
        tau_safe = source_dot - min_margin
        assert rc.cauchy_schwarz_halfspace_cert(P_int, Q_mod, z1_int, z2_int, h_int, tau_safe) is True
        target_val = rc.target_halfspace_value(Q_mod, z2_int, h_int)
        assert target_val >= tau_safe


def test_one_unit_margin_breach_rejected() -> None:
    """Verify exact boundary acceptance and 1-unit margin breach rejection (including negative m)."""
    # d1 = 2, d2 = 2, k = 2
    P_int = [[1, 0], [0, 1]]
    Q_int = [[1, 0], [0, 1]]
    z1_int = [10, 0]
    # u1 = [10, 0], u2 = [7, 4] -> u1 - u2 = [3, -4] -> AlignmentResidualSq = 9 + 16 = 25
    z2_int = [7, 4]
    # h = [3, 4] -> normSq(h) = 25 -> normSq(h) * align_sq = 25 * 25 = 625 = 25^2
    h_int = [3, 4]
    assert rc.AlignmentResidualSq(P_int, Q_int, z1_int, z2_int) == 25
    assert rc.normSq(h_int) == 25

    # Source dot(h, u1) = 3*10 + 4*0 = 30.
    # Exact boundary: tau = 5 -> margin m = 30 - 5 = 25 -> m^2 = 625 == 25 * 25 -> CERTIFIED
    tau_exact = 5
    assert rc.halfspace_margin(P_int, z1_int, h_int, tau_exact) == 25
    assert rc.cauchy_schwarz_halfspace_cert(P_int, Q_int, z1_int, z2_int, h_int, tau_exact) is True
    # Target dot(h, u2) = 3*7 + 4*4 = 21 + 16 = 37 >= 5 (and the worst case [7, -4] gives 30 - 25 = 5 >= 5)
    z2_worst = [7, -4]  # u1 - u2_worst = [3, 4], normSq = 25, dot(h, u2_worst) = 21 - 16 = 5 == tau_exact!
    assert rc.AlignmentResidualSq(P_int, Q_int, z1_int, z2_worst) == 25
    assert rc.cauchy_schwarz_halfspace_cert(P_int, Q_int, z1_int, z2_worst, h_int, tau_exact) is True
    assert rc.target_halfspace_value(Q_int, z2_worst, h_int) == tau_exact

    # 1-unit margin breach: tau = 6 -> margin m = 24 -> m^2 = 576 < 625 -> MUST BE REJECTED
    tau_breach = tau_exact + 1
    assert rc.halfspace_margin(P_int, z1_int, h_int, tau_breach) == 24
    assert rc.cauchy_schwarz_halfspace_cert(P_int, Q_int, z1_int, z2_worst, h_int, tau_breach) is False
    # Indeed, at z2_worst target value is 5 < 6 = tau_breach!
    assert rc.target_halfspace_value(Q_int, z2_worst, h_int) < tau_breach

    # Sign guard: m = -1 with align_sq = 0 has m * m = 1 >= 0, MUST STILL BE REJECTED because m < 0!
    assert rc.AlignmentResidualSq(P_int, Q_int, z1_int, z1_int) == 0
    assert rc.cauchy_schwarz_halfspace_cert(P_int, Q_int, z1_int, z1_int, h_int, 31) is False


def test_null_space_vector_invisible_to_projection_yet_spikes_null_residual() -> None:
    """Exact integer v_null in ker(Q_int^T) leaves Q_int^T z2 unchanged while spiking NullResidualSq."""
    rng = random.Random(2026)
    scale = rc.DEFAULT_SCALE
    d1, d2, k = 24, 40, 6

    # Build approximately orthonormal P (24x6) and Q (40x6) via Gram-Schmidt in float, then lift to Int
    def random_orthonormal_cols(rows: int, cols: int) -> list[list[float]]:
        cols_list: list[list[float]] = []
        for _ in range(cols):
            v = [rng.gauss(0.0, 1.0) for _ in range(rows)]
            for prev in cols_list:
                proj = sum(v[r] * prev[r] for r in range(rows))
                v = [v[r] - proj * prev[r] for r in range(rows)]
            nrm = math.sqrt(sum(x * x for x in v))
            cols_list.append([x / nrm for x in v])
        return [[cols_list[c][r] for c in range(cols)] for r in range(rows)]

    P_float = random_orthonormal_cols(d1, k)
    Q_float = random_orthonormal_cols(d2, k)
    P_int = rc.scale_matrix(P_float, scale=scale)
    Q_int = rc.scale_matrix(Q_float, scale=scale)

    u_shared = [0.45, -0.30, 0.25, 0.60, -0.15, 0.35]
    z1_float = [sum(P_float[i][j] * u_shared[j] for j in range(k)) for i in range(d1)]
    z2_float = [sum(Q_float[i][j] * u_shared[j] for j in range(k)) for i in range(d2)]
    z1_int = rc.scale_vector(z1_float, scale=scale)
    z2_clean_int = rc.scale_vector(z2_float, scale=scale)

    v_null = rc.exact_integer_null_vector(Q_int)
    assert len(v_null) == d2
    assert rc.normSq(v_null) > 0
    # Exact kernel membership over Z: Q_int^T v_null == 0
    assert rc.matVec(rc.transpose(Q_int), v_null) == rc.zeroVec(k)

    clean_proj = rc.matVec(rc.transpose(Q_int), z2_clean_int)
    clean_align_sq = rc.AlignmentResidualSq(P_int, Q_int, z1_int, z2_clean_int)
    clean_null_sq = rc.NullResidualSq(scale, Q_int, z2_clean_int)

    eps_align_sq = clean_align_sq + 1000
    eps_null_sq = clean_null_sq + 10_000_000
    assert (
        rc.latentRouterCert(P_int, Q_int, scale, eps_align_sq, eps_null_sq, z1_int, z2_clean_int)
        is True
    )

    for alpha in (1, -5, 400):
        z2_stego = rc.vecAdd(z2_clean_int, rc.vecScale(alpha, v_null))
        # 100% invisible to linear k-D translator projection AND cross-model alignment check
        assert rc.matVec(rc.transpose(Q_int), z2_stego) == clean_proj
        assert rc.AlignmentResidualSq(P_int, Q_int, z1_int, z2_stego) == clean_align_sq
        # ResidualVec shifts by exactly scale^2 * alpha * v_null since Q_int^T v_null == 0
        expected_res = rc.vecAdd(
            rc.ResidualVec(scale, Q_int, z2_clean_int),
            rc.vecScale(scale * scale * alpha, v_null),
        )
        assert rc.ResidualVec(scale, Q_int, z2_stego) == expected_res

    # At stego amplitude alpha = 400, NullResidualSq spikes massively and LatentRouter blocks it
    z2_attack = rc.vecAdd(z2_clean_int, rc.vecScale(400, v_null))
    stego_null_sq = rc.NullResidualSq(scale, Q_int, z2_attack)
    assert stego_null_sq > eps_null_sq * 100
    assert (
        rc.latentRouterCert(P_int, Q_int, scale, eps_align_sq, eps_null_sq, z1_int, z2_attack)
        is False
    )


def test_fraction_scaling_and_conservative_threshold_no_float_optimism() -> None:
    """Verify exact Fraction scaling and conservative ceil rounding on dyadic/non-dyadic inputs."""
    # Exact decimal string "0.1" * 10^3 = 100 exactly
    assert rc.scale_threshold_conservative("0.1", scale=10, power=3) == 100
    # IEEE-754 float 0.1 is strictly > 1/10 (3602879701896397 / 36028797018963968);
    # conservative ceil MUST NOT optimistically round down to 100!
    assert Fraction(0.1) > Fraction(1, 10)
    assert rc.scale_threshold_conservative(0.1, scale=10, power=3) == 101
    # Exact half-to-even rounding on Fraction
    assert rc.scale_scalar_nearest(Fraction(1, 20000), scale=10000) == 0
    assert rc.scale_scalar_nearest(Fraction(3, 20000), scale=10000) == 2


def test_validation_and_bytecode_hygiene_guards() -> None:
    """Negative controls for type, dimension, non-finite float, and bytecode hygiene guards."""
    with pytest.raises(ValueError, match="ERR_BOOL_AS_NUMERIC"):
        rc.to_exact_fraction(True)
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        rc.require_int(False)
    with pytest.raises(ValueError, match="ERR_NONFINITE_FLOAT"):
        rc.to_exact_fraction(float("nan"))
    with pytest.raises(ValueError, match="ERR_NONFINITE_FLOAT"):
        rc.to_exact_fraction(float("-inf"))
    with pytest.raises(ValueError, match="ERR_INVALID_RATIONAL_STR"):
        rc.to_exact_fraction("inf")
    with pytest.raises(ValueError, match="ERR_INVALID_RATIONAL_STR"):
        rc.to_exact_fraction("1/0")
    with pytest.raises(ValueError, match="ERR_RAGGED_MAT"):
        rc.scale_matrix([[1.0, 2.0], [3.0]], scale=100)
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        rc.AlignmentResidualSq([[1, 0], [0, 1]], [[1, 0], [0, 1]], [1], [1, 2])
    with pytest.raises(ValueError, match="ERR_NO_NULLSPACE_GUARANTEE"):
        rc.exact_integer_null_vector([[1, 0], [0, 1]])

    with tempfile.TemporaryDirectory() as tmp:
        tpath = pathlib.Path(tmp)
        rc.assert_clean_bytecode(tpath)
        bad_pyc = tpath / "spoof.PYC"
        bad_pyc.write_bytes(b"bad")
        with pytest.raises(ValueError, match="ERR_BYTECODE_POLLUTION"):
            rc.assert_clean_bytecode(tpath)
        bad_pyc.unlink()

        target_dir = tpath / "real_dir"
        target_dir.mkdir()
        sym_cache = tpath / "__pycache__"
        sym_cache.symlink_to(target_dir)
        with pytest.raises(ValueError, match="ERR_SYMLINK_PYCACHE"):
            rc.assert_clean_bytecode(tpath)


def test_bytecode_guard_leaves_the_top_level_environment_directories_alone(tmp_path: pathlib.Path) -> None:
    """Running the interpreter of ``.venv`` without ``-B`` leaves ``.pyc`` files there, which is not a finding."""
    for name in (".git", ".venv", ".lake", ".pytest_cache"):
        cache = tmp_path / name / "lib" / "__pycache__"
        cache.mkdir(parents=True)
        (cache / "mod.cpython-312.pyc").write_bytes(b"x")
    rc.assert_clean_bytecode(tmp_path)

    # The exception holds at the top of the tree only: the same names further down are still read.
    nested = tmp_path / "python" / ".venv"
    nested.mkdir(parents=True)
    (nested / "mod.pyc").write_bytes(b"x")
    with pytest.raises(ValueError, match="ERR_BYTECODE_POLLUTION"):
        rc.assert_clean_bytecode(tmp_path)


def test_bisimulation_helpers_parity() -> None:
    """Verify intAbs, l1Norm, and geomSum match Platonic.Bisimulation."""
    assert rc.intAbs(-17) == 17
    assert rc.intAbs(0) == 0
    assert rc.intAbs(9) == 9
    assert rc.l1Norm([-3, 0, 5, -2]) == 10
    assert rc.geomSum(2, 0) == 0
    assert rc.geomSum(2, 1) == 1
    assert rc.geomSum(2, 4) == 1 + 2 + 4 + 8


def test_load_and_lift_synthetic_fixture(tmp_path: pathlib.Path) -> None:
    """Verify end-to-end fixture lifting via `load_and_lift_fixture` on synthetic data."""
    import json

    fixture_path = tmp_path / "synthetic_bridge.json"
    fixture_path.write_text(
        json.dumps(
            {
                "P": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
                "Q": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
                "z1": [0.8, 0.5, 0.0],
                "z2": [0.8, 0.5, 0.01, -0.01],
                "h": [1.0, 0.5],
                "tau": "0.25",
            }
        ),
        encoding="utf-8",
    )
    lifted = rc.load_and_lift_fixture(fixture_path)
    assert lifted["cauchy_schwarz_cert"] is True
    assert lifted["router_clean_cert"] is True
    assert lifted["router_stego_cert"] is False

