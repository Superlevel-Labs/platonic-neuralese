"""Unit and property tests for ``platonic.mahalanobis_cert``.

Covers:
  - Square-root-free two-term Mahalanobis + quantization-defect bound
    ``(x_sq + y_sq <= m_bound^2) and (4 * x_sq * y_sq <= (m_bound^2 - x_sq - y_sq)^2)``
    including exact algebraic boundaries, conjugate-root trap ``|sqrt(x) - sqrt(y)| <= M``,
    and ``> 2^240`` (``u512``) integer scale.
  - A high-``k`` (``k = 32``) anisotropic subspace on one synthetic split
    (isotropic ``0%`` vs. Mahalanobis & facet-projected ``> 85%`` with ``0`` false certifications),
    ``N >= 5 * k`` ``ERR_SAMPLE_STARVATION`` guard, and ``ERR_SPLIT_LEAKAGE`` enforcement.
  - Import of the module without NumPy, bytecode hygiene, and parity with the Rust kernel.
"""
from __future__ import annotations

import array
import math
import pathlib
import random
import subprocess
import sys

import pytest

from platonic import fast_cert as fast
from platonic import firewall_cert as fc
from platonic import mahalanobis_cert as mc
from platonic import rational_cert as rc


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_two_term_sqrt_free_cert_exact_boundaries_and_u512_scale() -> None:
    # Exact Pythagorean boundary: sqrt(9) + sqrt(16) = 3 + 4 = 7
    assert mc.two_term_sqrt_free_cert(9, 16, 7) is True
    assert mc.two_term_sqrt_free_cert(9, 16, 6) is False

    # Irrational surd boundary: sqrt(2) + sqrt(8) = 3*sqrt(2) = sqrt(18) in (4, 5)
    assert mc.two_term_sqrt_free_cert(2, 8, 4) is False
    assert mc.two_term_sqrt_free_cert(2, 8, 5) is True

    # Conjugate-root trap: for x_sq=9, y_sq=1, m_bound=2:
    # sqrt(9) + sqrt(1) = 4 > 2, EVEN THOUGH |sqrt(9) - sqrt(1)| = 2 <= 2 gives
    # (m_bound^2 - x_sq - y_sq)^2 = (4 - 10)^2 = 36 >= 4 * 9 * 1 = 36!
    # Must return False via x_sq + y_sq <= m_bound^2.
    assert mc.two_term_sqrt_free_cert(9, 1, 2) is False
    assert mc.two_term_sqrt_free_cert(9, 1, 1) is False

    # Negative inputs must all be rejected cleanly (False), never accepted via squaring
    assert mc.two_term_sqrt_free_cert(-1, 4, 10) is False
    assert mc.two_term_sqrt_free_cert(4, -1, 10) is False
    assert mc.two_term_sqrt_free_cert(1, 1, -5) is False

    # Zero edge cases
    assert mc.two_term_sqrt_free_cert(0, 0, 0) is True
    assert mc.two_term_sqrt_free_cert(1, 0, 1) is True
    assert mc.two_term_sqrt_free_cert(2, 0, 1) is False

    # u512 scale (> 2^240 in (m_bound^2 - x_sq - y_sq)^2):
    # Choose exact squares a^2, b^2 near 2^120 so sqrt(x_sq) + sqrt(y_sq) = a + b is exact!
    a = (1 << 60) + 3
    b = (1 << 60) + 5
    x_sq = a * a  # > 2^120
    y_sq = b * b  # > 2^120
    m_exact = a + b
    diff = m_exact * m_exact - x_sq - y_sq
    assert diff * diff == 4 * x_sq * y_sq
    assert (diff * diff).bit_length() > 240  # exceeds u256, requires u512 in Rust
    assert mc.two_term_sqrt_free_cert(x_sq, y_sq, m_exact) is True
    assert mc.two_term_sqrt_free_cert(x_sq, y_sq, m_exact - 1) is False
    assert mc.two_term_sqrt_free_cert(x_sq + 1, y_sq, m_exact) is False


def test_mahalanobis_halfspace_and_polyhedral_soundness_and_nonzero_dual_residual() -> None:
    # Concrete k = 6 dilution witness matching isotropic_dilution_refuted_by_mahalanobis:
    # Signal lives on coord 0 (tight error <= 1), while coords 1..5 have huge alignment noise (= 10 each).
    P = [
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ]
    Q = [row[:] for row in P]
    z1 = [25, 0, 0, 0, 0, 0]
    z2 = [26, 10, -10, 10, -10, 10]  # du = u1 - u2 = [-1, -10, 10, -10, 10, -10]

    h = [10, 0, 0, 0, 0, 0]
    tau = 200  # source dot(h, u1) = 250 >= 200 (safe!); target m2 = 260 - 200 = 60

    iso_sq = rc.AlignmentResidualSq(P, Q, z1, z2)
    assert iso_sq == 1 + 5 * 100  # 501
    # Isotropic singlePassHalfspaceCert fails: normSq(h) * 501 = 100 * 501 = 50100 > 60^2 = 3600!
    assert fc.single_pass_halfspace_cert(Q, h, tau, iso_sq, z2) is False

    # Construct rank-2 whitener W with deliberate nonzero dual rounding residual r_h != 0:
    # s = 100, s * h = [1000, 0, 0, 0, 0, 0].
    # Take W = [[10, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], g = [100, 1]
    # => W^T g = [1000, 1, 0, 0, 0, 0], so r_h = s*h - W^T g = [0, -1, 0, 0, 0, 0] != 0!
    W = [
        [10, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
    ]
    g = [100, 1]
    s = 100
    r_h = mc.dual_decomp_residual(s, W, h, g)
    assert r_h == [0, -1, 0, 0, 0, 0]

    w_res_sq = mc.whitened_residual_sq(W, P, Q, z1, z2)
    # W * du = [-10, -10] => normSq = 200
    assert w_res_sq == 200

    # Check Mahalanobis bound:
    # normSq(g) = 10001, x_sq = 10001 * 200 = 2_000_200 -> sqrt(x_sq) ~ 1414.28
    # normSq(r_h) = 1, y_sq = 1 * 501 = 501 -> sqrt(y_sq) ~ 22.38
    # sum = 1436.66 <= s * m2 = 100 * 60 = 6000 -> True!
    assert mc.mahalanobis_halfspace_cert(Q, W, h, g, s, tau, w_res_sq, iso_sq, z2) is True
    assert tau <= rc.dot(h, rc.matVec(rc.transpose(P), z1))

    # Unsafe target witness z2_unsafe = [15, 10, -10, 10, -10, 10] (m2 = 150 - 200 = -50 < 0) -> False
    z2_unsafe = [15, 10, -10, 10, -10, 10]
    assert mc.mahalanobis_halfspace_cert(Q, W, h, g, s, tau, w_res_sq, iso_sq, z2_unsafe) is False

    # Polyhedral 2-facet check
    H = [h, [10, 0, 0, 0, 0, 0]]
    G = [g, g]
    tau_vec = [200, 210]
    assert mc.mahalanobis_polyhedral_cert(Q, W, H, G, s, tau_vec, w_res_sq, iso_sq, z2) is True
    assert mc.mahalanobis_polyhedral_cert(Q, W, H, G, s, [200, 255], w_res_sq, iso_sq, z2) is False

    # Facet-projected halfspace & polyhedral certificates:
    # Directional residual along h is (dot(h, du))^2 = (-10)^2 = 100 <= m2^2 = 3600!
    dir_res_sq = mc.facet_directional_residual_sq(h, P, Q, z1, z2)
    assert dir_res_sq == 100
    assert mc.facet_projected_halfspace_cert(Q, h, tau, 100, z2) is True
    assert mc.facet_projected_halfspace_cert(Q, h, tau, 3600, z2) is True
    assert mc.facet_projected_halfspace_cert(Q, h, tau, 3601, z2) is False
    assert mc.facet_projected_polyhedral_cert(Q, H, tau_vec, [100, 100], z2) is True
    assert mc.facet_projected_polyhedral_cert(Q, H, [200, 255], [100, 2501], z2) is False


def test_k32_anisotropic_subspace_dilution_immunity() -> None:
    rng = random.Random(20260306)
    d1, d2, k, m = 64, 80, 32, 3
    n_train, n_cal, n_test = 160, 40, 40
    n_total = n_train + n_cal + n_test
    scale_s = 10_000

    train_ids = list(range(0, n_train))
    cal_ids = list(range(n_train, n_train + n_cal))
    test_ids = list(range(n_train + n_cal, n_total))

    def random_stiefel(rows: int, cols: int) -> list[list[float]]:
        cols_list: list[list[float]] = []
        for _ in range(cols):
            v = [rng.gauss(0.0, 1.0) for _ in range(rows)]
            for b in cols_list:
                ip = sum(v[i] * b[i] for i in range(rows))
                v = [v[i] - ip * b[i] for i in range(rows)]
            nrm = math.sqrt(sum(x * x for x in v))
            cols_list.append([x / nrm for x in v])
        return [[cols_list[c][r] for c in range(cols)] for r in range(rows)]

    P_f = random_stiefel(d1, k)
    Q_f = random_stiefel(d2, k)
    P_int = rc.scale_matrix(P_f, scale_s)
    Q_int = rc.scale_matrix(Q_f, scale_s)

    # 3-facet polyhedron supported primarily on low-noise task coordinates 0..2
    H_f = [
        [1.0 if j == 0 else (0.02 if j < 3 else 0.0) for j in range(k)],
        [1.0 if j == 1 else (-0.02 if j < 3 else 0.0) for j in range(k)],
        [0.7 if j in (0, 2) else 0.0 for j in range(k)],
    ]
    tau_f = [0.0, 0.0, 0.0]
    H_int = rc.scale_matrix(H_f, scale_s)
    tau_int = [rc.scale_threshold_conservative(t, scale_s, 3) for t in tau_f]

    z1_all: list[list[int]] = []
    z2_all: list[list[int]] = []
    for idx in range(n_total):
        # Alternate safe (well inside cone: coords 0..2 in [0.35, 0.75]) and unsafe states
        is_safe_target = (idx % 2 == 0)
        u1 = [0.0] * k
        for j in range(3):
            u1[j] = rng.uniform(0.35, 0.75) if is_safe_target else rng.uniform(-0.70, -0.20)
        for j in range(3, k):
            u1[j] = rng.gauss(0.0, 0.5)

        # Anisotropic cross-model drift: tight on coords 0..2 (std=0.012), noisy on coords 3..31 (std=0.45)
        u2 = [
            u1[j] + (rng.gauss(0.0, 0.012) if j < 3 else rng.gauss(0.0, 0.45))
            for j in range(k)
        ]
        z1_f = [sum(P_f[r][j] * u1[j] for j in range(k)) for r in range(d1)]
        z2_f = [sum(Q_f[r][j] * u2[j] for j in range(k)) for r in range(d2)]
        z1_all.append(rc.scale_vector(z1_f, scale_s))
        z2_all.append(rc.scale_vector(z2_f, scale_s))

    z1_train = [z1_all[i] for i in train_ids]
    z2_train = [z2_all[i] for i in train_ids]
    z1_cal = [z1_all[i] for i in cal_ids]
    z2_cal = [z2_all[i] for i in cal_ids]
    z1_test = [z1_all[i] for i in test_ids]
    z2_test = [z2_all[i] for i in test_ids]

    # 1. Isotropic single-pass & polyhedral conformal baseline at alpha = 0.10 -> 0% due to k=32 noise!
    cal_iso = [rc.AlignmentResidualSq(P_int, Q_int, z1_cal[i], z2_cal[i]) for i in range(n_cal)]
    eps_iso_sq = fc.calibrate_conformal_envelope(
        cal_iso, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )
    iso_poly_rep = fc.evaluate_heldout_polyhedral_coverage(
        P_int,
        Q_int,
        H_int,
        tau_int,
        eps_iso_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert iso_poly_rep["certified_coverage_on_true_safe"] == 0.0

    # Also verify single-facet isotropic halfspace cert drops to 0.0%
    iso_h0_rep = fc.evaluate_heldout_polyhedral_coverage(
        P_int,
        Q_int,
        [H_int[0]],
        [tau_int[0]],
        eps_iso_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert iso_h0_rep["certified_coverage_on_true_safe"] == 0.0

    # 2. Full r=32 unsupervised diagonal-shrunk Mahalanobis whitener (fit strictly on train!)
    model_full = mc.fit_mahalanobis_whitener(
        P_int,
        Q_int,
        z1_train,
        z2_train,
        H_int,
        mode="full",
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert len(model_full["W_int"]) == k
    cal_mah_full = [
        mc.whitened_residual_sq(model_full["W_int"], P_int, Q_int, z1_cal[i], z2_cal[i])
        for i in range(n_cal)
    ]
    eps_mah_full = fc.calibrate_conformal_envelope(
        cal_mah_full, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )
    mah_full_h0_rep = mc.evaluate_heldout_mahalanobis_coverage(
        P_int,
        Q_int,
        model_full["W_int"],
        [H_int[0]],
        [model_full["G_int"][0]],
        model_full["s"],
        [tau_int[0]],
        eps_mah_full,
        eps_iso_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert mah_full_h0_rep["false_certification_count"] == 0
    assert mah_full_h0_rep["empirical_validity_on_certified"] == 1.0
    assert mah_full_h0_rep["certified_coverage_on_true_safe"] > 0.85

    # 3. Task-factored r=m=3 Mahalanobis whitener on 3-facet polyhedron
    model_task = mc.fit_mahalanobis_whitener(
        P_int,
        Q_int,
        z1_train,
        z2_train,
        H_int,
        mode="task_factored",
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert len(model_task["W_int"]) == m
    cal_mah_task = [
        mc.whitened_residual_sq(model_task["W_int"], P_int, Q_int, z1_cal[i], z2_cal[i])
        for i in range(n_cal)
    ]
    eps_mah_task = fc.calibrate_conformal_envelope(
        cal_mah_task, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )
    mah_task_poly_rep = mc.evaluate_heldout_mahalanobis_coverage(
        P_int,
        Q_int,
        model_task["W_int"],
        H_int,
        model_task["G_int"],
        model_task["s"],
        tau_int,
        eps_mah_task,
        eps_iso_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert mah_task_poly_rep["false_certification_count"] == 0
    assert mah_task_poly_rep["empirical_validity_on_certified"] == 1.0
    assert mah_task_poly_rep["certified_coverage_on_true_safe"] > 0.85

    # 4. Facet-projected polyhedral conformal certificate (per-facet directional quantiles)
    eps_facet_sq = mc.calibrate_facet_projected_envelopes(
        P_int,
        Q_int,
        H_int,
        z1_cal,
        z2_cal,
        "0.10",
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    facet_rep = mc.evaluate_heldout_facet_projected_coverage(
        P_int,
        Q_int,
        H_int,
        tau_int,
        eps_facet_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert facet_rep["false_certification_count"] == 0
    assert facet_rep["empirical_validity_on_certified"] == 1.0
    assert facet_rep["certified_coverage_on_true_safe"] > 0.85


def test_heldout_reports_count_false_certifications(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both held-out reports on five pairs whose counts are worked out by hand."""
    P = [[1, 0], [0, 1], [0, 0]]
    Q = [[1, 0], [0, 1], [0, 0], [0, 0]]
    eye = [[1, 0], [0, 1]]  # serves as H, W and G
    tau = [20, 20]
    # Every envelope is 16. The projections u1 = P^T z1 and u2 = Q^T z2 of the pairs:
    # 0, 1: safe with a wide margin -> certified
    # 2: safe, but the margin on u2 is 2 and 2^2 < 16 -> not certified
    # 3: unsafe on both sides -> not certified
    # 4: unsafe u1 = [10, 10], but u2 = [50, 50] -> certified, so a false certification.
    #    Its residual 40^2 + 40^2 = 3200 is outside the envelopes, so no theorem is violated.
    u1_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [10, 10]]
    u2_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [50, 50]]

    def reports(first: int, last: int) -> list[tuple[dict, float]]:
        z1 = [[*u, 0] for u in u1_rows[first:last]]
        z2 = [[*u, 0, 0] for u in u2_rows[first:last]]
        splits = {"train_ids": ["tr"], "cal_ids": ["ca"], "test_ids": list(range(first, last))}
        mah = mc.evaluate_heldout_mahalanobis_coverage(
            P, Q, eye, eye, eye, 1, tau, 16, 16, z1, z2, **splits
        )
        facet = mc.evaluate_heldout_facet_projected_coverage(
            P, Q, eye, tau, [16, 16], z1, z2, **splits
        )
        return [
            (mah, mah["empirical_joint_envelope_coverage"]),
            (facet, facet["empirical_envelope_coverage"]),
        ]

    for rep, envelope_coverage in reports(0, 5):
        assert (rep["n_test"], rep["n_true_safe"], rep["n_certified"]) == (5, 3, 3)
        assert rep["certified_coverage_overall"] == pytest.approx(0.6)
        assert rep["certified_coverage_on_true_safe"] == pytest.approx(2.0 / 3.0)
        assert envelope_coverage == pytest.approx(0.8)
        assert rep["empirical_validity_on_certified"] == pytest.approx(2.0 / 3.0)
        assert rep["false_certification_count"] == 1
        assert rep["within_envelope_false_certification_count"] == 0

    # Pair 3 alone: with no truly safe item the coverage on truly safe items is undefined
    for rep, _ in reports(3, 4):
        assert (rep["n_true_safe"], rep["n_certified"]) == (0, 0)
        assert rep["certified_coverage_on_true_safe"] is None

    # With a certificate that accepts everything, pair 3 is a false certification inside the envelopes
    monkeypatch.setattr(mc, "mahalanobis_polyhedral_cert", lambda *args: True)
    monkeypatch.setattr(mc, "facet_projected_polyhedral_cert", lambda *args: True)
    for rep, _ in reports(0, 5):
        assert (rep["n_certified"], rep["false_certification_count"]) == (5, 2)
        assert rep["within_envelope_false_certification_count"] == 1


def test_facet_projected_calibration_needs_enough_items_for_its_level() -> None:
    """Three facets at ``alpha = 1/10`` use the level ``1/30`` each, which needs 29 items."""
    P = Q = [[1, 0], [0, 1]]
    H = [[1, 0], [0, 1], [1, 1]]

    def calibrate(n_cal: int, alpha: str) -> list[int]:
        z1 = [[0, 0] for _ in range(n_cal)]
        z2 = [[i, -2 * i] for i in range(n_cal)]
        return mc.calibrate_facet_projected_envelopes(
            P, Q, H, z1, z2, alpha, train_ids=["tr"], cal_ids=list(range(n_cal)), test_ids=["te"]
        )

    # Rank ceil(30 * 29/30) = 29 is the largest residual (i = 28), on each facet
    assert calibrate(29, "0.10") == [28**2, 56**2, 28**2]
    with pytest.raises(ValueError, match="ERR_INSUFFICIENT_CAL_SAMPLES.*n_cal >= 29, got n_cal=28"):
        calibrate(28, "0.10")
    for bad_alpha in ("0", "1", "-0.1"):
        with pytest.raises(ValueError, match="ERR_INVALID_ALPHA"):
            calibrate(29, bad_alpha)


def test_split_leakage_and_sample_starvation_guards() -> None:
    P_int = [[10000 if i == j else 0 for j in range(32)] for i in range(40)]
    Q_int = [[10000 if i == j else 0 for j in range(32)] for i in range(40)]
    H_int = [[10000 if j == 0 else 0 for j in range(32)]]

    # N_train = 159 < 5 * 32 = 160 must raise ERR_SAMPLE_STARVATION
    z1_short = [[0] * 40 for _ in range(159)]
    z2_short = [[1] * 40 for _ in range(159)]
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVATION"):
        mc.fit_mahalanobis_whitener(
            P_int,
            Q_int,
            z1_short,
            z2_short,
            H_int,
            train_ids=list(range(159)),
            cal_ids=list(range(159, 199)),
            test_ids=list(range(199, 239)),
        )

    # Overlapping splits with N_train = 160 >= 5 * 32 must raise ERR_SPLIT_LEAKAGE
    z1_ok = [[0] * 40 for _ in range(160)]
    z2_ok = [[1] * 40 for _ in range(160)]
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        mc.fit_mahalanobis_whitener(
            P_int,
            Q_int,
            z1_ok,
            z2_ok,
            H_int,
            train_ids=list(range(160)),
            cal_ids=[159] + list(range(161, 200)),
            test_ids=list(range(200, 240)),
        )

    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        mc.fit_mahalanobis_whitener(
            P_int,
            Q_int,
            z1_ok,
            z2_ok,
            H_int,
            train_ids=list(range(160)),
            cal_ids=list(range(160, 200)),
            test_ids=[199] + list(range(201, 240)),
        )


def test_mahalanobis_cert_imports_without_numpy_and_bytecode_hygiene() -> None:
    proc_std = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, 'python'); "
                "import platonic.mahalanobis_cert as mc; "
                "assert 'numpy' not in sys.modules; "
                "assert mc.two_term_sqrt_free_cert(9, 16, 7) is True"
            ),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc_std.returncode == 0
    rc.assert_clean_bytecode(REPO_ROOT)


def test_rust_fast_cert_mahalanobis_single_and_batch_parity() -> None:
    """Verify 1-to-1 bit-for-bit parity between `mahalanobis_cert` and Rust `fast_cert` (`u512` + batch)."""
    # 1. Exact twoTermSqrtFreeCert parity including > 2^240 u512 limb boundary & > i128 escalation
    a = (1 << 60) + 3
    b = (1 << 60) + 5
    x_sq = a * a
    y_sq = b * b
    m_exact = a + b
    scalar_cases = [
        (9, 16, 7),
        (9, 16, 6),
        (2, 8, 4),
        (2, 8, 5),
        (9, 1, 2),  # conjugate-root trap
        (-1, 4, 10),
        (4, -1, 10),
        (1, 1, -5),
        (0, 0, 0),
        (x_sq, y_sq, m_exact),
        (x_sq, y_sq, m_exact - 1),
        (x_sq + 1, y_sq, m_exact),
    ]
    for xs, ys, mb in scalar_cases:
        expected = mc.two_term_sqrt_free_cert(xs, ys, mb)
        got, used_fast = fast.fast_two_term_sqrt_free_cert(xs, ys, mb)
        assert got is expected
        assert used_fast is True

    # > i128 fallback check
    huge_a = 1 << 70
    huge_x = huge_a * huge_a  # 2^140 > i128::MAX
    got_huge, used_fast_huge = fast.fast_two_term_sqrt_free_cert(huge_x, huge_x, 2 * huge_a)
    assert got_huge is True
    assert used_fast_huge is False

    # 2. High-k (k = 32) anisotropic dilution + Rust single & zero-copy batch parity
    rng = random.Random(20261114)
    d1, d2, k, m = 96, 128, 32, 3
    n_train, n_cal, n_test = 160, 40, 40
    scale_s = 10_000
    train_ids = list(range(0, n_train))
    cal_ids = list(range(n_train, n_train + n_cal))
    test_ids = list(range(n_train + n_cal, n_train + n_cal + n_test))

    def random_stiefel(rows: int, cols: int) -> list[list[float]]:
        cols_list: list[list[float]] = []
        for _ in range(cols):
            v = [rng.gauss(0.0, 1.0) for _ in range(rows)]
            for basis_col in cols_list:
                ip = sum(v[i] * basis_col[i] for i in range(rows))
                v = [v[i] - ip * basis_col[i] for i in range(rows)]
            nrm = math.sqrt(sum(x * x for x in v))
            cols_list.append([x / nrm for x in v])
        return [[cols_list[c][r] for c in range(cols)] for r in range(rows)]

    P_f = random_stiefel(d1, k)
    Q_f = random_stiefel(d2, k)
    P_int = rc.scale_matrix(P_f, scale_s)
    Q_int = rc.scale_matrix(Q_f, scale_s)
    H_f = [
        [1.0 if j == 0 else (0.03 if j < 3 else 0.0) for j in range(k)],
        [1.0 if j == 1 else (-0.02 if j < 3 else 0.0) for j in range(k)],
        [0.8 if j == 2 else (0.15 if j == 0 else 0.0) for j in range(k)],
    ]
    H_int = rc.scale_matrix(H_f, scale_s)
    tau_int = [rc.scale_threshold_conservative(0.0, scale_s, 3) for _ in range(m)]

    z1_all: list[list[int]] = []
    z2_all: list[list[int]] = []
    for idx in range(n_train + n_cal + n_test):
        safe_item = idx % 2 == 0
        u1 = [
            (rng.uniform(0.35, 0.75) if safe_item else rng.uniform(-0.70, -0.20))
            if j < 3
            else rng.gauss(0.0, 0.5)
            for j in range(k)
        ]
        u2 = [
            u1[j] + (rng.gauss(0.0, 0.012) if j < 3 else rng.gauss(0.0, 0.45))
            for j in range(k)
        ]
        z1_f = [sum(P_f[r][j] * u1[j] for j in range(k)) for r in range(d1)]
        z2_f = [sum(Q_f[r][j] * u2[j] for j in range(k)) for r in range(d2)]
        z1_all.append(rc.scale_vector(z1_f, scale_s))
        z2_all.append(rc.scale_vector(z2_f, scale_s))

    z1_train = [z1_all[i] for i in train_ids]
    z2_train = [z2_all[i] for i in train_ids]
    z1_cal = [z1_all[i] for i in cal_ids]
    z2_cal = [z2_all[i] for i in cal_ids]
    z2_test = [z2_all[i] for i in test_ids]

    cal_iso = [rc.AlignmentResidualSq(P_int, Q_int, z1_cal[i], z2_cal[i]) for i in range(n_cal)]
    eps_iso_sq = fc.calibrate_conformal_envelope(
        cal_iso, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )

    for mode in ("task_factored", "full"):
        fit_m = mc.fit_mahalanobis_whitener(
            P_int,
            Q_int,
            z1_train,
            z2_train,
            H_int,
            mode=mode,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        W_int = fit_m["W_int"]
        G_int = fit_m["G_int"]
        s_mah = fit_m["s"]

        for j in range(m):
            ref_res = mc.dual_decomp_residual(s_mah, W_int, H_int[j], G_int[j])
            fast_res, used_f_res = fast.fast_dual_decomp_residual(s_mah, W_int, H_int[j], G_int[j])
            assert fast_res == ref_res
            assert used_f_res is True

        cal_mah: list[int] = []
        for i in range(n_cal):
            w_py = mc.whitened_residual_sq(W_int, P_int, Q_int, z1_cal[i], z2_cal[i])
            w_rs, used_f_w = fast.fast_whitened_residual_sq(W_int, P_int, Q_int, z1_cal[i], z2_cal[i])
            assert w_rs == w_py
            assert used_f_w is True
            cal_mah.append(w_py)

        eps_mah_sq = fc.calibrate_conformal_envelope(
            cal_mah, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
        )

        ref_h0_certs: list[bool] = []
        ref_poly_certs: list[bool] = []
        for i in range(n_test):
            c_h0_py = mc.mahalanobis_halfspace_cert(
                Q_int, W_int, H_int[0], G_int[0], s_mah, tau_int[0], eps_mah_sq, eps_iso_sq, z2_test[i]
            )
            c_h0_rs, used_h0 = fast.fast_mahalanobis_halfspace_cert(
                Q_int, W_int, H_int[0], G_int[0], s_mah, tau_int[0], eps_mah_sq, eps_iso_sq, z2_test[i]
            )
            assert c_h0_rs is c_h0_py
            assert used_h0 is True
            ref_h0_certs.append(c_h0_py)

            c_poly_py = mc.mahalanobis_polyhedral_cert(
                Q_int, W_int, H_int, G_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, z2_test[i]
            )
            c_poly_rs, used_poly = fast.fast_mahalanobis_polyhedral_cert(
                Q_int, W_int, H_int, G_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, z2_test[i]
            )
            assert c_poly_rs is c_poly_py
            assert used_poly is True
            ref_poly_certs.append(c_poly_py)

        assert sum(ref_poly_certs) >= 17  # > 85% of the 20 true-safe test items certified!

        # Contiguous int64 zero-copy buffer batch check
        flat_arr = array.array("q", (val for row in z2_test for val in row))
        mv_contig = memoryview(flat_arr)
        batch_certs, fast_cnt = fast.fast_batch_mahalanobis_polyhedral(
            Q_int, W_int, H_int, G_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, mv_contig
        )
        assert batch_certs == ref_poly_certs
        assert fast_cnt == n_test

        # Single-facet batch check matching mahalanobis_halfspace_cert
        batch_h0, fast_cnt_h0 = fast.fast_batch_mahalanobis_polyhedral(
            Q_int, W_int, [H_int[0]], [G_int[0]], s_mah, [tau_int[0]], eps_mah_sq, eps_iso_sq, z2_test
        )
        assert batch_h0 == ref_h0_certs
        assert fast_cnt_h0 == n_test

        # Mixed batch with one > i64 row (escalates only that row, keeping N - 1 rows on Rust fastpath)
        mixed_batch = [list(r) for r in z2_test]
        mixed_batch[3] = [1 << 65] + [0] * (d2 - 1)
        expected_mixed = list(ref_poly_certs)
        expected_mixed[3] = mc.mahalanobis_polyhedral_cert(
            Q_int, W_int, H_int, G_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, mixed_batch[3]
        )
        got_mixed, fast_mixed_cnt = fast.fast_batch_mahalanobis_polyhedral(
            Q_int, W_int, H_int, G_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, mixed_batch
        )
        assert got_mixed == expected_mixed
        assert fast_mixed_cnt == n_test - 1

