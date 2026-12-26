"""Unit and property tests for ``platonic.firewall_cert``.

Verifies exact Lean 4.34.1 parity across:
  - ``Platonic.PolyhedralCert`` (single-pass halfspace, m-facet polyhedral cones, overcomplete SAE cones)
  - ``Platonic.QuantizedFirewall`` (Euclidean lattice division, 3-way FirewallDecision across Regimes 1-3)
  - Strict split-conformal calibration disjointness (``ERR_SPLIT_LEAKAGE``)
"""
from __future__ import annotations

from fractions import Fraction
import pathlib
import subprocess
import sys

import pytest

from platonic import firewall_cert as fc
from platonic import rational_cert as rc


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_ediv_int_negative_and_positive_lean_parity() -> None:
    # Explicit negative lattice edge cases; `Platonic/QuantizedFirewall.lean` quantizes with `Int.ediv`
    assert fc.ediv_int(-1, 4) == -1
    assert fc.ediv_int(-3, 4) == -1
    assert fc.ediv_int(-4, 4) == -1
    assert fc.ediv_int(-5, 4) == -2
    assert fc.ediv_int(0, 4) == 0
    assert fc.ediv_int(3, 4) == 0
    assert fc.ediv_int(4, 4) == 1
    assert fc.ediv_int(18, 4) == 4

    for q in (1, 2, 3, 4, 7, 10, 10000):
        for x in range(-35, 36):
            quot = fc.ediv_int(x, q)
            rem = x - q * quot
            assert 0 <= rem < q
            assert fc.quantize_coord(q, x) == quot

    for bad_q in (0, -1, -4):
        with pytest.raises(ValueError, match="ERR_INVALID_STEP"):
            fc.ediv_int(5, bad_q)

    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fc.ediv_int(True, 4)
    with pytest.raises(ValueError, match="ERR_INVALID_INT"):
        fc.ediv_int(4, False)


def test_single_pass_and_polyhedral_cone_transport_and_margin_boundary() -> None:
    # Exact match to Platonic.PolyhedralCert.sae_overcomplete_m5_k2_witness (d1=3, d2=4, k=2, m=5)
    P = [[10, 1], [0, 10], [0, 0]]
    Q = [[10, 0], [0, 10], [1, 1], [0, 0]]
    D = [[1, 0], [1, 1], [2, -1], [-1, -1], [-1, 2]]
    poly_tau = [50, 90, 65, -120, 5]
    z1 = [6, 4, 3]
    z2 = [6, 4, 1, 5]

    assert rc.ScaledStiefelDefectSq(10, P) == 201
    assert rc.ScaledStiefelDefectSq(10, Q) == 4
    align_sq = rc.AlignmentResidualSq(P, Q, z1, z2)
    assert align_sq == 26
    assert align_sq <= 30

    assert fc.polyhedral_cert(Q, D, poly_tau, 30, z2) is True
    u1 = rc.matVec(rc.transpose(P), z1)
    assert u1 == [60, 46]
    assert fc.polyhedral_safe(D, poly_tau, u1) is True

    # 1-unit Cauchy-Schwarz boundary test on singlePassHalfspaceCert:
    # u2 = Q^T z2 = [61, 41]. Take h = [2, -1] (normSq = 5), dot(h, u2) = 81.
    # Choose tau = 71 => m2 = 10, m2^2 = 100. With normSq(h) = 5, eps_align_sq = 20 gives 100 <= 100 (True),
    # while eps_align_sq = 21 gives 105 <= 100 (False).
    h = [2, -1]
    assert fc.single_pass_halfspace_cert(Q, h, 71, 20, z2) is True
    assert fc.single_pass_halfspace_cert(Q, h, 71, 21, z2) is False

    # Negative target margin m2 < 0 must fail even when m2^2 >= normSq(h) * eps_align_sq
    assert fc.single_pass_halfspace_cert(Q, h, 100, 1, z2) is False


def test_overcomplete_sae_active_and_dead_feature_certs() -> None:
    P = [[10, 1], [0, 10], [0, 0]]
    Q = [[10, 0], [0, 10], [1, 1], [0, 0]]
    D = [[1, 0], [1, 1], [2, -1], [-1, -1], [-1, 2]]
    bias = [20, 50, 40, -80, 40]
    z1 = [6, 4, 3]
    z2 = [6, 4, 1, 5]

    assert fc.sae_active_feature_cert(Q, D, bias, 0, 30, 30, z2) is True
    assert fc.sae_active_feature_cert(Q, D, bias, 1, 40, 30, z2) is True
    assert fc.sae_active_feature_cert(Q, D, bias, 2, 25, 30, z2) is True
    assert fc.sae_dead_feature_cert(Q, D, bias, 3, 30, z2) is True
    assert fc.sae_dead_feature_cert(Q, D, bias, 4, 30, z2) is True

    u1 = rc.matVec(rc.transpose(P), z1)
    sae_u1 = fc.sae_encode(D, bias, u1)
    assert sae_u1[0] >= 30
    assert sae_u1[1] >= 40
    assert sae_u1[2] >= 25
    assert sae_u1[3] == 0
    assert sae_u1[4] == 0

    summary = fc.sae_feature_certs(Q, D, bias, [30, 40, 25, 1, 1], 30, z2)
    assert summary["certified_active_indices"] == [0, 1, 2]
    assert summary["certified_dead_indices"] == [3, 4]

    # Negative lower bound lb < 0 must be rejected
    assert fc.sae_active_feature_cert(Q, D, bias, 0, -1, 1, z2) is False

    # 1-unit excess^2 boundary on feature 0: D[0]=[1,0] (normSq=1), dot(D[0], u2)=61, bias[0]=20.
    # For lb=30, excess = 61 - 20 - 30 = 11, excess^2 = 121.
    assert fc.sae_active_feature_cert(Q, D, bias, 0, 30, 121, z2) is True
    assert fc.sae_active_feature_cert(Q, D, bias, 0, 30, 122, z2) is False

    # 1-unit deficit^2 boundary on feature 4: D[4]=[-1,2] (normSq=5), dot(D[4], u2)=-61+82=21, bias[4]=40.
    # deficit = 40 - 21 = 19, deficit^2 = 361. 5 * 72 = 360 <= 361 (True); 5 * 73 = 365 > 361 (False).
    assert fc.sae_dead_feature_cert(Q, D, bias, 4, 72, z2) is True
    assert fc.sae_dead_feature_cert(Q, D, bias, 4, 73, z2) is False

    with pytest.raises(ValueError, match="ERR_FEATURE_INDEX_OOB"):
        fc.sae_active_feature_cert(Q, D, bias, 5, 1, 1, z2)
    with pytest.raises(ValueError, match="ERR_FEATURE_INDEX_OOB"):
        fc.sae_dead_feature_cert(Q, D, bias, -1, 1, z2)


def test_evaluate_firewall_three_regimes_and_nonpositive_step() -> None:
    # Exact match to Platonic.QuantizedFirewall.firewall_three_regime_witness
    Q = [[1, 0], [0, 1], [0, 0], [0, 0]]
    h = [2, 1]
    z_clean = [18, -3, 0, 0]
    z_lsb_stego = [18, -3, 2, -2]
    z_sub_quantum = [19, -2, 0, 0]
    z_abstain = [14, -3, 0, 0]
    z_reject = [18, -3, 3, -4]

    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 4, 10, z_clean) == ("PassQuantized", [4, -1])
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 4, 10, z_lsb_stego) == ("PassQuantized", [4, -1])
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 4, 10, z_sub_quantum) == ("PassQuantized", [4, -1])
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 4, 10, z_abstain) == ("AbstainMargin", None)
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 4, 10, z_reject) == ("RejectNullAnomaly", None)

    # Non-positive quantization step q <= 0 must return AbstainMargin (matching Lean `0 < q ∧ ...`)
    # when NullResidualSq <= epsNullSq, and RejectNullAnomaly when NullResidualSq > epsNullSq.
    assert fc.evaluate_firewall(Q, h, 1, 0, 10, 4, 10, z_clean) == ("AbstainMargin", None)
    assert fc.evaluate_firewall(Q, h, 1, -4, 10, 4, 10, z_clean) == ("AbstainMargin", None)
    assert fc.evaluate_firewall(Q, h, 1, 0, 10, 4, 10, z_reject) == ("RejectNullAnomaly", None)

    # Exact 1-unit m_eff^2 boundary on z_clean:
    # code = [4, -1], q * code = [16, -4], dot(h, q * code) = 28, q * l1Norm(h) = 4 * 3 = 12, tau = 10
    # => m_eff = 28 - 12 - 10 = 6, m_eff^2 = 36, normSq(h) = 5.
    # eps_align_sq = 7 => 5 * 7 = 35 <= 36 (PassQuantized); eps_align_sq = 8 => 5 * 8 = 40 > 36 (AbstainMargin).
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 7, 10, z_clean) == ("PassQuantized", [4, -1])
    assert fc.evaluate_firewall(Q, h, 1, 4, 10, 8, 10, z_clean) == ("AbstainMargin", None)


def test_conformal_envelope_strict_split_disjointness() -> None:
    train_ids = list(range(0, 160))
    cal_ids = list(range(160, 200))
    test_ids = list(range(200, 240))
    cal_residuals = [100 * (i + 1) for i in range(40)]  # 100, 200, ..., 4000

    # For n = 40, alpha = 0.10: ceil((40 + 1) * (1 - 1/10)) = ceil(369 / 10) = 37 (1-based) => 3700
    q_10 = fc.calibrate_conformal_envelope(
        cal_residuals,
        Fraction(1, 10),
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert q_10 == 3700

    # For n = 40, alpha = 0.05: ceil(41 * 19 / 20) = ceil(779 / 20) = 39 (1-based) => 3900
    q_05 = fc.calibrate_conformal_envelope(
        cal_residuals,
        "0.05",
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert q_05 == 3900

    # Overlap between train and cal must raise ERR_SPLIT_LEAKAGE
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fc.calibrate_conformal_envelope(
            cal_residuals,
            "0.10",
            train_ids=train_ids + [160],
            cal_ids=cal_ids,
            test_ids=test_ids,
        )

    # Overlap between cal and test must raise ERR_SPLIT_LEAKAGE
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fc.calibrate_conformal_envelope(
            cal_residuals,
            "0.10",
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=[199] + test_ids[1:],
        )

    # Overlap between train and test must raise ERR_SPLIT_LEAKAGE
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fc.calibrate_conformal_envelope(
            cal_residuals,
            "0.10",
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=[0] + test_ids[1:],
        )

    # Duplicate IDs within a single split must raise ERR_SPLIT_LEAKAGE
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fc.calibrate_conformal_envelope(
            cal_residuals,
            "0.10",
            train_ids=train_ids,
            cal_ids=[160, 160] + cal_ids[2:],
            test_ids=test_ids,
        )

    # Insufficient calibration sample size for ultra-small alpha (ceil(41 * 0.99) = 41 > 40)
    with pytest.raises(ValueError, match="ERR_INSUFFICIENT_CAL_SAMPLES"):
        fc.calibrate_conformal_envelope(
            cal_residuals,
            "0.01",
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )

    # Invalid alpha bounds and mismatched residual count
    for bad_alpha in (0, 1, -0.1, 1.2):
        with pytest.raises(ValueError, match="ERR_INVALID_ALPHA"):
            fc.calibrate_conformal_envelope(
                cal_residuals,
                bad_alpha,
                train_ids=train_ids,
                cal_ids=cal_ids,
                test_ids=test_ids,
            )

    with pytest.raises(ValueError, match="ERR_CAL_LENGTH_MISMATCH"):
        fc.calibrate_conformal_envelope(
            cal_residuals[:-1],
            "0.10",
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )


def test_heldout_coverage_and_validity_accounting() -> None:
    H = [[1, 0], [0, 1]]
    tau = [20, 20]

    train_ids = [0, 1, 2, 3]
    cal_ids = [4, 5, 6, 7, 8, 9, 10, 11, 12]
    test_ids = [13, 14, 15, 16, 17]

    # Calibrate eps_align_sq on 9 calibration items at alpha = 0.20 => ceil(10 * 0.8) = 8th item = 16
    cal_res = [0, 1, 4, 4, 9, 9, 16, 16, 25]
    eps_align_sq = fc.calibrate_conformal_envelope(
        cal_res,
        "0.20",
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert eps_align_sq == 16

    # 5 held-out test pairs:
    # 0: safe with wide margin -> certified
    # 1: safe with wide margin -> certified
    # 2: safe on P^T z1 ([22, 22] >= [20, 20]) but tight margin on Q^T z2 ([22, 22], mr=2, 2^2 < 1*16) -> abstains
    # 3: genuinely unsafe ([10, 10] < [20, 20]) -> rejected/not certified
    # 4: unsafe source [10, 10], but target [50, 50] -> certified, so a false certification.
    #    Its residual 40^2 + 40^2 = 3200 is outside the envelope 16, so the theorem is not violated.
    P_unit = [[1, 0], [0, 1], [0, 0]]
    Q_unit = [[1, 0], [0, 1], [0, 0], [0, 0]]
    z1_u = [[50, 50, 0], [60, 60, 0], [22, 22, 0], [10, 10, 0], [10, 10, 0]]
    z2_u = [[50, 50, 0, 0], [60, 60, 0, 0], [22, 22, 0, 0], [10, 10, 0, 0], [50, 50, 0, 0]]

    report = fc.evaluate_heldout_polyhedral_coverage(
        P_unit,
        Q_unit,
        H,
        tau,
        eps_align_sq,
        z1_u,
        z2_u,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert report["n_test"] == 5
    assert report["n_true_safe"] == 3
    assert report["n_certified"] == 3
    assert report["certified_coverage_overall"] == pytest.approx(0.6)
    assert report["certified_coverage_on_true_safe"] == pytest.approx(2.0 / 3.0)
    assert report["empirical_envelope_coverage"] == pytest.approx(0.8)
    assert report["empirical_validity_on_certified"] == pytest.approx(2.0 / 3.0)
    assert report["false_certification_count"] == 1

    # Pair 3 alone: with no truly safe item the coverage on truly safe items is undefined
    unsafe_only = fc.evaluate_heldout_polyhedral_coverage(
        P_unit,
        Q_unit,
        H,
        tau,
        eps_align_sq,
        z1_u[3:4],
        z2_u[3:4],
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids[3:4],
    )
    assert unsafe_only["n_true_safe"] == 0
    assert unsafe_only["certified_coverage_on_true_safe"] is None


def test_split_level_is_refused_exactly_when_the_calibrator_refuses_it() -> None:
    """``_split_alpha`` and ``calibrate_conformal_envelope`` must need the same number of items."""
    for alpha in (Fraction(1, 10), Fraction(1, 20), Fraction(3, 10)):
        for n_envelopes in (1, 2, 3, 4):
            level = alpha / n_envelopes
            for n_cal in range(1, 90):
                try:
                    fc.calibrate_conformal_envelope(
                        [0] * n_cal, level, train_ids=[-1], cal_ids=range(n_cal), test_ids=[-2]
                    )
                except ValueError as exc:
                    assert "ERR_INSUFFICIENT_CAL_SAMPLES" in str(exc)
                    with pytest.raises(ValueError, match="ERR_INSUFFICIENT_CAL_SAMPLES"):
                        fc._split_alpha(alpha, n_envelopes, n_cal)
                else:
                    assert fc._split_alpha(alpha, n_envelopes, n_cal) == level


def test_stdlib_only_and_bytecode_hygiene() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, 'python'); "
                "import platonic.firewall_cert as fc; "
                "assert 'numpy' not in sys.modules; "
                "assert fc.ediv_int(-3, 4) == -1"
            ),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    rc.assert_clean_bytecode(REPO_ROOT)

