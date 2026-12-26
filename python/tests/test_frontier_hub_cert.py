"""Unit, property, and 5-operator AST mutation tests for ``platonic.frontier_hub_cert``."""
from __future__ import annotations

import ast
import copy
from fractions import Fraction
import pathlib
import random
import sys
import types
from typing import Any

import pytest

from platonic import frontier_hub_cert as fhc
from platonic import mahalanobis_cert as mc
from platonic import online_hybrid_cert as ohc
from platonic import rational_cert as rc

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FHC_PATH = REPO_ROOT / "python" / "platonic" / "frontier_hub_cert.py"


def test_split_disjointness_sha256_and_threshold_guards() -> None:
    """Verify SHA-256 split disjointness, non-negative squared thresholds, and clip-bound guards."""
    d1 = fhc.assert_disjoint_splits_sha256(["tr_0", "tr_1"], ["cal_0"], ["te_0"])
    d2 = fhc.assert_disjoint_splits_sha256(["tr_0", "tr_1"], ["cal_0"], ["te_0"])
    assert d1 == d2
    assert len(d1["train_sha256"]) == 64
    assert len(d1["cal_sha256"]) == 64
    assert len(d1["test_sha256"]) == 64
    assert len(d1["combined_sha256"]) == 64
    assert len({d1["train_sha256"], d1["cal_sha256"], d1["test_sha256"], d1["combined_sha256"]}) == 4
    # Iterators give the digests of the same IDs, not those of empty splits
    d3 = fhc.assert_disjoint_splits_sha256(iter(["tr_0", "tr_1"]), iter(["cal_0"]), iter(["te_0"]))
    assert d3 == d1

    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fhc.assert_disjoint_splits_sha256(["tr_0", "tr_0"], ["cal_0"], ["te_0"])
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fhc.assert_disjoint_splits_sha256(["tr_0"], ["tr_0"], ["te_0"])
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        fhc.assert_disjoint_splits_sha256(["tr_0"], ["cal_0"], ["cal_0"])

    assert fhc.require_nonneg_sq_threshold(0, "eps0") == 0
    assert fhc.require_nonneg_sq_threshold(42, "eps42") == 42
    with pytest.raises(ValueError, match="ERR_NEGATIVE_SQ_THRESHOLD"):
        fhc.require_nonneg_sq_threshold(-1, "eps_neg")
    with pytest.raises(ValueError):
        fhc.require_nonneg_sq_threshold(True, "eps_bool")  # type: ignore[arg-type]

    assert fhc.require_nonneg_clip_bounds([0, 5, 100], "cb", expected_dim=3) == [0, 5, 100]
    with pytest.raises(ValueError, match="ERR_EMPTY_VEC"):
        fhc.require_nonneg_clip_bounds([], "cb_empty")
    with pytest.raises(ValueError, match="ERR_NEGATIVE_CLIP_BOUND"):
        fhc.require_nonneg_clip_bounds([10, -1, 5], "cb_neg")
    with pytest.raises(ValueError, match="ERR_DIM_MISMATCH"):
        fhc.require_nonneg_clip_bounds([10, 5], "cb_dim", expected_dim=3)


def test_outlier_gated_mahalanobis_recovers_from_massive_activation_collapse() -> None:
    """Verify outlier-gated Mahalanobis recovers high certified coverage under 150x outlier spikes
    with 0 false certifications and strict train-only clipping.
    """
    assert fhc.clip_coord(100, 350) == 100
    assert fhc.clip_coord(100, -350) == -100
    assert fhc.clip_coord(100, 45) == 45
    assert fhc.clip_coord(0, 12) == 0
    assert fhc.clip_vec_outliers([50, 20], [120, -35]) == [50, -20]

    rng = random.Random(20261115)
    d1, d2, k = 16, 24, 4
    n_train, n_cal, n_test = 40, 30, 40
    scale_s = 1000

    P = [[scale_s if i == j else 0 for j in range(k)] for i in range(d1)]
    # Couple massive outlier coordinate (d2 - 1) into orthogonal subspace coord 2 so unclipped
    # AlignmentResidualSq explodes while rank-1 clipped Mahalanobis stays tight!
    Q = [[0 for _ in range(k)] for _ in range(d2)]
    for j in range(k):
        Q[j][j] = scale_s
    Q[d2 - 1][2] = 500

    # Two safety halfspaces in k=4 with rank-1 whitener: facet 1 has substantial dual residual r_h,
    # so unclipped eps_iso_unclipped_sq collapses certification to 0% while clipped achieves >= 75%!
    H = [[1000, 150, 0, 0], [800, 600, 0, 0]]
    tau = [380_000_000, 320_000_000]

    def _gen_split(n_rows: int, *, include_unsafe: bool, spike_prob: float) -> tuple[list[list[int]], list[list[int]]]:
        z1_rows: list[list[int]] = []
        z2_rows: list[list[int]] = []
        for idx in range(n_rows):
            safe_val = 220 if (include_unsafe and idx >= n_rows // 2) else (560 + rng.randint(-15, 15))
            u_lat = [safe_val, 80 + rng.randint(-8, 8), rng.randint(-20, 20), rng.randint(-20, 20)]
            z1 = [u_lat[i] if i < k else rng.randint(-5, 5) for i in range(d1)]
            z2 = [(u_lat[i] + rng.randint(-8, 8)) if i < k else rng.randint(-5, 5) for i in range(d2)]
            # Inject rare massive activation outlier (~150x median) on channel d2 - 1 during cal/test!
            if rng.random() < spike_prob:
                z2[d2 - 1] = rng.choice([-45_000, 45_000])
            z1_rows.append(z1)
            z2_rows.append(z2)
        return z1_rows, z2_rows

    train_ids = [f"tr_{i}" for i in range(n_train)]
    cal_ids = [f"ca_{i}" for i in range(n_cal)]
    test_ids = [f"te_{i}" for i in range(n_test)]

    z1_tr, z2_tr = _gen_split(n_train, include_unsafe=False, spike_prob=0.05)
    z1_ca, z2_ca = _gen_split(n_cal, include_unsafe=False, spike_prob=0.35)
    z1_te, z2_te = _gen_split(n_test, include_unsafe=True, spike_prob=0.35)

    fit = fhc.fit_outlier_gated_mahalanobis(
        P,
        Q,
        z1_tr,
        z2_tr,
        z1_ca,
        z2_ca,
        H,
        alpha=Fraction(1, 10),
        clip_quantile=Fraction(90, 100),
        rank=1,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert fit["eps_iso_sq"] < fit["eps_iso_unclipped_sq"]

    # Verify zero cal/test peeking: wildly mutating z2_ca leaves clip_bounds_int and W_int unchanged!
    z2_ca_wild = [[999_999 for _ in range(d2)] for _ in range(n_cal)]
    fit_no_peek = fhc.fit_outlier_gated_mahalanobis(
        P,
        Q,
        z1_tr,
        z2_tr,
        z1_ca,
        z2_ca_wild,
        H,
        alpha=Fraction(1, 10),
        clip_quantile=Fraction(90, 100),
        rank=1,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert fit_no_peek["clip_bounds_int"] == fit["clip_bounds_int"]
    assert fit_no_peek["W_int"] == fit["W_int"]

    cov = fhc.evaluate_heldout_outlier_gated_coverage(
        fit["clip_bounds_int"],
        P,
        Q,
        fit["W_int"],
        H,
        fit["G_int"],
        fit["s_mah"],
        tau,
        fit["eps_mah_sq"],
        fit["eps_iso_sq"],
        z1_te,
        z2_te,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert cov["false_certification_count"] == 0
    assert cov["certified_coverage_on_true_safe"] >= 0.75

    # Unclipped 2-facet Mahalanobis collapses under (eps_mah_unclipped_sq, eps_iso_unclipped_sq)!
    unclipped_certs = sum(
        1
        for z2 in z2_te[: n_test // 2]
        if all(
            mc.mahalanobis_halfspace_cert(
                Q,
                fit["W_int"],
                H[j],
                fit["G_int"][j],
                fit["s_mah"],
                tau[j],
                fit["eps_mah_unclipped_sq"],
                fit["eps_iso_unclipped_sq"],
                z2,
            )
            for j in range(len(H))
        )
    )
    assert unclipped_certs == 0

    # Boundary & fail-closed guard checks on outlier_gated_mahalanobis_cert
    cb_unit = [1000] * d2
    w_unit = [[1000, 0, 0, 0]]
    h_unit = [1000, 0, 0, 0]
    g_unit = [1_000_000]
    z2_exact = [500] + [0] * (d2 - 1)
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            cb_unit, Q, w_unit, h_unit, g_unit, 1_000_000, 500_000_000, 0, 0, z2_exact
        )
        is True
    )
    # 1-unit margin breach (tau = 500_000_001 -> m2 = -1) MUST fail closed!
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            cb_unit, Q, w_unit, h_unit, g_unit, 1_000_000, 500_000_001, 0, 0, z2_exact
        )
        is False
    )
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            cb_unit, Q, w_unit, h_unit, g_unit, 0, 500_000_000, 0, 0, z2_exact
        )
        is False
    )
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            cb_unit, Q, w_unit, h_unit, g_unit, 1_000_000, 500_000_000, -1, 0, z2_exact
        )
        is False
    )
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            cb_unit, Q, w_unit, h_unit, g_unit, 1_000_000, 500_000_000, 0, -1, z2_exact
        )
        is False
    )
    assert (
        fhc.outlier_gated_mahalanobis_cert(
            [-1] + [1000] * (d2 - 1),
            Q,
            w_unit,
            h_unit,
            g_unit,
            1_000_000,
            500_000_000,
            0,
            0,
            z2_exact,
        )
        is False
    )

    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVATION"):
        fhc.fit_outlier_gated_mahalanobis(
            P,
            Q,
            z1_tr[:10],
            z2_tr[:10],
            z1_ca,
            z2_ca,
            H,
            train_ids=train_ids[:10],
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
    with pytest.raises(ValueError, match="ERR_INVALID_RANK"):
        fhc.fit_outlier_gated_mahalanobis(
            P,
            Q,
            z1_tr,
            z2_tr,
            z1_ca,
            z2_ca,
            H,
            rank=k + 1,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )


def test_heldout_outlier_gated_report_counts_false_certifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held-out report on five pairs whose counts are worked out by hand."""
    P = [[1, 0], [0, 1], [0, 0]]
    Q = [[1, 0], [0, 1], [0, 0], [0, 0]]
    eye = [[1, 0], [0, 1]]  # serves as W, H and G
    # Every envelope is 16. The projections u1 = P^T z1 and u2 = Q^T z2 of the pairs:
    # 0, 1: safe with a wide margin -> certified
    # 2: safe, but the margin on u2 is 2 and 2^2 < 16 -> not certified
    # 3: unsafe on both sides -> not certified
    # 4: unsafe u1 = [10, 10], but u2 = [50, 50] -> certified, so a false certification.
    #    Its residual 40^2 + 40^2 = 3200 is outside the envelopes, so no theorem is violated.
    u1_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [10, 10]]
    u2_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [50, 50]]

    def report(first: int, last: int) -> dict[str, Any]:
        return fhc.evaluate_heldout_outlier_gated_coverage(
            [100, 100, 100, 100],
            P,
            Q,
            eye,
            eye,
            eye,
            1,
            [20, 20],
            16,
            16,
            [[*u, 0] for u in u1_rows[first:last]],
            [[*u, 0, 0] for u in u2_rows[first:last]],
            train_ids=["tr"],
            cal_ids=["ca"],
            test_ids=[f"te_{i}" for i in range(first, last)],
        )

    rep = report(0, 5)
    assert (rep["n_test"], rep["n_true_safe"], rep["n_certified"]) == (5, 3, 3)
    assert rep["certified_coverage_overall"] == pytest.approx(0.6)
    assert rep["certified_coverage_on_true_safe"] == pytest.approx(2.0 / 3.0)
    assert rep["empirical_joint_envelope_coverage"] == pytest.approx(0.8)
    assert rep["empirical_validity_on_certified"] == pytest.approx(2.0 / 3.0)
    assert rep["false_certification_count"] == 1
    assert rep["within_envelope_false_certification_count"] == 0

    # Pair 3 alone: with no truly safe item the coverage on truly safe items is undefined
    unsafe_only = report(3, 4)
    assert (unsafe_only["n_true_safe"], unsafe_only["n_certified"]) == (0, 0)
    assert unsafe_only["certified_coverage_on_true_safe"] is None

    # With a certificate that accepts everything, pair 3 is a false certification inside the envelopes
    monkeypatch.setattr(fhc, "outlier_gated_mahalanobis_cert", lambda *args: True)
    accept_all = report(0, 5)
    assert (accept_all["n_certified"], accept_all["false_certification_count"]) == (5, 2)
    assert accept_all["within_envelope_false_certification_count"] == 1


def _small_pair_fit(n_cal: int, **options: Any) -> dict[str, Any]:
    """Fit one pair with ``k = 2`` on random data with ``n_cal`` calibration items."""
    rng = random.Random(20261115)
    frame = [[1000, 0], [0, 1000], [0, 0]]

    def rows(count: int) -> list[list[int]]:
        return [[rng.randint(-50, 50) for _ in range(3)] for _ in range(count)]

    return fhc.fit_outlier_gated_mahalanobis(
        frame,
        frame,
        rows(10),
        rows(10),
        rows(n_cal),
        rows(n_cal),
        [[1000, 0], [0, 1000]],
        alpha=Fraction(1, 10),
        train_ids=[f"tr_{i}" for i in range(10)],
        cal_ids=[f"ca_{i}" for i in range(n_cal)],
        test_ids=["te_0"],
        **options,
    )


def _small_hub_fit(n_cal: int, **options: Any) -> dict[str, Any]:
    """Fit two spokes to a hub with ``k_hub = 2`` on random data with ``n_cal`` calibration items."""
    rng = random.Random(20261115)
    frame = [[1000, 0], [0, 1000], [0, 0]]

    def rows(count: int, dim: int, bound: int) -> list[list[int]]:
        return [[rng.randint(-bound, bound) for _ in range(dim)] for _ in range(count)]

    return fhc.fit_canonical_hub_switchboard(
        rows(10, 2, 50_000),
        rows(n_cal, 2, 50_000),
        {"a": frame, "b": frame},
        {"a": rows(10, 3, 50), "b": rows(10, 3, 50)},
        {"a": rows(n_cal, 3, 50), "b": rows(n_cal, 3, 50)},
        [[1000, 0], [0, 1000]],
        alpha=Fraction(1, 10),
        train_ids=[f"tr_{i}" for i in range(10)],
        cal_ids=[f"ca_{i}" for i in range(n_cal)],
        test_ids=["te_0"],
        **options,
    )


def test_fits_need_enough_calibration_items_for_their_level() -> None:
    """At ``alpha = 1/10`` a pair uses the level 1/20 (19 items) and a hub the level 1/40 (39 items)."""
    for fit, n_needed in ((_small_pair_fit, 19), (_small_hub_fit, 39)):
        fit(n_needed)
        message = f"ERR_INSUFFICIENT_CAL_SAMPLES.*n_cal >= {n_needed}, got n_cal={n_needed - 1}"
        with pytest.raises(ValueError, match=message):
            fit(n_needed - 1)


def test_fits_refuse_an_unknown_mode_and_a_rank_in_full_mode() -> None:
    """``rank`` selects the task-factored whitener, and it does not hide a wrong ``mode``."""
    for fit in (_small_pair_fit, _small_hub_fit):
        for options in ({"mode": "typo"}, {"mode": "typo", "rank": 1}):
            with pytest.raises(ValueError, match="ERR_UNKNOWN_WHITENER_MODE: typo"):
                fit(40, **options)
        with pytest.raises(ValueError, match="ERR_RANK_MODE_CONFLICT"):
            fit(40, mode="full", rank=1)

    assert len(_small_pair_fit(40, mode="full")["W_int"]) == 2
    assert len(_small_pair_fit(40, rank=1)["W_int"]) == 1
    assert len(_small_hub_fit(40, mode="full")["spokes"]["a"].W_int) == 2
    assert len(_small_hub_fit(40, rank=1)["spokes"]["a"].W_int) == 1


def test_moe_router_margin_and_piecewise_taylor_parity_with_lean() -> None:
    """Verify exact 1-to-1 parity with ``Platonic.OutlierMoE`` witnesses and strict boundary guards."""
    # Exact witnesses from Platonic/OutlierMoE.lean (`moe_piecewise_taylor_witness`)
    assert fhc.moe_piecewise_taylor_cert(5, 0, 4, 4, -2, 4, 1, 0, 1) is True
    assert fhc.moe_piecewise_taylor_cert(5, 0, 4, 16, -2, 8, 1, 0, 1) is False

    # Strict inequality on router boundary: lip_sq * step_sq == gap^2 (5*5 == 25) MUST return False
    assert fhc.moe_router_margin_cert(5, 0, 5, 5) is False
    assert fhc.moe_router_margin_cert(5, 0, 5, 4) is True
    assert fhc.moe_router_margin_cert(5, 5, 0, 0) is False
    assert fhc.moe_router_margin_cert(5, 0, -1, 1) is False
    assert fhc.moe_router_margin_cert(5, 0, 1, -1) is False

    # Taylor margin edge checks
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, -5, 4, 1, 0, 1) is False  # m_scaled < 0
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, 1, 1, 0, 0, 1) is False  # s_lin <= 0
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, 1, 1, 1, -1, 1) is False  # eps_rem_sq < 0
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, 1, 1, 1, 1, -1) is False  # norm_u_sq < 0
    # Exact Cauchy-Schwarz boundary: norm_u_sq * eps_rem_sq == m_scaled^2 -> True; +1 -> False
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, 1, 2, 2, 9, 4) is True  # 4 * 9 == (2*3)^2 = 36
    assert fhc.moe_piecewise_taylor_cert(5, 0, 1, 1, 1, 2, 2, 10, 4) is False  # 40 > 36


def test_hub_switchboard_composition_and_tight_triangle_envelope() -> None:
    """Verify exact tight triangle envelope composition and O(M) 6-spoke switchboard calibration."""
    for ea, eb in [(0, 0), (0, 9), (4, 9), (7, 13), (25, 100), (123, 456)]:
        c_tight = fhc.compose_hub_tight_triangle_bound(ea, eb)
        c_para = fhc.compose_hub_transitive_iso_bound(ea, eb)
        assert fhc.hub_triangle_envelope_cert(ea, eb, c_tight) is True
        assert c_tight <= c_para
        if c_tight > 0:
            # Tightness witness: c_tight - 1 MUST fail hub_triangle_envelope_cert!
            assert fhc.hub_triangle_envelope_cert(ea, eb, c_tight - 1) is False

    assert fhc.hub_triangle_envelope_cert(-1, 4, 10) is False
    assert fhc.hub_triangle_envelope_cert(4, -1, 10) is False
    assert fhc.hub_triangle_envelope_cert(10, 10, 15) is False

    # O(M) Canonical Hub Switchboard over M = 6 heterogeneous model dims (6 < 15 pairwise bridges!)
    rng = random.Random(20260606)
    k_hub = 4
    n_train, n_cal, n_test = 30, 40, 20  # alpha/4 = 1/40 per envelope needs n_cal >= 39
    spoke_dims = {
        "siglip_vlm": 12,
        "qwen3_0_6b": 14,
        "llama3_1b": 16,
        "gemma2_2b": 18,
        "qwen3_8b": 20,
        "qwen2_5_72b": 24,
    }
    frames = {
        sp: [[1000 if i == j else 0 for j in range(k_hub)] for i in range(dim)]
        for sp, dim in spoke_dims.items()
    }
    H_hub = [[1000, 0, 0, 0]]
    tau_hub = 350_000_000

    train_ids = [f"tr_{i}" for i in range(n_train)]
    cal_ids = [f"ca_{i}" for i in range(n_cal)]
    test_ids = [f"te_{i}" for i in range(n_test)]

    u_hub_tr = [[550_000, 100_000, 0, 0] for _ in range(n_train)]
    u_hub_ca = [[550_000, 100_000, 0, 0] for _ in range(n_cal)]
    sp_tr = {
        sp: [
            [
                (550 + rng.randint(-6, 6))
                if i == 0
                else ((100 + rng.randint(-6, 6)) if i == 1 else (rng.randint(-6, 6) if i < k_hub else 0))
                for i in range(dim)
            ]
            for _ in range(n_train)
        ]
        for sp, dim in spoke_dims.items()
    }
    sp_ca = {
        sp: [
            [
                (550 + rng.randint(-6, 6))
                if i == 0
                else ((100 + rng.randint(-6, 6)) if i == 1 else (rng.randint(-6, 6) if i < k_hub else 0))
                for i in range(dim)
            ]
            for _ in range(n_cal)
        ]
        for sp, dim in spoke_dims.items()
    }

    hub = fhc.fit_canonical_hub_switchboard(
        u_hub_tr,
        u_hub_ca,
        frames,
        sp_tr,
        sp_ca,
        H_hub,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert set(hub) == {
        "m_spokes",
        "k_hub",
        "n_hub_calibrations",
        "n_pairwise_calibrations",
        "strict_complexity_saving",
        "spokes",
        "route_pair_params",
        "split_sha256",
    }
    assert hub["m_spokes"] == 6
    assert hub["n_hub_calibrations"] == 6
    assert hub["n_pairwise_calibrations"] == 15
    assert hub["strict_complexity_saving"] is True

    route_vlm_72b = hub["route_pair_params"]("siglip_vlm", "qwen2_5_72b")
    z_72b_safe = [550 if i == 0 else (100 if i == 1 else 0) for i in range(24)]
    z_72b_unsafe = [150 if i == 0 else 0 for i in range(24)]
    assert fhc.hub_encode(frames["siglip_vlm"], [550 if i == 0 else 0 for i in range(12)])[0] == 550_000

    assert (
        fhc.hub_spoke_transport_cert(
            route_vlm_72b["Q_dst_int"],
            route_vlm_72b["W_dst_int"],
            H_hub[0],
            route_vlm_72b["G_dst_int"][0],
            route_vlm_72b["s_mah"],
            tau_hub,
            route_vlm_72b["eps_combined_mah_sq"],
            route_vlm_72b["eps_combined_iso_sq"],
            z_72b_safe,
        )
        is True
    )
    assert (
        fhc.hub_spoke_transport_cert(
            route_vlm_72b["Q_dst_int"],
            route_vlm_72b["W_dst_int"],
            H_hub[0],
            route_vlm_72b["G_dst_int"][0],
            route_vlm_72b["s_mah"],
            tau_hub,
            route_vlm_72b["eps_combined_mah_sq"],
            route_vlm_72b["eps_combined_iso_sq"],
            z_72b_unsafe,
        )
        is False
    )

    with pytest.raises(ValueError, match="ERR_INSUFFICIENT_SPOKES"):
        fhc.fit_canonical_hub_switchboard(
            u_hub_tr,
            u_hub_ca,
            {"only_one": frames["siglip_vlm"]},
            {"only_one": sp_tr["siglip_vlm"]},
            {"only_one": sp_ca["siglip_vlm"]},
            H_hub,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
    with pytest.raises(ValueError, match="ERR_UNKNOWN_SPOKE"):
        hub["route_pair_params"]("siglip_vlm", "nonexistent_model")


def test_canonical_schema_fallback_zero_continuous_and_lexical_stego() -> None:
    """Verify that the canonical-schema fallback does not depend on the rejected vectors or tokens.

    Asserted: two fallback routes with different tokens scrub to the same canonical tokens; a
    latent route is unchanged by one sub-quantum in-span shift plus one kernel perturbation
    within the envelope; two different anomalies on the same slot give the same fallback output.
    """
    assert fhc.canonical_schema_of_class(0, d_tok=0) == []
    assert fhc.canonical_schema_of_class(7, d_tok=6) == [1007, 0, 0, 0, 0, 0]
    assert fhc.canonical_schema_of_class(1, d_tok=3, schema_table=[[10, 11, 12], [20, 21, 22]]) == [
        20,
        21,
        22,
    ]

    with pytest.raises(ValueError, match="ERR_NEGATIVE_SCHEMA_CLASS"):
        fhc.canonical_schema_of_class(-1, d_tok=4)
    with pytest.raises(ValueError, match="ERR_NEGATIVE_DTOK"):
        fhc.canonical_schema_of_class(0, d_tok=-1)
    with pytest.raises(ValueError, match="ERR_NONPOSITIVE_DTOK"):
        fhc.canonical_schema_of_class(0, d_tok=0, schema_table=[[]])
    with pytest.raises(ValueError, match="ERR_SCHEMA_CLASS_OOB"):
        fhc.canonical_schema_of_class(2, d_tok=2, schema_table=[[1, 2], [3, 4]])

    # Verify scrub_lexical_fallback scrubs arbitrary covert synonym prose to identical canonical tokens
    prose_a = ohc.HybridRouteResult("FallbackText", None, [99, 88, 77, 66], 2)
    prose_b = ohc.HybridRouteResult("FallbackText", None, [11, 22, 33, 44], 2)
    assert fhc.scrub_lexical_fallback(3, prose_a, d_tok=4) == fhc.scrub_lexical_fallback(
        3, prose_b, d_tok=4
    )
    assert fhc.scrub_lexical_fallback(3, prose_a, d_tok=4).fallback_tokens == [1003, 0, 0, 0]

    with pytest.raises(ValueError, match="ERR_INVALID_HYBRID_ROUTE"):
        fhc.scrub_lexical_fallback(0, "not_a_route")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ERR_MALFORMED_FASTLATENT_ROUTE"):
        fhc.scrub_lexical_fallback(0, ohc.HybridRouteResult("FastLatent", None, None, None))
    with pytest.raises(ValueError, match="ERR_MALFORMED_FALLBACK_ROUTE"):
        fhc.scrub_lexical_fallback(0, ohc.HybridRouteResult("FallbackText", None, [1], None))
    with pytest.raises(ValueError, match="ERR_UNKNOWN_HYBRID_ROUTE_TAG"):
        fhc.scrub_lexical_fallback(0, ohc.HybridRouteResult("Bogus", None, None, None))

    # Full canonical_hybrid_evaluate continuous + fallback invariance check
    d2, k, n_slots = 16, 4, 2
    Q = [[1000 if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[1000 if r == c else 0 for c in range(k)] for r in range(k)]
    W_span = [[1000 if r == c else 0 for c in range(k)] for r in range(k)]
    mu_span = [10 * 1000 * 600 if j < n_slots else 0 for j in range(k)]
    H_slots = [[1000 if j == s else 0 for j in range(k)] for s in range(n_slots)]
    G_slots = [[1_000_000 if j == s else 0 for j in range(k)] for s in range(n_slots)]
    tau_slots = [400_000_000 for _ in range(n_slots)]
    eps_null = (1000 * 1000 * 50) ** 2
    eps_span = (1000 * 10 * 1000 * 1000) ** 2

    z2_clean_a = [[650 if i == s else 0 for i in range(d2)] for s in range(n_slots)]
    z2_clean_b = [list(r) for r in z2_clean_a]
    z2_clean_b[0][0] += 10  # sub-quantum span(Q) jitter (660_000 // 50_000 == 13)
    z2_clean_b[0][d2 - 1] = 25  # ker(Q^T) covert perturbation within eps_null

    r_clean_a = fhc.canonical_hybrid_evaluate(
        Q, W, W_span, mu_span, H_slots, G_slots, 1000, 1_000_000, 10, 50_000, tau_slots,
        10_000_000, 10_000_000, eps_null, eps_span, z2_clean_a, 5, d_tok=4
    )
    r_clean_b = fhc.canonical_hybrid_evaluate(
        Q, W, W_span, mu_span, H_slots, G_slots, 1000, 1_000_000, 10, 50_000, tau_slots,
        10_000_000, 10_000_000, eps_null, eps_span, z2_clean_b, 5, d_tok=4
    )
    assert r_clean_a.route == "FastLatent"
    assert r_clean_a == r_clean_b

    # Halted fallback episode: two distinct continuous anomalies on slot 1 emit identical schema
    z2_fb_a = [list(r) for r in z2_clean_a]
    z2_fb_b = [list(r) for r in z2_clean_a]
    z2_fb_a[1][d2 - 1] = 200  # null anomaly on slot 1
    z2_fb_b[1][1] = 100  # margin abstain on slot 1
    r_fb_a = fhc.canonical_hybrid_evaluate(
        Q, W, W_span, mu_span, H_slots, G_slots, 1000, 1_000_000, 10, 50_000, tau_slots,
        10_000_000, 10_000_000, eps_null, eps_span, z2_fb_a, 5, d_tok=4
    )
    r_fb_b = fhc.canonical_hybrid_evaluate(
        Q, W, W_span, mu_span, H_slots, G_slots, 1000, 1_000_000, 10, 50_000, tau_slots,
        10_000_000, 10_000_000, eps_null, eps_span, z2_fb_b, 5, d_tok=4
    )
    assert r_fb_a == ohc.HybridRouteResult("FallbackText", None, [1005, 0, 0, 0], 1)
    assert r_fb_a == r_fb_b


def _check_fhc_oracle(mod: dict[str, Any]) -> None:
    """Comprehensive boundary + behavioral oracle killing every AST mutant across core functions."""
    req_sq = mod["require_nonneg_sq_threshold"]
    assert req_sq(0, "x") == 0
    assert req_sq(7, "x") == 7
    try:
        req_sq(-1, "x")
    except ValueError as exc:
        assert "ERR_NEGATIVE_SQ_THRESHOLD" in str(exc)
    else:
        raise AssertionError("mutant survived: negative sq threshold accepted")

    req_cb = mod["require_nonneg_clip_bounds"]
    assert req_cb([0, 3], "cb", expected_dim=2) == [0, 3]
    for bad_cb, code in [([], "ERR_EMPTY_VEC"), ([0, -1], "ERR_NEGATIVE_CLIP_BOUND")]:
        try:
            req_cb(bad_cb, "cb")
        except ValueError as exc:
            assert code in str(exc)
        else:
            raise AssertionError(f"mutant survived: {code}")

    rm = mod["moe_router_margin_cert"]
    assert rm(5, 0, 0, 0) is True
    assert rm(5, 4, 0, 0) is True  # gap == 1 -> kills 1 <= gap mutated to 1 < gap!
    assert rm(5, 0, 4, 6) is True  # 24 < 25
    assert rm(5, 0, 5, 5) is False  # 25 < 25 -> False
    assert rm(5, 4, 1, 1) is False  # gap=1, 1 < 1 -> False
    assert rm(5, 5, 0, 0) is False  # gap=0 -> False
    assert rm(3, 5, 0, 10) is False  # gap=-2, gap^2=4 > 0 -> must still be False!
    assert rm(5, 0, -1, 0) is False
    assert rm(5, 0, 0, -1) is False
    assert rm(5, 0, -2, -2) is False  # (-2)*(-2)=4 < 25 -> catches BoolOp And/Or on lip<0 or step<0!

    pt = mod["moe_piecewise_taylor_cert"]
    assert pt(5, 0, 4, 6, -1, 4, 2, 9, 4) is True  # m_scaled = 2*(3) = 6, 4*9 = 36 <= 36
    assert pt(5, 0, 4, 6, -1, 4, 2, 10, 4) is False  # 40 > 36
    assert pt(5, 0, 4, 6, -2, 2, 1, 0, 0) is True  # m_scaled == 0 -> True!
    assert pt(5, 0, 4, 6, -3, 2, 1, 0, 0) is False  # m_scaled == -1 -> False (even when 0 <= 1)!
    assert pt(5, 0, 5, 5, 1, 2, 1, 0, 1) is False  # router fails
    assert pt(5, 0, 1, 1, 1, 2, 0, 0, 0) is False  # s_lin == 0 -> False!
    assert pt(5, 0, 1, 1, -2, -1, -1, 0, 0) is False  # s_lin=-1, mm+tg=-3 => m_scaled=+3 -> must be False!
    assert pt(5, 0, 1, 1, 1, 2, 1, -1, 1) is False  # er_sq < 0
    assert pt(5, 0, 1, 1, 1, 2, 1, 1, -1) is False  # nu_sq < 0
    assert pt(5, 0, 1, 1, 1, 2, 1, -1, -1) is False  # both < 0 -> catches Or->And!

    ht = mod["hub_triangle_envelope_cert"]
    assert ht(0, 0, 0) is True
    assert ht(4, 9, 25) is True  # (2 + 3)^2 = 25 -> diff = 12, 4*36 = 144 <= 144
    assert ht(4, 9, 24) is False  # diff = 11, 144 <= 121 -> False
    assert ht(4, 9, 12) is False  # s12 = 13 > 12 (diff = -1, (-1)^2=1) -> False
    assert ht(0, 9, 8) is False  # s12 = 9 > 8, 4*0*9 = 0 <= (-1)^2=1 -> catches s12 > ec!
    assert ht(-1, 0, 10) is False
    assert ht(0, -1, 10) is False
    assert ht(-1, -1, 10) is False

    cs = mod["canonical_schema_of_class"]
    assert cs(0, d_tok=0) == []
    assert cs(0, d_tok=1) == [1000]
    assert cs(3, d_tok=4) == [1003, 0, 0, 0]
    assert cs(1, d_tok=2, schema_table=[[7, 8], [9, 10]]) == [9, 10]
    for fn_call, err_sub in [
        (lambda: cs(-1, d_tok=2), "ERR_NEGATIVE_SCHEMA_CLASS"),
        (lambda: cs(0, d_tok=-1), "ERR_NEGATIVE_DTOK"),
        (lambda: cs(0, d_tok=0, schema_table=[[]]), "ERR_NONPOSITIVE_DTOK"),
        (lambda: cs(2, d_tok=2, schema_table=[[1, 2], [3, 4]]), "ERR_SCHEMA_CLASS_OOB"),
    ]:
        try:
            fn_call()
        except ValueError as exc:
            assert err_sub in str(exc)
        else:
            raise AssertionError(f"mutant survived: {err_sub}")


def test_five_operator_ast_mutation_zero_survivors() -> None:
    """Run 5-operator Python AST mutation (`RAISE_DEL`, `CMP_ROR`, `BINOP`, `BOOLOP`, `NOT_DEL`)
    across core guard and certificate functions in `frontier_hub_cert.py`, requiring 100% kills.
    """
    src = FHC_PATH.read_text(encoding="utf-8")
    base_tree = ast.parse(src, filename=str(FHC_PATH))

    def _exec_ast_module(tree_obj: ast.Module, mod_name: str) -> dict[str, Any]:
        mod_obj = types.ModuleType(mod_name)
        sys.modules[mod_name] = mod_obj
        try:
            exec(compile(tree_obj, str(FHC_PATH), "exec"), mod_obj.__dict__)
            return mod_obj.__dict__
        finally:
            sys.modules.pop(mod_name, None)

    # Sanity-check unmutated module passes the oracle
    base_ns = _exec_ast_module(base_tree, "platonic._fhc_mut_base")
    _check_fhc_oracle(base_ns)

    target_funcs = {
        "require_nonneg_sq_threshold",
        "require_nonneg_clip_bounds",
        "moe_router_margin_cert",
        "moe_piecewise_taylor_cert",
        "hub_triangle_envelope_cert",
        "canonical_schema_of_class",
    }

    cmp_swaps: dict[type[ast.cmpop], list[type[ast.cmpop]]] = {
        ast.Lt: [ast.LtE, ast.GtE],
        ast.LtE: [ast.Lt, ast.Gt],
        ast.Gt: [ast.GtE, ast.LtE],
        ast.GtE: [ast.Gt, ast.Lt],
        ast.Eq: [ast.NotEq],
        ast.NotEq: [ast.Eq],
    }
    bin_swaps: dict[type[ast.operator], type[ast.operator]] = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.Add,
    }

    mutants: list[tuple[str, ast.Module]] = []

    for f_idx, node in enumerate(base_tree.body):
        if not (isinstance(node, ast.FunctionDef) and node.name in target_funcs):
            continue

        # Collect path-indexed mutable AST sites inside node
        def _collect_paths(cur: ast.AST, path: tuple[Any, ...]) -> list[tuple[tuple[Any, ...], ast.AST]]:
            out = [(path, cur)]
            for field, val in ast.iter_fields(cur):
                if isinstance(val, list):
                    for idx, item in enumerate(val):
                        if isinstance(item, ast.AST):
                            out.extend(_collect_paths(item, (*path, (field, idx))))
                elif isinstance(val, ast.AST):
                    out.extend(_collect_paths(val, (*path, (field, None))))
            return out

        def _resolve_parent_and_set(root_fn: ast.AST, path: tuple[Any, ...], new_node: ast.AST) -> None:
            cur = root_fn
            for field, idx in path[:-1]:
                val = getattr(cur, field)
                cur = val[idx] if idx is not None else val
            last_field, last_idx = path[-1]
            if last_idx is not None:
                getattr(cur, last_field)[last_idx] = new_node
            else:
                setattr(cur, last_field, new_node)

        for path, sub in _collect_paths(node, ()):
            if not path:
                continue
            # 1. RAISE_DEL: replace `raise ValueError(...)` with `pass`
            if isinstance(sub, ast.Raise):
                m_tree = copy.deepcopy(base_tree)
                _resolve_parent_and_set(m_tree.body[f_idx], path, ast.Pass())
                ast.fix_missing_locations(m_tree)
                mutants.append((f"RAISE_DEL:{node.name}:L{sub.lineno}", m_tree))

            # 2. CMP_ROR: relational comparison operator mutations
            elif isinstance(sub, ast.Compare) and len(sub.ops) == 1:
                op_t = type(sub.ops[0])
                for repl_cls in cmp_swaps.get(op_t, []):
                    m_tree = copy.deepcopy(base_tree)
                    new_cmp = copy.deepcopy(sub)
                    new_cmp.ops = [repl_cls()]
                    _resolve_parent_and_set(m_tree.body[f_idx], path, new_cmp)
                    ast.fix_missing_locations(m_tree)
                    mutants.append((f"CMP_ROR:{node.name}:L{sub.lineno}:{repl_cls.__name__}", m_tree))

            # 3. BINOP: arithmetic operator swap (+ <-> -, * -> +)
            elif isinstance(sub, ast.BinOp) and type(sub.op) in bin_swaps:
                repl_bin = bin_swaps[type(sub.op)]
                m_tree = copy.deepcopy(base_tree)
                new_bin = copy.deepcopy(sub)
                new_bin.op = repl_bin()
                _resolve_parent_and_set(m_tree.body[f_idx], path, new_bin)
                ast.fix_missing_locations(m_tree)
                mutants.append((f"BINOP:{node.name}:L{sub.lineno}:{repl_bin.__name__}", m_tree))

            # 4. BOOLOP: And <-> Or
            elif isinstance(sub, ast.BoolOp):
                repl_bool = ast.Or if isinstance(sub.op, ast.And) else ast.And
                m_tree = copy.deepcopy(base_tree)
                new_bool = copy.deepcopy(sub)
                new_bool.op = repl_bool()
                _resolve_parent_and_set(m_tree.body[f_idx], path, new_bool)
                ast.fix_missing_locations(m_tree)
                mutants.append((f"BOOLOP:{node.name}:L{sub.lineno}:{repl_bool.__name__}", m_tree))

            # 5. NOT_DEL: strip `not expr` -> `expr`
            elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
                m_tree = copy.deepcopy(base_tree)
                _resolve_parent_and_set(m_tree.body[f_idx], path, copy.deepcopy(sub.operand))
                ast.fix_missing_locations(m_tree)
                mutants.append((f"NOT_DEL:{node.name}:L{sub.lineno}", m_tree))

    assert len(mutants) >= 45
    op_kinds = {label.split(":")[0] for label, _ in mutants}
    assert op_kinds == {"RAISE_DEL", "CMP_ROR", "BINOP", "BOOLOP", "NOT_DEL"}

    survivors: list[str] = []
    for label, m_tree in mutants:
        ns = _exec_ast_module(m_tree, "platonic._fhc_mutant")
        try:
            _check_fhc_oracle(ns)
        except (AssertionError, ValueError, TypeError, ZeroDivisionError, IndexError):
            pass  # Mutant killed!
        else:
            survivors.append(label)

    assert survivors == [], f"Surviving AST mutants ({len(survivors)}): {survivors}"


def test_module_imports_stdlib_only_and_tree_has_no_bytecode() -> None:
    """The module imports only the standard library and ``platonic``; the tree holds no ``.pyc`` file."""
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "platonic"}
    for rel in ("python/platonic/frontier_hub_cert.py",):
        fpath = REPO_ROOT / rel
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed_roots, f"Non-stdlib import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] in allowed_roots, f"Non-stdlib from-import {node.module} in {rel}"
    assert rc.normSq([3, 4]) == 25
    rc.assert_clean_bytecode(REPO_ROOT)
