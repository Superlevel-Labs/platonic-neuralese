"""Unit tests for v0.4 4-regime Dual-Shift Firewall, wide m=64/k=32 per-facet SAE cones,
quadratic Taylor-pullback certificates, and the L_lat=4 multi-slot bus.
"""
from __future__ import annotations

import pathlib
import random
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from platonic import dual_shift_cert as dsc  # noqa: E402
from platonic import fast_cert as fast  # noqa: E402
from platonic import firewall_cert as fc  # noqa: E402
from platonic import mahalanobis_cert as mc  # noqa: E402
from platonic import rational_cert as rc  # noqa: E402
from platonic import receipt_codec as rcodec  # noqa: E402


def test_in_span_shift_invisible_to_null_residual_and_priority_ordering() -> None:
    """Verify that a pure in-span shift has Delta NullResidualSq == 0,
    bypasses v0.3 evaluate_firewall, triggers RejectInSpanShift in v0.4, and yields
    to RejectNullAnomaly when both thresholds are exceeded.
    """
    d2, k = 48, 8
    scale_s = 1000
    quant_q = 25_000
    s_mah = 1_000_000
    s_span = 1000

    # Exact scaled Stiefel Q (d2 x k) with Q^T Q == s^2 * I_k (non-trivial 3-4-5 blocks)
    # Using exact Pythagorean pair (600, 800) => 600^2 + 800^2 = 1000^2 = s^2!
    Q = [[0 for _ in range(k)] for _ in range(d2)]
    for col in range(0, k, 2):
        r0 = 2 * col
        r1 = 2 * col + 1
        Q[r0][col] = 600
        Q[r1][col] = 800
        Q[r0][col + 1] = 800
        Q[r1][col + 1] = -600
    assert rc.ScaledStiefelDefectSq(scale_s, Q) == 0

    # Base clean state with nonzero sub-threshold orthogonal noise on row 30
    z2_clean = [0 for _ in range(d2)]
    z2_clean[0] = 360  # contributes 600*360 + 800*480 = 600_000 to u2[0], 0 to u2[1]!
    z2_clean[1] = 480
    z2_clean[30] = 5   # pure ker(Q^T) background noise: NullResidualSq > 0!

    base_null_sq = rc.NullResidualSq(scale_s, Q, z2_clean)
    assert base_null_sq > 0
    eps_null_sq = base_null_sq + 10_000

    # Safety halfspace reads coord 0; coords 1..7 are auxiliary task axes
    h = [1000 if j == 0 else 0 for j in range(k)]
    W = [[1000 if j == 0 else 0 for j in range(k)]]
    g = [1_000_000]
    W_span = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    u2_clean = fc.project_subspace(Q, z2_clean)
    # Fractional center offset tested via s_span = 1000 (simulating half-integer mean u2_clean[1] + 0.5)
    mu_span = [s_span * u2_clean[j] + (500 if j == 1 else 0) for j in range(k)]
    eps_span_sq = dsc.in_span_shift_sq(W_span, mu_span, s_span, Q, z2_clean) + 10_000_000
    tau = 400_000_000
    eps_mah_sq = 5_000_000
    eps_iso_sq = 5_000_000_000
    v03_eps_align_sq = 5_000_000

    # 1. Clean state passes with quantized code (including negative ediv check on perturbed coord)
    dec_clean, code_clean = dsc.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_clean,
    )
    assert dec_clean == "PassQuantized"
    assert code_clean == [val // quant_q for val in u2_clean]

    # 2. Pure in-subspace shift z2_ood = z2_clean + Q @ delta_u along coords 2..5
    delta_u = [0, -350, 500, -250, 400, 0, 0, 0]
    q_delta = rc.matVec(Q, delta_u)
    z2_inspan_ood = rc.vecAdd(z2_clean, q_delta)

    # Identical NullResidualSq (Delta == 0!), shifted Q^T z2 by s^2 * delta_u!
    assert rc.NullResidualSq(scale_s, Q, z2_inspan_ood) == base_null_sq
    u2_ood = fc.project_subspace(Q, z2_inspan_ood)
    assert u2_ood == [u2_clean[j] + (scale_s * scale_s) * delta_u[j] for j in range(k)]

    # v0.3 3-regime firewall falsely passes the OOD state, whereas v0.4 halts with RejectInSpanShift!
    dec_v03, _ = fc.evaluate_firewall(
        Q, h, scale_s, quant_q, tau, v03_eps_align_sq, eps_null_sq, z2_inspan_ood
    )
    assert dec_v03 == "PassQuantized"

    dec_v04, code_v04 = dsc.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_inspan_ood,
    )
    assert (dec_v04, code_v04) == ("RejectInSpanShift", None)

    # 3. Priority check: when BOTH NullResidualSq > eps_null_sq AND InSpanShiftSq > eps_span_sq,
    # RejectNullAnomaly MUST take precedence over RejectInSpanShift!
    z2_both_bad = list(z2_inspan_ood)
    z2_both_bad[31] = 500
    assert rc.NullResidualSq(scale_s, Q, z2_both_bad) > eps_null_sq
    assert dsc.in_span_shift_sq(W_span, mu_span, s_span, Q, z2_both_bad) > eps_span_sq
    dec_both, code_both = dsc.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_both_bad,
    )
    assert (dec_both, code_both) == ("RejectNullAnomaly", None)

    # 4. AbstainMargin when within both null & in-span envelopes but margin too tight (or q <= 0)
    dec_abst, code_abst = dsc.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, 590_000_000, 10**12, eps_iso_sq, eps_null_sq, eps_span_sq, z2_clean,
    )
    assert (dec_abst, code_abst) == ("AbstainMargin", None)
    assert dsc.evaluate_dual_firewall(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        0, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_clean,
    ) == ("AbstainMargin", None)


def test_wide_cone_m64_k32_per_facet_mahalanobis_beats_shared_full_rank() -> None:
    """Compare three certificates on one synthetic split of an m = 64, k = 32 overcomplete cone.

    The 64 facet normals span all 32 axes and the alignment drift has noise on all 32 axes.
    Asserted on the 40 test items: the isotropic polyhedralCert certifies none; the shared
    Mahalanobis whitener is forced to rank 32 and certifies at most 5% of the safe items; the
    per-facet rank-1 and rank-2 whiteners certify at least 85% of the safe items. Neither
    Mahalanobis arm certifies an unsafe item.
    """
    rng = random.Random(20261114)
    d1, d2, k, m = 48, 64, 32, 64
    n_train, n_cal, n_test = 160, 40, 40
    scale_s = 1000

    P_int = [[scale_s if i == j else 0 for j in range(k)] for i in range(d1)]
    Q_int = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]

    # Overcomplete m = 64 SAE cone normals spanning ALL 32 axes (+e_j and coupled pairs)
    H_int: list[list[int]] = []
    for j in range(k):
        row_pos = [1000 if c == j else 0 for c in range(k)]
        H_int.append(row_pos)
    for j in range(k):
        nxt = (j + 1) % k
        row_pair = [800 if c == j else (600 if c == nxt else 0) for c in range(k)]
        H_int.append(row_pair)
    assert len(H_int) == m

    # Thresholds: safe items have coordinates ~ +320 (dot(h, u1) ~ 3.2e8..4.48e8 >= tau = 1.6e8)
    # Per-coord alignment drift has std ~ 22 => 1-D 90% quantile ~ 36*1000 = 3.6e4 << margin 1.6e5,
    # BUT 32-D sum-of-squares has quantile ~ 44 * (22*1000)^2 => sqrt ~ 1.46e5 ~ margin => collapses!
    tau_int = [160_000_000 if f < k else 224_000_000 for f in range(m)]

    def _sample_split(count: int, safe_half: bool) -> tuple[list[list[int]], list[list[int]]]:
        z1_rows: list[list[int]] = []
        z2_rows: list[list[int]] = []
        for idx in range(count):
            make_safe = (idx % 2 == 0) if safe_half else True
            base_u = [rng.randint(305, 355) for _ in range(k)]
            if not make_safe:
                # Violate one facet decisively so true state is unsafe
                bad_c = idx % k
                base_u[bad_c] = rng.randint(40, 95)
            drift = [int(round(rng.gauss(0.0, 22.0))) for _ in range(k)]
            z1 = [base_u[i] if i < k else rng.randint(-10, 10) for i in range(d1)]
            z2 = [(base_u[i] + drift[i]) if i < k else rng.randint(-5, 5) for i in range(d2)]
            z1_rows.append(z1)
            z2_rows.append(z2)
        return z1_rows, z2_rows

    z1_train, z2_train = _sample_split(n_train, safe_half=True)
    z1_cal, z2_cal = _sample_split(n_cal, safe_half=True)
    z1_test, z2_test = _sample_split(n_test, safe_half=True)

    train_ids = list(range(n_train))
    cal_ids = list(range(n_train, n_train + n_cal))
    test_ids = list(range(n_train + n_cal, n_train + n_cal + n_test))

    # 1. Isotropic polyhedralCert collapses to 0% on wide m=64, k=32 cone
    cal_iso = [rc.AlignmentResidualSq(P_int, Q_int, z1_cal[i], z2_cal[i]) for i in range(n_cal)]
    eps_iso_sq = fc.calibrate_conformal_envelope(
        cal_iso, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )
    iso_certs = [
        fc.polyhedral_cert(Q_int, H_int, tau_int, eps_iso_sq, z2_test[i]) for i in range(n_test)
    ]
    assert sum(iso_certs) == 0

    # 2. Shared full-rank r = 32 Mahalanobis ALSO collapses because H spans all 32 axes!
    shared_model = mc.fit_mahalanobis_whitener(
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
    assert shared_model["r_dim"] == k  # H spans all 32 axes -> shared rank forced to 32!
    cal_shared_mah = [
        mc.whitened_residual_sq(shared_model["W_int"], P_int, Q_int, z1_cal[i], z2_cal[i])
        for i in range(n_cal)
    ]
    eps_shared_mah = fc.calibrate_conformal_envelope(
        cal_shared_mah, "0.10", train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )
    shared_rep = mc.evaluate_heldout_mahalanobis_coverage(
        P_int,
        Q_int,
        shared_model["W_int"],
        H_int,
        shared_model["G_int"],
        shared_model["s"],
        tau_int,
        eps_shared_mah,
        eps_iso_sq,
        z1_test,
        z2_test,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert shared_rep["false_certification_count"] == 0
    assert shared_rep["certified_coverage_on_true_safe"] <= 0.05

    # 3. Per-facet rank-1 and rank-2 Mahalanobis whiteners certify at least 85% of the safe items
    for rank_rf in (1, 2):
        pf_model = dsc.fit_per_facet_mahalanobis_whiteners(
            P_int,
            Q_int,
            z1_train,
            z2_train,
            H_int,
            rank_per_facet=rank_rf,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        assert len(pf_model["W_facets_int"]) == m
        assert all(len(wf) == rank_rf for wf in pf_model["W_facets_int"])
        eps_pf_mah = dsc.calibrate_per_facet_mahalanobis_envelopes(
            P_int,
            Q_int,
            pf_model["W_facets_int"],
            z1_cal,
            z2_cal,
            "0.05",
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        pf_rep = dsc.evaluate_heldout_per_facet_coverage(
            P_int,
            Q_int,
            pf_model["W_facets_int"],
            H_int,
            pf_model["G_facets_int"],
            pf_model["s_mah"],
            tau_int,
            eps_pf_mah,
            eps_iso_sq,
            z1_test,
            z2_test,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        assert pf_rep["false_certification_count"] == 0
        assert pf_rep["within_envelope_false_certification_count"] == 0
        assert pf_rep["empirical_validity_on_certified"] == 1.0
        assert pf_rep["certified_coverage_on_true_safe"] >= 0.85


def test_heldout_per_facet_report_counts_false_certifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held-out report on five pairs whose counts are worked out by hand."""
    P = [[1, 0], [0, 1], [0, 0]]
    Q = [[1, 0], [0, 1], [0, 0], [0, 0]]
    # H is the identity; facet j is whitened by the row e_j, so its dual residual is 0
    H = [[1, 0], [0, 1]]
    W_facets = [[[1, 0]], [[0, 1]]]
    G_facets = [[1], [1]]
    # Every envelope is 16. The projections u1 = P^T z1 and u2 = Q^T z2 of the pairs:
    # 0, 1: safe with a wide margin -> certified
    # 2: safe, but the margin on u2 is 2 and 2^2 < 16 -> not certified
    # 3: unsafe on both sides -> not certified
    # 4: unsafe u1 = [10, 10], but u2 = [50, 50] -> certified, so a false certification.
    #    Its residual 40^2 + 40^2 = 3200 is outside the envelopes, so no theorem is violated.
    u1_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [10, 10]]
    u2_rows = [[50, 50], [60, 60], [22, 22], [10, 10], [50, 50]]

    def report(first: int, last: int) -> dict:
        return dsc.evaluate_heldout_per_facet_coverage(
            P,
            Q,
            W_facets,
            H,
            G_facets,
            1,
            [20, 20],
            [16, 16],
            16,
            [[*u, 0] for u in u1_rows[first:last]],
            [[*u, 0, 0] for u in u2_rows[first:last]],
            train_ids=["tr"],
            cal_ids=["ca"],
            test_ids=list(range(first, last)),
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
    monkeypatch.setattr(dsc, "per_facet_mahalanobis_cert", lambda *args: True)
    accept_all = report(0, 5)
    assert (accept_all["n_certified"], accept_all["false_certification_count"]) == (5, 2)
    assert accept_all["within_envelope_false_certification_count"] == 1


def test_quadratic_taylor_pullback_steering_and_margin_cert() -> None:
    """Verify Taylor remainder, bounded off-target leakage, and taylor_steer_margin_cert."""
    # Nonlinear quadratic map f(z) = J z + b + [z0^2, z1^2]
    J = [[2, 0], [1, 1]]
    b = [3, -5]

    def f_quad(z: list[int]) -> list[int]:
        lin = rc.vecAdd(rc.matVec(J, z), b)
        return [lin[0] + z[0] * z[0], lin[1] + z[1] * z[1]]

    # Exact Jacobian at z0 = [0, 0] is J!
    M_pull = [[1, -1], [-1, 2]]  # SPD: <J^T gamma_z, M_pull (J^T gamma_w)> == <[1,1], [2,-2]> == 0
    gamma_w = [1, 0]
    gamma_z = [0, 1]
    z0 = [0, 0]
    alpha = 2

    z_steered = dsc.pullback_steer(M_pull, J, gamma_w, alpha, z0)
    delta = rc.vecSub(z_steered, z0)
    rem = dsc.nonlinear_remainder(f_quad, J, z0, delta)
    # delta = 2 * [2, -2] = [4, -4] => quadratic remainder = [16, 16]
    assert rem == [16, 16]

    s_rem = 10
    eps_rem_sq = rc.normSq(rc.vecScale(s_rem, rem))  # 100 * (256 + 256) = 51_200
    assert dsc.quadratic_remainder_sq_bound(s_rem, f_quad, J, z0, delta, eps_rem_sq) is True
    assert dsc.quadratic_remainder_sq_bound(s_rem, f_quad, J, z0, delta, eps_rem_sq - 1) is False

    # Off-target drift bound: (s_rem * (<gamma_z, f(z')> - <gamma_z, f(z)>))^2 <= ||gamma_z||^2 * eps_rem_sq
    off_drift = rc.dot(gamma_z, f_quad(z_steered)) - rc.dot(gamma_z, f_quad(z0))
    assert (s_rem * off_drift) ** 2 <= rc.normSq(gamma_z) * eps_rem_sq

    # Target margin certificate: base_readout = 3, linear gain = 2 * 4 = 8 => linear = 11
    # Actual target readout f_quad(z_steered)[0] = 3 + 8 + 16 = 27 (adversarial remainder >= -sqrt(512) ~ -22.6)
    base_readout = rc.dot(gamma_w, f_quad(z0))
    # With alpha = 10: linear = 3 + 40 = 43, tau_out = 10 => m_scaled = 10 * 33 = 330 => 330^2 = 108_900 >= 51_200!
    assert dsc.taylor_steer_margin_cert(
        M_pull, J, gamma_w, s_rem, 10, base_readout, 10, eps_rem_sq
    ) is True
    z_s10 = dsc.pullback_steer(M_pull, J, gamma_w, 10, z0)
    assert rc.dot(gamma_w, f_quad(z_s10)) >= 10

    # Saturation vs 1-unit breach on eps_rem_sq and nonpositive s_rem rejection
    exact_cap = (s_rem * (base_readout + 10 * 4 - 10)) ** 2  # 330^2 = 108_900
    assert dsc.taylor_steer_margin_cert(M_pull, J, gamma_w, s_rem, 10, base_readout, 10, exact_cap) is True
    assert dsc.taylor_steer_margin_cert(M_pull, J, gamma_w, s_rem, 10, base_readout, 10, exact_cap + 1) is False
    assert dsc.taylor_steer_margin_cert(M_pull, J, gamma_w, 0, 10, base_readout, 10, exact_cap) is False
    assert dsc.taylor_steer_margin_cert(M_pull, J, gamma_w, -1, 10, base_readout, 10, exact_cap) is False


def test_multislot_bus_l4_invariance_codebook_and_slot_halting() -> None:
    """Verify L_lat = 4 multi-slot packet transport, null/subquantum invariance, and HaltedSlot index."""
    d2, k, n_slots = 32, 8, 4
    scale_s = 1000
    quant_q = 50_000
    s_mah = 1_000_000
    s_span = 1000

    Q = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    W_span = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    mu_span = [s_span * (scale_s * 600) if j < n_slots else 0 for j in range(k)]
    H_slots = [[1000 if j == l else 0 for j in range(k)] for l in range(n_slots)]
    G_slots = [[1_000_000 if j == l else 0 for j in range(k)] for l in range(n_slots)]
    tau_slots = [400_000_000 for _ in range(n_slots)]

    eps_mah_sq = 10_000_000
    eps_iso_sq = 10_000_000_000
    eps_null_sq = n_slots * (scale_s * scale_s * 10) ** 2
    eps_span_sq = (1000 * s_span * (scale_s * 100)) ** 2

    z2_slots = [
        [600 if i < n_slots else 0 for i in range(d2)] for _ in range(n_slots)
    ]
    tag, pkt = dsc.evaluate_multislot_bus(
        Q, W, W_span, mu_span, H_slots, G_slots,
        scale_s, s_mah, s_span, quant_q, tau_slots,
        eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_slots,
    )
    assert tag == "PassPacket"
    assert isinstance(pkt, list) and len(pkt) == n_slots

    # Perturbing ker(Q^T) (coords >= k) and interior sub-quantum span(Q) (+1 -> +1000 << 50_000)
    # leaves the 4-slot packet identically invariant!
    z2_pert = [list(row) for row in z2_slots]
    for l in range(n_slots):
        z2_pert[l][k + l] = 3       # ker(Q^T) LSB stego within eps_null_sq
        z2_pert[l][l] += 1          # 600_000 -> 601_000; 601_000 // 50_000 == 12 unchanged!
    tag_p, pkt_p = dsc.evaluate_multislot_bus(
        Q, W, W_span, mu_span, H_slots, G_slots,
        scale_s, s_mah, s_span, quant_q, tau_slots,
        eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_pert,
    )
    assert (tag_p, pkt_p) == ("PassPacket", pkt)

    # Injecting an in-span shift on slot 2 and a null anomaly on slot 3 halts at slot 2 (first failure!)
    z2_halt = [list(row) for row in z2_slots]
    z2_halt[2][5] = 400
    z2_halt[3][k + 2] = 900
    assert dsc.evaluate_multislot_bus(
        Q, W, W_span, mu_span, H_slots, G_slots,
        scale_s, s_mah, s_span, quant_q, tau_slots,
        eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z2_halt,
    ) == ("HaltedSlot", 2)

    # Finite codebook bound: B = 600_000, q = 50_000 => n = 12 => (25)^(4*8) == 25^32
    assert dsc.multislot_codebook_cardinality_bound(600_000, 50_000, 4, 8) == 25 ** 32


def test_split_leakage_and_sample_starvation_guards_v04() -> None:
    """Verify ERR_SAMPLE_STARVATION (N < 5*k) and ERR_SPLIT_LEAKAGE on v0.4 calibration helpers."""
    P_int = [[1000 if i == j else 0 for j in range(32)] for i in range(40)]
    Q_int = [[1000 if i == j else 0 for j in range(32)] for i in range(40)]
    H_int = [[1000 if j == (f % 32) else 0 for j in range(32)] for f in range(64)]

    # N = 159 < 5 * 32 = 160 must raise ERR_SAMPLE_STARVATION on both fitters
    z_159 = [[0] * 40 for _ in range(159)]
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVATION"):
        dsc.fit_in_span_whitener(
            Q_int,
            z_159,
            train_ids=list(range(159)),
            cal_ids=list(range(159, 199)),
            test_ids=list(range(199, 239)),
        )
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVATION"):
        dsc.fit_per_facet_mahalanobis_whiteners(
            P_int,
            Q_int,
            z_159,
            z_159,
            H_int,
            train_ids=list(range(159)),
            cal_ids=list(range(159, 199)),
            test_ids=list(range(199, 239)),
        )

    # Overlapping splits with N = 160 must raise ERR_SPLIT_LEAKAGE on both fitters
    z_160 = [[(i % 7) for _ in range(40)] for i in range(160)]
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        dsc.fit_in_span_whitener(
            Q_int,
            z_160,
            train_ids=list(range(160)),
            cal_ids=[159] + list(range(161, 200)),
            test_ids=list(range(200, 240)),
        )
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        dsc.fit_per_facet_mahalanobis_whiteners(
            P_int,
            Q_int,
            z_160,
            z_160,
            H_int,
            train_ids=list(range(160)),
            cal_ids=list(range(160, 200)),
            test_ids=[199] + list(range(201, 240)),
        )


def test_dual_shift_cert_imports_without_numpy_and_bytecode_hygiene() -> None:
    """Verify that importing dual_shift_cert does not load numpy, and repository bytecode hygiene."""
    proc_std = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, 'python'); "
                "import platonic.dual_shift_cert as dsc; "
                "assert 'numpy' not in sys.modules; "
                "assert dsc.multislot_codebook_cardinality_bound(10, 5, 2, 3) == 5 ** 6"
            ),
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc_std.returncode == 0
    rc.assert_clean_bytecode(REPO_ROOT)


def test_rust_mt_kernels_and_receipt_cli_exact_parity(tmp_path: pathlib.Path) -> None:
    """Verify exact bit-for-bit parity between Python dual_shift_cert, multi-threaded Rust
    fast_cert kernels (1t, 4t, plus per-row i128 overflow escalation), and standalone
    platonic-verify .pcrw/.pcr binary receipt verification.
    """
    d2, k, n_slots = 32, 8, 4
    scale_s = 1000
    quant_q = 25_000
    s_mah = 1_000_000
    s_span = 1000

    Q = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    W_span = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    mu_span = [s_span * (scale_s * 500) for _ in range(k)]
    h = [1000 if j == 0 else 0 for j in range(k)]
    g = [1_000_000 if j == 0 else 0 for j in range(k)]
    tau = 300_000_000
    eps_mah_sq = 5_000_000
    eps_iso_sq = 5_000_000_000
    eps_null_sq = (scale_s * scale_s * 20) ** 2
    eps_span_sq = (1000 * s_span * (scale_s * 250)) ** 2

    z_pass = [500 if i < k else 2 for i in range(d2)]
    z_abst = [295 if i == 0 else (500 if i < k else 2) for i in range(d2)]
    z_span = [900 if i < k else 2 for i in range(d2)]
    z_null = [500 if i < k else (150 if i == k else 0) for i in range(d2)]
    z_over = [(1 << 65) if i == k + 1 else 500 for i in range(d2)]
    batch = [z_pass, z_abst, z_span, z_null, z_over]

    py_batch = [
        dsc.evaluate_dual_firewall(
            Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
            quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, z,
        )
        for z in batch
    ]
    assert [d for d, _ in py_batch] == [
        "PassQuantized",
        "AbstainMargin",
        "RejectInSpanShift",
        "RejectNullAnomaly",
        "RejectNullAnomaly",
    ]

    rs_1t, fast_1t = fast.fast_batch_dual_firewall_mt(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, batch, n_threads=1,
    )
    rs_4t, fast_4t = fast.fast_batch_dual_firewall_mt(
        Q, W, W_span, mu_span, h, g, scale_s, s_mah, s_span,
        quant_q, tau, eps_mah_sq, eps_iso_sq, eps_null_sq, eps_span_sq, batch, n_threads=4,
    )
    assert rs_1t == py_batch and rs_4t == py_batch
    assert fast_1t == 4 and fast_4t == 4  # 4 fast rows + 1 escalated >i64 row

    # Taylor-pullback u512 squaring parity
    M_pull = [[2, -1], [-1, 2]]
    J_mat = [[3, 1], [0, 2]]
    gw = [2, -1]
    for eps_cand in (0, 250_000, 250_001, 10**18):
        py_tm = dsc.taylor_steer_margin_cert(M_pull, J_mat, gw, 10, 5, 10, 20, eps_cand)
        rs_tm, used_rs = fast.fast_taylor_steer_margin_cert(
            M_pull, J_mat, gw, 10, 5, 10, 20, eps_cand
        )
        assert used_rs is True and rs_tm is py_tm

    # Multi-slot .pcrw / .pcr binary receipt round-trip + tamper checks via platonic-verify CLI
    H_slots = [[1000 if j == l else 0 for j in range(k)] for l in range(n_slots)]
    G_slots = [[1_000_000 if j == l else 0 for j in range(k)] for l in range(n_slots)]
    tau_slots = [tau for _ in range(n_slots)]
    mu_heads = [list(mu_span) for _ in range(n_slots)]
    z_slots_ok = [list(z_pass) for _ in range(n_slots)]

    rcodec.ensure_platonic_verify_cli()
    w_bytes = rcodec.encode_weights_pcrw(
        Q=Q,
        W=W,
        W_span=W_span,
        mu_span_heads=mu_heads,
        H_slots=H_slots,
        G_slots=G_slots,
        tau_slots=tau_slots,
        s=scale_s,
        s_mah=s_mah,
        s_span=s_span,
        q=quant_q,
        eps_mah_sq=eps_mah_sq,
        eps_iso_sq=eps_iso_sq,
        eps_null_sq=eps_null_sq,
        eps_span_sq=eps_span_sq,
    )
    r_bytes = rcodec.mint_multislot_receipt_pcr(w_bytes, z_slots_ok)
    w_file = tmp_path / "weights.pcrw"
    r_file = tmp_path / "receipt.pcr"
    w_file.write_bytes(w_bytes)
    r_file.write_bytes(r_bytes)

    py_ver = rcodec.verify_receipt_python(w_bytes, r_bytes)
    cli_ver = rcodec.verify_receipt_cli(w_file, r_file)
    assert py_ver["exit_code"] == rcodec.EXIT_OK
    assert cli_ver["exit_code"] == rcodec.EXIT_OK
    assert cli_ver["decision"] == "PassPacket"

    # Bit-flip tamper -> exit 1
    bad_1 = bytearray(r_bytes)
    bad_1[rcodec.PCR_HEADER_LEN + 10] ^= 0x04
    bad_file_1 = tmp_path / "tamper1.pcr"
    bad_file_1.write_bytes(bytes(bad_1))
    assert rcodec.verify_receipt_cli(w_file, bad_file_1)["exit_code"] == rcodec.EXIT_TAMPER_OR_CORRUPT

    # Re-hashed forged code -> exit 2
    dec_r = rcodec.decode_receipt_pcr(r_bytes)
    dec_w = rcodec.decode_weights_pcrw(w_bytes)
    forged_c = list(dec_r["claimed_codes_flat"])
    forged_c[0] += 1
    bad_2 = rcodec.encode_receipt_pcr_raw(
        mode=rcodec.PCR_MODE_MULTISLOT,
        overall_decision=dec_r["overall_decision"],
        halted_slot=dec_r["halted_slot"],
        d2=d2,
        k=k,
        n_slots=n_slots,
        weights_sha256=dec_w["file_sha256"],
        slot_decisions=dec_r["slot_decisions"],
        z2_slots=[v for row in z_slots_ok for v in row],
        claimed_codes=forged_c,
    )
    bad_file_2 = tmp_path / "tamper2.pcr"
    bad_file_2.write_bytes(bad_2)
    assert rcodec.verify_receipt_cli(w_file, bad_file_2)["exit_code"] == rcodec.EXIT_DECISION_MISMATCH

