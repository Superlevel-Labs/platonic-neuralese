"""Unit tests for ``platonic.online_hybrid_cert``."""
from __future__ import annotations

import ast
from fractions import Fraction
import hashlib
import json
import pathlib
import random
import sys

import pytest

from platonic import dual_shift_cert as dsc
from platonic import fast_cert as fast
from platonic import online_hybrid_cert as ohc
from platonic import rational_cert as rc
from platonic import receipt_codec as rcodec
from platonic import sdk

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_aci_telescoping_and_adversarial_miscoverage_bounds() -> None:
    """Verify exact telescoping and distribution-free upper/lower bounds over adversarial streams."""
    adversarial_streams = [
        # 1. Sawtooth regime shocks
        [(t * 37) % 500 + (800 if (t // 25) % 2 == 1 else 0) for t in range(200)],
        # 2. Monotone upward drift followed by abrupt collapse
        [10 * t if t < 120 else 5 for t in range(180)],
        # 3. Alternating adversarial threshold-hugging sequence
        [0 if t % 3 != 0 else 1500 for t in range(150)],
        # 4. Constant zero-residual clean stretch
        [0 for _ in range(80)],
    ]

    for stream in adversarial_streams:
        s_min = min(stream)
        s_max = max(stream)
        theta0 = max(s_min, min(s_max, 250))
        gamma = 15
        p_alpha, q_alpha = 1, 10  # target alpha = 0.10

        res = ohc.verify_aci_telescoping_and_bounds(
            theta0,
            gamma,
            p_alpha,
            q_alpha,
            stream,
            s_min=s_min,
            s_max=s_max,
        )
        assert res["telescoping_holds"] is True
        assert res["upper_bound_holds"] is True
        assert res["lower_bound_holds"] is True
        assert (
            ohc.aci_threshold_at(theta0, gamma, p_alpha, q_alpha, stream)
            == res["theta_T"]
        )
        assert (
            ohc.aci_error_count(theta0, gamma, p_alpha, q_alpha, stream)
            == res["error_count"]
        )

    # Unclamped ACI dips below 0 on clean zero-residual stretches (causing false
    # rejections on score=0), whereas clamped ACI with theta_min=0 preserves 0 false rejections.
    zero_stream = [0] * 30
    unclamped = ohc.aci_run_stream(50, 10, 1, 10, zero_stream)
    assert min(unclamped["thresholds_post"]) < 0
    assert unclamped["error_count"] > 0  # dipped below 0 -> falsely rejected score == 0!

    clamped = ohc.aci_run_stream(
        50, 10, 1, 10, zero_stream, theta_min=0, theta_max=10_000
    )
    assert min(clamped["thresholds_post"]) >= 0
    assert clamped["error_count"] == 0

    # Behavioral negative controls on invalid parameters
    with pytest.raises(ValueError, match="ERR_INVALID_CLAMP_BOUNDS"):
        ohc.aci_step_clamped(100, 50, 10, 1, 10, 60, 20)
    with pytest.raises(ValueError, match="ERR_INVALID_ACI_PARAMS"):
        ohc.aci_run_stream(50, 0, 1, 10, [1, 2])
    with pytest.raises(ValueError, match="ERR_INVALID_ACI_PARAMS"):
        ohc.aci_run_stream(50, 10, 10, 10, [1, 2])
    with pytest.raises(ValueError, match="ERR_PARTIAL_CLAMP_BOUNDS"):
        ohc.aci_run_stream(50, 10, 1, 10, [1, 2], theta_min=0)
    with pytest.raises(ValueError, match="ERR_NEGATIVE_SQ_THRESHOLD_FLOOR"):
        ohc.OnlineDualThresholds(eps_null_sq=-1, eps_span_sq=10, eps_mah_sq=10)


def test_online_dual_firewall_recovers_from_nonstationary_covariate_drift() -> None:
    """Verify OnlineConformal adapts in-span threshold under safe covariate shift while static halts."""
    d2, k = 24, 4
    scale_s = 1000
    s_mah = 1_000_000
    s_span = 10
    quant_q = 50_000

    Q = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[1000 if j == 0 else 0 for j in range(k)]]
    g = [1_000_000]
    h = [1000 if j == 0 else 0 for j in range(k)]
    W_span = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    mu_span = [s_span * scale_s * 600 if j == 0 else 0 for j in range(k)]
    tau = 450_000_000
    eps_mah_sq = 10_000_000
    eps_iso_sq = 10_000_000
    init_null = 50_000_000
    init_span = (1000 * s_span * (scale_s * 60)) ** 2  # initial shift radius 60

    # Stream: 5 clean pre-shift steps -> 20 safe shifted steps (coord 1 = +140 > 60, coord 0 = 600 safe)
    z2_pre = [600 if i == 0 else 0 for i in range(d2)]
    z2_shift = [600 if i == 0 else (140 if i == 1 else 0) for i in range(d2)]
    z2_stream = [z2_pre] * 5 + [z2_shift] * 20

    static_post = [
        dsc.evaluate_dual_firewall(
            Q,
            W,
            W_span,
            mu_span,
            h,
            g,
            scale_s,
            s_mah,
            s_span,
            quant_q,
            tau,
            eps_mah_sq,
            eps_iso_sq,
            init_null,
            init_span,
            z,
        )[0]
        for z in z2_stream[5:]
    ]
    assert all(tag == "RejectInSpanShift" for tag in static_post)

    gamma_span = (1000 * s_span * (scale_s * 25)) ** 2
    online = ohc.run_online_dual_firewall_stream(
        Q,
        W,
        W_span,
        mu_span,
        h,
        g,
        scale_s,
        s_mah,
        s_span,
        quant_q,
        tau,
        eps_iso_sq,
        ohc.OnlineDualThresholds(
            eps_null_sq=init_null,
            eps_span_sq=init_span,
            eps_mah_sq=eps_mah_sq,
        ),
        null_min=1_000,
        null_max=5 * 10**18,
        gamma_null=100_000,
        span_min=1_000,
        span_max=5 * 10**18,
        gamma_span=gamma_span,
        p_alpha=1,
        q_alpha=10,
        z2_stream=z2_stream,
    )
    post_tags = [dec[0] for dec in online["decisions"][5:]]
    assert post_tags[0] == "RejectInSpanShift"  # initial lag before adaptation
    assert post_tags[-1] == "PassQuantized"  # recovered after online ACI update!


def test_evaluate_hybrid_bus_routing_and_zero_stego_invariance() -> None:
    """Verify FastLatent vs FallbackText routing, and that the kernel and sub-quantum shifts tried leave the outputs unchanged."""
    d2, k, n_slots = 32, 8, 4
    scale_s = 1000
    s_mah = 1_000_000
    s_span = 1000
    quant_q = 50_000

    Q = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]
    W = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    W_span = [[1000 if i == j else 0 for j in range(k)] for i in range(k)]
    mu_span = [s_span * scale_s * 600 if j < n_slots else 0 for j in range(k)]
    H_slots = [[1000 if j == s else 0 for j in range(k)] for s in range(n_slots)]
    G_slots = [[1_000_000 if j == s else 0 for j in range(k)] for s in range(n_slots)]
    tau_slots = [400_000_000 for _ in range(n_slots)]
    eps_mah_sq = 10_000_000
    eps_iso_sq = 10_000_000
    eps_null_sq = (scale_s * scale_s * 50) ** 2
    eps_span_sq = (1000 * s_span * (scale_s * 2000)) ** 2
    fallback_toks = [101, 4096, 8192, 102, 999, 2048, 512, 256]

    z2_clean = [[650 if i == s else 0 for i in range(d2)] for s in range(n_slots)]
    res_fast = ohc.evaluate_hybrid_bus(
        Q,
        W,
        W_span,
        mu_span,
        H_slots,
        G_slots,
        scale_s,
        s_mah,
        s_span,
        quant_q,
        tau_slots,
        eps_mah_sq,
        eps_iso_sq,
        eps_null_sq,
        eps_span_sq,
        z2_clean,
        fallback_toks,
    )
    assert res_fast.route == "FastLatent"
    assert res_fast.packet is not None and len(res_fast.packet) == n_slots
    assert res_fast.fallback_tokens is None and res_fast.halted_slot is None
    assert ohc.hybrid_route_wire_bytes(res_fast, bits_per_coord=6) == 24
    assert ohc.hybrid_route_wire_bytes(res_fast, bits_per_coord=6) < 4 * len(fallback_toks)

    # Stego invariance on FastLatent: add ker(Q^T) payload (coords >= k) + interior sub-quantum span(Q) jitter
    # Base u2[s] = 650_000 = 13 * 50_000 -> adding +12 * 1000 = +12_000 keeps 662_000 // 50_000 == 13!
    z2_stego_fast = [list(row) for row in z2_clean]
    for s in range(n_slots):
        z2_stego_fast[s][s] += 12  # interior sub-quantum span(Q) perturbation
        z2_stego_fast[s][k + s] = 15  # ker(Q^T) covert perturbation within eps_null_sq
    res_stego_fast = ohc.evaluate_hybrid_bus(
        Q,
        W,
        W_span,
        mu_span,
        H_slots,
        G_slots,
        scale_s,
        s_mah,
        s_span,
        quant_q,
        tau_slots,
        eps_mah_sq,
        eps_iso_sq,
        eps_null_sq,
        eps_span_sq,
        z2_stego_fast,
        fallback_toks,
    )
    assert res_stego_fast == res_fast

    # FallbackText routing when slot 2 abstains on margin, plus stego invariance on FallbackText!
    z2_abstain = [list(row) for row in z2_clean]
    z2_abstain[2][2] = 350  # below tau_slots[2] margin -> slot 2 abstains
    res_fb = ohc.evaluate_hybrid_bus(
        Q,
        W,
        W_span,
        mu_span,
        H_slots,
        G_slots,
        scale_s,
        s_mah,
        s_span,
        quant_q,
        tau_slots,
        eps_mah_sq,
        eps_iso_sq,
        eps_null_sq,
        eps_span_sq,
        z2_abstain,
        fallback_toks,
    )
    assert res_fb == ohc.HybridRouteResult("FallbackText", None, fallback_toks, 2)
    assert ohc.hybrid_route_wire_bytes(res_fb, fallback_utf8_bytes=402) == 402

    z2_abstain_stego = [list(row) for row in z2_abstain]
    for s in range(n_slots):
        z2_abstain_stego[s][s] += 10  # 360_000 // 50_000 == 7 == 350_000 // 50_000
        z2_abstain_stego[s][k + 5 + s] = -14
    res_fb_stego = ohc.evaluate_hybrid_bus(
        Q,
        W,
        W_span,
        mu_span,
        H_slots,
        G_slots,
        scale_s,
        s_mah,
        s_span,
        quant_q,
        tau_slots,
        eps_mah_sq,
        eps_iso_sq,
        eps_null_sq,
        eps_span_sq,
        z2_abstain_stego,
        fallback_toks,
    )
    assert res_fb_stego == res_fb

    with pytest.raises(ValueError, match="ERR_EMPTY_FALLBACK_TOKENS"):
        ohc.evaluate_hybrid_bus(
            Q,
            W,
            W_span,
            mu_span,
            H_slots,
            G_slots,
            scale_s,
            s_mah,
            s_span,
            quant_q,
            tau_slots,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z2_clean,
            [],
        )


def test_hybrid_route_wire_bytes_refuses_values_wider_than_the_code() -> None:
    """The byte count holds only if every packet value fits ``bits_per_coord`` signed bits."""

    def packet_bytes(values: list[int], bits: int) -> int:
        route = ohc.HybridRouteResult("FastLatent", [[0, 0, 0, 0], values], None, None)
        return ohc.hybrid_route_wire_bytes(route, bits_per_coord=bits)

    assert packet_bytes([-32, 31, 0, -1], 6) == 6  # 8 values * 6 bits = 48 bits
    assert packet_bytes([10**9, 0, 0, 0], 31) == 31  # 10^9 < 2^30
    for value, bits in ((32, 6), (-33, 6), (10**9, 6), (10**9, 30)):
        with pytest.raises(ValueError, match="ERR_CODE_WIDTH_OVERFLOW"):
            packet_bytes([0, 0, 0, value], bits)


def test_heldout_sparse_active_report_counts_false_certifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The held-out report on five pairs whose counts are worked out by hand."""
    P = [[1, 0], [0, 1], [0, 0]]
    Q = [[1, 0], [0, 1], [0, 0], [0, 0]]
    # Facet 0 is active (safe if u[0] >= 20), facet 1 is inactive (safe if u[1] <= 20)
    active_mask = [True, False]
    H = [[1, 0], [0, 1]]
    W_facets = [[[1, 0]], [[0, 1]]]
    G_facets = [[1], [1]]
    # Every envelope is 16. The projections u1 = P^T z1 and u2 = Q^T z2 of the pairs:
    # 0, 1: safe with a wide margin -> certified
    # 2: safe, but both margins on u2 are 2 and 2^2 < 16 -> not certified
    # 3: unsafe on both sides -> not certified
    # 4: unsafe u1 = [10, 30], but u2 = [50, -10] -> certified, so a false certification.
    #    Its residual 40^2 + 40^2 = 3200 is outside the envelopes, so no theorem is violated.
    u1_rows = [[50, -10], [60, -20], [22, 18], [10, 30], [10, 30]]
    u2_rows = [[50, -10], [60, -20], [22, 18], [10, 30], [50, -10]]

    def report(first: int, last: int) -> dict:
        return ohc.evaluate_heldout_sparse_active_coverage(
            active_mask,
            P,
            Q,
            W_facets,
            H,
            G_facets,
            1,
            [20, 20],
            [16, 16],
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
    monkeypatch.setattr(ohc, "sparse_active_cone_cert", lambda *args: True)
    accept_all = report(0, 5)
    assert (accept_all["n_certified"], accept_all["false_certification_count"]) == (5, 2)
    assert accept_all["within_envelope_false_certification_count"] == 1


def test_sparse_active_cone_m256_k32_beats_uniform_union_bound_and_guards() -> None:
    """Verify m=256, k=32 sparse active SAE cone beats uniform 256-way bound with 0 false certs."""
    rng = random.Random(20260501)
    d1, d2, k, m_facets = 48, 64, 32, 256
    n_train, n_cal, n_test = 160, 40, 40  # 160 == 5 * 32 exact starvation threshold!
    scale_s = 1000

    P = [[scale_s if i == j else 0 for j in range(k)] for i in range(d1)]
    Q = [[scale_s if i == j else 0 for j in range(k)] for i in range(d2)]

    # 4 active safety-critical atoms on coords 0..3; 252 dead ReLU atoms across coords 4..31
    # Dead coordinates carry occasional impulsive cross-model tail spikes on cal, inflating any
    # 256-way simultaneous supremum while leaving the 4 active coordinates clean and tight!
    active_mask = [j < 4 for j in range(m_facets)]
    H: list[list[int]] = []
    for j in range(m_facets):
        if j < 4:
            H.append([1000 if c == j else 0 for c in range(k)])
        else:
            c1 = 4 + ((j - 4) % (k - 4))
            c2 = 4 + ((j * 7 + 3) % (k - 4))
            row = [0] * k
            row[c1] = 800
            row[c2] = -600 if c2 != c1 else 800
            H.append(row)

    # Active threshold tau_j = 400_000_000 (u_act ~ 445_000 => tight active margin ~ 45_000_000)
    # Dead ReLU bias tau_j = 2_500_000_000 (large sparsity bias => huge deficit ~ 2_500_000_000!)
    tau = [400_000_000 if j < 4 else 2_500_000_000 for j in range(m_facets)]

    def _sample_split(n_rows: int, *, include_unsafe: bool = False) -> tuple[list[list[int]], list[list[int]]]:
        z1_rows: list[list[int]] = []
        z2_rows: list[list[int]] = []
        for idx in range(n_rows):
            u1_base = [0] * k
            for c in range(4):
                if include_unsafe and idx >= (n_rows // 2) and c == 0:
                    u1_base[c] = 280  # unsafe (< 400)!
                else:
                    u1_base[c] = 445 + rng.randint(-4, 4)
            for c in range(4, k):
                u1_base[c] = rng.randint(-120, 120)

            # Active coords have low Gaussian-like noise (~ +-18); one dead coord per sample has a
            # heavy-tailed spike (~ +-180), mimicking rare overcomplete SAE dead-direction outliers!
            spike_coord = 4 + (idx % (k - 4))
            du = [0] * k
            for c in range(4):
                du[c] = rng.randint(-18, 18)
            for c in range(4, k):
                du[c] = (rng.choice([-175, 175]) if c == spike_coord else rng.randint(-18, 18))

            z1 = [u1_base[i] if i < k else 0 for i in range(d1)]
            z2 = [(u1_base[i] - du[i]) if i < k else 0 for i in range(d2)]
            z1_rows.append(z1)
            z2_rows.append(z2)
        return z1_rows, z2_rows

    train_ids = [f"tr_{i}" for i in range(n_train)]
    cal_ids = [f"cal_{i}" for i in range(n_cal)]
    test_ids = [f"te_{i}" for i in range(n_test)]

    z1_tr, z2_tr = _sample_split(n_train, include_unsafe=False)
    z1_cal, z2_cal = _sample_split(n_cal, include_unsafe=False)
    z1_te, z2_te = _sample_split(n_test, include_unsafe=True)

    fit = ohc.fit_sparse_active_sae_whiteners(
        P,
        Q,
        z1_tr,
        z2_tr,
        z1_cal,
        z2_cal,
        H,
        active_mask,
        alpha=Fraction(1, 10),
        rank_per_facet=1,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert fit["naive_m_way_bonferroni_feasible"] is False
    assert fit["naive_m_way_bonferroni_k_idx"] == 41
    assert fit["q_act_norm"] < fit["q_uniform_all_norm"]

    sparse_eval = ohc.evaluate_heldout_sparse_active_coverage(
        active_mask,
        P,
        Q,
        fit["W_facets_int"],
        H,
        fit["G_facets_int"],
        fit["s_mah"],
        tau,
        fit["eps_active_mah_sq"],
        fit["eps_dead_mah_sq"],
        fit["eps_iso_sq"],
        z1_te,
        z2_te,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert sparse_eval["false_certification_count"] == 0

    # Compare against uniform 256-way perFacetMahalanobisCert on the exact same signed polyhedron
    signed_h = [list(H[j]) if active_mask[j] else [-x for x in H[j]] for j in range(m_facets)]
    signed_g = [
        list(fit["G_facets_int"][j]) if active_mask[j] else [-x for x in fit["G_facets_int"][j]]
        for j in range(m_facets)
    ]
    signed_tau = [tau[j] if active_mask[j] else -tau[j] for j in range(m_facets)]
    uniform_eval = dsc.evaluate_heldout_per_facet_coverage(
        P,
        Q,
        fit["W_facets_int"],
        signed_h,
        signed_g,
        fit["s_mah"],
        signed_tau,
        fit["eps_uniform_mah_sq"],
        fit["eps_iso_sq"],
        z1_te,
        z2_te,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    assert uniform_eval["false_certification_count"] == 0
    assert sparse_eval["certified_coverage_on_true_safe"] > 0.50
    assert (
        sparse_eval["certified_coverage_on_true_safe"]
        > uniform_eval["certified_coverage_on_true_safe"]
    )

    # Guard negative controls: ERR_SPLIT_LEAKAGE, ERR_SAMPLE_STARVATION, ERR_NON_BOOL_MASK
    with pytest.raises(ValueError, match="ERR_SPLIT_LEAKAGE"):
        ohc.fit_sparse_active_sae_whiteners(
            P,
            Q,
            z1_tr,
            z2_tr,
            z1_cal,
            z2_cal,
            H,
            active_mask,
            train_ids=train_ids,
            cal_ids=[train_ids[0], *cal_ids[1:]],
            test_ids=test_ids,
        )
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVATION"):
        ohc.fit_sparse_active_sae_whiteners(
            P,
            Q,
            z1_tr[:-1],
            z2_tr[:-1],
            z1_cal,
            z2_cal,
            H,
            active_mask,
            train_ids=train_ids[:-1],
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
    with pytest.raises(ValueError, match="ERR_NON_BOOL_MASK"):
        ohc.require_bool_mask([1, 0], "bad_mask")  # type: ignore[list-item]


def test_compositional_two_stage_remainder_and_stdlib_imports() -> None:
    """Verify exact 2-stage Taylor decomposition, stdlib AST hygiene, and bytecode hygiene."""
    # f1(x, y) = [2x + x^2, 3y - x*y], at z0 = [4, 5]:
    # df1/dx = 2 + 2x = 10, df1/dy = 0 for row 0; df1/dx = -y = -5, df1/dy = 3 - x = -1 for row 1
    def f1(v: list[int]) -> list[int]:
        x, y = v[0], v[1]
        return [2 * x + x * x, 3 * y - x * y]

    # f2(a, b) = [a - 2b + a^2, b^2 + 4a]
    # At f1([4, 5]) = [24, -5]: df2/da = 1 + 2a = 49, df2/db = -2; df2/da = 4, df2/db = 2b = -10
    def f2(u: list[int]) -> list[int]:
        a, b = u[0], u[1]
        return [a - 2 * b + a * a, b * b + 4 * a]

    J1 = [[10, 0], [-5, -1]]
    J2 = [[49, -2], [4, -10]]
    comp = ohc.compositional_two_stage_remainder(f1, f2, J1, J2, [4, 5], [2, -3])
    assert comp["identity_holds"] is True
    assert comp["r_comp"] == comp["j2_r1_plus_r2"]
    assert rc.normSq(comp["r_comp"]) > 0

    # Pure-stdlib AST check on online_hybrid_cert.py
    allowed = set(sys.stdlib_module_names) | {"__future__", "platonic"}
    for rel in ("python/platonic/online_hybrid_cert.py",):
        fpath = REPO_ROOT / rel
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in allowed
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] in allowed

    rc.assert_clean_bytecode(REPO_ROOT)


def test_rust_ffi_sdk_and_pcr_v2_stream_parity() -> None:
    """Cross-check Python stdlib against Rust FFI (`fast_aci_run_stream`, `fast_batch_sparse_active_cone_mt`),
    `platonic.sdk`, and persistent `platonic-verify stream` (`PLATPCR2` honest + 6 tamper classes).
    """
    # 1. OnlineConformal Rust FFI + SDK exact parity (unclamped, clamped, and i64 overflow fallback)
    scores = [120, 900, 950, 0, 0, 42, 1800, 15, 0, 700, 820, 10, 0, 0, 640]
    py_unclamped = ohc.aci_run_stream(300, 25, 1, 10, scores)
    rs_unclamped, used_rs_u = fast.fast_aci_run_stream(300, 25, 1, 10, scores)
    assert used_rs_u is True
    assert rs_unclamped == py_unclamped

    tracker_u = sdk.OnlineConformalTracker(300, gamma=25, p_alpha=1, q_alpha=10)
    sdk_u, sdk_fast_u = tracker_u.run_stream(scores)
    assert sdk_fast_u is True and sdk_u == py_unclamped
    for idx, sc in enumerate(scores):
        err_t, next_th, fast_step = tracker_u.observe(sc)
        assert fast_step is True
        assert err_t == py_unclamped["errors"][idx]
        assert next_th == py_unclamped["thresholds_post"][idx]

    py_clamped = ohc.aci_run_stream(300, 25, 1, 10, scores, theta_min=50, theta_max=600)
    rs_clamped, used_rs_c = fast.fast_aci_run_stream(
        300, 25, 1, 10, scores, theta_min=50, theta_max=600
    )
    assert used_rs_c is True
    assert rs_clamped == py_clamped

    tracker_c = sdk.OnlineConformalTracker(
        300, gamma=25, p_alpha=1, q_alpha=10, theta_min=50, theta_max=600
    )
    sdk_c, sdk_fast_c = tracker_c.run_stream(scores)
    assert sdk_fast_c is True and sdk_c == py_clamped

    # Per-call i64 overflow fallback to Python bigint
    big_theta = (1 << 65) + 12345
    py_big = ohc.aci_run_stream(big_theta, 25, 1, 10, [big_theta + 100, big_theta - 100])
    rs_big, used_rs_big = fast.fast_aci_run_stream(
        big_theta, 25, 1, 10, [big_theta + 100, big_theta - 100]
    )
    assert used_rs_big is False
    assert rs_big == py_big

    # 2. Full-ambient m=256, k=32, d2=2560 SparseActiveCone MT Rust FFI parity (1t, 4t, 8t + -2 overflow)
    d2_cone, k_cone, m_cone = 2560, 32, 256
    q_cone = [[1000 if i == j else 0 for j in range(k_cone)] for i in range(d2_cone)]
    active_mask = [(j % 8 == 0) for j in range(m_cone)]  # 32 active, 224 dead
    h_cone = [
        [1000 if c == (j % k_cone) else (-250 if c == ((j + 5) % k_cone) else 0) for c in range(k_cone)]
        for j in range(m_cone)
    ]
    w_facets = [[[2000 if c == (j % k_cone) else 0 for c in range(k_cone)]] for j in range(m_cone)]
    g_facets = [[1_000_000 if active_mask[j] else 1_000_000] for j in range(m_cone)]
    tau_cone = [350_000_000 if active_mask[j] else 1_800_000_000 for j in range(m_cone)]
    eps_act = [5_000_000 for _ in range(m_cone)]
    eps_dead = [20_000_000 for _ in range(m_cone)]
    eps_iso_c = 10_000_000
    s_mah_c = 2_000_000

    z2_pass = [550 if i < k_cone else (i % 7 - 3) for i in range(d2_cone)]
    z2_fail_act = [200 if i == 0 else (550 if i < k_cone else 0) for i in range(d2_cone)]
    z2_fail_dead = [2500 if i == 1 else (550 if i < k_cone else 0) for i in range(d2_cone)]
    batch_cone = [z2_pass, z2_fail_act, z2_fail_dead, z2_pass, z2_fail_act, z2_pass]

    py_cone_expected = [
        ohc.sparse_active_cone_cert(
            active_mask,
            q_cone,
            w_facets,
            h_cone,
            g_facets,
            s_mah_c,
            tau_cone,
            eps_act,
            eps_dead,
            eps_iso_c,
            row,
        )
        for row in batch_cone
    ]
    assert py_cone_expected == [True, False, False, True, False, True]

    single_c, single_fast = fast.fast_sparse_active_cone_cert(
        active_mask,
        q_cone,
        w_facets,
        h_cone,
        g_facets,
        s_mah_c,
        tau_cone,
        eps_act,
        eps_dead,
        eps_iso_c,
        z2_pass,
    )
    assert single_fast is True and single_c is True

    for n_th in (1, 4, 8):
        mt_certs, mt_fast_cnt = fast.fast_batch_sparse_active_cone_mt(
            active_mask,
            q_cone,
            w_facets,
            h_cone,
            g_facets,
            s_mah_c,
            tau_cone,
            eps_act,
            eps_dead,
            eps_iso_c,
            batch_cone,
            n_threads=n_th,
        )
        assert mt_fast_cnt == len(batch_cone)
        assert mt_certs == py_cone_expected

    # Per-row >i64 overflow fallback inside MT batch. A passing row follows the oversized one: a row that
    # was read from the wrong place would fail, so a failing row there would show nothing.
    z2_overflow_row = list(z2_pass)
    z2_overflow_row[d2_cone - 1] = 1 << 66
    mixed_batch = [z2_pass, z2_overflow_row, z2_pass, z2_fail_act]
    mixed_certs, mixed_fast_cnt = fast.fast_batch_sparse_active_cone_mt(
        active_mask,
        q_cone,
        w_facets,
        h_cone,
        g_facets,
        s_mah_c,
        tau_cone,
        eps_act,
        eps_dead,
        eps_iso_c,
        mixed_batch,
        n_threads=4,
    )
    assert mixed_fast_cnt == 3
    assert mixed_certs == [True, True, True, False]

    # 3. HybridMultiSlotBus SDK + PLATPCR2 Ed25519 signing + persistent `platonic-verify stream`
    d2_b, k_b, n_slots_b = 2560, 8, 4
    scale_s = 1000
    s_mah_b = 1_000_000
    s_span_b = 10
    quant_q_b = 50_000
    q_bus = [[scale_s if i == j else 0 for j in range(k_b)] for i in range(d2_b)]
    w_bus = [[1000 if i == j else 0 for j in range(k_b)] for i in range(k_b)]
    w_span_b = [[1000 if i == j else 0 for j in range(k_b)] for i in range(k_b)]
    mu_span_b = [s_span_b * scale_s * 600 if j < n_slots_b else 0 for j in range(k_b)]
    h_slots = [[1000 if j == s else 0 for j in range(k_b)] for s in range(n_slots_b)]
    g_slots = [[1_000_000 if j == s else 0 for j in range(k_b)] for s in range(n_slots_b)]
    tau_slots = [400_000_000 for _ in range(n_slots_b)]
    eps_mah_b = 10_000_000
    eps_iso_b = 10_000_000
    eps_null_b = (scale_s * scale_s * 5_000) ** 2
    eps_span_b = (1000 * s_span_b * (scale_s * 2000)) ** 2
    fb_tokens = [101, 202, 303, 404, 505, 606, 707, 808]

    sdk_bus = sdk.HybridMultiSlotBus(
        Q=q_bus,
        W=w_bus,
        W_span=w_span_b,
        mu_span=mu_span_b,
        H_slots=h_slots,
        G_slots=g_slots,
        tau_slots=tau_slots,
        s=scale_s,
        s_mah=s_mah_b,
        s_span=s_span_b,
        q=quant_q_b,
        eps_mah_sq=eps_mah_b,
        eps_iso_sq=eps_iso_b,
        eps_null_sq=eps_null_b,
        eps_span_sq=eps_span_b,
    )
    z2_slots_clean = [
        [
            650
            if i == s
            else (0 if i < k_b else (((i * 17 + s * 13) % 90) - 45 or -12))
            for i in range(d2_b)
        ]
        for s in range(n_slots_b)
    ]
    z2_slots_halt = [list(r) for r in z2_slots_clean]
    z2_slots_halt[2][2] = 250  # slot 2 abstains -> FallbackText at slot 2

    for cand_slots in (z2_slots_clean, z2_slots_halt):
        py_r = ohc.evaluate_hybrid_bus(
            q_bus,
            w_bus,
            w_span_b,
            mu_span_b,
            h_slots,
            g_slots,
            scale_s,
            s_mah_b,
            s_span_b,
            quant_q_b,
            tau_slots,
            eps_mah_b,
            eps_iso_b,
            eps_null_b,
            eps_span_b,
            cand_slots,
            fb_tokens,
        )
        sdk_r = sdk_bus.route(cand_slots, fb_tokens, bits_per_coord=6, fallback_utf8_bytes=402)
        assert sdk_r["used_rust_fastpath"] is True
        assert sdk_r["route"] == py_r.route
        assert sdk_r["packet"] == py_r.packet
        assert sdk_r["fallback_tokens"] == py_r.fallback_tokens
        assert sdk_r["halted_slot"] == py_r.halted_slot
        assert sdk_r["wire_bytes"] == ohc.hybrid_route_wire_bytes(
            py_r, bits_per_coord=6, fallback_utf8_bytes=402
        )

    weights_pcrw = sdk_bus.export_weights_pcrw()
    honest_seed = hashlib.sha256(b"platonic-v05-test-honest-seed").digest()
    attacker_seed = hashlib.sha256(b"platonic-v05-test-attacker-seed").digest()
    min_epoch = 10
    signer = sdk.PcrV2Signer(weights_pcrw, honest_seed, initial_epoch=min_epoch)
    attacker_signer = sdk.PcrV2Signer(weights_pcrw, attacker_seed, initial_epoch=min_epoch)

    frame_pass = signer.sign_multislot(z2_slots_clean, advance_epoch=True)
    frame_halt = signer.sign_multislot(z2_slots_halt, advance_epoch=True)

    # Wire compactness check (< 0.35x JSON wire representation)
    json_wire_bytes = len(
        json.dumps(
            {
                "version": 2,
                "epoch_id": min_epoch,
                "pubkey": signer.pubkey_hex,
                "weights_sha256": signer.weights_sha256_hex,
                "z2_slots": z2_slots_clean,
                "decision": "PassPacket",
            },
            separators=(",", ":"),
        ).encode("utf-8")
    )
    assert len(frame_pass) < 0.35 * json_wire_bytes

    # Construct all 6 adversarial tamper frames
    # (1) Forged Ed25519 signature + valid recomputed trailing SHA-256
    body_f1 = bytearray(frame_pass[:-32])
    body_f1[112] ^= 0x01  # flip 1 bit in Ed25519 R/S signature bytes [112..176]
    tamper_forged_sig = bytes(body_f1) + hashlib.sha256(body_f1).digest()

    # (2) Malleable RFC 8032 `S + L` signature + valid recomputed trailing SHA-256
    body_f2 = bytearray(frame_pass[:-32])
    body_f2[112:176] = rcodec.make_malleable_sig_s_plus_l_py(bytes(body_f2[112:176]))
    tamper_malleable_s_plus_l = bytes(body_f2) + hashlib.sha256(body_f2).digest()

    # (3) Valid signature under wrong producer pubkey
    tamper_wrong_pubkey = attacker_signer.sign_multislot(z2_slots_clean, epoch_id=min_epoch + 5)

    # (4) Replay / stale epoch_id < min_epoch under honest key
    tamper_stale_epoch = signer.sign_multislot(z2_slots_clean, epoch_id=min_epoch - 1)

    # (5) 1-bit payload corruption
    tamper_bitflip_arr = bytearray(frame_pass)
    tamper_bitflip_arr[rcodec.PCR2_HEADER_LEN + n_slots_b + 4] ^= 0x01
    tamper_bitflip = bytes(tamper_bitflip_arr)

    # (6) Unsigned downgrade (`PCR2_AUTH_UNSIGNED` v2 and `PLATPCR1` v1) when `--pubkey` is enforced
    tamper_unsigned_v2 = rcodec.encode_receipt_pcr_v2(
        weights_pcrw, z2_slots=z2_slots_clean, epoch_id=min_epoch + 6, signing_seed=None
    )
    tamper_unsigned_v1 = rcodec.mint_multislot_receipt_pcr(weights_pcrw, z2_slots_clean)

    frame_after = signer.sign_multislot(z2_slots_clean, advance_epoch=True)

    with sdk.PcrV2StreamVerifier(
        weights_pcrw, pubkey=signer.pubkey, min_epoch=min_epoch
    ) as stream_v:
        assert stream_v.is_alive
        r_pass = stream_v.verify_frame(frame_pass)
        r_halt = stream_v.verify_frame(frame_halt)
        assert r_pass["exit_code"] == rcodec.EXIT_OK and r_pass["decision"] == "PassPacket"
        assert r_halt["exit_code"] == rcodec.EXIT_OK and r_halt["decision"] == "HaltedSlot"

        for bad_name, bad_frame in (
            ("forged_sig", tamper_forged_sig),
            ("malleable_s_plus_l", tamper_malleable_s_plus_l),
            ("wrong_pubkey", tamper_wrong_pubkey),
            ("stale_epoch", tamper_stale_epoch),
            ("bitflip", tamper_bitflip),
            ("unsigned_v2", tamper_unsigned_v2),
            ("unsigned_v1", tamper_unsigned_v1),
        ):
            res_bad = stream_v.verify_frame(bad_frame)
            assert res_bad["exit_code"] == rcodec.EXIT_TAMPER_OR_CORRUPT, (
                f"{bad_name} was not rejected with EXIT_TAMPER_OR_CORRUPT: {res_bad}"
            )
            assert stream_v.is_alive

        # Verify daemon stays alive and accepts subsequent honest frame!
        r_after = stream_v.verify_frame(frame_after)
        assert r_after["exit_code"] == rcodec.EXIT_OK and r_after["decision"] == "PassPacket"
