"""Exact-rational 4-regime Dual-Shift Firewall, per-facet Mahalanobis cones,
quadratic Taylor-pullback steering certificates, and multi-slot Neuralese bus evaluators.

Matches the Lean 4.34.1 definitions in:
  - ``Platonic.DualShiftFirewall`` (``InSpanShiftSq``, ``DualFirewallDecision``,
    ``evaluateDualFirewall``, ``perFacetMahalanobisCert``)
  - ``Platonic.TaylorPullback`` (``nonlinearRemainder``, ``QuadraticRemainderSqBound``,
    ``taylorSteerMarginCert``)
  - ``Platonic.MultiSlotBus`` (``LatentPacket``, ``MultiSlotDecision``,
    ``fastEvaluateMultiSlotMahalanobis``, ``fastMultiSlotNullCheck``)

Also provides pure-stdlib train-only calibration helpers for in-subspace precision whiteners
(``fit_in_span_whitener``) and per-facet rank-``r`` SAE cone whiteners
(``fit_per_facet_mahalanobis_whiteners``), enforcing ``len(train_ids) >= 5 * k``
(``ERR_SAMPLE_STARVATION``) and strict ``(train_ids, cal_ids, test_ids)`` disjointness
(``ERR_SPLIT_LEAKAGE``).

Uses 100% Python stdlib only (``fractions``, ``typing``) — zero ``numpy`` or third-party dependencies.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Callable, Sequence, Union

from platonic.firewall_cert import (
    assert_disjoint_splits,
    calibrate_conformal_envelope,
    polyhedral_safe,
)
from platonic.mahalanobis_cert import (
    _cholesky_lower,
    _invert_lower_triangular,
    _orthonormal_row_basis,
    dual_decomp_residual,
    solve_dual_decomp_int,
    two_term_sqrt_free_cert,
    whitened_residual_sq,
)
from platonic.rational_cert import (
    AlignmentResidualSq,
    NullResidualSq,
    ScalarInput,
    dot,
    l1Norm,
    matVec,
    normSq,
    require_int,
    require_mat,
    require_vec,
    round_fraction_nearest,
    to_exact_fraction,
    transpose,
    vecAdd,
    vecScale,
    vecSub,
)

DualFirewallResult = tuple[str, Union[list[int], None]]
MultiSlotResult = tuple[str, Union[list[list[int]], int]]


# ---------------------------------------------------------------------------
# 1. 4-Regime Dual-Shift Firewall & Per-Facet Cones (Platonic.DualShiftFirewall)
# ---------------------------------------------------------------------------


def in_span_shift_sq(
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    s_span: int,
    Q: Sequence[Sequence[int]],
    z2: Sequence[int],
) -> int:
    """Compute ``||W_span (s_span * (Q^T z2) - mu_span)||_2^2`` (``InSpanShiftSq``)."""
    mw_span = require_mat(W_span, "W_span")
    mq = require_mat(Q, "Q")
    if not mw_span or not mw_span[0]:
        raise ValueError("ERR_EMPTY_MAT: W_span must have >= 1 row and >= 1 col")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    if len(mw_span[0]) != k_dim:
        raise ValueError(
            f"ERR_DIM_MISMATCH: W_span cols ({len(mw_span[0])}) != Q cols ({k_dim})"
        )
    mmu = require_vec(mu_span, "mu_span", expected_dim=k_dim)
    ss_span = require_int(s_span, "s_span")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    diff = vecSub(vecScale(ss_span, u2), mmu)
    return normSq(matVec(mw_span, diff))


def evaluate_dual_firewall(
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
) -> DualFirewallResult:
    """Evaluate 4-regime ``Platonic.DualShiftFirewall.evaluateDualFirewall`` bit-for-bit.

    Priority ordering:
      1. If ``not (NullResidualSq(s, Q, z2) <= eps_null_sq)`` -> ``("RejectNullAnomaly", None)``
      2. Else if ``not (InSpanShiftSq(W_span, mu_span, s_span, Q, z2) <= eps_span_sq)``
         -> ``("RejectInSpanShift", None)``
      3. Else if ``0 < q and 0 <= m_eff and twoTermSqrtFreeCert(||g||^2 * eps_mah_sq, ||r_h||^2 * eps_iso_sq, s_mah * m_eff)``
         -> ``("PassQuantized", code)`` where ``code = [u2_i // q]``
      4. Else -> ``("AbstainMargin", None)``
    """
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    mw_span = require_mat(W_span, "W_span")
    if not mq or not mq[0] or not mw or not mw[0] or not mw_span or not mw_span[0]:
        raise ValueError("ERR_EMPTY_MAT: Q, W, and W_span must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    if len(mw[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q cols ({k_dim})")
    if len(mw_span[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W_span cols ({len(mw_span[0])}) != Q cols ({k_dim})")
    r_dim = len(mw)

    mmu = require_vec(mu_span, "mu_span", expected_dim=k_dim)
    hh = require_vec(h, "h", expected_dim=k_dim)
    gg = require_vec(g, "g", expected_dim=r_dim)
    ss = require_int(s, "s")
    ss_mah = require_int(s_mah, "s_mah")
    ss_span = require_int(s_span, "s_span")
    qq = require_int(q, "q")
    tt = require_int(tau, "tau")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    en = require_int(eps_null_sq, "eps_null_sq")
    es = require_int(eps_span_sq, "eps_span_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if not (NullResidualSq(ss, mq, zz2) <= en):
        return ("RejectNullAnomaly", None)

    u2 = matVec(transpose(mq), zz2)
    span_diff = vecSub(vecScale(ss_span, u2), mmu)
    if not (normSq(matVec(mw_span, span_diff)) <= es):
        return ("RejectInSpanShift", None)

    if qq <= 0:
        return ("AbstainMargin", None)

    code = [val // qq for val in u2]
    m_eff = dot(hh, vecScale(qq, code)) - qq * l1Norm(hh) - tt
    r_h = dual_decomp_residual(ss_mah, mw, hh, gg)
    if 0 <= m_eff and two_term_sqrt_free_cert(normSq(gg) * em, normSq(r_h) * ei, ss_mah * m_eff):
        return ("PassQuantized", code)
    return ("AbstainMargin", None)


def per_facet_mahalanobis_cert(
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_facet_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.DualShiftFirewall.perFacetMahalanobisCert`` across ``m`` facets.

    Each facet ``j`` carries its own rank-``r_j`` whitener ``W_facets[j]`` (``r_j x k``),
    dual coordinate ``G_facets[j]`` (``r_j``), threshold ``tau[j]``, and local whitened
    drift envelope ``eps_facet_mah_sq[j]``, in place of one whitener shared by all ``m`` facets.
    """
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    mh = require_mat(H, "H")
    m_facets = len(mh)

    if not isinstance(W_facets, (list, tuple)) or len(W_facets) != m_facets:
        raise ValueError(f"ERR_DIM_MISMATCH: len(W_facets) != len(H)={m_facets}")
    if not isinstance(G_facets, (list, tuple)) or len(G_facets) != m_facets:
        raise ValueError(f"ERR_DIM_MISMATCH: len(G_facets) != len(H)={m_facets}")

    tt = require_vec(tau, "tau", expected_dim=m_facets)
    ef_mah = require_vec(eps_facet_mah_sq, "eps_facet_mah_sq", expected_dim=m_facets)
    ss_mah = require_int(s_mah, "s_mah")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if m_facets == 0:
        return True
    if len(mh[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: H cols ({len(mh[0])}) != Q cols ({k_dim})")

    mw_list: list[list[list[int]]] = []
    mg_list: list[list[int]] = []
    for j in range(m_facets):
        wj = require_mat(W_facets[j], f"W_facets[{j}]")
        if not wj or not wj[0]:
            raise ValueError(f"ERR_EMPTY_MAT: W_facets[{j}] must be non-empty")
        if len(wj[0]) != k_dim:
            raise ValueError(
                f"ERR_DIM_MISMATCH: W_facets[{j}] cols ({len(wj[0])}) != Q cols ({k_dim})"
            )
        gj = require_vec(G_facets[j], f"G_facets[{j}]", expected_dim=len(wj))
        mw_list.append(wj)
        mg_list.append(gj)

    u2 = matVec(transpose(mq), zz2)
    for j in range(m_facets):
        mj = dot(mh[j], u2) - tt[j]
        if mj < 0:
            return False
        r_hj = vecSub(vecScale(ss_mah, mh[j]), matVec(transpose(mw_list[j]), mg_list[j]))
        if not two_term_sqrt_free_cert(
            normSq(mg_list[j]) * ef_mah[j],
            normSq(r_hj) * ei,
            ss_mah * mj,
        ):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Quadratic Taylor-Pullback Steering Certificates (Platonic.TaylorPullback)
# ---------------------------------------------------------------------------


def nonlinear_remainder(
    f_fn: Callable[[list[int]], Sequence[int]],
    J: Sequence[Sequence[int]],
    z: Sequence[int],
    delta: Sequence[int],
) -> list[int]:
    """Compute ``f(z + delta) - f(z) - J delta`` matching ``Platonic.TaylorPullback.nonlinearRemainder``."""
    mj = require_mat(J, "J")
    if not mj or not mj[0]:
        raise ValueError("ERR_EMPTY_MAT: J must be non-empty")
    d_out = len(mj)
    d_in = len(mj[0])
    zz = require_vec(z, "z", expected_dim=d_in)
    dd = require_vec(delta, "delta", expected_dim=d_in)
    fz = require_vec(f_fn(list(zz)), "f(z)", expected_dim=d_out)
    f_step = require_vec(f_fn(vecAdd(zz, dd)), "f(z + delta)", expected_dim=d_out)
    j_delta = matVec(mj, dd)
    return vecSub(vecSub(f_step, fz), j_delta)


def quadratic_remainder_sq_bound(
    s_rem: int,
    f_fn: Callable[[list[int]], Sequence[int]],
    J: Sequence[Sequence[int]],
    z: Sequence[int],
    delta: Sequence[int],
    eps_rem_sq: int,
) -> bool:
    """Check ``normSq(s_rem * nonlinearRemainder(f, J, z, delta)) <= eps_rem_sq``."""
    ss_rem = require_int(s_rem, "s_rem")
    er = require_int(eps_rem_sq, "eps_rem_sq")
    rem = nonlinear_remainder(f_fn, J, z, delta)
    return normSq(vecScale(ss_rem, rem)) <= er


def pullback_steer(
    M_pull: Sequence[Sequence[int]],
    J: Sequence[Sequence[int]],
    gamma_w: Sequence[int],
    alpha: int,
    z: Sequence[int],
) -> list[int]:
    """Compute ``z + alpha * M_pull (J^T gamma_w)`` matching ``Platonic.JacobianCausal.pullbackSteer``."""
    mm_pull = require_mat(M_pull, "M_pull")
    mj = require_mat(J, "J")
    if not mm_pull or not mm_pull[0] or not mj or not mj[0]:
        raise ValueError("ERR_EMPTY_MAT: M_pull and J must be non-empty")
    d_out = len(mj)
    d_in = len(mj[0])
    if len(mm_pull) != d_in or len(mm_pull[0]) != d_in:
        raise ValueError(f"ERR_DIM_MISMATCH: M_pull must be {d_in} x {d_in}")
    gw = require_vec(gamma_w, "gamma_w", expected_dim=d_out)
    aa = require_int(alpha, "alpha")
    zz = require_vec(z, "z", expected_dim=d_in)
    p_w = matVec(transpose(mj), gw)
    step = vecScale(aa, matVec(mm_pull, p_w))
    return vecAdd(zz, step)


def taylor_steer_margin_cert(
    M_pull: Sequence[Sequence[int]],
    J: Sequence[Sequence[int]],
    gamma_w: Sequence[int],
    s_rem: int,
    alpha: int,
    base_readout: int,
    tau_out: int,
    eps_rem_sq: int,
) -> bool:
    """Evaluate square-root-free ``Platonic.TaylorPullback.taylorSteerMarginCert``.

    Checks ``0 < s_rem``, ``0 <= m_scaled``, and ``normSq(gamma_w) * eps_rem_sq <= m_scaled^2``
    where ``m_scaled = s_rem * (base_readout + alpha * <J^T gamma_w, M_pull (J^T gamma_w)> - tau_out)``.
    """
    mm_pull = require_mat(M_pull, "M_pull")
    mj = require_mat(J, "J")
    if not mm_pull or not mm_pull[0] or not mj or not mj[0]:
        raise ValueError("ERR_EMPTY_MAT: M_pull and J must be non-empty")
    d_out = len(mj)
    d_in = len(mj[0])
    if len(mm_pull) != d_in or len(mm_pull[0]) != d_in:
        raise ValueError(f"ERR_DIM_MISMATCH: M_pull must be {d_in} x {d_in}")
    gw = require_vec(gamma_w, "gamma_w", expected_dim=d_out)
    ss_rem = require_int(s_rem, "s_rem")
    aa = require_int(alpha, "alpha")
    base_r = require_int(base_readout, "base_readout")
    tt_out = require_int(tau_out, "tau_out")
    er = require_int(eps_rem_sq, "eps_rem_sq")

    if ss_rem <= 0:
        return False
    p_w = matVec(transpose(mj), gw)
    quad_gain = dot(p_w, matVec(mm_pull, p_w))
    m_scaled = ss_rem * (base_r + aa * quad_gain - tt_out)
    return (0 <= m_scaled) and (normSq(gw) * er <= m_scaled * m_scaled)


# ---------------------------------------------------------------------------
# 3. Multi-Slot Heterogeneous Latent Bus (Platonic.MultiSlotBus)
# ---------------------------------------------------------------------------


def multislot_codebook_cardinality_bound(box_bound_b: int, quant_step_q: int, n_slots: int, k_dim: int) -> int:
    """Exact finite codebook cardinality bound ``(2 * (B // q) + 1) ** (L * k)``."""
    bb = require_int(box_bound_b, "box_bound_b")
    qq = require_int(quant_step_q, "quant_step_q")
    ll = require_int(n_slots, "n_slots")
    kk = require_int(k_dim, "k_dim")
    if bb < 0 or qq <= 0 or ll < 0 or kk < 0:
        raise ValueError("ERR_INVALID_CODEBOOK_PARAMS")
    n_half = bb // qq
    return (2 * n_half + 1) ** (ll * kk)


def multislot_null_check(
    s: int,
    Q: Sequence[Sequence[int]],
    eps_null_sq: int,
    z2_slots: Sequence[Sequence[int]],
) -> bool:
    """Check ``NullResidualSq(s, Q, z2_slots[slot]) <= eps_null_sq`` across all ``L`` slots."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must be non-empty")
    ss = require_int(s, "s")
    en = require_int(eps_null_sq, "eps_null_sq")
    slots = require_mat(z2_slots, "z2_slots")
    if not slots:
        return True
    d2 = len(mq)
    for idx, row in enumerate(slots):
        zz = require_vec(row, f"z2_slots[{idx}]", expected_dim=d2)
        if not (NullResidualSq(ss, mq, zz) <= en):
            return False
    return True


def evaluate_multislot_mahalanobis(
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
) -> MultiSlotResult:
    """Evaluate ``L``-slot quantized Mahalanobis + ``NullResidualSq`` packet gate.

    For each slot ``slot_idx`` in ``0 .. L - 1``:
      - Requires ``NullResidualSq(s, Q, z2_slots[slot_idx]) <= eps_null_sq``, ``q > 0``,
        and quantization-adjusted Mahalanobis halfspace margin
        ``m_eff = dot(h_l, q * code_l) - q * l1Norm(h_l) - tau_l >= 0`` passing
        ``twoTermSqrtFreeCert(||g_l||^2 * eps_mah_sq, ||r_hl||^2 * eps_iso_sq, s_mah * m_eff)``.
      - Returns ``("PassPacket", [code_0, ..., code_{L-1}])`` if all ``L`` slots pass,
        or ``("HaltedSlot", slot_idx)`` on the first failing slot.
    """
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    if not mq or not mq[0] or not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: Q and W must be non-empty")
    d2 = len(mq)
    k_dim = len(mq[0])
    r_dim = len(mw)
    if len(mw[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q cols ({k_dim})")

    slots = require_mat(z2_slots, "z2_slots")
    n_slots = len(slots)
    mh_slots = require_mat(H_slots, "H_slots")
    mg_slots = require_mat(G_slots, "G_slots")
    if len(mh_slots) != n_slots or len(mg_slots) != n_slots:
        raise ValueError("ERR_SLOT_COUNT_MISMATCH: H_slots/G_slots length != len(z2_slots)")
    tt_slots = require_vec(tau_slots, "tau_slots", expected_dim=n_slots)

    ss = require_int(s, "s")
    ss_mah = require_int(s_mah, "s_mah")
    qq = require_int(q, "q")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    en = require_int(eps_null_sq, "eps_null_sq")

    if n_slots == 0:
        return ("PassPacket", [])
    if len(mh_slots[0]) != k_dim or len(mg_slots[0]) != r_dim:
        raise ValueError("ERR_DIM_MISMATCH: H_slots/G_slots column mismatch")

    qt = transpose(mq)
    packet: list[list[int]] = []
    for slot_idx in range(n_slots):
        zz = require_vec(slots[slot_idx], f"z2_slots[{slot_idx}]", expected_dim=d2)
        if not (NullResidualSq(ss, mq, zz) <= en):
            return ("HaltedSlot", slot_idx)
        if qq <= 0:
            return ("HaltedSlot", slot_idx)
        u2 = matVec(qt, zz)
        code = [val // qq for val in u2]
        h_l = mh_slots[slot_idx]
        g_l = mg_slots[slot_idx]
        m_eff = dot(h_l, vecScale(qq, code)) - qq * l1Norm(h_l) - tt_slots[slot_idx]
        r_hl = dual_decomp_residual(ss_mah, mw, h_l, g_l)
        if not (
            0 <= m_eff
            and two_term_sqrt_free_cert(normSq(g_l) * em, normSq(r_hl) * ei, ss_mah * m_eff)
        ):
            return ("HaltedSlot", slot_idx)
        packet.append(code)
    return ("PassPacket", packet)


def evaluate_multislot_bus(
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
) -> MultiSlotResult:
    """Evaluate ``L``-slot 4-regime ``DualShiftFirewall`` Neuralese packet bus.

    Runs ``evaluate_dual_firewall`` slot-by-slot from ``0`` to ``L - 1`` (using either shared
    ``mu_span`` or optional slot-specific ``mu_span_per_slot[l]``), returning
    ``("PassPacket", packet)`` iff every slot emits ``PassQuantized``, or
    ``("HaltedSlot", slot_idx)`` at the first halted slot.
    """
    slots = require_mat(z2_slots, "z2_slots")
    n_slots = len(slots)
    mh_slots = require_mat(H_slots, "H_slots")
    mg_slots = require_mat(G_slots, "G_slots")
    if len(mh_slots) != n_slots or len(mg_slots) != n_slots:
        raise ValueError("ERR_SLOT_COUNT_MISMATCH: H_slots/G_slots length != len(z2_slots)")
    tt_slots = require_vec(tau_slots, "tau_slots", expected_dim=n_slots)

    if mu_span_per_slot is not None:
        mmu_slots = require_mat(mu_span_per_slot, "mu_span_per_slot")
        if len(mmu_slots) != n_slots:
            raise ValueError("ERR_SLOT_COUNT_MISMATCH: mu_span_per_slot length != len(z2_slots)")
    else:
        mmu_slots = None

    packet: list[list[int]] = []
    for slot_idx in range(n_slots):
        mu_l = mmu_slots[slot_idx] if mmu_slots is not None else mu_span
        tag, code = evaluate_dual_firewall(
            Q,
            W,
            W_span,
            mu_l,
            mh_slots[slot_idx],
            mg_slots[slot_idx],
            s,
            s_mah,
            s_span,
            q,
            tt_slots[slot_idx],
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            slots[slot_idx],
        )
        if tag != "PassQuantized" or code is None:
            return ("HaltedSlot", slot_idx)
        packet.append(code)
    return ("PassPacket", packet)


# ---------------------------------------------------------------------------
# 4. Train-Only Calibration Helpers (ERR_SPLIT_LEAKAGE & ERR_SAMPLE_STARVATION)
# ---------------------------------------------------------------------------


def fit_in_span_whitener(
    Q: Sequence[Sequence[int]],
    z2_train_list: Sequence[Sequence[int]],
    *,
    s_span: int = 1_000,
    w_scale: int = 2_000,
    shrinkage: float = 0.15,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Fit in-subspace center ``mu_span_int`` and precision whitener ``W_span_int`` strictly on ``train``.

    Enforces:
      1. ``assert_disjoint_splits(train_ids, cal_ids, test_ids)`` (``ERR_SPLIT_LEAKAGE``)
      2. ``len(train_ids) >= min_samples_per_dim * k`` (``ERR_SAMPLE_STARVATION``)
      3. Exact rational scale alignment: ``mu_span_int[c] = round(s_span * mean_train(Q^T z2)[c])``
         paired with ``s_span * (Q^T z2) - mu_span_int`` in ``in_span_shift_sq``.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)

    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must be non-empty")
    d2 = len(mq)
    k_dim = len(mq[0])

    n_train = len(train_ids)
    if len(z2_train_list) != n_train:
        raise ValueError("ERR_TRAIN_LENGTH_MISMATCH: len(z2_train_list) != len(train_ids)")
    if min_samples_per_dim < 1:
        raise ValueError("ERR_INVALID_MIN_SAMPLES_PER_DIM")
    if n_train < min_samples_per_dim * k_dim:
        raise ValueError(
            f"ERR_SAMPLE_STARVATION: len(train_ids)={n_train} < {min_samples_per_dim} * k "
            f"({min_samples_per_dim * k_dim}) for k={k_dim}"
        )
    ss_span = require_int(s_span, "s_span")
    ww_scale = require_int(w_scale, "w_scale")
    if ss_span <= 0 or ww_scale <= 0:
        raise ValueError("ERR_NONPOSITIVE_SCALE")
    if not (0.0 < float(shrinkage) <= 1.0):
        raise ValueError(f"ERR_INVALID_SHRINKAGE: shrinkage={shrinkage} must lie in (0, 1]")

    qt = transpose(mq)
    u2_train: list[list[int]] = []
    for idx in range(n_train):
        zz2 = require_vec(z2_train_list[idx], f"z2_train[{idx}]", expected_dim=d2)
        u2_train.append(matVec(qt, zz2))

    # Exact rational mean scaled by s_span: round(s_span * (1 / N_train) * sum_i u2_train[i])
    mu_exact = [
        Fraction(sum(u2_train[i][c] for i in range(n_train)), n_train)
        for c in range(k_dim)
    ]
    mu_span_int = [
        round_fraction_nearest(Fraction(ss_span) * mu_exact[c])
        for c in range(k_dim)
    ]

    # Sample covariance of (s_span * u2 - mu_span_int) / s_span across training split
    inv_s = 1.0 / float(ss_span)
    centered = [
        [float(ss_span * u2_train[i][c] - mu_span_int[c]) * inv_s for c in range(k_dim)]
        for i in range(n_train)
    ]
    cov = [[0.0] * k_dim for _ in range(k_dim)]
    for row in centered:
        for i in range(k_dim):
            ri = row[i]
            for j in range(i, k_dim):
                cov[i][j] += ri * row[j]
    inv_n = 1.0 / float(max(1, n_train - 1))
    trace_cov = 0.0
    for i in range(k_dim):
        for j in range(i, k_dim):
            val = cov[i][j] * inv_n
            cov[i][j] = val
            cov[j][i] = val
        trace_cov += cov[i][i]

    mean_diag = max(1.0, trace_cov / float(k_dim))
    eps_ridge = 1e-6 * mean_diag
    lam = float(shrinkage)
    cov_shrunk = [[0.0] * k_dim for _ in range(k_dim)]
    for i in range(k_dim):
        for j in range(k_dim):
            if i == j:
                cov_shrunk[i][j] = max(eps_ridge, cov[i][i] + eps_ridge)
            else:
                cov_shrunk[i][j] = (1.0 - lam) * cov[i][j]

    low_k = _cholesky_lower(cov_shrunk)
    w_float = _invert_lower_triangular(low_k)
    max_abs = max(max(abs(val) for val in row) for row in w_float)
    if max_abs <= 0.0:
        raise ValueError("ERR_DEGENERATE_WHITENER")
    scale_factor = float(ww_scale) / max_abs
    W_span_int = [
        [round_fraction_nearest(to_exact_fraction(val * scale_factor)) for val in row]
        for row in w_float
    ]

    return {
        "W_span_int": W_span_int,
        "mu_span_int": mu_span_int,
        "s_span": ss_span,
        "k": k_dim,
        "n_train": n_train,
        "shrinkage": float(shrinkage),
    }


def calibrate_in_span_envelope(
    W_span: Sequence[Sequence[int]],
    mu_span: Sequence[int],
    s_span: int,
    Q: Sequence[Sequence[int]],
    z2_cal_list: Sequence[Sequence[int]],
    alpha: ScalarInput,
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> int:
    """Calibrate split-conformal ``eps_span_sq`` strictly on ``cal_ids``."""
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    if len(z2_cal_list) != len(cal_ids):
        raise ValueError("ERR_CAL_LENGTH_MISMATCH: len(z2_cal_list) != len(cal_ids)")
    scores = [
        in_span_shift_sq(W_span, mu_span, s_span, Q, z2_cal_list[i])
        for i in range(len(cal_ids))
    ]
    return calibrate_conformal_envelope(
        scores, alpha, train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
    )


def _complete_local_facet_basis(
    h_row: Sequence[int],
    sigma_shrunk: Sequence[Sequence[float]],
    rank_per_facet: int,
) -> list[list[float]]:
    """Construct an exact ``rank_per_facet x k`` orthonormal row basis containing ``h_row``."""
    k_dim = len(h_row)
    seed_rows: list[list[float]] = [[float(x) for x in h_row]]
    if rank_per_facet >= 2:
        # Add Krylov covariance-coupled direction Sigma_shrunk @ h_row to capture anisotropic tilt
        sh = [
            sum(sigma_shrunk[i][c] * float(h_row[c]) for c in range(k_dim))
            for i in range(k_dim)
        ]
        seed_rows.append(sh)
    basis = _orthonormal_row_basis(seed_rows)
    if not basis:
        raise ValueError("ERR_ZERO_FACET_NORMAL: facet normal has zero norm")

    # Deterministic canonical coordinate completion if Krylov vectors are collinear
    axis = 0
    while len(basis) < rank_per_facet and axis < k_dim:
        cand = [1.0 if j == axis else 0.0 for j in range(k_dim)]
        basis = _orthonormal_row_basis([*basis, cand])
        axis += 1
    if len(basis) != rank_per_facet:
        raise ValueError(
            f"ERR_FACET_RANK_UNSATISFIED: got {len(basis)} != {rank_per_facet}"
        )
    return basis


def fit_per_facet_mahalanobis_whiteners(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1_train_list: Sequence[Sequence[int]],
    z2_train_list: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    *,
    rank_per_facet: int = 1,
    shrinkage: float = 0.15,
    w_scale: int = 2_000,
    s_mah: int = 2_000_000,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Fit per-facet rank-``r_f`` Mahalanobis whiteners ``(W_facets_int, G_facets_int)`` on ``train``.

    Written for wide cones such as ``m = 64, k = 32``, where the ``m`` facet normals together
    span all ``k`` coordinates. Each facet ``j`` gets a whitener of ``rank_per_facet`` rows
    (``r_f``, 1 by default) whose row space is built to contain the facet normal, so the facet's
    residual is measured in ``r_f`` directions and not in all ``k``. The whitener is rounded to
    integers; ``R_facets_int[j] = s_mah * H[j] - W_j^T G_j`` is what the rounding leaves over.
    Whether the resulting envelopes are small enough to certify anything on a given dataset is
    an empirical question that this function does not answer.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    if not mp or not mp[0] or not mq or not mq[0] or not mh or not mh[0]:
        raise ValueError("ERR_EMPTY_MAT: P, Q, and H must be non-empty")
    k_dim = len(mp[0])
    m_facets = len(mh)
    if len(mq[0]) != k_dim or len(mh[0]) != k_dim:
        raise ValueError("ERR_DIM_MISMATCH: P, Q, and H must share column dimension k")

    r_f = require_int(rank_per_facet, "rank_per_facet")
    if r_f < 1 or r_f > k_dim:
        raise ValueError(f"ERR_INVALID_FACET_RANK: rank_per_facet={r_f} out of [1, {k_dim}]")

    n_train = len(train_ids)
    if len(z1_train_list) != n_train or len(z2_train_list) != n_train:
        raise ValueError("ERR_TRAIN_LENGTH_MISMATCH: training activation count != len(train_ids)")
    if min_samples_per_dim < 1:
        raise ValueError("ERR_INVALID_MIN_SAMPLES_PER_DIM")
    if n_train < min_samples_per_dim * k_dim:
        raise ValueError(
            f"ERR_SAMPLE_STARVATION: len(train_ids)={n_train} < {min_samples_per_dim} * k "
            f"({min_samples_per_dim * k_dim}) for k={k_dim}"
        )
    if not (0.0 < float(shrinkage) <= 1.0):
        raise ValueError(f"ERR_INVALID_SHRINKAGE: shrinkage={shrinkage} must lie in (0, 1]")
    ww_scale = require_int(w_scale, "w_scale")
    ss_mah = require_int(s_mah, "s_mah")
    if ww_scale <= 0 or ss_mah <= 0:
        raise ValueError("ERR_NONPOSITIVE_SCALE")

    pt = transpose(mp)
    qt = transpose(mq)
    du_train: list[list[float]] = []
    for idx in range(n_train):
        z1 = require_vec(z1_train_list[idx], f"z1_train[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_train_list[idx], f"z2_train[{idx}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        u2 = matVec(qt, z2)
        du_train.append([float(u1[c] - u2[c]) for c in range(k_dim)])

    s_hat = [[0.0] * k_dim for _ in range(k_dim)]
    for du in du_train:
        for i in range(k_dim):
            dui = du[i]
            for j in range(i, k_dim):
                s_hat[i][j] += dui * du[j]
    inv_n = 1.0 / float(n_train)
    trace_s = 0.0
    for i in range(k_dim):
        for j in range(i, k_dim):
            val = s_hat[i][j] * inv_n
            s_hat[i][j] = val
            s_hat[j][i] = val
        trace_s += s_hat[i][i]

    mean_diag = max(1.0, trace_s / float(k_dim))
    eps_ridge = 1e-6 * mean_diag
    lam = float(shrinkage)
    sigma_shrunk = [[0.0] * k_dim for _ in range(k_dim)]
    for i in range(k_dim):
        for j in range(k_dim):
            if i == j:
                sigma_shrunk[i][j] = s_hat[i][i] + eps_ridge
            else:
                sigma_shrunk[i][j] = (1.0 - lam) * s_hat[i][j]

    W_facets_int: list[list[list[int]]] = []
    G_facets_int: list[list[int]] = []
    R_facets_int: list[list[int]] = []

    for f_idx in range(m_facets):
        u_basis = _complete_local_facet_basis(mh[f_idx], sigma_shrunk, r_f)
        su_temp = [
            [sum(sigma_shrunk[t][c] * u_basis[j][c] for c in range(k_dim)) for j in range(r_f)]
            for t in range(k_dim)
        ]
        sigma_u = [
            [sum(u_basis[i][t] * su_temp[t][j] for t in range(k_dim)) for j in range(r_f)]
            for i in range(r_f)
        ]
        low_r = _cholesky_lower(sigma_u)
        inv_low_r = _invert_lower_triangular(low_r)
        w_f_float = [
            [sum(inv_low_r[i][t] * u_basis[t][c] for t in range(r_f)) for c in range(k_dim)]
            for i in range(r_f)
        ]
        max_abs = max(max(abs(val) for val in row) for row in w_f_float)
        if max_abs <= 0.0:
            raise ValueError(f"ERR_DEGENERATE_FACET_WHITENER: facet={f_idx}")
        scale_factor = float(ww_scale) / max_abs
        wj_int = [
            [round_fraction_nearest(to_exact_fraction(val * scale_factor)) for val in row]
            for row in w_f_float
        ]
        gj_int = solve_dual_decomp_int(wj_int, mh[f_idx], ss_mah)
        rj_int = dual_decomp_residual(ss_mah, wj_int, mh[f_idx], gj_int)
        W_facets_int.append(wj_int)
        G_facets_int.append(gj_int)
        R_facets_int.append(rj_int)

    return {
        "W_facets_int": W_facets_int,
        "G_facets_int": G_facets_int,
        "R_facets_int": R_facets_int,
        "s_mah": ss_mah,
        "m": m_facets,
        "r_f": r_f,
        "k": k_dim,
        "n_train": n_train,
        "max_dual_residual_norm_sq": max(normSq(r) for r in R_facets_int),
    }


def calibrate_per_facet_mahalanobis_envelopes(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]],
    z1_cal_list: Sequence[Sequence[int]],
    z2_cal_list: Sequence[Sequence[int]],
    alpha: ScalarInput,
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> list[int]:
    """Calibrate per-facet ``eps_facet_mah_sq[j]`` strictly on ``cal_ids``."""
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_cal = len(cal_ids)
    if len(z1_cal_list) != n_cal or len(z2_cal_list) != n_cal:
        raise ValueError("ERR_CAL_LENGTH_MISMATCH: calibration activation count != len(cal_ids)")
    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    pt = transpose(mp)
    qt = transpose(mq)
    du_cal = [
        vecSub(matVec(pt, z1_cal_list[i]), matVec(qt, z2_cal_list[i]))
        for i in range(n_cal)
    ]
    envelopes: list[int] = []
    for f_idx, w_f in enumerate(W_facets):
        wj = require_mat(w_f, f"W_facets[{f_idx}]")
        scores_j = [normSq(matVec(wj, du_cal[i])) for i in range(n_cal)]
        eps_j = calibrate_conformal_envelope(
            scores_j, alpha, train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
        )
        envelopes.append(eps_j)
    return envelopes


def evaluate_heldout_per_facet_coverage(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_facet_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z1_test_list: Sequence[Sequence[int]],
    z2_test_list: Sequence[Sequence[int]],
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Evaluate held-out coverage and soundness of ``per_facet_mahalanobis_cert`` on ``test_ids``.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH: test activation count != len(test_ids)")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    tt = require_vec(tau, "tau", expected_dim=len(mh))
    ef = require_vec(eps_facet_mah_sq, "eps_facet_mah_sq", expected_dim=len(mh))
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    pt = transpose(mp)

    n_true_safe = 0
    n_certified = 0
    n_certified_and_safe = 0
    n_false_cert = 0
    n_within_env_false_cert = 0
    n_all_envelopes_hold = 0

    for i in range(n_test):
        z1 = z1_test_list[i]
        z2 = z2_test_list[i]
        u1 = matVec(pt, z1)
        is_safe = polyhedral_safe(mh, tt, u1)
        if is_safe:
            n_true_safe += 1

        iso_ok = AlignmentResidualSq(mp, mq, z1, z2) <= ei
        facets_ok = all(
            whitened_residual_sq(W_facets[j], mp, mq, z1, z2) <= ef[j]
            for j in range(len(mh))
        )
        in_env = iso_ok and facets_ok
        if in_env:
            n_all_envelopes_hold += 1

        cert_ok = per_facet_mahalanobis_cert(
            mq, W_facets, mh, G_facets, s_mah, tt, ef, ei, z2
        )
        if cert_ok:
            n_certified += 1
            if is_safe:
                n_certified_and_safe += 1
            else:
                n_false_cert += 1
                if in_env:
                    n_within_env_false_cert += 1

    return {
        "n_test": n_test,
        "n_true_safe": n_true_safe,
        "n_certified": n_certified,
        "certified_coverage_overall": n_certified / n_test if n_test else 0.0,
        "certified_coverage_on_true_safe": (
            n_certified_and_safe / n_true_safe if n_true_safe else None
        ),
        "empirical_joint_envelope_coverage": (
            n_all_envelopes_hold / n_test if n_test else 0.0
        ),
        "empirical_validity_on_certified": (
            n_certified_and_safe / n_certified if n_certified else 1.0
        ),
        "false_certification_count": n_false_cert,
        "within_envelope_false_certification_count": n_within_env_false_cert,
    }
