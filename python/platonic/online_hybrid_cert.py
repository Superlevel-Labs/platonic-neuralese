"""Exact-rational Online Adaptive Conformal Inference (ACI), 2-tier Certified Hybrid
Latent-to-Text Routing, Active-Support ``m = 256`` Sparse SAE Cones, and Compositional
2-Stage Taylor Remainder evaluators.

Matches the Lean 4.34.1 definitions in:
  - ``Platonic.OnlineConformal`` (``errInd``, ``aciStep``, ``aciStepClamped``,
    ``aciThresholdAt``, ``aciErrorCount``, ``OnlineDualThresholds``,
    ``stepOnlineDualFirewall``, ``runOnlineDualFirewallStream``)
  - ``Platonic.HybridProtocol`` (``HybridRoute``, ``evaluateHybridBus``)
  - ``Platonic.SparseCone`` (``sparseActiveConeCert``)

``compositional_two_stage_remainder`` evaluates both sides of the theorem
``Platonic.SparseCone.compositional_two_stage_remainder_identity`` for given maps. It does not
compute the bounds of ``compositional_two_stage_taylor_remainder_bound``.

Also provides pure-stdlib train/cal helpers for active-support ``m = 256, k = 32`` sparse
ReLU SAE cone whiteners and simultaneous active/dead split-conformal envelopes
(``fit_sparse_active_sae_whiteners``), strictly enforcing ``len(train_ids) >= 5 * k``
(``ERR_SAMPLE_STARVATION``) and ``(train_ids, cal_ids, test_ids)`` disjointness
(``ERR_SPLIT_LEAKAGE``).

Uses 100% Python stdlib only (``dataclasses``, ``fractions``, ``typing``) — zero ``numpy`` or
third-party dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, NamedTuple, Sequence

from platonic.dual_shift_cert import (
    DualFirewallResult,
    evaluate_dual_firewall,
    evaluate_multislot_bus,
    fit_per_facet_mahalanobis_whiteners,
    in_span_shift_sq,
    nonlinear_remainder,
)
from platonic.firewall_cert import (
    assert_disjoint_splits,
    calibrate_conformal_envelope,
)
from platonic.mahalanobis_cert import two_term_sqrt_free_cert
from platonic.rational_cert import (
    NullResidualSq,
    ScalarInput,
    dot,
    matMul,
    matVec,
    normSq,
    require_int,
    require_mat,
    require_vec,
    to_exact_fraction,
    transpose,
    vecAdd,
    vecScale,
    vecSub,
)


# ---------------------------------------------------------------------------
# 1. Distribution-Free Integer Online Conformal Firewall (Platonic.OnlineConformal)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnlineDualThresholds:
    """Mutable-free integer threshold state matching ``Platonic.OnlineConformal.OnlineDualThresholds``."""

    eps_null_sq: int
    eps_span_sq: int
    eps_mah_sq: int

    def __post_init__(self) -> None:
        require_int(self.eps_null_sq, "eps_null_sq")
        require_int(self.eps_span_sq, "eps_span_sq")
        require_int(self.eps_mah_sq, "eps_mah_sq")
        if self.eps_null_sq < 0 or self.eps_span_sq < 0 or self.eps_mah_sq < 0:
            raise ValueError("ERR_NEGATIVE_SQ_THRESHOLD_FLOOR: squared thresholds must be >= 0")


def err_ind(theta: int, score: int) -> int:
    """Exact integer miscoverage indicator ``1 if theta < score else 0`` (``errInd``)."""
    tt = require_int(theta, "theta")
    sc = require_int(score, "score")
    return 1 if tt < sc else 0


def aci_step(gamma: int, p_alpha: int, q_alpha: int, theta: int, score: int) -> int:
    """Exact integer Adaptive Conformal Inference step (``Platonic.OnlineConformal.aciStep``).

    Computes ``theta + gamma * (q_alpha * err_ind(theta, score) - p_alpha)`` where target
    miscoverage is ``alpha = p_alpha / q_alpha``.
    """
    gg = require_int(gamma, "gamma")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")
    tt = require_int(theta, "theta")
    sc = require_int(score, "score")
    return tt + gg * (qq * err_ind(tt, sc) - pp)


def aci_step_clamped(
    theta_min: int,
    theta_max: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    theta: int,
    score: int,
) -> int:
    """Clamped integer ACI update ``min(theta_max, max(theta_min, aci_step(...)))``.

    Matches ``Platonic.OnlineConformal.aciStepClamped`` and prevents squared-norm thresholds
    from dipping below ``theta_min >= 0`` during long clean stretches.
    """
    tmin = require_int(theta_min, "theta_min")
    tmax = require_int(theta_max, "theta_max")
    if tmin > tmax:
        raise ValueError(
            f"ERR_INVALID_CLAMP_BOUNDS: theta_min ({tmin}) > theta_max ({tmax})"
        )
    raw = aci_step(gamma, p_alpha, q_alpha, theta, score)
    return min(tmax, max(tmin, raw))


def aci_threshold_at(
    theta0: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    scores: Sequence[int],
) -> int:
    """Compute unclamped ``aciThresholdAt`` after observing ``scores[0 .. T-1]``."""
    theta = require_int(theta0, "theta0")
    gg = require_int(gamma, "gamma")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")
    for idx, sc in enumerate(scores):
        s_val = require_int(sc, f"scores[{idx}]")
        theta = aci_step(gg, pp, qq, theta, s_val)
    return theta


def aci_error_count(
    theta0: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    scores: Sequence[int],
) -> int:
    """Compute cumulative unclamped miscoverage count ``aciErrorCount`` across ``scores``."""
    theta = require_int(theta0, "theta0")
    gg = require_int(gamma, "gamma")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")
    errs = 0
    for idx, sc in enumerate(scores):
        s_val = require_int(sc, f"scores[{idx}]")
        errs += err_ind(theta, s_val)
        theta = aci_step(gg, pp, qq, theta, s_val)
    return errs


def aci_run_stream(
    theta0: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    scores: Sequence[int],
    *,
    theta_min: int | None = None,
    theta_max: int | None = None,
) -> dict[str, Any]:
    """Run unclamped or clamped integer ACI over an arbitrary adversarial ``scores`` sequence."""
    cur_theta = require_int(theta0, "theta0")
    gg = require_int(gamma, "gamma")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")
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
        tmin = require_int(theta_min, "theta_min")
        tmax = require_int(theta_max, "theta_max")
        if tmin > tmax:
            raise ValueError(
                f"ERR_INVALID_CLAMP_BOUNDS: theta_min ({tmin}) > theta_max ({tmax})"
            )
    else:
        tmin = 0
        tmax = 0

    clean_scores = [require_int(sc, f"scores[{idx}]") for idx, sc in enumerate(scores)]
    thresholds_pre: list[int] = []
    thresholds_post: list[int] = []
    errors: list[int] = []

    for s_val in clean_scores:
        thresholds_pre.append(cur_theta)
        e_t = err_ind(cur_theta, s_val)
        errors.append(e_t)
        if use_clamp:
            cur_theta = aci_step_clamped(tmin, tmax, gg, pp, qq, cur_theta, s_val)
        else:
            cur_theta = aci_step(gg, pp, qq, cur_theta, s_val)
        thresholds_post.append(cur_theta)

    horizon_t = len(clean_scores)
    err_sum = sum(errors)
    return {
        "theta0": require_int(theta0, "theta0"),
        "final_theta": cur_theta,
        "thresholds_pre": thresholds_pre,
        "thresholds_post": thresholds_post,
        "errors": errors,
        "error_count": err_sum,
        "horizon_t": horizon_t,
        "empirical_error_rate": (err_sum / horizon_t) if horizon_t > 0 else 0.0,
        "clamped": use_clamp,
    }


def verify_aci_telescoping_and_bounds(
    theta0: int,
    gamma: int,
    p_alpha: int,
    q_alpha: int,
    scores: Sequence[int],
    *,
    s_min: int | None = None,
    s_max: int | None = None,
) -> dict[str, Any]:
    """Check ``aci_telescoping_identity`` and adversarial miscoverage upper/lower bounds."""
    run = aci_run_stream(theta0, gamma, p_alpha, q_alpha, scores)
    t0 = run["theta0"]
    theta_t = run["final_theta"]
    err_cnt = run["error_count"]
    horizon_t = run["horizon_t"]
    gg = require_int(gamma, "gamma")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")

    tel_lhs = theta_t - t0
    tel_rhs = gg * (qq * err_cnt - pp * horizon_t)
    out: dict[str, Any] = {
        "horizon_t": horizon_t,
        "theta0": t0,
        "theta_T": theta_t,
        "error_count": err_cnt,
        "telescoping_lhs": tel_lhs,
        "telescoping_rhs": tel_rhs,
        "telescoping_holds": tel_lhs == tel_rhs,
    }

    clean_scores = [require_int(sc, "score") for sc in scores]
    if s_max is not None:
        smax = require_int(s_max, "s_max")
        if t0 > smax or any(sc > smax for sc in clean_scores):
            raise ValueError("ERR_ACI_SMAX_VIOLATED: theta0 or score exceeds s_max")
        theta_ceil = smax + gg * (qq - pp)
        up_lhs = gg * qq * err_cnt
        up_rhs = gg * pp * horizon_t + (theta_ceil - t0)
        out["theta_upper_ceil"] = theta_ceil
        out["miscoverage_upper_lhs"] = up_lhs
        out["miscoverage_upper_rhs"] = up_rhs
        out["upper_bound_holds"] = (theta_t <= theta_ceil) and (up_lhs <= up_rhs)

    if s_min is not None:
        smin = require_int(s_min, "s_min")
        if t0 < smin or any(sc < smin for sc in clean_scores):
            raise ValueError("ERR_ACI_SMIN_VIOLATED: theta0 or score below s_min")
        theta_floor = smin - gg * pp
        lo_lhs = gg * pp * horizon_t - (t0 - theta_floor)
        lo_rhs = gg * qq * err_cnt
        out["theta_lower_floor"] = theta_floor
        out["miscoverage_lower_lhs"] = lo_lhs
        out["miscoverage_lower_rhs"] = lo_rhs
        out["lower_bound_holds"] = (theta_floor <= theta_t) and (lo_lhs <= lo_rhs)

    return out


def step_online_dual_firewall(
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
    eps_iso_sq: int,
    thresholds: OnlineDualThresholds,
    *,
    null_min: int,
    null_max: int,
    gamma_null: int,
    span_min: int,
    span_max: int,
    gamma_span: int,
    p_alpha: int,
    q_alpha: int,
    z2: Sequence[int],
    mah_score: int | None = None,
    mah_min: int = 0,
    mah_max: int = 0,
    gamma_mah: int = 0,
) -> tuple[DualFirewallResult, OnlineDualThresholds]:
    """Evaluate 4-regime ``DualShiftFirewall`` at ``thresholds`` and step via ``aci_step_clamped``.

    Without ``mah_score`` the step is that of ``Platonic.OnlineConformal.stepOnlineDualFirewall``:
    ``eps_null_sq`` and ``eps_span_sq`` are updated and ``eps_mah_sq`` stays as it is. With
    ``mah_score``, ``eps_mah_sq`` is updated too. The Lean definition has no such update.
    """
    if not isinstance(thresholds, OnlineDualThresholds):
        raise ValueError("ERR_INVALID_THRESHOLDS_TYPE: expected OnlineDualThresholds")
    n_min = require_int(null_min, "null_min")
    n_max = require_int(null_max, "null_max")
    g_null = require_int(gamma_null, "gamma_null")
    sp_min = require_int(span_min, "span_min")
    sp_max = require_int(span_max, "span_max")
    g_span = require_int(gamma_span, "gamma_span")
    pp = require_int(p_alpha, "p_alpha")
    qq = require_int(q_alpha, "q_alpha")

    if n_min < 0 or sp_min < 0:
        raise ValueError("ERR_NEGATIVE_SQ_THRESHOLD_FLOOR: null_min and span_min must be >= 0")
    if g_null <= 0 or g_span <= 0 or pp <= 0 or pp >= qq:
        raise ValueError("ERR_INVALID_ACI_PARAMS: require gamma > 0 and 0 < p_alpha < q_alpha")

    decision = evaluate_dual_firewall(
        Q,
        W,
        W_span,
        mu_span,
        h,
        g,
        s,
        s_mah,
        s_span,
        q,
        tau,
        thresholds.eps_mah_sq,
        eps_iso_sq,
        thresholds.eps_null_sq,
        thresholds.eps_span_sq,
        z2,
    )

    null_sc = NullResidualSq(s, Q, z2)
    span_sc = in_span_shift_sq(W_span, mu_span, s_span, Q, z2)
    next_null = aci_step_clamped(
        n_min, n_max, g_null, pp, qq, thresholds.eps_null_sq, null_sc
    )
    next_span = aci_step_clamped(
        sp_min, sp_max, g_span, pp, qq, thresholds.eps_span_sq, span_sc
    )

    if mah_score is not None:
        m_sc = require_int(mah_score, "mah_score")
        m_min = require_int(mah_min, "mah_min")
        m_max = require_int(mah_max, "mah_max")
        g_mah = require_int(gamma_mah, "gamma_mah")
        if m_min < 0:
            raise ValueError("ERR_NEGATIVE_SQ_THRESHOLD_FLOOR: mah_min must be >= 0")
        if g_mah <= 0:
            raise ValueError("ERR_INVALID_ACI_PARAMS: gamma_mah must be > 0 when mah_score is set")
        next_mah = aci_step_clamped(
            m_min, m_max, g_mah, pp, qq, thresholds.eps_mah_sq, m_sc
        )
    else:
        next_mah = thresholds.eps_mah_sq

    return decision, OnlineDualThresholds(
        eps_null_sq=next_null,
        eps_span_sq=next_span,
        eps_mah_sq=next_mah,
    )


def run_online_dual_firewall_stream(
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
    eps_iso_sq: int,
    init_thresholds: OnlineDualThresholds,
    *,
    null_min: int,
    null_max: int,
    gamma_null: int,
    span_min: int,
    span_max: int,
    gamma_span: int,
    p_alpha: int,
    q_alpha: int,
    z2_stream: Sequence[Sequence[int]],
    mah_scores: Sequence[int] | None = None,
    mah_min: int = 0,
    mah_max: int = 0,
    gamma_mah: int = 0,
) -> dict[str, Any]:
    """Run ``step_online_dual_firewall`` sequentially across ``z2_stream``.

    ``mah_scores[i]`` is the ``mah_score`` of step ``i``. As in the single step, only a run without
    ``mah_scores`` matches the Lean definition.
    """
    if mah_scores is not None and len(mah_scores) != len(z2_stream):
        raise ValueError("ERR_STREAM_LENGTH_MISMATCH: len(mah_scores) != len(z2_stream)")

    cur_th = init_thresholds
    decisions: list[DualFirewallResult] = []
    thresholds_trace: list[OnlineDualThresholds] = [cur_th]
    for idx, z2 in enumerate(z2_stream):
        m_sc = mah_scores[idx] if mah_scores is not None else None
        dec, cur_th = step_online_dual_firewall(
            Q,
            W,
            W_span,
            mu_span,
            h,
            g,
            s,
            s_mah,
            s_span,
            q,
            tau,
            eps_iso_sq,
            cur_th,
            null_min=null_min,
            null_max=null_max,
            gamma_null=gamma_null,
            span_min=span_min,
            span_max=span_max,
            gamma_span=gamma_span,
            p_alpha=p_alpha,
            q_alpha=q_alpha,
            z2=z2,
            mah_score=m_sc,
            mah_min=mah_min,
            mah_max=mah_max,
            gamma_mah=gamma_mah,
        )
        decisions.append(dec)
        thresholds_trace.append(cur_th)

    return {
        "decisions": decisions,
        "thresholds_trace": thresholds_trace,
        "final_thresholds": cur_th,
    }


# ---------------------------------------------------------------------------
# 2. Certified 2-Tier Hybrid Latent-to-Text Router (Platonic.HybridProtocol)
# ---------------------------------------------------------------------------


class HybridRouteResult(NamedTuple):
    """2-tier hybrid bus decision matching ``Platonic.HybridProtocol.HybridRoute``."""

    route: str
    packet: list[list[int]] | None
    fallback_tokens: list[int] | None
    halted_slot: int | None


def evaluate_hybrid_bus(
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
    fallback_tokens: Sequence[int],
    *,
    mu_span_per_slot: Sequence[Sequence[int]] | None = None,
) -> HybridRouteResult:
    """Evaluate ``L``-slot 4-regime hybrid bus (``Platonic.HybridProtocol.evaluateHybridBus``).

    Routes to ``FastLatent(packet)`` iff all ``L`` slots emit ``PassQuantized``; otherwise
    routes to ``FallbackText(fallback_tokens, first_halted_slot)``, so every input gets one of the
    two routes. The fallback output consists of the caller's ``fallback_tokens`` and the index of
    the first halted slot; it does not otherwise depend on ``z2_slots``.
    """
    fb_toks = require_vec(fallback_tokens, "fallback_tokens")
    if not fb_toks:
        raise ValueError("ERR_EMPTY_FALLBACK_TOKENS: fallback_tokens must have >= 1 token")

    tag, payload = evaluate_multislot_bus(
        Q,
        W,
        W_span,
        mu_span,
        H_slots,
        G_slots,
        s,
        s_mah,
        s_span,
        q,
        tau_slots,
        eps_mah_sq,
        eps_iso_sq,
        eps_null_sq,
        eps_span_sq,
        z2_slots,
        mu_span_per_slot=mu_span_per_slot,
    )
    if tag == "PassPacket":
        if not isinstance(payload, list):
            raise ValueError("ERR_INTERNAL_HYBRID_PACKET_TYPE")
        return HybridRouteResult(
            route="FastLatent",
            packet=payload,
            fallback_tokens=None,
            halted_slot=None,
        )
    if not isinstance(payload, int):
        raise ValueError("ERR_INTERNAL_HYBRID_SLOT_TYPE")
    return HybridRouteResult(
        route="FallbackText",
        packet=None,
        fallback_tokens=fb_toks,
        halted_slot=payload,
    )


def hybrid_route_wire_bytes(
    result: HybridRouteResult,
    *,
    bits_per_coord: int = 6,
    fallback_utf8_bytes: int | None = None,
) -> int:
    """Compute wire byte cost of ``FastLatent`` vs ``FallbackText``.

    A packet counts ``bits_per_coord`` bits per value. Every value must fit that width as a signed
    (two's complement) integer (``ERR_CODE_WIDTH_OVERFLOW``).
    """
    bpc = require_int(bits_per_coord, "bits_per_coord")
    if bpc <= 0:
        raise ValueError("ERR_NONPOSITIVE_BITS_PER_COORD")
    if result.route == "FastLatent":
        if result.packet is None:
            raise ValueError("ERR_MISSING_FAST_LATENT_PACKET")
        n_slots = len(result.packet)
        k_dim = len(result.packet[0]) if n_slots > 0 else 0
        limit = 1 << (bpc - 1)
        for s_idx, row in enumerate(result.packet):
            for val in require_vec(row, f"packet[{s_idx}]"):
                if not (-limit <= val < limit):
                    raise ValueError(
                        f"ERR_CODE_WIDTH_OVERFLOW: packet[{s_idx}] value {val} does not fit "
                        f"{bpc} signed bits"
                    )
        return (n_slots * k_dim * bpc + 7) // 8
    if result.route == "FallbackText":
        if result.fallback_tokens is None:
            raise ValueError("ERR_MISSING_FALLBACK_TOKENS")
        if fallback_utf8_bytes is not None:
            fb_b = require_int(fallback_utf8_bytes, "fallback_utf8_bytes")
            if fb_b <= 0:
                raise ValueError("ERR_NONPOSITIVE_FALLBACK_BYTES")
            return fb_b
        return 4 * len(result.fallback_tokens)
    raise ValueError(f"ERR_UNKNOWN_HYBRID_ROUTE: {result.route!r}")


# ---------------------------------------------------------------------------
# 3. Active-Support m = 256 Sparse SAE Cones & 2-Stage Curvature (Platonic.SparseCone)
# ---------------------------------------------------------------------------


def int_relu(x: int) -> int:
    """Exact integer ReLU ``max(0, x)`` matching ``Platonic.PolyhedralCert.intRelu``."""
    xv = require_int(x, "x")
    return xv if xv >= 0 else 0


def require_bool_mask(mask: Sequence[bool], name: str, expected_dim: int | None = None) -> list[bool]:
    """Validate a strict ``bool`` sequence without permissive truthy coercions."""
    if not isinstance(mask, (list, tuple)):
        raise ValueError(f"ERR_NOT_BOOL_SEQ: {name} must be a list or tuple of bool")
    out: list[bool] = []
    for idx, val in enumerate(mask):
        if not isinstance(val, bool):
            raise ValueError(f"ERR_NON_BOOL_MASK: {name}[{idx}]={val!r} is not bool")
        out.append(val)
    if expected_dim is not None and len(out) != expected_dim:
        raise ValueError(
            f"ERR_DIM_MISMATCH: len({name})={len(out)} != expected {expected_dim}"
        )
    return out


def sparse_active_cone_cert(
    active_mask: Sequence[bool],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_active_mah_sq: Sequence[int],
    eps_dead_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.SparseCone.sparseActiveConeCert`` across ``m`` SAE facets.

    Partitions ``0 .. m - 1`` via ``active_mask``:
      - Active facets (``active_mask[j] is True``): certifies lower bound
        ``tau[j] <= dot(H[j], P^T z1)`` using ``eps_active_mah_sq[j]``.
      - Inactive / dead ReLU facets (``active_mask[j] is False``): certifies dead-feature
        suppression ``intRelu(dot(H[j], P^T z1) - tau[j]) == 0`` (i.e. ``dot(H[j], P^T z1) <= tau[j]``)
        via ``deficit = tau[j] - dot(H[j], Q^T z2) >= 0`` and ``eps_dead_mah_sq[j]``.

    The check reads ``z2`` only. These statements about ``z1`` hold under two hypotheses on the
    pair ``(z1, z2)`` that the check cannot establish: ``normSq(P^T z1 - Q^T z2) <= eps_iso_sq``,
    and for every facet ``normSq(W_facets[j] (P^T z1 - Q^T z2))`` is at most
    ``eps_active_mah_sq[j]`` (active) or ``eps_dead_mah_sq[j]`` (inactive).
    """
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    mh = require_mat(H, "H")
    m_facets = len(mh)

    amask = require_bool_mask(active_mask, "active_mask", expected_dim=m_facets)
    if not isinstance(W_facets, (list, tuple)) or len(W_facets) != m_facets:
        raise ValueError(f"ERR_DIM_MISMATCH: len(W_facets) != len(H)={m_facets}")
    if not isinstance(G_facets, (list, tuple)) or len(G_facets) != m_facets:
        raise ValueError(f"ERR_DIM_MISMATCH: len(G_facets) != len(H)={m_facets}")

    tt = require_vec(tau, "tau", expected_dim=m_facets)
    e_act = require_vec(eps_active_mah_sq, "eps_active_mah_sq", expected_dim=m_facets)
    e_dead = require_vec(eps_dead_mah_sq, "eps_dead_mah_sq", expected_dim=m_facets)
    ss_mah = require_int(s_mah, "s_mah")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if ss_mah <= 0:
        return False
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
        r_hj = vecSub(vecScale(ss_mah, mh[j]), matVec(transpose(mw_list[j]), mg_list[j]))
        margin_signed = (
            dot(mh[j], u2) - tt[j] if amask[j] else tt[j] - dot(mh[j], u2)
        )
        eps_j = e_act[j] if amask[j] else e_dead[j]
        if margin_signed < 0:
            return False
        if not two_term_sqrt_free_cert(
            normSq(mg_list[j]) * eps_j,
            normSq(r_hj) * ei,
            ss_mah * margin_signed,
        ):
            return False
    return True


def compositional_two_stage_remainder(
    f1_fn: Callable[[list[int]], Sequence[int]],
    f2_fn: Callable[[list[int]], Sequence[int]],
    J1: Sequence[Sequence[int]],
    J2: Sequence[Sequence[int]],
    z0: Sequence[int],
    delta0: Sequence[int],
) -> dict[str, Any]:
    """Compute exact 2-stage remainder decomposition ``r_comp == matVec(J2, r1) + r2``."""
    mj1 = require_mat(J1, "J1")
    mj2 = require_mat(J2, "J2")
    if not mj1 or not mj1[0] or not mj2 or not mj2[0]:
        raise ValueError("ERR_EMPTY_MAT: J1 and J2 must be non-empty")
    d0 = len(mj1[0])
    d1 = len(mj1)
    if len(mj2[0]) != d1:
        raise ValueError(f"ERR_DIM_MISMATCH: J2 cols ({len(mj2[0])}) != J1 rows ({d1})")

    zz0 = require_vec(z0, "z0", expected_dim=d0)
    dd0 = require_vec(delta0, "delta0", expected_dim=d0)

    z1_base = require_vec(f1_fn(list(zz0)), "f1(z0)", expected_dim=d1)
    z1_step = require_vec(f1_fn(vecAdd(zz0, dd0)), "f1(z0 + delta0)", expected_dim=d1)
    delta1 = vecSub(z1_step, z1_base)

    r1 = nonlinear_remainder(f1_fn, mj1, zz0, dd0)
    r2 = nonlinear_remainder(f2_fn, mj2, z1_base, delta1)

    j_comp = matMul(mj2, mj1)
    r_comp = nonlinear_remainder(lambda v: f2_fn(list(f1_fn(v))), j_comp, zz0, dd0)
    rhs_decomp = vecAdd(matVec(mj2, r1), r2)

    return {
        "r1": r1,
        "r2": r2,
        "r_comp": r_comp,
        "j2_r1_plus_r2": rhs_decomp,
        "identity_holds": r_comp == rhs_decomp,
    }


def fit_sparse_active_sae_whiteners(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1_train_list: Sequence[Sequence[int]],
    z2_train_list: Sequence[Sequence[int]],
    z1_cal_list: Sequence[Sequence[int]],
    z2_cal_list: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    active_mask: Sequence[bool],
    *,
    alpha: ScalarInput = Fraction(1, 10),
    rank_per_facet: int = 1,
    shrinkage: float = 0.15,
    w_scale: int = 2_000,
    s_mah: int = 2_000_000,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Fit rank-``r_f`` whiteners on ``train`` and calibrate active/dead envelopes on ``cal``.

    Steps:
      1. Fits ``W_facets_int`` and ``G_facets_int`` on ``train_ids`` only (``ERR_SPLIT_LEAKAGE``
         when the splits overlap, ``ERR_SAMPLE_STARVATION`` when
         ``len(train_ids) < min_samples_per_dim * k``).
      2. Partitions ``0 .. m - 1`` by ``active_mask`` into ``S_act`` and ``S_dead``, splits the
         miscoverage budget as ``alpha_act + alpha_dead = alpha`` (all of ``alpha`` goes to one
         group when the other is empty), and computes on ``cal_ids`` one split-conformal quantile
         of the largest normalized score over ``S_act`` and one over ``S_dead``.

    Why two groups: a per-facet Bonferroni level ``alpha / m`` has no split-conformal quantile
    when ``n_cal`` is small. For ``m = 256``, ``alpha = 0.10`` and ``n_cal = 40`` the required
    rank is ``ceil(41 * (1 - 0.10 / 256)) = 41 > 40``; the result field
    ``naive_m_way_bonferroni_feasible`` records whether that rank exists.

    What the two quantiles give: if calibration and test items are exchangeable and
    ``active_mask`` does not depend on them, then with probability at least ``1 - alpha`` the
    whitened residual ``normSq(W_j (P^T z1 - Q^T z2))`` of a new item is at most
    ``eps_active_mah_sq[j]`` for every ``j`` in ``S_act`` and at most ``eps_dead_mah_sq[j]`` for
    every ``j`` in ``S_dead`` (a union bound over the two groups). ``eps_iso_sq`` is a separate
    quantile at level ``alpha``, so a statement that also covers the isotropic envelope needs
    one more union bound.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)

    mh = require_mat(H, "H")
    m_facets = len(mh)
    amask = require_bool_mask(active_mask, "active_mask", expected_dim=m_facets)

    fit = fit_per_facet_mahalanobis_whiteners(
        P,
        Q,
        z1_train_list,
        z2_train_list,
        mh,
        rank_per_facet=rank_per_facet,
        shrinkage=shrinkage,
        w_scale=w_scale,
        s_mah=s_mah,
        min_samples_per_dim=min_samples_per_dim,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    W_facets_int = fit["W_facets_int"]
    G_facets_int = fit["G_facets_int"]
    R_facets_int = fit["R_facets_int"]

    n_cal = len(cal_ids)
    if len(z1_cal_list) != n_cal or len(z2_cal_list) != n_cal:
        raise ValueError("ERR_CAL_LENGTH_MISMATCH: calibration activation count != len(cal_ids)")
    alpha_f = to_exact_fraction(alpha)
    if not (Fraction(0) < alpha_f < Fraction(1)):
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha} must lie in (0, 1)")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    pt = transpose(mp)
    qt = transpose(mq)

    # Compute train-only per-facet scale floor so normalized supremum scores are commensurate
    n_train = len(train_ids)
    du_train = [
        vecSub(matVec(pt, z1_train_list[i]), matVec(qt, z2_train_list[i]))
        for i in range(n_train)
    ]
    norm_scale = 1_000_000
    train_facet_scales: list[int] = []
    for j in range(m_facets):
        wj = W_facets_int[j]
        mean_sq = sum(normSq(matVec(wj, du_train[i])) for i in range(n_train)) // max(1, n_train)
        train_facet_scales.append(max(1, mean_sq))

    du_cal = [
        vecSub(matVec(pt, z1_cal_list[i]), matVec(qt, z2_cal_list[i]))
        for i in range(n_cal)
    ]
    iso_cal_scores = [normSq(du_cal[i]) for i in range(n_cal)]

    active_idx = [j for j, is_act in enumerate(amask) if is_act]
    dead_idx = [j for j, is_act in enumerate(amask) if not is_act]

    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den

    if active_idx and dead_idx:
        cand_dead = alpha_f / 4
        dead_k_num = (n_cal + 1) * (cand_dead.denominator - cand_dead.numerator)
        if _ceil_div(dead_k_num, cand_dead.denominator) <= n_cal:
            alpha_act = (alpha_f * 3) / 4
            alpha_dead = cand_dead
        else:
            alpha_act = alpha_f / 2
            alpha_dead = alpha_f / 2
    else:
        alpha_act = alpha_f
        alpha_dead = alpha_f

    if active_idx:
        sup_act_scores = [
            max(
                _ceil_div(norm_scale * normSq(matVec(W_facets_int[j], du_cal[i])), train_facet_scales[j])
                for j in active_idx
            )
            for i in range(n_cal)
        ]
        q_act_norm = calibrate_conformal_envelope(
            sup_act_scores,
            alpha_act,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
    else:
        q_act_norm = 0

    if dead_idx:
        sup_dead_scores = [
            max(
                _ceil_div(norm_scale * normSq(matVec(W_facets_int[j], du_cal[i])), train_facet_scales[j])
                for j in dead_idx
            )
            for i in range(n_cal)
        ]
        q_dead_norm = calibrate_conformal_envelope(
            sup_dead_scores,
            alpha_dead,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
    else:
        q_dead_norm = 0

    # Uniform m-way simultaneous baseline (all m facets pooled at alpha)
    sup_all_scores = [
        max(
            _ceil_div(norm_scale * normSq(matVec(W_facets_int[j], du_cal[i])), train_facet_scales[j])
            for j in range(m_facets)
        )
        for i in range(n_cal)
    ]
    q_uniform_all_norm = calibrate_conformal_envelope(
        sup_all_scores,
        alpha_f,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )

    eps_iso_sq = calibrate_conformal_envelope(
        iso_cal_scores,
        alpha_f,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )

    eps_active_mah_sq = [
        _ceil_div(q_act_norm * train_facet_scales[j], norm_scale) for j in range(m_facets)
    ]
    eps_dead_mah_sq = [
        _ceil_div(q_dead_norm * train_facet_scales[j], norm_scale) for j in range(m_facets)
    ]
    eps_uniform_mah_sq = [
        _ceil_div(q_uniform_all_norm * train_facet_scales[j], norm_scale)
        for j in range(m_facets)
    ]

    # Check whether naive m-way Bonferroni alpha / m is even representable at N_cal
    bonf_alpha = alpha_f / m_facets
    bonf_k_num = (n_cal + 1) * (bonf_alpha.denominator - bonf_alpha.numerator)
    bonf_k_idx = _ceil_div(bonf_k_num, bonf_alpha.denominator)
    bonferroni_feasible = bonf_k_idx <= n_cal

    return {
        "W_facets_int": W_facets_int,
        "G_facets_int": G_facets_int,
        "R_facets_int": R_facets_int,
        "s_mah": fit["s_mah"],
        "m": m_facets,
        "n_active_facets": len(active_idx),
        "n_dead_facets": len(dead_idx),
        "r_f": fit["r_f"],
        "k": fit["k"],
        "n_train": fit["n_train"],
        "n_cal": n_cal,
        "eps_iso_sq": eps_iso_sq,
        "eps_active_mah_sq": eps_active_mah_sq,
        "eps_dead_mah_sq": eps_dead_mah_sq,
        "eps_uniform_mah_sq": eps_uniform_mah_sq,
        "q_act_norm": q_act_norm,
        "q_dead_norm": q_dead_norm,
        "q_uniform_all_norm": q_uniform_all_norm,
        "naive_m_way_bonferroni_k_idx": bonf_k_idx,
        "naive_m_way_bonferroni_feasible": bonferroni_feasible,
    }


def evaluate_heldout_sparse_active_coverage(
    active_mask: Sequence[bool],
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    W_facets: Sequence[Sequence[Sequence[int]]],
    H: Sequence[Sequence[int]],
    G_facets: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_active_mah_sq: Sequence[int],
    eps_dead_mah_sq: Sequence[int],
    eps_iso_sq: int,
    z1_test_list: Sequence[Sequence[int]],
    z2_test_list: Sequence[Sequence[int]],
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Evaluate held-out coverage and soundness of ``sparse_active_cone_cert`` on ``test_ids``.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH: test activation count != len(test_ids)")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    m_facets = len(mh)
    amask = require_bool_mask(active_mask, "active_mask", expected_dim=m_facets)
    tt = require_vec(tau, "tau", expected_dim=m_facets)
    e_act = require_vec(eps_active_mah_sq, "eps_active_mah_sq", expected_dim=m_facets)
    e_dead = require_vec(eps_dead_mah_sq, "eps_dead_mah_sq", expected_dim=m_facets)
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    pt = transpose(mp)
    qt = transpose(mq)
    mw_checked = [
        require_mat(W_facets[j], f"W_facets[{j}]", expected_cols=len(mq[0]))
        for j in range(m_facets)
    ]

    n_true_safe = 0
    n_certified = 0
    n_certified_and_safe = 0
    n_false_cert = 0
    n_within_env_false_cert = 0
    n_all_envelopes_hold = 0

    for i in range(n_test):
        z1 = require_vec(z1_test_list[i], f"z1_test[{i}]", expected_dim=len(mp))
        z2 = require_vec(z2_test_list[i], f"z2_test[{i}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        u2 = matVec(qt, z2)
        du = vecSub(u1, u2)
        is_safe = all(
            (tt[j] <= dot(mh[j], u1)) if amask[j] else (int_relu(dot(mh[j], u1) - tt[j]) == 0)
            for j in range(m_facets)
        )
        if is_safe:
            n_true_safe += 1

        iso_ok = normSq(du) <= ei
        facets_ok = all(
            normSq(matVec(mw_checked[j], du))
            <= (e_act[j] if amask[j] else e_dead[j])
            for j in range(m_facets)
        )
        in_env = iso_ok and facets_ok
        if in_env:
            n_all_envelopes_hold += 1

        cert_ok = sparse_active_cone_cert(
            amask, mq, W_facets, mh, G_facets, s_mah, tt, e_act, e_dead, ei, z2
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
