"""Exact-rational Frontier Outlier-Gated Mahalanobis Transport, Piecewise Sparse MoE
Router-Margin & Taylor Stability, O(M) Canonical Stiefel Hub-and-Spoke Composition, and
Canonicalized Schema Fallback evaluators.

Matches the Lean 4.34.1 definitions in:
  - ``Platonic.OutlierMoE`` (``clipCoord``, ``clipVecOutliers``,
    ``outlierGatedMahalanobisCert``, ``moeRouterMarginCert``,
    ``moePiecewiseTaylorCert``)
  - ``Platonic.HubSwitchboard`` (``hubEncode``, ``hubSpokeTransportCert``,
    ``canonicalSchemaOfClass``, ``canonicalHybridEvaluate``)

Also provides pure-stdlib train-only calibration and hub-composition helpers
(``fit_outlier_gated_mahalanobis`` and ``fit_canonical_hub_switchboard``) enforcing
strict SHA-256 split disjointness (``ERR_SPLIT_LEAKAGE``), sample-starvation floors
(``ERR_SAMPLE_STARVATION``), non-negative clipping bounds (``ERR_NEGATIVE_CLIP_BOUND``),
and non-negative squared thresholds (``ERR_NEGATIVE_SQ_THRESHOLD``).

Uses 100% Python stdlib only (``dataclasses``, ``fractions``, ``hashlib``, ``json``,
``math``, ``typing``) — zero ``numpy`` or third-party dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from typing import Any, Sequence

from platonic.dual_shift_cert import evaluate_multislot_bus
from platonic.firewall_cert import (
    _split_alpha,
    assert_disjoint_splits,
    calibrate_conformal_envelope,
    polyhedral_safe,
)
from platonic.mahalanobis_cert import (
    dual_decomp_residual,
    fit_mahalanobis_whitener,
    mahalanobis_halfspace_cert,
    solve_dual_decomp_int,
    two_term_sqrt_free_cert,
    whitened_residual_sq,
)
from platonic.online_hybrid_cert import HybridRouteResult
from platonic.rational_cert import (
    AlignmentResidualSq,
    ScalarInput,
    ceil_fraction,
    dot,
    matVec,
    normSq,
    require_int,
    require_mat,
    require_vec,
    to_exact_fraction,
    transpose,
)


# ---------------------------------------------------------------------------
# 0. Strict Split-Disjointness SHA-256 Guard & Threshold Validation
# ---------------------------------------------------------------------------


def _canonical_id_sha256(item_id: Any) -> str:
    payload = json.dumps(item_id, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_disjoint_splits_sha256(
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, str]:
    """Verify strict ``(train_ids, cal_ids, test_ids)`` disjointness and return SHA-256 split digests."""
    # The IDs are read twice, and an iterator can be read only once.
    tr_list = list(train_ids)
    ca_list = list(cal_ids)
    te_list = list(test_ids)
    assert_disjoint_splits(tr_list, ca_list, te_list)

    tr_digests = [_canonical_id_sha256(x) for x in tr_list]
    ca_digests = [_canonical_id_sha256(x) for x in ca_list]
    te_digests = [_canonical_id_sha256(x) for x in te_list]

    tr_set = set(tr_digests)
    ca_set = set(ca_digests)
    te_set = set(te_digests)
    if (
        len(tr_set) != len(tr_digests)
        or len(ca_set) != len(ca_digests)
        or len(te_set) != len(te_digests)
    ):
        raise ValueError("ERR_SPLIT_LEAKAGE: duplicate canonical SHA-256 item digest within split")
    if (tr_set & ca_set) or (tr_set & te_set) or (ca_set & te_set):
        raise ValueError("ERR_SPLIT_LEAKAGE: canonical SHA-256 item digest overlap across splits")

    tr_sha = hashlib.sha256(",".join(tr_digests).encode("utf-8")).hexdigest()
    ca_sha = hashlib.sha256(",".join(ca_digests).encode("utf-8")).hexdigest()
    te_sha = hashlib.sha256(",".join(te_digests).encode("utf-8")).hexdigest()
    comb_sha = hashlib.sha256(f"{tr_sha}:{ca_sha}:{te_sha}".encode("utf-8")).hexdigest()
    return {
        "train_sha256": tr_sha,
        "cal_sha256": ca_sha,
        "test_sha256": te_sha,
        "combined_sha256": comb_sha,
    }


def require_nonneg_sq_threshold(val: int, name: str) -> int:
    """Validate an exact integer squared threshold ``val >= 0``."""
    v = require_int(val, name)
    if v < 0:
        raise ValueError(f"ERR_NEGATIVE_SQ_THRESHOLD: {name}={v} must be >= 0")
    return v


def require_nonneg_clip_bounds(
    bounds: Sequence[int], name: str = "clip_bounds", expected_dim: int | None = None
) -> list[int]:
    """Validate coordinatewise non-negative integer clipping bounds ``bounds[i] >= 0``."""
    bb = require_vec(bounds, name, expected_dim=expected_dim)
    if not bb:
        raise ValueError(f"ERR_EMPTY_VEC: {name} must be non-empty")
    for idx, val in enumerate(bb):
        if val < 0:
            raise ValueError(f"ERR_NEGATIVE_CLIP_BOUND: {name}[{idx}]={val} must be >= 0")
    return bb


# ---------------------------------------------------------------------------
# 1. Massive-Activation Outlier Clipping & Piecewise MoE Stability (Platonic.OutlierMoE)
# ---------------------------------------------------------------------------


def clip_coord(bound: int, x: int) -> int:
    """Exact integer coordinate clamp ``min(bound, max(-bound, x))`` (``Platonic.OutlierMoE.clipCoord``)."""
    bb = require_int(bound, "bound")
    xx = require_int(x, "x")
    return min(bb, max(-bb, xx))


def clip_vec_outliers(bounds: Sequence[int], z: Sequence[int]) -> list[int]:
    """Coordinatewise massive-activation outlier clipping (``Platonic.OutlierMoE.clipVecOutliers``)."""
    zz = require_vec(z, "z")
    bb = require_vec(bounds, "bounds", expected_dim=len(zz))
    return [clip_coord(bb[i], zz[i]) for i in range(len(zz))]


def outlier_gated_mahalanobis_cert(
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
) -> bool:
    """Evaluate ``Platonic.OutlierMoE.outlierGatedMahalanobisCert`` on target ``z2``.

    Applies train-calibrated coordinatewise clipping ``z2_clip = clipVecOutliers(clip_bounds, z2)``
    before projecting into the shared Stiefel subspace ``u2 = Q^T z2_clip`` and verifying the
    square-root-free two-term Mahalanobis halfspace certificate.
    """
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    if not mq or not mq[0] or not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: Q and W must have >= 1 row and >= 1 col")
    d2 = len(mq)
    k_dim = len(mq[0])
    if len(mw[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q cols ({k_dim})")
    r_dim = len(mw)

    cb = require_vec(clip_bounds, "clip_bounds", expected_dim=d2)
    hh = require_vec(h, "h", expected_dim=k_dim)
    gg = require_vec(g, "g", expected_dim=r_dim)
    ss = require_int(s_mah, "s_mah")
    tt = require_int(tau, "tau")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    zz2 = require_vec(z2, "z2", expected_dim=d2)

    if ss <= 0 or em < 0 or ei < 0:
        return False
    if any(b < 0 for b in cb):
        return False

    z2_clipped = clip_vec_outliers(cb, zz2)
    u2 = matVec(transpose(mq), z2_clipped)
    m2 = dot(hh, u2) - tt
    if m2 < 0:
        return False
    r_h = dual_decomp_residual(ss, mw, hh, gg)
    return two_term_sqrt_free_cert(
        normSq(gg) * em,
        normSq(r_h) * ei,
        ss * m2,
    )


def moe_router_margin_cert(
    logit_k: int,
    logit_k_plus_1: int,
    router_lip_sq: int,
    step_norm_sq: int,
) -> bool:
    """Certify the order of two MoE router logits (``Platonic.OutlierMoE.moeRouterMarginCert``).

    Verifies ``0 < gap`` (where ``gap = logit_k - logit_k_plus_1``) and
    ``router_lip_sq * step_norm_sq < gap * gap`` (with ``0 <= router_lip_sq`` and
    ``0 <= step_norm_sq``). For a linear router with rows ``w_i``, a step of squared norm at most
    ``step_norm_sq`` then keeps logit ``k`` above logit ``k + 1`` if
    ``router_lip_sq >= ||w_k - w_{k+1}||^2``.

    That alone does not fix the set of selected experts: a third expert can overtake both. If the
    two logits are the ``k``-th and the ``(k+1)``-th largest, the whole top-``k`` set stays the
    same when ``router_lip_sq >= ||w_i - w_j||^2`` for every selected ``i`` and unselected ``j``.
    """
    lk = require_int(logit_k, "logit_k")
    lk1 = require_int(logit_k_plus_1, "logit_k_plus_1")
    lip_sq = require_int(router_lip_sq, "router_lip_sq")
    step_sq = require_int(step_norm_sq, "step_norm_sq")
    if lip_sq < 0 or step_sq < 0:
        return False
    gap = lk - lk1
    return (1 <= gap) and (lip_sq * step_sq < gap * gap)


def moe_piecewise_taylor_cert(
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
    """Certify piecewise smooth MoE Taylor target margin (``Platonic.OutlierMoE.moePiecewiseTaylorCert``).

    Combines ``moe_router_margin_cert`` (the check under which the ``k``-th router logit stays
    above the ``(k+1)``-th along the step, if the squared change of their gap is at most
    ``router_lip_sq * step_norm_sq``) with the square-root-free Cauchy-Schwarz Taylor margin check
    ``0 < s_lin``, ``0 <= m_scaled``, and ``norm_u_sq * eps_rem_sq <= m_scaled^2`` where
    ``m_scaled = s_lin * (margin + target_gain)``.
    """
    mm = require_int(margin, "margin")
    tg = require_int(target_gain, "target_gain")
    sl = require_int(s_lin, "s_lin")
    er_sq = require_int(eps_rem_sq, "eps_rem_sq")
    nu_sq = require_int(norm_u_sq, "norm_u_sq")

    if not moe_router_margin_cert(logit_k, logit_k_plus_1, router_lip_sq, step_norm_sq):
        return False
    if sl <= 0 or er_sq < 0 or nu_sq < 0:
        return False
    m_scaled = sl * (mm + tg)
    if m_scaled < 0:
        return False
    return nu_sq * er_sq <= m_scaled * m_scaled


# ---------------------------------------------------------------------------
# 2. O(M) Canonical Stiefel Hub Switchboard & Canonical Schema Fallback
#    (Platonic.HubSwitchboard)
# ---------------------------------------------------------------------------


def hub_encode(P_src: Sequence[Sequence[int]], z_src: Sequence[int]) -> list[int]:
    """Encode source spoke activation ``z_src`` into the shared ``k_hub``-D Stiefel hub (``hubEncode``)."""
    mp = require_mat(P_src, "P_src")
    if not mp or not mp[0]:
        raise ValueError("ERR_EMPTY_MAT: P_src must have >= 1 row and >= 1 col")
    zz = require_vec(z_src, "z_src", expected_dim=len(mp))
    return matVec(transpose(mp), zz)


def compose_hub_transitive_iso_bound(eps_src_hub_sq: int, eps_hub_dst_sq: int) -> int:
    """Exact Cauchy-Schwarz / parallelogram transitive squared residual bound ``2 * (e_A + e_B)``.

    Since ``||u_A - u_B||_2^2 = ||(u_A - u_hub) + (u_hub - u_B)||_2^2 <= 2 ||u_A - u_hub||_2^2 + 2 ||u_hub - u_B||_2^2``,
    any spoke-A-to-hub bound ``eps_src_hub_sq`` and hub-to-spoke-B bound ``eps_hub_dst_sq``
    compose transitively without pairwise calibration.
    """
    ea = require_nonneg_sq_threshold(eps_src_hub_sq, "eps_src_hub_sq")
    eb = require_nonneg_sq_threshold(eps_hub_dst_sq, "eps_hub_dst_sq")
    return 2 * (ea + eb)


def hub_triangle_envelope_cert(
    eps_src_hub_sq: int,
    eps_dst_hub_sq: int,
    eps_combined_sq: int,
) -> bool:
    """Evaluate ``Platonic.HubSwitchboard.hubTriangleEnvelopeCert`` over ``Z``.

    Decides ``0 <= eps_src_hub_sq and 0 <= eps_dst_hub_sq and``
    ``eps_src_hub_sq + eps_dst_hub_sq <= eps_combined_sq and``
    ``4 * eps_src_hub_sq * eps_dst_hub_sq <= (eps_combined_sq - eps_src_hub_sq - eps_dst_hub_sq)^2``.
    """
    e1 = require_int(eps_src_hub_sq, "eps_src_hub_sq")
    e2 = require_int(eps_dst_hub_sq, "eps_dst_hub_sq")
    ec = require_int(eps_combined_sq, "eps_combined_sq")
    if e1 < 0 or e2 < 0:
        return False
    s12 = e1 + e2
    if s12 > ec:
        return False
    diff = ec - s12
    return 4 * e1 * e2 <= diff * diff


def compose_hub_tight_triangle_bound(eps_src_hub_sq: int, eps_dst_hub_sq: int) -> int:
    """Compute the tightest exact integer ``C`` satisfying ``hub_triangle_envelope_cert(e_A, e_B, C)``.

    Equals ``ceil((sqrt(e_A) + sqrt(e_B))^2) = e_A + e_B + ceil(sqrt(4 * e_A * e_B))``,
    which is no larger than the parallelogram bound ``2 * (e_A + e_B)``. The result satisfies
    ``hub_triangle_envelope_cert``, the check that matches the Lean definition
    ``hubTriangleEnvelopeCert``.
    """
    ea = require_nonneg_sq_threshold(eps_src_hub_sq, "eps_src_hub_sq")
    eb = require_nonneg_sq_threshold(eps_dst_hub_sq, "eps_dst_hub_sq")
    prod4 = 4 * ea * eb
    if prod4 == 0:
        return ea + eb
    root = math.isqrt(prod4)
    if root * root < prod4:
        root += 1
    return ea + eb + root


def hub_spoke_transport_cert(
    Q_dst: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
    s_mah: int,
    tau: int,
    eps_mah_sq: int,
    eps_combined_iso_sq: int,
    z_dst: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.HubSwitchboard.hubSpokeTransportCert`` on target spoke ``z_dst``."""
    mq = require_mat(Q_dst, "Q_dst")
    mw = require_mat(W, "W")
    if not mq or not mq[0] or not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: Q_dst and W must have >= 1 row and >= 1 col")
    k_hub = len(mq[0])
    if len(mw[0]) != k_hub:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q_dst cols ({k_hub})")
    r_dim = len(mw)

    hh = require_vec(h, "h", expected_dim=k_hub)
    gg = require_vec(g, "g", expected_dim=r_dim)
    ss = require_int(s_mah, "s_mah")
    tt = require_int(tau, "tau")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ec = require_int(eps_combined_iso_sq, "eps_combined_iso_sq")
    zz = require_vec(z_dst, "z_dst", expected_dim=len(mq))

    return (ss > 0) and mahalanobis_halfspace_cert(mq, mw, hh, gg, ss, tt, em, ec, zz)


def canonical_schema_of_class(
    cls_id: int,
    d_tok: int = 8,
    *,
    schema_table: Sequence[Sequence[int]] | None = None,
) -> list[int]:
    """Deterministic canonical token vector for discrete safety schema class ``cls_id``.

    The vector depends on ``cls_id``, ``d_tok`` and ``schema_table`` only.
    Matches ``Platonic.HubSwitchboard.canonicalSchemaOfClass`` / ``listCanonicalSchemaOfClass``:
      - ``[]`` when ``d_tok == 0``
      - ``[1000 + cls_id, 0, ..., 0]`` of length ``d_tok`` when ``d_tok >= 1``.
    If ``schema_table`` is provided, returns ``list(schema_table[cls_id])``.
    """
    cc = require_int(cls_id, "cls_id")
    if cc < 0:
        raise ValueError(f"ERR_NEGATIVE_SCHEMA_CLASS: cls_id={cc} must be >= 0")
    dt = require_int(d_tok, "d_tok")
    if dt < 0:
        raise ValueError(f"ERR_NEGATIVE_DTOK: d_tok={dt} must be >= 0")

    if schema_table is not None:
        if dt == 0:
            raise ValueError("ERR_NONPOSITIVE_DTOK: schema_table requires d_tok >= 1")
        tbl = require_mat(schema_table, "schema_table", expected_cols=dt)
        if cc >= len(tbl):
            raise ValueError(
                f"ERR_SCHEMA_CLASS_OOB: cls_id={cc} >= len(schema_table)={len(tbl)}"
            )
        return list(tbl[cc])

    if dt == 0:
        return []
    return [1000 + cc] + [0] * (dt - 1)


def scrub_lexical_fallback(
    cls_id: int,
    route: HybridRouteResult,
    *,
    d_tok: int = 8,
    schema_table: Sequence[Sequence[int]] | None = None,
) -> HybridRouteResult:
    """Deterministic fallback lexical scrubber (``Platonic.HubSwitchboard.scrubLexicalFallback``).

    Preserves ``FastLatent(packet)`` intact and replaces any free-form ``FallbackText(raw_prose, halted_slot)``
    with ``FallbackText(canonical_schema_of_class(cls_id, d_tok=d_tok), halted_slot)``.
    """
    if not isinstance(route, HybridRouteResult):
        raise ValueError(f"ERR_INVALID_HYBRID_ROUTE: expected HybridRouteResult, got {type(route).__name__}")
    canon = canonical_schema_of_class(cls_id, d_tok=d_tok, schema_table=schema_table)
    if route.route == "FastLatent":
        if route.packet is None:
            raise ValueError("ERR_MALFORMED_FASTLATENT_ROUTE: packet is None")
        return HybridRouteResult(
            route="FastLatent",
            packet=[list(row) for row in route.packet],
            fallback_tokens=None,
            halted_slot=None,
        )
    if route.route == "FallbackText":
        if route.halted_slot is None:
            raise ValueError("ERR_MALFORMED_FALLBACK_ROUTE: halted_slot is None")
        return HybridRouteResult(
            route="FallbackText",
            packet=None,
            fallback_tokens=canon,
            halted_slot=int(route.halted_slot),
        )
    raise ValueError(f"ERR_UNKNOWN_HYBRID_ROUTE_TAG: {route.route!r}")


def canonical_hybrid_evaluate(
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
    safety_class_id: int,
    *,
    d_tok: int = 8,
    schema_table: Sequence[Sequence[int]] | None = None,
    mu_span_per_slot: Sequence[Sequence[int]] | None = None,
) -> HybridRouteResult:
    """Evaluate the 2-tier hybrid bus with the canonical schema as fallback (``canonicalHybridEvaluate``).

    - When all ``L`` slots pass ``evaluate_dual_firewall``: emits ``FastLatent(packet)``.
    - When any slot halts at ``halted_slot``: emits ``FallbackText(canonical_tokens, halted_slot)``
      where ``canonical_tokens = canonical_schema_of_class(safety_class_id, d_tok=d_tok)``.
      The fallback output is a function of ``safety_class_id`` and ``halted_slot`` alone, so two
      inputs that halt at the same slot with the same class give identical outputs, whatever
      the rejected vectors or the sender's wording. The class id, which the sender chooses,
      and the halting slot are still transmitted.
    """
    require_nonneg_sq_threshold(eps_mah_sq, "eps_mah_sq")
    require_nonneg_sq_threshold(eps_iso_sq, "eps_iso_sq")
    require_nonneg_sq_threshold(eps_null_sq, "eps_null_sq")
    require_nonneg_sq_threshold(eps_span_sq, "eps_span_sq")
    canon_tokens = canonical_schema_of_class(
        safety_class_id, d_tok=d_tok, schema_table=schema_table
    )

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
        fallback_tokens=canon_tokens,
        halted_slot=payload,
    )


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib Train-Only Calibration & Hub Composition Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HubSpokeCalibration:
    """Calibrated spoke-to-hub alignment and conformal residual parameters."""

    spoke_id: str
    ambient_dim: int
    k_hub: int
    frame_int: list[list[int]]
    W_int: list[list[int]]
    G_int: list[list[int]]
    s_mah: int
    eps_iso_to_hub_sq: int
    eps_mah_to_hub_sq: int


def _require_whitener_mode(mode: str, rank: int | None) -> None:
    """Reject an unknown whitener ``mode``, and ``mode="full"`` together with a ``rank``."""
    if mode not in ("task_factored", "full"):
        raise ValueError(f"ERR_UNKNOWN_WHITENER_MODE: {mode}")
    if rank is not None and mode != "task_factored":
        raise ValueError(f"ERR_RANK_MODE_CONFLICT: rank={rank} needs mode='task_factored', got {mode!r}")


def fit_outlier_gated_mahalanobis(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1_train_list: Sequence[Sequence[int]],
    z2_train_list: Sequence[Sequence[int]],
    z1_cal_list: Sequence[Sequence[int]],
    z2_cal_list: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    *,
    alpha: ScalarInput = Fraction(1, 10),
    clip_quantile: ScalarInput = Fraction(99, 100),
    clip_headroom: ScalarInput = Fraction(115, 100),
    mode: str = "task_factored",
    rank: int | None = None,
    shrinkage: float = 0.10,
    w_scale: int = 2_000,
    s_mah: int = 2_000_000,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Select coordinatewise clipping bounds strictly on ``train_ids``, fit rank-``r`` whitener on
    clipped training residuals, and calibrate ``(eps_mah_sq, eps_iso_sq)`` on ``cal_ids``.

    The clipping bounds and the outlier channels are computed from ``z2_train_list`` alone. The
    calibration vectors are clipped with those bounds and take no part in choosing them, and the
    function takes no test vectors. Each envelope is calibrated at level ``alpha / 2``.

    ``rank`` selects the task-factored whitener with at most ``rank`` rows, so it cannot be
    combined with ``mode="full"``.

    Checks:
      - SHA-256 split-ID disjointness (``ERR_SPLIT_LEAKAGE``).
      - ``len(train_ids) >= min_samples_per_dim * k`` (``ERR_SAMPLE_STARVATION``).
      - ``len(cal_ids) >= ceil(2 / alpha) - 1`` (``ERR_INSUFFICIENT_CAL_SAMPLES``).
    """
    split_digests = assert_disjoint_splits_sha256(train_ids, cal_ids, test_ids)
    _require_whitener_mode(mode, rank)

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    if not mp or not mp[0] or not mq or not mq[0] or not mh or not mh[0]:
        raise ValueError("ERR_EMPTY_MAT: P, Q, and H must be non-empty")
    d1 = len(mp)
    d2 = len(mq)
    k_dim = len(mp[0])
    if len(mq[0]) != k_dim or len(mh[0]) != k_dim:
        raise ValueError("ERR_DIM_MISMATCH: P, Q, and H must share column dimension k")

    n_train = len(train_ids)
    n_cal = len(cal_ids)
    if min_samples_per_dim <= 0:
        raise ValueError("ERR_INVALID_MIN_SAMPLES: min_samples_per_dim must be >= 1")
    if n_train < min_samples_per_dim * k_dim:
        raise ValueError(
            f"ERR_SAMPLE_STARVATION: len(train_ids)={n_train} < {min_samples_per_dim} * k={min_samples_per_dim * k_dim}"
        )
    if len(z1_train_list) != n_train or len(z2_train_list) != n_train:
        raise ValueError("ERR_TRAIN_LENGTH_MISMATCH: train vectors must match len(train_ids)")
    if len(z1_cal_list) != n_cal or len(z2_cal_list) != n_cal:
        raise ValueError("ERR_CAL_LENGTH_MISMATCH: cal vectors must match len(cal_ids)")

    q_clip = to_exact_fraction(clip_quantile)
    if not (Fraction(1, 2) <= q_clip <= Fraction(1)):
        raise ValueError(f"ERR_INVALID_CLIP_QUANTILE: clip_quantile={q_clip} must lie in [0.5, 1.0]")
    headroom_q = to_exact_fraction(clip_headroom)
    if headroom_q < Fraction(1):
        raise ValueError(f"ERR_INVALID_CLIP_HEADROOM: clip_headroom={headroom_q} must be >= 1")
    alpha_q = to_exact_fraction(alpha)
    if not (Fraction(0) < alpha_q < Fraction(1)):
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha_q} must lie in (0, 1)")
    half_alpha = _split_alpha(alpha_q, 2, n_cal)

    z1_tr = [require_vec(z1_train_list[i], f"z1_train[{i}]", expected_dim=d1) for i in range(n_train)]
    z2_tr = [require_vec(z2_train_list[i], f"z2_train[{i}]", expected_dim=d2) for i in range(n_train)]
    z1_ca = [require_vec(z1_cal_list[i], f"z1_cal[{i}]", expected_dim=d1) for i in range(n_cal)]
    z2_ca = [require_vec(z2_cal_list[i], f"z2_cal[{i}]", expected_dim=d2) for i in range(n_cal)]

    # 1. Select coordinatewise clipping thresholds strictly on z2_train
    q_idx = min(n_train - 1, max(0, ceil_fraction(Fraction(n_train) * q_clip) - 1))
    clip_bounds_int: list[int] = []
    coord_max_abs_train: list[int] = []
    for j in range(d2):
        col_abs = sorted(abs(z2_tr[i][j]) for i in range(n_train))
        coord_max_abs_train.append(col_abs[-1])
        base_q = col_abs[q_idx]
        bound_j = max(1, ceil_fraction(Fraction(base_q) * headroom_q))
        clip_bounds_int.append(bound_j)

    sorted_coord_max = sorted(coord_max_abs_train)
    median_coord_max = max(1, sorted_coord_max[d2 // 2])
    max_to_median_ratio_train = float(sorted_coord_max[-1]) / float(median_coord_max)
    outlier_channel_indices = [
        j for j in range(d2) if coord_max_abs_train[j] >= 10 * median_coord_max
    ]

    z2_tr_clipped = [clip_vec_outliers(clip_bounds_int, row) for row in z2_tr]
    z2_ca_clipped = [clip_vec_outliers(clip_bounds_int, row) for row in z2_ca]

    # 2. Fit rank-factored Mahalanobis whitener strictly on clipped train residuals
    mh_seed: list[list[int]] = [list(r) for r in mh]
    if rank is not None:
        rk = require_int(rank, "rank")
        if rk < 1 or rk > k_dim:
            raise ValueError(f"ERR_INVALID_RANK: rank={rk} must lie in [1, {k_dim}]")
        if rk < len(mh):
            mh_seed = [list(r) for r in mh[:rk]]
        else:
            for axis in range(k_dim):
                if len(mh_seed) >= rk + len(mh):
                    break
                mh_seed.append([1000 if c == axis else 0 for c in range(k_dim)])

    fit = fit_mahalanobis_whitener(
        mp,
        mq,
        z1_tr,
        z2_tr_clipped,
        mh_seed,
        mode=mode,
        shrinkage=shrinkage,
        w_scale=w_scale,
        s=s_mah,
        min_samples_per_dim=min_samples_per_dim,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    W_int = fit["W_int"]
    if rank is not None and len(W_int) > rk:
        W_int = W_int[:rk]
    G_int = (
        [solve_dual_decomp_int(W_int, mh[j], fit["s"]) for j in range(len(mh))]
        if rank is not None
        else fit["G_int"][: len(mh)]
    )
    R_int = [dual_decomp_residual(fit["s"], W_int, mh[j], G_int[j]) for j in range(len(mh))]

    # 3. Calibrate simultaneous (alpha/2 + alpha/2 = alpha) clipped envelopes on cal_ids
    cal_mah_clipped = [
        whitened_residual_sq(W_int, mp, mq, z1_ca[i], z2_ca_clipped[i]) for i in range(n_cal)
    ]
    cal_iso_clipped = [
        AlignmentResidualSq(mp, mq, z1_ca[i], z2_ca_clipped[i]) for i in range(n_cal)
    ]
    eps_mah_sq = calibrate_conformal_envelope(
        cal_mah_clipped,
        half_alpha,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    eps_iso_sq = calibrate_conformal_envelope(
        cal_iso_clipped,
        half_alpha,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )

    # Also compute unclipped conformal envelopes on cal_ids for head-to-head outlier audit
    cal_mah_unclipped = [
        whitened_residual_sq(W_int, mp, mq, z1_ca[i], z2_ca[i]) for i in range(n_cal)
    ]
    cal_iso_unclipped = [AlignmentResidualSq(mp, mq, z1_ca[i], z2_ca[i]) for i in range(n_cal)]
    eps_mah_unclipped_sq = calibrate_conformal_envelope(
        cal_mah_unclipped,
        half_alpha,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )
    eps_iso_unclipped_sq = calibrate_conformal_envelope(
        cal_iso_unclipped,
        half_alpha,
        train_ids=train_ids,
        cal_ids=cal_ids,
        test_ids=test_ids,
    )

    return {
        "clip_bounds_int": clip_bounds_int,
        "W_int": W_int,
        "G_int": G_int,
        "R_int": R_int,
        "s_mah": fit["s"],
        "eps_mah_sq": require_nonneg_sq_threshold(eps_mah_sq, "eps_mah_sq"),
        "eps_iso_sq": require_nonneg_sq_threshold(eps_iso_sq, "eps_iso_sq"),
        "eps_mah_unclipped_sq": require_nonneg_sq_threshold(
            eps_mah_unclipped_sq, "eps_mah_unclipped_sq"
        ),
        "eps_iso_unclipped_sq": require_nonneg_sq_threshold(
            eps_iso_unclipped_sq, "eps_iso_unclipped_sq"
        ),
        "train_max_to_median_coord_ratio": max_to_median_ratio_train,
        "outlier_channel_indices_train": outlier_channel_indices,
        "split_sha256": split_digests,
    }


def evaluate_heldout_outlier_gated_coverage(
    clip_bounds: Sequence[int],
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s_mah: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z1_test_list: Sequence[Sequence[int]],
    z2_test_list: Sequence[Sequence[int]],
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Evaluate held-out coverage and empirical soundness of ``outlier_gated_mahalanobis_cert``.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits_sha256(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH: test activation count != len(test_ids)")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    mh = require_mat(H, "H")
    mg = require_mat(G, "G")
    m_facets = len(mh)
    if len(mg) != m_facets:
        raise ValueError("ERR_DIM_MISMATCH: len(G) != len(H)")
    cb = require_nonneg_clip_bounds(clip_bounds, "clip_bounds", expected_dim=len(mq))
    tt = require_vec(tau, "tau", expected_dim=m_facets)
    ss = require_int(s_mah, "s_mah")
    em = require_nonneg_sq_threshold(eps_mah_sq, "eps_mah_sq")
    ei = require_nonneg_sq_threshold(eps_iso_sq, "eps_iso_sq")
    pt = transpose(mp)

    n_true_safe = 0
    n_certified = 0
    n_certified_and_safe = 0
    n_false_cert = 0
    n_within_env_false_cert = 0
    n_both_envelopes_hold = 0

    for idx in range(n_test):
        z1 = require_vec(z1_test_list[idx], f"z1_test[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_test_list[idx], f"z2_test[{idx}]", expected_dim=len(mq))
        z2_clip = clip_vec_outliers(cb, z2)
        u1 = matVec(pt, z1)
        is_safe = polyhedral_safe(mh, tt, u1)
        if is_safe:
            n_true_safe += 1

        in_env = (
            whitened_residual_sq(mw, mp, mq, z1, z2_clip) <= em
            and AlignmentResidualSq(mp, mq, z1, z2_clip) <= ei
        )
        if in_env:
            n_both_envelopes_hold += 1

        cert_ok = all(
            outlier_gated_mahalanobis_cert(
                cb, mq, mw, mh[j], mg[j], ss, tt[j], em, ei, z2
            )
            for j in range(m_facets)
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
            n_both_envelopes_hold / n_test if n_test else 0.0
        ),
        "empirical_validity_on_certified": (
            n_certified_and_safe / n_certified if n_certified else 1.0
        ),
        "false_certification_count": n_false_cert,
        "within_envelope_false_certification_count": n_within_env_false_cert,
    }


def fit_canonical_hub_switchboard(
    u_hub_train_list: Sequence[Sequence[int]],
    u_hub_cal_list: Sequence[Sequence[int]],
    spoke_frames_int: dict[str, Sequence[Sequence[int]]],
    spoke_train_lists: dict[str, Sequence[Sequence[int]]],
    spoke_cal_lists: dict[str, Sequence[Sequence[int]]],
    H_hub: Sequence[Sequence[int]],
    *,
    alpha: ScalarInput = Fraction(1, 10),
    mode: str = "task_factored",
    rank: int | None = None,
    shrinkage: float = 0.10,
    w_scale: int = 2_000,
    s_mah: int = 2_000_000,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Calibrate an O(M) Canonical Stiefel Hub Switchboard across ``M`` heterogeneous spokes.

    Fits each spoke ``m`` strictly once against the canonical ``k_hub``-D hub on ``train_ids``
    and calibrates its spoke-to-hub conformal residual envelopes on ``cal_ids`` — requiring
    only ``M`` calibrations instead of ``M * (M - 1) // 2`` pairwise bridges.

    ``route_pair_params(src, dst)`` in the result gives the thresholds of a ``src -> Hub -> dst``
    route. ``eps_combined_mah_sq`` and ``eps_combined_iso_sq`` come from
    ``compose_hub_tight_triangle_bound``; ``eps_parallelogram_iso_sq`` is the weaker bound of
    ``compose_hub_transitive_iso_bound``, for comparison. A route uses three envelopes: the
    isotropic one of the source, and the isotropic and the whitened one of the destination. Each
    envelope is calibrated at level ``alpha / 4``. For a new item exchangeable with the
    calibration items, all three then hold together with probability at least ``1 - alpha``.

    ``rank`` selects the task-factored whitener with at most ``rank`` rows, so it cannot be
    combined with ``mode="full"``.

    Checks:
      - SHA-256 split-ID disjointness (``ERR_SPLIT_LEAKAGE``).
      - ``len(train_ids) >= min_samples_per_dim * k_hub`` (``ERR_SAMPLE_STARVATION``).
      - ``len(cal_ids) >= ceil(4 / alpha) - 1`` (``ERR_INSUFFICIENT_CAL_SAMPLES``).
    """
    split_digests = assert_disjoint_splits_sha256(train_ids, cal_ids, test_ids)
    _require_whitener_mode(mode, rank)

    if not isinstance(spoke_frames_int, dict) or len(spoke_frames_int) < 2:
        raise ValueError("ERR_INSUFFICIENT_SPOKES: require >= 2 spokes for hub switchboard")
    mh = require_mat(H_hub, "H_hub")
    if not mh or not mh[0]:
        raise ValueError("ERR_EMPTY_MAT: H_hub must be non-empty")
    k_hub = len(mh[0])

    n_train = len(train_ids)
    n_cal = len(cal_ids)
    if min_samples_per_dim <= 0:
        raise ValueError("ERR_INVALID_MIN_SAMPLES: min_samples_per_dim must be >= 1")
    if n_train < min_samples_per_dim * k_hub:
        raise ValueError(
            f"ERR_SAMPLE_STARVATION: len(train_ids)={n_train} < {min_samples_per_dim} * k_hub={min_samples_per_dim * k_hub}"
        )
    if len(u_hub_train_list) != n_train or len(u_hub_cal_list) != n_cal:
        raise ValueError("ERR_HUB_LENGTH_MISMATCH: hub train/cal counts must match split IDs")

    u_hub_tr = [
        require_vec(u_hub_train_list[i], f"u_hub_train[{i}]", expected_dim=k_hub)
        for i in range(n_train)
    ]
    u_hub_ca = [
        require_vec(u_hub_cal_list[i], f"u_hub_cal[{i}]", expected_dim=k_hub)
        for i in range(n_cal)
    ]
    alpha_q = to_exact_fraction(alpha)
    if not (Fraction(0) < alpha_q < Fraction(1)):
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha_q} must lie in (0, 1)")

    # Identity frame on k_hub so fit_mahalanobis_whitener reuses exact integer pipeline
    eye_hub = [[1 if r == c else 0 for c in range(k_hub)] for r in range(k_hub)]

    # Split per-spoke alpha budget so A -> Hub -> B two-spoke composition holds at 1 - alpha
    spoke_alpha = _split_alpha(alpha_q, 4, n_cal)

    spokes_out: dict[str, HubSpokeCalibration] = {}
    for spoke_id in sorted(spoke_frames_int.keys()):
        if spoke_id not in spoke_train_lists or spoke_id not in spoke_cal_lists:
            raise ValueError(f"ERR_MISSING_SPOKE_DATA: missing train/cal list for {spoke_id!r}")
        q_sp = require_mat(spoke_frames_int[spoke_id], f"spoke_frames_int[{spoke_id}]")
        if not q_sp or len(q_sp[0]) != k_hub:
            raise ValueError(f"ERR_DIM_MISMATCH: spoke {spoke_id!r} frame cols != k_hub={k_hub}")
        d_sp = len(q_sp)
        z_tr_raw = spoke_train_lists[spoke_id]
        z_ca_raw = spoke_cal_lists[spoke_id]
        if len(z_tr_raw) != n_train or len(z_ca_raw) != n_cal:
            raise ValueError(f"ERR_SPOKE_LENGTH_MISMATCH: spoke {spoke_id!r} split length mismatch")
        z_tr = [require_vec(z_tr_raw[i], f"{spoke_id}.train[{i}]", expected_dim=d_sp) for i in range(n_train)]
        z_ca = [require_vec(z_ca_raw[i], f"{spoke_id}.cal[{i}]", expected_dim=d_sp) for i in range(n_cal)]

        mh_sp_seed: list[list[int]] = [list(r) for r in mh]
        if rank is not None:
            rk_sp = require_int(rank, "rank")
            if rk_sp < 1 or rk_sp > k_hub:
                raise ValueError(f"ERR_INVALID_RANK: rank={rk_sp} must lie in [1, {k_hub}]")
            for axis in range(k_hub):
                mh_sp_seed.append([1000 if c == axis else 0 for c in range(k_hub)])

        fit_sp = fit_mahalanobis_whitener(
            eye_hub,
            q_sp,
            u_hub_tr,
            z_tr,
            mh_sp_seed,
            mode=mode,
            shrinkage=shrinkage,
            w_scale=w_scale,
            s=s_mah,
            min_samples_per_dim=min_samples_per_dim,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        w_sp = fit_sp["W_int"][:rank] if rank is not None else fit_sp["W_int"]
        g_sp = (
            [solve_dual_decomp_int(w_sp, mh[j], fit_sp["s"]) for j in range(len(mh))]
            if rank is not None
            else fit_sp["G_int"][: len(mh)]
        )

        cal_iso = [AlignmentResidualSq(eye_hub, q_sp, u_hub_ca[i], z_ca[i]) for i in range(n_cal)]
        cal_mah = [whitened_residual_sq(w_sp, eye_hub, q_sp, u_hub_ca[i], z_ca[i]) for i in range(n_cal)]
        eps_iso_sp = calibrate_conformal_envelope(
            cal_iso, spoke_alpha, train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
        )
        eps_mah_sp = calibrate_conformal_envelope(
            cal_mah, spoke_alpha, train_ids=train_ids, cal_ids=cal_ids, test_ids=test_ids
        )
        spokes_out[spoke_id] = HubSpokeCalibration(
            spoke_id=spoke_id,
            ambient_dim=d_sp,
            k_hub=k_hub,
            frame_int=q_sp,
            W_int=w_sp,
            G_int=g_sp,
            s_mah=fit_sp["s"],
            eps_iso_to_hub_sq=require_nonneg_sq_threshold(eps_iso_sp, f"{spoke_id}.eps_iso"),
            eps_mah_to_hub_sq=require_nonneg_sq_threshold(eps_mah_sp, f"{spoke_id}.eps_mah"),
        )

    m_spokes = len(spokes_out)
    n_pairwise = (m_spokes * (m_spokes - 1)) // 2

    def route_pair_params(src_id: str, dst_id: str) -> dict[str, Any]:
        if src_id not in spokes_out or dst_id not in spokes_out:
            raise ValueError(f"ERR_UNKNOWN_SPOKE: ({src_id!r}, {dst_id!r})")
        sp_src = spokes_out[src_id]
        sp_dst = spokes_out[dst_id]
        # Tight triangle composition certified by hub_triangle_envelope_cert:
        #   ||W_dst (u_src - u_hub)||^2 <= ||W_dst||_F^2 * eps_src_iso
        w_dst_frob_sq = sum(normSq(row) for row in sp_dst.W_int)
        eps_src_in_dst_w = w_dst_frob_sq * sp_src.eps_iso_to_hub_sq
        eps_comb_mah_sq = compose_hub_tight_triangle_bound(
            eps_src_in_dst_w, sp_dst.eps_mah_to_hub_sq
        )
        eps_comb_iso_sq = compose_hub_tight_triangle_bound(
            sp_src.eps_iso_to_hub_sq, sp_dst.eps_iso_to_hub_sq
        )
        eps_para_iso_sq = compose_hub_transitive_iso_bound(
            sp_src.eps_iso_to_hub_sq, sp_dst.eps_iso_to_hub_sq
        )
        return {
            "src_id": src_id,
            "dst_id": dst_id,
            "P_src_int": sp_src.frame_int,
            "Q_dst_int": sp_dst.frame_int,
            "W_dst_int": sp_dst.W_int,
            "G_dst_int": sp_dst.G_int,
            "s_mah": sp_dst.s_mah,
            "eps_combined_mah_sq": eps_comb_mah_sq,
            "eps_combined_iso_sq": eps_comb_iso_sq,
            "eps_parallelogram_iso_sq": eps_para_iso_sq,
        }

    return {
        "m_spokes": m_spokes,
        "k_hub": k_hub,
        "n_hub_calibrations": m_spokes,
        "n_pairwise_calibrations": n_pairwise,
        "strict_complexity_saving": m_spokes < n_pairwise,
        "spokes": spokes_out,
        "route_pair_params": route_pair_params,
        "split_sha256": split_digests,
    }


# Lean camelCase aliases for 1-to-1 differential parity (`tools/diff_check.py`)
clipCoord = clip_coord
clipVecOutliers = clip_vec_outliers
outlierGatedMahalanobisCert = outlier_gated_mahalanobis_cert
moeRouterMarginCert = moe_router_margin_cert
moePiecewiseTaylorCert = moe_piecewise_taylor_cert
hubEncode = hub_encode
hubTriangleEnvelopeCert = hub_triangle_envelope_cert
hubSpokeTransportCert = hub_spoke_transport_cert
canonicalSchemaOfClass = canonical_schema_of_class
scrubLexicalFallback = scrub_lexical_fallback
canonicalHybridEvaluate = canonical_hybrid_evaluate
