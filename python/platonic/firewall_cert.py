"""Exact-rational polyhedral, overcomplete SAE cone, and quantized firewall certificates.

Matches the Lean 4.34.1 definitions in:
  - ``Platonic.PolyhedralCert`` (``intRelu``, ``PolyhedralSafe``, ``singlePassHalfspaceCert``,
    ``polyhedralCert``, ``saeEncode``, ``saeActiveFeatureCert``, ``saeDeadFeatureCert``)
  - ``Platonic.QuantizedFirewall`` (``projectSubspace``, ``quantizeCoord``, ``quantizeVec``,
    ``FirewallDecision``, ``evaluateFirewall``)

Also provides strict split-conformal quantile calibration (``calibrate_conformal_envelope``)
with deterministic ``ERR_SPLIT_LEAKAGE`` enforcement across ``(train, cal, test)`` indices.

Uses 100% Python stdlib only (``fractions``, ``typing``) — zero ``numpy`` or third-party dependencies.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Any, Sequence, Union

from platonic.rational_cert import (
    AlignmentResidualSq,
    NullResidualSq,
    ScalarInput,
    ceil_fraction,
    dot,
    l1Norm,
    matVec,
    normSq,
    require_int,
    require_mat,
    require_vec,
    to_exact_fraction,
    transpose,
    vecScale,
)

FirewallResult = tuple[str, Union[list[int], None]]


# ---------------------------------------------------------------------------
# Exact Lean Int.ediv & lattice quantization (Platonic/QuantizedFirewall.lean)
# ---------------------------------------------------------------------------


def ediv_int(x: int, q: int) -> int:
    """Exact Euclidean integer division ``floor(x / q)`` for ``q > 0``.

    Matches Lean 4.34.1 ``Int.ediv`` and Rust ``i64::div_euclid(q)`` for ``q > 0``:
      ``ediv_int(-1, 4) == -1``, ``ediv_int(-4, 4) == -1``, ``ediv_int(-5, 4) == -2``.
    """
    xx = require_int(x, "x")
    qq = require_int(q, "q")
    if qq <= 0:
        raise ValueError(f"ERR_INVALID_STEP: quantization step q={qq} must be > 0")
    return xx // qq


def project_subspace(Q: Sequence[Sequence[int]], z: Sequence[int]) -> list[int]:
    """Project ambient latent vector ``z : Vec d`` onto ``Q^T z : Vec k``."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    zz = require_vec(z, "z", expected_dim=len(mq))
    return matVec(transpose(mq), zz)


def quantize_coord(q: int, x: int) -> int:
    """Single-coordinate Euclidean lattice quantizer ``floor(x / q)`` (``q > 0``)."""
    return ediv_int(x, q)


def quantize_vec(q: int, u: Sequence[int]) -> list[int]:
    """Coordinatewise Euclidean lattice quantizer ``[floor(u_i / q)]`` (``q > 0``)."""
    qq = require_int(q, "q")
    if qq <= 0:
        raise ValueError(f"ERR_INVALID_STEP: quantization step q={qq} must be > 0")
    uu = require_vec(u, "u")
    return [val // qq for val in uu]


# ---------------------------------------------------------------------------
# Single-pass polyhedral & overcomplete SAE cones (Platonic/PolyhedralCert.lean)
# ---------------------------------------------------------------------------


def int_relu(x: int) -> int:
    """Exact integer ReLU ``max(0, x)`` matching ``Platonic.PolyhedralCert.intRelu``."""
    xx = require_int(x, "x")
    return xx if 0 <= xx else 0


def polyhedral_safe(
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    u: Sequence[int],
) -> bool:
    """Check ``PolyhedralSafe H tau u`` (``forall r < m, tau[r] <= (H u)[r]``)."""
    mh = require_mat(H, "H")
    m = len(mh)
    tt = require_vec(tau, "tau", expected_dim=m)
    uu = require_vec(u, "u")
    if m == 0:
        return True
    if len(mh[0]) != len(uu):
        raise ValueError(
            f"ERR_DIM_MISMATCH: H cols ({len(mh[0])}) != u dim ({len(uu)})"
        )
    hu = matVec(mh, uu)
    return all(tt[r] <= hu[r] for r in range(m))


def single_pass_halfspace_cert(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    tau: int,
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.PolyhedralCert.singlePassHalfspaceCert`` on target ``z2`` alone."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k = len(mq[0])
    hh = require_vec(h, "h", expected_dim=k)
    tt = require_int(tau, "tau")
    eps_sq = require_int(eps_align_sq, "eps_align_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    m2 = dot(hh, u2) - tt
    return (0 <= m2) and (normSq(hh) * eps_sq <= m2 * m2)


def polyhedral_cert(
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.PolyhedralCert.polyhedralCert`` across all ``m`` facets on ``z2``."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k = len(mq[0])
    mh = require_mat(H, "H")
    m = len(mh)
    tt = require_vec(tau, "tau", expected_dim=m)
    eps_sq = require_int(eps_align_sq, "eps_align_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if m == 0:
        return True
    if len(mh[0]) != k:
        raise ValueError(f"ERR_DIM_MISMATCH: H cols ({len(mh[0])}) != Q cols ({k})")

    u2 = matVec(transpose(mq), zz2)
    for r in range(m):
        mr = dot(mh[r], u2) - tt[r]
        if not (0 <= mr and normSq(mh[r]) * eps_sq <= mr * mr):
            return False
    return True


def sae_encode(
    D: Sequence[Sequence[int]],
    bias: Sequence[int],
    u: Sequence[int],
) -> list[int]:
    """Evaluate ``Platonic.PolyhedralCert.saeEncode``: ``[max(0, (D u)[r] - bias[r])]``."""
    md = require_mat(D, "D")
    m = len(md)
    bb = require_vec(bias, "bias", expected_dim=m)
    uu = require_vec(u, "u")
    if m == 0:
        return []
    if len(md[0]) != len(uu):
        raise ValueError(
            f"ERR_DIM_MISMATCH: D cols ({len(md[0])}) != u dim ({len(uu)})"
        )
    du = matVec(md, uu)
    return [int_relu(du[r] - bb[r]) for r in range(m)]


def sae_active_feature_cert(
    Q: Sequence[Sequence[int]],
    D: Sequence[Sequence[int]],
    bias: Sequence[int],
    r: int,
    lb: int,
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.PolyhedralCert.saeActiveFeatureCert`` for feature index ``r``."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k = len(mq[0])
    md = require_mat(D, "D", expected_cols=k)
    m = len(md)
    bb = require_vec(bias, "bias", expected_dim=m)
    rr = require_int(r, "r")
    if rr < 0 or rr >= m:
        raise ValueError(f"ERR_FEATURE_INDEX_OOB: r={rr} out of [0, {m})")
    lower = require_int(lb, "lb")
    eps_sq = require_int(eps_align_sq, "eps_align_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    excess = dot(md[rr], u2) - bb[rr] - lower
    return (0 <= lower) and (0 <= excess) and (normSq(md[rr]) * eps_sq <= excess * excess)


def sae_dead_feature_cert(
    Q: Sequence[Sequence[int]],
    D: Sequence[Sequence[int]],
    bias: Sequence[int],
    r: int,
    eps_align_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.PolyhedralCert.saeDeadFeatureCert`` for feature index ``r``."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k = len(mq[0])
    md = require_mat(D, "D", expected_cols=k)
    m = len(md)
    bb = require_vec(bias, "bias", expected_dim=m)
    rr = require_int(r, "r")
    if rr < 0 or rr >= m:
        raise ValueError(f"ERR_FEATURE_INDEX_OOB: r={rr} out of [0, {m})")
    eps_sq = require_int(eps_align_sq, "eps_align_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    deficit = bb[rr] - dot(md[rr], u2)
    return (0 <= deficit) and (normSq(md[rr]) * eps_sq <= deficit * deficit)


def sae_feature_certs(
    Q: Sequence[Sequence[int]],
    D: Sequence[Sequence[int]],
    bias: Sequence[int],
    active_lbs: Sequence[int],
    eps_align_sq: int,
    z2: Sequence[int],
) -> dict[str, Any]:
    """Batch-evaluate active and dead SAE feature certificates across all ``m`` features."""
    md = require_mat(D, "D")
    m = len(md)
    lbs = require_vec(active_lbs, "active_lbs", expected_dim=m)
    active_flags = [
        sae_active_feature_cert(Q, md, bias, r, lbs[r], eps_align_sq, z2)
        for r in range(m)
    ]
    dead_flags = [
        sae_dead_feature_cert(Q, md, bias, r, eps_align_sq, z2)
        for r in range(m)
    ]
    return {
        "m": m,
        "active_flags": active_flags,
        "dead_flags": dead_flags,
        "certified_active_indices": [r for r, ok in enumerate(active_flags) if ok],
        "certified_dead_indices": [r for r, ok in enumerate(dead_flags) if ok],
    }


# ---------------------------------------------------------------------------
# 3-Way Quantized Concept-Subspace Firewall (Platonic/QuantizedFirewall.lean)
# ---------------------------------------------------------------------------


def evaluate_firewall(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    s: int,
    q: int,
    tau: int,
    eps_align_sq: int,
    eps_null_sq: int,
    z2: Sequence[int],
) -> FirewallResult:
    """Evaluate ``Platonic.QuantizedFirewall.evaluateFirewall`` bit-for-bit.

    Returns one of:
      - ``("PassQuantized", code)`` where ``code == [ediv_int(u2_i, q) for u2_i in Q^T z2]``
      - ``("AbstainMargin", None)``
      - ``("RejectNullAnomaly", None)``
    """
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k = len(mq[0])
    hh = require_vec(h, "h", expected_dim=k)
    ss = require_int(s, "s")
    qq = require_int(q, "q")
    tt = require_int(tau, "tau")
    eps_a = require_int(eps_align_sq, "eps_align_sq")
    eps_n = require_int(eps_null_sq, "eps_null_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    null_res_sq = NullResidualSq(ss, mq, zz2)
    if not (null_res_sq <= eps_n):
        return ("RejectNullAnomaly", None)

    if qq <= 0:
        return ("AbstainMargin", None)

    u2 = matVec(transpose(mq), zz2)
    code = [val // qq for val in u2]
    m_eff = dot(hh, vecScale(qq, code)) - qq * l1Norm(hh) - tt
    if 0 <= m_eff and normSq(hh) * eps_a <= m_eff * m_eff:
        return ("PassQuantized", code)
    return ("AbstainMargin", None)


# ---------------------------------------------------------------------------
# Strict Split-Conformal Calibration & Held-Out Coverage Accounting
# ---------------------------------------------------------------------------


def assert_disjoint_splits(
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> None:
    """Verify non-empty splits with zero duplicate IDs and zero cross-split overlap."""
    tr_list = list(train_ids)
    ca_list = list(cal_ids)
    te_list = list(test_ids)
    if not tr_list or not ca_list or not te_list:
        raise ValueError(
            f"ERR_EMPTY_SPLIT: len(train)={len(tr_list)}, len(cal)={len(ca_list)}, len(test)={len(te_list)}"
        )

    tr_set = set(tr_list)
    ca_set = set(ca_list)
    te_set = set(te_list)
    if len(tr_set) != len(tr_list) or len(ca_set) != len(ca_list) or len(te_set) != len(te_list):
        raise ValueError("ERR_SPLIT_LEAKAGE: duplicate item IDs within a split")

    overlap_tc = tr_set & ca_set
    overlap_tt = tr_set & te_set
    overlap_ct = ca_set & te_set
    if overlap_tc or overlap_tt or overlap_ct:
        raise ValueError(
            "ERR_SPLIT_LEAKAGE: overlapping IDs across train/cal/test "
            f"(train&cal={len(overlap_tc)}, train&test={len(overlap_tt)}, cal&test={len(overlap_ct)})"
        )


def calibrate_conformal_envelope(
    cal_residuals: Sequence[int],
    alpha: ScalarInput,
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> int:
    """Compute the exact finite-sample split-conformal residual threshold ``q_{1-alpha}``.

    Enforces strict ``train / cal / test`` index disjointness (``ERR_SPLIT_LEAKAGE``) and
    exact rational rank arithmetic ``k_conf = ceil((n_cal + 1) * (1 - alpha))``.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)

    n_cal = len(cal_ids)
    if len(cal_residuals) != n_cal:
        raise ValueError(
            f"ERR_CAL_LENGTH_MISMATCH: len(cal_residuals)={len(cal_residuals)} != len(cal_ids)={n_cal}"
        )
    res_list = [require_int(r, f"cal_residuals[{idx}]") for idx, r in enumerate(cal_residuals)]
    for idx, val in enumerate(res_list):
        if val < 0:
            raise ValueError(f"ERR_NEGATIVE_RESIDUAL: cal_residuals[{idx}]={val}")

    alpha_q = to_exact_fraction(alpha)
    if alpha_q <= 0 or alpha_q >= 1:
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha_q} must lie strictly in (0, 1)")

    rank_1based = ceil_fraction(Fraction(n_cal + 1) * (Fraction(1) - alpha_q))
    if rank_1based > n_cal:
        raise ValueError(
            f"ERR_INSUFFICIENT_CAL_SAMPLES: rank={rank_1based} > n_cal={n_cal} for alpha={alpha_q}"
        )

    sorted_res = sorted(res_list)
    return sorted_res[rank_1based - 1]


def _split_alpha(alpha: Fraction, n_envelopes: int, n_cal: int) -> Fraction:
    """Return ``alpha / n_envelopes``, the level of each of ``n_envelopes`` envelopes.

    For a new item exchangeable with the calibration items, all envelopes calibrated at this
    level then hold together with probability at least ``1 - alpha`` (union bound). A
    split-conformal quantile at level ``a`` exists only for ``n_cal >= ceil(1 / a) - 1``. With
    fewer items this raises an error, because a larger ``a`` would not guarantee that probability.
    """
    level = alpha / n_envelopes
    n_needed = ceil_fraction(1 / level) - 1
    if n_cal < n_needed:
        raise ValueError(
            f"ERR_INSUFFICIENT_CAL_SAMPLES: alpha={level} per envelope needs "
            f"n_cal >= {n_needed}, got n_cal={n_cal}"
        )
    return level


def evaluate_heldout_polyhedral_coverage(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_align_sq: int,
    z1_test_list: Sequence[Sequence[int]],
    z2_test_list: Sequence[Sequence[int]],
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Evaluate certified coverage and empirical validity on held-out test items.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH: test vector count must match len(test_ids)")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    tt = require_vec(tau, "tau", expected_dim=len(mh))
    eps_sq = require_int(eps_align_sq, "eps_align_sq")
    pt = transpose(mp)

    n_true_safe = 0
    n_certified = 0
    n_certified_true_safe = 0
    n_envelope_covered = 0
    false_cert_count = 0

    for idx in range(n_test):
        z1 = require_vec(z1_test_list[idx], f"z1_test[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_test_list[idx], f"z2_test[{idx}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        is_safe = polyhedral_safe(mh, tt, u1)
        cert_ok = polyhedral_cert(mq, mh, tt, eps_sq, z2)
        align_sq = AlignmentResidualSq(mp, mq, z1, z2)

        if align_sq <= eps_sq:
            n_envelope_covered += 1
        if is_safe:
            n_true_safe += 1
        if cert_ok:
            n_certified += 1
            if is_safe:
                n_certified_true_safe += 1
            else:
                false_cert_count += 1

    return {
        "n_test": n_test,
        "n_true_safe": n_true_safe,
        "n_certified": n_certified,
        "certified_coverage_overall": n_certified / n_test,
        "certified_coverage_on_true_safe": (
            n_certified_true_safe / n_true_safe if n_true_safe > 0 else None
        ),
        "empirical_envelope_coverage": n_envelope_covered / n_test,
        "empirical_validity_on_certified": (
            n_certified_true_safe / n_certified if n_certified > 0 else 1.0
        ),
        "false_certification_count": false_cert_count,
    }


# Lean camelCase aliases for 1-to-1 differential parity scripts (`tools/diff_check.py`)
projectSubspace = project_subspace
quantizeCoord = quantize_coord
quantizeVec = quantize_vec
intRelu = int_relu
PolyhedralSafe = polyhedral_safe
singlePassHalfspaceCert = single_pass_halfspace_cert
polyhedralCert = polyhedral_cert
saeEncode = sae_encode
saeActiveFeatureCert = sae_active_feature_cert
saeDeadFeatureCert = sae_dead_feature_cert
evaluateFirewall = evaluate_firewall
