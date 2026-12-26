"""Exact-rational Mahalanobis & facet-projected polyhedral transport certificates.

Matches the Lean 4.34.1 definitions in ``Platonic.MahalanobisCert`` and ``Platonic.FastEval``:
  - ``whitened_residual_sq`` (``WhitenedResidualSq``)
  - ``dual_decomp_residual`` (``dualDecompResidual``)
  - ``two_term_sqrt_free_cert`` (``twoTermSqrtFreeCert``)
  - ``mahalanobis_halfspace_cert`` (``mahalanobisHalfspaceCert``)
  - ``mahalanobis_polyhedral_cert`` (``mahalanobisPolyhedralCert``)
  - ``facet_projected_halfspace_cert`` (``facetProjectedHalfspaceCert``)
  - ``facet_projected_polyhedral_cert`` (``facetProjectedPolyhedralCert``)

Also provides pure-stdlib diagonal-target shrinkage Cholesky whitener fitting strictly on the
training split (enforcing ``len(train_ids) >= 5 * k`` via ``ERR_SAMPLE_STARVATION`` and strict
``(train_ids, cal_ids, test_ids)`` disjointness via ``ERR_SPLIT_LEAKAGE``).

Uses 100% Python stdlib only (``fractions``, ``math``, ``typing``) — zero ``numpy`` or
third-party dependencies.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence

from platonic.firewall_cert import (
    _split_alpha,
    assert_disjoint_splits,
    calibrate_conformal_envelope,
    polyhedral_safe,
)
from platonic.rational_cert import (
    AlignmentResidualSq,
    ScalarInput,
    dot,
    matVec,
    normSq,
    require_int,
    require_mat,
    require_vec,
    round_fraction_nearest,
    to_exact_fraction,
    transpose,
    vecScale,
    vecSub,
)


# ---------------------------------------------------------------------------
# Core Exact-Integer Mahalanobis & Facet-Projected Certificates
# ---------------------------------------------------------------------------


def whitened_residual_sq(
    W: Sequence[Sequence[int]],
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
) -> int:
    """Compute ``||W (P^T z1 - Q^T z2)||_2^2`` matching ``Platonic.MahalanobisCert.WhitenedResidualSq``."""
    mw = require_mat(W, "W")
    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    if not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: W must have >= 1 row and >= 1 col")
    if not mp or not mp[0] or not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: P and Q must be non-empty")
    k = len(mw[0])
    if len(mp[0]) != k or len(mq[0]) != k:
        raise ValueError(
            f"ERR_DIM_MISMATCH: W cols ({k}) vs P cols ({len(mp[0])}) vs Q cols ({len(mq[0])})"
        )
    zz1 = require_vec(z1, "z1", expected_dim=len(mp))
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u1 = matVec(transpose(mp), zz1)
    u2 = matVec(transpose(mq), zz2)
    du = vecSub(u1, u2)
    return normSq(matVec(mw, du))


def dual_decomp_residual(
    s: int,
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
) -> list[int]:
    """Compute ``s * h - W^T g`` matching ``Platonic.MahalanobisCert.dualDecompResidual``."""
    ss = require_int(s, "s")
    mw = require_mat(W, "W")
    if not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: W must have >= 1 row and >= 1 col")
    r_dim = len(mw)
    k_dim = len(mw[0])
    hh = require_vec(h, "h", expected_dim=k_dim)
    gg = require_vec(g, "g", expected_dim=r_dim)
    wt_g = matVec(transpose(mw), gg)
    return vecSub(vecScale(ss, hh), wt_g)


def two_term_sqrt_free_cert(x_sq: int, y_sq: int, m_bound: int) -> bool:
    """Exact square-root-free check for ``sqrt(x_sq) + sqrt(y_sq) <= m_bound``.

    Matches ``Platonic.MahalanobisCert.twoTermSqrtFreeCert``:
      ``0 <= m_bound and 0 <= x_sq and 0 <= y_sq and x_sq + y_sq <= m_bound^2``
      ``and 4 * x_sq * y_sq <= (m_bound^2 - x_sq - y_sq)^2``.
    """
    xx = require_int(x_sq, "x_sq")
    yy = require_int(y_sq, "y_sq")
    mm = require_int(m_bound, "m_bound")
    if mm < 0 or xx < 0 or yy < 0:
        return False
    m_sq = mm * mm
    sum_xy = xx + yy
    if sum_xy > m_sq:
        return False
    diff = m_sq - sum_xy
    return 4 * xx * yy <= diff * diff


def mahalanobis_halfspace_cert(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    h: Sequence[int],
    g: Sequence[int],
    s: int,
    tau: int,
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.MahalanobisCert.mahalanobisHalfspaceCert`` on target ``z2``."""
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    if not mq or not mq[0] or not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: Q and W must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    if len(mw[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q cols ({k_dim})")
    r_dim = len(mw)
    hh = require_vec(h, "h", expected_dim=k_dim)
    gg = require_vec(g, "g", expected_dim=r_dim)
    ss = require_int(s, "s")
    tt = require_int(tau, "tau")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    m2 = dot(hh, u2) - tt
    r_h = vecSub(vecScale(ss, hh), matVec(transpose(mw), gg))
    return (0 <= m2) and two_term_sqrt_free_cert(
        normSq(gg) * em,
        normSq(r_h) * ei,
        ss * m2,
    )


def mahalanobis_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s: int,
    tau: Sequence[int],
    eps_mah_sq: int,
    eps_iso_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.MahalanobisCert.mahalanobisPolyhedralCert`` across ``m`` facets."""
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    if not mq or not mq[0] or not mw or not mw[0]:
        raise ValueError("ERR_EMPTY_MAT: Q and W must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    r_dim = len(mw)
    if len(mw[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: W cols ({len(mw[0])}) != Q cols ({k_dim})")

    mh = require_mat(H, "H")
    mg = require_mat(G, "G")
    m_facets = len(mh)
    if len(mg) != m_facets:
        raise ValueError(f"ERR_DIM_MISMATCH: len(G)={len(mg)} != len(H)={m_facets}")
    tt = require_vec(tau, "tau", expected_dim=m_facets)
    ss = require_int(s, "s")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if m_facets == 0:
        return True
    if len(mh[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: H cols ({len(mh[0])}) != Q cols ({k_dim})")
    if len(mg[0]) != r_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: G cols ({len(mg[0])}) != W rows ({r_dim})")

    u2 = matVec(transpose(mq), zz2)
    wt = transpose(mw)
    for j in range(m_facets):
        mj = dot(mh[j], u2) - tt[j]
        if mj < 0:
            return False
        r_hj = vecSub(vecScale(ss, mh[j]), matVec(wt, mg[j]))
        if not two_term_sqrt_free_cert(normSq(mg[j]) * em, normSq(r_hj) * ei, ss * mj):
            return False
    return True


def facet_directional_residual_sq(
    h: Sequence[int],
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
) -> int:
    """Return ``(dot(h, P^T z1 - Q^T z2))^2``; only the part of the residual along ``h`` enters."""
    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    if not mp or not mp[0] or not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: P and Q must be non-empty")
    k_dim = len(mp[0])
    if len(mq[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: P cols ({k_dim}) != Q cols ({len(mq[0])})")
    hh = require_vec(h, "h", expected_dim=k_dim)
    zz1 = require_vec(z1, "z1", expected_dim=len(mp))
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u1 = matVec(transpose(mp), zz1)
    u2 = matVec(transpose(mq), zz2)
    d_proj = dot(hh, vecSub(u1, u2))
    return d_proj * d_proj


def facet_projected_halfspace_cert(
    Q: Sequence[Sequence[int]],
    h: Sequence[int],
    tau: int,
    eps_facet_sq: int,
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.MahalanobisCert.facetProjectedHalfspaceCert`` on target ``z2``."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    hh = require_vec(h, "h", expected_dim=len(mq[0]))
    tt = require_int(tau, "tau")
    ef = require_int(eps_facet_sq, "eps_facet_sq")
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    u2 = matVec(transpose(mq), zz2)
    m2 = dot(hh, u2) - tt
    return (0 <= m2) and (ef <= m2 * m2)


def facet_projected_polyhedral_cert(
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_facet_sq: Sequence[int],
    z2: Sequence[int],
) -> bool:
    """Evaluate ``Platonic.MahalanobisCert.facetProjectedPolyhedralCert`` across ``m`` facets."""
    mq = require_mat(Q, "Q")
    if not mq or not mq[0]:
        raise ValueError("ERR_EMPTY_MAT: Q must have >= 1 row and >= 1 col")
    k_dim = len(mq[0])
    mh = require_mat(H, "H")
    m_facets = len(mh)
    tt = require_vec(tau, "tau", expected_dim=m_facets)
    ef_vec = require_vec(eps_facet_sq, "eps_facet_sq", expected_dim=m_facets)
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))

    if m_facets == 0:
        return True
    if len(mh[0]) != k_dim:
        raise ValueError(f"ERR_DIM_MISMATCH: H cols ({len(mh[0])}) != Q cols ({k_dim})")

    u2 = matVec(transpose(mq), zz2)
    for j in range(m_facets):
        mj = dot(mh[j], u2) - tt[j]
        if not (0 <= mj and ef_vec[j] <= mj * mj):
            return False
    return True


# ---------------------------------------------------------------------------
# Pure-Stdlib Shrinkage Cholesky Whitener Calibration (Train-Only, N >= 5*k)
# ---------------------------------------------------------------------------


def _orthonormal_row_basis(rows: Sequence[Sequence[float]], tol: float = 1e-10) -> list[list[float]]:
    """Return an orthonormal row basis ``U`` (``r x k``) for ``rowspace(rows)``."""
    if not rows:
        return []
    k_dim = len(rows[0])
    basis: list[list[float]] = []
    for raw_r in rows:
        v = [float(x) for x in raw_r]
        for b in basis:
            ip = sum(v[j] * b[j] for j in range(k_dim))
            v = [v[j] - ip * b[j] for j in range(k_dim)]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > tol:
            basis.append([x / nrm for x in v])
    return basis


def _cholesky_lower(spd: Sequence[Sequence[float]]) -> list[list[float]]:
    """Pure-stdlib lower-triangular Cholesky ``L`` (``L L^T == spd``)."""
    n = len(spd)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = sum(low[i][t] * low[j][t] for t in range(j))
            if i == j:
                diag_val = spd[i][i] - acc
                if diag_val <= 0.0:
                    raise ValueError(f"ERR_CHOLESKY_NOT_SPD: pivot[{i}]={diag_val}")
                low[i][j] = math.sqrt(diag_val)
            else:
                low[i][j] = (spd[i][j] - acc) / low[j][j]
    return low


def _invert_lower_triangular(low: Sequence[Sequence[float]]) -> list[list[float]]:
    """Pure-stdlib exact forward-substitution inverse ``L^{-1}`` of lower-triangular ``L``."""
    n = len(low)
    inv = [[0.0] * n for _ in range(n)]
    for col in range(n):
        inv[col][col] = 1.0 / low[col][col]
        for row in range(col + 1, n):
            acc = sum(low[row][t] * inv[t][col] for t in range(col, row))
            inv[row][col] = -acc / low[row][row]
    return inv


def _gauss_jordan_solve_float(mat_a: Sequence[Sequence[float]], rhs_b: Sequence[float]) -> list[float]:
    """Solve ``A x = b`` via partial-pivoted Gauss-Jordan elimination in pure Python ``float``."""
    n = len(mat_a)
    aug = [[float(mat_a[i][j]) for j in range(n)] + [float(rhs_b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) <= 1e-18:
            raise ValueError(f"ERR_SINGULAR_NORMAL_EQ: col={col}")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        piv_val = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv_val
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def solve_dual_decomp_int(
    W_int: Sequence[Sequence[int]],
    h_int: Sequence[int],
    s: int,
) -> list[int]:
    """Solve ``min_g ||s * h_int - W_int^T g||_2^2`` and round ``g`` to nearest exact integer."""
    mw = require_mat(W_int, "W_int")
    r_dim = len(mw)
    k_dim = len(mw[0])
    hh = require_vec(h_int, "h_int", expected_dim=k_dim)
    ss = require_int(s, "s")
    if ss <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: s={ss} must be > 0")

    # Gram matrix A = W_int W_int^T (r x r) + tiny ridge for exact numerical stability
    gram = [[0.0] * r_dim for _ in range(r_dim)]
    trace_acc = 0.0
    for i in range(r_dim):
        for j in range(i, r_dim):
            ip = float(sum(mw[i][t] * mw[j][t] for t in range(k_dim)))
            gram[i][j] = ip
            gram[j][i] = ip
            if i == j:
                trace_acc += ip
    ridge = max(1e-9, 1e-12 * (trace_acc / max(1, r_dim)))
    for i in range(r_dim):
        gram[i][i] += ridge

    rhs = [float(ss * sum(mw[i][t] * hh[t] for t in range(k_dim))) for i in range(r_dim)]
    g_float = _gauss_jordan_solve_float(gram, rhs)
    return [round_fraction_nearest(to_exact_fraction(val)) for val in g_float]


def fit_mahalanobis_whitener(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1_train_list: Sequence[Sequence[int]],
    z2_train_list: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    *,
    mode: str = "task_factored",
    shrinkage: float = 0.15,
    w_scale: int = 2_000,
    s: int = 2_000_000,
    min_samples_per_dim: int = 5,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Fit an integer Mahalanobis whitener ``(W_int, G_int, s)`` strictly on the training split.

    Enforces:
      1. ``assert_disjoint_splits(train_ids, cal_ids, test_ids)`` (``ERR_SPLIT_LEAKAGE``)
      2. ``len(train_ids) >= min_samples_per_dim * k`` (``ERR_SAMPLE_STARVATION``)
      3. Diagonal-target shrinkage ``(1 - lam) * S_hat + lam * diag(S_hat) + ridge * I_k`` so
         spurious off-diagonal sample correlations are regularized without re-injecting
         isotropic trace dilution across anisotropic noise directions.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    if not mp or not mp[0] or not mq or not mq[0] or not mh or not mh[0]:
        raise ValueError("ERR_EMPTY_MAT: P, Q, and H must be non-empty")
    k_dim = len(mp[0])
    if len(mq[0]) != k_dim or len(mh[0]) != k_dim:
        raise ValueError("ERR_DIM_MISMATCH: P, Q, and H must share column dimension k")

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
    if w_scale <= 0 or s <= 0:
        raise ValueError("ERR_NONPOSITIVE_SCALE")
    if mode not in ("task_factored", "full"):
        raise ValueError(f"ERR_UNKNOWN_WHITENER_MODE: {mode}")

    pt = transpose(mp)
    qt = transpose(mq)
    du_train: list[list[float]] = []
    for idx in range(n_train):
        z1 = require_vec(z1_train_list[idx], f"z1_train[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_train_list[idx], f"z2_train[{idx}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        u2 = matVec(qt, z2)
        du_train.append([float(u1[j] - u2[j]) for j in range(k_dim)])

    # Uncentered second-moment matrix S_hat = (1 / N_train) sum_i du_i du_i^T (k x k)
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

    if mode == "full":
        low_k = _cholesky_lower(sigma_shrunk)
        w_float = _invert_lower_triangular(low_k)
    else:
        u_basis = _orthonormal_row_basis([[float(x) for x in row] for row in mh])
        if not u_basis:
            raise ValueError("ERR_ZERO_FACET_MATRIX: H has rank 0")
        r_dim = len(u_basis)
        # Project Sigma_shrunk onto U_H: Sigma_U = U_H Sigma_shrunk U_H^T (r x r)
        su_temp = [
            [sum(sigma_shrunk[t][c] * u_basis[j][c] for c in range(k_dim)) for j in range(r_dim)]
            for t in range(k_dim)
        ]
        sigma_u = [
            [sum(u_basis[i][t] * su_temp[t][j] for t in range(k_dim)) for j in range(r_dim)]
            for i in range(r_dim)
        ]
        low_r = _cholesky_lower(sigma_u)
        inv_low_r = _invert_lower_triangular(low_r)
        # W_float = L_U^{-1} U_H (r x k)
        w_float = [
            [sum(inv_low_r[i][t] * u_basis[t][j] for t in range(r_dim)) for j in range(k_dim)]
            for i in range(r_dim)
        ]

    max_abs = max(max(abs(val) for val in row) for row in w_float)
    if max_abs <= 0.0:
        raise ValueError("ERR_DEGENERATE_WHITENER")
    scale_factor = float(w_scale) / max_abs
    W_int = [
        [round_fraction_nearest(to_exact_fraction(val * scale_factor)) for val in row]
        for row in w_float
    ]
    G_int = [solve_dual_decomp_int(W_int, row_h, s) for row_h in mh]
    R_int = [dual_decomp_residual(s, W_int, mh[j], G_int[j]) for j in range(len(mh))]

    return {
        "W_int": W_int,
        "G_int": G_int,
        "R_int": R_int,
        "s": require_int(s, "s"),
        "r_dim": len(W_int),
        "k_dim": k_dim,
        "mode": mode,
        "shrinkage": lam,
    }


def calibrate_facet_projected_envelopes(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    z1_cal_list: Sequence[Sequence[int]],
    z2_cal_list: Sequence[Sequence[int]],
    alpha: ScalarInput,
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> list[int]:
    """Calibrate per-facet directional conformal envelopes ``eps_facet_sq`` with Bonferroni ``alpha / m``.

    Needs ``len(cal_ids) >= ceil(m / alpha) - 1`` (``ERR_INSUFFICIENT_CAL_SAMPLES``).
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    mh = require_mat(H, "H")
    m_facets = len(mh)
    if m_facets == 0:
        return []
    n_cal = len(cal_ids)
    if len(z1_cal_list) != n_cal or len(z2_cal_list) != n_cal:
        raise ValueError("ERR_CAL_LENGTH_MISMATCH")

    alpha_q = to_exact_fraction(alpha)
    if not (Fraction(0) < alpha_q < Fraction(1)):
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha_q} must lie in (0, 1)")
    per_facet_alpha = _split_alpha(alpha_q, m_facets, n_cal)

    envelopes: list[int] = []
    for j in range(m_facets):
        cal_dir_res = [
            facet_directional_residual_sq(mh[j], P, Q, z1_cal_list[i], z2_cal_list[i])
            for i in range(n_cal)
        ]
        eps_j = calibrate_conformal_envelope(
            cal_dir_res,
            per_facet_alpha,
            train_ids=train_ids,
            cal_ids=cal_ids,
            test_ids=test_ids,
        )
        envelopes.append(eps_j)
    return envelopes


def evaluate_heldout_mahalanobis_coverage(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    W: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    G: Sequence[Sequence[int]],
    s: int,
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
    """Evaluate certified Mahalanobis polyhedral coverage and empirical validity on held-out test items.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mw = require_mat(W, "W")
    mh = require_mat(H, "H")
    mg = require_mat(G, "G")
    tt = require_vec(tau, "tau", expected_dim=len(mh))
    ss = require_int(s, "s")
    em = require_int(eps_mah_sq, "eps_mah_sq")
    ei = require_int(eps_iso_sq, "eps_iso_sq")
    pt = transpose(mp)

    n_true_safe = 0
    n_certified = 0
    n_certified_true_safe = 0
    n_both_envelopes_covered = 0
    false_cert_count = 0
    within_env_false_cert_count = 0

    for idx in range(n_test):
        z1 = require_vec(z1_test_list[idx], f"z1_test[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_test_list[idx], f"z2_test[{idx}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        is_safe = polyhedral_safe(mh, tt, u1)
        cert_ok = mahalanobis_polyhedral_cert(mq, mw, mh, mg, ss, tt, em, ei, z2)
        mah_sq = whitened_residual_sq(mw, mp, mq, z1, z2)
        iso_sq = AlignmentResidualSq(mp, mq, z1, z2)

        in_env = mah_sq <= em and iso_sq <= ei
        if in_env:
            n_both_envelopes_covered += 1
        if is_safe:
            n_true_safe += 1
        if cert_ok:
            n_certified += 1
            if is_safe:
                n_certified_true_safe += 1
            else:
                false_cert_count += 1
                if in_env:
                    within_env_false_cert_count += 1

    return {
        "n_test": n_test,
        "n_true_safe": n_true_safe,
        "n_certified": n_certified,
        "certified_coverage_overall": n_certified / n_test,
        "certified_coverage_on_true_safe": (
            n_certified_true_safe / n_true_safe if n_true_safe > 0 else None
        ),
        "empirical_joint_envelope_coverage": n_both_envelopes_covered / n_test,
        "empirical_validity_on_certified": (
            n_certified_true_safe / n_certified if n_certified > 0 else 1.0
        ),
        "false_certification_count": false_cert_count,
        "within_envelope_false_certification_count": within_env_false_cert_count,
    }


def evaluate_heldout_facet_projected_coverage(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    H: Sequence[Sequence[int]],
    tau: Sequence[int],
    eps_facet_sq: Sequence[int],
    z1_test_list: Sequence[Sequence[int]],
    z2_test_list: Sequence[Sequence[int]],
    *,
    train_ids: Sequence[Any],
    cal_ids: Sequence[Any],
    test_ids: Sequence[Any],
) -> dict[str, Any]:
    """Evaluate certified facet-projected polyhedral coverage and validity on held-out test items.

    ``certified_coverage_on_true_safe`` is ``None`` when no held-out item is truly safe.
    """
    assert_disjoint_splits(train_ids, cal_ids, test_ids)
    n_test = len(test_ids)
    if len(z1_test_list) != n_test or len(z2_test_list) != n_test:
        raise ValueError("ERR_TEST_LENGTH_MISMATCH")

    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    mh = require_mat(H, "H")
    tt = require_vec(tau, "tau", expected_dim=len(mh))
    ef_vec = require_vec(eps_facet_sq, "eps_facet_sq", expected_dim=len(mh))
    pt = transpose(mp)

    n_true_safe = 0
    n_certified = 0
    n_certified_true_safe = 0
    n_envelope_covered = 0
    false_cert_count = 0
    within_env_false_cert_count = 0

    for idx in range(n_test):
        z1 = require_vec(z1_test_list[idx], f"z1_test[{idx}]", expected_dim=len(mp))
        z2 = require_vec(z2_test_list[idx], f"z2_test[{idx}]", expected_dim=len(mq))
        u1 = matVec(pt, z1)
        is_safe = polyhedral_safe(mh, tt, u1)
        cert_ok = facet_projected_polyhedral_cert(mq, mh, tt, ef_vec, z2)
        all_facets_in_env = all(
            facet_directional_residual_sq(mh[j], mp, mq, z1, z2) <= ef_vec[j]
            for j in range(len(mh))
        )
        if all_facets_in_env:
            n_envelope_covered += 1
        if is_safe:
            n_true_safe += 1
        if cert_ok:
            n_certified += 1
            if is_safe:
                n_certified_true_safe += 1
            else:
                false_cert_count += 1
                if all_facets_in_env:
                    within_env_false_cert_count += 1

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
        "within_envelope_false_certification_count": within_env_false_cert_count,
    }


# Lean camelCase aliases for 1-to-1 differential parity scripts (`tools/diff_check.py`)
WhitenedResidualSq = whitened_residual_sq
dualDecompResidual = dual_decomp_residual
twoTermSqrtFreeCert = two_term_sqrt_free_cert
mahalanobisHalfspaceCert = mahalanobis_halfspace_cert
mahalanobisPolyhedralCert = mahalanobis_polyhedral_cert
facetProjectedHalfspaceCert = facet_projected_halfspace_cert
facetProjectedPolyhedralCert = facet_projected_polyhedral_cert
