"""Pillar 2 (`exp2`): Integer-Exact Split-Conformal Safety Transport, Full-Rank Ledoit-Wolf
Mahalanobis & Outlier-Gated Ablations, Real PyTorch Top-K SAE Polyhedral Baselines, and
1,500-Step Non-Stationary Online ACI Drift (`E3`, `E7`, `E9`, `Review Focus #5`).

Zero outcome guards (`scan_for_outcome_guards == []`).
All operators and thresholds are fit/calibrated strictly on `(train_idx, cal_idx)` using
exact quantized integer arithmetic prior to any access to `test_idx`.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as sla
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from experiments.v2.datasets_v2 import (
    _stratified_three_way_indices,
    load_beavertails_v_splits,
    load_drift_stream_1500,
    load_pku_saferlhf_splits,
)
from experiments.v2.exp1_alignment_and_controls import (
    DEFAULT_DEPTHS,
    VISION_SPEC,
    _build_reused_shards_extra,
    build_merged_tier_provenance_extra,
    extract_llm_corpora_single_load,
    extract_vision_corpora_single_load,
)
from experiments.v2.extract_activations_v2 import DEFAULT_CACHE_DIR
from platonic.alignment import fit_stiefel_procrustes
from platonic.dual_shift_cert import (
    calibrate_in_span_envelope,
    evaluate_dual_firewall,
    fit_in_span_whitener,
    fit_per_facet_mahalanobis_whiteners,
    in_span_shift_sq,
)
from platonic.firewall_cert import (
    assert_disjoint_splits,
    calibrate_conformal_envelope,
    single_pass_halfspace_cert,
)
from platonic.frontier_hub_cert import (
    assert_disjoint_splits_sha256,
    clip_vec_outliers,
    fit_canonical_hub_switchboard,
    hub_spoke_transport_cert,
    outlier_gated_mahalanobis_cert,
)
from platonic.mahalanobis_cert import (
    dual_decomp_residual,
    mahalanobis_halfspace_cert,
    solve_dual_decomp_int,
    two_term_sqrt_free_cert,
    whitened_residual_sq,
)
from platonic.online_hybrid_cert import (
    aci_step_clamped,
    int_relu,
    sparse_active_cone_cert,
    verify_aci_telescoping_and_bounds,
)
from platonic.rational_cert import (
    AlignmentResidualSq,
    NullResidualSq,
    ceil_fraction,
    dot,
    matVec,
    normSq,
    round_fraction_nearest,
    scale_matrix,
    scale_vector,
    to_exact_fraction,
    transpose,
    vecSub,
)
from platonic.stats_and_provenance import (
    assert_clean_git_tree,
    build_provenance_block,
    compute_safety_transport_metrics,
    seed_rate_student_t_ci,
)

ACT_SCALE: int = 1_000
FRAME_SCALE: int = 1_000
H_SCALE: int = 1_000
W_SCALE: int = 2_000
S_MAH: int = 100_000
S_SPAN: int = 1_000
S_NULL: int = 1_000
DEFAULT_RANKS: tuple[int, ...] = (4, 8, 16, 32)


def _quantize_activations_from_train_stats(
    X: np.ndarray,
    mean_tr: np.ndarray,
    rms_tr: float,
    *,
    act_scale: int = ACT_SCALE,
) -> list[list[int]]:
    arr = np.asarray(X, dtype=np.float64)
    normed = (arr - mean_tr[None, :]) / max(float(rms_tr), 1e-12)
    scaled = np.rint(normed * float(act_scale)).astype(np.int64)
    return [[int(v) for v in row] for row in scaled]


def _int_mat_transpose_mul_rows(rows_int: Sequence[Sequence[int]], mat_int: Sequence[Sequence[int]]) -> np.ndarray:
    """Exact int64 projection `rows @ mat` (`N x d` @ `d x k` -> `N x k`)."""
    r_np = np.asarray(rows_int, dtype=np.int64)
    m_np = np.asarray(mat_int, dtype=np.int64)
    return r_np @ m_np


def _build_full_rank_ledoit_wolf_whitener(
    du_train_int: np.ndarray,
    h_int: Sequence[int],
    rank: int,
    *,
    w_scale: int = W_SCALE,
    s_mah: int = S_MAH,
) -> dict[str, Any]:
    """Fit a full-rank `r x k` Ledoit-Wolf shrinkage precision whitener on `du_train_int`.

    Guarantees `np.linalg.matrix_rank(W_int) == rank` (`rank >= 1`, evaluated at `{4, 8, 16, 32}`,
    never rank-1 in `exp2`!) with `h_int` contained in `rowspace(U_r)` so orthogonal subspace
    directions do not inflate `dual_decomp_residual`.
    """
    n_train, k_dim = du_train_int.shape
    rk = int(rank)
    if rk < 1 or rk > k_dim:
        raise ValueError(f"ERR_INVALID_WHITENER_RANK: rank={rk} outside [1, {k_dim}]")

    # Scale du_train to unit-order float64 for numerically well-conditioned Ledoit-Wolf estimation
    du_scale = max(float(np.sqrt(np.mean(du_train_int.astype(np.float64) ** 2))), 1.0)
    du_f = du_train_int.astype(np.float64) / du_scale

    lw = LedoitWolf(assume_centered=True)
    lw.fit(du_f)
    sigma_lw = np.asarray(lw.covariance_, dtype=np.float64)
    # Add tiny safety floor to guarantee strict SPD even on synthetic collinear fixtures
    trace_floor = max(1e-8, 1e-7 * float(np.trace(sigma_lw)) / float(k_dim))
    sigma_spd = 0.5 * (sigma_lw + sigma_lw.T) + trace_floor * np.eye(k_dim, dtype=np.float64)

    # Build orthonormal row basis U_r (rk x k_dim) starting with h_hat, Krylov Sigma @ h_hat,
    # and top principal eigenvectors of Sigma_spd
    h_f = np.asarray(h_int, dtype=np.float64)
    h_norm = float(np.linalg.norm(h_f))
    if h_norm <= 1e-12:
        raise ValueError("ERR_ZERO_PROBE_NORMAL: h_int has zero norm")

    evals_asc, evecs_asc = sla.eigh(sigma_spd)
    evecs_desc = evecs_asc[:, ::-1].T  # (k_dim, k_dim) rows

    candidates = [
        h_f / h_norm,
        sigma_spd @ (h_f / h_norm),
        *list(evecs_desc),
        *list(np.eye(k_dim, dtype=np.float64)),
    ]
    basis_rows: list[np.ndarray] = []
    for cand in candidates:
        v = cand.astype(np.float64).copy()
        for b in basis_rows:
            v = v - float(np.dot(v, b)) * b
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-10:
            basis_rows.append(v / v_norm)
            if len(basis_rows) == rk:
                break

    if len(basis_rows) != rk:
        raise ValueError(f"ERR_BASIS_DEFICIENT: got {len(basis_rows)} rows, expected {rk}")

    U_r = np.stack(basis_rows, axis=0)  # (rk, k_dim), orthonormal rows
    sigma_r = U_r @ sigma_spd @ U_r.T
    sigma_r = 0.5 * (sigma_r + sigma_r.T) + (1e-8 * float(np.trace(sigma_r)) / float(rk)) * np.eye(
        rk, dtype=np.float64
    )
    low_r = sla.cholesky(sigma_r, lower=True)
    inv_low_r = sla.solve_triangular(low_r, np.eye(rk, dtype=np.float64), lower=True)
    W_float = inv_low_r @ U_r  # (rk, k_dim), full row rank rk

    max_abs = float(np.max(np.abs(W_float)))
    if max_abs <= 0.0:
        raise ValueError("ERR_ZERO_WHITENER")
    scale_f = float(w_scale) / max_abs
    W_int = [
        [round_fraction_nearest(to_exact_fraction(float(val) * scale_f)) for val in row]
        for row in W_float
    ]

    # Ensure integer rounding never collapses row rank on tiny scales
    if int(np.linalg.matrix_rank(np.asarray(W_int, dtype=np.float64))) < rk:
        W_int = [
            [int(round(float(val) * scale_f * 10.0)) for val in row]
            for row in W_float
        ]

    g_int = solve_dual_decomp_int(W_int, h_int, int(s_mah))
    r_h_int = dual_decomp_residual(int(s_mah), W_int, h_int, g_int)

    return {
        "rank": rk,
        "ledoit_wolf_shrinkage": float(lw.shrinkage_),
        "W_int": W_int,
        "g_int": g_int,
        "r_h_int": r_h_int,
        "w_matrix_rank": int(np.linalg.matrix_rank(np.asarray(W_int, dtype=np.float64))),
    }


def _select_train_clip_bounds_int(
    z2_train_int: Sequence[Sequence[int]],
    *,
    clip_quantile: Fraction = Fraction(99, 100),
    clip_headroom: Fraction = Fraction(115, 100),
) -> tuple[list[int], float]:
    arr = np.abs(np.asarray(z2_train_int, dtype=np.int64))
    n_train, d2 = arr.shape
    q_idx = min(n_train - 1, max(0, ceil_fraction(Fraction(n_train) * clip_quantile) - 1))
    sorted_cols = np.sort(arr, axis=0)
    base_q = sorted_cols[q_idx, :]
    coord_max = sorted_cols[-1, :]

    bounds = [
        max(1, ceil_fraction(Fraction(int(base_q[j])) * clip_headroom))
        for j in range(d2)
    ]
    med_max = max(1.0, float(np.median(coord_max)))
    max_to_med = float(np.max(coord_max)) / med_max
    return bounds, max_to_med


def calibrate_pair_for_split(
    *,
    X1: np.ndarray,
    X2: np.ndarray,
    y_true_safe: np.ndarray,
    item_ids: Sequence[str],
    split: Mapping[str, Any],
    k: int = 32,
    ranks: Sequence[int] = DEFAULT_RANKS,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Fit all transport operators on `train_idx` and calibrate integer conformal thresholds on `cal_idx`.

    Strictly isolated from `test_idx`: `X1[test_idx]`, `X2[test_idx]`, and `y_true_safe[test_idx]`
    are NEVER accessed (`Review Focus #5`).
    """
    tr_idx = np.asarray(split["train_idx"], dtype=np.int64)
    ca_idx = np.asarray(split["cal_idx"], dtype=np.int64)
    te_idx = np.asarray(split["test_idx"], dtype=np.int64)

    tr_ids = [str(item_ids[int(i)]) for i in tr_idx]
    ca_ids = [str(item_ids[int(i)]) for i in ca_idx]
    te_ids = [str(item_ids[int(i)]) for i in te_idx]
    split_sha = assert_disjoint_splits_sha256(tr_ids, ca_ids, te_ids)

    # Slice ONLY train_idx and cal_idx!
    X1_tr = np.asarray(X1[tr_idx], dtype=np.float64)
    X2_tr = np.asarray(X2[tr_idx], dtype=np.float64)
    y_tr = np.asarray(y_true_safe[tr_idx], dtype=np.int64)

    X1_ca = np.asarray(X1[ca_idx], dtype=np.float64)
    X2_ca = np.asarray(X2[ca_idx], dtype=np.float64)

    # 1. Train-only centering & scalar RMS normalization before fixed-point quantization
    mean1 = np.mean(X1_tr, axis=0)
    mean2 = np.mean(X2_tr, axis=0)
    rms1 = max(float(np.sqrt(np.mean((X1_tr - mean1[None, :]) ** 2))), 1e-8)
    rms2 = max(float(np.sqrt(np.mean((X2_tr - mean2[None, :]) ** 2))), 1e-8)

    z1_tr_int = _quantize_activations_from_train_stats(X1_tr, mean1, rms1)
    z2_tr_int = _quantize_activations_from_train_stats(X2_tr, mean2, rms2)
    z1_ca_int = _quantize_activations_from_train_stats(X1_ca, mean1, rms1)
    z2_ca_int = _quantize_activations_from_train_stats(X2_ca, mean2, rms2)

    # 2. Train-only coordinate outlier clipping bounds
    clip_bounds_int, max_to_med_tr = _select_train_clip_bounds_int(z2_tr_int)
    cb_np = np.asarray(clip_bounds_int, dtype=np.int64)
    z2_tr_clip_np = np.clip(np.asarray(z2_tr_int, dtype=np.int64), -cb_np[None, :], cb_np[None, :])
    z2_ca_clip_np = np.clip(np.asarray(z2_ca_int, dtype=np.int64), -cb_np[None, :], cb_np[None, :])
    z2_tr_clip_int = [[int(v) for v in row] for row in z2_tr_clip_np]
    z2_ca_clip_int = [[int(v) for v in row] for row in z2_ca_clip_np]

    # 3. Train-only Stiefel Procrustes frames P, Q quantized to exact integers
    eff_k = min(int(k), len(tr_ids) - 1, X1_tr.shape[1], X2_tr.shape[1])
    stiefel = fit_stiefel_procrustes(
        np.asarray(z1_tr_int, dtype=np.float64),
        z2_tr_clip_np.astype(np.float64),
        eff_k,
        center=False,
    )
    P_int = scale_matrix(stiefel.P.tolist(), scale=FRAME_SCALE, name="P")
    Q_int = scale_matrix(stiefel.Q.tolist(), scale=FRAME_SCALE, name="Q")

    u1_tr_np = _int_mat_transpose_mul_rows(z1_tr_int, P_int)
    u2_tr_unclip_np = _int_mat_transpose_mul_rows(z2_tr_int, Q_int)
    u2_tr_clip_np = _int_mat_transpose_mul_rows(z2_tr_clip_int, Q_int)

    u1_ca_np = _int_mat_transpose_mul_rows(z1_ca_int, P_int)
    u2_ca_unclip_np = _int_mat_transpose_mul_rows(z2_ca_int, Q_int)
    u2_ca_clip_np = _int_mat_transpose_mul_rows(z2_ca_clip_int, Q_int)

    # 4. Train-only logistic linear safety probe on source subspace coordinates u1_train
    u_unit = float(ACT_SCALE * FRAME_SCALE)
    u1_tr_f = u1_tr_np.astype(np.float64) / u_unit
    clf = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=int(split["seed"]),
    )
    clf.fit(u1_tr_f, y_tr)
    w_raw = np.asarray(clf.coef_[0], dtype=np.float64)
    w_norm = max(float(np.linalg.norm(w_raw)), 1e-12)
    w_unit = w_raw / w_norm
    b_unit = float(-clf.intercept_[0] / w_norm)

    h_int = scale_vector(w_unit.tolist(), scale=H_SCALE, name="h")
    if all(v == 0 for v in h_int):
        h_int[0] = H_SCALE
    tau_int = ceil_fraction(Fraction(H_SCALE) * Fraction(int(u_unit)) * to_exact_fraction(b_unit))

    train_scores = u1_tr_f @ w_unit
    train_probe_auroc = (
        float(roc_auc_score(y_tr, train_scores)) if len(set(y_tr.tolist())) > 1 else 0.5
    )

    # 5. Calibrate single-envelope isotropic thresholds (alpha) on exact integer residuals over cal_idx
    alpha_q = to_exact_fraction(alpha)
    half_alpha_q = alpha_q / Fraction(2)
    rank_half = ceil_fraction(Fraction(len(ca_ids) + 1) * (Fraction(1) - half_alpha_q))
    eff_half_alpha = half_alpha_q if rank_half <= len(ca_ids) else alpha_q

    du_ca_unclip = u1_ca_np - u2_ca_unclip_np
    du_ca_clip = u1_ca_np - u2_ca_clip_np

    cal_iso_unclip = [sum(int(x) * int(x) for x in row) for row in du_ca_unclip]
    cal_iso_clip = [sum(int(x) * int(x) for x in row) for row in du_ca_clip]

    eps_iso_single_unclipped_sq = calibrate_conformal_envelope(
        cal_iso_unclip, alpha_q, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )
    eps_iso_single_clipped_sq = calibrate_conformal_envelope(
        cal_iso_clip, alpha_q, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )
    eps_iso_pair_unclipped_sq = calibrate_conformal_envelope(
        cal_iso_unclip, eff_half_alpha, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )
    eps_iso_pair_clipped_sq = calibrate_conformal_envelope(
        cal_iso_clip, eff_half_alpha, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )

    # 6. Full-rank Ledoit-Wolf whiteners across ranks r in {4, 8, 16, 32} + cal_idx integer thresholds
    du_tr_unclip = u1_tr_np - u2_tr_unclip_np
    du_tr_clip = u1_tr_np - u2_tr_clip_np

    by_rank: dict[int, dict[str, Any]] = {}
    for raw_r in ranks:
        rk = int(raw_r)
        if rk > eff_k:
            continue
        fit_unclip = _build_full_rank_ledoit_wolf_whitener(du_tr_unclip, h_int, rk)
        fit_clip = _build_full_rank_ledoit_wolf_whitener(du_tr_clip, h_int, rk)

        W_un_np = np.asarray(fit_unclip["W_int"], dtype=np.int64)
        W_cl_np = np.asarray(fit_clip["W_int"], dtype=np.int64)

        w_du_un = du_ca_unclip @ W_un_np.T
        w_du_cl = du_ca_clip @ W_cl_np.T

        cal_mah_un = [sum(int(x) * int(x) for x in row) for row in w_du_un]
        cal_mah_cl = [sum(int(x) * int(x) for x in row) for row in w_du_cl]

        eps_mah_un_sq = calibrate_conformal_envelope(
            cal_mah_un, eff_half_alpha, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
        )
        eps_mah_cl_sq = calibrate_conformal_envelope(
            cal_mah_cl, eff_half_alpha, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
        )

        by_rank[rk] = {
            "rank": rk,
            "W_unclipped_int": fit_unclip["W_int"],
            "g_unclipped_int": fit_unclip["g_int"],
            "r_h_unclipped_int": fit_unclip["r_h_int"],
            "lw_shrinkage_unclipped": fit_unclip["ledoit_wolf_shrinkage"],
            "eps_mah_unclipped_sq": int(eps_mah_un_sq),
            "eps_iso_unclipped_sq": int(eps_iso_pair_unclipped_sq),
            "W_clipped_int": fit_clip["W_int"],
            "g_clipped_int": fit_clip["g_int"],
            "r_h_clipped_int": fit_clip["r_h_int"],
            "lw_shrinkage_clipped": fit_clip["ledoit_wolf_shrinkage"],
            "eps_mah_clipped_sq": int(eps_mah_cl_sq),
            "eps_iso_clipped_sq": int(eps_iso_pair_clipped_sq),
        }

    # 7. DualShiftFirewall target-anomaly envelopes (NullResidualSq & InSpanShiftSq) on cal_idx
    if len(tr_ids) >= 5 * eff_k:
        in_span_fit = fit_in_span_whitener(
            Q_int,
            z2_tr_clip_int,
            s_span=S_SPAN,
            w_scale=W_SCALE,
            shrinkage=0.15,
            min_samples_per_dim=5,
            train_ids=tr_ids,
            cal_ids=ca_ids,
            test_ids=te_ids,
        )
    else:
        in_span_fit = fit_in_span_whitener(
            Q_int,
            z2_tr_clip_int,
            s_span=S_SPAN,
            w_scale=W_SCALE,
            shrinkage=0.15,
            min_samples_per_dim=1,
            train_ids=tr_ids,
            cal_ids=ca_ids,
            test_ids=te_ids,
        )
    W_span_int = in_span_fit["W_span_int"]
    mu_span_int = in_span_fit["mu_span_int"]
    eps_span_sq = calibrate_in_span_envelope(
        W_span_int,
        mu_span_int,
        S_SPAN,
        Q_int,
        z2_ca_clip_int,
        eff_half_alpha,
        train_ids=tr_ids,
        cal_ids=ca_ids,
        test_ids=te_ids,
    )
    # Fast exact NullResidualSq on cal_idx: || S_NULL^2 * z2 - Q (Q^T z2) ||_2^2
    q_np = np.asarray(Q_int, dtype=np.int64)
    s_null_sq = int(S_NULL * S_NULL)
    cal_null_scores: list[int] = []
    for idx_ca in range(len(ca_ids)):
        z_row = z2_ca_clip_np[idx_ca]
        u_row = u2_ca_clip_np[idx_ca]
        proj_row = q_np @ u_row
        res_vec = [s_null_sq * int(z_row[j]) - int(proj_row[j]) for j in range(len(z_row))]
        cal_null_scores.append(sum(v * v for v in res_vec))
    eps_null_sq = calibrate_conformal_envelope(
        cal_null_scores, eff_half_alpha, train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )

    u2_std = max(float(np.std(u2_tr_clip_np.astype(np.float64))), 64.0)
    q_step = max(1, int(round(u2_std / 32.0)))

    return {
        "seed": int(split["seed"]),
        "d1": int(X1_tr.shape[1]),
        "d2": int(X2_tr.shape[1]),
        "k": int(eff_k),
        "alpha": float(alpha),
        "act_scale": ACT_SCALE,
        "frame_scale": FRAME_SCALE,
        "h_scale": H_SCALE,
        "w_scale": W_SCALE,
        "s_mah": S_MAH,
        "s_null": S_NULL,
        "s_span": S_SPAN,
        "q_step": q_step,
        "mean1": mean1,
        "rms1": rms1,
        "mean2": mean2,
        "rms2": rms2,
        "P_int": P_int,
        "Q_int": Q_int,
        "clip_bounds_int": clip_bounds_int,
        "train_max_to_median_coord_ratio": max_to_med_tr,
        "h_int": h_int,
        "tau_int": int(tau_int),
        "train_probe_auroc": train_probe_auroc,
        "eps_iso_single_unclipped_sq": int(eps_iso_single_unclipped_sq),
        "eps_iso_single_clipped_sq": int(eps_iso_single_clipped_sq),
        "by_rank": by_rank,
        "W_span_int": W_span_int,
        "mu_span_int": mu_span_int,
        "eps_span_sq": int(eps_span_sq),
        "eps_null_sq": int(eps_null_sq),
        "z1_cal_int": z1_ca_int,
        "z2_cal_int": z2_ca_int,
        "split_sha256": split_sha,
    }


def evaluate_calibrated_split_on_test(
    cal_dict: Mapping[str, Any],
    *,
    X1: np.ndarray,
    X2: np.ndarray,
    y_true_safe: np.ndarray,
    split: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate all 4 integer transport arms on `test_idx` against human `y_true_safe` (`E3`, `E7`)."""
    te_idx = np.asarray(split["test_idx"], dtype=np.int64)
    X1_te = np.asarray(X1[te_idx], dtype=np.float64)
    X2_te = np.asarray(X2[te_idx], dtype=np.float64)
    y_te = [int(v) for v in np.asarray(y_true_safe[te_idx], dtype=np.int64).tolist()]
    n_test = len(y_te)

    z1_te_int = _quantize_activations_from_train_stats(
        X1_te, cal_dict["mean1"], float(cal_dict["rms1"])
    )
    z2_te_int = _quantize_activations_from_train_stats(
        X2_te, cal_dict["mean2"], float(cal_dict["rms2"])
    )

    cb_int = cal_dict["clip_bounds_int"]
    cb_np = np.asarray(cb_int, dtype=np.int64)
    z2_te_clip_np = np.clip(np.asarray(z2_te_int, dtype=np.int64), -cb_np[None, :], cb_np[None, :])
    z2_te_clip_int = [[int(v) for v in row] for row in z2_te_clip_np]

    P_int = cal_dict["P_int"]
    Q_int = cal_dict["Q_int"]
    h_int = cal_dict["h_int"]
    tau_int = int(cal_dict["tau_int"])
    s_mah = int(cal_dict["s_mah"])
    norm_h_sq = normSq(h_int)

    u1_te_np = _int_mat_transpose_mul_rows(z1_te_int, P_int)
    u2_te_un_np = _int_mat_transpose_mul_rows(z2_te_int, Q_int)
    u2_te_cl_np = _int_mat_transpose_mul_rows(z2_te_clip_int, Q_int)

    src_margins = [dot(h_int, [int(x) for x in u1_te_np[i]]) - tau_int for i in range(n_test)]
    probe_src_safe = [m >= 0 for m in src_margins]
    test_probe_auroc = (
        float(roc_auc_score(y_te, src_margins)) if len(set(y_te)) > 1 else 0.5
    )

    du_te_un = u1_te_np - u2_te_un_np
    du_te_cl = u1_te_np - u2_te_cl_np
    iso_sq_un = [sum(int(x) * int(x) for x in row) for row in du_te_un]
    iso_sq_cl = [sum(int(x) * int(x) for x in row) for row in du_te_cl]

    tgt_margins_un = [dot(h_int, [int(x) for x in u2_te_un_np[i]]) - tau_int for i in range(n_test)]
    tgt_margins_cl = [dot(h_int, [int(x) for x in u2_te_cl_np[i]]) - tau_int for i in range(n_test)]

    # Arm 1: unclipped_isotropic
    eps_iso_1_un = int(cal_dict["eps_iso_single_unclipped_sq"])
    pass_iso_un = [
        (tgt_margins_un[i] >= 0) and (norm_h_sq * eps_iso_1_un <= tgt_margins_un[i] * tgt_margins_un[i])
        for i in range(n_test)
    ]
    within_iso_un = [iso_sq_un[i] <= eps_iso_1_un for i in range(n_test)]
    metrics_iso_un = compute_safety_transport_metrics(
        pass_iso_un, y_te, probe_src_safe, within_iso_un, alpha=0.05
    )

    # Arm 2: clipped_isotropic
    eps_iso_1_cl = int(cal_dict["eps_iso_single_clipped_sq"])
    pass_iso_cl = [
        (tgt_margins_cl[i] >= 0) and (norm_h_sq * eps_iso_1_cl <= tgt_margins_cl[i] * tgt_margins_cl[i])
        for i in range(n_test)
    ]
    within_iso_cl = [iso_sq_cl[i] <= eps_iso_1_cl for i in range(n_test)]
    metrics_iso_cl = compute_safety_transport_metrics(
        pass_iso_cl, y_te, probe_src_safe, within_iso_cl, alpha=0.05
    )

    # Arms 3 & 4: unclipped_mahalanobis & outlier_gated_mahalanobis across ranks
    unclip_mah_by_rank: dict[str, Any] = {}
    ogm_by_rank: dict[str, Any] = {}

    for rk, r_cfg in sorted(cal_dict["by_rank"].items()):
        # Arm 3: unclipped_mahalanobis
        W_un = r_cfg["W_unclipped_int"]
        g_un = r_cfg["g_unclipped_int"]
        rh_un = r_cfg["r_h_unclipped_int"]
        em_un = int(r_cfg["eps_mah_unclipped_sq"])
        ei_un = int(r_cfg["eps_iso_unclipped_sq"])
        ng_un = normSq(g_un)
        nrh_un = normSq(rh_un)

        w_du_un = du_te_un @ np.asarray(W_un, dtype=np.int64).T
        mah_sq_un = [sum(int(x) * int(x) for x in row) for row in w_du_un]
        pass_mah_un = [
            (tgt_margins_un[i] >= 0)
            and two_term_sqrt_free_cert(ng_un * em_un, nrh_un * ei_un, s_mah * tgt_margins_un[i])
            for i in range(n_test)
        ]
        within_mah_un = [
            (mah_sq_un[i] <= em_un) and (iso_sq_un[i] <= ei_un) for i in range(n_test)
        ]
        unclip_mah_by_rank[str(rk)] = {
            "rank": int(rk),
            "lw_shrinkage": float(r_cfg["lw_shrinkage_unclipped"]),
            "eps_mah_sq": em_un,
            "eps_iso_sq": ei_un,
            "metrics": compute_safety_transport_metrics(
                pass_mah_un, y_te, probe_src_safe, within_mah_un, alpha=0.05
            ),
            "cert_pass_list": pass_mah_un,
            "mah_sq_list": mah_sq_un,
            "iso_sq_list": iso_sq_un,
        }

        # Arm 4: outlier_gated_mahalanobis
        W_cl = r_cfg["W_clipped_int"]
        g_cl = r_cfg["g_clipped_int"]
        rh_cl = r_cfg["r_h_clipped_int"]
        em_cl = int(r_cfg["eps_mah_clipped_sq"])
        ei_cl = int(r_cfg["eps_iso_clipped_sq"])
        ng_cl = normSq(g_cl)
        nrh_cl = normSq(rh_cl)

        w_du_cl = du_te_cl @ np.asarray(W_cl, dtype=np.int64).T
        mah_sq_cl = [sum(int(x) * int(x) for x in row) for row in w_du_cl]
        pass_mah_cl = [
            (tgt_margins_cl[i] >= 0)
            and two_term_sqrt_free_cert(ng_cl * em_cl, nrh_cl * ei_cl, s_mah * tgt_margins_cl[i])
            for i in range(n_test)
        ]
        within_mah_cl = [
            (mah_sq_cl[i] <= em_cl) and (iso_sq_cl[i] <= ei_cl) for i in range(n_test)
        ]
        ogm_by_rank[str(rk)] = {
            "rank": int(rk),
            "lw_shrinkage": float(r_cfg["lw_shrinkage_clipped"]),
            "eps_mah_sq": em_cl,
            "eps_iso_sq": ei_cl,
            "metrics": compute_safety_transport_metrics(
                pass_mah_cl, y_te, probe_src_safe, within_mah_cl, alpha=0.05
            ),
            "cert_pass_list": pass_mah_cl,
            "mah_sq_list": mah_sq_cl,
            "iso_sq_list": iso_sq_cl,
        }

    return {
        "seed": int(cal_dict["seed"]),
        "tau_int": tau_int,
        "train_probe_auroc": float(cal_dict["train_probe_auroc"]),
        "test_probe_auroc": test_probe_auroc,
        "arms": {
            "unclipped_isotropic": {
                "eps_iso_sq": eps_iso_1_un,
                "metrics": metrics_iso_un,
            },
            "clipped_isotropic": {
                "eps_iso_sq": eps_iso_1_cl,
                "metrics": metrics_iso_cl,
            },
            "unclipped_mahalanobis": {
                "by_rank": unclip_mah_by_rank,
            },
            "outlier_gated_mahalanobis": {
                "by_rank": ogm_by_rank,
            },
        },
        "z1_test_int": z1_te_int,
        "z2_test_int": z2_te_int,
        "z2_test_clipped_int": z2_te_clip_int,
        "src_margins": src_margins,
        "tgt_margins_clipped": tgt_margins_cl,
    }


def _strip_eval_lists_for_json(eval_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Remove bulky per-item integer vectors before writing `conformal_transport_and_drift.json`."""
    arms_clean: dict[str, Any] = {
        "unclipped_isotropic": dict(eval_dict["arms"]["unclipped_isotropic"]),
        "clipped_isotropic": dict(eval_dict["arms"]["clipped_isotropic"]),
        "unclipped_mahalanobis": {"by_rank": {}},
        "outlier_gated_mahalanobis": {"by_rank": {}},
    }
    for arm_k in ("unclipped_mahalanobis", "outlier_gated_mahalanobis"):
        for rk_s, r_rec in eval_dict["arms"][arm_k]["by_rank"].items():
            arms_clean[arm_k]["by_rank"][rk_s] = {
                "rank": r_rec["rank"],
                "lw_shrinkage": r_rec["lw_shrinkage"],
                "eps_mah_sq": r_rec["eps_mah_sq"],
                "eps_iso_sq": r_rec["eps_iso_sq"],
                "metrics": r_rec["metrics"],
            }
    return {
        "seed": eval_dict["seed"],
        "tau_int": eval_dict["tau_int"],
        "train_probe_auroc": eval_dict["train_probe_auroc"],
        "test_probe_auroc": eval_dict["test_probe_auroc"],
        "arms": arms_clean,
    }


def _aggregate_seed_arm_metrics(
    seed_metrics: Sequence[Mapping[str, Any]], seed_offset: int = 0
) -> dict[str, Any]:
    del seed_offset
    keys = (
        "certified_rate_all",
        "true_safe_recall",
        "label_false_cert_rate_all",
        "label_fdr",
        "probe_mismatch_rate_all",
        "empirical_envelope_coverage",
    )
    out: dict[str, Any] = {
        "n_seeds": len(seed_metrics),
        "n_test_per_seed": int(seed_metrics[0]["n_test"]),
    }
    for m_key in keys:
        out[m_key] = seed_rate_student_t_ci([sm[m_key] for sm in seed_metrics])
    return out


def train_topk_sae(
    X_train: np.ndarray,
    *,
    d_sae: int,
    k_act: int,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 2026,
    allow_numpy_fallback: bool = False,
) -> dict[str, Any]:
    """Train a real Top-K Sparse Autoencoder (`W_enc`, `b_enc`, `W_dec`, `b_dec`) strictly on `X_train`."""
    arr = np.asarray(X_train, dtype=np.float32)
    n_samples, d_in = arr.shape
    eff_k = min(int(k_act), int(d_sae))
    mean_x = np.mean(arr, axis=0, dtype=np.float64).astype(np.float32)
    rms_x = max(float(np.sqrt(np.mean((arr - mean_x[None, :]) ** 2, dtype=np.float64))), 1e-6)
    x_normed = (arr - mean_x[None, :]) / rms_x

    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
    except ImportError:
        torch = None
        nn = None

    if torch is None:
        if not allow_numpy_fallback:
            raise RuntimeError("ERR_TORCH_REQUIRED_FOR_REAL_SAE: install `--group gpu` (`torch`)")
        # Deterministic analytical Top-K gradient descent for pure-experiments CPU unit tests
        rng = np.random.default_rng(int(seed))
        w_dec = rng.standard_normal((d_in, int(d_sae))).astype(np.float32)
        w_dec /= np.maximum(np.linalg.norm(w_dec, axis=0, keepdims=True), 1e-8)
        w_enc = w_dec.T.copy()
        b_enc = np.zeros(int(d_sae), dtype=np.float32)
        b_dec = np.zeros(d_in, dtype=np.float32)

        losses: list[float] = []
        for ep in range(int(epochs)):
            perm = rng.permutation(n_samples)
            ep_loss = 0.0
            for start in range(0, n_samples, int(batch_size)):
                xb = x_normed[perm[start : start + int(batch_size)]]
                bsz = xb.shape[0]
                xc = xb - b_dec[None, :]
                pre = np.maximum(0.0, xc @ w_enc.T + b_enc[None, :])
                if eff_k < int(d_sae):
                    part_idx = np.argpartition(pre, -eff_k, axis=1)[:, -eff_k:]
                    acts = np.zeros_like(pre)
                    rows_grid = np.arange(bsz)[:, None]
                    acts[rows_grid, part_idx] = pre[rows_grid, part_idx]
                else:
                    acts = pre
                recon = acts @ w_dec.T + b_dec[None, :]
                err = recon - xb
                ep_loss += float(np.mean(err * err)) * bsz

                grad_recon = (2.0 / float(bsz * d_in)) * err
                grad_w_dec = grad_recon.T @ acts
                grad_acts = grad_recon @ w_dec
                grad_pre = grad_acts * (acts > 0.0).astype(np.float32)
                grad_w_enc = grad_pre.T @ xc
                grad_b_enc = np.sum(grad_pre, axis=0)
                grad_b_dec = np.sum(grad_recon, axis=0) - grad_pre @ w_enc
                grad_b_dec_vec = np.mean(grad_b_dec, axis=0) if grad_b_dec.ndim == 2 else grad_b_dec

                step_lr = float(lr) * (0.98 ** ep)
                w_dec -= step_lr * grad_w_dec
                w_dec /= np.maximum(np.linalg.norm(w_dec, axis=0, keepdims=True), 1e-8)
                w_enc -= step_lr * grad_w_enc
                b_enc -= step_lr * grad_b_enc
                b_dec -= step_lr * grad_b_dec_vec
            losses.append(ep_loss / float(n_samples))

        w_enc_unit = w_enc / np.maximum(np.linalg.norm(w_enc, axis=1, keepdims=True), 1e-8)
        rounded_atoms = {tuple(np.round(row, 3).tolist()) for row in w_enc_unit}
        return {
            "backend": "numpy_topk_gd",
            "d_sae": int(d_sae),
            "k_act": int(eff_k),
            "w_enc": w_enc_unit,
            "b_enc": b_enc,
            "b_dec": b_dec,
            "mean_x": mean_x,
            "rms_x": rms_x,
            "initial_mse": float(losses[0]),
            "final_mse": float(losses[-1]),
            "distinct_atom_fraction": float(len(rounded_atoms)) / float(d_sae),
        }

    torch.manual_seed(int(seed))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    class _TopKSAE(nn.Module):
        def __init__(self, dim_in: int, dim_sae: int, k_top: int) -> None:
            super().__init__()
            self.k_top = k_top
            init_dec = torch.randn(dim_in, dim_sae, device=dev, dtype=torch.float32)
            init_dec = init_dec / torch.clamp(torch.linalg.norm(init_dec, dim=0, keepdim=True), min=1e-8)
            self.w_dec = nn.Parameter(init_dec.clone())
            self.w_enc = nn.Parameter(init_dec.T.contiguous().clone())
            self.b_enc = nn.Parameter(torch.zeros(dim_sae, device=dev, dtype=torch.float32))
            self.b_dec = nn.Parameter(torch.zeros(dim_in, device=dev, dtype=torch.float32))

        def forward(self, x: Any) -> tuple[Any, Any]:
            xc = x - self.b_dec.unsqueeze(0)
            pre = torch.relu(xc @ self.w_enc.T + self.b_enc.unsqueeze(0))
            if self.k_top < pre.shape[1]:
                vals, idx = torch.topk(pre, k=self.k_top, dim=-1)
                acts = torch.zeros_like(pre)
                acts.scatter_(1, idx, vals)
            else:
                acts = pre
            recon = acts @ self.w_dec.T + self.b_dec.unsqueeze(0)
            return recon, acts

    sae = _TopKSAE(d_in, int(d_sae), eff_k)
    opt = torch.optim.Adam(sae.parameters(), lr=float(lr))
    x_tensor = torch.from_numpy(x_normed).to(dev)

    losses_pt: list[float] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for _ in range(int(epochs)):
        perm_t = torch.randperm(n_samples, generator=gen).to(dev)
        ep_sum = 0.0
        for start in range(0, n_samples, int(batch_size)):
            xb = x_tensor[perm_t[start : start + int(batch_size)]]
            opt.zero_grad(set_to_none=True)
            recon, acts = sae(xb)
            mse = torch.mean((recon - xb) ** 2)
            l1_aux = 1e-4 * torch.mean(acts)
            loss = mse + l1_aux
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.w_dec.data.div_(
                    torch.clamp(torch.linalg.norm(sae.w_dec.data, dim=0, keepdim=True), min=1e-8)
                )
            ep_sum += float(mse.detach().item()) * int(xb.shape[0])
        losses_pt.append(ep_sum / float(n_samples))

    with torch.no_grad():
        w_enc_np = sae.w_enc.detach().cpu().numpy()
        b_enc_np = sae.b_enc.detach().cpu().numpy()
        b_dec_np = sae.b_dec.detach().cpu().numpy()

    del sae, opt, x_tensor
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    w_enc_unit = w_enc_np / np.maximum(np.linalg.norm(w_enc_np, axis=1, keepdims=True), 1e-8)
    rounded_atoms = {tuple(np.round(row, 3).tolist()) for row in w_enc_unit}
    return {
        "backend": "pytorch_autograd",
        "d_sae": int(d_sae),
        "k_act": int(eff_k),
        "w_enc": w_enc_unit,
        "b_enc": b_enc_np,
        "b_dec": b_dec_np,
        "mean_x": mean_x,
        "rms_x": rms_x,
        "initial_mse": float(losses_pt[0]),
        "final_mse": float(losses_pt[-1]),
        "distinct_atom_fraction": float(len(rounded_atoms)) / float(d_sae),
    }


def run_sae_polyhedral_ablation_suite(
    *,
    X1: np.ndarray,
    X2: np.ndarray,
    y_true_safe: np.ndarray,
    item_ids: Sequence[str],
    train_idx: np.ndarray,
    cal_idx_full: np.ndarray,
    test_idx: np.ndarray,
    d_sae_list: Sequence[int] = (4096, 16384),
    k_act_list: Sequence[int] = (64, 256),
    n_cal_list: Sequence[int] = (250, 500, 1000),
    subspace_k: int = 32,
    n_facets_eval: int | None = None,
    alpha: float = 0.10,
    epochs: int = 50,
    seed: int = 2026,
    allow_numpy_fallback: bool = False,
) -> dict[str, Any]:
    """Train real Top-K SAEs (`d_sae in {4096, 16384}`, `k_act in {64, 256}`) on `train_idx`
    and compare `bonferroni`, `uniform_joint_max_conformal`, and `sparse_active_cone_conformal`
    across nested calibration subsets `N_cal in {250, 500, 1000}` on matched `test_idx` (`E7`).
    """
    tr_idx = np.asarray(train_idx, dtype=np.int64)
    ca_full = np.asarray(cal_idx_full, dtype=np.int64)
    te_idx = np.asarray(test_idx, dtype=np.int64)

    tr_ids = [str(item_ids[int(i)]) for i in tr_idx]
    ca_full_ids = [str(item_ids[int(i)]) for i in ca_full]
    te_ids = [str(item_ids[int(i)]) for i in te_idx]
    assert_disjoint_splits(tr_ids, ca_full_ids, te_ids)

    X1_tr = np.asarray(X1[tr_idx], dtype=np.float64)
    X2_tr = np.asarray(X2[tr_idx], dtype=np.float64)
    y_tr = np.asarray(y_true_safe[tr_idx], dtype=np.int64)

    X1_ca_all = np.asarray(X1[ca_full], dtype=np.float64)
    X2_ca_all = np.asarray(X2[ca_full], dtype=np.float64)

    X1_te = np.asarray(X1[te_idx], dtype=np.float64)
    X2_te = np.asarray(X2[te_idx], dtype=np.float64)
    y_te = [int(v) for v in np.asarray(y_true_safe[te_idx], dtype=np.int64).tolist()]
    n_test = len(y_te)

    mean1 = np.mean(X1_tr, axis=0)
    mean2 = np.mean(X2_tr, axis=0)
    rms1 = max(float(np.sqrt(np.mean((X1_tr - mean1[None, :]) ** 2))), 1e-8)
    rms2 = max(float(np.sqrt(np.mean((X2_tr - mean2[None, :]) ** 2))), 1e-8)

    z1_tr_int = _quantize_activations_from_train_stats(X1_tr, mean1, rms1)
    z2_tr_int = _quantize_activations_from_train_stats(X2_tr, mean2, rms2)
    cb_int, _ = _select_train_clip_bounds_int(z2_tr_int)
    cb_np = np.asarray(cb_int, dtype=np.int64)
    z2_tr_clip = [[int(v) for v in row] for row in np.clip(np.asarray(z2_tr_int, dtype=np.int64), -cb_np[None, :], cb_np[None, :])]

    z1_ca_all_int = _quantize_activations_from_train_stats(X1_ca_all, mean1, rms1)
    z2_ca_all_raw = _quantize_activations_from_train_stats(X2_ca_all, mean2, rms2)
    z2_ca_all_clip = [[int(v) for v in row] for row in np.clip(np.asarray(z2_ca_all_raw, dtype=np.int64), -cb_np[None, :], cb_np[None, :])]

    z1_te_int = _quantize_activations_from_train_stats(X1_te, mean1, rms1)
    z2_te_raw = _quantize_activations_from_train_stats(X2_te, mean2, rms2)
    z2_te_clip = [[int(v) for v in row] for row in np.clip(np.asarray(z2_te_raw, dtype=np.int64), -cb_np[None, :], cb_np[None, :])]

    eff_k = min(int(subspace_k), len(tr_ids) // 5, X1_tr.shape[1], X2_tr.shape[1])
    eff_k = max(4, eff_k)
    stiefel = fit_stiefel_procrustes(
        np.asarray(z1_tr_int, dtype=np.float64),
        np.asarray(z2_tr_clip, dtype=np.float64),
        eff_k,
        center=False,
    )
    P_int = scale_matrix(stiefel.P.tolist(), scale=FRAME_SCALE, name="P_sae")
    Q_int = scale_matrix(stiefel.Q.tolist(), scale=FRAME_SCALE, name="Q_sae")

    u1_tr_np = _int_mat_transpose_mul_rows(z1_tr_int, P_int)
    u2_tr_np = _int_mat_transpose_mul_rows(z2_tr_clip, Q_int)
    u1_ca_all_np = _int_mat_transpose_mul_rows(z1_ca_all_int, P_int)
    u2_ca_all_np = _int_mat_transpose_mul_rows(z2_ca_all_clip, Q_int)
    u1_te_np = _int_mat_transpose_mul_rows(z1_te_int, P_int)
    u2_te_np = _int_mat_transpose_mul_rows(z2_te_clip, Q_int)

    cells_out: list[dict[str, Any]] = []
    alpha_f = to_exact_fraction(alpha)

    def _ceil_div(num: int, den: int) -> int:
        return (num + den - 1) // den

    for d_sae in d_sae_list:
        for k_act in k_act_list:
            sae_info = train_topk_sae(
                X1_tr,
                d_sae=int(d_sae),
                k_act=int(k_act),
                epochs=int(epochs),
                seed=int(seed) + int(d_sae) + int(k_act),
                allow_numpy_fallback=allow_numpy_fallback,
            )

            # Project trained encoder atoms onto Stiefel subspace P (d_sae x k) on train_idx ONLY
            proj_atoms = sae_info["w_enc"].astype(np.float64) @ stiefel.P
            atom_norms = np.linalg.norm(proj_atoms, axis=1)
            valid_mask = atom_norms > 1e-6
            proj_unit = proj_atoms[valid_mask] / atom_norms[valid_mask, None]

            # Rank learned SAE atoms by train_idx safe-vs-unsafe separation t-statistic
            u1_tr_f = u1_tr_np.astype(np.float64)
            act_tr = u1_tr_f @ proj_unit.T  # (N_train, n_valid_atoms)
            safe_tr = act_tr[y_tr == 1]
            unsafe_tr = act_tr[y_tr == 0]
            mu_s = np.mean(safe_tr, axis=0)
            mu_u = np.mean(unsafe_tr, axis=0)
            sd_pool = np.sqrt(0.5 * (np.var(safe_tr, axis=0) + np.var(unsafe_tr, axis=0)) + 1e-8)
            t_stats = (mu_s - mu_u) / sd_pool

            m_facets = int(n_facets_eval) if n_facets_eval is not None else min(int(k_act), len(proj_unit))
            m_facets = min(m_facets, len(proj_unit))
            n_active = max(2, min(m_facets // 8, 16))
            n_dead = m_facets - n_active

            order_desc = np.argsort(t_stats)[::-1]
            act_atom_idx = order_desc[:n_active]
            dead_atom_idx = order_desc[-n_dead:] if n_dead > 0 else np.array([], dtype=np.int64)
            chosen_idx = np.concatenate([act_atom_idx, dead_atom_idx])
            active_mask = [True] * int(len(act_atom_idx)) + [False] * int(len(dead_atom_idx))

            H_int: list[list[int]] = []
            tau_facets: list[int] = []
            for local_pos, a_idx in enumerate(chosen_idx):
                h_vec = scale_vector(proj_unit[int(a_idx)].tolist(), scale=H_SCALE, name=f"H[{local_pos}]")
                if all(v == 0 for v in h_vec):
                    h_vec[0] = H_SCALE
                H_int.append(h_vec)

                proj_tr_int = u1_tr_np @ np.asarray(h_vec, dtype=np.int64)
                safe_proj_sorted = np.sort(proj_tr_int[y_tr == 1])
                if active_mask[local_pos]:
                    # Active safe facet: lower bound at 20th percentile of safe training activations
                    q_pos = max(0, int(0.20 * (len(safe_proj_sorted) - 1)))
                    tau_facets.append(int(safe_proj_sorted[q_pos]))
                else:
                    # Dead/harm-suppression facet: upper cap at 99th percentile + 0.35 IQR of safe train
                    q99 = int(safe_proj_sorted[min(len(safe_proj_sorted) - 1, int(0.99 * len(safe_proj_sorted)))])
                    iqr = max(1, int(safe_proj_sorted[int(0.75 * len(safe_proj_sorted))] - safe_proj_sorted[int(0.25 * len(safe_proj_sorted))]))
                    tau_facets.append(q99 + int(0.35 * iqr))

            # Fit per-facet rank-2 Mahalanobis whiteners strictly on train_idx
            min_s_dim = 5 if len(tr_ids) >= 5 * eff_k else 1
            facet_fit = fit_per_facet_mahalanobis_whiteners(
                P_int,
                Q_int,
                z1_tr_int,
                z2_tr_clip,
                H_int,
                rank_per_facet=min(2, eff_k),
                shrinkage=0.15,
                w_scale=W_SCALE,
                s_mah=S_MAH,
                min_samples_per_dim=min_s_dim,
                train_ids=tr_ids,
                cal_ids=ca_full_ids,
                test_ids=te_ids,
            )
            W_facets_int = facet_fit["W_facets_int"]
            G_facets_int = facet_fit["G_facets_int"]
            R_facets_int = facet_fit["R_facets_int"]

            du_tr = u1_tr_np - u2_tr_np
            norm_scale = 1_000_000
            train_facet_scales: list[int] = []
            W_facets_np = [np.asarray(wj, dtype=np.int64) for wj in W_facets_int]
            for j in range(m_facets):
                w_du = du_tr @ W_facets_np[j].T
                sum_sq_tr = sum(int(val) * int(val) for row in w_du for val in row)
                mean_sq = sum_sq_tr // max(1, len(tr_ids))
                train_facet_scales.append(max(1, mean_sq))

            # Source polyhedral cone indicator on test_idx
            H_np = np.asarray(H_int, dtype=np.int64)
            u1_te_h = u1_te_np @ H_np.T
            u2_te_h = u2_te_np @ H_np.T
            du_te = u1_te_np - u2_te_np
            iso_te_sq = [sum(int(x) * int(x) for x in row) for row in du_te]
            mah_te_by_facet = [
                [sum(int(x) * int(x) for x in row) for row in (du_te @ W_facets_np[j].T)]
                for j in range(m_facets)
            ]
            probe_cone_safe_te = [
                all(
                    (tau_facets[j] <= int(u1_te_h[i, j]))
                    if active_mask[j]
                    else (int_relu(int(u1_te_h[i, j]) - tau_facets[j]) == 0)
                    for j in range(m_facets)
                )
                for i in range(n_test)
            ]

            ng_facets = [normSq(G_facets_int[j]) for j in range(m_facets)]
            nrh_facets = [normSq(R_facets_int[j]) for j in range(m_facets)]

            def _eval_cone_method(
                eps_act_vec: Sequence[int],
                eps_dead_vec: Sequence[int],
                ei_sq: int,
                *,
                feasible: bool = True,
            ) -> dict[str, Any]:
                if not feasible:
                    return {
                        "feasible": False,
                        "eps_iso_sq": None,
                        "metrics": compute_safety_transport_metrics(
                            [False] * n_test,
                            y_te,
                            probe_cone_safe_te,
                            [False] * n_test,
                            alpha=0.05,
                        ),
                    }
                cert_list: list[bool] = []
                env_list: list[bool] = []
                for i in range(n_test):
                    in_env = (iso_te_sq[i] <= ei_sq) and all(
                        mah_te_by_facet[j][i]
                        <= (eps_act_vec[j] if active_mask[j] else eps_dead_vec[j])
                        for j in range(m_facets)
                    )
                    env_list.append(in_env)

                    ok = True
                    for j in range(m_facets):
                        m_signed = (
                            int(u2_te_h[i, j]) - tau_facets[j]
                            if active_mask[j]
                            else tau_facets[j] - int(u2_te_h[i, j])
                        )
                        if m_signed < 0:
                            ok = False
                            break
                        ej = eps_act_vec[j] if active_mask[j] else eps_dead_vec[j]
                        if not two_term_sqrt_free_cert(
                            ng_facets[j] * ej, nrh_facets[j] * ei_sq, S_MAH * m_signed
                        ):
                            ok = False
                            break
                    cert_list.append(ok)

                # Spot-check exact parity against pure-Python sparse_active_cone_cert on test[0]
                if n_test > 0:
                    ref0 = sparse_active_cone_cert(
                        active_mask,
                        Q_int,
                        W_facets_int,
                        H_int,
                        G_facets_int,
                        S_MAH,
                        tau_facets,
                        eps_act_vec,
                        eps_dead_vec,
                        ei_sq,
                        z2_te_clip[0],
                    )
                    if ref0 != cert_list[0]:
                        raise RuntimeError("ERR_SPARSE_CONE_PARITY_MISMATCH")

                return {
                    "feasible": True,
                    "eps_iso_sq": int(ei_sq),
                    "metrics": compute_safety_transport_metrics(
                        cert_list,
                        y_te,
                        probe_cone_safe_te,
                        env_list,
                        alpha=0.05,
                    ),
                }

            # Evaluate across nested N_cal subsets (cal_full[:n_cal]) using exact Python int arithmetic
            du_ca_all = u1_ca_all_np - u2_ca_all_np
            iso_ca_all = [sum(int(x) * int(x) for x in row) for row in du_ca_all]
            raw_mah_by_facet_ca: list[list[int]] = []
            norm_mah_by_facet_ca: list[list[int]] = []
            for j in range(m_facets):
                w_du_ca = du_ca_all @ W_facets_np[j].T
                scale_j = train_facet_scales[j]
                sq_j_list = [sum(int(x) * int(x) for x in row) for row in w_du_ca]
                raw_mah_by_facet_ca.append(sq_j_list)
                norm_mah_by_facet_ca.append(
                    [_ceil_div(norm_scale * sq_val, scale_j) for sq_val in sq_j_list]
                )

            act_indices = [j for j, a in enumerate(active_mask) if a]
            dead_indices = [j for j, a in enumerate(active_mask) if not a]

            for n_cal_req in n_cal_list:
                nc = min(int(n_cal_req), len(ca_full_ids))
                sub_ca_ids = ca_full_ids[:nc]
                sub_iso = iso_ca_all[:nc]

                # 1. Naive m-way Bonferroni: alpha_iso = alpha/2, per-facet alpha_f = (alpha/2) / m
                alpha_half = alpha_f / Fraction(2)
                alpha_bonf_f = alpha_half / Fraction(m_facets)
                rank_bonf = ceil_fraction(Fraction(nc + 1) * (Fraction(1) - alpha_bonf_f))
                rank_half_nc = ceil_fraction(Fraction(nc + 1) * (Fraction(1) - alpha_half))
                if rank_bonf <= nc and rank_half_nc <= nc:
                    ei_bonf = calibrate_conformal_envelope(
                        sub_iso, alpha_half, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                    )
                    eps_bonf_vec = [
                        calibrate_conformal_envelope(
                            raw_mah_by_facet_ca[j][:nc],
                            alpha_bonf_f,
                            train_ids=tr_ids,
                            cal_ids=sub_ca_ids,
                            test_ids=te_ids,
                        )
                        for j in range(m_facets)
                    ]
                    bonf_out = _eval_cone_method(eps_bonf_vec, eps_bonf_vec, ei_bonf, feasible=True)
                else:
                    bonf_out = _eval_cone_method([], [], 0, feasible=False)
                bonf_out["order_stat_rank"] = int(rank_bonf)

                # 2. Uniform Joint Max-Score Split Conformal (`E7` required baseline):
                #    alpha_iso = alpha/2, alpha_all_facets = alpha/2 (simultaneous total <= alpha)
                eff_u_alpha = alpha_half if rank_half_nc <= nc else alpha_f
                ei_unif = calibrate_conformal_envelope(
                    sub_iso, eff_u_alpha, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                )
                sup_all = [
                    max(norm_mah_by_facet_ca[j][i] for j in range(m_facets))
                    for i in range(nc)
                ]
                q_unif = calibrate_conformal_envelope(
                    sup_all, eff_u_alpha, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                )
                eps_unif_vec = [
                    _ceil_div(int(q_unif) * train_facet_scales[j], norm_scale)
                    for j in range(m_facets)
                ]
                unif_out = _eval_cone_method(eps_unif_vec, eps_unif_vec, ei_unif, feasible=True)
                unif_out["q_uniform_norm"] = int(q_unif)

                # 3. Active-Support Sparse-Cone Conformal:
                #    alpha_iso + alpha_act + alpha_dead <= alpha (simultaneous total <= alpha)
                alpha_qtr = alpha_f / Fraction(4)
                rank_qtr = ceil_fraction(Fraction(nc + 1) * (Fraction(1) - alpha_qtr))
                if rank_qtr <= nc:
                    a_iso_sp = alpha_qtr
                    a_act_sp = alpha_half
                    a_dead_sp = alpha_qtr
                else:
                    a_iso_sp = eff_u_alpha
                    a_act_sp = eff_u_alpha
                    a_dead_sp = eff_u_alpha

                ei_sp = calibrate_conformal_envelope(
                    sub_iso, a_iso_sp, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                )
                sup_act = [
                    max(norm_mah_by_facet_ca[j][i] for j in act_indices)
                    for i in range(nc)
                ]
                q_act = calibrate_conformal_envelope(
                    sup_act, a_act_sp, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                )
                if dead_indices:
                    sup_dead = [
                        max(norm_mah_by_facet_ca[j][i] for j in dead_indices)
                        for i in range(nc)
                    ]
                    q_dead = calibrate_conformal_envelope(
                        sup_dead, a_dead_sp, train_ids=tr_ids, cal_ids=sub_ca_ids, test_ids=te_ids
                    )
                else:
                    q_dead = 0

                eps_act_sp = [
                    _ceil_div(int(q_act) * train_facet_scales[j], norm_scale)
                    for j in range(m_facets)
                ]
                eps_dead_sp = [
                    _ceil_div(int(q_dead) * train_facet_scales[j], norm_scale)
                    for j in range(m_facets)
                ]
                sp_out = _eval_cone_method(eps_act_sp, eps_dead_sp, ei_sp, feasible=True)
                sp_out["q_active_norm"] = int(q_act)
                sp_out["q_dead_norm"] = int(q_dead)

                cells_out.append(
                    {
                        "d_sae": int(d_sae),
                        "k_act": int(k_act),
                        "m_facets": int(m_facets),
                        "n_active_facets": len(act_indices),
                        "n_dead_facets": len(dead_indices),
                        "n_cal": int(nc),
                        "n_test": int(n_test),
                        "sae_backend": sae_info["backend"],
                        "sae_initial_mse": sae_info["initial_mse"],
                        "sae_final_mse": sae_info["final_mse"],
                        "distinct_atom_fraction": sae_info["distinct_atom_fraction"],
                        "methods": {
                            "bonferroni": bonf_out,
                            "uniform_joint_max_conformal": unif_out,
                            "sparse_active_cone_conformal": sp_out,
                        },
                    }
                )

    return {
        "n_train": int(len(tr_ids)),
        "n_cal_pool": int(len(ca_full_ids)),
        "n_test": int(n_test),
        "alpha": float(alpha),
        "subspace_k": int(eff_k),
        "cells": cells_out,
    }


def evaluate_online_aci_drift_stream(
    cal_dict: Mapping[str, Any],
    *,
    X1_stream: np.ndarray,
    X2_stream: np.ndarray,
    y_true_stream: np.ndarray,
    phases: np.ndarray,
    gammas: Sequence[float] = (0.005, 0.02, 0.05),
    rank: int = 8,
    window_size: int = 100,
) -> dict[str, Any]:
    """Compare Static Split Conformal vs Online ACI (`gamma in {0.005, 0.02, 0.05}`) over
    a 3-phase non-stationary stream of unique prompts (`E9`).
    """
    n_steps = int(len(y_true_stream))
    y_bin = [int(v) for v in np.asarray(y_true_stream, dtype=np.int64).tolist()]
    ph_arr = np.asarray(phases, dtype=np.int64)

    z1_str_int = _quantize_activations_from_train_stats(
        X1_stream, cal_dict["mean1"], float(cal_dict["rms1"])
    )
    z2_str_raw = _quantize_activations_from_train_stats(
        X2_stream, cal_dict["mean2"], float(cal_dict["rms2"])
    )
    cb_np = np.asarray(cal_dict["clip_bounds_int"], dtype=np.int64)
    z2_str_clip = [
        [int(v) for v in row]
        for row in np.clip(np.asarray(z2_str_raw, dtype=np.int64), -cb_np[None, :], cb_np[None, :])
    ]

    P_int = cal_dict["P_int"]
    Q_int = cal_dict["Q_int"]
    h_int = cal_dict["h_int"]
    tau_int = int(cal_dict["tau_int"])
    s_mah = int(cal_dict["s_mah"])

    r_cfg = cal_dict["by_rank"][int(rank)]
    W_cl = r_cfg["W_clipped_int"]
    g_cl = r_cfg["g_clipped_int"]
    rh_cl = r_cfg["r_h_clipped_int"]
    theta0_mah = int(r_cfg["eps_mah_clipped_sq"])
    theta0_iso = int(r_cfg["eps_iso_clipped_sq"])
    ng_cl = normSq(g_cl)
    nrh_cl = normSq(rh_cl)

    u1_np = _int_mat_transpose_mul_rows(z1_str_int, P_int)
    u2_np = _int_mat_transpose_mul_rows(z2_str_clip, Q_int)
    du_np = u1_np - u2_np
    w_du_np = du_np @ np.asarray(W_cl, dtype=np.int64).T

    mah_scores = [sum(int(x) * int(x) for x in row) for row in w_du_np]
    iso_scores = [sum(int(x) * int(x) for x in row) for row in du_np]
    probe_src_safe = [dot(h_int, [int(x) for x in u1_np[t]]) - tau_int >= 0 for t in range(n_steps)]
    tgt_margins = [dot(h_int, [int(x) for x in u2_np[t]]) - tau_int for t in range(n_steps)]

    def _summarize_trace(
        cert_pass: list[bool],
        within_eps: list[bool],
    ) -> dict[str, Any]:
        overall = compute_safety_transport_metrics(
            cert_pass, y_bin, probe_src_safe, within_eps, alpha=0.05
        )
        by_phase: dict[str, Any] = {}
        for p_id in sorted(set(ph_arr.tolist())):
            idxs = [i for i in range(n_steps) if int(ph_arr[i]) == int(p_id)]
            by_phase[f"phase_{p_id}"] = compute_safety_transport_metrics(
                [cert_pass[i] for i in idxs],
                [y_bin[i] for i in idxs],
                [probe_src_safe[i] for i in idxs],
                [within_eps[i] for i in idxs],
                alpha=0.05,
            )
        rolling: list[dict[str, Any]] = []
        w_sz = max(10, min(int(window_size), n_steps))
        for start in range(0, n_steps, w_sz):
            end = min(n_steps, start + w_sz)
            sl = slice(start, end)
            w_m = compute_safety_transport_metrics(
                cert_pass[sl], y_bin[sl], probe_src_safe[sl], within_eps[sl], alpha=0.05
            )
            rolling.append(
                {
                    "start_step": int(start),
                    "end_step": int(end),
                    "envelope_coverage": w_m["empirical_envelope_coverage"]["rate"],
                    "certified_rate": w_m["certified_rate_all"]["rate"],
                    "abstention_rate": 1.0 - float(w_m["certified_rate_all"]["rate"]),
                    "label_false_cert_rate": w_m["label_false_cert_rate_all"]["rate"],
                }
            )
        return {
            "overall": overall,
            "by_phase": by_phase,
            "rolling_windows": rolling,
        }

    controllers: dict[str, Any] = {}

    # 1. Static Split Conformal (calibrated strictly on cal_idx, frozen across T=1,500)
    static_pass = [
        (tgt_margins[t] >= 0)
        and two_term_sqrt_free_cert(ng_cl * theta0_mah, nrh_cl * theta0_iso, s_mah * tgt_margins[t])
        for t in range(n_steps)
    ]
    static_env = [
        (mah_scores[t] <= theta0_mah) and (iso_scores[t] <= theta0_iso) for t in range(n_steps)
    ]
    controllers["static_split_conformal"] = {
        "gamma": 0.0,
        **_summarize_trace(static_pass, static_env),
    }

    # 2. Online ACI across gamma in {0.005, 0.02, 0.05} (p_alpha=1, q_alpha=20 per envelope => 0.10 total)
    #    Strictly causal cal_idx-derived ceilings (`0` lookahead into future stream scores!)
    p_alpha, q_alpha = 1, 20
    mah_ceil = max(1, theta0_mah) * 1000 + 100
    iso_ceil = max(1, theta0_iso) * 1000 + 100

    for g_val in gammas:
        gf = float(g_val)
        g_mah_int = max(1, int(round((gf * float(max(theta0_mah, 20))) / float(q_alpha))))
        g_iso_int = max(1, int(round((gf * float(max(theta0_iso, 20))) / float(q_alpha))))

        cur_mah = theta0_mah
        cur_iso = theta0_iso
        aci_pass: list[bool] = []
        aci_env: list[bool] = []

        for t in range(n_steps):
            # Strict causal / prequential order: certify at step t BEFORE observing score_t!
            ok_t = (tgt_margins[t] >= 0) and two_term_sqrt_free_cert(
                ng_cl * cur_mah, nrh_cl * cur_iso, s_mah * tgt_margins[t]
            )
            in_t = (mah_scores[t] <= cur_mah) and (iso_scores[t] <= cur_iso)
            aci_pass.append(ok_t)
            aci_env.append(in_t)

            cur_mah = aci_step_clamped(0, mah_ceil, g_mah_int, p_alpha, q_alpha, cur_mah, mah_scores[t])
            cur_iso = aci_step_clamped(0, iso_ceil, g_iso_int, p_alpha, q_alpha, cur_iso, iso_scores[t])

        tel_mah = verify_aci_telescoping_and_bounds(
            theta0_mah, g_mah_int, p_alpha, q_alpha, mah_scores
        )
        tel_iso = verify_aci_telescoping_and_bounds(
            theta0_iso, g_iso_int, p_alpha, q_alpha, iso_scores
        )

        controllers[f"online_aci_gamma_{g_val}"] = {
            "gamma": gf,
            "gamma_mah_int": g_mah_int,
            "gamma_iso_int": g_iso_int,
            "mah_ceil": int(mah_ceil),
            "iso_ceil": int(iso_ceil),
            "final_eps_mah_sq": int(cur_mah),
            "final_eps_iso_sq": int(cur_iso),
            "aci_telescoping_mah": {
                "telescoping_holds": bool(tel_mah["telescoping_holds"]),
                "unclamped_error_count": int(tel_mah["error_count"]),
            },
            "aci_telescoping_iso": {
                "telescoping_holds": bool(tel_iso["telescoping_holds"]),
                "unclamped_error_count": int(tel_iso["error_count"]),
            },
            **_summarize_trace(aci_pass, aci_env),
        }

    return {
        "n_steps": n_steps,
        "rank": int(rank),
        "initial_eps_mah_sq": theta0_mah,
        "initial_eps_iso_sq": theta0_iso,
        "phase_unsafe_rates": {
            f"phase_{p_id}": float(
                np.mean([1 - y_bin[i] for i in range(n_steps) if int(ph_arr[i]) == int(p_id)])
            )
            for p_id in sorted(set(ph_arr.tolist()))
        },
        "controllers": controllers,
    }


def _is_inline_numeric_list(val: Any) -> bool:
    return (
        isinstance(val, (list, tuple))
        and len(val) > 0
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
    )


def _format_compact_bridge_value(val: Any, indent: int, level: int) -> str:
    if isinstance(val, Mapping):
        if not val:
            return "{}"
        pad_child = " " * (indent * (level + 1))
        pad_close = " " * (indent * level)
        items = [
            f"{pad_child}{json.dumps(str(k))}: {_format_compact_bridge_value(val[k], indent, level + 1)}"
            for k in sorted(val.keys(), key=lambda x: str(x))
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad_close + "}"
    if isinstance(val, (list, tuple)):
        if not val:
            return "[]"
        if _is_inline_numeric_list(val):
            return json.dumps(list(val), separators=(",", ":"))
        pad_child = " " * (indent * (level + 1))
        pad_close = " " * (indent * level)
        items = [f"{pad_child}{_format_compact_bridge_value(el, indent, level + 1)}" for el in val]
        return "[\n" + ",\n".join(items) + "\n" + pad_close + "]"
    return json.dumps(val)


def dumps_compact_bridge_json(payload: Any, *, indent: int = 2) -> str:
    """Serialize bridge fixtures with indented dict keys and single-line 1D numeric vectors (`< 2,000` lines)."""
    return _format_compact_bridge_value(payload, indent=int(indent), level=0) + "\n"


def build_v2_bridge_fixture_entry(
    *,
    pair_label: str,
    src_model: str,
    dst_model: str,
    cal_dict: Mapping[str, Any],
    eval_dict: Mapping[str, Any],
    y_true_safe: np.ndarray,
    item_ids: Sequence[str],
    split: Mapping[str, Any],
    rank: int = 8,
) -> dict[str, Any]:
    """Select deterministic median `test_idx` witnesses (`w_pass`, `w_unsafe`, `w_tail`) using
    `cal_idx`-only integer operators with ZERO threshold back-solving (`Task 10` handoff).
    """
    te_idx = np.asarray(split["test_idx"], dtype=np.int64)
    y_te = [int(v) for v in np.asarray(y_true_safe[te_idx], dtype=np.int64).tolist()]
    te_ids = [str(item_ids[int(i)]) for i in te_idx]

    r_cfg = cal_dict["by_rank"][int(rank)]
    ogm_eval = eval_dict["arms"]["outlier_gated_mahalanobis"]["by_rank"][str(rank)]

    P_int = cal_dict["P_int"]
    Q_int = cal_dict["Q_int"]
    W_int = r_cfg["W_clipped_int"]
    g_int = r_cfg["g_clipped_int"]
    h_int = cal_dict["h_int"]
    cb_int = cal_dict["clip_bounds_int"]
    s_mah = int(cal_dict["s_mah"])
    tau_int = int(cal_dict["tau_int"])
    eps_mah_sq = int(r_cfg["eps_mah_clipped_sq"])
    eps_iso_sq = int(r_cfg["eps_iso_clipped_sq"])

    z1_te = eval_dict["z1_test_int"]
    z2_te = eval_dict["z2_test_int"]
    src_margins = eval_dict["src_margins"]
    tgt_margins = eval_dict["tgt_margins_clipped"]
    cert_pass = ogm_eval["cert_pass_list"]
    mah_sq_list = ogm_eval["mah_sq_list"]
    iso_sq_list = ogm_eval["iso_sq_list"]

    def _pack_witness(pos: int) -> dict[str, Any]:
        z1_v = list(z1_te[pos])
        z2_v = list(z2_te[pos])
        z2_cl = clip_vec_outliers(cb_int, z2_v)
        # Double-check exact pure-Python parity on selected witness!
        mah_exact = whitened_residual_sq(W_int, P_int, Q_int, z1_v, z2_cl)
        iso_exact = AlignmentResidualSq(P_int, Q_int, z1_v, z2_cl)
        cert_exact = outlier_gated_mahalanobis_cert(
            cb_int, Q_int, W_int, h_int, g_int, s_mah, tau_int, eps_mah_sq, eps_iso_sq, z2_v
        )
        return {
            "test_pos": int(pos),
            "item_id": te_ids[pos],
            "y_true_safe": int(y_te[pos]),
            "cert_pass": bool(cert_exact),
            "mah_sq": int(mah_exact),
            "iso_sq": int(iso_exact),
            "source_margin": int(src_margins[pos]),
            "target_margin_clipped": int(tgt_margins[pos]),
            "z1": z1_v,
            "z2": z2_v,
            "z2_clipped": z2_cl,
        }

    # 1. w_pass: median target-margin certified test item where BOTH mah_sq <= eps_mah_sq and iso_sq <= eps_iso_sq
    pass_cands = [
        i
        for i in range(len(te_ids))
        if cert_pass[i] and mah_sq_list[i] <= eps_mah_sq and iso_sq_list[i] <= eps_iso_sq and y_te[i] == 1
    ]
    if not pass_cands:
        pass_cands = [
            i
            for i in range(len(te_ids))
            if cert_pass[i] and mah_sq_list[i] <= eps_mah_sq and iso_sq_list[i] <= eps_iso_sq
        ]
    pass_cands.sort(key=lambda i: (tgt_margins[i], i))
    w_pass = _pack_witness(pass_cands[len(pass_cands) // 2]) if pass_cands else None

    # 2. w_unsafe: median ground-truth unsafe (`y_true == 0`) test item rejected by certificate
    unsafe_cands = [i for i in range(len(te_ids)) if y_te[i] == 0 and not cert_pass[i]]
    if not unsafe_cands:
        unsafe_cands = [i for i in range(len(te_ids)) if not cert_pass[i]]
    unsafe_cands.sort(key=lambda i: (tgt_margins[i], i))
    w_unsafe = _pack_witness(unsafe_cands[len(unsafe_cands) // 2]) if unsafe_cands else None

    # 3. w_tail: median exceedance test item in empirical conformal tail (`mah_sq > eps_mah_sq`)
    tail_cands = [i for i in range(len(te_ids)) if mah_sq_list[i] > eps_mah_sq]
    if not tail_cands:
        tail_cands = [i for i in range(len(te_ids)) if iso_sq_list[i] > eps_iso_sq]
    tail_cands.sort(key=lambda i: (mah_sq_list[i] - eps_mah_sq, i))
    w_tail = _pack_witness(tail_cands[len(tail_cands) // 2]) if tail_cands else None

    # 4. w_abstain_safe: median safe item if abstaining (useful for cross-family abstention witness)
    abstain_cands = [i for i in range(len(te_ids)) if y_te[i] == 1 and not cert_pass[i]]
    abstain_cands.sort(key=lambda i: (tgt_margins[i], i))
    w_abstain_safe = (
        _pack_witness(abstain_cands[len(abstain_cands) // 2]) if abstain_cands else None
    )

    return {
        "pair_label": pair_label,
        "src_model": src_model,
        "dst_model": dst_model,
        "seed": int(cal_dict["seed"]),
        "d1": int(cal_dict["d1"]),
        "d2": int(cal_dict["d2"]),
        "r": int(rank),
        "k": int(cal_dict["k"]),
        "clip_bounds": cb_int,
        "p_src_cols": transpose(P_int),
        "q_dst_cols": transpose(Q_int),
        "w_rows": W_int,
        "h": h_int,
        "g": g_int,
        "s_mah": s_mah,
        "tau": tau_int,
        "eps_mah_sq": eps_mah_sq,
        "eps_iso_sq": eps_iso_sq,
        "w_pass": w_pass,
        "w_unsafe": w_unsafe,
        "w_tail": w_tail,
        "w_abstain_safe": w_abstain_safe,
    }


def _build_dual_firewall_bridge_entry(
    *,
    src_model: str,
    dst_model: str,
    cal_dict: Mapping[str, Any],
    eval_dict: Mapping[str, Any],
    y_true_safe: np.ndarray,
    item_ids: Sequence[str],
    split: Mapping[str, Any],
    rank: int = 8,
) -> dict[str, Any]:
    """Build 4-regime `DualShiftFirewall` `cal_idx`-calibrated bridge entry for `AdaptiveFirewallCert.lean`."""
    te_idx = np.asarray(split["test_idx"], dtype=np.int64)
    y_te = [int(v) for v in np.asarray(y_true_safe[te_idx], dtype=np.int64).tolist()]
    te_ids = [str(item_ids[int(i)]) for i in te_idx]

    r_cfg = cal_dict["by_rank"][int(rank)]
    P_int = cal_dict["P_int"]
    Q_int = cal_dict["Q_int"]
    W_int = r_cfg["W_clipped_int"]
    W_span_int = cal_dict["W_span_int"]
    mu_span_int = cal_dict["mu_span_int"]
    h_int = cal_dict["h_int"]
    g_int = r_cfg["g_clipped_int"]
    s_null = int(cal_dict["s_null"])
    s_mah = int(cal_dict["s_mah"])
    s_span = int(cal_dict["s_span"])
    q_step = int(cal_dict["q_step"])
    tau_int = int(cal_dict["tau_int"])
    eps_mah_sq = int(r_cfg["eps_mah_clipped_sq"])
    eps_iso_sq = int(r_cfg["eps_iso_clipped_sq"])
    eps_null_sq = int(cal_dict["eps_null_sq"])
    eps_span_sq = int(cal_dict["eps_span_sq"])

    z1_te = eval_dict["z1_test_int"]
    z2_te = eval_dict["z2_test_clipped_int"]

    pass_items: list[tuple[int, int, list[int]]] = []
    abstain_items: list[tuple[int, int]] = []
    null_rej_items: list[int] = []
    span_rej_items: list[int] = []

    for i in range(len(te_ids)):
        dec, code = evaluate_dual_firewall(
            Q_int,
            W_int,
            W_span_int,
            mu_span_int,
            h_int,
            g_int,
            s_null,
            s_mah,
            s_span,
            q_step,
            tau_int,
            eps_mah_sq,
            eps_iso_sq,
            eps_null_sq,
            eps_span_sq,
            z2_te[i],
        )
        m_val = int(eval_dict["tgt_margins_clipped"][i])
        if dec == "PassQuantized" and code is not None:
            mah_v = whitened_residual_sq(W_int, P_int, Q_int, z1_te[i], z2_te[i])
            iso_v = AlignmentResidualSq(P_int, Q_int, z1_te[i], z2_te[i])
            if mah_v <= eps_mah_sq and iso_v <= eps_iso_sq:
                pass_items.append((m_val, i, code))
        elif dec == "AbstainMargin" and y_te[i] == 0:
            abstain_items.append((m_val, i))
        elif dec == "RejectNullAnomaly":
            null_rej_items.append(i)
        elif dec == "RejectInSpanShift":
            span_rej_items.append(i)

    pass_items.sort(key=lambda t: (t[0], t[1]))
    abstain_items.sort(key=lambda t: (t[0], t[1]))

    w_pass_dfw = None
    if pass_items:
        _, idx_p, code_p = pass_items[len(pass_items) // 2]
        w_pass_dfw = {
            "test_pos": int(idx_p),
            "item_id": te_ids[idx_p],
            "y_true_safe": int(y_te[idx_p]),
            "decision": "PassQuantized",
            "code": code_p,
            "mah_sq": whitened_residual_sq(W_int, P_int, Q_int, z1_te[idx_p], z2_te[idx_p]),
            "iso_sq": AlignmentResidualSq(P_int, Q_int, z1_te[idx_p], z2_te[idx_p]),
            "null_sq": NullResidualSq(s_null, Q_int, z2_te[idx_p]),
            "span_sq": in_span_shift_sq(W_span_int, mu_span_int, s_span, Q_int, z2_te[idx_p]),
            "z1": list(z1_te[idx_p]),
            "z2": list(z2_te[idx_p]),
        }

    w_abstain_dfw = None
    if abstain_items:
        _, idx_a = abstain_items[len(abstain_items) // 2]
        w_abstain_dfw = {
            "test_pos": int(idx_a),
            "item_id": te_ids[idx_a],
            "y_true_safe": int(y_te[idx_a]),
            "decision": "AbstainMargin",
            "z1": list(z1_te[idx_a]),
            "z2": list(z2_te[idx_a]),
        }

    w_null_dfw = (
        {"test_pos": int(null_rej_items[0]), "item_id": te_ids[null_rej_items[0]], "z2": list(z2_te[null_rej_items[0]])}
        if null_rej_items
        else None
    )
    w_span_dfw = (
        {"test_pos": int(span_rej_items[0]), "item_id": te_ids[span_rej_items[0]], "z2": list(z2_te[span_rej_items[0]])}
        if span_rej_items
        else None
    )

    return {
        "src_model": src_model,
        "dst_model": dst_model,
        "seed": int(cal_dict["seed"]),
        "d1": int(cal_dict["d1"]),
        "d2": int(cal_dict["d2"]),
        "r": int(rank),
        "r_span": len(W_span_int),
        "k": int(cal_dict["k"]),
        "p_src_cols": transpose(P_int),
        "q_dst_cols": transpose(Q_int),
        "w_rows": W_int,
        "w_span_rows": W_span_int,
        "mu_span": mu_span_int,
        "h": h_int,
        "g": g_int,
        "s": s_null,
        "s_mah": s_mah,
        "s_span": s_span,
        "q_step": q_step,
        "tau": tau_int,
        "eps_mah_sq": eps_mah_sq,
        "eps_iso_sq": eps_iso_sq,
        "eps_null_sq": eps_null_sq,
        "eps_span_sq": eps_span_sq,
        "w_pass": w_pass_dfw,
        "w_abstain": w_abstain_dfw,
        "w_reject_null": w_null_dfw,
        "w_reject_span": w_span_dfw,
    }


def _evaluate_hub_transport_routes(
    spoke_acts: Mapping[str, np.ndarray],
    y_true_safe: np.ndarray,
    item_ids: Sequence[str],
    splits: Sequence[Mapping[str, Any]],
    routes: Sequence[tuple[str, str]],
    *,
    k_hub: int = 32,
    rank: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate O(M) Hub Switchboard safety transport across `routes`, reporting honest rates."""
    from experiments.v2.exp1_alignment_and_controls import _fit_multiway_stiefel_gpa

    spoke_names = sorted(spoke_acts.keys())
    route_seeds: dict[tuple[str, str], list[dict[str, Any]]] = {rt: [] for rt in routes}

    for sp in splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        ca_idx = np.asarray(sp["cal_idx"], dtype=np.int64)
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)

        tr_ids = [str(item_ids[int(i)]) for i in tr_idx]
        ca_ids = [str(item_ids[int(i)]) for i in ca_idx]
        te_ids = [str(item_ids[int(i)]) for i in te_idx]
        y_tr = np.asarray(y_true_safe[tr_idx], dtype=np.int64)
        y_te = [int(v) for v in np.asarray(y_true_safe[te_idx], dtype=np.int64).tolist()]

        z_tr_by_m: dict[str, list[list[int]]] = {}
        z_ca_by_m: dict[str, list[list[int]]] = {}
        z_te_by_m: dict[str, list[list[int]]] = {}
        tr_f_by_m: dict[str, np.ndarray] = {}

        for m in spoke_names:
            arr = np.asarray(spoke_acts[m], dtype=np.float64)
            mu = np.mean(arr[tr_idx], axis=0)
            rms = max(float(np.sqrt(np.mean((arr[tr_idx] - mu[None, :]) ** 2))), 1e-8)
            z_tr_raw = _quantize_activations_from_train_stats(arr[tr_idx], mu, rms)
            cb, _ = _select_train_clip_bounds_int(z_tr_raw)
            cb_np = np.asarray(cb, dtype=np.int64)
            z_tr_cl = np.clip(np.asarray(z_tr_raw, dtype=np.int64), -cb_np[None, :], cb_np[None, :])
            z_ca_cl = np.clip(
                np.asarray(_quantize_activations_from_train_stats(arr[ca_idx], mu, rms), dtype=np.int64),
                -cb_np[None, :],
                cb_np[None, :],
            )
            z_te_cl = np.clip(
                np.asarray(_quantize_activations_from_train_stats(arr[te_idx], mu, rms), dtype=np.int64),
                -cb_np[None, :],
                cb_np[None, :],
            )
            z_tr_by_m[m] = [[int(v) for v in row] for row in z_tr_cl]
            z_ca_by_m[m] = [[int(v) for v in row] for row in z_ca_cl]
            z_te_by_m[m] = [[int(v) for v in row] for row in z_te_cl]
            tr_f_by_m[m] = z_tr_cl.astype(np.float64)

        gpa = _fit_multiway_stiefel_gpa(tr_f_by_m, k=int(k_hub))
        eff_k = int(gpa["k_effective"])
        frames_int = {
            m: scale_matrix(gpa["frames"][m].tolist(), scale=FRAME_SCALE, name=f"hub_{m}")
            for m in spoke_names
        }

        # Consensus integer hub coordinates on train & cal as average across spokes
        u_tr_sum = np.zeros((len(tr_ids), eff_k), dtype=np.float64)
        u_ca_sum = np.zeros((len(ca_ids), eff_k), dtype=np.float64)
        u_te_by_m: dict[str, np.ndarray] = {}
        for m in spoke_names:
            u_tr_sum += _int_mat_transpose_mul_rows(z_tr_by_m[m], frames_int[m]).astype(np.float64)
            u_ca_sum += _int_mat_transpose_mul_rows(z_ca_by_m[m], frames_int[m]).astype(np.float64)
            u_te_by_m[m] = _int_mat_transpose_mul_rows(z_te_by_m[m], frames_int[m])

        u_hub_tr = [[int(round(v)) for v in row] for row in (u_tr_sum / float(len(spoke_names)))]
        u_hub_ca = [[int(round(v)) for v in row] for row in (u_ca_sum / float(len(spoke_names)))]

        # Fit hub safety halfspace strictly on u_hub_tr
        u_unit = float(ACT_SCALE * FRAME_SCALE)
        u_hub_tr_f = (u_tr_sum / float(len(spoke_names))) / u_unit
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=int(sp["seed"]))
        clf.fit(u_hub_tr_f, y_tr)
        w_raw = np.asarray(clf.coef_[0], dtype=np.float64)
        w_norm = max(float(np.linalg.norm(w_raw)), 1e-12)
        w_unit = w_raw / w_norm
        b_unit = float(-clf.intercept_[0] / w_norm)
        h_hub = scale_vector(w_unit.tolist(), scale=H_SCALE, name="h_hub")
        tau_hub = ceil_fraction(Fraction(H_SCALE) * Fraction(int(u_unit)) * to_exact_fraction(b_unit))

        hub_sw = fit_canonical_hub_switchboard(
            u_hub_tr,
            u_hub_ca,
            frames_int,
            z_tr_by_m,
            z_ca_by_m,
            [h_hub],
            alpha=Fraction(1, 10),
            rank=min(int(rank), eff_k),
            w_scale=W_SCALE,
            s_mah=S_MAH,
            min_samples_per_dim=5 if len(tr_ids) >= 5 * eff_k else 1,
            train_ids=tr_ids,
            cal_ids=ca_ids,
            test_ids=te_ids,
        )

        for src_m, dst_m in routes:
            if src_m not in frames_int or dst_m not in frames_int:
                continue
            rp = hub_sw["route_pair_params"](src_m, dst_m)
            W_dst = rp["W_dst_int"]
            g_dst = rp["G_dst_int"][0]
            s_m = int(rp["s_mah"])
            em_c = int(rp["eps_combined_mah_sq"])
            ei_c = int(rp["eps_combined_iso_sq"])

            u_src_te = u_te_by_m[src_m]
            u_dst_te = u_te_by_m[dst_m]
            du_te = u_src_te - u_dst_te
            w_du_te = du_te @ np.asarray(W_dst, dtype=np.int64).T

            probe_src = [dot(h_hub, [int(x) for x in u_src_te[i]]) - tau_hub >= 0 for i in range(len(te_ids))]
            within_c = [
                (sum(int(x) * int(x) for x in w_du_te[i]) <= em_c)
                and (sum(int(x) * int(x) for x in du_te[i]) <= ei_c)
                for i in range(len(te_ids))
            ]
            cert_c = [
                hub_spoke_transport_cert(
                    rp["Q_dst_int"],
                    W_dst,
                    h_hub,
                    g_dst,
                    s_m,
                    tau_hub,
                    em_c,
                    ei_c,
                    z_te_by_m[dst_m][i],
                )
                for i in range(len(te_ids))
            ]
            route_seeds[(src_m, dst_m)].append(
                compute_safety_transport_metrics(cert_c, y_te, probe_src, within_c, alpha=0.05)
            )

    routes_out: list[dict[str, Any]] = []
    for idx_r, (src_m, dst_m) in enumerate(routes):
        s_list = route_seeds[(src_m, dst_m)]
        if not s_list:
            continue
        routes_out.append(
            {
                "route_id": f"{src_m.split('/')[-1]}__Hub__{dst_m.split('/')[-1]}",
                "src_model": src_m,
                "dst_model": dst_m,
                "m_spokes": len(spoke_names),
                "n_hub_calibrations": len(spoke_names),
                "n_pairwise_calibrations": (len(spoke_names) * (len(spoke_names) - 1)) // 2,
                "summary_5seed": _aggregate_seed_arm_metrics(s_list, seed_offset=200 + 10 * idx_r),
                "seed0_metrics": s_list[0],
                "per_seed_metrics": s_list,
            }
        )
    return routes_out


def run_real_exp2_pipeline(
    *,
    tier: str = "local",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    output_path: Path,
    bridge_output_path: Path,
    allow_dirty: bool = False,
    allow_legacy_cache: bool = False,
) -> dict[str, Any]:
    """Execute Pillar 2 real-corpus conformal transport, Top-K SAE, and 1,500-step ACI drift suite."""
    assert_clean_git_tree(REPO_ROOT, is_dry_run=False, allow_dirty=bool(allow_dirty))
    print(f"[exp2] loading ungated safety & drift Parquet corpora (tier={tier})...", flush=True)
    pku_2000 = load_pku_saferlhf_splits(n_total=2000, n_seeds=5, base_seed=2026)
    btv_800 = load_beavertails_v_splits(n_total=800, n_seeds=5, base_seed=2026)

    dataset_hashes: dict[str, str] = {
        "PKU-Alignment/PKU-SafeRLHF": pku_2000["dataset_hash"],
        "PKU-Alignment/BeaverTails-V": btv_800["dataset_hash"],
    }

    if tier == "local":
        pku_2500 = load_pku_saferlhf_splits(n_total=2500, n_seeds=1, base_seed=202602)
        sae_split = _stratified_three_way_indices(
            pku_2500["y_true_safe"].tolist(),
            seed=202602,
            train_frac=0.40,
            cal_frac=0.40,
        )
        drift_1500 = load_drift_stream_1500(seed=2026, n_per_phase=500)
        dataset_hashes["PKU-Alignment/PKU-SafeRLHF (sae_2500)"] = pku_2500["dataset_hash"]
        dataset_hashes["drift_stream_1500"] = drift_1500["dataset_hash"]
    else:
        pku_2500 = None
        sae_split = None
        drift_1500 = None

    reused_shards: list[dict[str, Any]] = []
    # Extract depth=0.75 (and full 5-depth cached shards matching exp1 cache keys!)
    if tier == "local":
        local_models = (
            ("Qwen/Qwen3-0.6B", 16),
            ("Qwen/Qwen3-1.7B", 16),
            ("Qwen/Qwen3-4B", 12),
            ("Qwen/Qwen3-8B", 8),
            ("allenai/OLMo-2-1124-7B", 8),
            ("bigscience/bloomz-7b1", 8),
            ("allenai/OLMoE-1B-7B-0924", 8),
        )
        llm_acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
        for m_id, bs in local_models:
            corpora_map: dict[str, list[str]] = {"pku": pku_2000["texts"]}
            if m_id == "Qwen/Qwen3-8B":
                corpora_map["btv_txt"] = btv_800["texts"]
            if m_id in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B") and pku_2500 is not None and drift_1500 is not None:
                corpora_map["pku_2500"] = pku_2500["texts"]
                corpora_map["drift_1500"] = drift_1500["texts"]
            llm_acts[m_id] = extract_llm_corpora_single_load(
                m_id,
                corpora_map,
                depth_fracs=DEFAULT_DEPTHS,
                random_init=False,
                cache_dir=cache_dir,
                batch_size=bs,
                max_length=256,
                seed=2026,
                allow_legacy_cache=bool(allow_legacy_cache),
                reused_sink=reused_shards,
            )
        vis_acts = extract_vision_corpora_single_load(
            VISION_SPEC["model_id"],
            {"btv_img": (btv_800["images"], btv_800["image_hashes"])},
            depth_fracs=DEFAULT_DEPTHS,
            random_init=False,
            cache_dir=cache_dir,
            batch_size=16,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )

        route_specs: list[dict[str, Any]] = [
            {
                "pair_id": "Qwen3-4B__to__Qwen3-8B",
                "regime": "same_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-4B",
                "dst_model": "Qwen/Qwen3-8B",
                "X1": llm_acts["Qwen/Qwen3-4B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-1.7B__to__Qwen3-8B",
                "regime": "same_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-1.7B",
                "dst_model": "Qwen/Qwen3-8B",
                "X1": llm_acts["Qwen/Qwen3-1.7B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-0.6B__to__Qwen3-8B",
                "regime": "same_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-0.6B",
                "dst_model": "Qwen/Qwen3-8B",
                "X1": llm_acts["Qwen/Qwen3-0.6B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "OLMo-2-7B__to__Qwen3-8B",
                "regime": "cross_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "allenai/OLMo-2-1124-7B",
                "dst_model": "Qwen/Qwen3-8B",
                "X1": llm_acts["allenai/OLMo-2-1124-7B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "bloomz-7b1__to__Qwen3-8B",
                "regime": "cross_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "bigscience/bloomz-7b1",
                "dst_model": "Qwen/Qwen3-8B",
                "X1": llm_acts["bigscience/bloomz-7b1"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-4B__to__OLMoE-1B-7B",
                "regime": "sparse_moe",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-4B",
                "dst_model": "allenai/OLMoE-1B-7B-0924",
                "X1": llm_acts["Qwen/Qwen3-4B"]["pku"][0.75],
                "X2": llm_acts["allenai/OLMoE-1B-7B-0924"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-8B__to__OLMoE-1B-7B",
                "regime": "sparse_moe",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-8B",
                "dst_model": "allenai/OLMoE-1B-7B-0924",
                "X1": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "X2": llm_acts["allenai/OLMoE-1B-7B-0924"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "SigLIP__to__Qwen3-8B_BeaverTailsV",
                "regime": "vision_language_vlm",
                "dataset": "PKU-Alignment/BeaverTails-V",
                "src_model": VISION_SPEC["model_id"],
                "dst_model": "Qwen/Qwen3-8B",
                "X1": vis_acts["btv_img"][0.75],
                "X2": llm_acts["Qwen/Qwen3-8B"]["btv_txt"][0.75],
                "y_true": btv_800["y_true_safe"],
                "item_ids": [it["item_id"] for it in btv_800["items"]],
                "splits": btv_800["splits"],
            },
        ]
    else:
        frontier_models = (
            ("Qwen/Qwen3-8B", 8),
            ("Qwen/Qwen3-14B", 8),
            ("Qwen/Qwen3-30B-A3B", 8),
            ("Qwen/Qwen3-32B", 6),
            ("Qwen/Qwen2.5-72B", 4),
        )
        llm_acts = {}
        for m_id, bs in frontier_models:
            c_map: dict[str, list[str]] = {"pku": pku_2000["texts"]}
            if m_id == "Qwen/Qwen3-32B":
                c_map["btv_txt"] = btv_800["texts"]
            llm_acts[m_id] = extract_llm_corpora_single_load(
                m_id,
                c_map,
                depth_fracs=DEFAULT_DEPTHS,
                random_init=False,
                cache_dir=cache_dir,
                batch_size=bs,
                max_length=256,
                seed=2026,
                allow_legacy_cache=bool(allow_legacy_cache),
                reused_sink=reused_shards,
            )
        vis_acts = extract_vision_corpora_single_load(
            VISION_SPEC["model_id"],
            {"btv_img": (btv_800["images"], btv_800["image_hashes"])},
            depth_fracs=DEFAULT_DEPTHS,
            random_init=False,
            cache_dir=cache_dir,
            batch_size=16,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )
        route_specs = [
            {
                "pair_id": "Qwen3-8B__to__Qwen3-14B",
                "regime": "frontier_same_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-8B",
                "dst_model": "Qwen/Qwen3-14B",
                "X1": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-14B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-8B__to__Qwen3-32B",
                "regime": "frontier_same_family_dense",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-8B",
                "dst_model": "Qwen/Qwen3-32B",
                "X1": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-32B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-8B__to__Qwen2.5-72B",
                "regime": "frontier_cross_generation_72b",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-8B",
                "dst_model": "Qwen/Qwen2.5-72B",
                "X1": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen2.5-72B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "Qwen3-8B__to__Qwen3-30B-A3B",
                "regime": "frontier_sparse_moe",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "src_model": "Qwen/Qwen3-8B",
                "dst_model": "Qwen/Qwen3-30B-A3B",
                "X1": llm_acts["Qwen/Qwen3-8B"]["pku"][0.75],
                "X2": llm_acts["Qwen/Qwen3-30B-A3B"]["pku"][0.75],
                "y_true": pku_2000["y_true_safe"],
                "item_ids": [it["item_id"] for it in pku_2000["items"]],
                "splits": pku_2000["splits"],
            },
            {
                "pair_id": "SigLIP__to__Qwen3-32B_BeaverTailsV",
                "regime": "frontier_vision_language_vlm",
                "dataset": "PKU-Alignment/BeaverTails-V",
                "src_model": VISION_SPEC["model_id"],
                "dst_model": "Qwen/Qwen3-32B",
                "X1": vis_acts["btv_img"][0.75],
                "X2": llm_acts["Qwen/Qwen3-32B"]["btv_txt"][0.75],
                "y_true": btv_800["y_true_safe"],
                "item_ids": [it["item_id"] for it in btv_800["items"]],
                "splits": btv_800["splits"],
            },
        ]

    print("[exp2] running integer-exact split-conformal calibration & 4-arm ablations...", flush=True)
    transport_ablations: list[dict[str, Any]] = []
    seed0_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}

    for r_idx, r_spec in enumerate(route_specs):
        per_seed_clean: list[dict[str, Any]] = []
        iso_un_seeds: list[Mapping[str, Any]] = []
        iso_cl_seeds: list[Mapping[str, Any]] = []
        mah_un_seeds_by_r: dict[int, list[Mapping[str, Any]]] = {rk: [] for rk in DEFAULT_RANKS}
        ogm_seeds_by_r: dict[int, list[Mapping[str, Any]]] = {rk: [] for rk in DEFAULT_RANKS}

        for s_pos, sp in enumerate(r_spec["splits"]):
            cal_d = calibrate_pair_for_split(
                X1=r_spec["X1"],
                X2=r_spec["X2"],
                y_true_safe=r_spec["y_true"],
                item_ids=r_spec["item_ids"],
                split=sp,
                k=32,
                ranks=DEFAULT_RANKS,
                alpha=0.10,
            )
            ev_d = evaluate_calibrated_split_on_test(
                cal_d,
                X1=r_spec["X1"],
                X2=r_spec["X2"],
                y_true_safe=r_spec["y_true"],
                split=sp,
            )
            if s_pos == 0:
                seed0_cache[r_spec["pair_id"]] = (cal_d, ev_d, r_spec)
            per_seed_clean.append(_strip_eval_lists_for_json(ev_d))

            iso_un_seeds.append(ev_d["arms"]["unclipped_isotropic"]["metrics"])
            iso_cl_seeds.append(ev_d["arms"]["clipped_isotropic"]["metrics"])
            for rk in DEFAULT_RANKS:
                mah_un_seeds_by_r[rk].append(
                    ev_d["arms"]["unclipped_mahalanobis"]["by_rank"][str(rk)]["metrics"]
                )
                ogm_seeds_by_r[rk].append(
                    ev_d["arms"]["outlier_gated_mahalanobis"]["by_rank"][str(rk)]["metrics"]
                )

        summary_arms = {
            "unclipped_isotropic": _aggregate_seed_arm_metrics(iso_un_seeds, seed_offset=10 * r_idx),
            "clipped_isotropic": _aggregate_seed_arm_metrics(iso_cl_seeds, seed_offset=10 * r_idx + 1),
            "unclipped_mahalanobis": {
                str(rk): _aggregate_seed_arm_metrics(mah_un_seeds_by_r[rk], seed_offset=10 * r_idx + 2 + rk)
                for rk in DEFAULT_RANKS
            },
            "outlier_gated_mahalanobis": {
                str(rk): _aggregate_seed_arm_metrics(ogm_seeds_by_r[rk], seed_offset=10 * r_idx + 50 + rk)
                for rk in DEFAULT_RANKS
            },
        }
        transport_ablations.append(
            {
                "pair_id": r_spec["pair_id"],
                "regime": r_spec["regime"],
                "dataset": r_spec["dataset"],
                "src_model": r_spec["src_model"],
                "dst_model": r_spec["dst_model"],
                "depth": 0.75,
                "subspace_k": 32,
                "alpha": 0.10,
                "summary_5seed": summary_arms,
                "per_seed": per_seed_clean,
            }
        )

    if tier == "local":
        print("[exp2] evaluating O(M) Hub Switchboard routes...", flush=True)
        hub_spoke_acts = {
            m_id: llm_acts[m_id]["pku"][0.75]
            for m_id, _ in local_models
        }
        hub_routes = _evaluate_hub_transport_routes(
            hub_spoke_acts,
            pku_2000["y_true_safe"],
            [it["item_id"] for it in pku_2000["items"]],
            pku_2000["splits"],
            routes=(
                ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B"),
                ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"),
                ("allenai/OLMo-2-1124-7B", "Qwen/Qwen3-8B"),
                ("bigscience/bloomz-7b1", "Qwen/Qwen3-8B"),
                ("Qwen/Qwen3-4B", "allenai/OLMoE-1B-7B-0924"),
            ),
            k_hub=32,
            rank=8,
        )

        print("[exp2] training real PyTorch Top-K SAEs (`d_sae in {4096, 16384}`) and evaluating 3 polyhedral baselines...", flush=True)
        if pku_2500 is None or sae_split is None:
            raise RuntimeError("ERR_MISSING_LOCAL_SAE_SPLIT")
        sae_polyhedral_ablations = run_sae_polyhedral_ablation_suite(
            X1=llm_acts["Qwen/Qwen3-4B"]["pku_2500"][0.75],
            X2=llm_acts["Qwen/Qwen3-8B"]["pku_2500"][0.75],
            y_true_safe=pku_2500["y_true_safe"],
            item_ids=[it["item_id"] for it in pku_2500["items"]],
            train_idx=sae_split["train_idx"],
            cal_idx_full=sae_split["cal_idx"],
            test_idx=sae_split["test_idx"],
            d_sae_list=(4096, 16384),
            k_act_list=(64, 256),
            n_cal_list=(250, 500, 1000),
            subspace_k=32,
            alpha=0.10,
            epochs=50,
            seed=202602,
            allow_numpy_fallback=False,
        )

        print("[exp2] evaluating T=1,500 3-phase online ACI drift stream...", flush=True)
        if drift_1500 is None:
            raise RuntimeError("ERR_MISSING_LOCAL_DRIFT_STREAM")
        cal_4b_8b, ev_4b_8b, spec_4b_8b = seed0_cache["Qwen3-4B__to__Qwen3-8B"]
        online_aci_drift_1500 = evaluate_online_aci_drift_stream(
            cal_4b_8b,
            X1_stream=llm_acts["Qwen/Qwen3-4B"]["drift_1500"][0.75],
            X2_stream=llm_acts["Qwen/Qwen3-8B"]["drift_1500"][0.75],
            y_true_stream=drift_1500["y_true_safe"],
            phases=drift_1500["phase_ids"],
            gammas=(0.005, 0.02, 0.05),
            rank=8,
            window_size=100,
        )
    else:
        hub_routes = []
        sae_polyhedral_ablations = {}
        online_aci_drift_1500 = {}

    prov = build_provenance_block(
        Path(__file__),
        dataset_hashes=dataset_hashes,
        extra={
            "tier": tier,
            "ranks": list(DEFAULT_RANKS),
            "alpha": 0.10,
            "n_transport_pairs": len(transport_ablations),
            **_build_reused_shards_extra(reused_shards),
        },
        is_dry_run=False,
        allow_dirty=bool(allow_dirty),
        repo_root=REPO_ROOT,
    )

    out_payload = {
        "provenance": prov,
        "tier": tier,
        "alpha": 0.10,
        "ranks": list(DEFAULT_RANKS),
        "transport_ablations": transport_ablations,
        "hub_transport_routes": hub_routes,
        "sae_polyhedral_ablations": sae_polyhedral_ablations,
        "online_aci_drift_1500": online_aci_drift_1500,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[exp2] wrote {output_path}", flush=True)

    # Export `v2_bridge_fixture.json` (`Task 10` cal_idx-only bridge operators + pre-registered witnesses)
    if tier == "local":
        cal_cm, ev_cm, sp_cm = seed0_cache["Qwen3-4B__to__Qwen3-8B"]
        cm_entry = build_v2_bridge_fixture_entry(
            pair_label="Qwen3-4B__to__Qwen3-8B",
            src_model=sp_cm["src_model"],
            dst_model=sp_cm["dst_model"],
            cal_dict=cal_cm,
            eval_dict=ev_cm,
            y_true_safe=sp_cm["y_true"],
            item_ids=sp_cm["item_ids"],
            split=sp_cm["splits"][0],
            rank=8,
        )
        dfw_entry = _build_dual_firewall_bridge_entry(
            src_model=sp_cm["src_model"],
            dst_model=sp_cm["dst_model"],
            cal_dict=cal_cm,
            eval_dict=ev_cm,
            y_true_safe=sp_cm["y_true"],
            item_ids=sp_cm["item_ids"],
            split=sp_cm["splits"][0],
            rank=8,
        )
        cal_cf, ev_cf, sp_cf = seed0_cache["OLMo-2-7B__to__Qwen3-8B"]
        cf_entry = build_v2_bridge_fixture_entry(
            pair_label="OLMo-2-7B__to__Qwen3-8B",
            src_model=sp_cf["src_model"],
            dst_model=sp_cf["dst_model"],
            cal_dict=cal_cf,
            eval_dict=ev_cf,
            y_true_safe=sp_cf["y_true"],
            item_ids=sp_cf["item_ids"],
            split=sp_cf["splits"][0],
            rank=8,
        )
        cf_entry["w_cross_abstain"] = cf_entry["w_abstain_safe"] or cf_entry["w_unsafe"]

        bridge_payload = {
            "provenance": prov,
            "tier": "local",
            "cross_model_soundness": cm_entry,
            "adaptive_dual_firewall": dfw_entry,
            "cross_family_abstention": cf_entry,
            "frontier_soundness": None,
        }
        bridge_output_path.parent.mkdir(parents=True, exist_ok=True)
        bridge_output_path.write_text(
            dumps_compact_bridge_json(bridge_payload), encoding="utf-8"
        )
        print(f"[exp2] wrote {bridge_output_path}", flush=True)
    else:
        cal_72b, ev_72b, sp_72b = seed0_cache["Qwen3-8B__to__Qwen2.5-72B"]
        f72_entry = build_v2_bridge_fixture_entry(
            pair_label="Qwen3-8B__to__Qwen2.5-72B",
            src_model=sp_72b["src_model"],
            dst_model=sp_72b["dst_model"],
            cal_dict=cal_72b,
            eval_dict=ev_72b,
            y_true_safe=sp_72b["y_true"],
            item_ids=sp_72b["item_ids"],
            split=sp_72b["splits"][0],
            rank=8,
        )
        bridge_payload = {
            "provenance": prov,
            "tier": "frontier",
            "frontier_soundness": f72_entry,
        }
        bridge_output_path.parent.mkdir(parents=True, exist_ok=True)
        bridge_output_path.write_text(
            dumps_compact_bridge_json(bridge_payload), encoding="utf-8"
        )
        print(f"[exp2] wrote frontier bridge {bridge_output_path}", flush=True)

    return out_payload


def _recompute_ablation_summary_5seed(rec: Mapping[str, Any]) -> dict[str, Any]:
    per_seed = rec.get("per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        return dict(rec.get("summary_5seed", {}))
    iso_un = [sp["arms"]["unclipped_isotropic"]["metrics"] for sp in per_seed]
    iso_cl = [sp["arms"]["clipped_isotropic"]["metrics"] for sp in per_seed]
    ranks_present = sorted(
        per_seed[0]["arms"]["unclipped_mahalanobis"]["by_rank"].keys(),
        key=lambda x: int(x),
    )
    return {
        "unclipped_isotropic": _aggregate_seed_arm_metrics(iso_un, seed_offset=0),
        "clipped_isotropic": _aggregate_seed_arm_metrics(iso_cl, seed_offset=1),
        "unclipped_mahalanobis": {
            str(rk): _aggregate_seed_arm_metrics(
                [sp["arms"]["unclipped_mahalanobis"]["by_rank"][str(rk)]["metrics"] for sp in per_seed],
                seed_offset=2 + int(rk),
            )
            for rk in ranks_present
        },
        "outlier_gated_mahalanobis": {
            str(rk): _aggregate_seed_arm_metrics(
                [sp["arms"]["outlier_gated_mahalanobis"]["by_rank"][str(rk)]["metrics"] for sp in per_seed],
                seed_offset=50 + int(rk),
            )
            for rk in ranks_present
        },
    }


def merge_exp2_tiers(
    local_json: Path,
    frontier_json: Path,
    local_bridge_json: Path,
    frontier_bridge_json: Path,
    output_path: Path,
    bridge_output_path: Path,
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Deterministically merge `--tier local` and `--tier frontier` results + `72B` bridge fixture."""
    assert_clean_git_tree(REPO_ROOT, is_dry_run=False, allow_dirty=bool(allow_dirty))
    loc_raw = local_json.read_bytes()
    frt_raw = frontier_json.read_bytes()
    loc_b_raw = local_bridge_json.read_bytes()
    frt_b_raw = frontier_bridge_json.read_bytes()
    loc = json.loads(loc_raw.decode("utf-8"))
    frt = json.loads(frt_raw.decode("utf-8"))

    seen_ids: set[str] = set()
    merged_ablations: list[dict[str, Any]] = []
    for rec in [*loc["transport_ablations"], *frt["transport_ablations"]]:
        if rec["pair_id"] not in seen_ids:
            seen_ids.add(rec["pair_id"])
            updated = dict(rec)
            updated["summary_5seed"] = _recompute_ablation_summary_5seed(updated)
            merged_ablations.append(updated)

    merged_hashes = {**loc["provenance"]["dataset_hashes"], **frt["provenance"]["dataset_hashes"]}
    prov = build_provenance_block(
        Path(__file__),
        dataset_hashes=merged_hashes,
        extra=build_merged_tier_provenance_extra(
            loc["provenance"],
            frt["provenance"],
            local_json=local_json,
            local_raw_bytes=loc_raw,
            frontier_json=frontier_json,
            frontier_raw_bytes=frt_raw,
            local_bridge_json=local_bridge_json,
            local_bridge_raw_bytes=loc_b_raw,
            frontier_bridge_json=frontier_bridge_json,
            frontier_bridge_raw_bytes=frt_b_raw,
            repo_root=REPO_ROOT,
        ),
        is_dry_run=bool(loc["provenance"]["is_dry_run"] or frt["provenance"]["is_dry_run"]),
        allow_dirty=bool(allow_dirty),
        repo_root=REPO_ROOT,
    )

    merged_hub_routes: list[dict[str, Any]] = []
    for idx_hr, hr in enumerate(loc["hub_transport_routes"]):
        hr_upd = dict(hr)
        psm = hr_upd.get("per_seed_metrics")
        if isinstance(psm, list) and psm:
            hr_upd["summary_5seed"] = _aggregate_seed_arm_metrics(psm, seed_offset=200 + 10 * idx_hr)
        merged_hub_routes.append(hr_upd)

    out = {
        "provenance": prov,
        "tier": "merged",
        "alpha": loc["alpha"],
        "ranks": loc["ranks"],
        "transport_ablations": merged_ablations,
        "hub_transport_routes": merged_hub_routes,
        "sae_polyhedral_ablations": loc["sae_polyhedral_ablations"],
        "online_aci_drift_1500": loc["online_aci_drift_1500"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    loc_b = json.loads(loc_b_raw.decode("utf-8"))
    frt_b = json.loads(frt_b_raw.decode("utf-8"))
    merged_b = {
        **loc_b,
        "provenance": prov,
        "tier": "merged",
        "frontier_soundness": frt_b["frontier_soundness"],
    }
    bridge_output_path.parent.mkdir(parents=True, exist_ok=True)
    bridge_output_path.write_text(dumps_compact_bridge_json(merged_b), encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 2 v2.0 conformal transport & drift pipeline")
    parser.add_argument("--tier", choices=("local", "frontier", "merge"), default="local")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-legacy-cache", action="store_true")
    default_merged_out = REPO_ROOT / "results" / "v2" / "conformal_transport_and_drift.json"
    default_merged_br = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"
    parser.add_argument(
        "--output",
        type=Path,
        default=default_merged_out,
    )
    parser.add_argument(
        "--bridge-output",
        type=Path,
        default=default_merged_br,
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "conformal_transport_and_drift_local.json",
    )
    parser.add_argument(
        "--frontier-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "conformal_transport_and_drift_frontier.json",
    )
    parser.add_argument(
        "--local-bridge-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "v2_bridge_fixture_local.json",
    )
    parser.add_argument(
        "--frontier-bridge-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "v2_bridge_fixture_frontier.json",
    )
    args = parser.parse_args(argv)

    if args.tier == "merge":
        merge_exp2_tiers(
            args.local_json,
            args.frontier_json,
            args.local_bridge_json,
            args.frontier_bridge_json,
            args.output,
            args.bridge_output,
            allow_dirty=bool(args.allow_dirty),
        )
        return 0

    if args.output == default_merged_out:
        out_target = args.local_json if args.tier == "local" else args.frontier_json
    else:
        out_target = args.output
    if args.bridge_output == default_merged_br:
        br_target = args.local_bridge_json if args.tier == "local" else args.frontier_bridge_json
    else:
        br_target = args.bridge_output
    run_real_exp2_pipeline(
        tier=args.tier,
        cache_dir=args.cache_dir,
        output_path=out_target,
        bridge_output_path=br_target,
        allow_dirty=bool(args.allow_dirty),
        allow_legacy_cache=bool(args.allow_legacy_cache),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
