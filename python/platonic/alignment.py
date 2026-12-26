"""Cross-dimensional latent geometry & spectral alignment metrics.

Implements:
- `center_logits`: vocabulary-axis shift-centering projector `I_V - (1/V) 1_V 1_V^T`. Lean does
  not treat this projector. `Platonic.SoftmaxIdentifiability.ScaledCenteredLeftInverse` is a
  property of a left inverse `L` of the unembedding matrix `W` (`L W = s I` and `L 1_V = 0`);
  such an `L` removes the same shift.
- `fit_stiefel_procrustes`: subspace-whitened SVD + Orthogonal Procrustes learning
  orthonormal Stiefel frames `P` (`d1 x k`) and `Q` (`d2 x k`) for `d1 != d2`.
- `linear_cka`: unbiased HSIC / Song-Kornblith-Nguyen debiased Linear CKA (and biased mode).
- `gromov_wasserstein_discrepancy`: normalized pairwise cosine and Euclidean relational
  distance-matrix alignment across unequal ambient dimensions `d1 != d2`. Rows are paired; no
  coupling is optimised, so this is not the Gromov-Wasserstein distance.
- `spectral_eigengap_diagnostic`: normalized Gram mismatch `||G1 - G2||_F`, `k`-th spectral
  eigengap `gamma_k` (the mean over the two matrices of `lambda_k - lambda_{k+1}`),
  Balestriero-LeCun ratio `mismatch / gamma_k`, and empirical verification of the
  Yu-Wang-Samworth / Davis-Kahan `sin(Theta)` bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Callable

import numpy as np
from scipy import linalg as sla

from platonic.stats_and_provenance import (
    _GRAM_NORM_TOO_SMALL,
    _SELF_HSIC_TOO_SMALL,
    _checked_cka_product,
)

sys.dont_write_bytecode = True


def _validate_paired_matrices(X1: Any, X2: Any, *, min_samples: int = 2) -> tuple[np.ndarray, np.ndarray]:
    arr1 = np.asarray(X1, dtype=np.float64)
    arr2 = np.asarray(X2, dtype=np.float64)
    if arr1.ndim != 2 or arr2.ndim != 2:
        raise ValueError(f"ERR_INVALID_NDIM: expected 2D arrays, got {arr1.ndim}D and {arr2.ndim}D")
    if arr1.shape[0] != arr2.shape[0]:
        raise ValueError(
            f"ERR_SHAPE_MISMATCH: sample counts differ ({arr1.shape[0]} vs {arr2.shape[0]})"
        )
    if arr1.shape[0] < min_samples:
        raise ValueError(
            f"ERR_TOO_FEW_SAMPLES: need at least {min_samples} samples, got {arr1.shape[0]}"
        )
    if arr1.shape[1] < 1 or arr2.shape[1] < 1:
        raise ValueError("ERR_EMPTY_FEATURES: feature dimensions must be >= 1")
    if not (np.all(np.isfinite(arr1)) and np.all(np.isfinite(arr2))):
        raise ValueError("ERR_NONFINITE_INPUT: inputs must contain only finite numbers")
    return arr1, arr2


def center_logits(logits: Any) -> np.ndarray:
    """Project logit vectors onto `1_V^perp` by subtracting per-sample vocabulary mean.

    Under `LogSoftmaxEqUpToShift`, `z'(x) = z(x) + c(x) * 1_V` for arbitrary
    input-dependent scalar shifts `c(x)`. Subtracting the vocabulary mean along
    the last axis eliminates `c(x) * 1_V` identically while preserving `1_V^perp`.
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("ERR_INVALID_LOGITS: expected 2D array with vocabulary size V >= 2")
    if not np.all(np.isfinite(arr)):
        raise ValueError("ERR_NONFINITE_INPUT: logits must be finite")
    return arr - np.mean(arr, axis=1, keepdims=True)


def _subtract_mean(X: Any, mean: np.ndarray) -> np.ndarray:
    """Return `X - mean`. NumPy alone would repeat a single column over all columns."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != mean.shape[0]:
        raise ValueError(
            f"ERR_SHAPE_MISMATCH: expected {mean.shape[0]} columns, got shape {arr.shape}"
        )
    return arr - mean


@dataclass(frozen=True)
class StiefelAlignmentResult:
    """Orthonormal Stiefel frames `P` (`d1 x k`) and `Q` (`d2 x k`) for `d1 != d2`."""

    P: np.ndarray
    Q: np.ndarray
    mean1: np.ndarray
    mean2: np.ndarray
    canonical_correlations: np.ndarray
    singular_values: np.ndarray
    procrustes_similarity: float
    mean_canonical_corr: float
    residual_frobenius: float
    relative_residual: float
    stiefel_defect_P: float
    stiefel_defect_Q: float

    def project_source(self, X1: Any) -> np.ndarray:
        return _subtract_mean(X1, self.mean1) @ self.P

    def project_target(self, X2: Any) -> np.ndarray:
        return _subtract_mean(X2, self.mean2) @ self.Q

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "d1": int(self.P.shape[0]),
            "d2": int(self.Q.shape[0]),
            "k": int(self.P.shape[1]),
            "procrustes_similarity": float(self.procrustes_similarity),
            "mean_canonical_corr": float(self.mean_canonical_corr),
            "canonical_correlations": [float(v) for v in self.canonical_correlations],
            "residual_frobenius": float(self.residual_frobenius),
            "relative_residual": float(self.relative_residual),
            "stiefel_defect_P": float(self.stiefel_defect_P),
            "stiefel_defect_Q": float(self.stiefel_defect_Q),
        }


def fit_stiefel_procrustes(
    X1: Any,
    X2: Any,
    k: int,
    *,
    center: bool = True,
    reg: float = 1e-12,
) -> StiefelAlignmentResult:
    """Learn orthonormal Stiefel frames `P` (`d1 x k`) and `Q` (`d2 x k`) for `d1 != d2`.

    Combines top-`k` SVD subspace extraction (with regularized whitened canonical
    correlation diagnostics) and exact `O(k)` Orthogonal Procrustes rotation inside
    the principal subspaces so `P^T P = I_k`, `Q^T Q = I_k`, and `||X1_c P - X2_c Q||_F^2`
    achieves its global minimum over the principal Stiefel subspaces.

    Raises `ValueError` (`ERR_DEGENERATE_INPUT`) if a matrix, after centering, is zero up to
    rounding or has no singular value above 1e-6. The canonical correlations are accurate only
    if the first `k` singular values are well above `sqrt(reg)`.
    """
    arr1, arr2 = _validate_paired_matrices(X1, X2, min_samples=2)
    n_samples, d1 = arr1.shape
    _, d2 = arr2.shape
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise ValueError("ERR_INVALID_RANK: k must be an integer")
    k_int = int(k)
    max_rank = min(n_samples, d1, d2)
    if k_int < 1 or k_int > max_rank:
        raise ValueError(
            f"ERR_INVALID_RANK: k={k_int} outside valid range [1, {max_rank}]"
        )
    if reg < 0.0 or not np.isfinite(reg):
        raise ValueError("ERR_INVALID_REG: reg must be a finite non-negative float")

    if center:
        mean1 = np.mean(arr1, axis=0)
        mean2 = np.mean(arr2, axis=0)
        X1c = arr1 - mean1
        X2c = arr2 - mean2
    else:
        mean1 = np.zeros(d1, dtype=np.float64)
        mean2 = np.zeros(d2, dtype=np.float64)
        X1c = arr1.copy()
        X2c = arr2.copy()

    # Economy SVD of each modality view
    U1, S1, Vt1 = sla.svd(X1c, full_matrices=False)
    U2, S2, Vt2 = sla.svd(X2c, full_matrices=False)

    for name, arr, svals in (("X1", arr1, S1), ("X2", arr2, S2)):
        rounding = max(arr.shape) * np.finfo(np.float64).eps * float(np.linalg.norm(arr))
        if svals[0] <= max(1e-6, rounding):
            raise ValueError(
                f"ERR_DEGENERATE_INPUT: {name} is constant up to rounding or its scale is too "
                "small; multiply very small data by a constant first"
            )

    V1_k = Vt1[:k_int, :].T  # (d1, k), orthonormal columns
    V2_k = Vt2[:k_int, :].T  # (d2, k), orthonormal columns

    # Regularized whitened sample bases for canonical correlations. `reg` is absolute, so the
    # weights are close to 1 only for singular values well above sqrt(reg) (1e-6 by default).
    s1_k = S1[:k_int]
    s2_k = S2[:k_int]
    w1_scale = s1_k / np.sqrt(s1_k * s1_k + reg)
    w2_scale = s2_k / np.sqrt(s2_k * s2_k + reg)
    U1_white = U1[:, :k_int] * w1_scale[None, :]
    U2_white = U2[:, :k_int] * w2_scale[None, :]
    _, cca_svals, _ = sla.svd(U1_white.T @ U2_white, full_matrices=False)
    cca_corrs = np.clip(cca_svals, 0.0, 1.0)

    # Exact Orthogonal Procrustes on the principal k-D coordinates Z1, Z2
    Z1 = X1c @ V1_k  # (N, k)
    Z2 = X2c @ V2_k  # (N, k)
    W1, cross_svals, Wt2 = sla.svd(Z1.T @ Z2, full_matrices=False)
    W2 = Wt2.T

    P = V1_k @ W1  # (d1, k), P^T P = I_k
    Q = V2_k @ W2  # (d2, k), Q^T Q = I_k

    proj1 = X1c @ P
    proj2 = X2c @ Q
    norm1 = float(np.linalg.norm(proj1, ord="fro"))
    norm2 = float(np.linalg.norm(proj2, ord="fro"))
    proc_sim = float(np.clip(np.sum(cross_svals) / (norm1 * norm2), 0.0, 1.0))

    diff_frob = float(np.linalg.norm(proj1 - proj2, ord="fro"))
    energy = 0.5 * (norm1 * norm1 + norm2 * norm2)
    rel_res = float((diff_frob * diff_frob) / energy)

    eye_k = np.eye(k_int, dtype=np.float64)
    defect_P = float(np.linalg.norm(P.T @ P - eye_k, ord="fro"))
    defect_Q = float(np.linalg.norm(Q.T @ Q - eye_k, ord="fro"))

    return StiefelAlignmentResult(
        P=P,
        Q=Q,
        mean1=mean1,
        mean2=mean2,
        canonical_correlations=cca_corrs,
        singular_values=cross_svals,
        procrustes_similarity=proc_sim,
        mean_canonical_corr=float(np.mean(cca_corrs)),
        residual_frobenius=diff_frob,
        relative_residual=rel_res,
        stiefel_defect_P=defect_P,
        stiefel_defect_Q=defect_Q,
    )


def make_stiefel_metric(k: int, *, use_cca: bool = False) -> Callable[[Any, Any], float]:
    """Build a scalar Stiefel alignment metric callable carrying `.k` metadata."""
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1:
        raise ValueError("ERR_INVALID_RANK: k must be a positive integer")
    k_int = int(k)

    def _metric(X1: Any, X2: Any) -> float:
        res = fit_stiefel_procrustes(X1, X2, k_int)
        return res.mean_canonical_corr if use_cca else res.procrustes_similarity

    _metric.k = k_int  # type: ignore[attr-defined]
    _metric.higher_is_better = True  # type: ignore[attr-defined]
    # Values that are equal in exact arithmetic can differ by about 1e-14 here.
    _metric.tie_tolerance = 1e-12  # type: ignore[attr-defined]
    return _metric


def _unbiased_hsic(K: np.ndarray, L: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC estimator on symmetric Gram matrices (n >= 4)."""
    n = K.shape[0]
    K_tilde = K.copy()
    L_tilde = L.copy()
    np.fill_diagonal(K_tilde, 0.0)
    np.fill_diagonal(L_tilde, 0.0)

    k_row = np.sum(K_tilde, axis=1)
    l_row = np.sum(L_tilde, axis=1)
    k_sum = float(np.sum(k_row))
    l_sum = float(np.sum(l_row))

    term1 = float(np.sum(K_tilde * L_tilde))
    term2 = (k_sum * l_sum) / float((n - 1) * (n - 2))
    term3 = (2.0 / float(n - 2)) * float(np.dot(k_row, l_row))
    return (term1 + term2 - term3) / float(n * (n - 3))


def linear_cka(X1: Any, X2: Any, debiased: bool = True) -> float:
    """Compute Kornblith Linear CKA (defaulting to unbiased Song/Nguyen HSIC estimator).

    Raises `ValueError` if the scale of the data is too small (`ERR_DEGENERATE_GRAM`, also for
    constant data) or too large (`ERR_NONFINITE_METRIC`) for the products in the denominator.
    """
    min_n = 4 if debiased else 2
    arr1, arr2 = _validate_paired_matrices(X1, X2, min_samples=min_n)
    X1c = arr1 - np.mean(arr1, axis=0, keepdims=True)
    X2c = arr2 - np.mean(arr2, axis=0, keepdims=True)

    if not debiased:
        cross = float(np.linalg.norm(X1c.T @ X2c, ord="fro") ** 2)
        norm1 = float(np.linalg.norm(X1c.T @ X1c, ord="fro"))
        norm2 = float(np.linalg.norm(X2c.T @ X2c, ord="fro"))
        denom = _checked_cka_product(norm1, norm2, _GRAM_NORM_TOO_SMALL)
        return float(np.clip(cross / denom, 0.0, 1.0))

    K = X1c @ X1c.T
    L = X2c @ X2c.T
    hsic_kk = _unbiased_hsic(K, K)
    hsic_ll = _unbiased_hsic(L, L)
    denom = np.sqrt(_checked_cka_product(hsic_kk, hsic_ll, _SELF_HSIC_TOO_SMALL))
    hsic_kl = _unbiased_hsic(K, L)
    return float(np.clip(hsic_kl / denom, -1.0, 1.0))


linear_cka.higher_is_better = True  # type: ignore[attr-defined]


def _pairwise_euclidean_dist(X: np.ndarray) -> np.ndarray:
    sq_norms = np.sum(X * X, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (X @ X.T))
    np.fill_diagonal(dist_sq, 0.0)
    return np.sqrt(dist_sq)


def _pairwise_cosine_dist(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms <= 1e-15):
        raise ValueError("ERR_ZERO_NORM_ROW: cosine distance undefined for zero row after centering")
    X_unit = X / norms
    cos_sim = np.clip(X_unit @ X_unit.T, -1.0, 1.0)
    dist = np.maximum(0.0, 1.0 - cos_sim)
    np.fill_diagonal(dist, 0.0)
    return dist


def _normalized_relational_discrepancy(D1: np.ndarray, D2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(D1, ord="fro"))
    n2 = float(np.linalg.norm(D2, ord="fro"))
    if n1 <= 1e-15 or n2 <= 1e-15:
        raise ValueError("ERR_DEGENERATE_DISTANCE_MATRIX: zero pairwise distance matrix")
    D1_hat = D1 / n1
    D2_hat = D2 / n2
    return float(np.linalg.norm(D1_hat - D2_hat, ord="fro") / np.sqrt(2.0))


def _relational_part(X1: Any, X2: Any, dist: Callable[[np.ndarray], np.ndarray]) -> float:
    arr1, arr2 = _validate_paired_matrices(X1, X2, min_samples=3)
    X1c = arr1 - np.mean(arr1, axis=0, keepdims=True)
    X2c = arr2 - np.mean(arr2, axis=0, keepdims=True)
    return _normalized_relational_discrepancy(dist(X1c), dist(X2c))


def gromov_wasserstein_breakdown(X1: Any, X2: Any) -> dict[str, float]:
    """Return the Euclidean and the cosine relational discrepancy and their mean (combined).

    Rows are paired; no coupling is optimised (see `gromov_wasserstein_discrepancy`).
    """
    euc_gw = _relational_part(X1, X2, _pairwise_euclidean_dist)
    cos_gw = _relational_part(X1, X2, _pairwise_cosine_dist)
    return {
        "euclidean_gw": euc_gw,
        "cosine_gw": cos_gw,
        "combined_gw": 0.5 * (euc_gw + cos_gw),
    }


def gromov_wasserstein_discrepancy(X1: Any, X2: Any, *, mode: str = "both") -> float:
    """Normalized pairwise cosine/Euclidean distance-matrix discrepancy across `d1 != d2`.

    Returns a scale- and orthogonal-rotation-invariant relational discrepancy in `[0, 1]`,
    where `0.0` indicates isometric geometry across `d1 != d2` and larger values indicate
    greater relational distortion.

    Rows are paired; no coupling is optimised. So this is not the Gromov-Wasserstein distance,
    which is 0 for the same points in another order. The field `test_gw_discrepancy_mean` in the
    results of experiment 1 is the mean of this quantity over the seeds.

    `mode` "euclidean" or "cosine" computes only that distance, "both" the mean of the two. The
    cosine distance is undefined if a row equals the mean row (`ERR_ZERO_NORM_ROW`). The script of
    experiment 1 then uses "euclidean" in place of "both", and its results do not say so.
    """
    if mode not in {"both", "euclidean", "cosine"}:
        raise ValueError(f"ERR_INVALID_MODE: mode must be 'both', 'euclidean', or 'cosine', got {mode!r}")
    if mode == "euclidean":
        return _relational_part(X1, X2, _pairwise_euclidean_dist)
    if mode == "cosine":
        return _relational_part(X1, X2, _pairwise_cosine_dist)
    return gromov_wasserstein_breakdown(X1, X2)["combined_gw"]


gromov_wasserstein_discrepancy.higher_is_better = False  # type: ignore[attr-defined]
# Values that are equal in exact arithmetic can differ by about 1e-9 here, because the distance
# between two equal rows is computed as the square root of a rounding error.
gromov_wasserstein_discrepancy.tie_tolerance = 1e-7  # type: ignore[attr-defined]


class SpectralEigengapResult(dict):
    """Dict-compatible spectral eigengap and Davis-Kahan diagnostic record."""

    @property
    def gram_mismatch_frob(self) -> float:
        return float(self["gram_mismatch_frob"])

    @property
    def eigengap_k(self) -> float:
        return float(self["eigengap_k"])

    @property
    def balestriero_lecun_ratio(self) -> float:
        return float(self["balestriero_lecun_ratio"])

    @property
    def subspace_sin_theta_frob(self) -> float:
        return float(self["subspace_sin_theta_frob"])

    @property
    def davis_kahan_upper_bound(self) -> float:
        return float(self["davis_kahan_upper_bound"])

    @property
    def bound_satisfied(self) -> bool:
        return bool(self["bound_satisfied"])


def spectral_eigengap_diagnostic(X1: Any, X2: Any, k: int) -> SpectralEigengapResult:
    """Compute normalized Gram mismatch, `k`-th eigengap, Balestriero-LeCun ratio, and Davis-Kahan bound.

    Uses Frobenius-normalized centered sample Gram matrices `G_m = (X_m X_m^T) / ||X_m X_m^T||_F`
    (`N x N`, invariant to ambient dimensions `d1 != d2`). By Yu, Wang & Samworth (2015, Thm. 2),
    the top-`k` eigenspace misalignment satisfies:
        `||sin Theta(U_{1,k}, U_{2,k})||_F <= 2 * ||G_1 - G_2||_F / gamma_k`.
    The theorem holds with the gap `lambda_k - lambda_{k+1}` of either matrix, hence also with
    `gamma_k`, the mean of the two gaps. The ratio and the bound are computed with a gap of at
    least 1e-12. A smaller `gamma_k` counts as no gap (it occurs, for example, if `k` is larger
    than the rank of the data): the theorem then gives no bound, and `bound_satisfied` is True.
    """
    arr1, arr2 = _validate_paired_matrices(X1, X2, min_samples=3)
    n_samples = arr1.shape[0]
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise ValueError("ERR_INVALID_RANK: k must be an integer")
    k_int = int(k)
    if k_int < 1 or k_int >= n_samples:
        raise ValueError(f"ERR_INVALID_RANK: k={k_int} must satisfy 1 <= k < N={n_samples}")

    X1c = arr1 - np.mean(arr1, axis=0, keepdims=True)
    X2c = arr2 - np.mean(arr2, axis=0, keepdims=True)

    G1_raw = X1c @ X1c.T
    G2_raw = X2c @ X2c.T
    n1 = float(np.linalg.norm(G1_raw, ord="fro"))
    n2 = float(np.linalg.norm(G2_raw, ord="fro"))
    if n1 <= 1e-15 or n2 <= 1e-15:
        raise ValueError("ERR_DEGENERATE_GRAM: zero Gram norm in spectral diagnostic")

    G1 = G1_raw / n1
    G2 = G2_raw / n2
    mismatch = float(np.linalg.norm(G1 - G2, ord="fro"))

    evals1_asc, evecs1_asc = sla.eigh(G1)
    evals2_asc, evecs2_asc = sla.eigh(G2)
    evals1 = np.maximum(0.0, evals1_asc[::-1])
    evals2 = np.maximum(0.0, evals2_asc[::-1])
    U1_k = evecs1_asc[:, ::-1][:, :k_int]
    U2_k = evecs2_asc[:, ::-1][:, :k_int]

    gap1 = float(max(0.0, evals1[k_int - 1] - evals1[k_int]))
    gap2 = float(max(0.0, evals2[k_int - 1] - evals2[k_int]))
    gamma_k = 0.5 * (gap1 + gap2)
    eff_gap = max(gamma_k, 1e-12)

    # Norm of the part of U2_k outside the span of U1_k. The equivalent formula
    # sqrt(k - ||U1_k^T U2_k||_F^2) would turn a rounding error of 1e-16 into a sine of 1e-8.
    sin_theta = float(np.linalg.norm(U2_k - U1_k @ (U1_k.T @ U2_k), ord="fro"))

    bl_ratio = float(mismatch / eff_gap)
    dk_bound = float(2.0 * bl_ratio)

    return SpectralEigengapResult(
        k=k_int,
        gram_mismatch_frob=mismatch,
        eigengap_1=gap1,
        eigengap_2=gap2,
        eigengap_k=gamma_k,
        balestriero_lecun_ratio=bl_ratio,
        subspace_sin_theta_frob=sin_theta,
        davis_kahan_upper_bound=dk_bound,
        bound_satisfied=bool(gamma_k < 1e-12 or sin_theta <= dk_bound + 1e-12),
    )
