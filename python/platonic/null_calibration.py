"""Permutation null calibration and sample-starvation guards.

Refuses to run when `N < 5 * k` (`ERR_SAMPLE_STARVED`): a rule of thumb against fitting a
rank-`k` alignment on too few samples, not a bound on how much such a fit can overstate
alignment. Computes Monte Carlo permutation `p`-values with the Phipson-Smyth add-one rule
`(1 + #extreme) / (n_perm + 1)` and `z`-scores against the permutation null.
"""

from __future__ import annotations

import sys
from typing import Any, Callable

import numpy as np

sys.dont_write_bytecode = True


class NullTestResult(dict):
    """Dict subclass exposing both attribute and key access for JSON & Python ergonomics."""

    @property
    def observed(self) -> float:
        return float(self["observed"])

    @property
    def null_mean(self) -> float:
        return float(self["null_mean"])

    @property
    def null_std(self) -> float:
        return float(self["null_std"])

    @property
    def z_score(self) -> float | None:
        z = self["z_score"]
        return None if z is None else float(z)

    @property
    def p_value(self) -> float:
        return float(self["p_value"])


def _resolve_effective_k(metric_fn: Callable[[Any, Any], float], X1: np.ndarray, X2: np.ndarray, k: int | None) -> int:
    if k is not None:
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1:
            raise ValueError("ERR_INVALID_RANK: k must be a positive integer")
        return int(k)

    attr_k = getattr(metric_fn, "k", None)
    if attr_k is not None:
        if not isinstance(attr_k, (int, np.integer)) or isinstance(attr_k, bool) or int(attr_k) < 1:
            raise ValueError("ERR_INVALID_RANK: metric_fn.k must be a positive integer")
        return int(attr_k)

    kw_dict = getattr(metric_fn, "keywords", None)
    if isinstance(kw_dict, dict) and kw_dict.get("k") is not None:
        kw_k = kw_dict["k"]
        if not isinstance(kw_k, (int, np.integer)) or isinstance(kw_k, bool) or int(kw_k) < 1:
            raise ValueError("ERR_INVALID_RANK: partial metric_fn k must be a positive integer")
        return int(kw_k)

    return int(min(X1.shape[1], X2.shape[1]))


def _finite_metric_value(value: Any) -> float:
    # A comparison with NaN is false. So NaN would never count as extreme, and the p-value would be
    # the smallest possible one.
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"ERR_NONFINITE_METRIC: metric_fn returned {val}")
    return val


def permutation_null_test(
    metric_fn: Callable[[Any, Any], float],
    X1: Any,
    X2: Any,
    n_perm: int = 250,
    seed: int = 0,
    *,
    k: int | None = None,
    higher_is_better: bool | None = None,
) -> NullTestResult:
    """Run paired row-permutation null test with mandatory `N >= 5 * k` guard.

    Raises `ValueError("ERR_SAMPLE_STARVED")` whenever sample count `N < 5 * k`, and
    `ValueError("ERR_NONFINITE_METRIC")` if `metric_fn` returns NaN or infinity.
    Returns `NullTestResult` containing `observed`, `null_mean`, `null_std`, `z_score`, and
    empirical `p_value` (`(1 + #extreme) / (n_perm + 1)`). This p-value is valid, but biased
    upward: on average it is not smaller than the p-value over all permutations. `z_score` is
    `None` if the null values have no spread (standard deviation at most 1e-12, or one value).

    `metric_fn` can have these attributes: `k`; `higher_is_better` (True if missing); and
    `tie_tolerance` (1e-15 if missing): a null value that is less extreme than `observed` by at
    most this amount counts as equal. A lambda or `functools.partial` around a metric does not
    have the attributes of the metric. So pass `higher_is_better=False` for a wrapped distance.
    """
    arr1 = np.asarray(X1, dtype=np.float64)
    arr2 = np.asarray(X2, dtype=np.float64)
    if arr1.ndim != 2 or arr2.ndim != 2:
        raise ValueError("ERR_INVALID_NDIM: X1 and X2 must be 2D matrices")
    if arr1.shape[0] != arr2.shape[0]:
        raise ValueError(
            f"ERR_SHAPE_MISMATCH: sample counts differ ({arr1.shape[0]} vs {arr2.shape[0]})"
        )
    if arr1.shape[1] < 1 or arr2.shape[1] < 1:
        raise ValueError("ERR_EMPTY_FEATURES: feature dimensions must be >= 1")
    if not (np.all(np.isfinite(arr1)) and np.all(np.isfinite(arr2))):
        raise ValueError("ERR_NONFINITE_INPUT: X1 and X2 must be finite")
    if not isinstance(n_perm, (int, np.integer)) or isinstance(n_perm, bool) or int(n_perm) < 1:
        raise ValueError("ERR_INVALID_N_PERM: n_perm must be an integer >= 1")

    n_samples = int(arr1.shape[0])
    k_eff = _resolve_effective_k(metric_fn, arr1, arr2, k)
    if n_samples < 5 * k_eff:
        raise ValueError(
            f"ERR_SAMPLE_STARVED: N={n_samples} < 5*k={5 * k_eff} (effective k={k_eff})"
        )

    if higher_is_better is None:
        hib = bool(getattr(metric_fn, "higher_is_better", True))
    else:
        hib = bool(higher_is_better)
    tie_tol = float(getattr(metric_fn, "tie_tolerance", 1e-15))
    if not np.isfinite(tie_tol) or tie_tol < 0.0:
        raise ValueError(
            "ERR_INVALID_TIE_TOLERANCE: metric_fn.tie_tolerance must be finite and non-negative"
        )

    observed = _finite_metric_value(metric_fn(arr1, arr2))
    rng = np.random.default_rng(int(seed))
    n_perm_int = int(n_perm)
    null_vals = np.empty(n_perm_int, dtype=np.float64)
    for idx in range(n_perm_int):
        perm = rng.permutation(n_samples)
        null_vals[idx] = _finite_metric_value(metric_fn(arr1, arr2[perm]))

    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1)) if n_perm_int > 1 else 0.0
    z_score = float((observed - null_mean) / null_std) if null_std > 1e-12 else None

    if hib:
        n_extreme = int(np.sum(null_vals >= observed - tie_tol))
    else:
        n_extreme = int(np.sum(null_vals <= observed + tie_tol))
    p_value = float((1 + n_extreme) / (n_perm_int + 1))

    return NullTestResult(
        observed=observed,
        null_mean=null_mean,
        null_std=null_std,
        z_score=z_score,
        p_value=p_value,
        n_perm=n_perm_int,
        n_samples=n_samples,
        effective_k=k_eff,
        higher_is_better=hib,
    )
