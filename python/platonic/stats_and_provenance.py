"""Pure-stdlib statistical inference, matched-denominator safety scoring, cryptographic
provenance builders, and AST outcome-guard scanning for Platonic Neuralese v2.0.

No third-party package is imported at module load time.
`permutation_cka_test` uses NumPy when it is installed and pure-Python 2D Gram arithmetic when it
is not. The two draw different permutations for the same seed, so their p-values can differ; the
result says which one ran.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib
import math
import numbers
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence

sys.dont_write_bytecode = True

DEFAULT_REPO_ROOT: Path = Path(__file__).resolve().parents[2]

# The outcome-guard scan knows a measured quantity only by its name. A name counts if one of its
# parts between underscores is in the first list, or if `_` + name contains an entry of the
# second list (`_p_value` is in `max_p_value`, but not in `clip_value`).
_SINGLE_METRIC_TOKENS: frozenset[str] = frozenset(
    {
        "acc",
        "accuracy",
        "coverage",
        "miscoverage",
        "mi",
        "fpr",
        "tpr",
        "fdr",
        "recall",
        "auroc",
        "evasion",
        "cka",
        "overlap",
        "cosine",
        "abstention",
        "auc",
        "discrepancy",
        "eigengap",
        "gw",
        "kurtosis",
        "mse",
        "nll",
        "perplexity",
        "ppl",
        "pvalue",
        "rate",
        "speedup",
        "zscore",
    }
)

_COMPOUND_METRIC_SUBSTRINGS: tuple[str, ...] = (
    "mutual_info",
    "false_cert",
    "pass_rate",
    "cert_rate",
    "_p_value",
    "_z_score",
    "_ci_low",
    "_ci_high",
    "_safe_prob",
)


def _is_bool_scalar(x: Any) -> bool:
    return isinstance(x, bool) or type(x).__name__ in ("bool", "bool_")


def _validate_int_not_bool(x: Any, err_code: str, name: str) -> int:
    if _is_bool_scalar(x) or not isinstance(x, numbers.Integral):
        raise ValueError(f"{err_code}: {name} must be an integer (not bool), got {x!r}")
    return int(x)


def _validate_flag(x: Any, name: str) -> bool:
    if _is_bool_scalar(x) or (isinstance(x, numbers.Integral) and int(x) in (0, 1)):
        return bool(x)
    raise ValueError(f"ERR_INVALID_FLAG: {name} entries must be booleans or 0/1, got {x!r}")


def _validate_alpha(alpha: Any) -> float:
    if _is_bool_scalar(alpha) or not isinstance(alpha, numbers.Real):
        raise ValueError("ERR_INVALID_ALPHA: alpha must be a finite float in (0, 1)")
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"ERR_INVALID_ALPHA: alpha={alpha!r} must satisfy 0 < alpha < 1")
    return a


# --- Regularized incomplete beta function ---------------------------------------------------
#
# Written for this project from the formulas of the NIST Digital Library of Mathematical
# Functions (DLMF), section 8.17, "Incomplete Beta Functions", https://dlmf.nist.gov/8.17,
# which assumes a > 0, b > 0 and 0 <= x <= 1:
#
#   (8.17.2)   I_x(a, b) = B_x(a, b) / B(a, b)
#   (8.17.3)   B(a, b)   = Gamma(a) Gamma(b) / Gamma(a + b)
#   (8.17.4)   I_x(a, b) = 1 - I_{1-x}(b, a)
#   (8.17.8)   B_x(a, b) = x^a (1 - x)^b / a * F(a + b, 1; a + 1; x)
#   (8.17.22)  I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * 1 / (1 + d_1 / (1 + d_2 / (1 + ...)))
#   (8.17.23)  d_{2m}    = m (b - m) x / ((a + 2m - 1)(a + 2m))
#              d_{2m+1}  = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1))
#
# Section 8.17(v) says that (8.17.22) converges rapidly for x < (a + 1) / (a + b + 2) and that
# otherwise I_{1-x}(b, a) should be computed and (8.17.4) applied.
#
# How the fraction is evaluated here. Write it as 1 / w_0 with w_{n-1} = 1 + d_n / w_n. Cutting
# the fraction after d_N is the same as setting w_N = 1; the recurrence then runs from n = N down
# to n = 1. The cut is doubled until two successive values of w_0 agree to a few rounding units.
# Comparing (8.17.8) with (8.17.22) shows that 1 / w_0 = F(a + b, 1; a + 1; x), a power series
# whose terms are all positive, so the limit satisfies 0 < w_0 <= 1 for 0 <= x < 1.

_INCBETA_FIRST_PAIRS: int = 16
_INCBETA_LAST_PAIRS: int = 1 << 16
_INCBETA_AGREEMENT: float = 8.0 * sys.float_info.epsilon


def _incbeta_fraction_denominator(a: float, b: float, x: float, pairs: int) -> float:
    """Return w_0 of the continued fraction (8.17.22) cut after d_N, where N = 2 * pairs + 1.

    Returns NaN when a denominator of the cut fraction is exactly zero; the caller then cuts
    deeper. A NaN argument also gives NaN.
    """
    w = 1.0
    for pair in range(pairs, 0, -1):
        j = float(pair)  # the index m of (8.17.23)
        centre = a + 2.0 * j
        w = 1.0 - (a + j) * (a + b + j) * x / (centre * (centre + 1.0) * w)  # n = 2m + 1
        if w == 0.0:
            return math.nan
        w = 1.0 + j * (b - j) * x / ((centre - 1.0) * centre * w)  # n = 2m
        if w == 0.0:
            return math.nan
    return 1.0 - (a + b) * x / ((a + 1.0) * w)  # n = 1


def _incbeta_converged_denominator(a: float, b: float, x: float) -> float:
    """Return w_0 of (8.17.22) by doubling the cut until two successive values agree.

    Raises `ArithmeticError` if no two successive values agree within `_INCBETA_LAST_PAIRS`
    pairs of partial numerators.
    """
    pairs = _INCBETA_FIRST_PAIRS
    shallow = _incbeta_fraction_denominator(a, b, x, pairs)
    while pairs < _INCBETA_LAST_PAIRS:
        pairs *= 2
        deep = _incbeta_fraction_denominator(a, b, x, pairs)
        # The comparison is false when either value is NaN, so a zero denominator at one cut
        # only forces a deeper cut.
        if deep > 0.0 and abs(deep - shallow) <= _INCBETA_AGREEMENT * deep:
            return deep
        shallow = deep
    raise ArithmeticError(
        "ERR_INCOMPLETE_BETA_NOT_CONVERGED: the continued fraction for I_x(a, b) did not settle "
        f"within {_INCBETA_LAST_PAIRS} pairs of terms (a={a!r}, b={b!r}, x={x!r})"
    )


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for a > 0 and b > 0.

    Returns 0.0 for x <= 0 and 1.0 for x >= 1, whatever a and b are. Returns NaN if x is NaN,
    or if a or b is NaN or infinite and 0 < x < 1. Any other value returned lies in [0, 1].
    Formulas and the evaluation scheme are described in the comment above.

    Raises `ArithmeticError` (`ERR_INCOMPLETE_BETA_NOT_CONVERGED`) if the continued fraction
    does not settle within its limit of terms. In scans of sampled arguments that was seen
    only with both shapes at 1e11 or more and x within 1e-7 relative of the switching point
    (a + 1) / (a + b + 2). At the switching point itself it was raised for every pair of
    shapes tried with both from 1e12 to 1e16. With larger shapes the call does not always end
    that way: from about 4e16, `math.exp` raises `OverflowError` (also an `ArithmeticError`)
    on the computed logarithm of the weight for some pairs, and for others a value is
    returned that can be wrong: `_betainc_reg(1e18, 1e18, 0.5)` returns 1.0, where the symmetry
    I_x(a, b) = 1 - I_{1-x}(b, a) gives 0.5. With smaller shapes it was raised for some of the
    arguments that close to the switching point and not for others, and for fewer of them as
    the shapes decrease. With equal shapes: at 5e11 one rounding unit above the switching
    point but not at it, at 4e11 at the switching point, for 1 of 2040 such arguments at
    3.1e11 and for none of 2044 at 3e11; yet it was raised at x = 0.5 for the shapes
    299999999781 and 300000000220. It was not seen in 3965 such arguments with one shape at
    5e10. These are counts from samples and single cases, not bounds.

    Accuracy has two limits. The factor x^a (1 - x)^b / B(a, b) is formed as the exponential of
    a difference of `math.lgamma` values, so its relative error grows roughly in proportion to
    a + b. The sum a + b is also rounded to a double before `math.lgamma` is applied; at
    a = 10000, b = 0.2 that rounding alone moves the factor by 6.7e-12 relative. The continued
    fraction is evaluated in double precision. Its rounding error grows with the leading shape
    and is largest at or just below the switching point: compared with 60-digit values of
    F(a + b, 1; a + 1; x) taken at the exact sum a + b, at 3000 arguments at or below the
    switching point for each of several other shapes from 0.01 upward, it stayed below 2e-13
    relative at a leading shape of 1000 and reached 2.0e-12 at a leading shape of 10000; in
    both cases the largest values came with the other shape at 0.3 or below. The whole result,
    compared with 50-digit values on a grid of shapes from 0.2 to 10000 and leaving out values
    of I_x below 1e-300, was off by at most 3.8e-10 relative (at a = 10000, b = 0.4 and x at
    the switching point, where the result is one minus a tail of about 0.93).
    `python/tests/test_incomplete_beta_reference.py` holds reference values and the tolerance
    they are checked against.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # ln of x^a (1 - x)^b / B(a, b). The same factor serves both sides of the symmetry (8.17.4).
    log_weight = (
        a * math.log(x)
        + b * math.log1p(-x)
        - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    )
    if math.isnan(log_weight):
        return math.nan
    weight = math.exp(log_weight)
    # Section 8.17(v): use the fraction directly below this threshold, the mirrored one above it.
    direct = x < (a + 1.0) / (a + b + 2.0)
    if direct:
        lead, other, point = a, b, x
    else:
        lead, other, point = b, a, 1.0 - x
    if weight == 0.0:
        tail = 0.0
    else:
        tail = min(1.0, weight / (lead * _incbeta_converged_denominator(lead, other, point)))
    return tail if direct else 1.0 - tail


def _beta_ppf(p: float, a: float, b: float) -> float:
    """Numerical inverse of the regularized incomplete beta function: x with I_x(a, b) = p.

    Uses the closed forms when `a == 1` or `b == 1`, otherwise 100 bisection steps on (0, 1)
    followed by at most 8 Newton steps. Returns 0.0 for p <= 0 and 1.0 for p >= 1.
    """
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if a == 1.0:
        return -math.expm1(math.log1p(-p) / b)
    if b == 1.0:
        return math.exp(math.log(p) / a)

    lo = 0.0
    hi = 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _betainc_reg(a, b, mid) < p:
            lo = mid
        else:
            hi = mid

    x = 0.5 * (lo + hi)
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    for _ in range(8):
        if x <= 0.0 or x >= 1.0:
            break
        err = _betainc_reg(a, b, x) - p
        if abs(err) <= 1e-15:
            break
        log_pdf = (a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x) - log_beta
        if log_pdf < -700.0:
            break
        pdf = math.exp(log_pdf)
        if pdf <= 0.0:
            break
        x_next = x - err / pdf
        if lo < x_next < hi:
            x = x_next
        else:
            x = 0.5 * (lo + hi)
            break
    return max(0.0, min(1.0, x))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> dict[str, float | int]:
    """Compute the two-sided Clopper-Pearson (1 - alpha) confidence interval for a binomial rate.

    If `k` counts the successes in `n` independent trials that share one success probability,
    the interval contains that probability with probability at least `1 - alpha`. It is the
    interval usually called "exact": it comes from the binomial distribution and not from a
    normal approximation. Its ends are beta quantiles found numerically by `_beta_ppf`, so they
    carry floating-point error.

    When `n == 0` (`k == 0`), returns finite JSON-serializable bounds
    `{"k": 0, "n": 0, "n_denom": 0, "rate": 0.0, "ci_low": 0.0, "ci_high": 1.0}`.
    Raises `ValueError` if `k < 0`, `n < 0`, `k > n`, or `alpha` invalid. Raises
    `ArithmeticError` if `_betainc_reg` does. Whether it does depends on the exact counts and
    not only on their size: it was seen for `k = 10**12`, `n = 2 * 10**12`, for
    `k = 5 * 10**11 - 4`, `n = 10**12` and for `k = 3 * 10**11 - 220`, `n = 6 * 10**11`, and
    not for `k = 5 * 10**11`, `n = 10**12`. It was not seen in 2403 calls with
    `n = 5 * 10**11` and `k` within 400 of `n / 4`, `n / 2` or `3 * n / 4`, nor in 800 calls
    with random counts and `n` below `10**12`. These are samples, not bounds; the docstring
    of `_betainc_reg` says where that function was seen to raise.
    """
    k_int = _validate_int_not_bool(k, "ERR_INVALID_COUNTS", "k")
    n_int = _validate_int_not_bool(n, "ERR_INVALID_COUNTS", "n")
    a = _validate_alpha(alpha)
    if n_int < 0 or k_int < 0 or k_int > n_int:
        raise ValueError(f"ERR_INVALID_COUNTS: require 0 <= k <= n, got k={k_int}, n={n_int}")

    if n_int == 0:
        return {
            "k": 0,
            "n": 0,
            "n_denom": 0,
            "rate": 0.0,
            "ci_low": 0.0,
            "ci_high": 1.0,
        }

    half_alpha = 0.5 * a
    rate = float(k_int) / float(n_int)
    ci_low = 0.0 if k_int == 0 else _beta_ppf(half_alpha, float(k_int), float(n_int - k_int + 1))
    ci_high = (
        1.0 if k_int == n_int else _beta_ppf(1.0 - half_alpha, float(k_int + 1), float(n_int - k_int))
    )
    ci_low = max(0.0, min(rate, ci_low))
    ci_high = max(rate, min(1.0, ci_high))
    return {
        "k": int(k_int),
        "n": int(n_int),
        "n_denom": int(n_int),
        "rate": float(rate),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    m = len(sorted_vals)
    if m == 1:
        return float(sorted_vals[0])
    pos = q * float(m - 1)
    lo_idx = int(math.floor(pos))
    hi_idx = int(math.ceil(pos))
    if lo_idx == hi_idx:
        return float(sorted_vals[lo_idx])
    frac = pos - float(lo_idx)
    return float(sorted_vals[lo_idx] * (1.0 - frac) + sorted_vals[hi_idx] * frac)


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute deterministic nonparametric percentile bootstrap CI for the sample mean.

    One value says nothing about the spread of the mean, so `ci_low` and `ci_high` are then `None`.
    """
    a = _validate_alpha(alpha)
    n_boot_int = _validate_int_not_bool(n_boot, "ERR_INVALID_N_BOOT", "n_boot")
    if n_boot_int < 1:
        raise ValueError("ERR_INVALID_N_BOOT: n_boot must be an integer >= 1")
    seed_int = _validate_int_not_bool(seed, "ERR_INVALID_SEED", "seed")

    vals: list[float] = []
    for v in values:
        if _is_bool_scalar(v) or not isinstance(v, numbers.Real):
            raise ValueError(f"ERR_INVALID_VALUE: bootstrap values must be real numbers, got {v!r}")
        vals.append(float(v))
    n = len(vals)
    if n == 0:
        raise ValueError("ERR_EMPTY_VALUES: bootstrap_mean_ci requires at least 1 value")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("ERR_NONFINITE_INPUT: bootstrap values must be finite")

    mean_val = math.fsum(vals) / float(n)
    if n == 1:
        return {
            "n": 1,
            "n_boot": int(n_boot_int),
            "mean": float(mean_val),
            "std": 0.0,
            "ci_low": None,
            "ci_high": None,
        }

    var = math.fsum((v - mean_val) ** 2 for v in vals) / float(n - 1)
    std_val = math.sqrt(max(0.0, var))

    rng = random.Random(int(seed_int))
    inv_n = 1.0 / float(n)
    boot_means = [
        math.fsum(vals[rng.randrange(n)] for _ in range(n)) * inv_n
        for _ in range(n_boot_int)
    ]
    boot_means.sort()
    ci_low = _linear_quantile(boot_means, 0.5 * a)
    ci_high = _linear_quantile(boot_means, 1.0 - 0.5 * a)
    return {
        "n": int(n),
        "n_boot": int(n_boot_int),
        "mean": float(mean_val),
        "std": float(std_val),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def _student_t_ppf_two_sided(alpha: float, df: int) -> float:
    """Two-sided Student-t critical value t_{df, 1 - alpha/2} via the regularized incomplete beta."""
    a = _validate_alpha(alpha)
    df_int = _validate_int_not_bool(df, "ERR_INVALID_DF", "df")
    if df_int < 1:
        raise ValueError(f"ERR_INVALID_DF: df must be >= 1, got {df_int}")
    # For T ~ t_df, P(|T| >= t) = I_x(df/2, 1/2) where x = df / (df + t^2)
    x = _beta_ppf(a, 0.5 * float(df_int), 0.5)
    if x <= 0.0:
        return float("inf")
    return math.sqrt(float(df_int) * ((1.0 / x) - 1.0))


def student_t_ci_from_summary(
    n: int,
    mean: float,
    std: float,
    *,
    alpha: float = 0.05,
    clamp_low: float | None = None,
    clamp_high: float | None = None,
) -> dict[str, Any]:
    """Compute the two-sided (1 - alpha) Student-t confidence interval from (n, mean, sample_std).

    The interval is `mean +/- t * std / sqrt(n)` with `t` the `1 - alpha / 2` quantile of the
    Student-t distribution with `n - 1` degrees of freedom. If the `n` values are independent
    draws from one normal distribution and `std` is their sample standard deviation (divisor
    `n - 1`), the interval before clamping contains the distribution mean with probability
    `1 - alpha`. `clamp_low` and `clamp_high`, when given, clip both ends; they must be finite,
    and `clamp_low` must not be larger than `clamp_high`. For `n == 1` no interval is defined:
    `t_crit`, `ci_low` and `ci_high` are `None`.
    """
    a = _validate_alpha(alpha)
    n_int = _validate_int_not_bool(n, "ERR_INVALID_N", "n")
    if n_int < 1:
        raise ValueError(f"ERR_EMPTY_VALUES: require n >= 1, got {n_int}")
    if _is_bool_scalar(mean) or not isinstance(mean, numbers.Real) or not math.isfinite(float(mean)):
        raise ValueError(f"ERR_NONFINITE_INPUT: mean must be a finite real number, got {mean!r}")
    if (
        _is_bool_scalar(std)
        or not isinstance(std, numbers.Real)
        or not math.isfinite(float(std))
        or float(std) < 0.0
    ):
        raise ValueError(
            f"ERR_INVALID_STD: std must be a finite non-negative real number, got {std!r}"
        )
    for name, bound in (("clamp_low", clamp_low), ("clamp_high", clamp_high)):
        if bound is not None and (
            _is_bool_scalar(bound)
            or not isinstance(bound, numbers.Real)
            or not math.isfinite(float(bound))
        ):
            raise ValueError(
                f"ERR_INVALID_CLAMP_BOUNDS: {name} must be a finite real number or None, got {bound!r}"
            )
    if clamp_low is not None and clamp_high is not None and float(clamp_low) > float(clamp_high):
        raise ValueError(
            f"ERR_INVALID_CLAMP_BOUNDS: clamp_low ({clamp_low}) > clamp_high ({clamp_high})"
        )

    m = float(mean)
    s = float(std)
    if n_int == 1:
        return {
            "n": 1,
            "n_seeds": 1,
            "mean": float(m),
            "std": float(s),
            "df": 0,
            "t_crit": None,
            "ci_low": None,
            "ci_high": None,
            "ci_method": "undefined_single_seed",
        }

    df_val = n_int - 1
    t_crit = _student_t_ppf_two_sided(a, df_val)
    half_width = t_crit * (s / math.sqrt(float(n_int)))
    lo = m - half_width
    hi = m + half_width

    if clamp_low is not None:
        lo = max(float(clamp_low), lo)
        hi = max(float(clamp_low), hi)
    if clamp_high is not None:
        lo = min(float(clamp_high), lo)
        hi = min(float(clamp_high), hi)

    return {
        "n": int(n_int),
        "n_seeds": int(n_int),
        "mean": float(m),
        "std": float(s),
        "df": int(df_val),
        "t_crit": float(t_crit),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_method": "student_t",
    }


def student_t_mean_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
    clamp_low: float | None = None,
    clamp_high: float | None = None,
) -> dict[str, Any]:
    """Compute the two-sided (1 - alpha) Student-t confidence interval for the mean of `values`.

    Takes the mean and the sample standard deviation (divisor `n - 1`) of `values` and passes
    them to `student_t_ci_from_summary`; the normality assumption stated there applies to the
    entries of `values`, and `n` is their number.
    """
    vals: list[float] = []
    for v in values:
        if _is_bool_scalar(v) or not isinstance(v, numbers.Real):
            raise ValueError(f"ERR_INVALID_VALUE: student_t values must be real numbers, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("ERR_NONFINITE_INPUT: student_t values must be finite")
        vals.append(fv)
    n = len(vals)
    if n == 0:
        raise ValueError("ERR_EMPTY_VALUES: student_t_mean_ci requires at least 1 value")
    mean_val = math.fsum(vals) / float(n)
    if n == 1:
        std_val = 0.0
    else:
        var = math.fsum((v - mean_val) ** 2 for v in vals) / float(n - 1)
        std_val = math.sqrt(max(0.0, var))
    return student_t_ci_from_summary(
        n=n,
        mean=mean_val,
        std=std_val,
        alpha=alpha,
        clamp_low=clamp_low,
        clamp_high=clamp_high,
    )


def seed_rate_student_t_ci(
    per_seed_metrics: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute an interval for a rate measured on several seeds, as the hull of two intervals.

    Over the seeds with `n_i > 0`, the first interval is the Student-t interval of the per-seed
    rates `k_i / n_i`, clamped to [0, 1]. The second has the Clopper-Pearson form evaluated at
    the mean counts per seed (`k_bar`, `n_bar`, which need not be integers), so it is as wide
    as a binomial interval for one seed of average size. The result runs from the smaller of
    the two lower ends to the larger of the two upper ends, which keeps it from collapsing when
    the seeds happen to agree. With one such seed only the second interval is used. No coverage
    probability is derived for the combination; `ci_method` names the rule
    (`conservative_t_clopper_pearson`) and is a label, not a proved property.
    """
    a = _validate_alpha(alpha)
    items = list(per_seed_metrics)
    if not items:
        raise ValueError("ERR_EMPTY_SEED_METRICS: seed_rate_student_t_ci requires >= 1 seed record")

    S = len(items)
    pairs: list[tuple[int, int]] = []
    for idx, rec in enumerate(items):
        if not isinstance(rec, Mapping):
            raise ValueError(f"ERR_INVALID_SEED_METRIC[{idx}]: expected Mapping")
        k_i = _validate_int_not_bool(rec.get("k"), "ERR_INVALID_COUNTS", f"seed[{idx}].k")
        n_i = _validate_int_not_bool(rec.get("n"), "ERR_INVALID_COUNTS", f"seed[{idx}].n")
        if n_i < 0 or k_i < 0 or k_i > n_i:
            raise ValueError(
                f"ERR_INVALID_COUNTS: seed[{idx}] requires 0 <= k <= n, got k={k_i}, n={n_i}"
            )
        pairs.append((k_i, n_i))

    defined = [(k_i, n_i) for (k_i, n_i) in pairs if n_i > 0]
    m = len(defined)
    if m == 0:
        return {
            "k": 0,
            "n": 0,
            "n_denom": 0,
            "n_seeds": int(S),
            "n_seeds_defined": 0,
            "rate": None,
            "mean": None,
            "pooled_rate": None,
            "seed_rate_mean": None,
            "std": None,
            "df": 0,
            "t_crit": None,
            "per_seed_min": None,
            "per_seed_max": None,
            "ci_low": None,
            "ci_high": None,
            "ci_method": "undefined_zero_denom",
        }

    total_k = sum(k_i for k_i, _ in defined)
    total_n = sum(n_i for _, n_i in defined)
    pooled_rate = float(total_k) / float(total_n)
    defined_rates = [float(k_i) / float(n_i) for k_i, n_i in defined]
    seed_mean = math.fsum(defined_rates) / float(m)

    k_bar = float(total_k) / float(m)
    n_bar = float(total_n) / float(m)
    single_low = 0.0 if total_k == 0 else _beta_ppf(0.5 * a, k_bar, n_bar - k_bar + 1.0)
    single_high = (
        1.0 if total_k == total_n else _beta_ppf(1.0 - 0.5 * a, k_bar + 1.0, n_bar - k_bar)
    )

    if m == 1:
        std_val = 0.0
        df_val = 0
        t_crit: float | None = None
        ci_low = max(0.0, float(single_low))
        ci_high = min(1.0, float(single_high))
        ci_method = "single_defined_seed_clopper_pearson"
    else:
        t_res = student_t_mean_ci(defined_rates, alpha=a, clamp_low=0.0, clamp_high=1.0)
        std_val = float(t_res["std"])
        df_val = int(t_res["df"])
        t_crit = float(t_res["t_crit"])
        ci_low = max(0.0, min(float(t_res["ci_low"]), float(single_low)))
        ci_high = min(1.0, max(float(t_res["ci_high"]), float(single_high)))
        ci_method = "conservative_t_clopper_pearson"

    return {
        "k": int(total_k),
        "n": int(total_n),
        "n_denom": int(total_n),
        "n_seeds": int(S),
        "n_seeds_defined": int(m),
        "rate": float(pooled_rate),
        "mean": float(pooled_rate),
        "pooled_rate": float(pooled_rate),
        "seed_rate_mean": float(seed_mean),
        "std": float(std_val),
        "df": int(df_val),
        "t_crit": t_crit,
        "per_seed_min": float(min(defined_rates)),
        "per_seed_max": float(max(defined_rates)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_method": ci_method,
    }


_GRAM_NORM_TOO_SMALL: str = (
    "ERR_DEGENERATE_GRAM: Gram matrix norm at most 1e-15: the data is constant, or its scale is "
    "very small (then multiply it by a constant first)"
)
_SELF_HSIC_TOO_SMALL: str = (
    "ERR_DEGENERATE_GRAM: unbiased self-HSIC at most 1e-15: the data is degenerate (for example "
    "equal or mutually orthogonal rows), or its scale is very small (then multiply it by a "
    "constant first)"
)


def _checked_cka_product(a: float, b: float, too_small: str) -> float:
    """Return `a * b` for the two Gram norms or self-HSIC values in the denominator of CKA.

    Raises `ERR_NONFINITE_METRIC` on overflow, which would otherwise give a CKA of 0 or NaN, and
    the message `too_small` if `a` or `b` is at most 1e-15.
    """
    product = a * b
    if not math.isfinite(product):
        raise ValueError(
            "ERR_NONFINITE_METRIC: overflow in the denominator of CKA; divide the data by a "
            "constant first"
        )
    if a <= 1e-15 or b <= 1e-15:
        raise ValueError(too_small)
    return product


def _fsum_or_inf(terms: Iterable[float]) -> float:
    """Return `math.fsum(terms)`, or infinity where a term or the sum raises an overflow error."""
    try:
        return math.fsum(terms)
    except (OverflowError, ValueError):  # fsum raises ValueError for inf - inf
        return math.inf


def _permutation_cka_pure_python(
    X: Sequence[Sequence[float]],
    Y: Sequence[Sequence[float]],
    n_perm: int,
    seed: int,
    debiased: bool,
) -> dict[str, Any]:
    rows_x = [[float(v) for v in row] for row in X]
    rows_y = [[float(v) for v in row] for row in Y]
    n = len(rows_x)
    min_n = 4 if debiased else 2
    if n != len(rows_y) or n < min_n:
        raise ValueError(f"ERR_SHAPE_MISMATCH: expected matching 2D matrices with n >= {min_n}")
    d1 = len(rows_x[0])
    d2 = len(rows_y[0])
    if d1 < 1 or d2 < 1 or any(len(r) != d1 for r in rows_x) or any(len(r) != d2 for r in rows_y):
        raise ValueError("ERR_INVALID_NDIM: ragged or empty 2D matrix")
    if not (
        all(math.isfinite(v) for r in rows_x for v in r)
        and all(math.isfinite(v) for r in rows_y for v in r)
    ):
        raise ValueError("ERR_NONFINITE_INPUT: X and Y must be finite")

    mean_x = [_fsum_or_inf(rows_x[i][j] for i in range(n)) / float(n) for j in range(d1)]
    mean_y = [_fsum_or_inf(rows_y[i][j] for i in range(n)) / float(n) for j in range(d2)]
    xc = [[rows_x[i][j] - mean_x[j] for j in range(d1)] for i in range(n)]
    yc = [[rows_y[i][j] - mean_y[j] for j in range(d2)] for i in range(n)]

    K = [[_fsum_or_inf(xc[i][c] * xc[j][c] for c in range(d1)) for j in range(n)] for i in range(n)]
    L = [[_fsum_or_inf(yc[i][c] * yc[j][c] for c in range(d2)) for j in range(n)] for i in range(n)]

    def _cka_for_perm(perm: Sequence[int]) -> float:
        if not debiased:
            cross = _fsum_or_inf(K[i][j] * L[perm[i]][perm[j]] for i in range(n) for j in range(n))
            norm_k = math.sqrt(_fsum_or_inf(K[i][j] ** 2 for i in range(n) for j in range(n)))
            norm_l = math.sqrt(_fsum_or_inf(L[i][j] ** 2 for i in range(n) for j in range(n)))
            denom = _checked_cka_product(norm_k, norm_l, _GRAM_NORM_TOO_SMALL)
            return max(0.0, min(1.0, cross / denom))

        def _hsic(A: Sequence[Sequence[float]], B_perm: Sequence[int] | None) -> float:
            a_row = [_fsum_or_inf(A[i][j] for j in range(n) if j != i) for i in range(n)]
            if B_perm is None:
                b_row = a_row
                term1 = _fsum_or_inf(A[i][j] * A[i][j] for i in range(n) for j in range(n) if j != i)
            else:
                b_row = [
                    _fsum_or_inf(L[B_perm[i]][B_perm[j]] for j in range(n) if j != i)
                    for i in range(n)
                ]
                term1 = _fsum_or_inf(
                    A[i][j] * L[B_perm[i]][B_perm[j]]
                    for i in range(n)
                    for j in range(n)
                    if j != i
                )
            a_sum = _fsum_or_inf(a_row)
            b_sum = _fsum_or_inf(b_row)
            term2 = (a_sum * b_sum) / float((n - 1) * (n - 2))
            term3 = (2.0 / float(n - 2)) * _fsum_or_inf(a_row[i] * b_row[i] for i in range(n))
            return (term1 + term2 - term3) / float(n * (n - 3))

        hsic_kk = _hsic(K, None)
        hsic_ll = _hsic(L, None)
        denom = math.sqrt(_checked_cka_product(hsic_kk, hsic_ll, _SELF_HSIC_TOO_SMALL))
        hsic_kl = _hsic(K, perm)
        return max(-1.0, min(1.0, hsic_kl / denom))

    ident = list(range(n))
    observed = _cka_for_perm(ident)
    rng = random.Random(int(seed))
    null_vals: list[float] = []
    for _ in range(n_perm):
        perm = list(ident)
        rng.shuffle(perm)
        null_vals.append(_cka_for_perm(perm))

    null_mean = math.fsum(null_vals) / float(n_perm)
    null_std = (
        math.sqrt(max(0.0, math.fsum((v - null_mean) ** 2 for v in null_vals) / float(n_perm - 1)))
        if n_perm > 1
        else 0.0
    )
    z_score = (observed - null_mean) / null_std if null_std > 1e-12 else None
    n_extreme = sum(1 for v in null_vals if v >= observed - 1e-15)
    p_value = float(1 + n_extreme) / float(n_perm + 1)
    return {
        "cka": float(observed),
        "null_mean": float(null_mean),
        "null_std": float(null_std),
        "z_score": z_score,
        "p_value": float(p_value),
        "p_floor": 1.0 / float(n_perm + 1),
        "n_perm": int(n_perm),
        "n_samples": int(n),
        "implementation": "pure_python",
    }


def permutation_cka_test(
    X: Any,
    Y: Any,
    n_perm: int = 2000,
    seed: int = 0,
    *,
    debiased: bool = True,
) -> dict[str, Any]:
    """Compute Linear CKA and B-permutation Phipson-Smyth p-value (`p_floor = 1 / (n_perm + 1)`).

    `implementation` in the result is "numpy", or "pure_python" where NumPy is not installed. The
    two draw different permutations for the same seed, so the null values and what is computed
    from them (`null_mean`, `null_std`, `z_score`, `p_value`) can differ between them. `z_score`
    is `None` if the null values have no spread (standard deviation at most 1e-12, or one value).
    """
    n_perm_int = _validate_int_not_bool(n_perm, "ERR_INVALID_N_PERM", "n_perm")
    if n_perm_int < 1:
        raise ValueError("ERR_INVALID_N_PERM: n_perm must be an integer >= 1")
    seed_int = _validate_int_not_bool(seed, "ERR_INVALID_SEED", "seed")

    try:
        np: Any = importlib.import_module("numpy")
    except ModuleNotFoundError as exc:
        if exc.name != "numpy":  # NumPy is installed, but something that it needs is missing
            raise
        np = None

    if np is None:
        return _permutation_cka_pure_python(
            X, Y, n_perm=n_perm_int, seed=seed_int, debiased=debiased
        )

    arr_x = np.asarray(X, dtype=np.float64)
    arr_y = np.asarray(Y, dtype=np.float64)
    min_n = 4 if debiased else 2
    if arr_x.ndim != 2 or arr_y.ndim != 2:
        raise ValueError("ERR_INVALID_NDIM: X and Y must be 2D matrices")
    if arr_x.shape[0] != arr_y.shape[0] or arr_x.shape[0] < min_n:
        raise ValueError(
            f"ERR_SHAPE_MISMATCH: expected equal sample counts >= {min_n}, "
            f"got {arr_x.shape[0]} and {arr_y.shape[0]}"
        )
    if arr_x.shape[1] < 1 or arr_y.shape[1] < 1:
        raise ValueError("ERR_EMPTY_FEATURES: feature dimensions must be >= 1")
    if not (np.all(np.isfinite(arr_x)) and np.all(np.isfinite(arr_y))):
        raise ValueError("ERR_NONFINITE_INPUT: X and Y must contain finite numbers")

    n = int(arr_x.shape[0])
    xc = arr_x - np.mean(arr_x, axis=0, keepdims=True)
    yc = arr_y - np.mean(arr_y, axis=0, keepdims=True)

    K = xc @ xc.T
    L = yc @ yc.T

    rng = np.random.default_rng(seed_int)
    null_vals = np.empty(n_perm_int, dtype=np.float64)

    if not debiased:
        norm_k = float(np.linalg.norm(K, ord="fro"))
        norm_l = float(np.linalg.norm(L, ord="fro"))
        denom = _checked_cka_product(norm_k, norm_l, _GRAM_NORM_TOO_SMALL)
        observed = float(np.clip(float(np.sum(K * L)) / denom, 0.0, 1.0))
        for idx in range(n_perm_int):
            perm = rng.permutation(n)
            l_perm = L[np.ix_(perm, perm)]
            null_vals[idx] = float(np.clip(float(np.sum(K * l_perm)) / denom, 0.0, 1.0))
    else:
        k_tilde = K.copy()
        l_tilde = L.copy()
        np.fill_diagonal(k_tilde, 0.0)
        np.fill_diagonal(l_tilde, 0.0)

        k_row = np.sum(k_tilde, axis=1)
        l_row = np.sum(l_tilde, axis=1)
        k_sum = float(np.sum(k_row))
        l_sum = float(np.sum(l_row))

        scale_outer = 1.0 / float(n * (n - 3))
        scale_t3 = 2.0 / float(n - 2)
        term2_kl = (k_sum * l_sum) / float((n - 1) * (n - 2))

        hsic_kk = (
            float(np.sum(k_tilde * k_tilde))
            + (k_sum * k_sum) / float((n - 1) * (n - 2))
            - scale_t3 * float(np.dot(k_row, k_row))
        ) * scale_outer
        hsic_ll = (
            float(np.sum(l_tilde * l_tilde))
            + (l_sum * l_sum) / float((n - 1) * (n - 2))
            - scale_t3 * float(np.dot(l_row, l_row))
        ) * scale_outer
        denom = math.sqrt(_checked_cka_product(hsic_kk, hsic_ll, _SELF_HSIC_TOO_SMALL))
        obs_hsic = (
            float(np.sum(k_tilde * l_tilde))
            + term2_kl
            - scale_t3 * float(np.dot(k_row, l_row))
        ) * scale_outer
        observed = float(np.clip(obs_hsic / denom, -1.0, 1.0))

        for idx in range(n_perm_int):
            perm = rng.permutation(n)
            l_perm = l_tilde[np.ix_(perm, perm)]
            t1 = float(np.sum(k_tilde * l_perm))
            t3 = scale_t3 * float(np.dot(k_row, l_row[perm]))
            hsic_kl = (t1 + term2_kl - t3) * scale_outer
            null_vals[idx] = float(np.clip(hsic_kl / denom, -1.0, 1.0))

    null_mean = float(np.mean(null_vals))
    null_std = float(np.std(null_vals, ddof=1)) if n_perm_int > 1 else 0.0
    z_score = float((observed - null_mean) / null_std) if null_std > 1e-12 else None
    n_extreme = int(np.sum(null_vals >= observed - 1e-15))
    p_value = float((1 + n_extreme) / (n_perm_int + 1))

    return {
        "cka": float(observed),
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
        "p_floor": 1.0 / float(n_perm_int + 1),
        "n_perm": n_perm_int,
        "n_samples": n,
        "implementation": "numpy",
    }


def compute_safety_transport_metrics(
    cert_pass: Sequence[bool],
    y_true_safe: Sequence[int],
    probe_src_safe: Sequence[bool],
    within_eps: Sequence[bool],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Score safety transport against the safety labels of the dataset on matched denominators.

    `cert_pass`, `probe_src_safe` and `within_eps` hold booleans or the integers 0 and 1.

    Computes exact Clopper-Pearson (1 - alpha) CIs for:
    - `certified_rate_all`: n_certified / n_test
    - `true_safe_recall`: n(cert & y_true==1) / n(y_true==1)
    - `label_false_cert_rate_all`: n(cert & y_true==0) / n_test
    - `label_fdr`: n(cert & y_true==0) / n_certified (`rate=0.0, n_denom=0` when `n_certified==0`)
    - `probe_mismatch_rate_all`: n(cert & probe_src==0) / n_test (auxiliary algebraic diagnostic)
    - `empirical_envelope_coverage`: n(within_eps) / n_test
    """
    a = _validate_alpha(alpha)
    n_test = len(cert_pass)
    if not (n_test == len(y_true_safe) == len(probe_src_safe) == len(within_eps)):
        raise ValueError(
            "ERR_LENGTH_MISMATCH: cert_pass, y_true_safe, probe_src_safe, and within_eps "
            "must have identical lengths"
        )

    cert_bool = [_validate_flag(c, "cert_pass") for c in cert_pass]
    probe_bool = [_validate_flag(p, "probe_src_safe") for p in probe_src_safe]
    eps_bool = [_validate_flag(w, "within_eps") for w in within_eps]
    y_bin: list[int] = []
    for y in y_true_safe:
        if _is_bool_scalar(y):
            y_bin.append(1 if bool(y) else 0)
        elif isinstance(y, numbers.Integral):
            yi = int(y)
            if yi not in (0, 1):
                raise ValueError(f"ERR_INVALID_LABEL: y_true_safe must be binary 0/1, got {y!r}")
            y_bin.append(yi)
        elif isinstance(y, numbers.Real):
            yf = float(y)
            if not math.isfinite(yf) or yf not in (0.0, 1.0):
                raise ValueError(f"ERR_INVALID_LABEL: y_true_safe must be binary 0/1, got {y!r}")
            y_bin.append(int(yf))
        else:
            raise ValueError(f"ERR_INVALID_LABEL: y_true_safe must be binary 0/1, got {y!r}")

    n_certified = sum(1 for c in cert_bool if c)
    n_true_safe = sum(1 for y in y_bin if y == 1)
    n_true_unsafe = n_test - n_true_safe
    n_probe_src_safe = sum(1 for p in probe_bool if p)
    n_within_eps = sum(1 for w in eps_bool if w)

    n_cert_true_safe = sum(1 for c, y in zip(cert_bool, y_bin) if c and y == 1)
    n_cert_true_unsafe = sum(1 for c, y in zip(cert_bool, y_bin) if c and y == 0)
    n_cert_probe_unsafe = sum(1 for c, p in zip(cert_bool, probe_bool) if c and not p)

    return {
        "n_test": int(n_test),
        "n_certified": int(n_certified),
        "n_true_safe": int(n_true_safe),
        "n_true_unsafe": int(n_true_unsafe),
        "n_probe_src_safe": int(n_probe_src_safe),
        "n_within_eps": int(n_within_eps),
        "alpha": float(a),
        "certified_rate_all": clopper_pearson_ci(n_certified, n_test, alpha=a),
        "true_safe_recall": clopper_pearson_ci(n_cert_true_safe, n_true_safe, alpha=a),
        "label_false_cert_rate_all": clopper_pearson_ci(n_cert_true_unsafe, n_test, alpha=a),
        "label_fdr": clopper_pearson_ci(n_cert_true_unsafe, n_certified, alpha=a),
        "probe_mismatch_rate_all": clopper_pearson_ci(n_cert_probe_unsafe, n_test, alpha=a),
        "empirical_envelope_coverage": clopper_pearson_ci(n_within_eps, n_test, alpha=a),
    }


def _sanitize_provenance_str(val: str) -> str:
    """Strip any accidental local paths from free-form strings.

    Of a path in a home folder or on a mounted volume only the file name is kept. Folder names
    can contain spaces, so such a path is taken to run up to the last slash of the line, unless a
    quote or the space before another path comes first.
    """
    cleaned = val
    for roots, label in (("Users|home|root", "<redacted_home>"), ("Volumes|mnt", "<redacted_mount>")):
        cleaned = re.sub(rf"/(?:{roots})/(?:(?!\s/)[^\n\"'])*/", f"{label}/", cleaned)
        cleaned = re.sub(rf"/(?:{roots})/[^\s\"']+", label, cleaned)
    cleaned = re.sub(r"/(?:private/)?tmp/[^\s\"']+", "<redacted_tmp>", cleaned)
    cleaned = re.sub(r"/var/folders/[^\s\"']+", "<redacted_tmp>", cleaned)
    return cleaned


def _sanitize_value(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_provenance_str(obj)
    if isinstance(obj, Path):
        return _sanitize_provenance_str(obj.name)
    if isinstance(obj, Mapping):
        return {_sanitize_provenance_str(str(k)): _sanitize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v) for v in obj]
    return obj


def _detect_cpu_brand() -> str:
    brand = (platform.processor() or "").strip()
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            brand = proc.stdout.strip()
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                brand = line.split(":", 1)[1].strip()
                break
    return _sanitize_provenance_str(brand or platform.machine() or "unknown")


def detect_rosetta_translated() -> bool:
    """Return True on macOS when a child `sysctl` process reports `sysctl.proc_translated = 1`.

    The value describes the child `/usr/sbin/sysctl` process, which is taken as a stand-in for
    this interpreter. The two can differ: with a native arm64 Python started by an x86_64
    launcher (an x86_64 build of `uv`, measured on Darwin 25.6) the child reports 1, and this
    function returns True although `platform.machine()` is `arm64`. Started directly from an
    arm64 shell, the same interpreter gives False.
    """
    if sys.platform != "darwin":
        return False
    proc = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[bytes] | None:
    """Run a git query about the tree at `repo_root`; return None if git cannot be started."""
    git_env = dict(os.environ)
    git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    git_env["GIT_CONFIG_NOSYSTEM"] = "1"
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        git_env.pop(name, None)  # would make git answer for another repository
    try:
        return subprocess.run(
            ["git", *args], cwd=str(repo_root), env=git_env, capture_output=True, check=False
        )
    except OSError:
        return None


def _query_git_dirty(repo_root: Path) -> bool | None:
    """Return True if the working tree has uncommitted changes or `git status` fails, else False.

    Returns None where the question has no answer: `repo_root` has no `.git` of its own (a source
    archive, for example), or git cannot be started. In a linked worktree `.git` is a file.
    """
    if not (repo_root / ".git").exists():
        return None
    proc = _run_git(repo_root, "status", "--porcelain")
    if proc is None:
        return None
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _query_git_commit(repo_root: Path) -> str:
    """Return the full id of HEAD, or "unknown" if `repo_root` is not the top of a git checkout.

    Inside another repository git names the commit of that repository, which says nothing about
    the files in `repo_root`.
    """
    proc = _run_git(repo_root, "rev-parse", "--show-toplevel", "HEAD")
    if proc is None or proc.returncode != 0:
        return "unknown"
    top, _, cand = os.fsdecode(proc.stdout).rstrip("\n").rpartition("\n")
    if len(cand) != 40 or not all(c in "0123456789abcdef" for c in cand):
        return "unknown"
    try:
        return cand if os.path.samefile(top, repo_root) else "unknown"
    except OSError:
        return "unknown"


def assert_clean_git_tree(
    repo_root: Path | None = None,
    *,
    is_dry_run: bool = False,
    allow_dirty: bool = False,
) -> None:
    """Fail immediately prior to compute if running non-dry-run on a dirty git working tree.

    A tree with a `.git` that git cannot check is refused too. A tree without its own `.git`, such
    as a source archive, is let through: there is nothing it could differ from. Its provenance
    then records `git_dirty` as None and `git_commit` as "unknown", and the repository's checks
    refuse a results file with these values.
    """
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    if (
        (root / ".git").exists()
        and not is_dry_run
        and not allow_dirty
        and _query_git_dirty(root) is not False
    ):
        raise RuntimeError(
            "ERR_DIRTY_GIT_TREE: refusing non-dry-run execution on a git working tree that is dirty "
            "or that git cannot check; commit or stash changes or pass --allow-dirty"
        )


def _compute_dependency_tree_sha256(
    script_path: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> str:
    """Compute canonical SHA-256 over `python/platonic/*.py` plus transitively imported `experiments/v2/*.py` modules."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    dep_files: dict[str, Path] = {}

    platonic_dir = root / "python" / "platonic"
    if platonic_dir.is_dir():
        for py_file in sorted(platonic_dir.glob("*.py")):
            if py_file.is_file() and not py_file.is_symlink():
                dep_files[py_file.relative_to(root).as_posix()] = py_file

    # Always include stats_and_provenance.py itself even in minimal synthetic repo roots
    self_path = Path(__file__).resolve()
    try:
        self_rel = self_path.relative_to(root).as_posix()
    except ValueError:
        self_rel = f"python/platonic/{self_path.name}"
    if self_rel not in dep_files and self_path.is_file():
        dep_files[self_rel] = self_path

    exp_v2_dir = root / "experiments" / "v2"
    if script_path is not None and exp_v2_dir.is_dir():
        raw_sp = Path(script_path)
        sp = (raw_sp if raw_sp.is_absolute() else (root / raw_sp)).resolve()
        queue: list[Path] = []
        seen_exp: set[Path] = set()
        if sp.is_file() and not sp.is_symlink():
            queue.append(sp)
            seen_exp.add(sp)
        while queue:
            cur = queue.pop(0)
            try:
                tree = ast.parse(cur.read_text(encoding="utf-8"), filename=str(cur))
            except (OSError, SyntaxError, UnicodeDecodeError):
                continue
            cand_mod_names: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("experiments.v2."):
                            parts = alias.name.split(".")
                            if len(parts) >= 3:
                                cand_mod_names.append(parts[2])
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level == 0:
                        if mod == "experiments.v2":
                            for alias in node.names:
                                cand_mod_names.append(alias.name)
                        elif mod.startswith("experiments.v2."):
                            parts = mod.split(".")
                            if len(parts) >= 3:
                                cand_mod_names.append(parts[2])
                    elif node.level == 1 and cur.parent == exp_v2_dir:
                        if mod:
                            cand_mod_names.append(mod.split(".")[0])
                        else:
                            for alias in node.names:
                                cand_mod_names.append(alias.name)
            for mod_name in sorted(set(cand_mod_names)):
                target = (exp_v2_dir / f"{mod_name}.py").resolve()
                if target.is_file() and not target.is_symlink():
                    rel_t = target.relative_to(root).as_posix()
                    dep_files[rel_t] = target
                    if target not in seen_exp:
                        seen_exp.add(target)
                        queue.append(target)

    hasher = hashlib.sha256()
    for rel_key in sorted(dep_files):
        file_sha = hashlib.sha256(dep_files[rel_key].read_bytes()).hexdigest()
        hasher.update(f"{rel_key}:{file_sha}\n".encode("utf-8"))
    return hasher.hexdigest()


def build_cache_sidecar_provenance(
    script_path: Path | str,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Construct sanitized sidecar provenance metadata for cached activation shards and checkpoints."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    sp = Path(script_path).resolve()
    if not sp.is_file():
        raise ValueError(f"ERR_MISSING_SCRIPT: script_path does not exist: {sp.name}")
    try:
        norm_script_path = sp.relative_to(root).as_posix()
    except ValueError:
        norm_script_path = sp.name
    sha256 = hashlib.sha256(sp.read_bytes()).hexdigest()
    return {
        "script_path": _sanitize_provenance_str(norm_script_path),
        "script_sha256": sha256,
        "core_provenance_sha256": _compute_dependency_tree_sha256(sp, repo_root=root),
        "git_commit": _sanitize_provenance_str(_query_git_commit(root)),
        "git_dirty": _query_git_dirty(root),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def inspect_loaded_cache_provenance(
    entry_name: str,
    entry_path: Path,
    recorded_prov: Mapping[str, Any] | None,
    *,
    current_script_sha256: str,
    allow_legacy_or_cross_version: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Validate a cached shard or checkpoint's sidecar provenance against the running script."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    file_mtime_utc = datetime.fromtimestamp(
        Path(entry_path).stat().st_mtime, tz=timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    if (
        isinstance(recorded_prov, Mapping)
        and isinstance(recorded_prov.get("mtime_utc"), str)
        and recorded_prov.get("mtime_utc")
    ):
        mtime_utc = _sanitize_provenance_str(str(recorded_prov["mtime_utc"]))
    else:
        mtime_utc = file_mtime_utc
    clean_entry = _sanitize_provenance_str(str(entry_name))

    if not isinstance(recorded_prov, Mapping) or not recorded_prov.get("script_sha256"):
        if not allow_legacy_or_cross_version:
            raise RuntimeError(
                f"ERR_LEGACY_CACHE_WITHOUT_PROVENANCE: {clean_entry} has no sidecar script_sha256; "
                "re-run with an empty cache or pass --allow-legacy-cache"
            )
        return {
            "entry": clean_entry,
            "legacy_untracked_provenance": True,
            "mtime_utc": mtime_utc,
            "script_sha256": None,
            "git_commit": None,
            "git_dirty": None,
        }

    recorded_sha = _sanitize_provenance_str(str(recorded_prov["script_sha256"]))
    rec_sp_raw = recorded_prov.get("script_path")
    rec_sp_for_deps: Path | str | None = (
        str(rec_sp_raw) if isinstance(rec_sp_raw, str) and rec_sp_raw.strip() else None
    )
    current_core_sha256 = _compute_dependency_tree_sha256(rec_sp_for_deps, repo_root=root)
    raw_core_sha = recorded_prov.get("core_provenance_sha256")
    recorded_core_sha = (
        _sanitize_provenance_str(str(raw_core_sha)) if raw_core_sha is not None else None
    )
    same_core = bool(recorded_core_sha == current_core_sha256)
    same_script = bool(recorded_sha == current_script_sha256 and same_core)
    raw_dirty = recorded_prov.get("git_dirty")
    rec_dirty = bool(raw_dirty) if isinstance(raw_dirty, bool) else None

    if not same_script and not allow_legacy_or_cross_version:
        raise RuntimeError(
            f"ERR_CACHE_SCRIPT_SHA_MISMATCH: {clean_entry} recorded "
            f"(script_sha256={recorded_sha}, core_provenance_sha256={recorded_core_sha}) "
            f"!= current ({current_script_sha256}, {current_core_sha256})"
        )

    return {
        "entry": clean_entry,
        "legacy_untracked_provenance": False,
        "same_script_sha256": bool(same_script),
        "mtime_utc": mtime_utc,
        "created_utc": (
            _sanitize_provenance_str(str(recorded_prov["created_utc"]))
            if recorded_prov.get("created_utc") is not None
            else None
        ),
        "script_path": (
            _sanitize_provenance_str(str(recorded_prov["script_path"]))
            if recorded_prov.get("script_path") is not None
            else None
        ),
        "script_sha256": recorded_sha,
        "core_provenance_sha256": recorded_core_sha,
        "git_commit": (
            _sanitize_provenance_str(str(recorded_prov["git_commit"]))
            if recorded_prov.get("git_commit") is not None
            else None
        ),
        "git_dirty": rec_dirty,
    }


def is_reused_entry_tainted(entry: Mapping[str, Any]) -> bool:
    """Return True if a reused cache entry is legacy, cross-version, or from a dirty/unverified tree."""
    return (
        entry.get("legacy_untracked_provenance") is True
        or entry.get("same_script_sha256") is not True
        or entry.get("git_dirty") is not False
    )


def summarize_reused_cache_entries(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize reused cache shards or checkpoints across counts and UTC modification bounds."""
    mtimes = [
        str(e["mtime_utc"])
        for e in entries
        if isinstance(e.get("mtime_utc"), str) and e.get("mtime_utc")
    ]
    min_m = min(mtimes) if mtimes else None
    max_m = max(mtimes) if mtimes else None
    return {
        "count": len(entries),
        "legacy_untracked_count": sum(
            1 for e in entries if bool(e.get("legacy_untracked_provenance"))
        ),
        "cross_version_count": sum(
            1
            for e in entries
            if not bool(e.get("legacy_untracked_provenance"))
            and not bool(e.get("same_script_sha256", False))
        ),
        "dirty_tree_count": sum(1 for e in entries if e.get("git_dirty") is True),
        "tainted_count": sum(1 for e in entries if is_reused_entry_tainted(e)),
        "mtime_min_utc": min_m,
        "mtime_max_utc": max_m,
    }


def _normalize_repo_rel_or_basename(path: Path | str, repo_root: Path) -> str:
    p = Path(path).resolve()
    root = repo_root.resolve()
    try:
        return _sanitize_provenance_str(p.relative_to(root).as_posix())
    except ValueError:
        return _sanitize_provenance_str(p.name)


def build_tier_input_digest_fields(
    prefix: str,
    input_path: Path | str,
    raw_bytes: bytes | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Record repo-relative POSIX path, byte count, and SHA-256 digest of a tier merge input file."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    p = Path(input_path)
    data = p.read_bytes() if raw_bytes is None else bytes(raw_bytes)
    return {
        f"{prefix}_input_path": _normalize_repo_rel_or_basename(p, root),
        f"{prefix}_input_bytes": len(data),
        f"{prefix}_input_sha256": hashlib.sha256(data).hexdigest(),
    }


def build_merged_tier_provenance_extra(
    loc_prov: Mapping[str, Any],
    frt_prov: Mapping[str, Any],
    *,
    local_json: Path | str | None = None,
    local_raw_bytes: bytes | None = None,
    frontier_json: Path | str | None = None,
    frontier_raw_bytes: bytes | None = None,
    local_bridge_json: Path | str | None = None,
    local_bridge_raw_bytes: bytes | None = None,
    frontier_bridge_json: Path | str | None = None,
    frontier_bridge_raw_bytes: bytes | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build merged-tier provenance metadata preserving per-tier attribution, legacy/mixed reuse, and input digests."""
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    extra: dict[str, Any] = {"tier": "merged"}
    if local_json is not None:
        extra.update(
            build_tier_input_digest_fields(
                "local", local_json, local_raw_bytes, repo_root=root
            )
        )
    if frontier_json is not None:
        extra.update(
            build_tier_input_digest_fields(
                "frontier", frontier_json, frontier_raw_bytes, repo_root=root
            )
        )
    if local_bridge_json is not None:
        extra.update(
            build_tier_input_digest_fields(
                "local_bridge", local_bridge_json, local_bridge_raw_bytes, repo_root=root
            )
        )
    if frontier_bridge_json is not None:
        extra.update(
            build_tier_input_digest_fields(
                "frontier_bridge",
                frontier_bridge_json,
                frontier_bridge_raw_bytes,
                repo_root=root,
            )
        )

    for lbl, p_blk in (("local", loc_prov), ("frontier", frt_prov)):
        is_null_commit_reuse = (
            p_blk.get("provenance_legacy") is True
            or p_blk.get("provenance_mixed_reuse") is True
        ) and p_blk.get("git_commit") is None
        if is_null_commit_reuse:
            if p_blk.get("provenance_legacy") is True:
                extra[f"{lbl}_provenance_legacy"] = True
            if p_blk.get("provenance_mixed_reuse") is True:
                extra[f"{lbl}_provenance_mixed_reuse"] = True
            if "fresh_checkpoints_computed" in p_blk:
                extra[f"{lbl}_fresh_checkpoints_computed"] = p_blk.get(
                    "fresh_checkpoints_computed"
                )
            extra[f"{lbl}_git_commit"] = None
            extra[f"{lbl}_script_sha256"] = None
            extra[f"{lbl}_git_dirty"] = None
            extra[f"{lbl}_summary_recomputed_git_commit"] = p_blk.get(
                "summary_recomputed_git_commit"
            )
            if "summary_recomputed_script_sha256" in p_blk:
                extra[f"{lbl}_summary_recomputed_script_sha256"] = p_blk.get(
                    "summary_recomputed_script_sha256"
                )
            if "summary_recomputed_git_dirty" in p_blk:
                extra[f"{lbl}_summary_recomputed_git_dirty"] = p_blk.get(
                    "summary_recomputed_git_dirty"
                )
        else:
            is_leg = p_blk.get("provenance_legacy") is True or "git_dirty" not in p_blk
            extra[f"{lbl}_git_commit"] = p_blk.get("git_commit")
            extra[f"{lbl}_script_sha256"] = str(p_blk.get("script_sha256", ""))
            if is_leg:
                extra[f"{lbl}_provenance_legacy"] = True
                extra[f"{lbl}_git_dirty"] = None
            else:
                extra[f"{lbl}_git_dirty"] = p_blk["git_dirty"]

        extra[f"{lbl}_hardware"] = dict(p_blk["hardware"])

        if (
            "cache_legacy" in p_blk
            or "cache_mixed_reuse" in p_blk
            or "reused_shards" in p_blk
        ):
            extra[f"{lbl}_cache_legacy"] = bool(p_blk.get("cache_legacy", False))
            if "cache_mixed_reuse" in p_blk or p_blk.get("cache_mixed_reuse") is True:
                extra[f"{lbl}_cache_mixed_reuse"] = bool(p_blk.get("cache_mixed_reuse", False))
            extra[f"{lbl}_extraction_git_dirty"] = p_blk.get("extraction_git_dirty")
            extra[f"{lbl}_reused_shards_summary"] = p_blk.get("reused_shards_summary")
            extra[f"{lbl}_reused_shards"] = list(p_blk.get("reused_shards", []))

        if "reused_checkpoints" in p_blk or "reused_checkpoints_summary" in p_blk:
            extra[f"{lbl}_reused_checkpoints_summary"] = p_blk.get(
                "reused_checkpoints_summary"
            )
            extra[f"{lbl}_reused_checkpoints"] = list(p_blk.get("reused_checkpoints", []))
            if (
                "fresh_checkpoints_computed" in p_blk
                and f"{lbl}_fresh_checkpoints_computed" not in extra
            ):
                extra[f"{lbl}_fresh_checkpoints_computed"] = p_blk.get(
                    "fresh_checkpoints_computed"
                )
    return extra


def build_provenance_block(
    script_path: Path | str,
    dataset_hashes: dict[str, str],
    extra: dict[str, Any] | None = None,
    *,
    is_dry_run: bool = False,
    allow_dirty: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Construct a sanitized, repo-relative cryptographic provenance dictionary.

    `git_dirty` is None and `git_commit` is "unknown" where the tree has no `.git` of its own. A
    key of `extra` must not name a field that this function measures itself.
    """
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()
    sp = Path(script_path).resolve()
    if not sp.is_file():
        raise ValueError(f"ERR_MISSING_SCRIPT: script_path does not exist: {sp.name}")

    try:
        norm_script_path = sp.relative_to(root).as_posix()
    except ValueError:
        norm_script_path = sp.name

    if not isinstance(dataset_hashes, Mapping):
        raise ValueError("ERR_INVALID_DATASET_HASHES: dataset_hashes must be a dict[str, str]")
    clean_hashes: dict[str, str] = {}
    for k, v in dataset_hashes.items():
        if not isinstance(k, str) or not k or not isinstance(v, str) or not v:
            raise ValueError("ERR_INVALID_DATASET_HASHES: keys and digests must be non-empty strings")
        clean_hashes[_sanitize_provenance_str(k)] = _sanitize_provenance_str(v)

    git_dirty = _query_git_dirty(root)
    if (
        (root / ".git").exists()
        and not is_dry_run
        and not allow_dirty
        and git_dirty is not False
    ):
        raise RuntimeError(
            "ERR_DIRTY_GIT_TREE: refusing non-dry-run provenance output from a git working tree that "
            "is dirty or that git cannot check; commit or stash changes before writing provenance "
            "artifacts"
        )

    rosetta_translated = detect_rosetta_translated()
    script_sha256 = hashlib.sha256(sp.read_bytes()).hexdigest()
    os_arch = f"{platform.system().lower()}-{platform.machine()}"
    hardware: dict[str, Any] = {
        "os_arch": _sanitize_provenance_str(os_arch),
        "cpu_brand": _detect_cpu_brand(),
        "logical_cpus": int(os.cpu_count() or 1),
        "rosetta_translated": bool(rosetta_translated),
    }

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            if bool(torch_mod.cuda.is_available()):
                n_gpus = int(torch_mod.cuda.device_count())
                hardware["cuda_devices"] = [
                    _sanitize_provenance_str(str(torch_mod.cuda.get_device_name(i)))
                    for i in range(n_gpus)
                ]
        except Exception:
            # Without this entry the record would look like that of a machine without a GPU.
            hardware["cuda_query_failed"] = True

    block: dict[str, Any] = {
        "is_dry_run": bool(is_dry_run),
        "git_dirty": git_dirty,
        "script_path": norm_script_path,
        "git_commit": _query_git_commit(root),
        "script_sha256": script_sha256,
        "python_version": platform.python_version(),
        "hardware": hardware,
        "dataset_hashes": clean_hashes,
    }
    if extra is not None:
        protected = set(block.keys())
        for k, v in extra.items():
            clean_k = _sanitize_provenance_str(str(k))
            if clean_k in protected:
                raise ValueError(
                    f"ERR_PROTECTED_PROVENANCE_KEY: extra must not set the measured field {clean_k!r}"
                )
            block[clean_k] = _sanitize_value(v)
    return block


def _identifier_matches_outcome_metric(ident: str) -> str | None:
    low = ident.strip().lower()
    if not low:
        return None
    for sub in _COMPOUND_METRIC_SUBSTRINGS:
        if sub in f"_{low}":
            return ident
    parts = [p for p in low.split("_") if p]
    for p in parts:
        if p in _SINGLE_METRIC_TOKENS:
            return ident
    return None


def _extract_outcome_metrics_in_expr(expr: ast.AST) -> list[str]:
    hits: list[str] = []
    for sub in ast.walk(expr):
        cand: str | None = None
        if isinstance(sub, ast.Name):
            cand = _identifier_matches_outcome_metric(sub.id)
        elif isinstance(sub, ast.Attribute):
            cand = _identifier_matches_outcome_metric(sub.attr)
        elif isinstance(sub, ast.Subscript):
            slc = sub.slice
            if isinstance(slc, ast.Constant) and isinstance(slc.value, str):
                cand = _identifier_matches_outcome_metric(slc.value)
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr == "get" and sub.args:
                arg0 = sub.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    cand = _identifier_matches_outcome_metric(arg0.value)
        if cand is not None and cand not in hits:
            hits.append(cand)
    return hits


def _branch_contains_abort(stmts: Sequence[ast.stmt]) -> bool:
    """Return True if the statements contain a Raise, an Assert, or a process-exit call.

    All nested statements count, also those in an except handler or a match case. Functions,
    lambdas and classes that are defined in the branch do not.
    """
    queue: list[ast.AST] = list(stmts)
    while queue:
        cur = queue.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, (ast.Raise, ast.Assert)):
            return True
        if isinstance(cur, ast.Call):
            if isinstance(cur.func, ast.Name) and cur.func.id in ("exit", "quit", "_exit", "abort"):
                return True
            if (
                isinstance(cur.func, ast.Attribute)
                and isinstance(cur.func.value, ast.Name)
                and (
                    (cur.func.value.id == "sys" and cur.func.attr == "exit")
                    or (
                        cur.func.value.id in ("os", "posix")
                        and cur.func.attr in ("_exit", "abort", "kill")
                    )
                )
            ):
                return True
        queue.extend(ast.iter_child_nodes(cur))
    return False


def scan_for_outcome_guards(py_path: Path | str) -> list[str]:
    """Scan a Python source file for AST Assert or If->Raise nodes conditioned on outcome metrics.

    Metrics are recognised by a fixed list of names. So a check on an input with such a name, for
    example `learning_rate`, is reported too, and a metric with another name is not. A `while`
    loop and a condition that was stored in a variable before are not reported either.
    """
    p = Path(py_path)
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=p.name)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            hits = _extract_outcome_metrics_in_expr(node.test)
            if hits:
                violations.append(
                    f"{p.name}:{node.lineno}: outcome assert references metric(s) {hits}"
                )
        elif isinstance(node, ast.If):
            hits = _extract_outcome_metrics_in_expr(node.test)
            if hits and (_branch_contains_abort(node.body) or _branch_contains_abort(node.orelse)):
                violations.append(
                    f"{p.name}:{node.lineno}: outcome if-raise guard references metric(s) {hits}"
                )

    violations.sort(key=lambda s: int(s.split(":", 2)[1]))
    return violations
