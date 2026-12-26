"""Unit and statistical calibration tests for `platonic.alignment` and `platonic.null_calibration`."""

from __future__ import annotations

import functools
import sys

sys.dont_write_bytecode = True

import numpy as np
import pytest
from scipy import linalg as sla
from scipy.spatial.distance import pdist

from platonic.alignment import (
    center_logits,
    fit_stiefel_procrustes,
    gromov_wasserstein_breakdown,
    gromov_wasserstein_discrepancy,
    linear_cka,
    make_stiefel_metric,
    spectral_eigengap_diagnostic,
)
from platonic.null_calibration import permutation_null_test


def _random_stiefel(rng: np.random.Generator, d: int, k: int) -> np.ndarray:
    mat = rng.standard_normal((d, k))
    q, _ = sla.qr(mat, mode="economic")
    return q[:, :k]


def test_stiefel_procrustes_unequal_dims_exact_recovery() -> None:
    rng = np.random.default_rng(42)
    n_samples, k, d1, d2 = 120, 6, 24, 40

    # Anisotropic latent manifold to verify no degenerate singular-axis mixing
    scales = np.array([9.0, 5.5, 3.2, 1.8, 1.1, 0.6], dtype=np.float64)
    Z = rng.standard_normal((n_samples, k)) * scales[None, :]
    A1 = _random_stiefel(rng, d1, k)
    A2 = _random_stiefel(rng, d2, k)
    b1 = rng.normal(0.0, 3.0, size=(1, d1))
    b2 = rng.normal(0.0, 3.0, size=(1, d2))

    X1 = Z @ A1.T + b1
    X2 = Z @ A2.T + b2

    res = fit_stiefel_procrustes(X1, X2, k)
    assert res.P.shape == (d1, k)
    assert res.Q.shape == (d2, k)
    assert res.stiefel_defect_P < 1e-13
    assert res.stiefel_defect_Q < 1e-13
    assert res.procrustes_similarity == pytest.approx(1.0, abs=1e-12)
    assert res.mean_canonical_corr == pytest.approx(1.0, abs=1e-11)
    assert res.residual_frobenius < 1e-10

    # Out-of-sample transport parity on fresh latent points
    Z_test = rng.standard_normal((16, k)) * scales[None, :]
    X1_test = Z_test @ A1.T + b1
    X2_test = Z_test @ A2.T + b2
    u1 = res.project_source(X1_test)
    u2 = res.project_target(X2_test)
    assert np.max(np.abs(u1 - u2)) < 1e-10


def test_debiased_cka_invariance_and_high_dim_unbiasedness() -> None:
    rng = np.random.default_rng(7)
    n_samples, k, d1, d2 = 80, 5, 18, 35
    Z = rng.standard_normal((n_samples, k))
    X1 = 2.5 * (Z @ _random_stiefel(rng, d1, k).T) + 1.7
    X2 = 0.4 * (Z @ _random_stiefel(rng, d2, k).T) - 3.1

    assert linear_cka(X1, X2, debiased=True) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(X1, X2, debiased=False) == pytest.approx(1.0, abs=1e-12)

    # High-dimensional independent Gaussian noise: biased CKA inflates, debiased stays ~0
    N1 = rng.standard_normal((48, 96))
    N2 = rng.standard_normal((48, 128))
    biased_val = linear_cka(N1, N2, debiased=False)
    debiased_val = linear_cka(N1, N2, debiased=True)
    assert biased_val > 0.35
    assert abs(debiased_val) < 0.08


def test_gromov_wasserstein_discrepancy_isometry_and_modes() -> None:
    rng = np.random.default_rng(19)
    Z = rng.standard_normal((70, 6))
    X1 = 3.0 * (Z @ _random_stiefel(rng, 20, 6).T) + rng.normal(size=(1, 20))
    X2 = 0.7 * (Z @ _random_stiefel(rng, 36, 6).T) + rng.normal(size=(1, 36))

    parts = gromov_wasserstein_breakdown(X1, X2)
    assert parts["euclidean_gw"] < 1e-12
    assert parts["cosine_gw"] < 1e-12
    assert gromov_wasserstein_discrepancy(X1, X2, mode="both") < 1e-12
    assert gromov_wasserstein_discrepancy(X1, X2, mode="euclidean") < 1e-12
    assert gromov_wasserstein_discrepancy(X1, X2, mode="cosine") < 1e-12

    noise_gw = gromov_wasserstein_discrepancy(
        rng.standard_normal((70, 20)),
        rng.standard_normal((70, 36)),
    )
    assert 0.10 < noise_gw <= 1.0

    # Rows are paired: the same points in another order are at a positive distance.
    assert gromov_wasserstein_discrepancy(Z, Z[rng.permutation(70)]) > 0.1


def test_relational_distance_mode_computes_only_the_part_it_names() -> None:
    # The last row is the mean row, so its cosine distances do not exist.
    M1 = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0], [0.0, 0.0]])
    M2 = np.random.default_rng(0).standard_normal((5, 3))
    d1, d2 = pdist(M1), pdist(M2)
    expected = np.linalg.norm(d1 / np.linalg.norm(d1) - d2 / np.linalg.norm(d2)) / np.sqrt(2.0)
    assert gromov_wasserstein_discrepancy(M1, M2, mode="euclidean") == pytest.approx(expected, abs=1e-12)
    for mode in ("cosine", "both"):
        with pytest.raises(ValueError, match="ERR_ZERO_NORM_ROW"):
            gromov_wasserstein_discrepancy(M1, M2, mode=mode)

    N1, N2 = np.random.default_rng(1).standard_normal((2, 12, 4))
    parts = gromov_wasserstein_breakdown(N1, N2)
    assert gromov_wasserstein_discrepancy(N1, N2, mode="euclidean") == parts["euclidean_gw"]
    assert gromov_wasserstein_discrepancy(N1, N2, mode="cosine") == parts["cosine_gw"]
    assert gromov_wasserstein_discrepancy(N1, N2) == parts["combined_gw"]


def test_spectral_eigengap_davis_kahan_across_ranks_and_noise() -> None:
    rng = np.random.default_rng(101)
    n_samples, k_true, d1, d2 = 120, 6, 24, 40
    spectrum = np.array([4.0, 3.4, 2.9, 2.5, 2.1, 1.8], dtype=np.float64)
    Z = rng.standard_normal((n_samples, k_true)) * spectrum[None, :]
    A1 = _random_stiefel(rng, d1, k_true)
    A2 = _random_stiefel(rng, d2, k_true)

    ratios_by_noise: list[float] = []
    for sigma in [0.02, 0.10, 0.25, 0.60]:
        X1 = Z @ A1.T + sigma * rng.standard_normal((n_samples, d1))
        X2 = Z @ A2.T + sigma * rng.standard_normal((n_samples, d2))
        for rank_k in [2, 4, 6, 8]:
            diag = spectral_eigengap_diagnostic(X1, X2, rank_k)
            assert diag.bound_satisfied
            assert diag.subspace_sin_theta_frob <= diag.davis_kahan_upper_bound + 1e-12
        diag_true = spectral_eigengap_diagnostic(X1, X2, k_true)
        ratios_by_noise.append(diag_true.balestriero_lecun_ratio)

    # Balestriero-LeCun ratio (mismatch / gamma_k) grows strictly with view noise
    assert ratios_by_noise[0] < ratios_by_noise[1] < ratios_by_noise[2] < ratios_by_noise[3]

    # Overshooting true rank k_true=6 into noise tail collapses gamma_k and inflates ratio
    X1_low = Z @ A1.T + 0.05 * rng.standard_normal((n_samples, d1))
    X2_low = Z @ A2.T + 0.05 * rng.standard_normal((n_samples, d2))
    at_signal = spectral_eigengap_diagnostic(X1_low, X2_low, k_true)
    in_noise_tail = spectral_eigengap_diagnostic(X1_low, X2_low, k_true + 2)
    assert at_signal.eigengap_k > 10.0 * in_noise_tail.eigengap_k
    assert in_noise_tail.balestriero_lecun_ratio > 10.0 * at_signal.balestriero_lecun_ratio


def test_davis_kahan_bound_is_not_reported_as_violated_without_a_mismatch() -> None:
    """Identical data and rotated copies have equal Gram matrices, so the bound must hold."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((34, 8))
        for other in (X, X @ _random_stiefel(rng, 8, 8)):
            diag = spectral_eigengap_diagnostic(X, other, 4)
            assert diag.subspace_sin_theta_frob < 1e-12
            assert diag.bound_satisfied

        # k = 5 is larger than the rank 3: there is no gap, and the theorem gives no bound.
        X_low = rng.standard_normal((34, 3))
        diag = spectral_eigengap_diagnostic(X_low, X_low @ _random_stiefel(rng, 3, 3), 5)
        assert diag.eigengap_k < 1e-12
        assert diag.bound_satisfied

    # With one column each, the angle between the two eigenvectors is known from the correlation.
    x, y = np.random.default_rng(5).standard_normal((2, 30, 1))
    r = np.corrcoef(x[:, 0], y[:, 0])[0, 1]
    sine = spectral_eigengap_diagnostic(x, y, 1).subspace_sin_theta_frob
    assert sine == pytest.approx(np.sqrt(1.0 - r * r), abs=1e-12)


def test_permutation_null_noise_vs_rotated_manifold() -> None:
    rng = np.random.default_rng(2026)
    n_samples, k, d1, d2 = 120, 6, 24, 40

    # 1. Independent Gaussian noise -> p > 0.05
    G1 = rng.standard_normal((n_samples, d1))
    G2 = rng.standard_normal((n_samples, d2))

    null_cka_noise = permutation_null_test(linear_cka, G1, G2, n_perm=250, seed=0, k=k)
    null_stiefel_noise = permutation_null_test(
        make_stiefel_metric(k), G1, G2, n_perm=250, seed=0
    )
    null_gw_noise = permutation_null_test(
        gromov_wasserstein_discrepancy, G1, G2, n_perm=250, seed=0, k=k
    )
    assert null_cka_noise.p_value > 0.05
    assert null_stiefel_noise.p_value > 0.05
    assert null_gw_noise.p_value > 0.05

    # 2. Rotated noisy latent manifold across d1=24 != d2=40 -> no permutation reaches the observed
    # value, and p is the smallest value that 250 permutations can give
    Z = rng.standard_normal((n_samples, k))
    M1 = Z @ _random_stiefel(rng, d1, k).T + 0.15 * rng.standard_normal((n_samples, d1))
    M2 = Z @ _random_stiefel(rng, d2, k).T + 0.15 * rng.standard_normal((n_samples, d2))

    null_cka_sig = permutation_null_test(linear_cka, M1, M2, n_perm=250, seed=0, k=k)
    null_stiefel_sig = permutation_null_test(
        make_stiefel_metric(k), M1, M2, n_perm=250, seed=0
    )
    null_gw_sig = permutation_null_test(
        gromov_wasserstein_discrepancy, M1, M2, n_perm=250, seed=0, k=k
    )
    assert null_cka_sig.p_value == pytest.approx(1 / 251)
    assert null_cka_sig.z_score > 8.0
    assert null_stiefel_sig.p_value == pytest.approx(1 / 251)
    assert null_stiefel_sig.z_score > 8.0
    assert null_gw_sig.p_value == pytest.approx(1 / 251)
    assert null_gw_sig.z_score < -5.0


def test_centered_logit_shift_invariance() -> None:
    """Verify exact invariance to sample-varying logit shifts `z(x) + c(x) * 1_V`."""
    rng = np.random.default_rng(314)
    n_samples, d_lat, vocab = 90, 6, 32

    H = rng.standard_normal((n_samples, d_lat))
    # Orthonormal readout columns inside 1_V^perp (zero column mean AND W^T W = I)
    W_raw = rng.standard_normal((vocab, d_lat))
    W_raw = W_raw - np.mean(W_raw, axis=0, keepdims=True)
    W1, _ = sla.qr(W_raw, mode="economic")

    # Second basis inside 1_V^perp (different ambient V2 = 44 != V1 = 32!)
    vocab2 = 44
    W2_raw = rng.standard_normal((vocab2, d_lat))
    W2_raw = W2_raw - np.mean(W2_raw, axis=0, keepdims=True)
    W2, _ = sla.qr(W2_raw, mode="economic")

    b1 = rng.normal(0.0, 2.0, size=(1, vocab))
    b2 = rng.normal(0.0, 2.0, size=(1, vocab2))
    c_shift_1 = rng.normal(0.0, 25.0, size=(n_samples, 1))
    c_shift_2 = rng.normal(0.0, 30.0, size=(n_samples, 1))
    ones_v1 = np.ones((1, vocab), dtype=np.float64)
    ones_v2 = np.ones((1, vocab2), dtype=np.float64)

    logits_1 = H @ W1.T + b1
    logits_1_shifted = logits_1 + c_shift_1 @ ones_v1
    logits_2_shifted = H @ W2.T + b2 + c_shift_2 @ ones_v2

    # Uncentered alignment collapses under large input-dependent c(x) * 1_V shifts
    uncentered_cka = linear_cka(logits_1_shifted, logits_2_shifted, debiased=True)
    assert uncentered_cka < 0.15

    # Vocabulary centering `I_V - (1/V) 1_V 1_V^T` eliminates c(x) * 1_V identically
    c1 = center_logits(logits_1)
    c1_shifted = center_logits(logits_1_shifted)
    c2_rot = center_logits(logits_2_shifted)

    assert np.max(np.abs(c1 - c1_shifted)) < 1e-12
    assert linear_cka(c1, c1_shifted, debiased=True) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(c1_shifted, c2_rot, debiased=True) == pytest.approx(1.0, abs=1e-12)
    stiefel = fit_stiefel_procrustes(c1_shifted, c2_rot, d_lat)
    assert stiefel.procrustes_similarity == pytest.approx(1.0, abs=1e-11)


def test_sample_starvation_and_input_validation_guards() -> None:
    rng = np.random.default_rng(99)

    # Explicit k starvation: N = 29 < 5 * 6 = 30
    X_small_1 = rng.standard_normal((29, 24))
    X_small_2 = rng.standard_normal((29, 40))
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVED"):
        permutation_null_test(linear_cka, X_small_1, X_small_2, n_perm=50, seed=0, k=6)

    # Boundary N = 30 == 5 * 6 passes
    ok = permutation_null_test(
        linear_cka,
        rng.standard_normal((30, 24)),
        rng.standard_normal((30, 40)),
        n_perm=25,
        seed=0,
        k=6,
    )
    assert ok["effective_k"] == 6

    # Implicit k = min(d1, d2) starvation: N = 19 < 5 * 4 = 20
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVED"):
        permutation_null_test(
            linear_cka,
            rng.standard_normal((19, 4)),
            rng.standard_normal((19, 8)),
            n_perm=20,
        )

    # functools.partial k extraction
    part_fn = functools.partial(lambda a, b, *, k: fit_stiefel_procrustes(a, b, k).procrustes_similarity, k=7)
    with pytest.raises(ValueError, match="ERR_SAMPLE_STARVED"):
        permutation_null_test(
            part_fn,
            rng.standard_normal((34, 10)),
            rng.standard_normal((34, 12)),
            n_perm=10,
        )

    # Targeted validation error guards
    with pytest.raises(ValueError, match="ERR_INVALID_NDIM"):
        linear_cka(np.ones(10), np.ones(10))
    with pytest.raises(ValueError, match="ERR_SHAPE_MISMATCH"):
        linear_cka(rng.standard_normal((10, 3)), rng.standard_normal((11, 3)))
    with pytest.raises(ValueError, match="ERR_TOO_FEW_SAMPLES"):
        linear_cka(rng.standard_normal((3, 3)), rng.standard_normal((3, 3)), debiased=True)
    with pytest.raises(ValueError, match="ERR_NONFINITE_INPUT"):
        linear_cka(np.array([[1.0, np.nan], [0.0, 1.0], [1.0, 2.0], [2.0, 1.0]]), np.ones((4, 2)))
    with pytest.raises(ValueError, match="ERR_DEGENERATE_GRAM"):
        linear_cka(np.ones((6, 3)), rng.standard_normal((6, 3)), debiased=True)
    with pytest.raises(ValueError, match="ERR_INVALID_LOGITS"):
        center_logits(np.ones((5, 1)))
    with pytest.raises(ValueError, match="ERR_INVALID_RANK"):
        fit_stiefel_procrustes(rng.standard_normal((10, 4)), rng.standard_normal((10, 6)), 5)
    with pytest.raises(ValueError, match="ERR_INVALID_MODE"):
        gromov_wasserstein_discrepancy(rng.standard_normal((8, 3)), rng.standard_normal((8, 4)), mode="l1")
    with pytest.raises(ValueError, match="ERR_INVALID_RANK"):
        spectral_eigengap_diagnostic(rng.standard_normal((8, 4)), rng.standard_normal((8, 5)), 8)
    with pytest.raises(ValueError, match="ERR_INVALID_N_PERM"):
        permutation_null_test(linear_cka, rng.standard_normal((20, 3)), rng.standard_normal((20, 3)), n_perm=0)


def test_stiefel_fit_refuses_constant_or_tiny_input_and_wrong_column_counts() -> None:
    X = np.random.default_rng(1).standard_normal((20, 5))
    # 0.1 and 1e12 / 7 are not exact in binary, so the centered matrix is rounding noise and not zero.
    constant = [np.full((20, 5), value) for value in (1.0, 0.1, 1e12 / 7)]
    for bad in (*constant, X * 1e-7, X * 1e-9):
        for pair in ((bad, X), (X, bad), (bad, bad)):
            with pytest.raises(ValueError, match="ERR_DEGENERATE_INPUT"):
                fit_stiefel_procrustes(*pair, 3)
    res = fit_stiefel_procrustes(X * 1e-3, X * 1e-3, 3)
    assert res.procrustes_similarity == pytest.approx(1.0, abs=1e-12)
    assert res.mean_canonical_corr == pytest.approx(1.0, abs=1e-6)
    assert res.project_source(X[0]).shape == (3,)
    for project in (res.project_source, res.project_target):
        for wrong in (np.ones((40, 1)), np.ones((40, 4)), np.ones(1)):
            with pytest.raises(ValueError, match="ERR_SHAPE_MISMATCH"):
                project(wrong)


def test_linear_cka_refuses_scales_that_overflow_or_vanish() -> None:
    x = np.random.default_rng(0).standard_normal((20, 3))
    assert linear_cka(x * 1e38, x * 1e38) == pytest.approx(1.0, abs=1e-12)
    with np.errstate(all="ignore"):
        for scale, debiased in ((1e39, True), (1e77, True), (1e160, True), (1e77, False), (1e160, False)):
            with pytest.raises(ValueError, match="ERR_NONFINITE_METRIC"):
                linear_cka(x * scale, x * scale, debiased=debiased)
    for debiased in (True, False):
        with pytest.raises(ValueError, match="ERR_DEGENERATE_GRAM.*multiply it by a constant"):
            linear_cka(x * 1e-9, x, debiased=debiased)


def test_permutation_null_refuses_nonfinite_metric_values() -> None:
    """NaN is never counted as extreme, so it would give the smallest possible p-value."""
    x = np.random.default_rng(0).standard_normal((20, 1))

    def pearson(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a[:, 0], b[:, 0])[0, 1])

    with np.errstate(all="ignore"), pytest.raises(ValueError, match="ERR_NONFINITE_METRIC"):
        permutation_null_test(pearson, x, np.ones((20, 1)), n_perm=9)

    for bad in (float("nan"), float("inf"), float("-inf")):
        for observed, permuted in ((bad, 0.5), (0.5, bad)):
            values = iter([observed] + [permuted] * 9)
            with pytest.raises(ValueError, match="ERR_NONFINITE_METRIC"):
                permutation_null_test(lambda a, b: next(values), x, x, n_perm=9)


def test_permutation_null_counts_ties_and_reports_no_z_score_without_spread() -> None:
    # Two groups of three equal rows: 72 of the 720 permutations of the rows only move rows inside
    # the groups or exchange the groups. They give the observed value, all others a larger one.
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((2, 4))
    X = np.array([a, a, a, b, b, b])
    c, d = 3 * rng.standard_normal((2, 3))
    Y = np.array([c, c, c, d, d, d]) + 0.3 * rng.standard_normal((6, 3))
    tied = permutation_null_test(gromov_wasserstein_discrepancy, X, Y, n_perm=999, seed=0, k=1)
    assert 0.08 < tied.p_value < 0.13
    # The same holds for the alignment metric: 72 of the 720 orders of the rows give the same value.
    tied = permutation_null_test(make_stiefel_metric(1), X, Y, n_perm=999, seed=0)
    assert 0.08 < tied.p_value < 0.13
    assert make_stiefel_metric(1).tie_tolerance == 1e-12  # type: ignore[attr-defined]

    # The metric says how far apart equal values can be; without that attribute it is 1e-15.
    def nearly_constant(u: np.ndarray, v: np.ndarray) -> float:
        return 0.5 if np.array_equal(u, v) else 0.5 - 1e-9

    x = rng.standard_normal((20, 3))
    assert permutation_null_test(nearly_constant, x, x, n_perm=19).p_value == pytest.approx(1 / 20)
    nearly_constant.tie_tolerance = 1e-7  # type: ignore[attr-defined]
    assert permutation_null_test(nearly_constant, x, x, n_perm=19).p_value == 1.0
    for bad in (-1.0, float("nan"), float("inf")):
        nearly_constant.tie_tolerance = bad  # type: ignore[attr-defined]
        with pytest.raises(ValueError, match="ERR_INVALID_TIE_TOLERANCE"):
            permutation_null_test(nearly_constant, x, x, n_perm=19)

    # No spread, no z-score: a constant metric, and a single permutation.
    constant = permutation_null_test(lambda u, v: 0.5, x, x, n_perm=19)
    assert constant.p_value == 1.0
    single = permutation_null_test(linear_cka, x, x, n_perm=1)
    assert single.p_value == 0.5
    for res in (constant, single):
        assert res.z_score is None and res["z_score"] is None

    # A metric without the attribute `higher_is_better` counts as higher-is-better. So the direction
    # must be given for a wrapped distance, here between identical data.
    def wrapped(u: np.ndarray, v: np.ndarray) -> float:
        return gromov_wasserstein_discrepancy(u, v)

    assert permutation_null_test(wrapped, x, x, n_perm=19).p_value == 1.0
    given = permutation_null_test(wrapped, x, x, n_perm=19, higher_is_better=False)
    assert given.p_value == pytest.approx(1 / 20)


def test_synthetic_bridge_fixture_lift_parity(tmp_path) -> None:
    """Verify `fit_stiefel_procrustes` -> `rational_cert.load_and_lift_fixture` on synthetic data."""
    import json
    from platonic import rational_cert as rc

    rng = np.random.default_rng(20261116)
    n_samples, k, d1, d2 = 96, 6, 24, 40
    Z = rng.standard_normal((n_samples, k))
    A1 = _random_stiefel(rng, d1, k)
    A2 = _random_stiefel(rng, d2, k)
    X1 = Z @ A1.T
    X2 = Z @ A2.T
    procrustes = fit_stiefel_procrustes(X1, X2, k)

    u_clean = np.array([0.8, 0.4, -0.2, 0.3, 0.1, -0.1], dtype=np.float64)
    u_unsafe = np.array([-0.9, -0.4, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z1 = (procrustes.P @ u_clean).tolist()
    z2 = (procrustes.Q @ (u_clean + np.array([0.01, -0.01, 0.0, 0.0, 0.0, 0.0]))).tolist()
    z2_unsafe = (procrustes.Q @ u_unsafe).tolist()
    h = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0]

    bridge_path = tmp_path / "synthetic_bridge.json"
    bridge_path.write_text(
        json.dumps(
            {
                "P": procrustes.P.tolist(),
                "Q": procrustes.Q.tolist(),
                "z1": z1,
                "z2": z2,
                "z2_unsafe": z2_unsafe,
                "h": h,
                "tau": "0.25",
            }
        ),
        encoding="utf-8",
    )

    lifted = rc.load_and_lift_fixture(bridge_path)
    assert lifted["cauchy_schwarz_cert"] is True
    assert lifted["router_clean_cert"] is True
    assert lifted["router_stego_cert"] is False
    z2_unsafe_int = rc.scale_vector(z2_unsafe, scale=lifted["scale"])
    assert rc.target_halfspace_value(lifted["Q_int"], z2_unsafe_int, lifted["h_int"]) < lifted["tau_int"]
