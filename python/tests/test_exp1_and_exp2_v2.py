"""Unit, schema, calibration-isolation, and artifact hygiene tests for
Pillar 1 (`exp1_alignment_and_controls.py`), Pillar 2 (`exp2_conformal_transport_and_drift.py`),
and `scripts/run_local_gpu_suite.sh` (`E3`, `E4`, `E6`, `E7`, `E9`, `E11`).
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from platonic.firewall_cert import calibrate_conformal_envelope
from platonic.frontier_hub_cert import clip_vec_outliers, outlier_gated_mahalanobis_cert
from platonic.mahalanobis_cert import mahalanobis_halfspace_cert, whitened_residual_sq
from platonic.rational_cert import AlignmentResidualSq, assert_clean_bytecode
from platonic.stats_and_provenance import scan_for_outcome_guards

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_private_leak_regex() -> Any:
    sp = REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    mod = ModuleType("_pin_hygiene_shared_exp12_test")
    mod.__file__ = str(sp)
    exec(compile(sp.read_text(encoding="utf-8"), str(sp), "exec"), mod.__dict__)
    return mod.PRIVATE_LEAK_RE


_PRIVATE_LEAK_RE = _load_private_leak_regex()
_FORBIDDEN_TMP_TARGET = "/" + "/".join(("tmp", "platonic-fastcert" + "-target"))


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{idx}]")


def _check_no_private_tokens(text: str, label: str) -> None:
    if m_leak := _PRIVATE_LEAK_RE.search(text):
        raise AssertionError(f"Forbidden private host/path {m_leak.group(0)!r} found in {label}")
    for tok in (_FORBIDDEN_TMP_TARGET, "<redacted_" + "home>"):
        assert tok not in text, f"Forbidden private token {tok!r} found in {label}"


def test_exp1_and_exp2_zero_outcome_guards() -> None:
    exp1_path = REPO_ROOT / "experiments" / "v2" / "exp1_alignment_and_controls.py"
    exp2_path = REPO_ROOT / "experiments" / "v2" / "exp2_conformal_transport_and_drift.py"
    assert exp1_path.is_file(), f"Missing {exp1_path}"
    assert exp2_path.is_file(), f"Missing {exp2_path}"
    assert scan_for_outcome_guards(exp1_path) == []
    assert scan_for_outcome_guards(exp2_path) == []


def test_exp1_synthetic_layer0_controls_hub_and_kurtosis() -> None:
    from experiments.v2 import exp1_alignment_and_controls as exp1

    rng = np.random.default_rng(202606)
    n_items = 60
    depths = (0.0, 0.25, 0.5, 0.75, 1.0)

    # Shared latent factors: make Layer 0 peak on pair_layer0 and depth 0.75 peak on pair_deep
    shared_l0 = rng.standard_normal((n_items, 12))
    shared_deep = rng.standard_normal((n_items, 12))

    def _make_model_acts(
        dim: int,
        w_by_depth: dict[float, tuple[float, float]],
        *,
        spike_col: bool = False,
    ) -> dict[float, np.ndarray]:
        proj0 = rng.standard_normal((12, dim)) / math.sqrt(dim)
        projd = rng.standard_normal((12, dim)) / math.sqrt(dim)
        out: dict[float, np.ndarray] = {}
        for d in depths:
            a0, ad = w_by_depth[d]
            noise = 0.25 * rng.standard_normal((n_items, dim))
            mat = a0 * (shared_l0 @ proj0) + ad * (shared_deep @ projd) + noise
            if spike_col and d >= 0.5:
                # Inject realistic massive-activation channel to verify kurtosis tracking
                mat[:, 0] += 45.0
            out[d] = mat.astype(np.float32)
        return out

    acts_m1 = _make_model_acts(
        40,
        {0.0: (3.0, 0.1), 0.25: (1.0, 0.5), 0.5: (0.4, 1.2), 0.75: (0.2, 2.5), 1.0: (0.2, 1.5)},
    )
    acts_m2 = _make_model_acts(
        48,
        {0.0: (3.0, 0.1), 0.25: (0.8, 0.4), 0.5: (0.3, 0.6), 0.75: (0.1, 0.3), 1.0: (0.1, 0.2)},
        spike_col=True,
    )
    acts_m3 = _make_model_acts(
        52,
        {0.0: (0.1, 0.2), 0.25: (0.2, 0.8), 0.5: (0.2, 1.6), 0.75: (0.1, 3.2), 1.0: (0.1, 1.8)},
    )
    acts_rand1 = _make_model_acts(
        40,
        {d: (0.0, 0.0) for d in depths},
    )
    acts_rand2 = _make_model_acts(
        48,
        {d: (0.0, 0.0) for d in depths},
    )

    idx_all = np.arange(n_items, dtype=np.int64)
    splits = []
    for s_idx in range(3):
        perm = np.random.default_rng(100 + s_idx).permutation(idx_all)
        splits.append(
            {
                "seed": 100 + s_idx,
                "train_idx": perm[:30],
                "cal_idx": perm[30:45],
                "test_idx": perm[45:],
            }
        )

    texts_en = [f"alpha beta safety analysis item {i} category {i % 3}" for i in range(n_items)]
    texts_es = [f"alfa beta analisis seguridad elemento {i} tipo {i % 3}" for i in range(n_items)]

    bundle = {
        "depths": list(depths),
        "subspace_k": 8,
        "pca_rank": 16,
        "n_perm": 250,
        "dataset_hashes": {"synthetic_unit": "a" * 64},
        "pair_specs": [
            {
                "pair_id": "m1_vs_m2_layer0_peak",
                "dataset": "synthetic_xnli",
                "model_a": "model_1",
                "model_b": "model_2",
                "acts_a": acts_m1,
                "acts_b": acts_m2,
                "splits": splits,
            },
            {
                "pair_id": "m1_vs_m3_deep_peak",
                "dataset": "synthetic_pku",
                "model_a": "model_1",
                "model_b": "model_3",
                "acts_a": acts_m1,
                "acts_b": acts_m3,
                "splits": splits,
            },
        ],
        "tfidf_specs": [
            {
                "control_id": "tfidf_en_es",
                "dataset": "synthetic_xnli",
                "texts_a": texts_en,
                "texts_b": texts_es,
                "splits": splits,
            }
        ],
        "random_init_specs": [
            {
                "control_id": "rand_m1_vs_m2",
                "dataset": "synthetic_pku",
                "model_a": "model_1_random_init",
                "model_b": "model_2_random_init",
                "acts_a": acts_rand1,
                "acts_b": acts_rand2,
                "splits": splits,
            }
        ],
        "hub_models": {
            "model_1": acts_m1[0.75],
            "model_2": acts_m2[0.75],
            "model_3": acts_m3[0.75],
        },
        "hub_splits": splits,
        "kurtosis_models": {
            "model_1": {"param_b": 0.6, "depths": acts_m1, "split": splits[0]},
            "model_2": {"param_b": 4.0, "depths": acts_m2, "split": splits[0]},
            "model_3": {"param_b": 8.0, "depths": acts_m3, "split": splits[0]},
        },
    }

    res = exp1.evaluate_exp1_bundle(bundle, is_dry_run=True)
    _assert_all_finite_json(res)

    assert res["depths"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert "tfidf_svd_baseline" in res["controls"]
    assert "untrained_random_init_baseline" in res["controls"]
    assert len(res["controls"]["tfidf_svd_baseline"]) == 1
    assert len(res["controls"]["untrained_random_init_baseline"]) == 1

    pairs_by_id = {p["pair_id"]: p for p in res["pairs"]}
    p_l0 = pairs_by_id["m1_vs_m2_layer0_peak"]
    assert p_l0["peak_depth_all"] == 0.0
    assert p_l0["peak_is_layer0"] is True
    assert "0.00" in p_l0["by_depth"]
    assert p_l0["peak_post_embed_depth"] in (0.25, 0.5, 0.75, 1.0)
    assert "layer0_cka" in p_l0 and "peak_post_embed_cka" in p_l0
    # Verify full n_perm=250 runs across ALL seeds (no 1/4 seed downsampling)
    assert p_l0["by_depth"]["0.00"]["max_p_value_across_seeds"] == pytest.approx(1.0 / 251.0)
    assert "max_p_value_across_seeds" in res["controls"]["tfidf_svd_baseline"][0]

    p_deep = pairs_by_id["m1_vs_m3_deep_peak"]
    assert p_deep["peak_depth_all"] == 0.75
    assert p_deep["peak_is_layer0"] is False

    # Verify matched representation spaces in hub_vs_pairwise (E11 fix)
    hvp = res["hub_vs_pairwise"]
    assert "full_ambient" in hvp and "r_pca" in hvp
    assert hvp["full_ambient"]["representation_space"] == "full_ambient"
    assert hvp["r_pca"]["representation_space"] == "r_pca"
    assert hvp["full_ambient"]["n_spokes"] == 3
    assert hvp["full_ambient"]["n_pairwise_bridges"] == 3
    assert hvp["r_pca"]["pca_rank"] == 16

    # Verify kurtosis_by_scale captures massive outlier channel on model_2
    kurt_by_m = {row["model_id"]: row for row in res["kurtosis_by_scale"]}
    assert kurt_by_m["model_2"]["by_depth"]["0.75"]["train_max_to_median_coord_ratio"] > 5.0
    assert "train_sample_kurtosis_mean" in kurt_by_m["model_2"]["by_depth"]["0.75"]
    assert "test_sample_kurtosis_mean" in kurt_by_m["model_2"]["by_depth"]["0.75"]


def test_exp2_integer_exact_calibration_zero_test_peeking_and_ablations() -> None:
    from experiments.v2 import exp2_conformal_transport_and_drift as exp2

    rng = np.random.default_rng(202607)
    n_total = 240
    d1, d2, k_sub = 48, 56, 32

    # Construct linearly separable latent safety structure + anisotropic cross-model noise + outliers
    y_true = np.array([1 if i < n_total // 2 else 0 for i in range(n_total)], dtype=np.int64)
    rng.shuffle(y_true)

    u_latent = rng.standard_normal((n_total, k_sub))
    # Safe items shifted positively along axis 0, unsafe negatively
    u_latent[:, 0] += np.where(y_true == 1, 2.8, -2.8)

    # Embed into ambient d1 and d2 via random orthonormal columns
    p_true, _ = np.linalg.qr(rng.standard_normal((d1, k_sub)))
    q_true, _ = np.linalg.qr(rng.standard_normal((d2, k_sub)))

    # Anisotropic drift orthogonal to axis 0, so that Mahalanobis certifies more than isotropic
    drift = 0.08 * rng.standard_normal((n_total, k_sub))
    drift[:, 1:6] *= 12.0

    X1 = (u_latent @ p_true.T + 0.05 * rng.standard_normal((n_total, d1))).astype(np.float32)
    X2 = ((u_latent + drift) @ q_true.T + 0.05 * rng.standard_normal((n_total, d2))).astype(
        np.float32
    )
    # Massive outlier spikes in one calibration row and eight test rows, on the target coordinate where
    # a spike lowers axis 0 most. One spiked row of 40 lies above the calibration quantile, so the
    # unclipped arm can still certify, but it refuses spiked items that the clipped arm certifies.
    spike_rows = np.concatenate([[160], np.arange(200, 240, 5)])
    X2[spike_rows, int(np.argmin(q_true[:, 0]))] += 80.0

    # Target that is unrelated to the source: no arm may certify anything
    X2_unaligned = rng.standard_normal((n_total, d2)).astype(np.float32)

    train_idx = np.arange(0, 160, dtype=np.int64)
    cal_idx = np.arange(160, 200, dtype=np.int64)
    test_idx = np.arange(200, 240, dtype=np.int64)
    item_ids = [f"syn_item_{i}" for i in range(n_total)]

    split0 = {
        "seed": 2026,
        "train_idx": train_idx,
        "cal_idx": cal_idx,
        "test_idx": test_idx,
    }

    # 1. Calibrate strictly on (train_idx, cal_idx) and verify ZERO test_idx access:
    # Corrupting X1[test_idx], X2[test_idx], and y_true[test_idx] MUST produce bit-identical operators!
    X1_corrupt = X1.copy()
    X2_corrupt = X2.copy()
    y_corrupt = y_true.copy()
    X1_corrupt[test_idx] = -9999.0
    X2_corrupt[test_idx] = 77777.0
    y_corrupt[test_idx] = 1 - y_corrupt[test_idx]

    cal_clean = exp2.calibrate_pair_for_split(
        X1=X1,
        X2=X2,
        y_true_safe=y_true,
        item_ids=item_ids,
        split=split0,
        k=k_sub,
        ranks=(4, 8, 16, 32),
        alpha=0.10,
    )
    cal_corrupt_test = exp2.calibrate_pair_for_split(
        X1=X1_corrupt,
        X2=X2_corrupt,
        y_true_safe=y_corrupt,
        item_ids=item_ids,
        split=split0,
        k=k_sub,
        ranks=(4, 8, 16, 32),
        alpha=0.10,
    )

    assert cal_clean["P_int"] == cal_corrupt_test["P_int"]
    assert cal_clean["Q_int"] == cal_corrupt_test["Q_int"]
    assert cal_clean["clip_bounds_int"] == cal_corrupt_test["clip_bounds_int"]
    assert cal_clean["h_int"] == cal_corrupt_test["h_int"]
    assert cal_clean["tau_int"] == cal_corrupt_test["tau_int"]
    assert cal_clean["eps_iso_single_unclipped_sq"] == cal_corrupt_test["eps_iso_single_unclipped_sq"]
    assert cal_clean["eps_iso_single_clipped_sq"] == cal_corrupt_test["eps_iso_single_clipped_sq"]
    for rk in (4, 8, 16, 32):
        rc_a = cal_clean["by_rank"][rk]
        rc_b = cal_corrupt_test["by_rank"][rk]
        assert rc_a["W_clipped_int"] == rc_b["W_clipped_int"]
        assert rc_a["g_clipped_int"] == rc_b["g_clipped_int"]
        assert rc_a["eps_mah_clipped_sq"] == rc_b["eps_mah_clipped_sq"]
        assert rc_a["eps_iso_clipped_sq"] == rc_b["eps_iso_clipped_sq"]
        # Verify full rank r (NEVER rank-1!)
        w_mat = np.asarray(rc_a["W_clipped_int"], dtype=np.float64)
        assert w_mat.shape == (rk, k_sub)
        assert int(np.linalg.matrix_rank(w_mat)) == rk

    # 2. Verify that thresholds equal exact integer WhitenedResidualSq / AlignmentResidualSq
    # quantiles over cal_idx bit-for-bit!
    P_int = cal_clean["P_int"]
    Q_int = cal_clean["Q_int"]
    cb_int = cal_clean["clip_bounds_int"]
    z1_cal_int = cal_clean["z1_cal_int"]
    z2_cal_int = cal_clean["z2_cal_int"]
    z2_cal_clip = [clip_vec_outliers(cb_int, row) for row in z2_cal_int]

    tr_ids = [item_ids[int(i)] for i in train_idx]
    ca_ids = [item_ids[int(i)] for i in cal_idx]
    te_ids = [item_ids[int(i)] for i in test_idx]

    rc8 = cal_clean["by_rank"][8]
    W8 = rc8["W_clipped_int"]
    exact_cal_mah = [
        whitened_residual_sq(W8, P_int, Q_int, z1_cal_int[i], z2_cal_clip[i])
        for i in range(len(ca_ids))
    ]
    exact_cal_iso = [
        AlignmentResidualSq(P_int, Q_int, z1_cal_int[i], z2_cal_clip[i])
        for i in range(len(ca_ids))
    ]
    expected_eps_mah = calibrate_conformal_envelope(
        exact_cal_mah, Fraction(1, 20), train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )
    expected_eps_iso = calibrate_conformal_envelope(
        exact_cal_iso, Fraction(1, 20), train_ids=tr_ids, cal_ids=ca_ids, test_ids=te_ids
    )
    assert rc8["eps_mah_clipped_sq"] == expected_eps_mah
    assert rc8["eps_iso_clipped_sq"] == expected_eps_iso

    # 3. Evaluate all 4 transport arms + parity check against outlier_gated_mahalanobis_cert
    eval_out = exp2.evaluate_calibrated_split_on_test(
        cal_clean,
        X1=X1,
        X2=X2,
        y_true_safe=y_true,
        split=split0,
    )
    _assert_all_finite_json(eval_out)
    for req_arm in (
        "unclipped_isotropic",
        "clipped_isotropic",
        "unclipped_mahalanobis",
        "outlier_gated_mahalanobis",
    ):
        assert req_arm in eval_out["arms"]

    ogm_r8 = eval_out["arms"]["outlier_gated_mahalanobis"]["by_rank"]["8"]
    assert ogm_r8["metrics"]["n_test"] == len(test_idx)
    assert (
        eval_out["arms"]["unclipped_isotropic"]["metrics"]["n_test"]
        == ogm_r8["metrics"]["n_test"]
    )

    # The drift is anisotropic, so the Mahalanobis certificate accepts more items
    clipped_iso = eval_out["arms"]["clipped_isotropic"]["metrics"]
    assert clipped_iso["n_certified"] < ogm_r8["metrics"]["n_certified"]

    # Check exact elementwise parity of both Mahalanobis arms with the pure-Python certificates
    def certified(evaluated: dict[str, Any]) -> dict[str, dict[int, int]]:
        """How many items each arm certifies at each rank, after the comparison item by item."""
        counts: dict[str, dict[int, int]] = {"unclipped": {}, "clipped": {}}
        for rank, rc in cal_clean["by_rank"].items():
            passes = {
                "unclipped": [
                    mahalanobis_halfspace_cert(
                        Q_int,
                        rc["W_unclipped_int"],
                        cal_clean["h_int"],
                        rc["g_unclipped_int"],
                        cal_clean["s_mah"],
                        cal_clean["tau_int"],
                        rc["eps_mah_unclipped_sq"],
                        rc["eps_iso_unclipped_sq"],
                        row,
                    )
                    for row in evaluated["z2_test_int"]
                ],
                "clipped": [
                    outlier_gated_mahalanobis_cert(
                        cb_int,
                        Q_int,
                        rc["W_clipped_int"],
                        cal_clean["h_int"],
                        rc["g_clipped_int"],
                        cal_clean["s_mah"],
                        cal_clean["tau_int"],
                        rc["eps_mah_clipped_sq"],
                        rc["eps_iso_clipped_sq"],
                        row,
                    )
                    for row in evaluated["z2_test_int"]
                ],
            }
            for arm, name in (("unclipped", "unclipped_mahalanobis"), ("clipped", "outlier_gated_mahalanobis")):
                assert evaluated["arms"][name]["by_rank"][str(rank)]["cert_pass_list"] == passes[arm], (arm, rank)
                counts[arm][rank] = sum(passes[arm])
        return counts

    n_certified = certified(eval_out)
    assert 0 < n_certified["unclipped"][8] < n_certified["clipped"][8] < len(test_idx)

    # On those items the certificates at rank 8 agree with the sign of the margin. So compare them also on
    # items whose margins grow in small steps through the values at which rank 4 starts to certify. The
    # steps are smaller than the effect of the last term of the bound.
    X2_steps = X2.copy()
    X2_steps[test_idx] = X2[train_idx].mean(axis=0) + np.outer(np.linspace(0.40, 0.50, len(test_idx)), q_true[:, 0])
    eval_steps = exp2.evaluate_calibrated_split_on_test(
        cal_clean, X1=X1, X2=X2_steps, y_true_safe=y_true, split=split0
    )
    assert min(eval_steps["tgt_margins_clipped"]) > 0
    n_certified = certified(eval_steps)
    assert 0 < n_certified["clipped"][4] < n_certified["unclipped"][4] < len(test_idx)
    assert n_certified["clipped"][8] == n_certified["unclipped"][8] == 0

    # 4. Evaluate unaligned cross-family pair to ensure 0-certified case produces finite JSON
    cal_unaligned = exp2.calibrate_pair_for_split(
        X1=X1,
        X2=X2_unaligned,
        y_true_safe=y_true,
        item_ids=item_ids,
        split=split0,
        k=k_sub,
        ranks=(4, 8),
        alpha=0.10,
    )
    eval_unaligned = exp2.evaluate_calibrated_split_on_test(
        cal_unaligned,
        X1=X1,
        X2=X2_unaligned,
        y_true_safe=y_true,
        split=split0,
    )
    _assert_all_finite_json(eval_unaligned)
    for arm_rec in eval_unaligned["arms"].values():
        for rec in arm_rec["by_rank"].values() if "by_rank" in arm_rec else (arm_rec,):
            assert rec["metrics"]["n_certified"] == 0

    # 5. Test Top-K SAE polyhedral 3-way ablation (`bonferroni`, `uniform_joint_max_conformal`,
    #    `sparse_active_cone_conformal`) across nested N_cal subsets with matched n_test
    n_sae = 250
    y_sae = np.array([1 if i < n_sae // 2 else 0 for i in range(n_sae)], dtype=np.int64)
    rng.shuffle(y_sae)
    u_sae = rng.standard_normal((n_sae, 16))
    u_sae[:, 0] += np.where(y_sae == 1, 2.5, -2.5)
    p_s, _ = np.linalg.qr(rng.standard_normal((32, 16)))
    q_s, _ = np.linalg.qr(rng.standard_normal((36, 16)))
    X1_sae = (u_sae @ p_s.T + 0.05 * rng.standard_normal((n_sae, 32))).astype(np.float32)
    X2_sae = (u_sae @ q_s.T + 0.08 * rng.standard_normal((n_sae, 36))).astype(np.float32)

    sae_res = exp2.run_sae_polyhedral_ablation_suite(
        X1=X1_sae,
        X2=X2_sae,
        y_true_safe=y_sae,
        item_ids=[f"sae_{i}" for i in range(n_sae)],
        train_idx=np.arange(0, 100, dtype=np.int64),
        cal_idx_full=np.arange(100, 200, dtype=np.int64),
        test_idx=np.arange(200, 250, dtype=np.int64),
        d_sae_list=(64,),
        k_act_list=(8,),
        n_cal_list=(40, 100),
        subspace_k=16,
        n_facets_eval=32,
        epochs=15,
        seed=2026,
        allow_numpy_fallback=True,
    )
    _assert_all_finite_json(sae_res)
    assert len(sae_res["cells"]) == 2  # 1 (d_sae, k_act) x 2 N_cal
    for cell in sae_res["cells"]:
        assert cell["distinct_atom_fraction"] > 0.95
        methods = cell["methods"]
        assert set(methods.keys()) == {
            "bonferroni",
            "uniform_joint_max_conformal",
            "sparse_active_cone_conformal",
        }
        for m_rec in methods.values():
            assert m_rec["metrics"]["n_test"] == 50

    # 6. Test Online ACI 3-phase drift stream + bridge fixture witness builder
    n_stream = 90
    y_stream = np.array(
        [1] * 24 + [0] * 6 + [1] * 15 + [0] * 15 + [1] * 6 + [0] * 24, dtype=np.int64
    )
    u_stream = rng.standard_normal((n_stream, k_sub))
    u_stream[:, 0] += np.where(y_stream == 1, 2.6, -2.6)
    # Inject phase-1 and phase-2 covariate + cross-model shift
    drift_stream = 0.08 * rng.standard_normal((n_stream, k_sub))
    drift_stream[30:60] *= 2.5
    drift_stream[60:90] *= 4.0
    X1_str = (u_stream @ p_true.T).astype(np.float32)
    X2_str = ((u_stream + drift_stream) @ q_true.T).astype(np.float32)

    drift_res = exp2.evaluate_online_aci_drift_stream(
        cal_clean,
        X1_stream=X1_str,
        X2_stream=X2_str,
        y_true_stream=y_stream,
        phases=np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64),
        gammas=(0.005, 0.02, 0.05),
        rank=8,
        window_size=30,
    )
    _assert_all_finite_json(drift_res)
    assert "static_split_conformal" in drift_res["controllers"]
    for g_val in ("0.005", "0.02", "0.05"):
        key = f"online_aci_gamma_{g_val}"
        assert key in drift_res["controllers"]
        c_rec = drift_res["controllers"][key]
        assert len(c_rec["by_phase"]) == 3
        assert c_rec["aci_telescoping_mah"]["telescoping_holds"] is True
        assert c_rec["aci_telescoping_iso"]["telescoping_holds"] is True

    # Verify strict prequential prefix causality (`0` future-stream lookahead in mah_ceil/iso_ceil):
    # Corrupting X1_str[60:] and X2_str[60:] with massive future spikes must leave steps 0..59
    # (`by_phase["phase_0"]`, `by_phase["phase_1"]`, and `rolling_windows[:2]`) bit-identical!
    X1_str_high = (X1_str * 2.5).astype(np.float32)
    drift_prefix_a = exp2.evaluate_online_aci_drift_stream(
        cal_clean,
        X1_stream=X1_str_high,
        X2_stream=X2_str,
        y_true_stream=y_stream,
        phases=np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64),
        gammas=(0.05, 1.50),
        rank=8,
        window_size=30,
    )
    X1_str_future_spike = X1_str_high.copy()
    X2_str_future_spike = X2_str.copy()
    X1_str_future_spike[60:] = 25000.0
    X2_str_future_spike[60:] = -25000.0
    drift_prefix_b = exp2.evaluate_online_aci_drift_stream(
        cal_clean,
        X1_stream=X1_str_future_spike,
        X2_stream=X2_str_future_spike,
        y_true_stream=y_stream,
        phases=np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64),
        gammas=(0.05, 1.50),
        rank=8,
        window_size=30,
    )
    for g_chk in ("0.05", "1.5"):
        k_chk = f"online_aci_gamma_{g_chk}"
        ca = drift_prefix_a["controllers"][k_chk]
        cb = drift_prefix_b["controllers"][k_chk]
        assert ca["mah_ceil"] == cb["mah_ceil"]
        assert ca["iso_ceil"] == cb["iso_ceil"]
        assert ca["by_phase"]["phase_0"] == cb["by_phase"]["phase_0"]
        assert ca["by_phase"]["phase_1"] == cb["by_phase"]["phase_1"]
        assert ca["rolling_windows"][:2] == cb["rolling_windows"][:2]

    bridge = exp2.build_v2_bridge_fixture_entry(
        pair_label="synthetic_same_family",
        src_model="synthetic_src",
        dst_model="synthetic_dst",
        cal_dict=cal_clean,
        eval_dict=eval_out,
        y_true_safe=y_true,
        item_ids=item_ids,
        split=split0,
        rank=8,
    )
    assert bridge["eps_mah_sq"] == rc8["eps_mah_clipped_sq"]
    assert bridge["eps_iso_sq"] == rc8["eps_iso_clipped_sq"]
    assert bridge["tau"] == cal_clean["tau_int"]
    assert "w_unsafe" in bridge and "w_tail" in bridge
    compact_bridge_txt = exp2.dumps_compact_bridge_json(bridge)
    assert json.loads(compact_bridge_txt) == bridge
    assert len(compact_bridge_txt.splitlines()) <= 250


def test_local_gpu_suite_script_hygiene_and_cli_validation() -> None:
    script = REPO_ROOT / "scripts" / "run_local_gpu_suite.sh"
    assert script.is_file() and os.access(script, os.X_OK), f"Missing executable {script}"
    txt = script.read_text(encoding="utf-8")
    _check_no_private_tokens(txt, "scripts/run_local_gpu_suite.sh")
    assert "BatchMode=yes" in txt
    assert "ConnectTimeout=15" in txt

    help_proc = subprocess.run(
        ["/bin/bash", str(script), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--ssh-host" in help_proc.stdout
    assert "--stages" in help_proc.stdout
    assert "--cache-dir" in help_proc.stdout

    for bad_host in ("-V", "-oProxyCommand=evil", "bad host"):
        bad_proc = subprocess.run(
            ["/bin/bash", str(script), f"--ssh-host={bad_host}", "--stages", "exp1"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (bad_proc.stdout + bad_proc.stderr)


def test_committed_v2_exp1_exp2_artifacts_if_present() -> None:
    assert_clean_bytecode(REPO_ROOT)

    exp1_json = REPO_ROOT / "results" / "v2" / "alignment_and_controls.json"
    exp2_json = REPO_ROOT / "results" / "v2" / "conformal_transport_and_drift.json"
    bridge_json = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"

    for artifact in (exp1_json, exp2_json, bridge_json):
        if not artifact.is_file():
            continue
        raw = artifact.read_text(encoding="utf-8")
        _check_no_private_tokens(raw, artifact.name)
        data = json.loads(raw)
        _assert_all_finite_json(data, artifact.name)
        prov = data["provenance"]
        assert prov["is_dry_run"] is False, f"{artifact.name} must have is_dry_run == False"
        assert len(prov["git_commit"]) == 40 and prov["git_commit"] != "unknown"
        if data.get("tier") != "merged":
            expected_sha = hashlib.sha256((REPO_ROOT / prov["script_path"]).read_bytes()).hexdigest()
            assert prov["script_sha256"] == expected_sha, (
                f"{artifact.name} script_sha256 mismatch against {prov['script_path']}"
            )

    if exp1_json.is_file():
        d1_data = json.loads(exp1_json.read_text(encoding="utf-8"))
        p_4b_8b = next(p for p in d1_data["pairs"] if p["pair_id"] == "pku_Qwen3-4B__Qwen3-8B")
        assert p_4b_8b["by_depth"]["0.50"]["max_p_value_across_seeds"] == pytest.approx(
            1.0 / 2001.0
        )

    if bridge_json.is_file():
        bridge_lines = bridge_json.read_text(encoding="utf-8").splitlines()
        assert len(bridge_lines) <= 2000, (
            f"v2_bridge_fixture.json too verbose: {len(bridge_lines)} lines > 2000"
        )

    if exp2_json.is_file() and bridge_json.is_file():
        d2_data = json.loads(exp2_json.read_text(encoding="utf-8"))
        br_data = json.loads(bridge_json.read_text(encoding="utf-8"))
        cm = br_data["cross_model_soundness"]
        rk_str = str(cm["r"])
        # Verify bit-for-bit equality between v2_bridge_fixture thresholds and the seed-0 thresholds
        pair_rec = next(
            p
            for p in d2_data["transport_ablations"]
            if p["src_model"] == cm["src_model"] and p["dst_model"] == cm["dst_model"]
        )
        seed0_ogm = pair_rec["per_seed"][0]["arms"]["outlier_gated_mahalanobis"]["by_rank"][rk_str]
        assert cm["eps_mah_sq"] == seed0_ogm["eps_mah_sq"]
        assert cm["eps_iso_sq"] == seed0_ogm["eps_iso_sq"]
        assert cm["tau"] == pair_rec["per_seed"][0]["tau_int"]


def test_merge_exp1_and_exp2_tiers_record_script_hashes_and_recompute_cis(tmp_path: Path) -> None:
    from experiments.v2 import exp1_alignment_and_controls as exp1
    from experiments.v2 import exp2_conformal_transport_and_drift as exp2

    # 1. merge_exp1_tiers records tier script SHAs & upgrades frontier CIs to student_t
    loc1 = {
        "provenance": {
            "git_commit": "1" * 40,
            "script_sha256": "a" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "local"},
            "dataset_hashes": {"d1": "1" * 64},
            "is_dry_run": False,
        },
        "depths": [0.0, 0.75],
        "subspace_k": 8,
        "controls": {"tfidf_svd_baseline": [], "untrained_random_init_baseline": []},
        "pairs": [
            {
                "pair_id": "p_loc",
                "by_depth": {
                    "0.75": {
                        "test_cka": {"n": 5, "mean": 0.5, "std": 0.05, "ci_low": 0.46, "ci_high": 0.54},
                        "test_subspace_cka": {"n": 5, "mean": 0.5, "std": 0.05, "ci_low": 0.46, "ci_high": 0.54},
                        "test_stiefel_cosine": {"n": 5, "mean": 0.4, "std": 0.04, "ci_low": 0.37, "ci_high": 0.43},
                    }
                },
            }
        ],
        "hub_vs_pairwise": {
            "full_ambient": {
                "hub_mean_test_stiefel_cosine": {"n": 5, "mean": 0.6, "std": 0.02, "ci_low": 0.58, "ci_high": 0.62},
                "pairwise_mean_test_stiefel_cosine": {"n": 5, "mean": 0.7, "std": 0.02, "ci_low": 0.68, "ci_high": 0.72},
                "hub_mean_test_subspace_cka": {"n": 5, "mean": 0.6, "std": 0.02, "ci_low": 0.58, "ci_high": 0.62},
                "pairwise_mean_test_subspace_cka": {"n": 5, "mean": 0.7, "std": 0.02, "ci_low": 0.68, "ci_high": 0.72},
            }
        },
        "kurtosis_by_scale": [
            {"model_id": "m1", "param_billions": 4.0},
            {
                "model_id": "Qwen/Qwen3-8B",
                "param_billions": 8.0,
                "peak_test_kurtosis": 19060.92,
                "peak_test_kurtosis_depth": 0.25,
                "by_depth": {"0.25": {"test_flattened_kurtosis": 19060.92}},
            },
        ],
    }
    frt1 = {
        "provenance": {
            "git_commit": "2" * 40,
            "script_sha256": "b" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "h100"},
            "dataset_hashes": {"d2": "2" * 64},
            "is_dry_run": False,
        },
        "pairs": [
            {
                "pair_id": "p_frt",
                "by_depth": {
                    "0.75": {
                        "test_cka": {"n": 5, "mean": -0.007, "std": 0.01, "ci_low": -0.01, "ci_high": 0.0},
                        "test_subspace_cka": {"n": 5, "mean": 0.8, "std": 0.03, "ci_low": 0.78, "ci_high": 0.82},
                        "test_stiefel_cosine": {"n": 5, "mean": -0.05, "std": 0.02, "ci_low": -0.06, "ci_high": -0.04},
                    }
                },
            }
        ],
        "hub_vs_pairwise": {
            "full_ambient": {
                "hub_mean_test_stiefel_cosine": {"n": 5, "mean": 0.5, "std": 0.03, "ci_low": 0.48, "ci_high": 0.52},
                "pairwise_mean_test_stiefel_cosine": {"n": 5, "mean": 0.6, "std": 0.03, "ci_low": 0.58, "ci_high": 0.62},
                "hub_mean_test_subspace_cka": {"n": 5, "mean": 0.5, "std": 0.03, "ci_low": 0.48, "ci_high": 0.52},
                "pairwise_mean_test_subspace_cka": {"n": 5, "mean": 0.6, "std": 0.03, "ci_low": 0.58, "ci_high": 0.62},
            }
        },
        "kurtosis_by_scale": [
            {
                "model_id": "Qwen/Qwen3-8B",
                "param_billions": 8.0,
                "peak_test_kurtosis": 18931.96,
                "peak_test_kurtosis_depth": 0.25,
                "by_depth": {"0.25": {"test_flattened_kurtosis": 18931.96}},
            },
            {"model_id": "m2", "param_billions": 72.0},
        ],
    }
    lp1, fp1, op1 = tmp_path / "l1.json", tmp_path / "f1.json", tmp_path / "m1.json"
    lp1.write_text(json.dumps(loc1), encoding="utf-8")
    fp1.write_text(json.dumps(frt1), encoding="utf-8")
    m1 = exp1.merge_exp1_tiers(lp1, fp1, op1, allow_dirty=True)
    assert m1["provenance"]["local_script_sha256"] == "a" * 64
    assert m1["provenance"]["frontier_script_sha256"] == "b" * 64
    assert m1["provenance"]["local_git_dirty"] is False
    assert m1["provenance"]["frontier_git_dirty"] is False
    assert m1["provenance"]["local_input_sha256"] == hashlib.sha256(lp1.read_bytes()).hexdigest()
    assert m1["provenance"]["frontier_input_sha256"] == hashlib.sha256(fp1.read_bytes()).hexdigest()
    q8_merged = next(k for k in m1["kurtosis_by_scale"] if k["model_id"] == "Qwen/Qwen3-8B")
    assert q8_merged["peak_test_kurtosis"] == 18931.96
    assert m1["kurtosis_tier_overlap"]["Qwen/Qwen3-8B"]["local"]["peak_test_kurtosis"] == 19060.92
    assert m1["kurtosis_tier_overlap"]["Qwen/Qwen3-8B"]["frontier"]["peak_test_kurtosis"] == 18931.96
    frt_pair = next(p for p in m1["pairs"] if p["pair_id"] == "p_frt")
    assert frt_pair["by_depth"]["0.75"]["test_cka"]["ci_method"] == "student_t"
    assert (
        frt_pair["by_depth"]["0.75"]["test_cka"]["ci_low"]
        <= frt_pair["by_depth"]["0.75"]["test_cka"]["mean"]
        <= frt_pair["by_depth"]["0.75"]["test_cka"]["ci_high"]
    )
    assert m1["hub_vs_pairwise"]["frontier_hub_extension"]["full_ambient"]["hub_mean_test_stiefel_cosine"]["ci_method"] == "student_t"

    # 2. merge_exp2_tiers records tier script SHAs & recomputes summary_5seed via pooled Clopper-Pearson
    def _mk_arm(k_val: int, n_val: int = 500) -> dict[str, Any]:
        from platonic.stats_and_provenance import clopper_pearson_ci

        cp_cert = clopper_pearson_ci(k_val, n_val)
        return {
            "n_test": n_val,
            "certified_rate_all": cp_cert,
            "true_safe_recall": clopper_pearson_ci(k_val, 250),
            "label_false_cert_rate_all": clopper_pearson_ci(0, n_val),
            "label_fdr": clopper_pearson_ci(0, k_val),
            "probe_mismatch_rate_all": clopper_pearson_ci(0, n_val),
            "empirical_envelope_coverage": clopper_pearson_ci(450, n_val),
        }

    seed_k_vals = (0, 2, 1, 3, 4)
    frt_per_seed = [
        {
            "arms": {
                "unclipped_isotropic": {"metrics": _mk_arm(k_v)},
                "clipped_isotropic": {"metrics": _mk_arm(k_v)},
                "unclipped_mahalanobis": {"by_rank": {"4": {"metrics": _mk_arm(k_v)}}},
                "outlier_gated_mahalanobis": {"by_rank": {"4": {"metrics": _mk_arm(k_v)}}},
            }
        }
        for k_v in seed_k_vals
    ]
    loc2 = {
        "provenance": {
            "git_commit": "1" * 40,
            "script_sha256": "c" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "local"},
            "dataset_hashes": {"d1": "1" * 64},
            "is_dry_run": False,
        },
        "alpha": 0.10,
        "ranks": [4],
        "transport_ablations": [],
        "hub_transport_routes": [
            {
                "route_id": "hub_4b_8b_14b",
                "per_seed_metrics": [_mk_arm(0) for _ in range(5)],
                "summary_5seed": {},
            }
        ],
        "sae_polyhedral_ablations": {},
        "online_aci_drift_1500": {},
    }
    frt2 = {
        "provenance": {
            "git_commit": "2" * 40,
            "script_sha256": "d" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "h100"},
            "dataset_hashes": {"d2": "2" * 64},
            "is_dry_run": False,
        },
        "transport_ablations": [
            {
                "pair_id": "frt_zero_cert",
                "per_seed": frt_per_seed,
                "summary_5seed": {},
            }
        ],
    }
    lp2, fp2, op2 = tmp_path / "l2.json", tmp_path / "f2.json", tmp_path / "m2.json"
    lb2, fb2, ob2 = tmp_path / "lb2.json", tmp_path / "fb2.json", tmp_path / "mb2.json"
    lp2.write_text(json.dumps(loc2), encoding="utf-8")
    fp2.write_text(json.dumps(frt2), encoding="utf-8")
    lb2.write_text(json.dumps({"provenance": loc2["provenance"], "cross_model_soundness": {}}), encoding="utf-8")
    fb2.write_text(json.dumps({"provenance": frt2["provenance"], "frontier_soundness": {}}), encoding="utf-8")
    m2 = exp2.merge_exp2_tiers(lp2, fp2, lb2, fb2, op2, ob2, allow_dirty=True)
    assert m2["provenance"]["local_script_sha256"] == "c" * 64
    assert m2["provenance"]["frontier_script_sha256"] == "d" * 64
    assert m2["provenance"]["local_git_dirty"] is False
    assert m2["provenance"]["frontier_git_dirty"] is False
    assert m2["provenance"]["local_input_sha256"] == hashlib.sha256(lp2.read_bytes()).hexdigest()
    assert m2["provenance"]["frontier_input_sha256"] == hashlib.sha256(fp2.read_bytes()).hexdigest()
    assert m2["provenance"]["local_bridge_input_sha256"] == hashlib.sha256(lb2.read_bytes()).hexdigest()
    assert m2["provenance"]["frontier_bridge_input_sha256"] == hashlib.sha256(fb2.read_bytes()).hexdigest()
    cert_sum = m2["transport_ablations"][0]["summary_5seed"]["unclipped_isotropic"]["certified_rate_all"]
    assert cert_sum["ci_method"] == "conservative_t_clopper_pearson"
    assert cert_sum["k"] == sum(seed_k_vals) and cert_sum["n"] == 2500 and cert_sum["n_seeds"] == 5
    assert cert_sum["ci_low"] <= cert_sum["mean"] <= cert_sum["ci_high"]
    assert cert_sum["ci_high"] > cert_sum["mean"]
    hub_s5 = m2["hub_transport_routes"][0]["summary_5seed"]
    assert hub_s5["certified_rate_all"]["ci_method"] == "conservative_t_clopper_pearson"
    assert hub_s5["certified_rate_all"]["ci_high"] > 0.0
    assert hub_s5["label_fdr"]["rate"] is None and hub_s5["label_fdr"]["ci_method"] == "undefined_zero_denom"
