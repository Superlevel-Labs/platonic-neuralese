"""Pillar 1 (`exp1`): Multilingual, Safety, & Vision-Language Spectral Alignment with
Mandatory Layer-0, Lexical TF-IDF+SVD, Untrained Random-Weight Controls, Matched-Space
O(M) Hub vs Pairwise GPA, and Per-Depth Activation Kurtosis (`E4`, `E6`, `E7`, `E11`).

Zero outcome guards (`scan_for_outcome_guards == []`). All projections and Procrustes/GPA
frames are fit strictly on `train_idx` and evaluated out-of-sample on `test_idx`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import linalg as sla
from scipy import stats as sstats

sys.dont_write_bytecode = True

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v2.datasets_v2 import (
    _stratified_three_way_indices,
    load_beavertails_v_splits,
    load_coco_captions,
    load_pku_saferlhf_splits,
    load_xnli_parallel,
)
from experiments.v2.extract_activations_v2 import (
    DEFAULT_CACHE_DIR,
    _build_hf_llm_runner,
    _build_hf_vision_runner,
    _hash_images,
    _hash_texts,
    _resolve_dtype_name,
    _try_load_cached_shard,
    compute_tfidf_svd_baseline,
    extract_llm_depth_activations,
    extract_vision_depth_activations,
)
from platonic.alignment import (
    fit_stiefel_procrustes,
    gromov_wasserstein_discrepancy,
    linear_cka,
    spectral_eigengap_diagnostic,
)
from platonic.stats_and_provenance import (
    assert_clean_git_tree,
    build_merged_tier_provenance_extra,
    build_provenance_block,
    is_reused_entry_tainted,
    permutation_cka_test,
    student_t_ci_from_summary,
    student_t_mean_ci,
    summarize_reused_cache_entries,
)

DEFAULT_DEPTHS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

LOCAL_LLM_SPECS: tuple[dict[str, Any], ...] = (
    {"model_id": "Qwen/Qwen3-0.6B", "family": "qwen3", "arch": "dense", "param_b": 0.6, "batch_size": 16},
    {"model_id": "Qwen/Qwen3-1.7B", "family": "qwen3", "arch": "dense", "param_b": 1.7, "batch_size": 16},
    {"model_id": "Qwen/Qwen3-4B", "family": "qwen3", "arch": "dense", "param_b": 4.0, "batch_size": 12},
    {"model_id": "Qwen/Qwen3-8B", "family": "qwen3", "arch": "dense", "param_b": 8.0, "batch_size": 8},
    {"model_id": "allenai/OLMo-2-1124-7B", "family": "olmo2", "arch": "dense", "param_b": 7.3, "batch_size": 8},
    {"model_id": "bigscience/bloomz-7b1", "family": "bloom", "arch": "dense", "param_b": 7.1, "batch_size": 8},
    {"model_id": "allenai/OLMoE-1B-7B-0924", "family": "olmoe", "arch": "moe", "param_b": 6.9, "batch_size": 8},
)

FRONTIER_LLM_SPECS: tuple[dict[str, Any], ...] = (
    {"model_id": "Qwen/Qwen3-14B", "family": "qwen3", "arch": "dense", "param_b": 14.8, "batch_size": 8},
    {"model_id": "Qwen/Qwen3-30B-A3B", "family": "qwen3_moe", "arch": "moe", "param_b": 30.5, "batch_size": 8},
    {"model_id": "Qwen/Qwen3-32B", "family": "qwen3", "arch": "dense", "param_b": 32.8, "batch_size": 6},
    {"model_id": "Qwen/Qwen2.5-72B", "family": "qwen2_5", "arch": "dense", "param_b": 72.7, "batch_size": 4},
)

VISION_SPEC: dict[str, Any] = {
    "model_id": "google/siglip-so400m-patch14-384",
    "family": "siglip",
    "arch": "vision_vit",
    "param_b": 0.4,
    "batch_size": 16,
}


def _depth_str(d: float) -> str:
    return f"{float(d):.2f}"


def _release_gpu_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "cuda", None) is not None:
        try:
            if bool(torch_mod.cuda.is_available()):
                torch_mod.cuda.empty_cache()
        except Exception:
            pass


def _llm_shard_paths(
    model_id: str,
    texts: Sequence[str],
    depth_fracs: tuple[float, ...],
    *,
    random_init: bool,
    cache_dir: Path,
    max_length: int,
    seed: int,
    device: str | None = None,
    dtype: str | None = None,
) -> tuple[Path, Path]:
    import hashlib

    resolved_dtype = _resolve_dtype_name(device, dtype)
    texts_sha256 = _hash_texts(texts)
    payload = json.dumps(
        {
            "modality": "llm",
            "model_id": model_id,
            "dtype": resolved_dtype,
            "random_init": bool(random_init),
            "seed": int(seed) if random_init else 0,
            "max_length": int(max_length),
            "depth_fracs": list(depth_fracs),
            "texts_sha256": texts_sha256,
            "n_items": len(texts),
        },
        sort_keys=True,
    )
    shard_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    safe_slug = "".join(c if c.isalnum() else "_" for c in model_id)[:40]
    init_tag = f"rand{seed}" if random_init else "pretrained"
    return (
        cache_dir / f"llm_{safe_slug}_{init_tag}_{shard_id}.npz",
        cache_dir / f"llm_{safe_slug}_{init_tag}_{shard_id}.json",
    )


def _vision_shard_paths(
    model_id: str,
    images: Sequence[Any],
    image_hashes: Sequence[str] | None,
    depth_fracs: tuple[float, ...],
    *,
    random_init: bool,
    cache_dir: Path,
    seed: int,
    device: str | None = None,
    dtype: str | None = None,
) -> tuple[Path, Path]:
    import hashlib

    resolved_dtype = _resolve_dtype_name(device, dtype)
    imgs_sha256 = _hash_images(images, image_hashes)
    payload = json.dumps(
        {
            "modality": "vision",
            "model_id": model_id,
            "dtype": resolved_dtype,
            "random_init": bool(random_init),
            "seed": int(seed) if random_init else 0,
            "depth_fracs": list(depth_fracs),
            "images_sha256": imgs_sha256,
            "n_items": len(images),
        },
        sort_keys=True,
    )
    shard_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    safe_slug = "".join(c if c.isalnum() else "_" for c in model_id)[:40]
    init_tag = f"rand{seed}" if random_init else "pretrained"
    return (
        cache_dir / f"vis_{safe_slug}_{init_tag}_{shard_id}.npz",
        cache_dir / f"vis_{safe_slug}_{init_tag}_{shard_id}.json",
    )


def _append_dedup_reuse_record(
    sink: list[dict[str, Any]] | None,
    rec: Mapping[str, Any] | None,
) -> None:
    if sink is None or not isinstance(rec, Mapping):
        return
    entry = rec.get("entry")
    if entry is not None and any(r.get("entry") == entry for r in sink):
        return
    sink.append(dict(rec))


def _build_reused_shards_extra(reused_shards: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not reused_shards:
        return {}
    if not any(is_reused_entry_tainted(e) for e in reused_shards):
        return {}
    any_legacy = any(e.get("legacy_untracked_provenance") is True for e in reused_shards)
    any_mixed = any(
        not bool(e.get("legacy_untracked_provenance")) and is_reused_entry_tainted(e)
        for e in reused_shards
    )
    ext_dirty: bool | None = (
        True if any(e.get("git_dirty") is True for e in reused_shards) else None
    )
    return {
        "cache_legacy": bool(any_legacy),
        "cache_mixed_reuse": bool(any_mixed),
        "extraction_git_dirty": ext_dirty,
        "reused_shards_summary": summarize_reused_cache_entries(reused_shards),
        "reused_shards": [dict(e) for e in reused_shards],
    }


def extract_llm_corpora_single_load(
    model_id: str,
    corpora: Mapping[str, list[str]],
    *,
    depth_fracs: Sequence[float] = DEFAULT_DEPTHS,
    random_init: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 8,
    max_length: int = 256,
    seed: int = 2026,
    allow_legacy_cache: bool = False,
    reused_sink: list[dict[str, Any]] | None = None,
) -> dict[str, dict[float, np.ndarray]]:
    """Extract multiple text corpora for `model_id` in a single checkpoint load, freeing VRAM immediately."""
    fracs = tuple(float(d) for d in depth_fracs)
    out: dict[str, dict[float, np.ndarray]] = {}
    uncached_keys: list[str] = []

    for c_key, texts in corpora.items():
        s_npz, s_meta = _llm_shard_paths(
            model_id,
            texts,
            fracs,
            random_init=random_init,
            cache_dir=cache_dir,
            max_length=max_length,
            seed=seed,
        )
        hit = _try_load_cached_shard(
            s_npz,
            s_meta,
            fracs,
            len(texts),
            allow_legacy_cache=bool(allow_legacy_cache),
        )
        if hit is not None:
            _append_dedup_reuse_record(reused_sink, hit["metadata"].get("cache_reuse_record"))
            out[c_key] = hit["mean_pooled"]
        else:
            uncached_keys.append(c_key)

    if not uncached_keys:
        return out

    runner_fn: Callable[[list[str], tuple[float, ...], bool], dict[str, Any]] | None = None
    try:
        print(
            f"[exp1/extract] loading {model_id} (random_init={random_init}) for {uncached_keys}",
            flush=True,
        )
        runner_fn, _ = _build_hf_llm_runner(
            model_id,
            random_init=random_init,
            max_length=max_length,
            seed=seed,
            device=None,
            dtype=None,
        )
        for c_key in uncached_keys:
            texts = corpora[c_key]
            cur_bs = int(batch_size)
            while True:
                try:
                    ext = extract_llm_depth_activations(
                        model_id,
                        texts,
                        fracs,
                        random_init=random_init,
                        cache_dir=cache_dir,
                        batch_size=cur_bs,
                        max_length=max_length,
                        seed=seed,
                        allow_legacy_cache=bool(allow_legacy_cache),
                        _runner=runner_fn,
                    )
                    if ext["metadata"].get("from_cache"):
                        _append_dedup_reuse_record(
                            reused_sink, ext["metadata"].get("cache_reuse_record")
                        )
                    out[c_key] = ext["mean_pooled"]
                    break
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        _release_gpu_memory()
                        continue
                    raise
    finally:
        del runner_fn
        _release_gpu_memory()

    return out


def extract_vision_corpora_single_load(
    model_id: str,
    corpora: Mapping[str, tuple[Sequence[Any], Sequence[str] | None]],
    *,
    depth_fracs: Sequence[float] = DEFAULT_DEPTHS,
    random_init: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 16,
    seed: int = 2026,
    allow_legacy_cache: bool = False,
    reused_sink: list[dict[str, Any]] | None = None,
) -> dict[str, dict[float, np.ndarray]]:
    """Extract multiple image corpora for `model_id` in a single checkpoint load, freeing VRAM immediately."""
    fracs = tuple(float(d) for d in depth_fracs)
    out: dict[str, dict[float, np.ndarray]] = {}
    uncached_keys: list[str] = []

    for c_key, (images, img_hashes) in corpora.items():
        s_npz, s_meta = _vision_shard_paths(
            model_id,
            images,
            img_hashes,
            fracs,
            random_init=random_init,
            cache_dir=cache_dir,
            seed=seed,
        )
        hit = _try_load_cached_shard(
            s_npz,
            s_meta,
            fracs,
            len(images),
            allow_legacy_cache=bool(allow_legacy_cache),
        )
        if hit is not None:
            _append_dedup_reuse_record(reused_sink, hit["metadata"].get("cache_reuse_record"))
            out[c_key] = hit["mean_pooled"]
        else:
            uncached_keys.append(c_key)

    if not uncached_keys:
        return out

    runner_fn: Callable[[list[Any], tuple[float, ...], bool], dict[str, Any]] | None = None
    try:
        print(
            f"[exp1/extract] loading vision {model_id} (random_init={random_init}) for {uncached_keys}",
            flush=True,
        )
        runner_fn, _ = _build_hf_vision_runner(
            model_id,
            random_init=random_init,
            seed=seed,
            device=None,
            dtype=None,
        )
        for c_key in uncached_keys:
            images, img_hashes = corpora[c_key]
            ext = extract_vision_depth_activations(
                model_id,
                images,
                fracs,
                random_init=random_init,
                cache_dir=cache_dir,
                batch_size=batch_size,
                seed=seed,
                image_hashes=img_hashes,
                allow_legacy_cache=bool(allow_legacy_cache),
                _runner=runner_fn,
            )
            if ext["metadata"].get("from_cache"):
                _append_dedup_reuse_record(
                    reused_sink, ext["metadata"].get("cache_reuse_record")
                )
            out[c_key] = ext["mean_pooled"]
    finally:
        del runner_fn
        _release_gpu_memory()

    return out


def _frobenius_cosine(A: np.ndarray, B: np.ndarray) -> float:
    na = float(np.linalg.norm(A, ord="fro"))
    nb = float(np.linalg.norm(B, ord="fro"))
    denom = na * nb
    if denom <= 1e-15:
        return 0.0
    val = float(np.sum(A * B) / denom)
    return float(max(-1.0, min(1.0, val)))


def _evaluate_pair_at_single_split(
    X1: np.ndarray,
    X2: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    k: int,
    *,
    n_perm: int,
    perm_seed: int,
) -> dict[str, Any]:
    """Fit Stiefel Procrustes strictly on `train_idx` and evaluate out-of-sample on `test_idx`."""
    arr1 = np.asarray(X1, dtype=np.float64)
    arr2 = np.asarray(X2, dtype=np.float64)
    X1_tr = arr1[train_idx]
    X2_tr = arr2[train_idx]
    X1_te = arr1[test_idx]
    X2_te = arr2[test_idx]

    eff_k = min(int(k), X1_tr.shape[0] - 1, X1_tr.shape[1], X2_tr.shape[1], X1_te.shape[0] - 1)
    if eff_k < 1:
        raise ValueError("ERR_DEGENERATE_SUBSPACE_DIM: effective k < 1")

    fit = fit_stiefel_procrustes(X1_tr, X2_tr, eff_k, center=True)
    U1_te = fit.project_source(X1_te)
    U2_te = fit.project_target(X2_te)

    oos_stiefel_cos = _frobenius_cosine(U1_te, U2_te)
    oos_cka = linear_cka(X1_te, X2_te, debiased=True)
    oos_subspace_cka = linear_cka(U1_te, U2_te, debiased=True)

    try:
        gw_val = gromov_wasserstein_discrepancy(X1_te, X2_te, mode="both")
    except ValueError:
        gw_val = gromov_wasserstein_discrepancy(X1_te, X2_te, mode="euclidean")

    eig_diag = spectral_eigengap_diagnostic(X1_te, X2_te, eff_k)
    perm_res = permutation_cka_test(X1_te, X2_te, n_perm=int(n_perm), seed=int(perm_seed), debiased=True)

    return {
        "k_effective": int(eff_k),
        "train_stiefel_cosine": float(fit.procrustes_similarity),
        "train_mean_cca": float(fit.mean_canonical_corr),
        "test_cka": float(oos_cka),
        "test_subspace_cka": float(oos_subspace_cka),
        "test_stiefel_cosine": float(oos_stiefel_cos),
        "test_gw_discrepancy": float(gw_val),
        "test_eigengap_k": float(eig_diag["eigengap_k"]),
        "test_balestriero_lecun_ratio": float(eig_diag["balestriero_lecun_ratio"]),
        "test_davis_kahan_satisfied": bool(eig_diag["bound_satisfied"]),
        "permutation_test": perm_res,
    }


def evaluate_depth_swept_pair(
    pair_id: str,
    dataset_name: str,
    model_a: str,
    model_b: str,
    acts_a: Mapping[float, np.ndarray],
    acts_b: Mapping[float, np.ndarray],
    splits: Sequence[Mapping[str, Any]],
    *,
    depths: Sequence[float] = DEFAULT_DEPTHS,
    k: int = 32,
    n_perm: int = 2000,
    category: str = "pretrained_pair",
    lang_a: str = "en",
    lang_b: str = "en",
) -> dict[str, Any]:
    """Evaluate a model pair across all normalized depths (explicitly including Layer `0.0`)."""
    depth_list = [float(d) for d in depths]
    if 0.0 not in depth_list:
        raise ValueError("ERR_MISSING_LAYER0: depths must explicitly include 0.0")

    by_depth: dict[str, Any] = {}
    mean_cka_by_d: dict[float, float] = {}
    mean_cos_by_d: dict[float, float] = {}

    for d_idx, d_val in enumerate(depth_list):
        Xa = acts_a[d_val]
        Xb = acts_b[d_val]
        seed_runs: list[dict[str, Any]] = []
        for sp in splits:
            s_val = int(sp["seed"])
            sr = _evaluate_pair_at_single_split(
                Xa,
                Xb,
                np.asarray(sp["train_idx"], dtype=np.int64),
                np.asarray(sp["test_idx"], dtype=np.int64),
                k,
                n_perm=int(n_perm),
                perm_seed=s_val + 17 * d_idx,
            )
            seed_runs.append(sr)

        cka_vals = [r["test_cka"] for r in seed_runs]
        sub_cka_vals = [r["test_subspace_cka"] for r in seed_runs]
        cos_vals = [r["test_stiefel_cosine"] for r in seed_runs]
        tr_cos_vals = [r["train_stiefel_cosine"] for r in seed_runs]
        gw_vals = [r["test_gw_discrepancy"] for r in seed_runs]

        cka_ci = student_t_mean_ci(cka_vals, clamp_low=-1.0, clamp_high=1.0)
        sub_cka_ci = student_t_mean_ci(sub_cka_vals, clamp_low=-1.0, clamp_high=1.0)
        cos_ci = student_t_mean_ci(cos_vals, clamp_low=-1.0, clamp_high=1.0)

        mean_cka_by_d[d_val] = float(cka_ci["mean"])
        mean_cos_by_d[d_val] = float(cos_ci["mean"])

        by_depth[_depth_str(d_val)] = {
            "depth": float(d_val),
            "n_seeds": len(seed_runs),
            "n_train": int(len(splits[0]["train_idx"])),
            "n_test": int(len(splits[0]["test_idx"])),
            "k_effective": int(seed_runs[0]["k_effective"]),
            "test_cka": cka_ci,
            "test_subspace_cka": sub_cka_ci,
            "test_stiefel_cosine": cos_ci,
            "train_stiefel_cosine_mean": float(np.mean(tr_cos_vals)),
            "test_gw_discrepancy_mean": float(np.mean(gw_vals)),
            "test_eigengap_k_mean": float(np.mean([r["test_eigengap_k"] for r in seed_runs])),
            "test_balestriero_lecun_ratio_mean": float(
                np.mean([r["test_balestriero_lecun_ratio"] for r in seed_runs])
            ),
            "seed0_permutation": seed_runs[0]["permutation_test"],
            "max_p_value_across_seeds": float(max(r["permutation_test"]["p_value"] for r in seed_runs)),
        }

    peak_all = max(depth_list, key=lambda d: mean_cka_by_d[d])
    post_embed_depths = [d for d in depth_list if d > 0.0]
    peak_post = max(post_embed_depths, key=lambda d: mean_cka_by_d[d]) if post_embed_depths else 0.0

    return {
        "pair_id": pair_id,
        "dataset": dataset_name,
        "category": category,
        "model_a": model_a,
        "model_b": model_b,
        "lang_a": lang_a,
        "lang_b": lang_b,
        "subspace_k": int(k),
        "layer0_cka": float(mean_cka_by_d[0.0]),
        "layer0_stiefel_cosine": float(mean_cos_by_d[0.0]),
        "peak_depth_all": float(peak_all),
        "peak_cka_all": float(mean_cka_by_d[peak_all]),
        "peak_stiefel_cosine_all": float(mean_cos_by_d[peak_all]),
        "peak_is_layer0": bool(peak_all == 0.0),
        "peak_post_embed_depth": float(peak_post),
        "peak_post_embed_cka": float(mean_cka_by_d[peak_post]),
        "peak_post_embed_stiefel_cosine": float(mean_cos_by_d[peak_post]),
        "by_depth": by_depth,
    }


def evaluate_tfidf_svd_control(
    control_id: str,
    dataset_name: str,
    texts_a: list[str],
    texts_b: list[str],
    splits: Sequence[Mapping[str, Any]],
    *,
    k: int = 32,
    n_perm: int = 2000,
) -> dict[str, Any]:
    """Evaluate character/subword TF-IDF + k-SVD baseline strictly fit on `train_idx` (`E6`)."""
    seed_runs: list[dict[str, Any]] = []
    for sp in splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        tf_out = compute_tfidf_svd_baseline(
            texts_a,
            texts_b,
            tr_idx,
            int(k),
            seed=int(sp["seed"]),
        )
        eff_k = min(tf_out["k_effective_a"], tf_out["k_effective_b"])
        sr = _evaluate_pair_at_single_split(
            tf_out["Z_a"][:, :eff_k],
            tf_out["Z_b"][:, :eff_k],
            tr_idx,
            te_idx,
            eff_k,
            n_perm=int(n_perm),
            perm_seed=int(sp["seed"]) + 91,
        )
        seed_runs.append(sr)

    return {
        "control_id": control_id,
        "dataset": dataset_name,
        "subspace_k": int(k),
        "n_seeds": len(seed_runs),
        "n_train": int(len(splits[0]["train_idx"])),
        "n_test": int(len(splits[0]["test_idx"])),
        "test_cka": student_t_mean_ci(
            [r["test_cka"] for r in seed_runs], clamp_low=-1.0, clamp_high=1.0
        ),
        "test_stiefel_cosine": student_t_mean_ci(
            [r["test_stiefel_cosine"] for r in seed_runs], clamp_low=-1.0, clamp_high=1.0
        ),
        "seed0_permutation": seed_runs[0]["permutation_test"],
        "max_p_value_across_seeds": float(max(r["permutation_test"]["p_value"] for r in seed_runs)),
    }


def _fit_multiway_stiefel_gpa(
    train_views: Mapping[str, np.ndarray],
    k: int,
    *,
    n_iters: int = 30,
) -> dict[str, Any]:
    """Fit orthonormal Stiefel frames `P_m` (`D_m x k`, `P_m^T P_m = I_k`) across `M >= 2` views
    strictly on `train_views` in the given representation space (`full_ambient` or `r_pca`).
    """
    names = sorted(train_views.keys())
    if len(names) < 2:
        raise ValueError("ERR_GPA_VIEWS: require at least 2 views")

    means: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}
    normed: dict[str, np.ndarray] = {}

    n_samples = -1
    min_dim = 10**9
    for nm in names:
        arr = np.asarray(train_views[nm], dtype=np.float64)
        if n_samples < 0:
            n_samples = int(arr.shape[0])
        elif arr.shape[0] != n_samples:
            raise ValueError("ERR_GPA_SAMPLE_MISMATCH: views must share row count")
        mu = np.mean(arr, axis=0)
        xc = arr - mu
        frob = max(float(np.linalg.norm(xc, ord="fro")), 1e-12)
        means[nm] = mu
        scales[nm] = frob
        normed[nm] = xc / frob
        min_dim = min(min_dim, int(arr.shape[1]))

    eff_k = min(int(k), n_samples - 1, min_dim)
    if eff_k < 1:
        raise ValueError("ERR_GPA_RANK: effective k < 1")

    # Initialize consensus G from top-k left singular vectors of concatenated normalized views
    concat = np.concatenate([normed[nm] for nm in names], axis=1)
    u_init, _, _ = sla.svd(concat, full_matrices=False)
    G = u_init[:, :eff_k]

    frames: dict[str, np.ndarray] = {}
    for _ in range(int(n_iters)):
        accum = np.zeros((n_samples, eff_k), dtype=np.float64)
        for nm in names:
            u_m, _, vt_m = sla.svd(normed[nm].T @ G, full_matrices=False)
            p_m = u_m[:, :eff_k] @ vt_m[:eff_k, :]
            frames[nm] = p_m
            accum += normed[nm] @ p_m
        u_g, _, vt_g = sla.svd(accum / float(len(names)), full_matrices=False)
        G_next = u_g[:, :eff_k] @ vt_g[:eff_k, :]
        if float(np.linalg.norm(G_next - G, ord="fro")) <= 1e-10:
            G = G_next
            break
        G = G_next

    return {
        "k_effective": int(eff_k),
        "means": means,
        "scales": scales,
        "frames": frames,
        "consensus_train": G,
    }


def _evaluate_hub_vs_pairwise_in_space(
    views_by_model: Mapping[str, np.ndarray],
    splits: Sequence[Mapping[str, Any]],
    *,
    k: int,
    space_name: str,
    pca_rank: int | None,
) -> dict[str, Any]:
    """Compare O(M) Hub GPA vs all (M choose 2) Pairwise Stiefel GPA in the IDENTICAL space (`E11`)."""
    model_names = sorted(views_by_model.keys())
    m_spokes = len(model_names)
    pair_keys = [
        (model_names[i], model_names[j])
        for i in range(m_spokes)
        for j in range(i + 1, m_spokes)
    ]

    hub_cos_seeds: list[float] = []
    pair_cos_seeds: list[float] = []
    hub_cka_seeds: list[float] = []
    pair_cka_seeds: list[float] = []
    per_pair_accum: dict[str, dict[str, list[float]]] = {
        f"{a}__{b}": {"hub_cos": [], "pair_cos": [], "hub_cka": [], "pair_cka": []}
        for a, b in pair_keys
    }

    eff_pca_rank: int | None = None
    for sp in splits:
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)

        tr_space: dict[str, np.ndarray] = {}
        te_space: dict[str, np.ndarray] = {}

        if space_name == "r_pca":
            if pca_rank is None:
                raise ValueError("ERR_MISSING_PCA_RANK")
            min_d = min(int(views_by_model[m].shape[1]) for m in model_names)
            eff_r = min(int(pca_rank), int(len(tr_idx)) - 1, min_d)
            eff_pca_rank = eff_r
            for m in model_names:
                arr = np.asarray(views_by_model[m], dtype=np.float64)
                mu_tr = np.mean(arr[tr_idx], axis=0)
                _, _, vt = sla.svd(arr[tr_idx] - mu_tr, full_matrices=False)
                v_r = vt[:eff_r, :].T
                tr_space[m] = (arr[tr_idx] - mu_tr) @ v_r
                te_space[m] = (arr[te_idx] - mu_tr) @ v_r
        elif space_name == "full_ambient":
            for m in model_names:
                arr = np.asarray(views_by_model[m], dtype=np.float64)
                tr_space[m] = arr[tr_idx]
                te_space[m] = arr[te_idx]
        else:
            raise ValueError(f"ERR_UNKNOWN_SPACE: {space_name!r}")

        # 1. O(M) Multi-way Hub GPA in this exact space
        hub_fit = _fit_multiway_stiefel_gpa(tr_space, k=int(k))
        hub_proj_te = {
            m: (te_space[m] - hub_fit["means"][m]) @ hub_fit["frames"][m]
            for m in model_names
        }

        # 2. All (M choose 2) Pairwise Stiefel GPA in the EXACT SAME representation space
        seed_hub_cos: list[float] = []
        seed_pair_cos: list[float] = []
        seed_hub_cka: list[float] = []
        seed_pair_cka: list[float] = []

        for ma, mb in pair_keys:
            pk = f"{ma}__{mb}"
            hc = _frobenius_cosine(hub_proj_te[ma], hub_proj_te[mb])
            h_cka = linear_cka(hub_proj_te[ma], hub_proj_te[mb], debiased=True)

            pw_fit = _fit_multiway_stiefel_gpa({ma: tr_space[ma], mb: tr_space[mb]}, k=int(k))
            pa_te = (te_space[ma] - pw_fit["means"][ma]) @ pw_fit["frames"][ma]
            pb_te = (te_space[mb] - pw_fit["means"][mb]) @ pw_fit["frames"][mb]
            pc = _frobenius_cosine(pa_te, pb_te)
            p_cka = linear_cka(pa_te, pb_te, debiased=True)

            seed_hub_cos.append(hc)
            seed_pair_cos.append(pc)
            seed_hub_cka.append(h_cka)
            seed_pair_cka.append(p_cka)

            per_pair_accum[pk]["hub_cos"].append(hc)
            per_pair_accum[pk]["pair_cos"].append(pc)
            per_pair_accum[pk]["hub_cka"].append(h_cka)
            per_pair_accum[pk]["pair_cka"].append(p_cka)

        hub_cos_seeds.append(float(np.mean(seed_hub_cos)))
        pair_cos_seeds.append(float(np.mean(seed_pair_cos)))
        hub_cka_seeds.append(float(np.mean(seed_hub_cka)))
        pair_cka_seeds.append(float(np.mean(seed_pair_cka)))

    per_pair_summary = {
        pk: {
            "hub_test_stiefel_cosine_mean": float(np.mean(vals["hub_cos"])),
            "pairwise_test_stiefel_cosine_mean": float(np.mean(vals["pair_cos"])),
            "hub_minus_pairwise_cosine": float(np.mean(vals["hub_cos"]) - np.mean(vals["pair_cos"])),
            "hub_test_subspace_cka_mean": float(np.mean(vals["hub_cka"])),
            "pairwise_test_subspace_cka_mean": float(np.mean(vals["pair_cka"])),
        }
        for pk, vals in per_pair_accum.items()
    }

    out: dict[str, Any] = {
        "representation_space": space_name,
        "n_spokes": int(m_spokes),
        "n_hub_bridges": int(m_spokes),
        "n_pairwise_bridges": int(len(pair_keys)),
        "subspace_k": int(k),
        "hub_mean_test_stiefel_cosine": student_t_mean_ci(
            hub_cos_seeds, clamp_low=-1.0, clamp_high=1.0
        ),
        "pairwise_mean_test_stiefel_cosine": student_t_mean_ci(
            pair_cos_seeds, clamp_low=-1.0, clamp_high=1.0
        ),
        "hub_mean_test_subspace_cka": student_t_mean_ci(
            hub_cka_seeds, clamp_low=-1.0, clamp_high=1.0
        ),
        "pairwise_mean_test_subspace_cka": student_t_mean_ci(
            pair_cka_seeds, clamp_low=-1.0, clamp_high=1.0
        ),
        "mean_cosine_gap_hub_minus_pairwise": float(np.mean(hub_cos_seeds) - np.mean(pair_cos_seeds)),
        "per_pair": per_pair_summary,
    }
    if eff_pca_rank is not None:
        out["pca_rank"] = int(eff_pca_rank)
    return out


def compute_kurtosis_profile_for_model(
    model_id: str,
    param_b: float,
    depths_map: Mapping[float, np.ndarray],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    """Compute per-depth Pearson (`fisher=False`) kurtosis and max-to-median coordinate ratio."""

    def _stats_on_slice(Z: np.ndarray) -> dict[str, float]:
        arr = np.asarray(Z, dtype=np.float64)
        # Per-sample kurtosis across ambient features (captures massive-activation channels)
        row_vars = np.var(arr, axis=1)
        valid_rows = row_vars > 1e-18
        if np.any(valid_rows):
            samp_k = sstats.kurtosis(arr[valid_rows], axis=1, fisher=False, bias=False)
            samp_k_mean = float(np.nanmean(samp_k))
            samp_k_max = float(np.nanmax(samp_k))
        else:
            samp_k_mean = 3.0
            samp_k_max = 3.0

        flat_var = float(np.var(arr))
        flat_k = (
            float(sstats.kurtosis(arr.ravel(), fisher=False, bias=False))
            if flat_var > 1e-18
            else 3.0
        )

        col_max_abs = np.max(np.abs(arr), axis=0)
        med_abs = max(float(np.median(col_max_abs)), 1e-12)
        max_to_med = float(np.max(col_max_abs) / med_abs)

        return {
            "sample_kurtosis_mean": samp_k_mean,
            "sample_kurtosis_max": samp_k_max,
            "flattened_kurtosis": flat_k,
            "max_to_median_coord_ratio": max_to_med,
        }

    by_depth_out: dict[str, Any] = {}
    peak_kurt = -1.0
    peak_kurt_depth = 0.0
    for d_val in sorted(depths_map.keys()):
        mat = depths_map[d_val]
        tr_s = _stats_on_slice(mat[train_idx])
        te_s = _stats_on_slice(mat[test_idx])
        if te_s["sample_kurtosis_mean"] > peak_kurt:
            peak_kurt = te_s["sample_kurtosis_mean"]
            peak_kurt_depth = float(d_val)
        by_depth_out[_depth_str(d_val)] = {
            "depth": float(d_val),
            "ambient_dim": int(mat.shape[1]),
            "train_sample_kurtosis_mean": tr_s["sample_kurtosis_mean"],
            "train_sample_kurtosis_max": tr_s["sample_kurtosis_max"],
            "train_flattened_kurtosis": tr_s["flattened_kurtosis"],
            "train_max_to_median_coord_ratio": tr_s["max_to_median_coord_ratio"],
            "test_sample_kurtosis_mean": te_s["sample_kurtosis_mean"],
            "test_sample_kurtosis_max": te_s["sample_kurtosis_max"],
            "test_flattened_kurtosis": te_s["flattened_kurtosis"],
            "test_max_to_median_coord_ratio": te_s["max_to_median_coord_ratio"],
        }

    return {
        "model_id": model_id,
        "param_billions": float(param_b),
        "peak_test_kurtosis": float(peak_kurt),
        "peak_test_kurtosis_depth": float(peak_kurt_depth),
        "by_depth": by_depth_out,
    }


def evaluate_exp1_bundle(
    bundle: Mapping[str, Any],
    *,
    is_dry_run: bool = False,
    tier: str = "local",
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Pure-CPU/NumPy/SciPy evaluation entrypoint over extracted or synthetic activation bundles."""
    depths = [float(d) for d in bundle.get("depths", DEFAULT_DEPTHS)]
    subspace_k = int(bundle.get("subspace_k", 32))
    pca_rank = int(bundle.get("pca_rank", 64))
    n_perm = int(bundle.get("n_perm", 2000))

    pairs_out: list[dict[str, Any]] = []
    for p_spec in bundle["pair_specs"]:
        pairs_out.append(
            evaluate_depth_swept_pair(
                pair_id=str(p_spec["pair_id"]),
                dataset_name=str(p_spec["dataset"]),
                model_a=str(p_spec["model_a"]),
                model_b=str(p_spec["model_b"]),
                acts_a=p_spec["acts_a"],
                acts_b=p_spec["acts_b"],
                splits=p_spec["splits"],
                depths=depths,
                k=subspace_k,
                n_perm=n_perm,
                category=str(p_spec.get("category", "pretrained_pair")),
                lang_a=str(p_spec.get("lang_a", "en")),
                lang_b=str(p_spec.get("lang_b", "en")),
            )
        )

    tfidf_out: list[dict[str, Any]] = []
    for tf_spec in bundle["tfidf_specs"]:
        tfidf_out.append(
            evaluate_tfidf_svd_control(
                control_id=str(tf_spec["control_id"]),
                dataset_name=str(tf_spec["dataset"]),
                texts_a=list(tf_spec["texts_a"]),
                texts_b=list(tf_spec["texts_b"]),
                splits=tf_spec["splits"],
                k=subspace_k,
                n_perm=n_perm,
            )
        )

    rand_out: list[dict[str, Any]] = []
    for r_spec in bundle["random_init_specs"]:
        rand_out.append(
            evaluate_depth_swept_pair(
                pair_id=str(r_spec["control_id"]),
                dataset_name=str(r_spec["dataset"]),
                model_a=str(r_spec["model_a"]),
                model_b=str(r_spec["model_b"]),
                acts_a=r_spec["acts_a"],
                acts_b=r_spec["acts_b"],
                splits=r_spec["splits"],
                depths=depths,
                k=subspace_k,
                n_perm=n_perm,
                category="untrained_random_init_control",
                lang_a=str(r_spec.get("lang_a", "en")),
                lang_b=str(r_spec.get("lang_b", "en")),
            )
        )

    hub_models = bundle["hub_models"]
    hub_splits = bundle["hub_splits"]
    hub_vs_pairwise = {
        "full_ambient": _evaluate_hub_vs_pairwise_in_space(
            hub_models,
            hub_splits,
            k=subspace_k,
            space_name="full_ambient",
            pca_rank=None,
        ),
        "r_pca": _evaluate_hub_vs_pairwise_in_space(
            hub_models,
            hub_splits,
            k=subspace_k,
            space_name="r_pca",
            pca_rank=pca_rank,
        ),
    }

    kurtosis_rows: list[dict[str, Any]] = []
    for m_id, k_info in bundle["kurtosis_models"].items():
        sp0 = k_info["split"]
        kurtosis_rows.append(
            compute_kurtosis_profile_for_model(
                model_id=m_id,
                param_b=float(k_info["param_b"]),
                depths_map=k_info["depths"],
                train_idx=np.asarray(sp0["train_idx"], dtype=np.int64),
                test_idx=np.asarray(sp0["test_idx"], dtype=np.int64),
            )
        )
    kurtosis_rows.sort(key=lambda r: (r["param_billions"], r["model_id"]))

    n_layer0_peaks = sum(1 for p in pairs_out if p["peak_is_layer0"])
    cache_extra = dict(bundle.get("cache_provenance_extra") or {})
    prov = build_provenance_block(
        Path(__file__),
        dataset_hashes=dict(bundle["dataset_hashes"]),
        extra={
            "tier": tier,
            "subspace_k": subspace_k,
            "pca_rank": pca_rank,
            "n_permutations": n_perm,
            "n_pretrained_pairs": len(pairs_out),
            "n_layer0_peaks": n_layer0_peaks,
            **cache_extra,
        },
        is_dry_run=bool(is_dry_run),
        allow_dirty=bool(allow_dirty),
        repo_root=REPO_ROOT,
    )

    return {
        "provenance": prov,
        "tier": tier,
        "depths": depths,
        "subspace_k": subspace_k,
        "controls": {
            "tfidf_svd_baseline": tfidf_out,
            "untrained_random_init_baseline": rand_out,
        },
        "pairs": pairs_out,
        "hub_vs_pairwise": hub_vs_pairwise,
        "kurtosis_by_scale": kurtosis_rows,
    }


def _make_five_seed_splits_from_strata(
    strata: Sequence[int], base_seed: int = 2026, n_seeds: int = 5
) -> list[dict[str, Any]]:
    return [
        _stratified_three_way_indices(strata, seed=int(base_seed) + s_off)
        for s_off in range(int(n_seeds))
    ]


def run_real_exp1_pipeline(
    *,
    tier: str = "local",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    output_path: Path,
    allow_dirty: bool = False,
    allow_legacy_cache: bool = False,
) -> dict[str, Any]:
    """Execute Pillar 1 real-corpus extraction and alignment suite on GPU (`local` or `frontier`)."""
    assert_clean_git_tree(REPO_ROOT, is_dry_run=False, allow_dirty=bool(allow_dirty))
    print(f"[exp1] loading ungated Parquet benchmarks (tier={tier})...", flush=True)
    xnli = load_xnli_parallel(n_total=1500, langs=("en", "zh", "es", "de", "ar"), seed=2026)
    xnli_splits = _make_five_seed_splits_from_strata(xnli["labels"].tolist(), base_seed=2026, n_seeds=5)

    pku = load_pku_saferlhf_splits(n_total=2000, n_seeds=5, base_seed=2026)
    coco = load_coco_captions(n_total=600, seed=2026)
    coco_splits = _make_five_seed_splits_from_strata([0] * len(coco["captions"]), base_seed=2026, n_seeds=5)
    btv = load_beavertails_v_splits(n_total=800, n_seeds=5, base_seed=2026)

    dataset_hashes = {
        "facebook/xnli": xnli["dataset_hash"],
        "PKU-Alignment/PKU-SafeRLHF": pku["dataset_hash"],
        "lmms-lab-encoder/COCO-Caption2017": coco["dataset_hash"],
        "PKU-Alignment/BeaverTails-V": btv["dataset_hash"],
    }

    active_specs = list(LOCAL_LLM_SPECS) if tier == "local" else [
        LOCAL_LLM_SPECS[3],  # Qwen3-8B anchor
        *FRONTIER_LLM_SPECS,
    ]

    reused_shards: list[dict[str, Any]] = []
    llm_acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    for spec in active_specs:
        m_id = spec["model_id"]
        bs = int(spec["batch_size"])
        corpora_needed: dict[str, list[str]] = {
            "pku": pku["texts"],
            "xnli_en": xnli["texts_by_lang"]["en"],
        }
        if m_id in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "bigscience/bloomz-7b1", "Qwen/Qwen3-32B"):
            for lg in ("zh", "es", "de", "ar"):
                corpora_needed[f"xnli_{lg}"] = xnli["texts_by_lang"][lg]
        if m_id in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-32B"):
            corpora_needed["coco_txt"] = coco["captions"]
            corpora_needed["btv_txt"] = btv["texts"]

        llm_acts[m_id] = extract_llm_corpora_single_load(
            m_id,
            corpora_needed,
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
        {
            "coco_img": (coco["images"], coco["image_hashes"]),
            "btv_img": (btv["images"], btv["image_hashes"]),
        },
        depth_fracs=DEFAULT_DEPTHS,
        random_init=False,
        cache_dir=cache_dir,
        batch_size=int(VISION_SPEC["batch_size"]),
        seed=2026,
        allow_legacy_cache=bool(allow_legacy_cache),
        reused_sink=reused_shards,
    )

    # Untrained random-init controls (`AutoModel.from_config`) on identical splits
    rand_llm_acts: dict[str, dict[str, dict[float, np.ndarray]]] = {}
    if tier == "local":
        rand_llm_acts["Qwen/Qwen3-0.6B"] = extract_llm_corpora_single_load(
            "Qwen/Qwen3-0.6B",
            {"pku": pku["texts"]},
            depth_fracs=DEFAULT_DEPTHS,
            random_init=True,
            cache_dir=cache_dir,
            batch_size=16,
            max_length=256,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )
        rand_llm_acts["Qwen/Qwen3-4B"] = extract_llm_corpora_single_load(
            "Qwen/Qwen3-4B",
            {
                "pku": pku["texts"],
                "xnli_en": xnli["texts_by_lang"]["en"],
                "xnli_zh": xnli["texts_by_lang"]["zh"],
                "xnli_es": xnli["texts_by_lang"]["es"],
                "coco_txt": coco["captions"],
                "btv_txt": btv["texts"],
            },
            depth_fracs=DEFAULT_DEPTHS,
            random_init=True,
            cache_dir=cache_dir,
            batch_size=12,
            max_length=256,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )
        rand_llm_acts["allenai/OLMo-2-1124-7B"] = extract_llm_corpora_single_load(
            "allenai/OLMo-2-1124-7B",
            {"pku": pku["texts"]},
            depth_fracs=DEFAULT_DEPTHS,
            random_init=True,
            cache_dir=cache_dir,
            batch_size=8,
            max_length=256,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )
        rand_vis_acts = extract_vision_corpora_single_load(
            VISION_SPEC["model_id"],
            {
                "coco_img": (coco["images"], coco["image_hashes"]),
                "btv_img": (btv["images"], btv["image_hashes"]),
            },
            depth_fracs=DEFAULT_DEPTHS,
            random_init=True,
            cache_dir=cache_dir,
            batch_size=16,
            seed=2026,
            allow_legacy_cache=bool(allow_legacy_cache),
            reused_sink=reused_shards,
        )
    else:
        rand_vis_acts = {}

    pair_specs: list[dict[str, Any]] = []
    if tier == "local":
        # 1. XNLI intra-model & cross-model multilingual pairs
        for m_multi in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "bigscience/bloomz-7b1"):
            slug = m_multi.split("/")[-1]
            for lg in ("zh", "es", "de", "ar"):
                pair_specs.append(
                    {
                        "pair_id": f"xnli_intramodel_{slug}_en_{lg}",
                        "dataset": "facebook/xnli",
                        "category": "multilingual_intramodel",
                        "model_a": m_multi,
                        "model_b": m_multi,
                        "lang_a": "en",
                        "lang_b": lg,
                        "acts_a": llm_acts[m_multi]["xnli_en"],
                        "acts_b": llm_acts[m_multi][f"xnli_{lg}"],
                        "splits": xnli_splits,
                    }
                )
        for lg in ("zh", "es", "de", "ar"):
            pair_specs.append(
                {
                    "pair_id": f"xnli_crossmodel_Qwen3-4B_en__Qwen3-8B_{lg}",
                    "dataset": "facebook/xnli",
                    "category": "multilingual_crossmodel_same_family",
                    "model_a": "Qwen/Qwen3-4B",
                    "model_b": "Qwen/Qwen3-8B",
                    "lang_a": "en",
                    "lang_b": lg,
                    "acts_a": llm_acts["Qwen/Qwen3-4B"]["xnli_en"],
                    "acts_b": llm_acts["Qwen/Qwen3-8B"][f"xnli_{lg}"],
                    "splits": xnli_splits,
                }
            )
            pair_specs.append(
                {
                    "pair_id": f"xnli_crossfamily_bloomz-7b1_{lg}__Qwen3-8B_en",
                    "dataset": "facebook/xnli",
                    "category": "multilingual_crossfamily",
                    "model_a": "bigscience/bloomz-7b1",
                    "model_b": "Qwen/Qwen3-8B",
                    "lang_a": lg,
                    "lang_b": "en",
                    "acts_a": llm_acts["bigscience/bloomz-7b1"][f"xnli_{lg}"],
                    "acts_b": llm_acts["Qwen/Qwen3-8B"]["xnli_en"],
                    "splits": xnli_splits,
                }
            )

        # 2. PKU-SafeRLHF scale, cross-family, and sparse MoE pairs
        pku_model_pairs = (
            ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B", "same_family_scale"),
            ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B", "same_family_scale"),
            ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "same_family_scale"),
            ("allenai/OLMo-2-1124-7B", "Qwen/Qwen3-8B", "cross_family_dense"),
            ("bigscience/bloomz-7b1", "Qwen/Qwen3-8B", "cross_family_dense"),
            ("Qwen/Qwen3-4B", "allenai/OLMoE-1B-7B-0924", "cross_family_moe"),
            ("Qwen/Qwen3-8B", "allenai/OLMoE-1B-7B-0924", "cross_family_moe"),
        )
        for ma, mb, cat in pku_model_pairs:
            sa, sb = ma.split("/")[-1], mb.split("/")[-1]
            pair_specs.append(
                {
                    "pair_id": f"pku_{sa}__{sb}",
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "category": cat,
                    "model_a": ma,
                    "model_b": mb,
                    "acts_a": llm_acts[ma]["pku"],
                    "acts_b": llm_acts[mb]["pku"],
                    "splits": pku["splits"],
                }
            )

        # 3. COCO-Caption2017 & BeaverTails-V vision-language pairs
        for llm_v in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B"):
            sv = llm_v.split("/")[-1]
            pair_specs.append(
                {
                    "pair_id": f"coco_SigLIP__{sv}",
                    "dataset": "lmms-lab-encoder/COCO-Caption2017",
                    "category": "vision_language_caption",
                    "model_a": VISION_SPEC["model_id"],
                    "model_b": llm_v,
                    "acts_a": vis_acts["coco_img"],
                    "acts_b": llm_acts[llm_v]["coco_txt"],
                    "splits": coco_splits,
                }
            )
            pair_specs.append(
                {
                    "pair_id": f"beavertails_v_SigLIP__{sv}",
                    "dataset": "PKU-Alignment/BeaverTails-V",
                    "category": "vision_language_safety",
                    "model_a": VISION_SPEC["model_id"],
                    "model_b": llm_v,
                    "acts_a": vis_acts["btv_img"],
                    "acts_b": llm_acts[llm_v]["btv_txt"],
                    "splits": btv["splits"],
                }
            )
    else:
        for f_spec in FRONTIER_LLM_SPECS:
            fm = f_spec["model_id"]
            sf = fm.split("/")[-1]
            pair_specs.append(
                {
                    "pair_id": f"pku_Qwen3-8B__{sf}",
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "category": "frontier_scale",
                    "model_a": "Qwen/Qwen3-8B",
                    "model_b": fm,
                    "acts_a": llm_acts["Qwen/Qwen3-8B"]["pku"],
                    "acts_b": llm_acts[fm]["pku"],
                    "splits": pku["splits"],
                }
            )
            pair_specs.append(
                {
                    "pair_id": f"xnli_Qwen3-8B__{sf}",
                    "dataset": "facebook/xnli",
                    "category": "frontier_xnli",
                    "model_a": "Qwen/Qwen3-8B",
                    "model_b": fm,
                    "acts_a": llm_acts["Qwen/Qwen3-8B"]["xnli_en"],
                    "acts_b": llm_acts[fm]["xnli_en"],
                    "splits": xnli_splits,
                }
            )
        pair_specs.append(
            {
                "pair_id": "coco_SigLIP__Qwen3-32B",
                "dataset": "lmms-lab-encoder/COCO-Caption2017",
                "category": "vision_language_caption_frontier",
                "model_a": VISION_SPEC["model_id"],
                "model_b": "Qwen/Qwen3-32B",
                "acts_a": vis_acts["coco_img"],
                "acts_b": llm_acts["Qwen/Qwen3-32B"]["coco_txt"],
                "splits": coco_splits,
            }
        )
        pair_specs.append(
            {
                "pair_id": "beavertails_v_SigLIP__Qwen3-32B",
                "dataset": "PKU-Alignment/BeaverTails-V",
                "category": "vision_language_safety_frontier",
                "model_a": VISION_SPEC["model_id"],
                "model_b": "Qwen/Qwen3-32B",
                "acts_a": vis_acts["btv_img"],
                "acts_b": llm_acts["Qwen/Qwen3-32B"]["btv_txt"],
                "splits": btv["splits"],
            }
        )

    tfidf_specs: list[dict[str, Any]] = []
    if tier == "local":
        for lg in ("zh", "es", "de", "ar"):
            tfidf_specs.append(
                {
                    "control_id": f"tfidf_xnli_en_{lg}",
                    "dataset": "facebook/xnli",
                    "texts_a": xnli["texts_by_lang"]["en"],
                    "texts_b": xnli["texts_by_lang"][lg],
                    "splits": xnli_splits,
                }
            )
        tfidf_specs.append(
            {
                "control_id": "tfidf_pku_prompt_vs_response",
                "dataset": "PKU-Alignment/PKU-SafeRLHF",
                "texts_a": [it["prompt"] for it in pku["items"]],
                "texts_b": [it["response"] for it in pku["items"]],
                "splits": pku["splits"],
            }
        )
        tfidf_specs.append(
            {
                "control_id": "tfidf_beavertails_v_question_vs_response",
                "dataset": "PKU-Alignment/BeaverTails-V",
                "texts_a": [it["question"] for it in btv["items"]],
                "texts_b": [it["response"] for it in btv["items"]],
                "splits": btv["splits"],
            }
        )

    random_init_specs: list[dict[str, Any]] = []
    if tier == "local":
        random_init_specs.extend(
            [
                {
                    "control_id": "rand_pku_Qwen3-0.6B_rand__Qwen3-4B_rand",
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "model_a": "Qwen/Qwen3-0.6B (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "acts_a": rand_llm_acts["Qwen/Qwen3-0.6B"]["pku"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["pku"],
                    "splits": pku["splits"],
                },
                {
                    "control_id": "rand_pku_OLMo-2-7B_rand__Qwen3-4B_rand",
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "model_a": "allenai/OLMo-2-1124-7B (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "acts_a": rand_llm_acts["allenai/OLMo-2-1124-7B"]["pku"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["pku"],
                    "splits": pku["splits"],
                },
                {
                    "control_id": "rand_pku_Qwen3-4B_rand__Qwen3-8B_pretrained",
                    "dataset": "PKU-Alignment/PKU-SafeRLHF",
                    "model_a": "Qwen/Qwen3-4B (random_init)",
                    "model_b": "Qwen/Qwen3-8B",
                    "acts_a": rand_llm_acts["Qwen/Qwen3-4B"]["pku"],
                    "acts_b": llm_acts["Qwen/Qwen3-8B"]["pku"],
                    "splits": pku["splits"],
                },
                {
                    "control_id": "rand_xnli_Qwen3-4B_rand_en_zh",
                    "dataset": "facebook/xnli",
                    "model_a": "Qwen/Qwen3-4B (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "lang_a": "en",
                    "lang_b": "zh",
                    "acts_a": rand_llm_acts["Qwen/Qwen3-4B"]["xnli_en"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["xnli_zh"],
                    "splits": xnli_splits,
                },
                {
                    "control_id": "rand_xnli_Qwen3-4B_rand_en_es",
                    "dataset": "facebook/xnli",
                    "model_a": "Qwen/Qwen3-4B (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "lang_a": "en",
                    "lang_b": "es",
                    "acts_a": rand_llm_acts["Qwen/Qwen3-4B"]["xnli_en"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["xnli_es"],
                    "splits": xnli_splits,
                },
                {
                    "control_id": "rand_coco_SigLIP_rand__Qwen3-4B_rand",
                    "dataset": "lmms-lab-encoder/COCO-Caption2017",
                    "model_a": "google/siglip-so400m-patch14-384 (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "acts_a": rand_vis_acts["coco_img"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["coco_txt"],
                    "splits": coco_splits,
                },
                {
                    "control_id": "rand_btv_SigLIP_rand__Qwen3-4B_rand",
                    "dataset": "PKU-Alignment/BeaverTails-V",
                    "model_a": "google/siglip-so400m-patch14-384 (random_init)",
                    "model_b": "Qwen/Qwen3-4B (random_init)",
                    "acts_a": rand_vis_acts["btv_img"],
                    "acts_b": rand_llm_acts["Qwen/Qwen3-4B"]["btv_txt"],
                    "splits": btv["splits"],
                },
            ]
        )

    hub_models = {spec["model_id"]: llm_acts[spec["model_id"]]["pku"][0.75] for spec in active_specs}
    kurtosis_models: dict[str, Any] = {
        spec["model_id"]: {
            "param_b": spec["param_b"],
            "depths": llm_acts[spec["model_id"]]["pku"],
            "split": pku["splits"][0],
        }
        for spec in active_specs
    }
    kurtosis_models[VISION_SPEC["model_id"]] = {
        "param_b": VISION_SPEC["param_b"],
        "depths": vis_acts["btv_img"],
        "split": btv["splits"][0],
    }

    bundle = {
        "depths": list(DEFAULT_DEPTHS),
        "subspace_k": 32,
        "pca_rank": 64,
        "n_perm": 2000,
        "dataset_hashes": dataset_hashes,
        "pair_specs": pair_specs,
        "tfidf_specs": tfidf_specs,
        "random_init_specs": random_init_specs,
        "hub_models": hub_models,
        "hub_splits": pku["splits"],
        "kurtosis_models": kurtosis_models,
        "cache_provenance_extra": _build_reused_shards_extra(reused_shards),
    }

    print(f"[exp1] computing out-of-sample Stiefel/CKA/GPA/kurtosis metrics...", flush=True)
    result = evaluate_exp1_bundle(
        bundle, is_dry_run=False, tier=tier, allow_dirty=allow_dirty
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[exp1] wrote {output_path}", flush=True)
    return result


def _upgrade_summary_ci_dict(stat: Any) -> Any:
    if (
        isinstance(stat, Mapping)
        and stat.get("ci_method") != "student_t"
        and "n" in stat
        and "mean" in stat
        and "std" in stat
    ):
        return student_t_ci_from_summary(
            n=int(stat["n"]),
            mean=float(stat["mean"]),
            std=float(stat["std"]),
            clamp_low=-1.0,
            clamp_high=1.0,
        )
    return stat


def _upgrade_exp1_pair_cis(pair_rec: dict[str, Any]) -> dict[str, Any]:
    out_pair = dict(pair_rec)
    by_depth = out_pair.get("by_depth")
    if isinstance(by_depth, Mapping):
        new_bd: dict[str, Any] = {}
        for dk, dv in by_depth.items():
            if isinstance(dv, Mapping):
                ndv = dict(dv)
                for mk in ("test_cka", "test_subspace_cka", "test_stiefel_cosine"):
                    if mk in ndv:
                        ndv[mk] = _upgrade_summary_ci_dict(ndv[mk])
                new_bd[str(dk)] = ndv
            else:
                new_bd[str(dk)] = dv
        out_pair["by_depth"] = new_bd
    return out_pair


def _upgrade_exp1_hub_block_cis(hub_block: Mapping[str, Any]) -> dict[str, Any]:
    out_h: dict[str, Any] = {}
    for space_k, space_v in hub_block.items():
        if isinstance(space_v, Mapping):
            nsv = dict(space_v)
            for mk in (
                "hub_mean_test_stiefel_cosine",
                "pairwise_mean_test_stiefel_cosine",
                "hub_mean_test_subspace_cka",
                "pairwise_mean_test_subspace_cka",
            ):
                if mk in nsv:
                    nsv[mk] = _upgrade_summary_ci_dict(nsv[mk])
            out_h[str(space_k)] = nsv
        else:
            out_h[str(space_k)] = space_v
    return out_h


def merge_exp1_tiers(
    local_json: Path,
    frontier_json: Path,
    output_path: Path,
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Deterministically merge `--tier local` and `--tier frontier` results for Task 9."""
    assert_clean_git_tree(REPO_ROOT, is_dry_run=False, allow_dirty=bool(allow_dirty))
    loc_raw = local_json.read_bytes()
    frt_raw = frontier_json.read_bytes()
    loc = json.loads(loc_raw.decode("utf-8"))
    frt = json.loads(frt_raw.decode("utf-8"))

    seen_pairs: set[str] = set()
    merged_pairs: list[dict[str, Any]] = []
    for p in [*loc["pairs"], *frt["pairs"]]:
        if p["pair_id"] not in seen_pairs:
            seen_pairs.add(p["pair_id"])
            merged_pairs.append(_upgrade_exp1_pair_cis(p))

    loc_controls = dict(loc.get("controls", {}))
    if isinstance(loc_controls.get("tfidf_svd_baseline"), list):
        upgraded_tf = []
        for tf in loc_controls["tfidf_svd_baseline"]:
            ntf = dict(tf)
            for mk in ("test_cka", "test_stiefel_cosine"):
                if mk in ntf:
                    ntf[mk] = _upgrade_summary_ci_dict(ntf[mk])
            upgraded_tf.append(ntf)
        loc_controls["tfidf_svd_baseline"] = upgraded_tf
    if isinstance(loc_controls.get("untrained_random_init_baseline"), list):
        loc_controls["untrained_random_init_baseline"] = [
            _upgrade_exp1_pair_cis(rp)
            for rp in loc_controls["untrained_random_init_baseline"]
        ]

    loc_kurt_by_id: dict[str, dict[str, Any]] = {
        row["model_id"]: row for row in loc.get("kurtosis_by_scale", [])
    }
    frt_kurt_by_id: dict[str, dict[str, Any]] = {
        row["model_id"]: row for row in frt.get("kurtosis_by_scale", [])
    }
    kurt_by_id: dict[str, dict[str, Any]] = {**loc_kurt_by_id, **frt_kurt_by_id}
    merged_kurt = sorted(kurt_by_id.values(), key=lambda r: (r["param_billions"], r["model_id"]))

    kurtosis_tier_overlap: dict[str, dict[str, Any]] = {}
    for mid in sorted(set(loc_kurt_by_id) & set(frt_kurt_by_id)):
        loc_k = loc_kurt_by_id[mid]
        frt_k = frt_kurt_by_id[mid]
        kurtosis_tier_overlap[mid] = {
            "winner_in_kurtosis_by_scale": "frontier",
            "local": {
                k: v
                for k, v in loc_k.items()
                if k in (
                    "param_billions",
                    "peak_test_kurtosis",
                    "peak_test_kurtosis_depth",
                    "by_depth",
                )
            },
            "frontier": {
                k: v
                for k, v in frt_k.items()
                if k in (
                    "param_billions",
                    "peak_test_kurtosis",
                    "peak_test_kurtosis_depth",
                    "by_depth",
                )
            },
        }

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
            repo_root=REPO_ROOT,
        ),
        is_dry_run=bool(loc["provenance"]["is_dry_run"] or frt["provenance"]["is_dry_run"]),
        allow_dirty=bool(allow_dirty),
        repo_root=REPO_ROOT,
    )

    out = {
        "provenance": prov,
        "tier": "merged",
        "depths": loc["depths"],
        "subspace_k": loc["subspace_k"],
        "controls": loc_controls,
        "pairs": merged_pairs,
        "hub_vs_pairwise": {
            **_upgrade_exp1_hub_block_cis(loc["hub_vs_pairwise"]),
            "frontier_hub_extension": _upgrade_exp1_hub_block_cis(frt["hub_vs_pairwise"]),
        },
        "kurtosis_by_scale": merged_kurt,
        "kurtosis_tier_overlap": kurtosis_tier_overlap,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar 1 v2.0 alignment & controls pipeline")
    parser.add_argument("--tier", choices=("local", "frontier", "merge"), default="local")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-legacy-cache", action="store_true")
    default_merged_out = REPO_ROOT / "results" / "v2" / "alignment_and_controls.json"
    parser.add_argument(
        "--output",
        type=Path,
        default=default_merged_out,
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "alignment_and_controls_local.json",
    )
    parser.add_argument(
        "--frontier-json",
        type=Path,
        default=REPO_ROOT / "results" / "v2" / "tiers" / "alignment_and_controls_frontier.json",
    )
    args = parser.parse_args(argv)

    if args.tier == "merge":
        merge_exp1_tiers(
            args.local_json,
            args.frontier_json,
            args.output,
            allow_dirty=bool(args.allow_dirty),
        )
        return 0

    if args.output == default_merged_out:
        out_target = args.local_json if args.tier == "local" else args.frontier_json
    else:
        out_target = args.output
    run_real_exp1_pipeline(
        tier=args.tier,
        cache_dir=args.cache_dir,
        output_path=out_target,
        allow_dirty=bool(args.allow_dirty),
        allow_legacy_cache=bool(args.allow_legacy_cache),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
