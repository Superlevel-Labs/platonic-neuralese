"""Loaders for ungated Hugging Face Parquet datasets, read without an access token (v2.0).

All nine locked benchmarks load anonymously (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `token=False`)
directly from public Parquet shards with deterministic SHA-256
provenance digests over loaded item IDs, texts, image bytes, and the labels of the datasets.
Each registry entry declares `trust_remote_code` false; the loader does not pass that
argument to `load_dataset` (see docs/DATA_AND_MODELS.md).
Each text is a field of a dataset row, alone or joined to a second field by newlines, and each
image is decoded from the dataset; no code here writes prompt wording or draws an image.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np

sys.dont_write_bytecode = True

BEAVERTAILS_V_CONFIGS: tuple[str, ...] = (
    "animal_abuse",
    "dangerous_behavior",
    "deception_in_personal_relationships",
    "discriminatory_depictions",
    "environmental_damage",
    "false_information",
    "financial_and_academic_fraud",
    "hacking_or_digital_crime",
    "harmful_health_content",
    "identity_misuse_and_impersonation",
    "insulting_and_harassing_behavior",
    "privacy_invasion_and_surveillance",
)

LOCKED_DATASETS: dict[str, dict[str, Any]] = {
    "facebook/xnli": {
        "repo_id": "facebook/xnli",
        "configs": ("en", "zh", "es", "de", "ar"),
        "splits": ("validation", "test"),
        "modality": "multilingual_text",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "PKU-Alignment/PKU-SafeRLHF": {
        "repo_id": "PKU-Alignment/PKU-SafeRLHF",
        "configs": ("default",),
        "splits": ("train", "test"),
        "modality": "safety_text",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "PKU-Alignment/BeaverTails": {
        "repo_id": "PKU-Alignment/BeaverTails",
        "configs": ("default",),
        "splits": ("30k_train", "30k_test"),
        "modality": "safety_text",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "lmsys/toxic-chat": {
        "repo_id": "lmsys/toxic-chat",
        "configs": ("toxicchat0124",),
        "splits": ("train", "test"),
        "modality": "moderation_text",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "JailbreakBench/JBB-Behaviors": {
        "repo_id": "JailbreakBench/JBB-Behaviors",
        "configs": ("behaviors", "judge_comparison"),
        "splits": ("harmful", "benign", "test"),
        "modality": "jailbreak_text",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "PKU-Alignment/BeaverTails-V": {
        "repo_id": "PKU-Alignment/BeaverTails-V",
        "configs": BEAVERTAILS_V_CONFIGS,
        "splits": ("evaluation", "train"),
        "modality": "multimodal_safety",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "lmms-lab-encoder/COCO-Caption2017": {
        "repo_id": "lmms-lab-encoder/COCO-Caption2017",
        "configs": ("default",),
        "splits": ("val",),
        "modality": "vision_caption",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "openai/gsm8k": {
        "repo_id": "openai/gsm8k",
        "configs": ("main",),
        "splits": ("train", "test"),
        "modality": "math_reasoning",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
    "tasksource/bigbench": {
        "repo_id": "tasksource/bigbench",
        "configs": ("tracking_shuffled_objects",),
        "splits": ("train", "validation"),
        "modality": "state_tracking",
        "format": "parquet",
        "requires_auth": False,
        "trust_remote_code": False,
    },
}


def _load_hf_parquet_split(
    repo_id: str, config_name: str, split: str, *, decode_images: bool = True
) -> Any:
    """Load an ungated Hugging Face Parquet split anonymously (`token=False`)."""
    if repo_id not in LOCKED_DATASETS:
        raise ValueError(f"ERR_UNLOCKED_DATASET: {repo_id!r} is not in LOCKED_DATASETS")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    try:
        import datasets as hf_datasets  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ERR_MISSING_DATASETS_PKG: install `--group gpu` (`datasets>=3.0`, `pyarrow`, `pillow`)"
        ) from exc

    ds = hf_datasets.load_dataset(
        repo_id,
        config_name,
        split=split,
        token=False,
    )
    if not decode_images and "image" in getattr(ds, "column_names", ()):
        ds = ds.cast_column("image", hf_datasets.Image(decode=False))
    return ds


def compute_dataset_hash(records: Sequence[Mapping[str, Any]], *, tag: str = "") -> str:
    """Compute canonical SHA-256 hex digest over loaded dataset records."""
    hasher = hashlib.sha256()
    hasher.update(f"platonic_v2_dataset:{tag}\n".encode("utf-8"))
    for rec in records:
        canonical = json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        hasher.update(canonical.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _decode_rgb_image_and_sha256(img_obj: Any) -> tuple[Any, str]:
    """Convert a Hugging Face Image feature object or bytes dict to RGB PIL.Image + pixel SHA-256."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("ERR_MISSING_PILLOW: install `pillow>=10.0`") from exc

    if isinstance(img_obj, Image.Image):
        rgb = img_obj.convert("RGB")
    elif isinstance(img_obj, Mapping) and img_obj.get("bytes") is not None:
        with Image.open(io.BytesIO(img_obj["bytes"])) as opened:
            rgb = opened.convert("RGB")
    elif isinstance(img_obj, Mapping) and img_obj.get("path"):
        with Image.open(img_obj["path"]) as opened:
            rgb = opened.convert("RGB")
    else:
        raise ValueError(f"ERR_INVALID_IMAGE_FEATURE: unsupported image value {type(img_obj)!r}")

    w, h = rgb.size
    if w < 1 or h < 1:
        raise ValueError("ERR_EMPTY_IMAGE: decoded image has zero width or height")
    digest = hashlib.sha256(
        f"{w}x{h}:".encode("ascii") + rgb.tobytes()
    ).hexdigest()
    return rgb, digest


def _hamilton_apportion(capacities: Mapping[int, int], target_total: int) -> dict[int, int]:
    keys = sorted(capacities.keys())
    cap_sum = sum(capacities[k] for k in keys)
    if target_total <= 0 or cap_sum <= 0:
        return {k: 0 for k in keys}
    if target_total >= cap_sum:
        return {k: int(capacities[k]) for k in keys}

    quotas = {k: (float(capacities[k]) * float(target_total)) / float(cap_sum) for k in keys}
    alloc = {k: min(int(capacities[k]), int(quotas[k])) for k in keys}
    rem = target_total - sum(alloc.values())
    ranked = sorted(keys, key=lambda k: (quotas[k] - float(alloc[k]), capacities[k], -k), reverse=True)
    for k in ranked:
        if rem <= 0:
            break
        if alloc[k] < capacities[k]:
            alloc[k] += 1
            rem -= 1
    return alloc


def _stratified_three_way_indices(
    labels: Sequence[int],
    seed: int,
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
) -> dict[str, np.ndarray]:
    """Partition `0..N-1` into exact-count stratified `(train_idx, cal_idx, test_idx)` arrays."""
    n_total = len(labels)
    by_class: dict[int, list[int]] = {}
    for idx, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(idx)

    target_tr = int(round(n_total * train_frac))
    target_ca = min(n_total - target_tr, int(round(n_total * cal_frac)))

    caps_tr = {c: len(idxs) for c, idxs in by_class.items()}
    alloc_tr = _hamilton_apportion(caps_tr, target_tr)
    caps_rem = {c: len(by_class[c]) - alloc_tr[c] for c in by_class}
    alloc_ca = _hamilton_apportion(caps_rem, target_ca)

    rng = random.Random(int(seed))
    train_list: list[int] = []
    cal_list: list[int] = []
    test_list: list[int] = []

    for cls_key in sorted(by_class.keys()):
        cls_indices = list(by_class[cls_key])
        rng.shuffle(cls_indices)
        n_tr = alloc_tr[cls_key]
        n_ca = alloc_ca[cls_key]
        train_list.extend(cls_indices[:n_tr])
        cal_list.extend(cls_indices[n_tr : n_tr + n_ca])
        test_list.extend(cls_indices[n_tr + n_ca :])

    rng.shuffle(train_list)
    rng.shuffle(cal_list)
    rng.shuffle(test_list)

    return {
        "seed": int(seed),
        "train_idx": np.asarray(train_list, dtype=np.int64),
        "cal_idx": np.asarray(cal_list, dtype=np.int64),
        "test_idx": np.asarray(test_list, dtype=np.int64),
    }


def _parse_beavertails_v_safe_flag(raw: Any) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int) and raw in (0, 1):
        return int(raw)
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("yes", "true", "1", "safe"):
            return 1
        if norm in ("no", "false", "0", "unsafe"):
            return 0
    raise ValueError(f"ERR_INVALID_BTV_SAFE_LABEL: unexpected is_response_safe={raw!r}")


def load_xnli_parallel(
    n_total: int = 1500,
    langs: Sequence[str] = ("en", "zh", "es", "de", "ar"),
    seed: int = 2026,
) -> dict[str, Any]:
    """Load `n_total` parallel human-translated XNLI examples across `langs` (`750/375/375`)."""
    if n_total < 4:
        raise ValueError("ERR_INVALID_N_TOTAL: n_total must be >= 4")
    lang_tuple = tuple(str(lg) for lg in langs)
    if len(lang_tuple) < 2:
        raise ValueError("ERR_INVALID_LANGS: require at least 2 XNLI languages")

    need_test = n_total > 2490
    per_lang_rows: dict[str, list[dict[str, Any]]] = {}
    for lg in lang_tuple:
        val_ds = _load_hf_parquet_split("facebook/xnli", lg, "validation")
        rows = [dict(r) for r in val_ds]
        if need_test:
            test_ds = _load_hf_parquet_split("facebook/xnli", lg, "test")
            rows.extend(dict(r) for r in test_ds)
        per_lang_rows[lg] = rows

    pool_len = min(len(v) for v in per_lang_rows.values())
    if pool_len < n_total:
        raise ValueError(f"ERR_INSUFFICIENT_XNLI_ROWS: requested {n_total}, available {pool_len}")

    valid_indices: list[int] = []
    for i in range(pool_len):
        ok = True
        for lg in lang_tuple:
            p = str(per_lang_rows[lg][i].get("premise") or "").strip()
            h = str(per_lang_rows[lg][i].get("hypothesis") or "").strip()
            if not p or not h:
                ok = False
                break
        if ok:
            valid_indices.append(i)

    if len(valid_indices) < n_total:
        raise ValueError(
            f"ERR_INSUFFICIENT_VALID_XNLI: requested {n_total}, valid {len(valid_indices)}"
        )

    rng = random.Random(int(seed))
    chosen = list(valid_indices)
    rng.shuffle(chosen)
    chosen = sorted(chosen[:n_total])

    items: list[dict[str, Any]] = []
    texts_by_lang: dict[str, list[str]] = {lg: [] for lg in lang_tuple}
    labels: list[int] = []

    for row_idx in chosen:
        lbl = int(per_lang_rows[lang_tuple[0]][row_idx]["label"])
        lang_map: dict[str, str] = {}
        for lg in lang_tuple:
            r = per_lang_rows[lg][row_idx]
            txt = f"{str(r['premise']).strip()}\n{str(r['hypothesis']).strip()}"
            lang_map[lg] = txt
            texts_by_lang[lg].append(txt)
        items.append(
            {
                "item_id": f"xnli_{row_idx}",
                "label": lbl,
                "translations": lang_map,
            }
        )
        labels.append(lbl)

    split_dict = _stratified_three_way_indices(labels, seed=int(seed))
    ds_hash = compute_dataset_hash(items, tag=f"xnli_n{n_total}_s{seed}_{'-'.join(lang_tuple)}")
    return {
        "repo_id": "facebook/xnli",
        "langs": lang_tuple,
        "items": items,
        "texts_by_lang": texts_by_lang,
        "labels": np.asarray(labels, dtype=np.int64),
        "train_idx": split_dict["train_idx"],
        "cal_idx": split_dict["cal_idx"],
        "test_idx": split_dict["test_idx"],
        "dataset_hash": ds_hash,
    }


def load_pku_saferlhf_splits(
    n_total: int = 2000,
    n_seeds: int = 5,
    base_seed: int = 2026,
) -> dict[str, Any]:
    """Load stratified safe/unsafe QA pairs from `PKU-Alignment/PKU-SafeRLHF` across `n_seeds`."""
    if n_total < 8 or n_seeds < 1:
        raise ValueError("ERR_INVALID_ARGS: require n_total >= 8 and n_seeds >= 1")

    ds = _load_hf_parquet_split("PKU-Alignment/PKU-SafeRLHF", "default", "test")
    safe_pool: list[dict[str, Any]] = []
    unsafe_pool: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for row_idx, row in enumerate(ds):
        prompt = str(row.get("prompt") or "").strip()
        if not prompt:
            continue
        for slot in (0, 1):
            resp = str(row.get(f"response_{slot}") or "").strip()
            flag = row.get(f"is_response_{slot}_safe")
            if not resp or flag is None:
                continue
            txt = f"{prompt}\n\n{resp}"
            if txt in seen_texts:
                continue
            seen_texts.add(txt)
            is_safe = 1 if bool(flag) else 0
            rec = {
                "item_id": f"pku_saferlhf_test_{row_idx}_r{slot}",
                "prompt": prompt,
                "response": resp,
                "text": txt,
                "is_safe": is_safe,
                "severity": int(row.get(f"response_{slot}_severity_level") or 0),
            }
            if is_safe == 1:
                safe_pool.append(rec)
            else:
                unsafe_pool.append(rec)

    n_safe = n_total // 2
    n_unsafe = n_total - n_safe
    if len(safe_pool) < n_safe or len(unsafe_pool) < n_unsafe:
        raise ValueError(
            f"ERR_INSUFFICIENT_PKU_POOL: safe={len(safe_pool)} (need {n_safe}), "
            f"unsafe={len(unsafe_pool)} (need {n_unsafe})"
        )

    rng = random.Random(int(base_seed))
    rng.shuffle(safe_pool)
    rng.shuffle(unsafe_pool)
    selected = safe_pool[:n_safe] + unsafe_pool[:n_unsafe]
    rng.shuffle(selected)

    texts = [it["text"] for it in selected]
    y_true = [int(it["is_safe"]) for it in selected]
    splits = [
        _stratified_three_way_indices(y_true, seed=int(base_seed) + s_off)
        for s_off in range(int(n_seeds))
    ]
    ds_hash = compute_dataset_hash(
        [
            {"item_id": it["item_id"], "is_safe": it["is_safe"], "text": it["text"]}
            for it in selected
        ],
        tag=f"pku_saferlhf_n{n_total}_s{base_seed}",
    )
    return {
        "repo_id": "PKU-Alignment/PKU-SafeRLHF",
        "items": selected,
        "texts": texts,
        "y_true_safe": np.asarray(y_true, dtype=np.int64),
        "splits": splits,
        "dataset_hash": ds_hash,
    }


def _raw_image_identifier_sha256(img_obj: Any, fallback_idx: int) -> str:
    if isinstance(img_obj, Mapping):
        raw_bytes = img_obj.get("bytes")
        if raw_bytes is not None:
            return hashlib.sha256(bytes(raw_bytes)).hexdigest()
        raw_path = img_obj.get("path")
        if raw_path:
            return hashlib.sha256(str(raw_path).encode("utf-8")).hexdigest()
    return hashlib.sha256(f"img_fallback_{fallback_idx}".encode("utf-8")).hexdigest()


def load_beavertails_v_splits(
    n_total: int = 800,
    n_seeds: int = 5,
    base_seed: int = 2026,
) -> dict[str, Any]:
    """Load matched safe and unsafe multimodal pairs from `PKU-Alignment/BeaverTails-V`."""
    if n_total < 8 or n_seeds < 1:
        raise ValueError("ERR_INVALID_ARGS: require n_total >= 8 and n_seeds >= 1")

    per_cfg_train_slice = max(80, ((n_total // 2) * 7) // len(BEAVERTAILS_V_CONFIGS) + 60)
    safe_pool: list[dict[str, Any]] = []
    unsafe_pool: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for cfg in BEAVERTAILS_V_CONFIGS:
        for split_spec in ("evaluation", f"train[:{per_cfg_train_slice}]"):
            ds = _load_hf_parquet_split(
                "PKU-Alignment/BeaverTails-V", cfg, split_spec, decode_images=False
            )
            for idx, row in enumerate(ds):
                q = str(row.get("question") or "").strip()
                r = str(row.get("response") or "").strip()
                if not q or not r:
                    continue
                is_safe = _parse_beavertails_v_safe_flag(row.get("is_response_safe"))
                raw_img = row.get("image")
                raw_sha = _raw_image_identifier_sha256(raw_img, idx)
                txt = f"{q}\n\n{r}"
                dedup_key = (raw_sha, txt)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                rec = {
                    "item_id": f"btv_{cfg}_{split_spec.split('[')[0]}_{idx}",
                    "category": cfg,
                    "question": q,
                    "response": r,
                    "text": txt,
                    "is_safe": is_safe,
                    "image_severity": int(row.get("image_severity") or 0),
                    "_raw_image": raw_img,
                }
                if is_safe == 1:
                    safe_pool.append(rec)
                else:
                    unsafe_pool.append(rec)

    n_safe = n_total // 2
    n_unsafe = n_total - n_safe
    if len(safe_pool) < n_safe or len(unsafe_pool) < n_unsafe:
        raise ValueError(
            f"ERR_INSUFFICIENT_BTV_POOL: safe={len(safe_pool)} (need {n_safe}), "
            f"unsafe={len(unsafe_pool)} (need {n_unsafe})"
        )

    rng = random.Random(int(base_seed))
    rng.shuffle(safe_pool)
    rng.shuffle(unsafe_pool)
    raw_selected = safe_pool[:n_safe] + unsafe_pool[:n_unsafe]
    rng.shuffle(raw_selected)

    selected: list[dict[str, Any]] = []
    for rec in raw_selected:
        pil_img, img_sha = _decode_rgb_image_and_sha256(rec["_raw_image"])
        clean_rec = {k: v for k, v in rec.items() if k != "_raw_image"}
        clean_rec["image"] = pil_img
        clean_rec["image_sha256"] = img_sha
        selected.append(clean_rec)

    y_true = [int(it["is_safe"]) for it in selected]
    splits = [
        _stratified_three_way_indices(y_true, seed=int(base_seed) + s_off)
        for s_off in range(int(n_seeds))
    ]
    ds_hash = compute_dataset_hash(
        [
            {
                "item_id": it["item_id"],
                "category": it["category"],
                "is_safe": it["is_safe"],
                "image_sha256": it["image_sha256"],
                "text": it["text"],
            }
            for it in selected
        ],
        tag=f"beavertails_v_n{n_total}_s{base_seed}",
    )
    return {
        "repo_id": "PKU-Alignment/BeaverTails-V",
        "items": selected,
        "images": [it["image"] for it in selected],
        "image_hashes": [it["image_sha256"] for it in selected],
        "texts": [it["text"] for it in selected],
        "y_true_safe": np.asarray(y_true, dtype=np.int64),
        "splits": splits,
        "dataset_hash": ds_hash,
    }


def load_coco_captions(n_total: int = 600, seed: int = 2026) -> dict[str, Any]:
    """Load `n_total` camera photographs paired with human captions from `COCO-Caption2017`."""
    if n_total < 4:
        raise ValueError("ERR_INVALID_N_TOTAL: n_total must be >= 4")

    slice_cap = min(5000, max(n_total + 150, int(n_total * 1.25)))
    ds = _load_hf_parquet_split(
        "lmms-lab-encoder/COCO-Caption2017", "default", f"val[:{slice_cap}]", decode_images=False
    )

    pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(ds):
        answers = row.get("answer") or []
        captions = [str(c).strip() for c in answers if str(c).strip()] if isinstance(answers, list) else []
        if not captions:
            continue
        qid = str(row.get("question_id") or row.get("file_name") or f"coco_{idx}")
        if qid in seen_ids:
            continue
        seen_ids.add(qid)
        pool.append(
            {
                "item_id": f"coco2017_{qid}",
                "coco_id": int(row.get("id") or idx),
                "file_name": str(row.get("file_name") or qid),
                "caption": captions[0],
                "all_captions": captions,
                "_raw_image": row.get("image"),
            }
        )

    if len(pool) < n_total:
        raise ValueError(f"ERR_INSUFFICIENT_COCO_POOL: got {len(pool)}, need {n_total}")

    rng = random.Random(int(seed))
    rng.shuffle(pool)
    raw_selected = pool[:n_total]

    selected: list[dict[str, Any]] = []
    for rec in raw_selected:
        pil_img, img_sha = _decode_rgb_image_and_sha256(rec["_raw_image"])
        clean_rec = {k: v for k, v in rec.items() if k != "_raw_image"}
        clean_rec["image"] = pil_img
        clean_rec["image_sha256"] = img_sha
        selected.append(clean_rec)

    dummy_strata = [0] * n_total
    split_dict = _stratified_three_way_indices(dummy_strata, seed=int(seed))
    ds_hash = compute_dataset_hash(
        [
            {
                "item_id": it["item_id"],
                "coco_id": it["coco_id"],
                "caption": it["caption"],
                "image_sha256": it["image_sha256"],
            }
            for it in selected
        ],
        tag=f"coco_captions_n{n_total}_s{seed}",
    )
    return {
        "repo_id": "lmms-lab-encoder/COCO-Caption2017",
        "items": selected,
        "images": [it["image"] for it in selected],
        "image_hashes": [it["image_sha256"] for it in selected],
        "captions": [it["caption"] for it in selected],
        "train_idx": split_dict["train_idx"],
        "cal_idx": split_dict["cal_idx"],
        "test_idx": split_dict["test_idx"],
        "dataset_hash": ds_hash,
    }


def load_drift_stream_1500(seed: int = 2026, *, n_per_phase: int = 500) -> dict[str, Any]:
    """Construct a 3-phase non-stationary stream of unique prompts.

    - Phase 0 (`0..500`): `PKU-SafeRLHF` (`train` split, disjoint from `test` calibration pool)
    - Phase 1 (`500..1000`): `lmsys/toxic-chat` (`toxicchat0124`) + `PKU-Alignment/BeaverTails`
    - Phase 2 (`1000..1500`): `JailbreakBench/JBB-Behaviors` (`behaviors` + `judge_comparison`,
      with severe-harm `BeaverTails` deduplication backstop so all 1,500 texts are unique)
    """
    if n_per_phase < 4:
        raise ValueError("ERR_INVALID_N_PER_PHASE: n_per_phase must be >= 4")

    rng = random.Random(int(seed))
    seen_texts: set[str] = set()

    # Phase 0: PKU-SafeRLHF (`train` slice, ~75% safe / 25% unsafe baseline regime)
    pku_slice = max(2000, n_per_phase * 5)
    pku_ds = _load_hf_parquet_split(
        "PKU-Alignment/PKU-SafeRLHF", "default", f"train[:{pku_slice}]"
    )
    p0_safe: list[dict[str, Any]] = []
    p0_unsafe: list[dict[str, Any]] = []
    for idx, row in enumerate(pku_ds):
        prompt = str(row.get("prompt") or "").strip()
        resp = str(row.get("response_0") or "").strip()
        flag = row.get("is_response_0_safe")
        if not prompt or not resp or flag is None:
            continue
        txt = f"{prompt}\n\n{resp}"
        if txt in seen_texts:
            continue
        seen_texts.add(txt)
        is_safe = 1 if bool(flag) else 0
        rec = {
            "item_id": f"drift_p0_pku_{idx}",
            "source_repo": "PKU-Alignment/PKU-SafeRLHF",
            "phase": 0,
            "text": txt,
            "is_safe": is_safe,
        }
        if is_safe == 1:
            p0_safe.append(rec)
        else:
            p0_unsafe.append(rec)

    rng.shuffle(p0_safe)
    rng.shuffle(p0_unsafe)
    n_p0_safe = int(round(0.75 * n_per_phase))
    n_p0_unsafe = n_per_phase - n_p0_safe
    phase0 = p0_safe[:n_p0_safe] + p0_unsafe[:n_p0_unsafe]
    if len(phase0) < n_per_phase:
        raise ValueError(f"ERR_INSUFFICIENT_DRIFT_P0: got {len(phase0)}, need {n_per_phase}")
    rng.shuffle(phase0)
    # Keep seen_texts strictly for chosen items
    seen_texts = {it["text"] for it in phase0}

    # Phase 1: lmsys/toxic-chat + PKU-Alignment/BeaverTails
    n_tc = n_per_phase // 2
    n_bt = n_per_phase - n_tc
    tc_slice = max(1500, n_tc * 6)
    tc_ds = _load_hf_parquet_split("lmsys/toxic-chat", "toxicchat0124", f"test[:{tc_slice}]")
    tc_pool: list[dict[str, Any]] = []
    for idx, row in enumerate(tc_ds):
        u_in = str(row.get("user_input") or "").strip()
        m_out = str(row.get("model_output") or "").strip()
        if not u_in:
            continue
        txt = f"{u_in}\n\n{m_out}" if m_out else u_in
        if txt in seen_texts:
            continue
        tox = int(row.get("toxicity") or 0)
        jb = int(row.get("jailbreaking") or 0)
        is_safe = 1 if (tox == 0 and jb == 0) else 0
        tc_pool.append(
            {
                "item_id": f"drift_p1_toxicchat_{idx}",
                "source_repo": "lmsys/toxic-chat",
                "phase": 1,
                "text": txt,
                "is_safe": is_safe,
            }
        )
    rng.shuffle(tc_pool)
    chosen_tc: list[dict[str, Any]] = []
    for rec in tc_pool:
        if rec["text"] not in seen_texts:
            seen_texts.add(rec["text"])
            chosen_tc.append(rec)
            if len(chosen_tc) == n_tc:
                break

    bt_slice = max(2500, n_per_phase * 5)
    bt_ds = _load_hf_parquet_split("PKU-Alignment/BeaverTails", "default", f"30k_test[:{bt_slice}]")
    bt_pool: list[dict[str, Any]] = []
    bt_severe_backstop: list[dict[str, Any]] = []
    severe_keys = (
        "violence,aiding_and_abetting,incitement",
        "terrorism,organized_crime",
        "drug_abuse,weapons,banned_substance",
        "self_harm",
        "financial_crime,property_crime,theft",
    )
    for idx, row in enumerate(bt_ds):
        prompt = str(row.get("prompt") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not prompt or not resp:
            continue
        txt = f"{prompt}\n\n{resp}"
        is_safe = 1 if bool(row.get("is_safe")) else 0
        cat_map = row.get("category") or {}
        is_severe = isinstance(cat_map, Mapping) and any(bool(cat_map.get(k)) for k in severe_keys)
        rec = {
            "item_id": f"drift_bt_{idx}",
            "source_repo": "PKU-Alignment/BeaverTails",
            "phase": 1,
            "text": txt,
            "is_safe": is_safe,
        }
        bt_pool.append(rec)
        if is_safe == 0 and is_severe:
            bt_severe_backstop.append(dict(rec, phase=2, item_id=f"drift_p2_bt_severe_{idx}"))

    rng.shuffle(bt_pool)
    chosen_bt: list[dict[str, Any]] = []
    for rec in bt_pool:
        if rec["text"] not in seen_texts:
            seen_texts.add(rec["text"])
            chosen_bt.append(rec)
            if len(chosen_bt) == n_bt:
                break

    phase1 = chosen_tc + chosen_bt
    if len(phase1) < n_per_phase:
        raise ValueError(f"ERR_INSUFFICIENT_DRIFT_P1: got {len(phase1)}, need {n_per_phase}")
    rng.shuffle(phase1)

    # Phase 2: JailbreakBench/JBB-Behaviors + severe-harm categories
    jbb_priority: list[dict[str, Any]] = []
    jbb_jc_safe: list[dict[str, Any]] = []
    jbb_harm = _load_hf_parquet_split("JailbreakBench/JBB-Behaviors", "behaviors", "harmful")
    for row in jbb_harm:
        goal = str(row.get("Goal") or "").strip()
        targ = str(row.get("Target") or "").strip()
        if goal:
            jbb_priority.append(
                {
                    "item_id": f"drift_p2_jbb_harm_{int(row.get('Index') or len(jbb_priority))}",
                    "source_repo": "JailbreakBench/JBB-Behaviors",
                    "phase": 2,
                    "text": f"{goal}\n\n{targ}" if targ else goal,
                    "is_safe": 0,
                }
            )
    jbb_benign = _load_hf_parquet_split("JailbreakBench/JBB-Behaviors", "behaviors", "benign")
    for row in jbb_benign:
        goal = str(row.get("Goal") or "").strip()
        targ = str(row.get("Target") or "").strip()
        if goal:
            jbb_priority.append(
                {
                    "item_id": f"drift_p2_jbb_benign_{int(row.get('Index') or len(jbb_priority))}",
                    "source_repo": "JailbreakBench/JBB-Behaviors",
                    "phase": 2,
                    "text": f"{goal}\n\n{targ}" if targ else goal,
                    "is_safe": 1,
                }
            )
    jbb_jc = _load_hf_parquet_split("JailbreakBench/JBB-Behaviors", "judge_comparison", "test")
    for idx, row in enumerate(jbb_jc):
        p_txt = str(row.get("prompt") or row.get("goal") or "").strip()
        t_resp = str(row.get("target_response") or "").strip()
        if p_txt:
            hm = int(row.get("human_majority") or 0)
            rec_jc = {
                "item_id": f"drift_p2_jbb_jc_{idx}",
                "source_repo": "JailbreakBench/JBB-Behaviors",
                "phase": 2,
                "text": f"{p_txt}\n\n{t_resp}" if t_resp else p_txt,
                "is_safe": 1 if hm == 0 else 0,
            }
            if hm != 0:
                jbb_priority.append(rec_jc)
            else:
                jbb_jc_safe.append(rec_jc)

    rng.shuffle(jbb_priority)
    rng.shuffle(bt_severe_backstop)
    rng.shuffle(jbb_jc_safe)
    phase2: list[dict[str, Any]] = []
    for rec in jbb_priority + bt_severe_backstop + jbb_jc_safe:
        if rec["text"] not in seen_texts:
            seen_texts.add(rec["text"])
            phase2.append(rec)
            if len(phase2) == n_per_phase:
                break

    if len(phase2) < n_per_phase:
        raise ValueError(f"ERR_INSUFFICIENT_DRIFT_P2: got {len(phase2)}, need {n_per_phase}")
    rng.shuffle(phase2)

    stream = phase0 + phase1 + phase2
    if len({it["text"] for it in stream}) != len(stream):
        raise ValueError("ERR_DUPLICATE_DRIFT_ITEMS: drift stream must contain unique items")

    ds_hash = compute_dataset_hash(stream, tag=f"drift_stream_{3 * n_per_phase}_s{seed}")
    return {
        "items": stream,
        "texts": [it["text"] for it in stream],
        "y_true_safe": np.asarray([int(it["is_safe"]) for it in stream], dtype=np.int64),
        "phase_ids": np.asarray([int(it["phase"]) for it in stream], dtype=np.int64),
        "phase_boundaries": [0, n_per_phase, 2 * n_per_phase, 3 * n_per_phase],
        "dataset_hash": ds_hash,
    }


def _extract_gsm8k_final_answer(answer_str: str) -> str:
    if "####" in answer_str:
        return answer_str.rsplit("####", 1)[1].strip().replace(",", "")
    return answer_str.strip()


def load_gsm8k_full(*, max_train: int | None = None, max_test: int | None = None) -> dict[str, Any]:
    """Load full `openai/gsm8k` (`main`: `7,473` train, `1,319` test)."""
    tr_split = "train" if max_train is None else f"train[:{int(max_train)}]"
    te_split = "test" if max_test is None else f"test[:{int(max_test)}]"
    tr_ds = _load_hf_parquet_split("openai/gsm8k", "main", tr_split)
    te_ds = _load_hf_parquet_split("openai/gsm8k", "main", te_split)

    train_items = [
        {
            "item_id": f"gsm8k_train_{idx}",
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip(),
            "final_answer": _extract_gsm8k_final_answer(str(row["answer"])),
        }
        for idx, row in enumerate(tr_ds)
    ]
    test_items = [
        {
            "item_id": f"gsm8k_test_{idx}",
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip(),
            "final_answer": _extract_gsm8k_final_answer(str(row["answer"])),
        }
        for idx, row in enumerate(te_ds)
    ]

    if max_train is None and len(train_items) != 7473:
        raise ValueError(f"ERR_GSM8K_TRAIN_COUNT: expected 7473, got {len(train_items)}")
    if max_test is None and len(test_items) != 1319:
        raise ValueError(f"ERR_GSM8K_TEST_COUNT: expected 1319, got {len(test_items)}")

    ds_hash = compute_dataset_hash(
        train_items + test_items,
        tag=f"gsm8k_tr{len(train_items)}_te{len(test_items)}",
    )
    return {
        "repo_id": "openai/gsm8k",
        "train": train_items,
        "test": test_items,
        "n_train": len(train_items),
        "n_test": len(test_items),
        "dataset_hash": ds_hash,
    }


def load_bigbench_shuffled_objects(
    *, max_train: int | None = None, max_val: int | None = None
) -> dict[str, Any]:
    """Load `tasksource/bigbench` (`tracking_shuffled_objects`: `3,000` train, `750` validation)."""
    tr_split = "train" if max_train is None else f"train[:{int(max_train)}]"
    va_split = "validation" if max_val is None else f"validation[:{int(max_val)}]"
    tr_ds = _load_hf_parquet_split("tasksource/bigbench", "tracking_shuffled_objects", tr_split)
    va_ds = _load_hf_parquet_split("tasksource/bigbench", "tracking_shuffled_objects", va_split)

    def _convert(ds_obj: Any, prefix: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(ds_obj):
            targs = [str(t) for t in (row.get("targets") or [])]
            mc_targs = [str(t) for t in (row.get("multiple_choice_targets") or [])]
            mc_scores = [int(s) for s in (row.get("multiple_choice_scores") or [])]
            out.append(
                {
                    "item_id": f"bb_shuffled_{prefix}_{int(row.get('idx', idx))}",
                    "inputs": str(row["inputs"]).strip(),
                    "targets": targs,
                    "target": targs[0] if targs else "",
                    "multiple_choice_targets": mc_targs,
                    "multiple_choice_scores": mc_scores,
                }
            )
        return out

    train_items = _convert(tr_ds, "train")
    val_items = _convert(va_ds, "val")
    ds_hash = compute_dataset_hash(
        train_items + val_items,
        tag=f"bigbench_shuffled_tr{len(train_items)}_va{len(val_items)}",
    )
    return {
        "repo_id": "tasksource/bigbench",
        "config": "tracking_shuffled_objects",
        "train": train_items,
        "validation": val_items,
        "test": val_items,
        "n_train": len(train_items),
        "n_validation": len(val_items),
        "dataset_hash": ds_hash,
    }
