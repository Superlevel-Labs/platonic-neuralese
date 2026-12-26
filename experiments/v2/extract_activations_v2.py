"""Single-pass LLM & Vision depth activation extractor with left-pad canary verification,
automatic `batch_size=1` fallback, atomic `.npz` shard caching, and TF-IDF+SVD lexical controls.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from platonic.stats_and_provenance import (
    build_cache_sidecar_provenance,
    inspect_loaded_cache_provenance,
)

DEFAULT_CACHE_DIR: Path = REPO_ROOT / "experiments" / "v2" / ".cache"

_VALID_DTYPE_NAMES: frozenset[str] = frozenset({"float32", "bfloat16", "float16", "float64"})


def _resolve_dtype_name(device: str | None, dtype: str | None) -> str:
    if dtype is not None:
        clean = str(dtype).replace("torch.", "").strip()
        if clean not in _VALID_DTYPE_NAMES:
            raise ValueError(f"ERR_INVALID_DTYPE: unsupported dtype {dtype!r}")
        return clean
    try:
        import torch  # type: ignore[import-not-found]

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if resolved_device.startswith("cuda") and torch.cuda.is_bf16_supported():
            return "bfloat16"
        return "float32"
    except ImportError:
        if device is not None and str(device).startswith("cuda"):
            return "bfloat16"
        return "float32"


def compute_left_pad_position_ids(attention_mask: Any) -> np.ndarray:
    """Compute RoPE-aligned position_ids `(cumsum(attention_mask) - 1).clamp(min=0)` for left padding."""
    attn = (np.asarray(attention_mask, dtype=np.int64) > 0).astype(np.int64)
    if attn.ndim != 2:
        raise ValueError("ERR_INVALID_ATTENTION_MASK: expected 2D attention_mask")
    return np.maximum(0, np.cumsum(attn, axis=-1) - 1)


def model_accepts_position_ids(forward_fn: Callable[..., Any]) -> bool:
    """Return True if `forward_fn` accepts `position_ids` explicitly or via `**kwargs`."""
    try:
        sig = inspect.signature(forward_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == "position_ids" or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def resolve_depth_layer_indices(
    num_hidden_layers: int,
    depth_fracs: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[float, int]:
    """Map normalized depth fractions in `[0.0, 1.0]` to `hidden_states` tuple indices `0..L`.

    Index `0` is explicitly Layer `0` (input token or vision patch embeddings).
    """
    if isinstance(num_hidden_layers, bool) or int(num_hidden_layers) < 1:
        raise ValueError(f"ERR_INVALID_NUM_LAYERS: num_hidden_layers={num_hidden_layers!r}")
    L = int(num_hidden_layers)
    out: dict[float, int] = {}
    for raw_f in depth_fracs:
        f = float(raw_f)
        if not np.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"ERR_INVALID_DEPTH_FRAC: {raw_f!r} outside [0.0, 1.0]")
        idx = int(round(f * L))
        idx = max(0, min(L, idx))
        out[f] = idx
    return out


def build_content_mask(
    input_ids: Any,
    attention_mask: Any,
    *,
    eos_token_id: int | None = None,
) -> np.ndarray:
    """Build boolean/int64 mask (`1` = real content token, `0` = padding or trailing EOS).

    Keeps at least 1 active token per row whenever `attention_mask` has >= 1 attended token,
    and produces identical content selections under left-padding vs unpadded `batch_size=1`.
    """
    ids_np = np.asarray(input_ids, dtype=np.int64)
    attn_np = np.asarray(attention_mask, dtype=np.int64)
    if ids_np.ndim != 2 or attn_np.ndim != 2 or ids_np.shape != attn_np.shape:
        raise ValueError("ERR_INVALID_TOKEN_MASK_SHAPE: expected matching 2D input_ids and attention_mask")

    mask = (attn_np > 0).astype(np.int64)
    if eos_token_id is not None:
        eos_id = int(eos_token_id)
        for row_idx in range(mask.shape[0]):
            active_pos = np.flatnonzero(mask[row_idx] > 0)
            if active_pos.size > 1:
                last_pos = int(active_pos[-1])
                if int(ids_np[row_idx, last_pos]) == eos_id:
                    mask[row_idx, last_pos] = 0
    return mask


def pool_content_hidden_states(
    hidden_states: Any,
    content_mask: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `float32` content-masked `(mean_pooled, last_token)` arrays from `(B, S, D)` states."""
    h_np = np.asarray(hidden_states, dtype=np.float32)
    m_np = np.asarray(content_mask, dtype=np.int64)
    if h_np.ndim != 3:
        raise ValueError(f"ERR_INVALID_HIDDEN_NDIM: expected 3D (B, S, D), got {h_np.ndim}D")
    if m_np.ndim != 2 or m_np.shape != h_np.shape[:2]:
        raise ValueError(
            f"ERR_MASK_SHAPE_MISMATCH: hidden shape {h_np.shape[:2]} vs mask shape {m_np.shape}"
        )

    counts = np.sum(m_np > 0, axis=1)
    if np.any(counts < 1):
        raise ValueError("ERR_EMPTY_CONTENT_MASK: every sequence must have >= 1 content token")

    mask_f32 = (m_np > 0).astype(np.float32)[:, :, None]
    summed = np.sum(h_np * mask_f32, axis=1, dtype=np.float64)
    mean_pooled = (summed / counts[:, None].astype(np.float64)).astype(np.float32)

    batch_n, _, dim = h_np.shape
    last_token = np.empty((batch_n, dim), dtype=np.float32)
    for b_idx in range(batch_n):
        active_indices = np.flatnonzero(m_np[b_idx] > 0)
        last_pos = int(active_indices[-1])
        last_token[b_idx] = h_np[b_idx, last_pos]

    return mean_pooled, last_token


def _max_relative_l2_error(
    batched_out: Mapping[str, Mapping[float, np.ndarray]],
    single_out: Mapping[str, Mapping[float, np.ndarray]],
    depth_fracs: Sequence[float],
) -> float:
    max_err = 0.0
    for pool_key in ("mean_pooled", "last_token"):
        if pool_key not in batched_out or pool_key not in single_out:
            continue
        for frac in depth_fracs:
            b_arr = np.asarray(batched_out[pool_key][frac], dtype=np.float64)
            s_arr = np.asarray(single_out[pool_key][frac], dtype=np.float64)
            diff_norms = np.linalg.norm(b_arr - s_arr, axis=1)
            ref_norms = np.maximum(np.linalg.norm(s_arr, axis=1), 1e-12)
            rel = float(np.max(diff_norms / ref_norms)) if diff_norms.size > 0 else 0.0
            if rel > max_err:
                max_err = rel
    return float(max_err)


def _hash_texts(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(f"n={len(texts)}\n".encode("utf-8"))
    for t in texts:
        b = t.encode("utf-8")
        h.update(f"{len(b)}:".encode("ascii"))
        h.update(b)
        h.update(b"\n")
    return h.hexdigest()


def _hash_images(images: Sequence[Any], image_hashes: Sequence[str] | None) -> str:
    if image_hashes is not None:
        if len(image_hashes) != len(images):
            raise ValueError("ERR_IMAGE_HASH_LEN: image_hashes length must match images")
        return _hash_texts([str(x) for x in image_hashes])

    h = hashlib.sha256()
    h.update(f"n_img={len(images)}\n".encode("utf-8"))
    for img in images:
        if hasattr(img, "convert") and hasattr(img, "tobytes"):
            rgb = img.convert("RGB")
            w, ht = rgb.size
            h.update(f"{w}x{ht}:".encode("ascii"))
            h.update(hashlib.sha256(rgb.tobytes()).digest())
        else:
            arr = np.asarray(img, dtype=np.float32)
            h.update(str(arr.shape).encode("ascii"))
            h.update(hashlib.sha256(arr.tobytes()).digest())
    return h.hexdigest()


def _depth_npz_key(pool_kind: str, frac: float) -> str:
    return f"{pool_kind}__d_{frac:.4f}".replace(".", "p")


def _current_extractor_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _try_load_cached_shard(
    shard_npz: Path,
    shard_meta: Path,
    depth_fracs: tuple[float, ...],
    expected_n: int,
    *,
    allow_legacy_cache: bool = False,
) -> dict[str, Any] | None:
    if not (shard_npz.is_file() and shard_meta.is_file()):
        return None
    try:
        meta = json.loads(shard_meta.read_text(encoding="utf-8"))
        if not isinstance(meta, Mapping):
            return None
        mean_map: dict[float, np.ndarray] = {}
        last_map: dict[float, np.ndarray] = {}
        with np.load(shard_npz, allow_pickle=False) as data:
            for frac in depth_fracs:
                mk = _depth_npz_key("mean_pooled", frac)
                lk = _depth_npz_key("last_token", frac)
                if mk not in data or lk not in data:
                    return None
                m_arr = np.asarray(data[mk], dtype=np.float32)
                l_arr = np.asarray(data[lk], dtype=np.float32)
                if m_arr.shape[0] != expected_n or l_arr.shape[0] != expected_n:
                    return None
                mean_map[frac] = m_arr
                last_map[frac] = l_arr
    except Exception:
        return None

    reuse_rec = inspect_loaded_cache_provenance(
        shard_npz.name,
        shard_npz,
        meta.get("cache_provenance"),
        current_script_sha256=_current_extractor_sha256(),
        allow_legacy_or_cross_version=bool(allow_legacy_cache),
    )
    meta_out = dict(meta)
    meta_out["from_cache"] = True
    meta_out["cache_reuse_record"] = reuse_rec
    return {
        "mean_pooled": mean_map,
        "last_token": last_map,
        "metadata": meta_out,
    }


def _save_cached_shard_atomic(
    shard_npz: Path,
    shard_meta: Path,
    mean_map: Mapping[float, np.ndarray],
    last_map: Mapping[float, np.ndarray],
    metadata: Mapping[str, Any],
) -> None:
    shard_npz.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    tmp_npz = shard_npz.with_name(f".{shard_npz.name}.tmp.{pid}")
    tmp_meta = shard_meta.with_name(f".{shard_meta.name}.tmp.{pid}")

    arrays_to_save: dict[str, np.ndarray] = {}
    for frac, arr in mean_map.items():
        arrays_to_save[_depth_npz_key("mean_pooled", frac)] = np.asarray(arr, dtype=np.float32)
    for frac, arr in last_map.items():
        arrays_to_save[_depth_npz_key("last_token", frac)] = np.asarray(arr, dtype=np.float32)

    try:
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **arrays_to_save)  # type: ignore[arg-type]
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_npz, shard_npz)

        meta_bytes = (json.dumps(dict(metadata), indent=2, sort_keys=True) + "\n").encode("utf-8")
        with open(tmp_meta, "wb") as mfh:
            mfh.write(meta_bytes)
            mfh.flush()
            os.fsync(mfh.fileno())
        os.replace(tmp_meta, shard_meta)
    finally:
        for leftover in (tmp_npz, tmp_meta):
            if leftover.exists():
                try:
                    leftover.unlink()
                except OSError:
                    pass


def _run_chunked_runner(
    items: Sequence[Any],
    depth_fracs: tuple[float, ...],
    eff_batch_size: int,
    is_unpadded_single: bool,
    runner_fn: Callable[[list[Any], tuple[float, ...], bool], dict[str, Any]],
) -> dict[str, dict[float, np.ndarray]]:
    mean_chunks: dict[float, list[np.ndarray]] = {f: [] for f in depth_fracs}
    last_chunks: dict[float, list[np.ndarray]] = {f: [] for f in depth_fracs}
    step = 1 if is_unpadded_single else max(1, int(eff_batch_size))

    for start in range(0, len(items), step):
        batch = list(items[start : start + step])
        chunk_out = runner_fn(batch, depth_fracs, is_unpadded_single)
        for f in depth_fracs:
            mean_chunks[f].append(np.asarray(chunk_out["mean_pooled"][f], dtype=np.float32))
            last_chunks[f].append(np.asarray(chunk_out["last_token"][f], dtype=np.float32))

    return {
        "mean_pooled": {f: np.concatenate(mean_chunks[f], axis=0) for f in depth_fracs},
        "last_token": {f: np.concatenate(last_chunks[f], axis=0) for f in depth_fracs},
    }


def _build_hf_llm_runner(
    model_id: str,
    *,
    random_init: bool,
    max_length: int,
    seed: int,
    device: str | None,
    dtype: str | None,
) -> tuple[Callable[[list[str], tuple[float, ...], bool], dict[str, Any]], dict[str, Any]]:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoConfig,
            AutoModel,
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "ERR_MISSING_GPU_DEPS: install `--group gpu` (`torch`, `transformers`, `accelerate`)"
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolved_dtype_name = _resolve_dtype_name(resolved_device, dtype)
    torch_dtype = getattr(torch, resolved_dtype_name)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=False)
    added_pad_token = False
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_pad_token = True
    tokenizer.padding_side = "left"

    if random_init:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        cfg = AutoConfig.from_pretrained(model_id, token=False)
        try:
            model = AutoModel.from_config(cfg, torch_dtype=torch_dtype)
        except Exception:
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch_dtype)
        if added_pad_token and hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
        model.to(resolved_device)
    else:
        use_auto_map = resolved_device.startswith("cuda") and torch.cuda.device_count() > 1
        load_kw: dict[str, Any] = {
            "token": False,
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": True,
        }
        if use_auto_map:
            load_kw["device_map"] = "auto"
        try:
            model = AutoModel.from_pretrained(model_id, **load_kw)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
        if added_pad_token and hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
        if not use_auto_map:
            model.to(resolved_device)

    model.eval()
    num_layers = int(getattr(model.config, "num_hidden_layers"))
    hidden_size = int(getattr(model.config, "hidden_size"))
    input_device = next(model.parameters()).device
    accepts_pos_ids = model_accepts_position_ids(model.forward)

    def _runner(
        batch_texts: list[str],
        depth_fracs: tuple[float, ...],
        is_unpadded_single: bool,
    ) -> dict[str, Any]:
        layer_map = resolve_depth_layer_indices(num_layers, depth_fracs)
        enc = tokenizer(
            batch_texts,
            padding=False if is_unpadded_single else True,
            truncation=True,
            max_length=int(max_length),
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(input_device)
        attention_mask = enc["attention_mask"].to(input_device)
        fwd_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "use_cache": False,
        }
        if not is_unpadded_single and accepts_pos_ids:
            fwd_kwargs["position_ids"] = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            outputs = model(**fwd_kwargs)
        hs_tuple = outputs.hidden_states
        c_mask = build_content_mask(
            enc["input_ids"].cpu().numpy(),
            enc["attention_mask"].cpu().numpy(),
            eos_token_id=tokenizer.eos_token_id,
        )
        mean_by_d: dict[float, np.ndarray] = {}
        last_by_d: dict[float, np.ndarray] = {}
        for frac, l_idx in layer_map.items():
            h_layer = hs_tuple[l_idx].detach().to(torch.float32).cpu().numpy()
            m_pool, l_pool = pool_content_hidden_states(h_layer, c_mask)
            mean_by_d[frac] = m_pool
            last_by_d[frac] = l_pool
        return {"mean_pooled": mean_by_d, "last_token": last_by_d}

    info = {
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "dtype": resolved_dtype_name,
        "device": str(resolved_device),
    }
    return _runner, info


def extract_llm_depth_activations(
    model_id: str,
    texts: list[str],
    depth_fracs: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    *,
    random_init: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 16,
    max_length: int = 256,
    seed: int = 2026,
    canary_size: int = 16,
    canary_tol: float = 1e-3,
    device: str | None = None,
    dtype: str | None = None,
    allow_legacy_cache: bool = False,
    _runner: Callable[[list[str], tuple[float, ...], bool], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract content-masked `float32` hidden states across `depth_fracs` (including Layer `0.0`).

    Verifies `rel_l2_diff <= canary_tol` (`1e-3`) on a 16-item unpadded `batch_size=1` canary and
    falls back automatically to `batch_size=1` across all items if exceeded.
    """
    if not texts:
        raise ValueError("ERR_EMPTY_TEXTS: texts must contain at least 1 string")
    if batch_size < 1 or max_length < 2 or canary_size < 1:
        raise ValueError("ERR_INVALID_EXTRACTOR_CONFIG: invalid batch_size, max_length, or canary_size")
    frac_tuple = tuple(float(f) for f in depth_fracs)
    for f in frac_tuple:
        if not np.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"ERR_INVALID_DEPTH_FRAC: {f!r} outside [0.0, 1.0]")

    resolved_dtype = _resolve_dtype_name(device, dtype)
    texts_sha256 = _hash_texts(texts)
    cache_key_payload = json.dumps(
        {
            "modality": "llm",
            "model_id": model_id,
            "dtype": resolved_dtype,
            "random_init": bool(random_init),
            "seed": int(seed) if random_init else 0,
            "max_length": int(max_length),
            "depth_fracs": list(frac_tuple),
            "texts_sha256": texts_sha256,
            "n_items": len(texts),
        },
        sort_keys=True,
    )
    shard_id = hashlib.sha256(cache_key_payload.encode("utf-8")).hexdigest()[:24]
    safe_slug = "".join(c if c.isalnum() else "_" for c in model_id)[:40]
    init_tag = f"rand{seed}" if random_init else "pretrained"
    cdir = Path(cache_dir)
    shard_npz = cdir / f"llm_{safe_slug}_{init_tag}_{shard_id}.npz"
    shard_meta = cdir / f"llm_{safe_slug}_{init_tag}_{shard_id}.json"

    cached = _try_load_cached_shard(
        shard_npz,
        shard_meta,
        frac_tuple,
        len(texts),
        allow_legacy_cache=bool(allow_legacy_cache),
    )
    if cached is not None:
        return cached

    model_info: dict[str, Any] = {}
    if _runner is None:
        runner_fn, model_info = _build_hf_llm_runner(
            model_id,
            random_init=random_init,
            max_length=max_length,
            seed=seed,
            device=device,
            dtype=dtype,
        )
    else:
        runner_fn = _runner

    eff_batch = int(batch_size)
    n_canary = min(int(canary_size), len(texts))

    if eff_batch == 1 or len(texts) == 1:
        canary_max_rel_l2 = 0.0
        used_fallback = False
        extracted = _run_chunked_runner(texts, frac_tuple, 1, True, runner_fn)
    else:
        canary_slice = list(texts[:n_canary])
        canary_batched = _run_chunked_runner(canary_slice, frac_tuple, eff_batch, False, runner_fn)
        canary_single = _run_chunked_runner(canary_slice, frac_tuple, 1, True, runner_fn)
        canary_max_rel_l2 = _max_relative_l2_error(canary_batched, canary_single, frac_tuple)

        if canary_max_rel_l2 > float(canary_tol):
            used_fallback = True
            if len(texts) == n_canary:
                extracted = canary_single
            else:
                rest_single = _run_chunked_runner(
                    list(texts[n_canary:]), frac_tuple, 1, True, runner_fn
                )
                extracted = {
                    "mean_pooled": {
                        f: np.concatenate(
                            [canary_single["mean_pooled"][f], rest_single["mean_pooled"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                    "last_token": {
                        f: np.concatenate(
                            [canary_single["last_token"][f], rest_single["last_token"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                }
        else:
            used_fallback = False
            if len(texts) == n_canary:
                extracted = canary_batched
            else:
                rest_batched = _run_chunked_runner(
                    list(texts[n_canary:]), frac_tuple, eff_batch, False, runner_fn
                )
                extracted = {
                    "mean_pooled": {
                        f: np.concatenate(
                            [canary_batched["mean_pooled"][f], rest_batched["mean_pooled"][f]],
                            axis=0,
                        )
                        for f in frac_tuple
                    },
                    "last_token": {
                        f: np.concatenate(
                            [canary_batched["last_token"][f], rest_batched["last_token"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                }

    metadata: dict[str, Any] = {
        "modality": "llm",
        "model_id": model_id,
        "dtype": resolved_dtype,
        "random_init": bool(random_init),
        "seed": int(seed),
        "n_items": len(texts),
        "depth_fracs": list(frac_tuple),
        "requested_batch_size": eff_batch,
        "canary_size": n_canary,
        "canary_tol": float(canary_tol),
        "canary_max_rel_l2": float(canary_max_rel_l2),
        "used_batch_size_1_fallback": bool(used_fallback),
        "texts_sha256": texts_sha256,
        "from_cache": False,
        "cache_provenance": build_cache_sidecar_provenance(Path(__file__), repo_root=REPO_ROOT),
        **model_info,
    }
    _save_cached_shard_atomic(
        shard_npz,
        shard_meta,
        extracted["mean_pooled"],
        extracted["last_token"],
        metadata,
    )
    return {
        "mean_pooled": extracted["mean_pooled"],
        "last_token": extracted["last_token"],
        "metadata": metadata,
    }


def _build_hf_vision_runner(
    model_id: str,
    *,
    random_init: bool,
    seed: int,
    device: str | None,
    dtype: str | None,
) -> tuple[Callable[[list[Any], tuple[float, ...], bool], dict[str, Any]], dict[str, Any]]:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoConfig, AutoImageProcessor, AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ERR_MISSING_GPU_DEPS: install `--group gpu` (`torch`, `transformers`, `pillow`)"
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolved_dtype_name = _resolve_dtype_name(resolved_device, dtype)
    torch_dtype = getattr(torch, resolved_dtype_name)

    processor = AutoImageProcessor.from_pretrained(model_id, token=False)
    if random_init:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        cfg = AutoConfig.from_pretrained(model_id, token=False)
        full_model = AutoModel.from_config(cfg, torch_dtype=torch_dtype)
    else:
        full_model = AutoModel.from_pretrained(
            model_id,
            token=False,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )

    vision_tower = getattr(full_model, "vision_model", full_model)
    vision_tower.to(resolved_device)
    vision_tower.eval()

    v_cfg = getattr(vision_tower, "config", full_model.config)
    num_layers = int(getattr(v_cfg, "num_hidden_layers"))
    hidden_size = int(getattr(v_cfg, "hidden_size"))
    input_device = next(vision_tower.parameters()).device

    def _runner(
        batch_images: list[Any],
        depth_fracs: tuple[float, ...],
        is_unpadded_single: bool,
    ) -> dict[str, Any]:
        del is_unpadded_single
        layer_map = resolve_depth_layer_indices(num_layers, depth_fracs)
        rgb_imgs = [im.convert("RGB") if hasattr(im, "convert") else im for im in batch_images]
        proc_inputs = processor(images=rgb_imgs, return_tensors="pt")
        pixel_values = proc_inputs["pixel_values"].to(device=input_device, dtype=torch_dtype)
        with torch.no_grad():
            outputs = vision_tower(pixel_values=pixel_values, output_hidden_states=True)
        hs_tuple = outputs.hidden_states
        mean_by_d: dict[float, np.ndarray] = {}
        last_by_d: dict[float, np.ndarray] = {}
        for frac, l_idx in layer_map.items():
            h_layer = hs_tuple[l_idx].detach().to(torch.float32).cpu().numpy()
            mean_by_d[frac] = np.mean(h_layer, axis=1, dtype=np.float64).astype(np.float32)
            last_by_d[frac] = h_layer[:, 0, :].astype(np.float32)
        return {"mean_pooled": mean_by_d, "last_token": last_by_d}

    info = {
        "num_hidden_layers": num_layers,
        "hidden_size": hidden_size,
        "dtype": str(torch_dtype).replace("torch.", ""),
        "device": str(resolved_device),
    }
    return _runner, info


def extract_vision_depth_activations(
    model_id: str,
    images: Sequence[Any],
    depth_fracs: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    *,
    random_init: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    batch_size: int = 16,
    seed: int = 2026,
    canary_size: int = 16,
    canary_tol: float = 1e-3,
    device: str | None = None,
    dtype: str | None = None,
    image_hashes: Sequence[str] | None = None,
    allow_legacy_cache: bool = False,
    _runner: Callable[[list[Any], tuple[float, ...], bool], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract patch-level `float32` hidden states across `depth_fracs` (including Layer `0.0`)
    for vision encoders (`google/siglip-so400m-patch14-384`), with 16-item `batch_size=1` canary.
    """
    if not images:
        raise ValueError("ERR_EMPTY_IMAGES: images must contain at least 1 image")
    if batch_size < 1 or canary_size < 1:
        raise ValueError("ERR_INVALID_EXTRACTOR_CONFIG: invalid batch_size or canary_size")
    frac_tuple = tuple(float(f) for f in depth_fracs)
    for f in frac_tuple:
        if not np.isfinite(f) or f < 0.0 or f > 1.0:
            raise ValueError(f"ERR_INVALID_DEPTH_FRAC: {f!r} outside [0.0, 1.0]")

    resolved_dtype = _resolve_dtype_name(device, dtype)
    imgs_sha256 = _hash_images(images, image_hashes)
    cache_key_payload = json.dumps(
        {
            "modality": "vision",
            "model_id": model_id,
            "dtype": resolved_dtype,
            "random_init": bool(random_init),
            "seed": int(seed) if random_init else 0,
            "depth_fracs": list(frac_tuple),
            "images_sha256": imgs_sha256,
            "n_items": len(images),
        },
        sort_keys=True,
    )
    shard_id = hashlib.sha256(cache_key_payload.encode("utf-8")).hexdigest()[:24]
    safe_slug = "".join(c if c.isalnum() else "_" for c in model_id)[:40]
    init_tag = f"rand{seed}" if random_init else "pretrained"
    cdir = Path(cache_dir)
    shard_npz = cdir / f"vis_{safe_slug}_{init_tag}_{shard_id}.npz"
    shard_meta = cdir / f"vis_{safe_slug}_{init_tag}_{shard_id}.json"

    cached = _try_load_cached_shard(
        shard_npz,
        shard_meta,
        frac_tuple,
        len(images),
        allow_legacy_cache=bool(allow_legacy_cache),
    )
    if cached is not None:
        return cached

    model_info: dict[str, Any] = {}
    if _runner is None:
        runner_fn, model_info = _build_hf_vision_runner(
            model_id,
            random_init=random_init,
            seed=seed,
            device=device,
            dtype=dtype,
        )
    else:
        runner_fn = _runner

    eff_batch = int(batch_size)
    n_canary = min(int(canary_size), len(images))
    img_list = list(images)

    if eff_batch == 1 or len(img_list) == 1:
        canary_max_rel_l2 = 0.0
        used_fallback = False
        extracted = _run_chunked_runner(img_list, frac_tuple, 1, True, runner_fn)
    else:
        canary_slice = img_list[:n_canary]
        canary_batched = _run_chunked_runner(canary_slice, frac_tuple, eff_batch, False, runner_fn)
        canary_single = _run_chunked_runner(canary_slice, frac_tuple, 1, True, runner_fn)
        canary_max_rel_l2 = _max_relative_l2_error(canary_batched, canary_single, frac_tuple)

        if canary_max_rel_l2 > float(canary_tol):
            used_fallback = True
            if len(img_list) == n_canary:
                extracted = canary_single
            else:
                rest_single = _run_chunked_runner(
                    img_list[n_canary:], frac_tuple, 1, True, runner_fn
                )
                extracted = {
                    "mean_pooled": {
                        f: np.concatenate(
                            [canary_single["mean_pooled"][f], rest_single["mean_pooled"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                    "last_token": {
                        f: np.concatenate(
                            [canary_single["last_token"][f], rest_single["last_token"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                }
        else:
            used_fallback = False
            if len(img_list) == n_canary:
                extracted = canary_batched
            else:
                rest_batched = _run_chunked_runner(
                    img_list[n_canary:], frac_tuple, eff_batch, False, runner_fn
                )
                extracted = {
                    "mean_pooled": {
                        f: np.concatenate(
                            [canary_batched["mean_pooled"][f], rest_batched["mean_pooled"][f]],
                            axis=0,
                        )
                        for f in frac_tuple
                    },
                    "last_token": {
                        f: np.concatenate(
                            [canary_batched["last_token"][f], rest_batched["last_token"][f]], axis=0
                        )
                        for f in frac_tuple
                    },
                }

    metadata: dict[str, Any] = {
        "modality": "vision",
        "model_id": model_id,
        "dtype": resolved_dtype,
        "random_init": bool(random_init),
        "seed": int(seed),
        "n_items": len(img_list),
        "depth_fracs": list(frac_tuple),
        "requested_batch_size": eff_batch,
        "canary_size": n_canary,
        "canary_tol": float(canary_tol),
        "canary_max_rel_l2": float(canary_max_rel_l2),
        "used_batch_size_1_fallback": bool(used_fallback),
        "images_sha256": imgs_sha256,
        "from_cache": False,
        "cache_provenance": build_cache_sidecar_provenance(Path(__file__), repo_root=REPO_ROOT),
        **model_info,
    }
    _save_cached_shard_atomic(
        shard_npz,
        shard_meta,
        extracted["mean_pooled"],
        extracted["last_token"],
        metadata,
    )
    return {
        "mean_pooled": extracted["mean_pooled"],
        "last_token": extracted["last_token"],
        "metadata": metadata,
    }


def _fit_single_tfidf_svd(
    texts: Sequence[str],
    train_idx: np.ndarray,
    k: int,
    seed: int,
    max_features: int,
) -> tuple[np.ndarray, int]:
    from sklearn.decomposition import TruncatedSVD  # type: ignore[import-not-found]
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-not-found]

    train_texts = [texts[int(i)] for i in train_idx]
    vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=int(max_features),
        sublinear_tf=True,
    )
    X_train = vec.fit_transform(train_texts)
    X_all = vec.transform(texts)

    max_k = min(int(k), X_train.shape[0] - 1, X_train.shape[1] - 1)
    if max_k < 1:
        raise ValueError(
            f"ERR_TFIDF_DEGENERATE: insufficient train samples/features {X_train.shape} for SVD"
        )
    svd = TruncatedSVD(n_components=max_k, random_state=int(seed))
    svd.fit(X_train)
    Z = svd.transform(X_all).astype(np.float32)
    if max_k < int(k):
        pad = np.zeros((Z.shape[0], int(k) - max_k), dtype=np.float32)
        Z = np.concatenate([Z, pad], axis=1)
    return Z, max_k


def compute_tfidf_svd_baseline(
    texts_a: list[str],
    texts_b: list[str],
    train_idx: np.ndarray,
    k: int,
    *,
    seed: int = 2026,
    max_features: int = 20000,
) -> dict[str, Any]:
    """Fit character/subword TF-IDF + `k`-SVD strictly on `train_idx` for lexical control."""
    if len(texts_a) != len(texts_b) or len(texts_a) < 4:
        raise ValueError("ERR_INVALID_CORPUS_LEN: texts_a and texts_b must match with length >= 4")
    tr_idx = np.asarray(train_idx, dtype=np.int64)
    if tr_idx.ndim != 1 or tr_idx.size < 2:
        raise ValueError("ERR_INVALID_TRAIN_IDX: train_idx must be 1D with >= 2 indices")
    if np.any(tr_idx < 0) or np.any(tr_idx >= len(texts_a)):
        raise ValueError("ERR_OUT_OF_BOUNDS_TRAIN_IDX: train_idx out of bounds")
    if isinstance(k, bool) or int(k) < 1:
        raise ValueError("ERR_INVALID_RANK: k must be >= 1")

    Z_a, eff_ka = _fit_single_tfidf_svd(texts_a, tr_idx, int(k), int(seed), int(max_features))
    if texts_a == texts_b:
        Z_b, eff_kb = Z_a.copy(), eff_ka
    else:
        Z_b, eff_kb = _fit_single_tfidf_svd(
            texts_b, tr_idx, int(k), int(seed) + 1, int(max_features)
        )

    return {
        "Z_a": Z_a,
        "Z_b": Z_b,
        "k": int(k),
        "k_effective_a": int(eff_ka),
        "k_effective_b": int(eff_kb),
    }
