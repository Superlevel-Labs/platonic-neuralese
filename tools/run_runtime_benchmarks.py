#!/usr/bin/env python3
"""Reproducible single-thread, multi-thread, NumPy BLAS/int64, PyTorch CPU, and `PLATPCR2`
runtime benchmark suite (`R3`).

Generates `results/v2/runtime_benchmarks.json` with sanitized cryptographic/hardware provenance
and zero private host/home-path tokens.

Benchmarks `Platonic.DualShiftFirewall.evaluateDualFirewall` across:
  - Dimensions : `d2 in {2048, 4096, 8192}`, `k in {16, 64, 128}`, `batch in {1, 256}`
  - Baselines  :
      1. `python_int`      : pure-Python exact arbitrary-precision `int`
      2. `numpy_blas_f64`  : vectorized `NumPy` `float64` BLAS (`@` DGEMV / DGEMM)
      3. `numpy_int64`     : vectorized `NumPy` `int64` matrix arithmetic
      4. `torch_cpu`       : vectorized `PyTorch` CPU (`float64` `matmul`), or `null` if uninstalled
      5. `rust_1t_single`  : safe-core Rust `1`-thread single-call C-FFI (`fast_evaluate_dual_firewall`)
      6. `rust_1t_batch`   : safe-core Rust `1`-thread batched C-FFI (`n_threads=1`)
      7. `rust_4t_batch`   : safe-core Rust `4`-thread `std::thread::scope` batched C-FFI (`n_threads=4`)
      8. `rust_8t_batch`   : safe-core Rust `8`-thread `std::thread::scope` batched C-FFI (`n_threads=8`)
  - Signed `PLATPCR2` receipt verification:
      * `pcr2_verify_end_to_end_us`                : full cold one-shot `platonic-verify verify` wall-clock (`VerifiedWeightsBundle::from_bytes` two-pass `.pcrw` SHA-256 + tensor unpack + `PrecomputedDualOperator::build` + `Ed25519` + `varint` + `kernel`)
      * `pcr2_cli_cold_oneshot_us`                 : explicit cold one-shot CLI verification wall-clock
      * `pcr2_cli_repeat_verify_with_sha256_us`    : in-process `platonic-verify verify --repeat <R>` `verify_receipt_any_timed` (`SHA-256 + Ed25519 + varint + kernel`)
      * `pcr2_cli_repeat_verify_kernel_us`         : in-process `platonic-verify verify --repeat <R>` `verify_decoded_receipt_v2_kernel`
      * `pcr2_verify_cached_weights_us`            : `platonic-verify stream` daemon internal `verify_us` (`SHA-256 + Ed25519 + varint + kernel` with pre-verified `PLATWT01` & pre-allocated scratch)
      * `pcr2_stream_in_memory_roundtrip_us`       : in-memory `platonic-verify stream --weights W --pubkey PK --monotonic-epochs` Python IPC `verify_frame()` round-trip latency (no `--state-file`)
      * `pcr2_stream_persisted_state_file_us`      : persisted `platonic-verify stream --weights W --pubkey PK --monotonic-epochs --state-file s.json` Python IPC `verify_frame()` round-trip latency on `runtime/build/` (`state_file_fstype`) including atomic `fsync` + `rename` + dir `fsync` per epoch
      * `pcr2_verify_kernel_only_us`               : unclamped `platonic-verify stream` `verify_kernel_us` exact `i128` + `u512` arithmetic kernel replay only
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    os.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import operator
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
from types import ModuleType
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
PLATONIC_DIR = REPO_ROOT / "python" / "platonic"
DEFAULT_OUT_PATH = REPO_ROOT / "results" / "v2" / "runtime_benchmarks.json"

FULL_D2_VALUES: tuple[int, ...] = (2048, 4096, 8192)
FULL_K_VALUES: tuple[int, ...] = (16, 64, 128)
FULL_BATCH_VALUES: tuple[int, ...] = (1, 256)

QUICK_D2_VALUES: tuple[int, ...] = (2048,)
QUICK_K_VALUES: tuple[int, ...] = (16,)
QUICK_BATCH_VALUES: tuple[int, ...] = (1, 256)

BENCH_SEED_BASE: int = 20261116

try:
    import torch as _TORCH_MOD  # type: ignore[import-not-found]
except ImportError:
    _TORCH_MOD = None


def _load_private_leak_regex() -> re.Pattern[str]:
    shared_path = REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    if not shared_path.is_file() or shared_path.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_PIN_HYGIENE_SHARED: {shared_path}")
    mod = ModuleType("_platonic_bench_pin_hygiene")
    mod.__file__ = str(shared_path)
    exec(compile(shared_path.read_text(encoding="utf-8"), str(shared_path), "exec"), mod.__dict__)
    return mod.PRIVATE_LEAK_RE


PRIVATE_LEAK_RE: re.Pattern[str] = _load_private_leak_regex()
_FORBIDDEN_TARGET_PATH: str = "/" + "/".join(("tmp", "platonic-fastcert" + "-target"))


def assert_clean_bytecode_hygiene(root: Path = REPO_ROOT) -> None:
    """Reject any `.pyc`/`.pyo` file (case-insensitive) or `__pycache__` dir (including symlinks)."""
    prune_top = {".git", ".venv", ".lake", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        rel = cur.relative_to(root)
        if not rel.parts:
            dirnames[:] = [d for d in dirnames if d not in prune_top]
        for dname in list(dirnames):
            dpath = cur / dname
            if dname.lower() == "__pycache__":
                if dpath.is_symlink():
                    raise ValueError(f"ERR_SYMLINK_PYCACHE: {dpath}")
                raise ValueError(f"ERR_PYCACHE_DIR: {dpath}")
        for fname in filenames:
            fpath = cur / fname
            if fpath.suffix.lower() in (".pyc", ".pyo"):
                raise ValueError(f"ERR_BYTECODE_POLLUTION: {fpath}")


def _load_platonic_modules() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load `dual_shift_cert`, `fast_cert`, and `receipt_codec` from source without `.pyc`."""
    assert_clean_bytecode_hygiene(REPO_ROOT)
    pkg = sys.modules.get("platonic")
    if pkg is None:
        pkg = ModuleType("platonic")
        pkg.__path__ = [str(PLATONIC_DIR)]
        sys.modules["platonic"] = pkg

    loaded: dict[str, ModuleType] = {}
    for fname in (
        "rational_cert.py",
        "firewall_cert.py",
        "mahalanobis_cert.py",
        "dual_shift_cert.py",
        "fast_cert.py",
        "receipt_codec.py",
    ):
        fpath = PLATONIC_DIR / fname
        stem = fpath.stem
        fq = f"platonic.{stem}"
        src = fpath.read_text(encoding="utf-8")
        mod = ModuleType(fq)
        mod.__file__ = str(fpath)
        mod.__package__ = "platonic"
        sys.modules[fq] = mod
        exec(compile(src, str(fpath), "exec"), mod.__dict__)
        setattr(pkg, stem, mod)
        loaded[stem] = mod
    return (loaded["dual_shift_cert"], loaded["fast_cert"], loaded["receipt_codec"])


def _sanitize_host_free(text: str) -> str:
    clean = " ".join(text.strip().split())
    if _FORBIDDEN_TARGET_PATH in clean:
        raise ValueError(f"ERR_FORBIDDEN_TOKEN_IN_PROVENANCE: {_FORBIDDEN_TARGET_PATH!r}")
    if m_leak := PRIVATE_LEAK_RE.search(clean):
        raise ValueError(f"ERR_FORBIDDEN_TOKEN_IN_PROVENANCE: {m_leak.group(0)!r}")
    return clean


def _detect_rosetta_translated() -> bool:
    if sys.platform != "darwin":
        return False
    proc = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def _detect_cpu_brand() -> str:
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return _sanitize_host_free(proc.stdout)
    if sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return _sanitize_host_free(line.split(":", 1)[1])
    fallback = platform.processor() or platform.machine() or "unknown-cpu"
    return _sanitize_host_free(fallback)


def _detect_rustc_version() -> str:
    candidates: list[Path] = []
    which_rc = shutil.which("rustc")
    if which_rc:
        candidates.append(Path(which_rc))
    candidates.append(Path.home() / ".cargo" / "bin" / "rustc")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            proc = subprocess.run(
                [str(cand), "--version"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return _sanitize_host_free(proc.stdout.splitlines()[0])
    return "rustc-unavailable"


def detect_filesystem_type(target_dir: Path) -> str:
    """Detect filesystem type (e.g. ``apfs``, ``ext4``, ``xfs``, ``tmpfs``) of ``target_dir`` using stdlib."""
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        resolved = probe.resolve()
    except OSError:
        resolved = probe

    if sys.platform == "darwin":
        proc = subprocess.run(
            ["/sbin/mount"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            best_len = -1
            best_fs = ""
            mount_re = re.compile(r"^.+?\s+on\s+(.+?)\s+\(([^,)\s]+)")
            for line in proc.stdout.splitlines():
                m = mount_re.match(line.strip())
                if not m:
                    continue
                mp_raw, fs_raw = m.group(1), m.group(2)
                mp_path = Path(mp_raw)
                if resolved == mp_path or mp_path in resolved.parents:
                    cand_len = len(mp_path.parts)
                    if cand_len > best_len:
                        best_len = cand_len
                        best_fs = fs_raw.strip().lower()
            if best_fs:
                return _sanitize_host_free(best_fs)

    if sys.platform.startswith("linux"):
        proc_mounts = Path("/proc/mounts")
        if proc_mounts.is_file():
            best_len = -1
            best_fs = ""
            for line in proc_mounts.read_text(errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp_unesc = parts[1].replace("\\040", " ").replace("\\011", "\t")
                mp_path = Path(mp_unesc)
                if resolved == mp_path or mp_path in resolved.parents:
                    cand_len = len(mp_path.parts)
                    if cand_len > best_len:
                        best_len = cand_len
                        best_fs = parts[2].strip().lower()
            if best_fs:
                return _sanitize_host_free(best_fs)
        df_proc = subprocess.run(
            ["df", "-P", "-T", str(resolved)],
            capture_output=True,
            text=True,
            check=False,
        )
        if df_proc.returncode == 0:
            lines = [ln.strip() for ln in df_proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                cols = lines[-1].split()
                if len(cols) >= 2 and cols[1].strip():
                    return _sanitize_host_free(cols[1].strip().lower())

    return "unknown"


def _detect_git_dirty(repo_root: Path = REPO_ROOT) -> bool:
    if not (repo_root / ".git").exists():
        return False
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        env=git_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return True
    return bool(proc.stdout.strip())


def assert_clean_git_tree_preflight(
    repo_root: Path = REPO_ROOT,
    *,
    allow_dirty: bool = False,
) -> bool:
    git_dirty = _detect_git_dirty() if repo_root == REPO_ROOT else _detect_git_dirty(repo_root)
    if (repo_root / ".git").exists() and git_dirty and not allow_dirty:
        raise RuntimeError(
            "ERR_DIRTY_GIT_TREE: refusing benchmark output from a dirty git working tree; "
            "commit or stash changes or pass --allow-dirty"
        )
    return git_dirty


def _detect_git_commit(repo_root: Path = REPO_ROOT) -> str:
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        env=git_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ERR_GIT_REV_PARSE_FAILED: {proc.stderr}")
    sha = proc.stdout.strip().lower()
    if len(sha) != 40:
        raise ValueError(f"ERR_INVALID_GIT_COMMIT: {sha!r}")
    int(sha, 16)
    return sha


def build_benchmark_provenance(
    *,
    mode: str,
    allow_dirty: bool = False,
    allow_rosetta: bool = False,
    state_file_fstype: str | None = None,
) -> dict[str, Any]:
    git_dirty = assert_clean_git_tree_preflight(REPO_ROOT, allow_dirty=allow_dirty)
    rosetta_translated = _detect_rosetta_translated()
    if rosetta_translated and not allow_rosetta:
        raise RuntimeError(
            "ERR_ROSETTA_EMULATION_REFUSED: refusing benchmark run under x86_64 Rosetta 2 "
            "translation; re-run with native arm64 Python or pass --allow-rosetta"
        )

    bench_state_dir = REPO_ROOT / "runtime" / "build"
    bench_state_dir.mkdir(parents=True, exist_ok=True)
    fstype = (
        _sanitize_host_free(state_file_fstype)
        if state_file_fstype is not None
        else detect_filesystem_type(bench_state_dir)
    )

    script_abs = Path(__file__).resolve()
    rel_script = script_abs.relative_to(REPO_ROOT).as_posix()
    script_sha = hashlib.sha256(script_abs.read_bytes()).hexdigest()
    os_arch = _sanitize_host_free(f"{sys.platform}-{platform.machine()}")
    cpu_brand = _detect_cpu_brand()
    logical_cpus = int(os.cpu_count() or 1)
    config_spec = json.dumps(
        {
            "seed_base": BENCH_SEED_BASE,
            "d2_values": list(FULL_D2_VALUES if mode == "full" else QUICK_D2_VALUES),
            "k_values": list(FULL_K_VALUES if mode == "full" else QUICK_K_VALUES),
            "batch_values": list(FULL_BATCH_VALUES if mode == "full" else QUICK_BATCH_VALUES),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    spec_sha = hashlib.sha256(config_spec).hexdigest()

    return {
        "is_dry_run": False,
        "git_dirty": bool(git_dirty),
        "rosetta_translated": bool(rosetta_translated),
        "mode": mode,
        "script_path": rel_script,
        "git_commit": _detect_git_commit(),
        "script_sha256": script_sha,
        "os_arch": os_arch,
        "cpu_brand": cpu_brand,
        "logical_cpus": logical_cpus,
        "state_file_fstype": fstype,
        "python_version": _sanitize_host_free(platform.python_version()),
        "rustc_version": _detect_rustc_version(),
        "numpy_version": _sanitize_host_free(str(np.__version__)),
        "torch_version": (
            _sanitize_host_free(str(_TORCH_MOD.__version__)) if _TORCH_MOD is not None else None
        ),
        "hardware": {
            "os_arch": os_arch,
            "cpu_brand": cpu_brand,
            "logical_cpus": logical_cpus,
            "rosetta_translated": bool(rosetta_translated),
            "state_file_fstype": fstype,
        },
        "dataset_hashes": {
            "deterministic_stiefel_benchmark_grid_v2": spec_sha,
        },
    }


def _median_float(samples: Sequence[float]) -> float:
    ordered = sorted(float(x) for x in samples)
    return ordered[len(ordered) // 2]


def _build_deterministic_operator_and_batch(
    d2: int,
    k: int,
    max_batch: int = 256,
) -> dict[str, Any]:
    """Construct a quantized Stiefel operator (`s = 64`) and mixed-regime 256-vector test batch."""
    seed = BENCH_SEED_BASE + d2 * 1009 + k * 37
    rng = np.random.default_rng(seed)
    r = min(16, k)
    r_span = min(16, k)
    s = 64
    s_mah = 16
    s_span = 2
    q_step = 4

    raw_g = rng.standard_normal((d2, k))
    q_orth, _ = np.linalg.qr(raw_g, mode="reduced")
    Q_np = np.ascontiguousarray(np.rint(float(s) * q_orth).astype(np.int64))
    W_np = np.ascontiguousarray(rng.integers(-2, 3, size=(r, k), dtype=np.int64))
    for i in range(r):
        W_np[i, i] = 3
    Ws_np = np.ascontiguousarray(rng.integers(-2, 3, size=(r_span, k), dtype=np.int64))
    for i in range(r_span):
        Ws_np[i, i] = 2

    mu_np = np.zeros((k,), dtype=np.int64)
    h_np = np.ones((k,), dtype=np.int64)
    h_np[0] = 6
    g_np = np.ones((r,), dtype=np.int64)
    g_np[0] = 4

    # Construct in-span + moderate residual vectors so intermediate norms stay < 2^46 (exact in f64 & i64!)
    u_lat = rng.integers(-20, 21, size=(max_batch, k), dtype=np.int64)
    u_lat[0, 0] = 60  # ensure row 0 is cleanly certified PassQuantized for receipt minting
    z_clean = np.rint((u_lat.astype(np.float64) @ q_orth.T)).astype(np.int64)
    z_noise = rng.integers(-2, 3, size=(max_batch, d2), dtype=np.int64)
    Z2_np = np.ascontiguousarray(z_clean + z_noise, dtype=np.int64)

    # Calibrate realistic finite envelopes so PassQuantized / Abstain / Reject regimes are active
    u2_sample = Z2_np @ Q_np
    G_np = Q_np.T @ Q_np
    s2 = s * s
    s4 = s2 * s2
    null_sample = (
        s4 * np.sum(Z2_np * Z2_np, axis=1)
        - 2 * s2 * np.sum(u2_sample * u2_sample, axis=1)
        + np.sum((u2_sample @ G_np) * u2_sample, axis=1)
    )
    diff_sample = s_span * u2_sample - mu_np[None, :]
    span_sample = np.sum((diff_sample @ Ws_np.T) ** 2, axis=1)

    eps_null_sq = int(np.percentile(null_sample, 90)) + 1024
    eps_span_sq = int(np.percentile(span_sample, 90)) + 1024
    eps_mah_sq = 64
    eps_iso_sq = 16
    tau = -200

    return {
        "d2": d2,
        "k": k,
        "r": r,
        "r_span": r_span,
        "s": s,
        "s_mah": s_mah,
        "s_span": s_span,
        "q": q_step,
        "tau": tau,
        "eps_mah_sq": eps_mah_sq,
        "eps_iso_sq": eps_iso_sq,
        "eps_null_sq": eps_null_sq,
        "eps_span_sq": eps_span_sq,
        "Q_np": Q_np,
        "W_np": W_np,
        "Ws_np": Ws_np,
        "G_np": np.ascontiguousarray(G_np, dtype=np.int64),
        "mu_np": mu_np,
        "h_np": h_np,
        "g_np": g_np,
        "Z2_np": Z2_np,
    }


def _eval_numpy_vectorized(
    Z2: np.ndarray,
    Q: np.ndarray,
    G_q: np.ndarray,
    Ws_T: np.ndarray,
    mu: np.ndarray,
    h: np.ndarray,
    *,
    s2: int | float,
    s4: int | float,
    s_mah: int | float,
    s_span: int | float,
    q_step: int | float,
    l1_h: int | float,
    tau: int | float,
    x_sq: int | float,
    y_sq: int | float,
    eps_null_sq: int | float,
    eps_span_sq: int | float,
    is_float: bool,
) -> np.ndarray:
    """Vectorized 4-regime Dual-Shift Firewall returning integer tags (`0, 1, 2, 3`) of shape `(B,)`."""
    u2 = Z2 @ Q
    norm_z = np.sum(Z2 * Z2, axis=1)
    norm_u = np.sum(u2 * u2, axis=1)
    ug_u = np.sum((u2 @ G_q) * u2, axis=1)
    null_sq = s4 * norm_z - 2 * s2 * norm_u + ug_u

    diff = s_span * u2 - mu
    w_diff = diff @ Ws_T
    span_sq = np.sum(w_diff * w_diff, axis=1)

    if is_float:
        code = np.floor(u2 / q_step)
    else:
        code = np.floor_divide(u2, int(q_step))

    dot_hq = (q_step * code) @ h
    m_eff = dot_hq - q_step * l1_h - tau
    m_b = s_mah * m_eff
    m_sq = m_b * m_b
    xy_sum = x_sq + y_sq
    d_term = m_sq - xy_sum
    pass_mah = (m_eff >= 0) & (m_b >= 0) & (xy_sum <= m_sq) & (4 * x_sq * y_sq <= d_term * d_term)

    tags = np.ones((Z2.shape[0],), dtype=np.int32)  # 1 = AbstainMargin
    tags = np.where(pass_mah, 0, tags)  # 0 = PassQuantized
    tags = np.where(span_sq > eps_span_sq, 3, tags)  # 3 = RejectInSpanShift
    tags = np.where(null_sq > eps_null_sq, 2, tags)  # 2 = RejectNullAnomaly
    return tags


def _eval_torch_cpu_vectorized(
    Z2_t: Any,
    Q_t: Any,
    G_t: Any,
    Ws_T_t: Any,
    mu_t: Any,
    h_t: Any,
    *,
    s2: float,
    s4: float,
    s_mah: float,
    s_span: float,
    q_step: float,
    l1_h: float,
    tau: float,
    x_sq: float,
    y_sq: float,
    eps_null_sq: float,
    eps_span_sq: float,
) -> Any:
    torch = _TORCH_MOD
    u2 = torch.matmul(Z2_t, Q_t)
    norm_z = torch.sum(Z2_t * Z2_t, dim=1)
    norm_u = torch.sum(u2 * u2, dim=1)
    ug_u = torch.sum(torch.matmul(u2, G_t) * u2, dim=1)
    null_sq = s4 * norm_z - 2.0 * s2 * norm_u + ug_u

    diff = s_span * u2 - mu_t
    w_diff = torch.matmul(diff, Ws_T_t)
    span_sq = torch.sum(w_diff * w_diff, dim=1)

    code = torch.floor(u2 / q_step)
    dot_hq = torch.matmul(q_step * code, h_t)
    m_eff = dot_hq - q_step * l1_h - tau
    m_b = s_mah * m_eff
    m_sq = m_b * m_b
    xy_sum = x_sq + y_sq
    d_term = m_sq - xy_sum
    pass_mah = (m_eff >= 0) & (m_b >= 0) & (xy_sum <= m_sq) & (4.0 * x_sq * y_sq <= d_term * d_term)

    tags = torch.ones((Z2_t.shape[0],), dtype=torch.int32)
    tags = torch.where(pass_mah, torch.zeros_like(tags), tags)
    tags = torch.where(span_sq > eps_span_sq, torch.full_like(tags, 3), tags)
    tags = torch.where(null_sq > eps_null_sq, torch.full_like(tags, 2), tags)
    return tags


def _make_python_int_evaluator(op: dict[str, Any]) -> Any:
    """Pure-Python arbitrary-precision `int` evaluator using identical Gram + pre-transposed `Q_cols`."""
    q_cols: list[list[int]] = op["Q_np"].T.tolist()
    g_rows: list[list[int]] = op["G_np"].tolist()
    ws_rows: list[list[int]] = op["Ws_np"].tolist()
    w_rows: list[list[int]] = op["W_np"].tolist()
    mu_list: list[int] = op["mu_np"].tolist()
    h_list: list[int] = op["h_np"].tolist()
    g_list: list[int] = op["g_np"].tolist()
    k: int = op["k"]
    r: int = op["r"]
    s: int = op["s"]
    s2: int = s * s
    s4: int = s2 * s2
    s_mah: int = op["s_mah"]
    s_span: int = op["s_span"]
    q_step: int = op["q"]
    tau: int = op["tau"]
    em: int = op["eps_mah_sq"]
    ei: int = op["eps_iso_sq"]
    en: int = op["eps_null_sq"]
    es: int = op["eps_span_sq"]

    l1_h = sum(abs(v) for v in h_list)
    rh = [
        s_mah * h_list[j] - sum(w_rows[l_i][j] * g_list[l_i] for l_i in range(r))
        for j in range(k)
    ]
    x_sq = sum(v * v for v in g_list) * em
    y_sq = sum(v * v for v in rh) * ei
    xy_sum = x_sq + y_sq
    four_xy = 4 * x_sq * y_sq
    mul = operator.mul

    def eval_one(z_row: list[int]) -> tuple[str, list[int] | None]:
        u2 = [sum(map(mul, col, z_row)) for col in q_cols]
        norm_z = sum(map(mul, z_row, z_row))
        norm_u = sum(map(mul, u2, u2))
        ug_u = sum(u2[i] * sum(map(mul, g_rows[i], u2)) for i in range(k))
        null_sq = s4 * norm_z - 2 * s2 * norm_u + ug_u
        if null_sq > en:
            return ("RejectNullAnomaly", None)

        diff = [s_span * u2[j] - mu_list[j] for j in range(k)]
        span_sq = 0
        for ws_r in ws_rows:
            wl = sum(map(mul, ws_r, diff))
            span_sq += wl * wl
        if span_sq > es:
            return ("RejectInSpanShift", None)

        if q_step <= 0:
            return ("AbstainMargin", None)

        code = [val // q_step for val in u2]
        dot_hq = sum(h_list[j] * (q_step * code[j]) for j in range(k))
        m_eff = dot_hq - q_step * l1_h - tau
        if m_eff < 0:
            return ("AbstainMargin", None)
        m_b = s_mah * m_eff
        if m_b < 0:
            return ("AbstainMargin", None)
        m_sq = m_b * m_b
        if xy_sum > m_sq:
            return ("AbstainMargin", None)
        d_term = m_sq - xy_sum
        if four_xy <= d_term * d_term:
            return ("PassQuantized", code)
        return ("AbstainMargin", None)

    return eval_one, l1_h, x_sq, y_sq


_DECISION_NAME_TO_INT = {
    "PassQuantized": 0,
    "AbstainMargin": 1,
    "RejectNullAnomaly": 2,
    "RejectInSpanShift": 3,
}


def _benchmark_pcr2_verification(
    op: dict[str, Any],
    *,
    fast_mod: ModuleType,
    rcodec_mod: ModuleType,
    quick: bool,
) -> dict[str, Any]:
    Q_list = op["Q_np"].tolist()
    W_list = op["W_np"].tolist()
    Ws_list = op["Ws_np"].tolist()
    mu_list = op["mu_np"].tolist()
    h_list = op["h_np"].tolist()
    g_list = op["g_np"].tolist()
    z0_list = op["Z2_np"][0].tolist()

    pcrw_bytes = rcodec_mod.encode_weights_pcrw(
        Q=Q_list,
        W=W_list,
        W_span=Ws_list,
        mu_span=mu_list,
        h=h_list,
        g=g_list,
        s=op["s"],
        s_mah=op["s_mah"],
        s_span=op["s_span"],
        q=op["q"],
        tau=op["tau"],
        eps_mah_sq=op["eps_mah_sq"],
        eps_iso_sq=op["eps_iso_sq"],
        eps_null_sq=op["eps_null_sq"],
        eps_span_sq=op["eps_span_sq"],
    )
    _ = rcodec_mod.decode_weights_pcrw(pcrw_bytes)

    seed = hashlib.sha256(f"platonic-v2-bench:{op['d2']}:{op['k']}".encode("utf-8")).digest()
    pubkey = fast_mod.fast_ed25519_pubkey_from_seed(seed)
    pcr2_bytes = rcodec_mod.mint_single_slot_receipt_pcr_v2(
        pcrw_bytes, z0_list, signing_seed=seed, epoch_id=1
    )
    cli_bin = rcodec_mod.ensure_platonic_verify_cli()

    n_cold_warmup = 1 if quick else 2
    n_cold_samples = 3 if quick else 7
    n_stream_warmup = 2 if quick else 5
    n_samples = 7 if quick else 21

    bench_tmp_parent = REPO_ROOT / "runtime" / "build"
    bench_tmp_parent.mkdir(parents=True, exist_ok=True)
    fstype = detect_filesystem_type(bench_tmp_parent)

    with tempfile.TemporaryDirectory(prefix=".bench_ratchet_", dir=str(bench_tmp_parent)) as td:
        w_path = Path(td) / "operator.pcrw"
        r_path = Path(td) / "receipt.pcr"
        w_path.write_bytes(pcrw_bytes)
        r_path.write_bytes(pcr2_bytes)

        # 1. Cold one-shot CLI verification (`VerifiedWeightsBundle::from_bytes` + `verify_receipt_any_timed`)
        cold_cmd = [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(r_path),
            "--pubkey",
            pubkey.hex(),
            "--json",
        ]
        for _ in range(n_cold_warmup):
            pw = subprocess.run(cold_cmd, capture_output=True, text=True, check=False)
            if pw.returncode != 0 or json.loads(pw.stdout).get("verified") is not True:
                raise RuntimeError(f"ERR_BENCH_PCR2_COLD_WARMUP_FAILED: {pw.stdout} {pw.stderr}")

        cold_samples: list[float] = []
        for _ in range(n_cold_samples):
            t0 = time.perf_counter()
            pc = subprocess.run(cold_cmd, capture_output=True, text=True, check=False)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            if pc.returncode != 0 or json.loads(pc.stdout).get("verified") is not True:
                raise RuntimeError(f"ERR_BENCH_PCR2_COLD_VERIFY_FAILED: {pc.stdout} {pc.stderr}")
            cold_samples.append(elapsed_us)
        cold_oneshot_us = _median_float(cold_samples)

        # 2. In-process `platonic-verify verify --repeat <R> --json` timing (zero OS fork/exec inside loop)
        cli_rep = rcodec_mod.verify_receipt_cli(w_path, r_path, pubkey=pubkey, repeat=n_samples)
        if not cli_rep.get("verified") or cli_rep.get("exit_code") != 0:
            raise RuntimeError(f"ERR_BENCH_PCR2_CLI_REPEAT_FAILED: {cli_rep}")
        cli_repeat_verify_with_sha256_us = float(cli_rep["verify_with_sha256_us"])
        cli_repeat_verify_kernel_us = float(cli_rep["verify_kernel_us"])

        # 3. Pre-verified stream daemon (`StreamReceiptVerifier`, unclamped `verify_us` & `verify_kernel_us`)
        with rcodec_mod.StreamReceiptVerifier(w_path, pubkey=pubkey) as srv:
            for _ in range(n_stream_warmup):
                warm = srv.verify_frame(pcr2_bytes)
                if not warm.get("verified"):
                    raise RuntimeError(f"ERR_BENCH_PCR2_WARMUP_FAILED: {warm}")
            timed_frames = [srv.verify_frame(pcr2_bytes) for _ in range(n_samples)]

        # 4. Matched Python IPC `verify_frame()` round-trips over `epoch_id = 1 .. warmup + n_samples`
        #    for BOTH in-memory `--monotonic-epochs` and persisted `--monotonic-epochs --state-file`
        persisted_frames = [
            rcodec_mod.mint_single_slot_receipt_pcr_v2(
                pcrw_bytes, z0_list, signing_seed=seed, epoch_id=ep_i
            )
            for ep_i in range(1, n_stream_warmup + n_samples + 1)
        ]
        with rcodec_mod.StreamReceiptVerifier(
            w_path,
            pubkey=pubkey,
            monotonic_epochs=True,
        ) as srv_inmem:
            for pf in persisted_frames[:n_stream_warmup]:
                w_im = srv_inmem.verify_frame(pf)
                if not w_im.get("verified") or w_im.get("exit_code") != 0:
                    raise RuntimeError(f"ERR_BENCH_PCR2_INMEM_WARMUP_FAILED: {w_im}")
            inmem_rt_lat_us: list[float] = []
            for pf in persisted_frames[n_stream_warmup:]:
                t0 = time.perf_counter()
                r_im = srv_inmem.verify_frame(pf)
                rt_us = (time.perf_counter() - t0) * 1e6
                if not r_im.get("verified") or r_im.get("exit_code") != 0:
                    raise RuntimeError(f"ERR_BENCH_PCR2_INMEM_VERIFY_FAILED: {r_im}")
                inmem_rt_lat_us.append(rt_us)

        state_file = Path(td) / "ratchet_state.json"
        with rcodec_mod.StreamReceiptVerifier(
            w_path,
            pubkey=pubkey,
            monotonic_epochs=True,
            state_file=state_file,
        ) as srv_persisted:
            for pf in persisted_frames[:n_stream_warmup]:
                w_pf = srv_persisted.verify_frame(pf)
                if not w_pf.get("verified") or w_pf.get("exit_code") != 0:
                    raise RuntimeError(f"ERR_BENCH_PCR2_PERSISTED_WARMUP_FAILED: {w_pf}")
            persisted_lat_us: list[float] = []
            for pf in persisted_frames[n_stream_warmup:]:
                t0 = time.perf_counter()
                r_pf = srv_persisted.verify_frame(pf)
                rt_us = (time.perf_counter() - t0) * 1e6
                if not r_pf.get("verified") or r_pf.get("exit_code") != 0:
                    raise RuntimeError(f"ERR_BENCH_PCR2_PERSISTED_VERIFY_FAILED: {r_pf}")
                persisted_lat_us.append(rt_us)

    for fr in timed_frames:
        if not fr.get("verified") or fr.get("exit_code") != 0:
            raise RuntimeError(f"ERR_BENCH_PCR2_VERIFY_FAILED: {fr}")

    # Pick median frame by `verify_us` so nested `t_kernel` inside `t_total` comes from the exact same frame
    timed_frames.sort(key=lambda f: float(f["verify_us"]))
    med_frame = timed_frames[len(timed_frames) // 2]
    cached_us = float(med_frame["verify_us"])
    kernel_us = float(med_frame["verify_kernel_us"])
    inmem_roundtrip_us = _median_float(inmem_rt_lat_us)
    persisted_us = _median_float(persisted_lat_us)

    if not (
        cold_oneshot_us > 0.0
        and cli_repeat_verify_with_sha256_us >= cli_repeat_verify_kernel_us > 0.0
        and cached_us >= kernel_us > 0.0
        and inmem_roundtrip_us > 0.0
        and persisted_us > 0.0
    ):
        raise RuntimeError(
            "ERR_BENCH_PCR2_TIMING_INVARIANT: "
            f"cold={cold_oneshot_us}, cli_rep=({cli_repeat_verify_with_sha256_us}, {cli_repeat_verify_kernel_us}), "
            f"stream=({cached_us}, {kernel_us}), inmem_rt={inmem_roundtrip_us}, persisted={persisted_us}"
        )

    return {
        "pcrw_bytes": len(pcrw_bytes),
        "pcr2_signed_bytes": len(pcr2_bytes),
        "state_file_fstype": fstype,
        "pcr2_verify_end_to_end_us": round(cold_oneshot_us, 3),
        "pcr2_cli_cold_oneshot_us": round(cold_oneshot_us, 3),
        "pcr2_cli_repeat_verify_with_sha256_us": round(cli_repeat_verify_with_sha256_us, 3),
        "pcr2_cli_repeat_verify_kernel_us": round(cli_repeat_verify_kernel_us, 3),
        "pcr2_verify_cached_weights_us": round(cached_us, 3),
        "pcr2_stream_in_memory_roundtrip_us": round(inmem_roundtrip_us, 3),
        "pcr2_stream_persisted_state_file_us": round(persisted_us, 3),
        "pcr2_verify_kernel_only_us": round(kernel_us, 3),
    }


def run_benchmark_suite(
    *,
    quick: bool = False,
    allow_dirty: bool = False,
    allow_rosetta: bool = False,
) -> dict[str, Any]:
    assert_clean_git_tree_preflight(REPO_ROOT, allow_dirty=allow_dirty)
    prov = build_benchmark_provenance(
        mode=("quick" if quick else "full"),
        allow_dirty=allow_dirty,
        allow_rosetta=allow_rosetta,
    )
    dsc_mod, fast_mod, rcodec_mod = _load_platonic_modules()
    fast_mod.load_fastcert_cdll()
    rcodec_mod.ensure_platonic_verify_cli()

    d2_values = QUICK_D2_VALUES if quick else FULL_D2_VALUES
    k_values = QUICK_K_VALUES if quick else FULL_K_VALUES
    batch_values = QUICK_BATCH_VALUES if quick else FULL_BATCH_VALUES

    rows: list[dict[str, Any]] = []
    by_config: dict[str, dict[str, Any]] = {}
    pcr2_by_dk: dict[str, dict[str, Any]] = {}

    for d2 in d2_values:
        for k in k_values:
            op = _build_deterministic_operator_and_batch(d2, k, max_batch=max(batch_values))
            eval_py_one, l1_h, x_sq, y_sq = _make_python_int_evaluator(op)

            Q_list = op["Q_np"].tolist()
            W_list = op["W_np"].tolist()
            Ws_list = op["Ws_np"].tolist()
            mu_list = op["mu_np"].tolist()
            h_list = op["h_np"].tolist()
            g_list = op["g_np"].tolist()
            Z2_list = op["Z2_np"].tolist()

            q_pack = fast_mod.pack_matrix(Q_list, "Q")
            w_pack = fast_mod.pack_matrix(W_list, "W")
            ws_pack = fast_mod.pack_matrix(Ws_list, "W_span")
            h_pack = fast_mod.pack_vector(h_list, "h")
            g_pack = fast_mod.pack_vector(g_list, "g")
            z_packed_all = [fast_mod.pack_vector(row, "z2") for row in Z2_list]

            # Cross-check row 0 against canonical `dual_shift_cert.evaluate_dual_firewall`
            ref0 = dsc_mod.evaluate_dual_firewall(
                Q_list,
                W_list,
                Ws_list,
                mu_list,
                h_list,
                g_list,
                op["s"],
                op["s_mah"],
                op["s_span"],
                op["q"],
                op["tau"],
                op["eps_mah_sq"],
                op["eps_iso_sq"],
                op["eps_null_sq"],
                op["eps_span_sq"],
                Z2_list[0],
            )
            py0 = eval_py_one(Z2_list[0])
            rs0_dec, rs0_code, rs0_fp = fast_mod.fast_evaluate_dual_firewall(
                q_pack,
                w_pack,
                ws_pack,
                mu_list,
                h_pack,
                g_pack,
                op["s"],
                op["s_mah"],
                op["s_span"],
                op["q"],
                op["tau"],
                op["eps_mah_sq"],
                op["eps_iso_sq"],
                op["eps_null_sq"],
                op["eps_span_sq"],
                z_packed_all[0],
            )
            if ref0 != py0 or ref0 != (rs0_dec, rs0_code) or not rs0_fp:
                raise RuntimeError(f"ERR_PARITY_ROW0 on {(d2, k)}: ref={ref0}, py={py0}, rs={(rs0_dec, rs0_code, rs0_fp)}")

            pcr2_stats = _benchmark_pcr2_verification(
                op, fast_mod=fast_mod, rcodec_mod=rcodec_mod, quick=quick
            )
            pcr2_by_dk[f"d2_{d2}_k_{k}"] = pcr2_stats

            # Precompute NumPy float64 & int64 static tensors
            Q_f64 = np.ascontiguousarray(op["Q_np"], dtype=np.float64)
            G_f64 = np.ascontiguousarray(op["G_np"], dtype=np.float64)
            Ws_T_f64 = np.ascontiguousarray(op["Ws_np"].T, dtype=np.float64)
            mu_f64 = np.ascontiguousarray(op["mu_np"], dtype=np.float64)
            h_f64 = np.ascontiguousarray(op["h_np"], dtype=np.float64)
            Z2_f64_all = np.ascontiguousarray(op["Z2_np"], dtype=np.float64)

            Q_i64 = op["Q_np"]
            G_i64 = op["G_np"]
            Ws_T_i64 = np.ascontiguousarray(op["Ws_np"].T, dtype=np.int64)
            mu_i64 = op["mu_np"]
            h_i64 = op["h_np"]
            Z2_i64_all = op["Z2_np"]

            s2_i = op["s"] * op["s"]
            s4_i = s2_i * s2_i

            if _TORCH_MOD is not None:
                Q_t = _TORCH_MOD.from_numpy(Q_f64)
                G_t = _TORCH_MOD.from_numpy(G_f64)
                Ws_T_t = _TORCH_MOD.from_numpy(Ws_T_f64)
                mu_t = _TORCH_MOD.from_numpy(mu_f64)
                h_t = _TORCH_MOD.from_numpy(h_f64)
                Z2_t_all = _TORCH_MOD.from_numpy(Z2_f64_all)

            for batch in batch_values:
                zb_f64 = np.ascontiguousarray(Z2_f64_all[:batch])
                zb_i64 = np.ascontiguousarray(Z2_i64_all[:batch])
                mv_zb = memoryview(zb_i64)

                # Warmup & parity verification across Rust 1T/4T/8T and NumPy f64/i64
                np_f64_tags = _eval_numpy_vectorized(
                    zb_f64,
                    Q_f64,
                    G_f64,
                    Ws_T_f64,
                    mu_f64,
                    h_f64,
                    s2=float(s2_i),
                    s4=float(s4_i),
                    s_mah=float(op["s_mah"]),
                    s_span=float(op["s_span"]),
                    q_step=float(op["q"]),
                    l1_h=float(l1_h),
                    tau=float(op["tau"]),
                    x_sq=float(x_sq),
                    y_sq=float(y_sq),
                    eps_null_sq=float(op["eps_null_sq"]),
                    eps_span_sq=float(op["eps_span_sq"]),
                    is_float=True,
                )
                np_i64_tags = _eval_numpy_vectorized(
                    zb_i64,
                    Q_i64,
                    G_i64,
                    Ws_T_i64,
                    mu_i64,
                    h_i64,
                    s2=s2_i,
                    s4=s4_i,
                    s_mah=op["s_mah"],
                    s_span=op["s_span"],
                    q_step=op["q"],
                    l1_h=l1_h,
                    tau=op["tau"],
                    x_sq=x_sq,
                    y_sq=y_sq,
                    eps_null_sq=op["eps_null_sq"],
                    eps_span_sq=op["eps_span_sq"],
                    is_float=False,
                )

                rs_1t_out, fp_1t = fast_mod.fast_batch_dual_firewall_mt(
                    q_pack,
                    w_pack,
                    ws_pack,
                    mu_list,
                    h_pack,
                    g_pack,
                    op["s"],
                    op["s_mah"],
                    op["s_span"],
                    op["q"],
                    op["tau"],
                    op["eps_mah_sq"],
                    op["eps_iso_sq"],
                    op["eps_null_sq"],
                    op["eps_span_sq"],
                    mv_zb,
                    n_threads=1,
                )
                rs_4t_out, fp_4t = fast_mod.fast_batch_dual_firewall_mt(
                    q_pack,
                    w_pack,
                    ws_pack,
                    mu_list,
                    h_pack,
                    g_pack,
                    op["s"],
                    op["s_mah"],
                    op["s_span"],
                    op["q"],
                    op["tau"],
                    op["eps_mah_sq"],
                    op["eps_iso_sq"],
                    op["eps_null_sq"],
                    op["eps_span_sq"],
                    mv_zb,
                    n_threads=4,
                )
                rs_8t_out, fp_8t = fast_mod.fast_batch_dual_firewall_mt(
                    q_pack,
                    w_pack,
                    ws_pack,
                    mu_list,
                    h_pack,
                    g_pack,
                    op["s"],
                    op["s_mah"],
                    op["s_span"],
                    op["q"],
                    op["tau"],
                    op["eps_mah_sq"],
                    op["eps_iso_sq"],
                    op["eps_null_sq"],
                    op["eps_span_sq"],
                    mv_zb,
                    n_threads=8,
                )

                rs_tags = [_DECISION_NAME_TO_INT[d] for d, _ in rs_1t_out]
                np_f64_agree = int(np.sum(np_f64_tags == np.asarray(rs_tags, dtype=np.int32)))
                np_i64_agree = int(np.sum(np_i64_tags == np.asarray(rs_tags, dtype=np.int32)))
                parity_ok = (
                    fp_1t == batch
                    and fp_4t == batch
                    and fp_8t == batch
                    and rs_1t_out == rs_4t_out == rs_8t_out
                )
                if not parity_ok:
                    raise RuntimeError(f"ERR_BATCH_PARITY_MISMATCH on {(d2, k, batch)}")

                # 1. python_int timing
                if batch == 1:
                    n_py_items = 1
                    n_py_rep = 1 if quick else 3
                else:
                    if quick:
                        n_py_items = 4
                    elif d2 * k >= 512_000:
                        n_py_items = 8
                    else:
                        n_py_items = 16
                    n_py_rep = 1

                py_samples_per_item: list[float] = []
                for _ in range(n_py_rep):
                    t0 = time.perf_counter()
                    py_sub = [eval_py_one(Z2_list[idx]) for idx in range(n_py_items)]
                    elapsed_us = (time.perf_counter() - t0) * 1e6
                    if py_sub != rs_1t_out[:n_py_items]:
                        raise RuntimeError(f"ERR_PY_BATCH_PARITY on {(d2, k, batch)}")
                    py_samples_per_item.append(elapsed_us / float(n_py_items))
                py_us_per_item = max(_median_float(py_samples_per_item), 0.001)

                # 2. numpy_blas_f64 timing
                n_np_rep = 5 if quick else 13
                f64_samples: list[float] = []
                for _ in range(n_np_rep):
                    t0 = time.perf_counter()
                    _ = _eval_numpy_vectorized(
                        zb_f64,
                        Q_f64,
                        G_f64,
                        Ws_T_f64,
                        mu_f64,
                        h_f64,
                        s2=float(s2_i),
                        s4=float(s4_i),
                        s_mah=float(op["s_mah"]),
                        s_span=float(op["s_span"]),
                        q_step=float(op["q"]),
                        l1_h=float(l1_h),
                        tau=float(op["tau"]),
                        x_sq=float(x_sq),
                        y_sq=float(y_sq),
                        eps_null_sq=float(op["eps_null_sq"]),
                        eps_span_sq=float(op["eps_span_sq"]),
                        is_float=True,
                    )
                    f64_samples.append(((time.perf_counter() - t0) * 1e6) / float(batch))
                np_f64_us = max(_median_float(f64_samples), 0.001)

                # 3. numpy_int64 timing
                n_i64_rep = 3 if quick else 9
                i64_samples: list[float] = []
                for _ in range(n_i64_rep):
                    t0 = time.perf_counter()
                    _ = _eval_numpy_vectorized(
                        zb_i64,
                        Q_i64,
                        G_i64,
                        Ws_T_i64,
                        mu_i64,
                        h_i64,
                        s2=s2_i,
                        s4=s4_i,
                        s_mah=op["s_mah"],
                        s_span=op["s_span"],
                        q_step=op["q"],
                        l1_h=l1_h,
                        tau=op["tau"],
                        x_sq=x_sq,
                        y_sq=y_sq,
                        eps_null_sq=op["eps_null_sq"],
                        eps_span_sq=op["eps_span_sq"],
                        is_float=False,
                    )
                    i64_samples.append(((time.perf_counter() - t0) * 1e6) / float(batch))
                np_i64_us = max(_median_float(i64_samples), 0.001)

                # 4. torch_cpu timing (if installed, else None)
                if _TORCH_MOD is not None:
                    zb_t = Z2_t_all[:batch].contiguous()
                    _ = _eval_torch_cpu_vectorized(
                        zb_t,
                        Q_t,
                        G_t,
                        Ws_T_t,
                        mu_t,
                        h_t,
                        s2=float(s2_i),
                        s4=float(s4_i),
                        s_mah=float(op["s_mah"]),
                        s_span=float(op["s_span"]),
                        q_step=float(op["q"]),
                        l1_h=float(l1_h),
                        tau=float(op["tau"]),
                        x_sq=float(x_sq),
                        y_sq=float(y_sq),
                        eps_null_sq=float(op["eps_null_sq"]),
                        eps_span_sq=float(op["eps_span_sq"]),
                    )
                    t_samples: list[float] = []
                    for _ in range(n_np_rep):
                        t0 = time.perf_counter()
                        _ = _eval_torch_cpu_vectorized(
                            zb_t,
                            Q_t,
                            G_t,
                            Ws_T_t,
                            mu_t,
                            h_t,
                            s2=float(s2_i),
                            s4=float(s4_i),
                            s_mah=float(op["s_mah"]),
                            s_span=float(op["s_span"]),
                            q_step=float(op["q"]),
                            l1_h=float(l1_h),
                            tau=float(op["tau"]),
                            x_sq=float(x_sq),
                            y_sq=float(y_sq),
                            eps_null_sq=float(op["eps_null_sq"]),
                            eps_span_sq=float(op["eps_span_sq"]),
                        )
                        t_samples.append(((time.perf_counter() - t0) * 1e6) / float(batch))
                    torch_cpu_us: float | None = round(max(_median_float(t_samples), 0.001), 3)
                else:
                    torch_cpu_us = None

                # 5. rust_1t_single timing (`fast_evaluate_dual_firewall`)
                if batch == 1:
                    n_rs_single_items = 1
                    n_rs_single_rep = 3 if quick else 9
                else:
                    n_rs_single_items = 16 if (quick or d2 * k >= 512_000) else 64
                    n_rs_single_rep = 1 if quick else 3

                rs_single_samples: list[float] = []
                for _ in range(n_rs_single_rep):
                    t0 = time.perf_counter()
                    for idx in range(n_rs_single_items):
                        fast_mod.fast_evaluate_dual_firewall(
                            q_pack,
                            w_pack,
                            ws_pack,
                            mu_list,
                            h_pack,
                            g_pack,
                            op["s"],
                            op["s_mah"],
                            op["s_span"],
                            op["q"],
                            op["tau"],
                            op["eps_mah_sq"],
                            op["eps_iso_sq"],
                            op["eps_null_sq"],
                            op["eps_span_sq"],
                            z_packed_all[idx],
                        )
                    rs_single_samples.append(
                        ((time.perf_counter() - t0) * 1e6) / float(n_rs_single_items)
                    )
                rs_1t_single_us = max(_median_float(rs_single_samples), 0.001)

                # 6..8. rust_{1,4,8}t_batch timing
                n_rs_batch_rep = 3 if quick else 9
                rs_batch_us: dict[int, float] = {}
                for nt in (1, 4, 8):
                    b_samples: list[float] = []
                    for _ in range(n_rs_batch_rep):
                        t0 = time.perf_counter()
                        fast_mod.fast_batch_dual_firewall_mt(
                            q_pack,
                            w_pack,
                            ws_pack,
                            mu_list,
                            h_pack,
                            g_pack,
                            op["s"],
                            op["s_mah"],
                            op["s_span"],
                            op["q"],
                            op["tau"],
                            op["eps_mah_sq"],
                            op["eps_iso_sq"],
                            op["eps_null_sq"],
                            op["eps_span_sq"],
                            mv_zb,
                            n_threads=nt,
                        )
                        b_samples.append(((time.perf_counter() - t0) * 1e6) / float(batch))
                    rs_batch_us[nt] = max(_median_float(b_samples), 0.001)

                cid = f"d2_{d2}_k_{k}_b_{batch}"
                row = {
                    "config_id": cid,
                    "d2": d2,
                    "k": k,
                    "r": op["r"],
                    "r_span": op["r_span"],
                    "batch": batch,
                    "unit": "us_per_item",
                    "python_int": round(py_us_per_item, 3),
                    "numpy_blas_f64": round(np_f64_us, 3),
                    "numpy_int64": round(np_i64_us, 3),
                    "torch_cpu": torch_cpu_us,
                    "rust_1t_single": round(rs_1t_single_us, 3),
                    "rust_1t_batch": round(rs_batch_us[1], 3),
                    "rust_4t_batch": round(rs_batch_us[4], 3),
                    "rust_8t_batch": round(rs_batch_us[8], 3),
                    "batch_total_us": {
                        "python_int": round(py_us_per_item * batch, 3),
                        "numpy_blas_f64": round(np_f64_us * batch, 3),
                        "numpy_int64": round(np_i64_us * batch, 3),
                        "torch_cpu": (
                            round(torch_cpu_us * batch, 3) if torch_cpu_us is not None else None
                        ),
                        "rust_1t_single": round(rs_1t_single_us * batch, 3),
                        "rust_1t_batch": round(rs_batch_us[1] * batch, 3),
                        "rust_4t_batch": round(rs_batch_us[4] * batch, 3),
                        "rust_8t_batch": round(rs_batch_us[8] * batch, 3),
                    },
                    "python_int_measured_items": n_py_items,
                    "rust_1t_single_measured_items": n_rs_single_items,
                    "numpy_blas_f64_agree_items": np_f64_agree,
                    "numpy_int64_agree_items": np_i64_agree,
                    "speedup_rust_1t_batch_vs_numpy_blas_f64": round(
                        np_f64_us / rs_batch_us[1], 3
                    ),
                    "speedup_rust_8t_batch_vs_numpy_blas_f64": round(
                        np_f64_us / rs_batch_us[8], 3
                    ),
                    "speedup_rust_1t_single_vs_python_int": round(
                        py_us_per_item / rs_1t_single_us, 3
                    ),
                    **pcr2_stats,
                    "exact_parity_verified": True,
                }
                rows.append(row)
                by_config[cid] = row

    assert_clean_bytecode_hygiene(REPO_ROOT)
    return {
        "schema_version": "platonic_runtime_benchmarks_v2",
        "provenance": prov,
        "notes": {
            "operator": "Platonic.DualShiftFirewall.evaluateDualFirewall (4-regime exact integer firewall)",
            "unit": "microseconds per evaluated vector (us_per_item); full batch latency in batch_total_us",
            "precision_scope": (
                "numpy_blas_f64 and torch_cpu use IEEE-754 float64 BLAS (exact only up to 2^53); "
                "numpy_int64 uses wrapping 64-bit signed ints; rust_* and pcr2_verify_* enforce "
                "checked i128 + [u64; 8] u512 exactness matching Lean 4.34.1."
            ),
            "pcr2_breakdown": (
                "pcr2_verify_end_to_end_us == pcr2_cli_cold_oneshot_us (full cold one-shot "
                "platonic-verify verify wall-clock including .pcrw two-pass SHA-256 + tensor unpack + "
                "PrecomputedDualOperator::build + receipt SHA-256 + Ed25519 + varint + kernel); "
                "pcr2_cli_repeat_verify_with_sha256_us / pcr2_cli_repeat_verify_kernel_us measure "
                "in-process platonic-verify verify --repeat <R>; "
                "pcr2_verify_cached_weights_us / pcr2_verify_kernel_only_us measure unclamped "
                "StreamReceiptVerifier daemon internal frame latency with pre-verified weights; "
                "pcr2_stream_in_memory_roundtrip_us and pcr2_stream_persisted_state_file_us measure "
                "matched Python IPC StreamReceiptVerifier.verify_frame() round-trip latency under "
                "--monotonic-epochs without vs. with --state-file (atomic fsync + rename + dir fsync "
                "inside runtime/build/ on state_file_fstype)."
            ),
        },
        "benchmarks": rows,
        "by_config": by_config,
        "pcr2_receipts": pcr2_by_dk,
    }


def _git_commit_exists(git_commit: str, repo_root: Path = REPO_ROOT) -> bool:
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{git_commit}^{{commit}}"],
        cwd=str(repo_root),
        env=git_env,
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _git_show_blob_sha256(
    git_commit: str,
    rel_path: str,
    repo_root: Path = REPO_ROOT,
) -> str | None:
    git_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    proc = subprocess.run(
        ["git", "show", f"{git_commit}:{rel_path}"],
        cwd=str(repo_root),
        env=git_env,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return hashlib.sha256(proc.stdout).hexdigest()


def validate_benchmark_json_file(
    path: Path,
    *,
    allow_dirty: bool = False,
    allow_rosetta: bool = False,
    repo_root: Path = REPO_ROOT,
) -> list[str]:
    """Validate schema, provenance, host-path hygiene, and latency consistency of a benchmark JSON."""
    errors: list[str] = []
    if not path.is_file():
        return [f"ERR_MISSING_BENCH_FILE: {path}"]

    raw_text = path.read_text(encoding="utf-8")
    if _FORBIDDEN_TARGET_PATH in raw_text:
        errors.append(f"ERR_FORBIDDEN_TOKEN: {_FORBIDDEN_TARGET_PATH!r} found in {path.name}")
    if m_leak := PRIVATE_LEAK_RE.search(raw_text):
        errors.append(f"ERR_FORBIDDEN_TOKEN: {m_leak.group(0)!r} found in {path.name}")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [f"ERR_INVALID_JSON: {exc}"]

    if not isinstance(data, dict):
        return ["ERR_ROOT_NOT_DICT"]
    if data.get("schema_version") != "platonic_runtime_benchmarks_v2":
        errors.append(f"ERR_BAD_SCHEMA_VERSION: {data.get('schema_version')!r}")

    prov = data.get("provenance")
    expect_torch: bool | None = None
    prov_fstype: str | None = None
    if not isinstance(prov, dict):
        errors.append("ERR_MISSING_PROVENANCE")
    else:
        if prov.get("is_dry_run") is not False:
            errors.append(f"ERR_DRY_RUN_FORBIDDEN: is_dry_run={prov.get('is_dry_run')!r}")
        if not allow_dirty and prov.get("git_dirty") is not False:
            errors.append(f"ERR_DIRTY_PROVENANCE_TREE: git_dirty={prov.get('git_dirty')!r} != False")
        hw = prov.get("hardware")
        hw_ros = hw.get("rosetta_translated") if isinstance(hw, dict) else None
        if not allow_rosetta and (
            prov.get("rosetta_translated") is not False or hw_ros is not False
        ):
            errors.append(
                f"ERR_ROSETTA_EMULATION_PROVENANCE: provenance.rosetta_translated="
                f"{prov.get('rosetta_translated')!r}, hardware.rosetta_translated={hw_ros!r}"
            )
        if prov.get("script_path") != "tools/run_runtime_benchmarks.py":
            errors.append(f"ERR_BAD_SCRIPT_PATH: {prov.get('script_path')!r}")
        gc = prov.get("git_commit")
        gc_ok = isinstance(gc, str) and len(gc) == 40
        if not gc_ok:
            errors.append(f"ERR_BAD_GIT_COMMIT: {gc!r}")
        else:
            try:
                int(gc, 16)
            except ValueError:
                gc_ok = False
                errors.append(f"ERR_BAD_GIT_COMMIT: {gc!r}")
        ss = prov.get("script_sha256")
        ss_ok = isinstance(ss, str) and len(ss) == 64
        if not ss_ok:
            errors.append(f"ERR_BAD_SCRIPT_SHA256: {ss!r}")
        else:
            script_on_disk = repo_root / "tools" / "run_runtime_benchmarks.py"
            if not script_on_disk.is_file():
                script_on_disk = Path(__file__).resolve()
            expected_ss = hashlib.sha256(script_on_disk.read_bytes()).hexdigest()
            if ss != expected_ss:
                errors.append(f"ERR_STALE_SCRIPT_SHA256: got {ss}, expected {expected_ss}")
            if (
                not allow_dirty
                and gc_ok
                and isinstance(gc, str)
                and gc != "0" * 40
                and (repo_root / ".git").exists()
            ):
                if not _git_commit_exists(gc, repo_root=repo_root):
                    errors.append(
                        f"ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT: {path.name}: commit {gc} is "
                        "missing from local git history (shallow clone or squashed history); run "
                        "'git fetch --unshallow' (fetch-depth: 0) and merge PRs without squashing (--no-ff)"
                    )
                else:
                    blob_sha = _git_show_blob_sha256(
                        gc, "tools/run_runtime_benchmarks.py", repo_root=repo_root
                    )
                    if blob_sha != ss:
                        errors.append(
                            f"ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH: git show {gc}:tools/run_runtime_benchmarks.py "
                            f"sha256={blob_sha} != script_sha256={ss}"
                        )
        for req_field in (
            "os_arch",
            "cpu_brand",
            "python_version",
            "rustc_version",
            "state_file_fstype",
        ):
            v = prov.get(req_field)
            if not (isinstance(v, str) and v.strip()):
                errors.append(f"ERR_MISSING_PROV_{req_field.upper()}")
            elif req_field == "state_file_fstype":
                prov_fstype = v
        if "torch_version" not in prov:
            errors.append("ERR_MISSING_PROV_TORCH_VERSION")
        else:
            tv = prov["torch_version"]
            if tv is None:
                expect_torch = False
            elif isinstance(tv, str) and tv.strip():
                expect_torch = True
            else:
                errors.append(f"ERR_BAD_PROV_TORCH_VERSION: {tv!r}")
        dh = prov.get("dataset_hashes")
        if not (isinstance(dh, dict) and len(dh) >= 1):
            errors.append("ERR_EMPTY_DATASET_HASHES")

    rows = data.get("benchmarks")
    if not isinstance(rows, list) or not rows:
        errors.append("ERR_EMPTY_BENCHMARKS")
        return errors

    required_pos_keys = (
        "python_int",
        "numpy_blas_f64",
        "numpy_int64",
        "rust_1t_single",
        "rust_1t_batch",
        "rust_4t_batch",
        "rust_8t_batch",
        "pcr2_verify_end_to_end_us",
        "pcr2_cli_cold_oneshot_us",
        "pcr2_cli_repeat_verify_with_sha256_us",
        "pcr2_cli_repeat_verify_kernel_us",
        "pcr2_verify_cached_weights_us",
        "pcr2_stream_in_memory_roundtrip_us",
        "pcr2_stream_persisted_state_file_us",
        "pcr2_verify_kernel_only_us",
    )
    seen_triples: set[tuple[int, int, int]] = set()

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"ERR_ROW_NOT_DICT[{idx}]")
            continue
        d2 = row.get("d2")
        k = row.get("k")
        batch = row.get("batch")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (d2, k, batch)):
            errors.append(f"ERR_INVALID_DIMS[{idx}]")
            continue
        seen_triples.add((d2, k, batch))

        if row.get("exact_parity_verified") is not True:
            errors.append(f"ERR_PARITY_NOT_VERIFIED[{idx}]")

        r_fstype = row.get("state_file_fstype")
        if not (isinstance(r_fstype, str) and r_fstype.strip()):
            errors.append(f"ERR_MISSING_STATE_FILE_FSTYPE[{idx}]")
        elif prov_fstype is not None and r_fstype != prov_fstype:
            errors.append(
                f"ERR_MISMATCHED_STATE_FILE_FSTYPE[{idx}]: {r_fstype!r} != {prov_fstype!r}"
            )

        for fk in required_pos_keys:
            val = row.get(fk)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                errors.append(f"ERR_INVALID_LATENCY[{idx}.{fk}]: {val!r}")

        bt_dict = row.get("batch_total_us")
        if not isinstance(bt_dict, dict):
            errors.append(f"ERR_MISSING_BATCH_TOTAL_US[{idx}]")
            bt_dict = {}

        if "torch_cpu" not in row:
            errors.append(f"ERR_MISSING_TORCH_CPU_KEY[{idx}]")
        if "torch_cpu" not in bt_dict:
            errors.append(f"ERR_MISSING_BATCH_TORCH_CPU_KEY[{idx}]")

        if expect_torch is True:
            for t_lbl, tc in (("torch_cpu", row.get("torch_cpu")), ("batch_total_us.torch_cpu", bt_dict.get("torch_cpu"))):
                if isinstance(tc, bool) or not isinstance(tc, (int, float)) or not math.isfinite(tc) or tc <= 0.0:
                    errors.append(f"ERR_TORCH_CPU_MISMATCH_WITH_PROVENANCE[{idx}.{t_lbl}]: expected >0 float, got {tc!r}")
        elif expect_torch is False:
            for t_lbl, tc in (("torch_cpu", row.get("torch_cpu")), ("batch_total_us.torch_cpu", bt_dict.get("torch_cpu"))):
                if tc is not None:
                    errors.append(f"ERR_TORCH_CPU_MISMATCH_WITH_PROVENANCE[{idx}.{t_lbl}]: expected None, got {tc!r}")

        e2e = row.get("pcr2_verify_end_to_end_us")
        cached = row.get("pcr2_verify_cached_weights_us")
        kern = row.get("pcr2_verify_kernel_only_us")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (e2e, cached, kern)):
            if e2e < cached:
                errors.append(f"ERR_PCR2_ORDER_E2E_LT_CACHED[{idx}]: {e2e} < {cached}")
            if cached < kern:
                errors.append(f"ERR_PCR2_ORDER_CACHED_LT_KERNEL[{idx}]: {cached} < {kern}")
            if e2e < kern:
                errors.append(f"ERR_PCR2_ORDER_E2E_LT_KERNEL[{idx}]: {e2e} < {kern}")

        rep_full = row.get("pcr2_cli_repeat_verify_with_sha256_us")
        rep_kern = row.get("pcr2_cli_repeat_verify_kernel_us")
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (rep_full, rep_kern)):
            if rep_full < rep_kern:
                errors.append(f"ERR_PCR2_ORDER_CLI_REPEAT_LT_KERNEL[{idx}]: {rep_full} < {rep_kern}")

    mode_val = prov.get("mode") if isinstance(prov, dict) else "full"
    if mode_val == "full":
        expected_full = {
            (d2, k, b)
            for d2 in FULL_D2_VALUES
            for k in FULL_K_VALUES
            for b in FULL_BATCH_VALUES
        }
        if seen_triples != expected_full:
            errors.append(
                f"ERR_INCOMPLETE_FULL_GRID: missing={sorted(expected_full - seen_triples)}"
            )

    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument(
        "--write",
        action="store_true",
        help="Run full benchmark grid and write results/v2/runtime_benchmarks.json",
    )
    mode_grp.add_argument(
        "--check",
        action="store_true",
        help="Validate committed results/v2/runtime_benchmarks.json (or --in path)",
    )
    mode_grp.add_argument(
        "--quick",
        action="store_true",
        help="Run fast deterministic subset (< 5s) to --out path (or stdout)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON path for --write or --quick",
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=None,
        help="Optional input JSON path for --check (defaults to results/v2/runtime_benchmarks.json)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Optional repository root directory for --check",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow running --write or --quick on a dirty git working tree (for local dev checks)",
    )
    parser.add_argument(
        "--allow-rosetta",
        action="store_true",
        help="Allow running benchmarks under macOS Rosetta x86_64 emulation",
    )
    args = parser.parse_args(argv)

    if args.check:
        chk_root = args.root.resolve()
        target_in = (
            args.in_path
            if args.in_path is not None
            else chk_root / "results" / "v2" / "runtime_benchmarks.json"
        )
        errs = validate_benchmark_json_file(target_in, repo_root=chk_root)
        assert_clean_bytecode_hygiene(chk_root)
        if errs:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[OK] runtime_benchmarks --check passed ({target_in.name})")
        return 0

    payload = run_benchmark_suite(
        quick=bool(args.quick),
        allow_dirty=bool(args.allow_dirty),
        allow_rosetta=bool(args.allow_rosetta),
    )
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if _FORBIDDEN_TARGET_PATH in serialized:
        raise RuntimeError(f"ERR_FORBIDDEN_TOKEN_IN_OUTPUT: {_FORBIDDEN_TARGET_PATH!r}")
    if m_leak := PRIVATE_LEAK_RE.search(serialized):
        raise RuntimeError(f"ERR_FORBIDDEN_TOKEN_IN_OUTPUT: {m_leak.group(0)!r}")

    if args.write:
        out_p = args.out if args.out is not None else DEFAULT_OUT_PATH
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
        tmp_p.write_text(serialized, encoding="utf-8")
        os.replace(tmp_p, out_p)
        errs = validate_benchmark_json_file(
            out_p,
            allow_dirty=bool(args.allow_dirty),
            allow_rosetta=bool(args.allow_rosetta),
        )
        if errs:
            raise RuntimeError(f"ERR_SELF_CHECK_FAILED: {errs}")
        print(f"[OK] wrote {len(payload['benchmarks'])} benchmark rows -> {out_p.name}")
        return 0

    # --quick mode
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized, encoding="utf-8")
        errs = validate_benchmark_json_file(
            args.out,
            allow_dirty=bool(args.allow_dirty),
            allow_rosetta=bool(args.allow_rosetta),
        )
        if errs:
            raise RuntimeError(f"ERR_QUICK_SELF_CHECK_FAILED: {errs}")
    else:
        sys.stdout.write(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
