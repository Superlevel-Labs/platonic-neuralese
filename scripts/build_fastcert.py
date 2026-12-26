#!/usr/bin/env python3
"""Build, cache, and benchmark the Rust certificate kernel (`platonic_fastcert_rs`).

Resolves `cargo` across `CARGO`, `PATH`, and `~/.cargo/bin/cargo`, defaults
`CARGO_TARGET_DIR` to `runtime/platonic_fastcert_rs/target`, compiles with
`cargo build --release --offline`, and atomically stages both the platform shared library
(`runtime/build/libplatonic_fastcert_rs.{dylib,so}`) and the standalone verifier binary
(`runtime/build/platonic-verify`) keyed by the SHA-256 digest of `Cargo.toml` and `src/**/*.rs`.
"""

from __future__ import annotations

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
from collections.abc import Sequence
import ctypes
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CRATE_DIR = REPO_ROOT / "runtime" / "platonic_fastcert_rs"
BUILD_OUT_DIR = REPO_ROOT / "runtime" / "build"
DEFAULT_BENCH_OUT = BUILD_OUT_DIR / "fastcert_legacy_bench.json"
DEFAULT_TARGET_DIR = CRATE_DIR / "target"


def shared_lib_filename(plat: str = sys.platform) -> str:
    """Return platform shared library filename for `platonic_fastcert_rs`."""
    if plat == "darwin":
        return "libplatonic_fastcert_rs.dylib"
    if plat.startswith("linux"):
        return "libplatonic_fastcert_rs.so"
    if plat in ("win32", "cygwin"):
        return "platonic_fastcert_rs.dll"
    raise RuntimeError(f"ERR_UNSUPPORTED_PLATFORM: {plat}")


def cli_binary_filename(plat: str = sys.platform) -> str:
    """Return platform CLI binary filename for `platonic-verify`."""
    if plat in ("win32", "cygwin"):
        return "platonic-verify.exe"
    return "platonic-verify"


def compute_crate_source_sha256(crate_dir: Path = CRATE_DIR) -> str:
    """Compute canonical SHA-256 over `Cargo.toml` and sorted `src/**/*.rs` files."""
    cargo_toml = crate_dir / "Cargo.toml"
    src_dir = crate_dir / "src"
    if not cargo_toml.is_file() or cargo_toml.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_CARGO_TOML: {cargo_toml}")
    if not src_dir.is_dir() or src_dir.is_symlink():
        raise FileNotFoundError(f"ERR_MISSING_RUST_SRC: {src_dir}")

    rs_files = sorted(src_dir.rglob("*.rs"), key=lambda p: p.relative_to(crate_dir).as_posix())
    if not rs_files:
        raise FileNotFoundError(f"ERR_EMPTY_RUST_SRC: {src_dir}")

    hasher = hashlib.sha256()
    for path in [cargo_toml, *rs_files]:
        if path.is_symlink():
            raise ValueError(f"ERR_SYMLINKED_RUST_SOURCE: {path}")
        rel = path.relative_to(crate_dir).as_posix().encode("utf-8")
        data = path.read_bytes()
        hasher.update(len(rel).to_bytes(4, "big"))
        hasher.update(rel)
        hasher.update(len(data).to_bytes(8, "big"))
        hasher.update(data)
    return hasher.hexdigest()


def _compute_cli_stamp_digest(crate_dir: Path = CRATE_DIR) -> str:
    """Match `receipt_codec._compute_rust_cli_digest` so staged `platonic-verify` hits cache."""
    hasher = hashlib.sha256()
    manifest = crate_dir / "Cargo.toml"
    hasher.update(b"FILE:Cargo.toml\n")
    hasher.update(manifest.read_bytes())
    hasher.update(b"\n")
    rs_files: list[Path] = []
    for sub in (crate_dir / "src", crate_dir / "src" / "bin"):
        if sub.is_dir():
            for fpath in sorted(sub.glob("*.rs")):
                rs_files.append(fpath)
    for rs in rs_files:
        rel = rs.relative_to(crate_dir).as_posix()
        hasher.update(f"FILE:{rel}\n".encode("utf-8"))
        hasher.update(rs.read_bytes())
        hasher.update(b"\n")
    hasher.update(f"PLATFORM:{sys.platform}:{platform.machine()}\n".encode("utf-8"))
    hasher.update(b"NATIVE_SINGLE_ARCH:1\n")
    return hasher.hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 digest of a regular file."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def resolve_cargo_binary() -> Path:
    """Resolve `cargo` across `CARGO`, `CARGO_BIN`, `PATH`, and `~/.cargo/bin/cargo`."""
    candidates: list[Path] = []
    for env_key in ("CARGO", "CARGO_BIN"):
        env_cargo = os.environ.get(env_key)
        if env_cargo:
            candidates.append(Path(env_cargo))
    which_cargo = shutil.which("cargo")
    if which_cargo:
        candidates.append(Path(which_cargo))
    candidates.append(Path.home() / ".cargo" / "bin" / "cargo")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("ERR_CARGO_NOT_FOUND: searched CARGO, PATH, and ~/.cargo/bin/cargo")


def _normalize_mac_arch(machine: str) -> str:
    m = machine.lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m


def _read_mach_o_arch(path: Path) -> str | None:
    """Return the architecture in the header of a 64-bit Mach-O file, or None for any other file."""
    with path.open("rb") as fh:
        header = fh.read(8)
    if len(header) != 8 or header[:4] != b"\xcf\xfa\xed\xfe":
        return None
    return {0x0100000C: "arm64", 0x01000007: "x86_64"}.get(int.from_bytes(header[4:], "little"))


def _detect_installed_darwin_targets(cargo_bin: Path, env: dict[str, str]) -> list[str]:
    """Return installed `*-apple-darwin` target triples available to `rustc`."""
    rustc_cand = cargo_bin.parent / "rustc"
    rustc_bin = str(rustc_cand) if rustc_cand.is_file() else (shutil.which("rustc") or "rustc")
    proc = subprocess.run(
        [rustc_bin, "--print", "sysroot"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    rustlib = Path(proc.stdout.strip()) / "lib" / "rustlib"
    if not rustlib.is_dir():
        return []
    found: list[str] = []
    for triple in ("aarch64-apple-darwin", "x86_64-apple-darwin"):
        if (rustlib / triple / "lib").is_dir():
            found.append(triple)
    return found


def _run_cargo_build(
    cargo_bin: Path,
    manifest_path: Path,
    target_dir: Path,
    env: dict[str, str],
    target_triple: str | None = None,
) -> tuple[Path, Path]:
    cmd = [
        str(cargo_bin),
        "build",
        "--manifest-path",
        str(manifest_path),
        "--target-dir",
        str(target_dir),
        "--release",
        "--offline",
    ]
    if target_triple is not None:
        cmd.extend(["--target", target_triple])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and "lock file version" in proc.stderr.lower():
        lock_file = manifest_path.parent / "Cargo.lock"
        if lock_file.is_file():
            lock_file.unlink()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)

    if proc.returncode != 0:
        raise RuntimeError(
            f"ERR_CARGO_BUILD_FAILED (exit {proc.returncode}):\ncmd={' '.join(cmd)}\n{proc.stderr}"
        )

    lib_name = shared_lib_filename()
    bin_name = cli_binary_filename()
    rel_dir = (target_dir / target_triple / "release") if target_triple is not None else (target_dir / "release")
    built_lib = rel_dir / lib_name
    built_bin = rel_dir / bin_name
    if not built_lib.is_file():
        raise FileNotFoundError(f"ERR_MISSING_BUILT_DYLIB: {built_lib}")
    if not built_bin.is_file():
        raise FileNotFoundError(f"ERR_MISSING_BUILT_CLI: {built_bin}")
    return built_lib, built_bin


def build_fastcert(
    crate_dir: Path = CRATE_DIR,
    out_dir: Path = BUILD_OUT_DIR,
    force: bool = False,
) -> Path:
    """Build `platonic_fastcert_rs` (`cdylib` + `platonic-verify`) and return shared library path."""
    src_sha256 = compute_crate_source_sha256(crate_dir)
    lib_name = shared_lib_filename()
    bin_name = cli_binary_filename()
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_lib = out_dir / lib_name
    dest_bin = out_dir / bin_name
    stamp_path = out_dir / f"{lib_name}.sha256"
    bin_stamp_path = out_dir / f"{bin_name}.sha256"
    current_arch = (
        _normalize_mac_arch(platform.machine())
        if sys.platform == "darwin"
        else platform.machine().lower()
    )

    if (
        not force
        and dest_lib.is_file()
        and not dest_lib.is_symlink()
        and dest_bin.is_file()
        and not dest_bin.is_symlink()
        and os.access(dest_bin, os.X_OK)
        and stamp_path.is_file()
        and not stamp_path.is_symlink()
    ):
        try:
            meta = json.loads(stamp_path.read_text(encoding="utf-8"))
            if (
                isinstance(meta, dict)
                and meta.get("source_sha256") == src_sha256
                and meta.get("platform") == sys.platform
                and meta.get("archs") == [current_arch]
                and meta.get("lib_sha256") == compute_file_sha256(dest_lib)
                and meta.get("bin_sha256") == compute_file_sha256(dest_bin)
                and (sys.platform != "darwin" or _read_mach_o_arch(dest_lib) == current_arch)
            ):
                return dest_lib
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    cargo_bin = resolve_cargo_binary()
    default_target = crate_dir / "target" if crate_dir != CRATE_DIR else DEFAULT_TARGET_DIR
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", str(default_target)))
    target_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    cargo_parent = str(cargo_bin.parent)
    existing_path = env.get("PATH", "")
    env["PATH"] = f"{cargo_parent}:{existing_path}" if existing_path else cargo_parent
    env["CARGO_TARGET_DIR"] = str(target_dir)

    manifest_path = crate_dir / "Cargo.toml"
    pid = os.getpid()
    tmp_dest = out_dir / f".tmp.{pid}.{lib_name}"
    tmp_bin = out_dir / f".tmp.{pid}.{bin_name}"

    try:
        if sys.platform == "darwin":
            darwin_targets = _detect_installed_darwin_targets(cargo_bin, env)
            req_triple = (
                "aarch64-apple-darwin" if current_arch == "arm64" else "x86_64-apple-darwin"
            )
            remedy = (
                f"Run `rustup target add {req_triple}`, or use a Python of the architecture for "
                "which this Rust installation builds."
            )
            if darwin_targets and req_triple not in darwin_targets:
                raise RuntimeError(
                    f"ERR_RUST_TARGET_NOT_INSTALLED: this Python runs as {current_arch}, and the Rust "
                    f"installation of {cargo_bin} has no target {req_triple}. {remedy}"
                )
            # With no target list Rust builds for its own host. The built file shows which that is.
            triple = req_triple if darwin_targets else None
            built_lib, built_bin = _run_cargo_build(cargo_bin, manifest_path, target_dir, env, triple)
            built_arch = _read_mach_o_arch(built_lib)
            if built_arch != current_arch:
                raise RuntimeError(
                    f"ERR_WRONG_LIBRARY_ARCHITECTURE: {built_lib} is built for "
                    f"{built_arch or 'an unknown architecture'}, and this Python, which runs as "
                    f"{current_arch}, cannot load it. {remedy}"
                )
            shutil.copy2(built_lib, tmp_dest)
            shutil.copy2(built_bin, tmp_bin)
            built_archs = [built_arch]
        else:
            built_lib, built_bin = _run_cargo_build(cargo_bin, manifest_path, target_dir, env, None)
            shutil.copy2(built_lib, tmp_dest)
            shutil.copy2(built_bin, tmp_bin)
            built_archs = [current_arch]

        os.chmod(tmp_bin, 0o755)
        lib_sha256 = compute_file_sha256(tmp_dest)
        bin_sha256 = compute_file_sha256(tmp_bin)
        os.replace(tmp_dest, dest_lib)
        os.replace(tmp_bin, dest_bin)

        stamp_payload = {
            "source_sha256": src_sha256,
            "lib_sha256": lib_sha256,
            "bin_sha256": bin_sha256,
            "platform": sys.platform,
            "archs": built_archs,
        }
        tmp_stamp = out_dir / f".tmp.{pid}.{lib_name}.sha256"
        tmp_stamp.write_text(json.dumps(stamp_payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_stamp, stamp_path)

        tmp_bin_stamp = out_dir / f".tmp.{pid}.{bin_name}.sha256"
        tmp_bin_stamp.write_text(_compute_cli_stamp_digest(crate_dir) + "\n", encoding="utf-8")
        os.replace(tmp_bin_stamp, bin_stamp_path)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        if tmp_bin.exists():
            tmp_bin.unlink(missing_ok=True)

    return dest_lib


def _fraction_evaluate_firewall(
    Q_frac: list[list[Fraction]],
    h_frac: list[Fraction],
    q_frac: Fraction,
    tau_frac: Fraction,
    eps_align_sq_frac: Fraction,
    eps_null_sq_frac: Fraction,
    z_frac: list[Fraction],
    s_int: int,
) -> tuple[str, list[int] | None]:
    """Exact `fractions.Fraction` reference for `evaluateFirewall` at scale `s_int`."""
    d2 = len(Q_frac)
    k = len(h_frac)
    u2_frac = [Fraction(0) for _ in range(k)]
    for i in range(d2):
        zi = z_frac[i]
        q_row = Q_frac[i]
        for j in range(k):
            u2_frac[j] += q_row[j] * zi

    null_sq_frac = Fraction(0)
    for i in range(d2):
        q_row = Q_frac[i]
        proj_i = Fraction(0)
        for j in range(k):
            proj_i += q_row[j] * u2_frac[j]
        res_i = z_frac[i] - proj_i
        null_sq_frac += res_i * res_i

    if null_sq_frac > eps_null_sq_frac:
        return ("RejectNullAnomaly", None)

    # u2_int = s^2 * u2_frac, q_frac = q_int / s^2 => u2_frac / q_frac == u2_int / q_int
    code: list[int] = []
    for j in range(k):
        ratio = u2_frac[j] / q_frac
        code.append(ratio.numerator // ratio.denominator)

    dot_hq = Fraction(0)
    l1_h = Fraction(0)
    norm_sq_h = Fraction(0)
    for j in range(k):
        hj = h_frac[j]
        dot_hq += hj * (q_frac * code[j])
        l1_h += abs(hj)
        norm_sq_h += hj * hj

    m_eff = dot_hq - q_frac * l1_h - tau_frac
    if m_eff >= 0 and norm_sq_h * eps_align_sq_frac <= m_eff * m_eff:
        return ("PassQuantized", code)
    return ("AbstainMargin", None)


def _overflow_probe(fast_cert: Any, rational_cert: Any, k: int, d: int = 4096, scale: int = 10**6) -> dict[str, Any]:
    """Ask the library for a value beyond `i128`, and compare the fallback on Python integers."""
    Q = [[scale if i == j else 0 for j in range(k)] for i in range(d)]
    z = [10**6] * d
    out_lo, out_hi = ctypes.c_uint64(0), ctypes.c_int64(0)
    ffi_status = fast_cert.load_fastcert_cdll().platonic_null_residual_sq(
        scale,
        (ctypes.c_int64 * (d * k))(*[val for row in Q for val in row]),
        d,
        k,
        (ctypes.c_int64 * d)(*z),
        ctypes.byref(out_lo),
        ctypes.byref(out_hi),
    )
    t0 = time.perf_counter()
    val, used_fast = fast_cert.fast_null_residual_sq(scale, Q, z)
    t1 = time.perf_counter()
    return {
        "d": d,
        "k": k,
        "scale": scale,
        "ffi_status": ffi_status,
        "used_rust_fastpath": used_fast,
        "exact_bigint_parity": bool(val == rational_cert.NullResidualSq(scale, Q, z) and not used_fast),
        "escalation_latency_us": round((t1 - t0) * 1e6, 2),
    }


def run_benchmark(
    dims: Sequence[int] = (512, 2048, 2560, 4096),
    n_vectors: int = 200,
    k: int = 8,
    m_facets: int = 3,
    scale: int = 10_000,
    quant_step: int = 64,
    out_path: Path = DEFAULT_BENCH_OUT,
) -> dict[str, Any]:
    """Benchmark Rust `i128` + `u256` vs Python `int` and `fractions.Fraction` across `dims`."""
    build_fastcert(force=False)
    py_root = str(REPO_ROOT / "python")
    if py_root not in sys.path:
        sys.path.insert(0, py_root)

    from platonic import fast_cert, rational_cert

    fast_cert.load_fastcert_cdll()
    rng = random.Random(20261114)

    dim_records: list[dict[str, Any]] = []
    by_dim: dict[str, Any] = {}
    all_parity_ok = True
    all_fastpath = True

    s_frac = Fraction(scale)
    s2_frac = s_frac * s_frac
    s3_frac = s2_frac * s_frac
    s4_frac = s2_frac * s2_frac
    s6_frac = s3_frac * s3_frac

    for d in dims:
        # Near-orthonormal integer-scaled Stiefel frame Q (top k rows ~ scale * I_k + small perturbations)
        Q: list[list[int]] = []
        for i in range(d):
            row = [rng.randint(-8, 8) for _ in range(k)]
            if i < k:
                row[i] += scale
            Q.append(row)

        h = [rng.choice([-3000, -2000, 2500, 4000]) for _ in range(k)]
        H = [[rng.randint(-3000, 3000) or 1000 for _ in range(k)] for _ in range(m_facets)]
        tau_int = -500_000_000
        tau_poly = [-500_000_000 for _ in range(m_facets)]
        eps_align_sq = 2_500_000_000_000

        vectors: list[list[int]] = []
        clean_nulls: list[int] = []
        for idx in range(n_vectors):
            z = [rng.randint(-400, 400) for _ in range(d)]
            for j in range(k):
                z[j] = rng.randint(1500, 6000)
            if idx % 5 == 0:
                # Inject suprathreshold null-space energy on 20% of vectors
                z[k] += scale * 3
            vectors.append(z)
            if idx < 16:
                clean_nulls.append(rational_cert.NullResidualSq(scale, Q, z))

        eps_null_sq = sorted(clean_nulls)[len(clean_nulls) // 2] * 2

        Q_packed = fast_cert.pack_matrix(Q)
        h_packed = fast_cert.pack_vector(h)
        H_packed = fast_cert.pack_matrix(H)
        vecs_packed = [fast_cert.pack_vector(z) for z in vectors]

        # Warmup Rust fastpath
        for z_p in vecs_packed[:8]:
            fast_cert.fast_evaluate_firewall(
                Q_packed, h_packed, scale, quant_step, tau_int, eps_align_sq, eps_null_sq, z_p
            )
            fast_cert.fast_null_residual_sq(scale, Q_packed, z_p)
            fast_cert.fast_polyhedral_cert(Q_packed, H_packed, tau_poly, eps_align_sq, z_p)

        # 1. Measure Rust i128 + u256 kernel (pre-packed frame & vectors)
        rust_fw_out: list[tuple[str, list[int] | None]] = []
        t0 = time.perf_counter()
        for z_p in vecs_packed:
            tag, code, used_fast = fast_cert.fast_evaluate_firewall(
                Q_packed, h_packed, scale, quant_step, tau_int, eps_align_sq, eps_null_sq, z_p
            )
            if not used_fast:
                all_fastpath = False
            rust_fw_out.append((tag, code))
        t1 = time.perf_counter()
        rust_fw_us = (t1 - t0) / n_vectors * 1e6

        rust_null_out: list[int] = []
        t0 = time.perf_counter()
        for z_p in vecs_packed:
            val, used_fast = fast_cert.fast_null_residual_sq(scale, Q_packed, z_p)
            if not used_fast:
                all_fastpath = False
            rust_null_out.append(val)
        t1 = time.perf_counter()
        rust_null_us = (t1 - t0) / n_vectors * 1e6

        rust_poly_out: list[bool] = []
        t0 = time.perf_counter()
        for z_p in vecs_packed:
            ok_p, used_fast = fast_cert.fast_polyhedral_cert(
                Q_packed, H_packed, tau_poly, eps_align_sq, z_p
            )
            if not used_fast:
                all_fastpath = False
            rust_poly_out.append(ok_p)
        t1 = time.perf_counter()
        rust_poly_us = (t1 - t0) / n_vectors * 1e6

        # Also measure Rust with pre-packed model frame Q and fresh unpacked list[int] z2
        t0 = time.perf_counter()
        for z_raw in vectors:
            fast_cert.fast_evaluate_firewall(
                Q_packed, h_packed, scale, quant_step, tau_int, eps_align_sq, eps_null_sq, z_raw
            )
        t1 = time.perf_counter()
        rust_unpacked_z_fw_us = (t1 - t0) / n_vectors * 1e6

        # 2. Measure Pure-Python int fallback
        py_int_fw_out: list[tuple[str, list[int] | None]] = []
        t0 = time.perf_counter()
        for z_raw in vectors:
            py_int_fw_out.append(
                fast_cert._py_evaluate_firewall(
                    Q, d, k, h, scale, quant_step, tau_int, eps_align_sq, eps_null_sq, z_raw
                )
            )
        t1 = time.perf_counter()
        py_int_fw_us = (t1 - t0) / n_vectors * 1e6

        py_int_null_out: list[int] = []
        t0 = time.perf_counter()
        for z_raw in vectors:
            py_int_null_out.append(rational_cert.NullResidualSq(scale, Q, z_raw))
        t1 = time.perf_counter()
        py_int_null_us = (t1 - t0) / n_vectors * 1e6

        # 3. Measure Pure-Python fractions.Fraction exact rational reference
        Q_frac = [[Fraction(val, scale) for val in row] for row in Q]
        h_frac = [Fraction(val, scale) for val in h]
        q_frac = Fraction(quant_step, scale * scale)
        tau_frac = Fraction(tau_int, int(s3_frac))
        eps_align_frac = Fraction(eps_align_sq, int(s4_frac))
        eps_null_frac = Fraction(eps_null_sq, int(s6_frac))
        vecs_frac = [[Fraction(val, scale) for val in z] for z in vectors]

        frac_fw_out: list[tuple[str, list[int] | None]] = []
        t0 = time.perf_counter()
        for z_f in vecs_frac:
            frac_fw_out.append(
                _fraction_evaluate_firewall(
                    Q_frac, h_frac, q_frac, tau_frac, eps_align_frac, eps_null_frac, z_f, scale
                )
            )
        t1 = time.perf_counter()
        py_frac_fw_us = (t1 - t0) / n_vectors * 1e6

        parity_ok = (
            rust_fw_out == py_int_fw_out
            and rust_fw_out == frac_fw_out
            and rust_null_out == py_int_null_out
            and all(
                rust_poly_out[idx]
                == fast_cert._py_polyhedral_cert(Q, d, m_facets, k, H, tau_poly, eps_align_sq, vectors[idx])
                for idx in range(n_vectors)
            )
        )
        if not parity_ok:
            all_parity_ok = False

        rec = {
            "d": d,
            "k": k,
            "m_facets": m_facets,
            "n_vectors": n_vectors,
            "rust_i128_per_vec_us": round(rust_fw_us, 3),
            "rust_i128_null_residual_per_vec_us": round(rust_null_us, 3),
            "rust_i128_polyhedral_per_vec_us": round(rust_poly_us, 3),
            "rust_i128_unpacked_z_per_vec_us": round(rust_unpacked_z_fw_us, 3),
            "python_int_per_vec_us": round(py_int_fw_us, 3),
            "python_int_null_residual_per_vec_us": round(py_int_null_us, 3),
            "python_fraction_per_vec_us": round(py_frac_fw_us, 3),
            "speedup_vs_fraction": round(py_frac_fw_us / rust_fw_us, 2),
            "speedup_vs_python_int": round(py_int_fw_us / rust_fw_us, 2),
            "unpacked_speedup_vs_fraction": round(py_frac_fw_us / rust_unpacked_z_fw_us, 2),
            "parity_matches": n_vectors if parity_ok else 0,
            "parity_ok": parity_ok,
        }
        dim_records.append(rec)
        by_dim[str(d)] = rec
        by_dim[f"d_{d}"] = rec

    d4096 = by_dim["4096"]
    d2560 = by_dim["2560"]
    d2048 = by_dim["2048"]
    d512 = by_dim["512"]

    payload: dict[str, Any] = {
        "schema_version": "0.2.0",
        "crate_name": "platonic_fastcert_rs",
        "crate_source_sha256": compute_crate_source_sha256(),
        "host_platform": sys.platform,
        "host_arch": platform.machine(),
        "python_version": sys.version.split()[0],
        "n_vectors": n_vectors,
        "k": k,
        "m_facets": m_facets,
        "scale": scale,
        "quant_step": quant_step,
        "all_parity_checks_passed": all_parity_ok,
        "all_fastpath_used": all_fastpath,
        "d512_rust_firewall_us": d512["rust_i128_per_vec_us"],
        "d512_fraction_firewall_us": d512["python_fraction_per_vec_us"],
        "d512_speedup_vs_fraction": d512["speedup_vs_fraction"],
        "d2048_rust_firewall_us": d2048["rust_i128_per_vec_us"],
        "d2048_fraction_firewall_us": d2048["python_fraction_per_vec_us"],
        "d2048_speedup_vs_fraction": d2048["speedup_vs_fraction"],
        "d2560_rust_firewall_us": d2560["rust_i128_per_vec_us"],
        "d2560_fraction_firewall_us": d2560["python_fraction_per_vec_us"],
        "d2560_speedup_vs_fraction": d2560["speedup_vs_fraction"],
        "d4096_rust_firewall_us": d4096["rust_i128_per_vec_us"],
        "d4096_fraction_firewall_us": d4096["python_fraction_per_vec_us"],
        "d4096_speedup_vs_fraction": d4096["speedup_vs_fraction"],
        "d4096_speedup_vs_python_int": d4096["speedup_vs_python_int"],
        "dimensions": dim_records,
        "by_dim": by_dim,
        "overflow_escalation_probe": _overflow_probe(fast_cert, rational_cert, k),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and benchmark platonic_fastcert_rs.")
    parser.add_argument("--force", action="store_true", help="Force Cargo rebuild ignoring cache.")
    parser.add_argument("--print-path", action="store_true", help="Print built shared lib path.")
    parser.add_argument("--benchmark", action="store_true", help="Run d={512,2048,2560,4096} benchmark.")
    parser.add_argument("--n-vectors", type=int, default=200, help="Vectors per dimension in benchmark.")
    parser.add_argument("--out", type=Path, default=DEFAULT_BENCH_OUT, help="Benchmark JSON output path.")
    args = parser.parse_args()

    built_path = build_fastcert(force=args.force)
    if args.benchmark:
        res = run_benchmark(n_vectors=args.n_vectors, out_path=args.out)
        if not res["all_parity_checks_passed"] or not res["all_fastpath_used"]:
            raise SystemExit("ERR_BENCHMARK_PARITY_FAILED")
        if not res["overflow_escalation_probe"]["exact_bigint_parity"]:
            raise SystemExit("ERR_BENCHMARK_OVERFLOW_PROBE_FAILED")
        print(
            f"[OK] Benchmark written to {args.out}: "
            f"d=4096 Rust={res['d4096_rust_firewall_us']} us vs "
            f"Fraction={res['d4096_fraction_firewall_us']} us "
            f"({res['d4096_speedup_vs_fraction']}x speedup)"
        )
        return 0

    if args.print_path:
        print(built_path)
    else:
        src_sha = compute_crate_source_sha256()
        print(f"[OK] Built {built_path} (source_sha256={src_sha[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
