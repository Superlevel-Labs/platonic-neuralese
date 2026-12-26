#!/usr/bin/env python3
"""Security hardening and wire-specification conformance tests (R1, R2, R4, R5).

Covers:
1. R1: Pre-allocation header & payload-bound validation on unsigned and signed `PLATPCR2`
   frames with `(n_slots=1, d2=0xFFFFFFFF)` and `(n_slots=65536, d2=65537)`: exact error codes,
   bounded peak allocation in process (`tracemalloc`), bounded peak resident memory of the
   child processes, and loose CPU-time guards, plus `MAX_STREAM_FRAME_BYTES == 64 MiB`. The
   wall-clock bounds of these tests (`< 50 ms` in process, `< 250 ms` per one-shot
   CLI run) are asserted only when the environment variable `PLATONIC_STRICT_TIMING` is set to
   something other than `0`: they depend on machine speed and load. By default nothing but the
   hang-guard timeouts depends on wall-clock time; those timeouts and the in-process CPU-time
   guard (several hundred times the cost measured when it was written) are the only fixed
   durations that a slow machine could exceed.
2. R2: Persistent `--state-file` epoch ratchet (`EpochRatchetStore`) across CLI restarts,
   `ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE` when `--monotonic-epochs` is passed to one-shot
   `verify` without `--state-file`, `ERR_PCR2_NON_MONOTONIC_EPOCH` on replay, and fail-closed
   preservation of truncated/corrupt state files without overwriting.
3. R5: Rejection of all 8 canonical RFC 8032 small-order Ed25519 torsion public keys
   (`[8]A == neutral`) in both keyring loading (`ERR_KEYRING_INVALID_PUBKEY`) and signature
   verification (`ERR_PCR2_SMALL_ORDER_PUBKEY`), plus `Cargo.toml` `version = "2.0.0"` and
   documented C-FFI safety contract in `src/lib.rs` and `docs/PCR_SPEC.md`.
4. R4: Automated Markdown table parser over `docs/PCR_SPEC.md` Section 1 verifying exact
   scalar order/offsets (`s: i64`, `s_mah: i128`, `s_span: i128`, `q_step: i128`, `eps_*: i128`),
   order, element types and lengths of the tensors,
   `r = 0` & `r_span = 0` wire encoding (`len(mu_span) == 0` when `r_span == 0`), and
   `body_sha256` vs `file_sha256` digests against `receipt_codec.py` and `platonic-verify`.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from collections.abc import Callable, Iterator
import contextlib
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import threading
import time
import tracemalloc
from typing import Any

import pytest

from platonic import fast_cert, receipt_codec, sdk
from platonic.fast_cert import fast_ed25519_verify
from platonic.receipt_codec import (
    EXIT_OK,
    EXIT_TAMPER_OR_CORRUPT,
    FORMAT_VERSION_V2,
    KeyringStreamReceiptVerifier,
    MAX_STREAM_FRAME_BYTES,
    NO_HALTED_SLOT,
    PCR2_AUTH_ED25519,
    PCR2_AUTH_UNSIGNED,
    PCR2_MAGIC,
    PCRW_HEADER_LEN,
    PCRW_FORMAT_VERSION,
    PCRW_SCALARS_LEN,
    PCR_MODE_MULTISLOT,
    PCR_MODE_SINGLE_SLOT,
    ReceiptFormatError,
    SHA256_LEN,
    SLOT_DECISION_PASS_QUANTIZED,
    StreamReceiptVerifier,
    build_keyring_manifest,
    build_pcr2_sig_prefix,
    decode_receipt_pcr_v2,
    decode_weights_pcrw,
    ed25519_pubkey_from_seed_py,
    ed25519_sign_py,
    ed25519_verify_py,
    encode_receipt_pcr,
    encode_receipt_pcr_v2,
    encode_weights_pcrw,
    ensure_platonic_verify_cli,
    verify_receipt_cli,
    verify_receipt_keyring_cli,
    verify_receipt_keyring_python,
    verify_receipt_python,
    write_keyring_bundle_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PCR_SPEC_MD = REPO_ROOT / "docs" / "PCR_SPEC.md"
CARGO_TOML = REPO_ROOT / "runtime" / "platonic_fastcert_rs" / "Cargo.toml"
LIB_RS = REPO_ROOT / "runtime" / "platonic_fastcert_rs" / "src" / "lib.rs"

_PCR2_HEADER_STRUCT = struct.Struct("<8sIBBBBIIIIQQ32s32s64s")
_ED25519_L = (1 << 252) + 27742317777372353535851937790883648493

# All 8 canonical RFC 8032 small-order torsion points A on Edwards25519 satisfying [8]A == (0, 1).
RFC8032_SMALL_ORDER_PUBKEYS_HEX: tuple[str, ...] = (
    "0000000000000000000000000000000000000000000000000000000000000000",  # order 4 (y=0, sign=0)
    "0000000000000000000000000000000000000000000000000000000000000080",  # order 4 (y=0, sign=1)
    "0100000000000000000000000000000000000000000000000000000000000000",  # order 1 (neutral (0, 1))
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",  # order 8
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",  # order 8
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",  # order 8
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",  # order 8
    "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",  # order 2 ((0, p-1))
)


def _cap_child_memory_512mb() -> None:
    """Cap child address space to 512 MiB so any multi-GiB resize fails instantaneously.

    A platform may refuse the limit (macOS did when this was written: `setrlimit` raised `ValueError`);
    the call is then skipped, and the peak-resident-memory assertions below are the check that remains.
    """
    limit_bytes = 512 * 1024 * 1024
    for rname in ("RLIMIT_AS", "RLIMIT_DATA"):
        rconst = getattr(resource, rname, None)
        if rconst is not None:
            try:
                _cur, hard = resource.getrlimit(rconst)
                resource.setrlimit(rconst, (min(limit_bytes, hard), hard))
            except (ValueError, OSError):
                pass


# ---------------------------------------------------------------------------
# Resource bounds for the oversized-input tests
#
# By default these tests assert the property itself (how much memory a rejection uses) and the exact
# error codes; neither depends on machine speed or load. They also assert loose bounds on the CPU time of
# a rejection (below), which catch work done once per declared element. The wall-clock bounds are
# asserted as well when PLATONIC_STRICT_TIMING is set to something other than "0".
# ---------------------------------------------------------------------------

STRICT_TIMING = os.environ.get("PLATONIC_STRICT_TIMING", "0") not in ("", "0")
STRICT_IN_PROCESS_SECONDS = 0.050
STRICT_ONE_SHOT_CLI_SECONDS = 0.250
STRICT_ONE_SHOT_CLI_TIMEOUT_SECONDS = 1.0

# Subprocess timeout used by default. It only stops a hung child; no assertion depends on it. A child
# run here takes milliseconds, so 30 s leaves room for a loaded machine. The limit also bounds how long
# a defective child can go on allocating on a platform that offers neither the 512 MiB cap nor the
# memory reading the launcher below uses.
HANG_GUARD_SECONDS = 30.0

# CPU time one rejection may use, asserted by default. CPU time counts only the time the code under test
# was running, so load from other processes moves it far less than it moves wall-clock time: on the
# machine this was written on (macOS on arm64) the largest in-process figure was 6 ms at load average 17
# and 9 ms at load average 77. The guards are meant to catch work done once per declared element (the
# first two entries of `malicious_specs` each declare about 4.3e9 elements) and to sit far above an
# honest rejection. A smaller slowdown passes by default and is caught only with PLATONIC_STRICT_TIMING:
# a Python loop capped at 20 million elements, about 0.2 s, was one such.
#
# In process the guard is a fixed figure. The costly step of a rejection is one pure-Python Ed25519
# verification of a signed frame, which accounts for the figures above. A Python loop over the declared
# elements, planted in a scratch copy, used about 50 s.
IN_PROCESS_CPU_GUARD_SECONDS = 5.0

# For a child the guard is relative, so that it does not depend on the speed of the machine: a rejection
# may use `CHILD_CPU_GUARD_FACTOR` times the CPU time (user plus system) of the same binary verifying an
# honest frame, or `CHILD_CPU_GUARD_FLOOR_SECONDS` if that is larger. In the same two measurements
# honest and malicious runs both used 2 to 8 ms. A Rust loop over the declared elements, one addition
# per element and no allocation, planted in a scratch copy, used about 1.5 s.
CHILD_CPU_GUARD_FACTOR = 100.0
CHILD_CPU_GUARD_FLOOR_SECONDS = 0.25

# Peak Python allocation allowed while one small malicious input is rejected in process. The inputs are a
# few hundred bytes (or a path); a decoder that sized a buffer from the declared dimensions, or read an
# oversized file before checking its size, would need at least `MAX_STREAM_FRAME_BYTES` (64 MiB).
PY_PEAK_ALLOC_BOUND_BYTES = 8 * 1024 * 1024

# Peak resident memory a child may use above the same binary handling an honest frame. Reading one
# oversized frame costs at least `MAX_STREAM_FRAME_BYTES` (64 MiB) more; a buffer sized from the declared
# dimensions costs gigabytes.
CHILD_PEAK_RSS_SLACK_BYTES = 16 * 1024 * 1024

# Runs one command under the same limits as `_cap_child_memory_512mb` and reports the child's peak
# resident memory and its CPU time (user plus system). The launcher is a fresh, small interpreter with
# exactly one child, so its `RUSAGE_CHILDREN` figures belong to that child alone. In the pytest process
# the same figures cover every child any test has run, which says nothing about one run. On Linux the
# peak also covers the moment between fork and exec, when the child is still a copy of the launcher;
# the honest run and the malicious run share that floor, and the bound compares the two.
#
# Where the platform refuses the cap (macOS), the launcher itself stops a child whose memory passes the
# same 512 MiB: it reads the child's resident memory every 20 ms (macOS: `proc_pid_rusage`; Linux:
# `/proc/<pid>/statm`) and kills the child above that figure, so a defective build that sizes a buffer
# from the declared dimensions cannot fill the machine while it is being tested. `_run_child_measured`
# fails when that happens. On a platform with neither reading the launcher only waits; the hang guard
# is then the one limit.
_MEASURED_CHILD_LAUNCHER = r"""
import json, resource, subprocess, sys, time

MEMORY_STOP_BYTES = 512 * 1024 * 1024

def _cap():
    limit_bytes = 512 * 1024 * 1024
    for rname in ("RLIMIT_AS", "RLIMIT_DATA"):
        rconst = getattr(resource, rname, None)
        if rconst is not None:
            try:
                _cur, hard = resource.getrlimit(rconst)
                resource.setrlimit(rconst, (min(limit_bytes, hard), hard))
            except (ValueError, OSError):
                pass

def _memory_reader():
    # Returns a function from a process id to the bytes of memory that process holds now (-1 if the
    # reading fails), or None on a platform where this launcher has no way to read it.
    if sys.platform == "darwin":
        try:
            import ctypes
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
            info = (ctypes.c_uint64 * 12)()  # struct rusage_info_v0: a 16-byte uuid, then ten 64-bit fields

            def read(pid):
                if libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(0), ctypes.byref(info)) != 0:
                    return -1
                return max(int(info[8]), int(info[9]))  # ri_resident_size, ri_phys_footprint

            return read
        except (OSError, AttributeError, ImportError):
            return None
    if sys.platform.startswith("linux"):
        page = resource.getpagesize()

        def read(pid):
            try:
                with open("/proc/%d/statm" % pid) as fh:
                    return int(fh.read().split()[1]) * page
            except (OSError, ValueError, IndexError):
                return -1

        return read
    return None

timeout_s = float(sys.argv[1])
stdin_path = sys.argv[2]
cmd = sys.argv[3:]
stdin = subprocess.DEVNULL if stdin_path == "-" else open(stdin_path, "rb")
read_memory = _memory_reader()
proc = subprocess.Popen(
    cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=_cap
)
deadline = time.monotonic() + timeout_s
stopped_at_bytes = 0
while True:
    left = deadline - time.monotonic()
    try:
        out, err = proc.communicate(timeout=max(0.0, left if read_memory is None else min(left, 0.02)))
        break
    except subprocess.TimeoutExpired:
        if time.monotonic() >= deadline:
            proc.kill()
            proc.communicate()
            raise
        if read_memory is not None and not stopped_at_bytes:
            held = read_memory(proc.pid)
            if held > MEMORY_STOP_BYTES:
                stopped_at_bytes = held
                proc.kill()
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, kibibytes elsewhere
print(json.dumps({
    "returncode": proc.returncode,
    "stdout": out,
    "stderr": err,
    "peak_rss_bytes": usage.ru_maxrss * scale,
    "cpu_seconds": usage.ru_utime + usage.ru_stime,
    "stopped_at_bytes": stopped_at_bytes,
}))
"""

# CPU time of the calling thread where the platform has that clock, else of the whole process.
_cpu_clock: Callable[[], float] = getattr(time, "thread_time", time.process_time)


@contextlib.contextmanager
def _traced_peak() -> Iterator[dict[str, int]]:
    """Record in `["peak_bytes"]` the peak of Python allocations made inside the block, above the level at entry."""
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    out = {"peak_bytes": -1}
    try:
        tracemalloc.reset_peak()
        base, _peak0 = tracemalloc.get_traced_memory()
        try:
            yield out
        finally:
            _cur, peak = tracemalloc.get_traced_memory()
            out["peak_bytes"] = peak - base
    finally:
        if started_here:
            tracemalloc.stop()


def _reject_in_process(call: Callable[[], Any], what: str) -> Any:
    """Run `call()` on a malicious input and return its result, or the `ReceiptFormatError` it raised.

    The call is run twice. The first run is not traced and must use less than `IN_PROCESS_CPU_GUARD_SECONDS`
    of CPU time; with `PLATONIC_STRICT_TIMING` it must also finish within `STRICT_IN_PROCESS_SECONDS` of
    wall-clock time. The second run is traced and must allocate less than `PY_PEAK_ALLOC_BOUND_BYTES`.
    """

    def once() -> Any:
        try:
            return call()
        except ReceiptFormatError as exc:
            return exc

    c0 = _cpu_clock()
    t0 = time.perf_counter()
    once()
    dt = time.perf_counter() - t0
    cpu = _cpu_clock() - c0
    assert cpu < IN_PROCESS_CPU_GUARD_SECONDS, (
        f"{what} used {cpu:.4f}s of CPU time; the guard is {IN_PROCESS_CPU_GUARD_SECONDS}s"
    )
    if STRICT_TIMING:
        assert dt < STRICT_IN_PROCESS_SECONDS, f"{what} took {dt:.4f}s (PLATONIC_STRICT_TIMING is set)"
    with _traced_peak() as mem:
        outcome = once()
    assert 0 <= mem["peak_bytes"] < PY_PEAK_ALLOC_BOUND_BYTES, (
        f"{what} allocated {mem['peak_bytes']} bytes at peak; bound is {PY_PEAK_ALLOC_BOUND_BYTES}"
    )
    return outcome


def _timed_if_strict(call: Callable[[], Any], what: str) -> Any:
    """Run `call()` and return its result; with `PLATONIC_STRICT_TIMING` it must finish within `STRICT_IN_PROCESS_SECONDS`."""
    t0 = time.perf_counter()
    out = call()
    dt = time.perf_counter() - t0
    if STRICT_TIMING:
        assert dt < STRICT_IN_PROCESS_SECONDS, f"{what} took {dt:.4f}s (PLATONIC_STRICT_TIMING is set)"
    return out


def _run_child_measured(
    cmd: list[str], what: str, *, stdin_path: Path | None = None, strict_timed: bool = False
) -> dict[str, Any]:
    """Run `cmd` under the 512 MiB cap and return `returncode`, `stdout`, `stderr`, `peak_rss_bytes` and `cpu_seconds`.

    The timeout is a hang guard. A child that the launcher stopped because its memory passed 512 MiB
    fails here. With `strict_timed` and `PLATONIC_STRICT_TIMING`, the command is first run
    directly (no launcher, one-second timeout) and must finish within `STRICT_ONE_SHOT_CLI_SECONDS`.
    A platform that reports no peak resident memory for the child fails here: the memory bound in
    `_assert_child_rss_near` compares two such readings and would otherwise pass without testing anything.
    """
    if strict_timed and STRICT_TIMING:
        t0 = time.perf_counter()
        subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=STRICT_ONE_SHOT_CLI_TIMEOUT_SECONDS,
            preexec_fn=_cap_child_memory_512mb,
            check=False,
        )
        dt = time.perf_counter() - t0
        assert dt < STRICT_ONE_SHOT_CLI_SECONDS, f"{what} took {dt:.4f}s (PLATONIC_STRICT_TIMING is set)"
    outer = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _MEASURED_CHILD_LAUNCHER,
            str(HANG_GUARD_SECONDS),
            "-" if stdin_path is None else str(stdin_path),
            *cmd,
        ],
        capture_output=True,
        text=True,
        timeout=HANG_GUARD_SECONDS + 60.0,
        check=False,
    )
    assert outer.returncode == 0, f"{what}: launcher failed (rc={outer.returncode}): {outer.stderr!r}"
    res: dict[str, Any] = json.loads(outer.stdout)
    assert not res["stopped_at_bytes"], (
        f"{what}: the launcher stopped the child because it held {res['stopped_at_bytes']} bytes of memory, "
        f"more than the 512 MiB a child may use here"
    )
    assert res["peak_rss_bytes"] > 0, (
        f"{what}: the platform reported no peak resident memory for the child "
        f"(ru_maxrss={res['peak_rss_bytes']}), so the memory bound cannot be checked here"
    )
    return res


def _assert_child_rss_near(res: dict[str, Any], baseline: dict[str, Any], what: str) -> None:
    """Assert that the child in `res` peaked within `CHILD_PEAK_RSS_SLACK_BYTES` of the honest `baseline` run."""
    limit = baseline["peak_rss_bytes"] + CHILD_PEAK_RSS_SLACK_BYTES
    assert res["peak_rss_bytes"] <= limit, (
        f"{what}: child peak resident memory {res['peak_rss_bytes']} bytes exceeds "
        f"{limit} (honest run {baseline['peak_rss_bytes']} + {CHILD_PEAK_RSS_SLACK_BYTES})"
    )


def _assert_child_cpu_bounded(res: dict[str, Any], baseline: dict[str, Any], what: str) -> None:
    """Assert that the child in `res` used at most `CHILD_CPU_GUARD_FACTOR` times the CPU time of the honest run.

    The limit is never below `CHILD_CPU_GUARD_FLOOR_SECONDS`. A platform that reports no CPU time for its
    children makes this pass without testing anything; the memory bound and the hang guard do not depend on it.
    """
    limit = max(CHILD_CPU_GUARD_FLOOR_SECONDS, CHILD_CPU_GUARD_FACTOR * baseline["cpu_seconds"])
    assert res["cpu_seconds"] <= limit, (
        f"{what}: child used {res['cpu_seconds']:.4f}s of CPU time; the guard is {limit:.4f}s "
        f"(honest run {baseline['cpu_seconds']:.4f}s x {CHILD_CPU_GUARD_FACTOR:g}, "
        f"floor {CHILD_CPU_GUARD_FLOOR_SECONDS}s)"
    )


def _make_sample_pcrw(d2: int = 6, k: int = 2) -> tuple[bytes, list[int]]:
    Q = [[1 if i == j else 0 for j in range(k)] for i in range(d2)]
    pcrw = encode_weights_pcrw(
        Q=Q,
        W=[[10, 0], [0, 10]],
        W_span=[[1, 0], [0, 1]],
        mu_span=[200, 100],
        h=[1, 0],
        g=[1, 0],
        tau=14,
        s=1,
        s_mah=10,
        s_span=10,
        q=2,
        eps_mah_sq=16,
        eps_iso_sq=16,
        eps_null_sq=5,
        eps_span_sq=10_000,
    )
    z_pass = [20, 10] + [0] * (d2 - 2)
    return pcrw, z_pass


def _craft_raw_pcr2_frame(
    *,
    mode: int,
    overall_decision: int,
    halted_slot: int,
    d2_u32: int,
    k_u32: int,
    n_slots_u32: int,
    epoch_id: int,
    weights_sha256: bytes,
    payload: bytes,
    signing_seed: bytes | None = None,
    explicit_auth: tuple[bytes, bytes] | None = None,
) -> bytes:
    if explicit_auth is not None:
        auth_flags = PCR2_AUTH_ED25519
        pubkey, sig = explicit_auth
    elif signing_seed is not None:
        auth_flags = PCR2_AUTH_ED25519
        pubkey = ed25519_pubkey_from_seed_py(signing_seed)
        prefix = build_pcr2_sig_prefix(
            weights_sha256=weights_sha256,
            epoch_id=epoch_id,
            mode=mode,
            overall_decision=overall_decision,
            halted_slot=halted_slot,
            d2=d2_u32,
            k=k_u32,
            n_slots=n_slots_u32,
        )
        sig = ed25519_sign_py(signing_seed, prefix + payload)
    else:
        auth_flags = PCR2_AUTH_UNSIGNED
        pubkey = b"\x00" * 32
        sig = b"\x00" * 64

    header = _PCR2_HEADER_STRUCT.pack(
        PCR2_MAGIC,
        FORMAT_VERSION_V2,
        mode & 0xFF,
        overall_decision & 0xFF,
        auth_flags,
        0,
        halted_slot & 0xFFFFFFFF,
        d2_u32 & 0xFFFFFFFF,
        k_u32 & 0xFFFFFFFF,
        n_slots_u32 & 0xFFFFFFFF,
        len(payload),
        epoch_id & 0xFFFFFFFFFFFFFFFF,
        weights_sha256,
        pubkey,
        sig,
    )
    body = header + payload
    return body + hashlib.sha256(body).digest()


def _parse_markdown_tables(section_text: str) -> list[list[dict[str, str]]]:
    """Parse all GitHub-Flavored Markdown tables inside `section_text` into lists of row dicts."""
    tables: list[list[dict[str, str]]] = []
    lines = section_text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if line.startswith("|") and line.endswith("|") and idx + 1 < len(lines):
            sep = lines[idx + 1].strip()
            if sep.startswith("|") and "---" in sep:
                headers = [
                    re.sub(r"`", "", cell).strip()
                    for cell in line.strip("|").split("|")
                ]
                idx += 2
                rows: list[dict[str, str]] = []
                while idx < len(lines):
                    rline = lines[idx].strip()
                    if not (rline.startswith("|") and rline.endswith("|")):
                        break
                    # Split unescaped `|` separators
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", rline[1:-1])]
                    if len(cells) == len(headers):
                        rows.append(dict(zip(headers, cells, strict=True)))
                    idx += 1
                if rows:
                    tables.append(rows)
                continue
        idx += 1
    return tables


def test_pcr2_prealloc_oversized_dims_rejected_under_50ms(tmp_path: Path) -> None:
    """R1: Unsigned & signed PLATPCR2 frames with huge declared dims are rejected before a buffer is sized from them.

    Asserted by default, none of it depending on wall-clock time:
      * the exact error codes from the Python codec, both stream daemons and the one-shot CLI;
      * in process: peak Python allocation below `PY_PEAK_ALLOC_BOUND_BYTES` (`tracemalloc`) and CPU time
        below `IN_PROCESS_CPU_GUARD_SECONDS`;
      * child processes (each one-shot CLI run, and a stream daemon fed every malicious frame): peak
        resident memory within `CHILD_PEAK_RSS_SLACK_BYTES` of the same binary verifying an honest frame,
        under the 512 MiB address-space cap on platforms that apply it, and CPU time at most
        `CHILD_CPU_GUARD_FACTOR` times that of the honest run;
      * both daemons stay alive and verify an honest frame afterwards.
    The memory bounds catch a buffer sized from the declared dimensions; the CPU-time guards catch work
    done once per declared element without allocation. Timeouts are hang guards. With
    `PLATONIC_STRICT_TIMING=1` wall-clock bounds are asserted too (`< 50 ms` in process and
    per stream frame, `< 250 ms` per one-shot CLI run); they also catch some slowdowns too small for the
    CPU-time guards. The "under_50ms" in the test name is the first of these wall-clock bounds.
    """
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw(d2=6, k=2)
    w_dec = decode_weights_pcrw(pcrw)
    w_sha = w_dec["file_sha256"]
    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)

    seed = bytes([0x33] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()
    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr",
        [{"spoke_id": "s0", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 0}],
    )
    honest_signed = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed)
    honest_path = tmp_path / "honest_signed.pcr"
    honest_path.write_bytes(honest_signed)

    # Warm the OS page/dyld cache (matters only for the strict wall-clock bounds)
    subprocess.run([str(cli_bin), "--help"], capture_output=True, check=True)

    weights_cmd = [str(cli_bin), "verify", "--weights", str(w_path), "--json", "--receipt"]
    keyring_cmd = [str(cli_bin), "verify", "--keyring", str(kr_path), "--json", "--receipt"]

    # Honest runs of the same binary: the reference for the peak resident memory of a rejection
    base_weights = _run_child_measured([*weights_cmd, str(honest_path)], "honest --weights CLI")
    base_keyring = _run_child_measured([*keyring_cmd, str(honest_path)], "honest --keyring CLI")
    for base in (base_weights, base_keyring):
        assert base["returncode"] == EXIT_OK, base["stderr"]
        assert json.loads(base["stdout"].strip())["verified"] is True

    malicious_specs = [
        # (label, mode, n_slots, d2, k, payload)
        ("1_x_u32max", PCR_MODE_SINGLE_SLOT, 1, 0xFFFFFFFF, 2, b"\x00\x00\x00"),
        ("65536_x_65537", PCR_MODE_MULTISLOT, 65536, 65537, 2, b"\x00\x00\x00"),
        ("slots_over_max_matching_d2", PCR_MODE_MULTISLOT, 4097, 6, 2, b"\x00" * 4100),
        ("truncated_varint_body_matching_d2", PCR_MODE_SINGLE_SLOT, 1, 6, 2, b"\x00"),
    ]
    either_error = {"ERR_PCR2_DIM_MISMATCH", "ERR_PCR2_TRUNCATED_PAYLOAD"}
    # This frame is also too short for its slots, so only the first error shows that the slot limit holds.
    only_error = {"slots_over_max_matching_d2": {"ERR_PCR2_DIM_MISMATCH"}}
    all_frames: list[bytes] = []
    signed_frames: list[bytes] = []

    with (
        StreamReceiptVerifier(pcrw) as open_stream,
        KeyringStreamReceiptVerifier(kr_path) as kr_stream,
    ):
        for label, mode, n_slots, d2_bad, k_bad, payload in malicious_specs:
            allowed_errors = only_error.get(label, either_error)
            unsigned_frame = _craft_raw_pcr2_frame(
                mode=mode,
                overall_decision=SLOT_DECISION_PASS_QUANTIZED,
                halted_slot=NO_HALTED_SLOT,
                d2_u32=d2_bad,
                k_u32=k_bad,
                n_slots_u32=n_slots,
                epoch_id=1,
                weights_sha256=w_sha,
                payload=payload,
                signing_seed=None,
            )
            signed_frame = _craft_raw_pcr2_frame(
                mode=mode,
                overall_decision=SLOT_DECISION_PASS_QUANTIZED,
                halted_slot=NO_HALTED_SLOT,
                d2_u32=d2_bad,
                k_u32=k_bad,
                n_slots_u32=n_slots,
                epoch_id=1,
                weights_sha256=w_sha,
                payload=payload,
                signing_seed=seed,
            )
            all_frames.extend((unsigned_frame, signed_frame))
            signed_frames.append(signed_frame)

            for frame_name, frame in (("unsigned", unsigned_frame), ("signed", signed_frame)):
                what = f"{label}/{frame_name}"

                # 1. Pure-Python codec & verifiers reject with exact error codes and bounded allocation
                dec_exc = _reject_in_process(lambda frame=frame: decode_receipt_pcr_v2(frame), f"{what} decode")
                assert isinstance(dec_exc, ReceiptFormatError)
                assert dec_exc.exit_code == EXIT_TAMPER_OR_CORRUPT
                assert dec_exc.error_code in allowed_errors

                py_res = _reject_in_process(
                    lambda frame=frame: verify_receipt_python(pcrw, frame), f"{what} verify"
                )
                assert py_res["verified"] is False
                assert py_res["exit_code"] == EXIT_TAMPER_OR_CORRUPT
                assert py_res["error"] in allowed_errors

                # 2. Stream daemon (`--weights`) rejects with the exact code and stays alive
                st_res = _timed_if_strict(lambda frame=frame: open_stream.verify_frame(frame), f"{what} stream")
                assert st_res["verified"] is False
                assert st_res["exit_code"] == EXIT_TAMPER_OR_CORRUPT
                assert st_res["error"] in allowed_errors
                assert open_stream.is_alive

                # 3. One-shot CLI (`--weights`) under the 512 MiB cap rejects without extra resident memory
                f_path = tmp_path / f"bad_{label}_{frame_name}.pcr"
                f_path.write_bytes(frame)
                cli_res = _run_child_measured([*weights_cmd, str(f_path)], f"{what} CLI", strict_timed=True)
                assert cli_res["returncode"] == EXIT_TAMPER_OR_CORRUPT, (
                    f"{what} rc={cli_res['returncode']} stderr={cli_res['stderr']!r}"
                )
                cli_json = json.loads(cli_res["stdout"].strip())
                assert cli_json["verified"] is False
                assert cli_json["error"] in allowed_errors
                _assert_child_rss_near(cli_res, base_weights, f"{what} CLI")
                _assert_child_cpu_bounded(cli_res, base_weights, f"{what} CLI")

            # 4. Keyring verifiers (Python, stream, and capped CLI) on the signed malicious frame
            py_kr = _reject_in_process(
                lambda signed_frame=signed_frame: verify_receipt_keyring_python(kr_path, signed_frame),
                f"{label}/keyring verify",
            )
            assert py_kr["exit_code"] == EXIT_TAMPER_OR_CORRUPT
            assert py_kr["error"] in allowed_errors

            st_kr = _timed_if_strict(
                lambda signed_frame=signed_frame: kr_stream.verify_frame(signed_frame), f"{label}/keyring stream"
            )
            assert st_kr["exit_code"] == EXIT_TAMPER_OR_CORRUPT
            assert st_kr["error"] in allowed_errors
            assert kr_stream.is_alive

            signed_path = tmp_path / f"bad_{label}_signed.pcr"
            kr_res = _run_child_measured(
                [*keyring_cmd, str(signed_path)], f"{label}/keyring CLI", strict_timed=True
            )
            assert kr_res["returncode"] == EXIT_TAMPER_OR_CORRUPT
            assert json.loads(kr_res["stdout"].strip())["error"] in allowed_errors
            _assert_child_rss_near(kr_res, base_keyring, f"{label}/keyring CLI")
            _assert_child_cpu_bounded(kr_res, base_keyring, f"{label}/keyring CLI")

        # Both stream daemons remain healthy and verify an honest frame right afterward
        assert open_stream.verify_frame(honest_signed)["exit_code"] == EXIT_OK
        assert kr_stream.verify_frame(honest_signed)["exit_code"] == EXIT_OK

    # 5. A stream daemon that is fed every malicious frame and then exits: its peak resident memory over
    #    its whole life stays near that of a daemon that verified one honest frame.
    def _framed(frames: list[bytes], name: str) -> Path:
        path = tmp_path / name
        path.write_bytes(b"".join(struct.pack("<I", len(fr)) + fr for fr in frames))
        return path

    honest_stdin = _framed([honest_signed], "stream_honest.bin")
    for stream_label, stream_cmd, frames in (
        ("--weights", [str(cli_bin), "stream", "--weights", str(w_path), "--json"], all_frames),
        ("--keyring", [str(cli_bin), "stream", "--keyring", str(kr_path), "--json"], signed_frames),
    ):
        base_stream = _run_child_measured(
            stream_cmd, f"honest stream {stream_label}", stdin_path=honest_stdin
        )
        assert base_stream["returncode"] == EXIT_OK, base_stream["stderr"]
        base_lines = [json.loads(ln) for ln in base_stream["stdout"].splitlines()]
        assert [ln["verified"] for ln in base_lines] == [True]

        bad_stream = _run_child_measured(
            stream_cmd,
            f"malicious stream {stream_label}",
            stdin_path=_framed(frames, f"stream_bad_{stream_label.strip('-')}.bin"),
        )
        assert bad_stream["returncode"] == EXIT_OK, bad_stream["stderr"]
        bad_lines = [json.loads(ln) for ln in bad_stream["stdout"].splitlines()]
        assert len(bad_lines) == len(frames)
        for ln in bad_lines:
            assert ln["verified"] is False
            assert ln["exit_code"] == EXIT_TAMPER_OR_CORRUPT
            assert ln["error"] in allowed_errors
        _assert_child_rss_near(bad_stream, base_stream, f"malicious stream {stream_label}")
        _assert_child_cpu_bounded(bad_stream, base_stream, f"malicious stream {stream_label}")

    assert MAX_STREAM_FRAME_BYTES == 64 * 1024 * 1024


def test_cli_monotonic_epochs_requires_state_file(tmp_path: Path) -> None:
    """R2: One-shot `platonic-verify verify --monotonic-epochs` without `--state-file` fails closed."""
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0x44] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()

    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)
    r_path = tmp_path / "r7.pcr"
    r_path.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=7, signing_seed=seed))
    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr",
        [{"spoke_id": "spoke_a", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 1}],
    )
    kr_mono_manifest = write_keyring_bundle_dir(
        tmp_path / "kr_mono",
        [{"spoke_id": "spoke_a", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 1}],
        monotonic_epochs=True,
    )

    for cmd in (
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_path),
            "--monotonic-epochs",
            "--json",
        ],
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_mono_manifest),
            "--receipt",
            str(r_path),
            "--json",
        ],
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--pubkey",
            pk_hex,
            "--receipt",
            str(r_path),
            "--monotonic-epochs",
            "--json",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == EXIT_TAMPER_OR_CORRUPT
        out = json.loads(proc.stdout.strip())
        assert out["verified"] is False
        assert out["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert out["error"] == "ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE"


def _assert_state_lock_released(lock_file: Path) -> None:
    """Verify kernel advisory lock on `<state>.lock` is released (without requiring unlink)."""
    if not lock_file.exists():
        return
    with lock_file.open("r+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def test_persistent_state_file_ratchet_rejects_replay_across_restarts(tmp_path: Path) -> None:
    """R2: Two sequential CLI runs at `epoch_id = 7` with `--state-file` reject the second (`ERR_PCR2_NON_MONOTONIC_EPOCH`)."""
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed_a = bytes([0x51] * 32)
    seed_b = bytes([0x52] * 32)
    pk_a = ed25519_pubkey_from_seed_py(seed_a).hex()
    pk_b = ed25519_pubkey_from_seed_py(seed_b).hex()

    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr",
        [
            {"spoke_id": "spoke_a", "pubkey": pk_a, "weights_pcrw": pcrw, "min_epoch": 1},
            {"spoke_id": "spoke_b", "pubkey": pk_b, "weights_pcrw": pcrw, "min_epoch": 1},
        ],
    )
    r_a7 = tmp_path / "a_ep7.pcr"
    r_a6 = tmp_path / "a_ep6.pcr"
    r_a8 = tmp_path / "a_ep8.pcr"
    r_b3 = tmp_path / "b_ep3.pcr"
    r_a7.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=7, signing_seed=seed_a))
    r_a6.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=6, signing_seed=seed_a))
    r_a8.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=8, signing_seed=seed_a))
    r_b3.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=3, signing_seed=seed_b))

    state_file = tmp_path / "ratchet_state.json"
    lock_file = tmp_path / "ratchet_state.json.lock"

    # Run 1: epoch_id = 7 succeeds and creates atomic JSON state file
    p1 = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_a7),
            "--monotonic-epochs",
            "--state-file",
            str(state_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == EXIT_OK, p1.stderr
    assert json.loads(p1.stdout.strip())["verified"] is True
    assert state_file.is_file()
    _assert_state_lock_released(lock_file)
    persisted_1 = json.loads(state_file.read_text(encoding="utf-8"))
    assert persisted_1 == {"version": 1, "producers": {pk_a: 7}}

    # Run 2: Replay of epoch_id = 7 across process restart MUST fail with ERR_PCR2_NON_MONOTONIC_EPOCH
    p2 = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_a7),
            "--monotonic-epochs",
            f"--state-file={state_file}",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == EXIT_TAMPER_OR_CORRUPT
    out2 = json.loads(p2.stdout.strip())
    assert out2["verified"] is False
    assert out2["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"
    _assert_state_lock_released(lock_file)
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"version": 1, "producers": {pk_a: 7}}

    # Regression to epoch_id = 6 also fails with ERR_PCR2_NON_MONOTONIC_EPOCH
    p_reg = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_a6),
            "--monotonic-epochs",
            "--state-file",
            str(state_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_reg.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(p_reg.stdout.strip())["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"

    # Independent producer spoke_b at epoch_id = 3 (< 7) succeeds and advances spoke_a to 8
    p_b3 = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_b3),
            "--monotonic-epochs",
            "--state-file",
            str(state_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_b3.returncode == EXIT_OK
    p_a8 = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(r_a8),
            "--monotonic-epochs",
            "--state-file",
            str(state_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_a8.returncode == EXIT_OK
    assert json.loads(state_file.read_text(encoding="utf-8")) == {
        "version": 1,
        "producers": {pk_a: 8, pk_b: 3},
    }

    # Single-weights `--weights` + `--pubkey` + `--state-file` path also persists epoch ratchet
    w_path = tmp_path / "single.pcrw"
    w_path.write_bytes(pcrw)
    single_state = tmp_path / "single_state.json"
    sw_ok = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--pubkey",
            pk_a,
            "--receipt",
            str(r_a7),
            "--monotonic-epochs",
            "--state-file",
            str(single_state),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sw_ok.returncode == EXIT_OK
    sw_replay = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--pubkey",
            pk_a,
            "--receipt",
            str(r_a7),
            "--monotonic-epochs",
            "--state-file",
            str(single_state),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sw_replay.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(sw_replay.stdout.strip())["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"

    # Stream mode (`--keyring` and `--weights`) also persists `--state-file` across daemon restarts
    stream_state = tmp_path / "stream_state.json"
    r_a7_bytes = r_a7.read_bytes()
    r_a8_bytes = r_a8.read_bytes()
    with KeyringStreamReceiptVerifier(kr_path, monotonic_epochs=True, state_file=stream_state) as kst1:
        assert kst1.verify_frame(r_a7_bytes)["exit_code"] == EXIT_OK
    _assert_state_lock_released(tmp_path / "stream_state.json.lock")
    with KeyringStreamReceiptVerifier(kr_path, monotonic_epochs=True, state_file=stream_state) as kst2:
        rep = kst2.verify_frame(r_a7_bytes)
        assert rep["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert rep["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"
        assert kst2.verify_frame(r_a8_bytes)["exit_code"] == EXIT_OK
    with StreamReceiptVerifier(w_path, pubkey=pk_a, monotonic_epochs=True, state_file=stream_state) as wst:
        rep_w = wst.verify_frame(r_a8_bytes)
        assert rep_w["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert rep_w["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"
    _assert_state_lock_released(tmp_path / "stream_state.json.lock")


def test_corrupt_or_truncated_state_file_fails_closed_without_overwrite(tmp_path: Path) -> None:
    """R2: Truncated or corrupt `--state-file` fails closed without mutating or overwriting the file."""
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0x61] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()

    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr",
        [{"spoke_id": "s0", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 1}],
    )
    r_path = tmp_path / "r10.pcr"
    r_path.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=10, signing_seed=seed))

    corrupt_payloads = [
        b"",
        b'{"version": 1, "producers": {',
        b"CORRUPT-NON-JSON-STATE",
        b'{"version": 2, "producers": {}}',
        b'{"version": 1, "producers": {"not_a_hex_pubkey": 7}}',
        f'{{"version": 1, "producers": {{"{pk_hex}": 7.5}}}}'.encode("utf-8"),
        f'{{"version": 1, "producers": {{"{RFC8032_SMALL_ORDER_PUBKEYS_HEX[2]}": 7}}}}'.encode("utf-8"),
    ]
    for idx, raw_corrupt in enumerate(corrupt_payloads):
        bad_state = tmp_path / f"corrupt_state_{idx}.json"
        bad_state.write_bytes(raw_corrupt)
        proc = subprocess.run(
            [
                str(cli_bin),
                "verify",
                "--keyring",
                str(kr_path),
                "--receipt",
                str(r_path),
                "--monotonic-epochs",
                "--state-file",
                str(bad_state),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == EXIT_TAMPER_OR_CORRUPT
        out = json.loads(proc.stdout.strip())
        assert out["verified"] is False
        assert out["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert out["error"] == "ERR_STATE_FILE_CORRUPT"
        # Must NOT overwrite or truncate the corrupt state file!
        assert bad_state.read_bytes() == raw_corrupt
        _assert_state_lock_released(tmp_path / f"corrupt_state_{idx}.json.lock")


def test_all_eight_rfc8032_small_order_pubkeys_rejected(tmp_path: Path) -> None:
    """R5: All 8 RFC 8032 small-order Ed25519 torsion keys rejected in keyring load & signature verification."""
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    w_dec = decode_weights_pcrw(pcrw)
    w_sha = w_dec["file_sha256"]
    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)

    honest_seed = bytes([0x77] * 32)
    honest_pk = ed25519_pubkey_from_seed_py(honest_seed).hex()
    valid_kr = write_keyring_bundle_dir(
        tmp_path / "valid_kr",
        [{"spoke_id": "honest", "pubkey": honest_pk, "weights_pcrw": pcrw, "min_epoch": 0}],
    )
    honest_receipt = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=honest_seed)
    honest_r_path = tmp_path / "honest.pcr"
    honest_r_path.write_bytes(honest_receipt)

    # Extract canonical payload from an honest receipt so arithmetic replay would succeed if sig passed
    honest_payload = honest_receipt[176:-32]
    neutral_pt = bytes.fromhex("01" + "00" * 31)
    zero_scalar = b"\x00" * 32
    trivial_sig = neutral_pt + zero_scalar  # R = (0, 1), S = 0

    for idx, torsion_hex in enumerate(RFC8032_SMALL_ORDER_PUBKEYS_HEX):
        torsion_pk = bytes.fromhex(torsion_hex)

        # 1. Keyring manifest builder & Python/Rust keyring loaders reject with ERR_KEYRING_INVALID_PUBKEY
        with pytest.raises(ReceiptFormatError) as exc_kr:
            build_keyring_manifest(
                [
                    {
                        "spoke_id": f"torsion_{idx}",
                        "pubkey": torsion_hex,
                        "weights_pcrw_path": str(w_path),
                    }
                ]
            )
        assert exc_kr.value.error_code == "ERR_KEYRING_INVALID_PUBKEY"

        raw_kr_file = tmp_path / f"torsion_kr_{idx}.json"
        raw_kr_file.write_text(
            json.dumps(
                {
                    "schema_version": "platonic_keyring_v1",
                    "monotonic_epochs": False,
                    "spokes": [
                        {
                            "spoke_id": f"torsion_{idx}",
                            "pubkey": torsion_hex,
                            "weights_pcrw_path": str(w_path),
                            "min_epoch": 0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        py_kr_bad = verify_receipt_keyring_python(raw_kr_file, honest_receipt)
        assert py_kr_bad["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert py_kr_bad["error"] == "ERR_KEYRING_INVALID_PUBKEY"

        cli_kr_bad = subprocess.run(
            [
                str(cli_bin),
                "verify",
                "--keyring",
                str(raw_kr_file),
                "--receipt",
                str(honest_r_path),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_kr_bad.returncode == EXIT_TAMPER_OR_CORRUPT
        assert json.loads(cli_kr_bad.stdout.strip())["error"] == "ERR_KEYRING_INVALID_PUBKEY"

        # 2. Construct an algebraically valid torsion forgery `(R = O, S = 0)` by finding an
        #    `epoch_id` where `k = SHA-512(R || A || M) mod L` satisfies `k % 8 == 0` (`[k]A == O`)!
        chosen_ep: int | None = None
        for cand_ep in range(512):
            prefix = build_pcr2_sig_prefix(
                weights_sha256=w_sha,
                epoch_id=cand_ep,
                mode=PCR_MODE_SINGLE_SLOT,
                overall_decision=SLOT_DECISION_PASS_QUANTIZED,
                halted_slot=NO_HALTED_SLOT,
                d2=6,
                k=2,
                n_slots=1,
            )
            msg = prefix + honest_payload
            k_scalar = int.from_bytes(
                hashlib.sha512(neutral_pt + torsion_pk + msg).digest(), "little"
            ) % _ED25519_L
            if k_scalar % 8 == 0:
                chosen_ep = cand_ep
                # Low-level Python & Rust C-FFI Ed25519 verifiers MUST reject small-order pubkey
                assert ed25519_verify_py(torsion_pk, msg, trivial_sig) is False
                assert fast_ed25519_verify(torsion_pk, msg, trivial_sig) is False
                break
        assert chosen_ep is not None, f"Failed to find k % 8 == 0 epoch for torsion key {idx}"

        forged_frame = _craft_raw_pcr2_frame(
            mode=PCR_MODE_SINGLE_SLOT,
            overall_decision=SLOT_DECISION_PASS_QUANTIZED,
            halted_slot=NO_HALTED_SLOT,
            d2_u32=6,
            k_u32=2,
            n_slots_u32=1,
            epoch_id=chosen_ep,
            weights_sha256=w_sha,
            payload=honest_payload,
            explicit_auth=(torsion_pk, trivial_sig),
        )
        forged_path = tmp_path / f"torsion_forged_{idx}.pcr"
        forged_path.write_bytes(forged_frame)

        with pytest.raises(ReceiptFormatError) as exc_dec:
            decode_receipt_pcr_v2(forged_frame)
        assert exc_dec.value.error_code == "ERR_PCR2_SMALL_ORDER_PUBKEY"

        py_v = verify_receipt_python(pcrw, forged_frame)
        assert py_v["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert py_v["error"] == "ERR_PCR2_SMALL_ORDER_PUBKEY"

        py_kv = verify_receipt_keyring_python(valid_kr, forged_frame)
        assert py_kv["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert py_kv["error"] == "ERR_PCR2_SMALL_ORDER_PUBKEY"

        for cli_cmd in (
            [
                str(cli_bin),
                "verify",
                "--weights",
                str(w_path),
                "--receipt",
                str(forged_path),
                "--json",
            ],
            [
                str(cli_bin),
                "verify",
                "--weights",
                str(w_path),
                "--pubkey",
                torsion_hex,
                "--receipt",
                str(forged_path),
                "--json",
            ],
            [
                str(cli_bin),
                "verify",
                "--keyring",
                str(valid_kr),
                "--receipt",
                str(forged_path),
                "--json",
            ],
        ):
            proc_f = subprocess.run(cli_cmd, capture_output=True, text=True, check=False)
            assert proc_f.returncode == EXIT_TAMPER_OR_CORRUPT
            assert json.loads(proc_f.stdout.strip())["error"] == "ERR_PCR2_SMALL_ORDER_PUBKEY"


def test_keyring_refuses_a_key_with_a_non_canonical_encoding(tmp_path: Path) -> None:
    """R5: the key `y = 3` is accepted, the same point written as `y = p + 3` is refused."""
    pcrw, z_pass = _make_sample_pcrw()
    (tmp_path / "op.pcrw").write_bytes(pcrw)
    receipt = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=bytes([0x77] * 32))
    keyring = tmp_path / "keyring.json"
    for y, error in (
        (3, "ERR_KEYRING_UNKNOWN_PUBKEY"),  # the keyring loads, and the receipt has another key
        ((1 << 255) - 19 + 3, "ERR_KEYRING_INVALID_PUBKEY"),
    ):
        pubkey = y.to_bytes(32, "little").hex()
        spoke = {"spoke_id": "a", "pubkey": pubkey, "weights_pcrw_path": "op.pcrw"}
        keyring.write_text(
            json.dumps({"schema_version": "platonic_keyring_v1", "spokes": [spoke]}), encoding="utf-8"
        )
        for verify in (verify_receipt_keyring_python, verify_receipt_keyring_cli):
            verdict = verify(keyring, receipt)
            assert (verdict["exit_code"], verdict["error"]) == (EXIT_TAMPER_OR_CORRUPT, error)


def test_pcr_spec_section1_table_layout_r0_rspan0_and_digests_match_codecs(
    tmp_path: Path,
) -> None:
    """R4 & R5: Parse `docs/PCR_SPEC.md` Section 1 tables and verify byte-exact parity with Python & Rust."""
    assert 'version = "2.0.0"' in CARGO_TOML.read_text(encoding="utf-8")
    lib_txt = LIB_RS.read_text(encoding="utf-8")
    spec_txt = PCR_SPEC_MD.read_text(encoding="utf-8")
    assert "lib.rs" in spec_txt and "forbid(unsafe_code)" in spec_txt

    # Every exported C function that takes a pointer, and no other, is `unsafe` and has a safety text;
    # the specification states their number and the number of all exported functions
    exported = re.findall(
        r'((?:^(?:///|#\[).*\n)*)^pub (unsafe )?extern "C" fn (\w+)\(([^)]*)\)', lib_txt, flags=re.MULTILINE
    )
    for doc, is_unsafe, name, params in exported:
        takes_pointer = "*const" in params or "*mut" in params
        assert bool(is_unsafe) == takes_pointer == ("/// # Safety\n" in doc), name
    stated = re.findall(r"the `(\d+)` (?:entry points )?that take a pointer are marked `unsafe`", spec_txt)
    assert stated and set(stated) == {str(sum(bool(is_unsafe) for _, is_unsafe, _, _ in exported))}
    assert re.findall(r'exports `(\d+)` `extern "C"` functions', spec_txt) == [str(len(exported))]

    # Isolate Section 1 (`## 1.` up to `## 2.`)
    m_sec1 = re.search(r"(^##\s+1\..*?)(?=^##\s+2\.)", spec_txt, flags=re.MULTILINE | re.DOTALL)
    assert m_sec1 is not None, "Could not locate Section 1 in docs/PCR_SPEC.md"
    sec1 = m_sec1.group(1)
    tables = _parse_markdown_tables(sec1)
    assert len(tables) >= 3, (
        f"Expected >= 3 markdown tables in PCR_SPEC.md Section 1 (header, scalars, tensors), found {len(tables)}"
    )

    # 1. Verify 40-byte header table (`[0 .. 40)`)
    hdr_table = tables[0]
    expected_hdr = [
        (0, 8, "[u8; 8]", "magic"),
        (8, 4, "u32_le", "format_version"),
        (12, 4, "u32_le", "d2"),
        (16, 4, "u32_le", "k"),
        (20, 4, "u32_le", "r"),
        (24, 4, "u32_le", "r_span"),
        (28, 4, "u32_le", "n_heads"),
        (32, 8, "u64_le", "payload_len"),
    ]
    assert len(hdr_table) == len(expected_hdr)
    for row, (exp_off, exp_w, exp_ty, exp_field) in zip(hdr_table, expected_hdr, strict=True):
        clean = {k.lower(): re.sub(r"`", "", v).strip() for k, v in row.items()}
        assert int(clean["byte offset"]) == exp_off
        assert int(clean["width (bytes)"]) == exp_w
        assert clean["type"] == exp_ty
        assert clean["field"] == exp_field
        if exp_field in ("r", "r_span"):
            assert ">= 0" in clean["constraints"], f"{exp_field} constraint must permit >= 0"

    # 2. Verify 120-byte scalar block table (`[40 .. 160)`)
    scalar_table = tables[1]
    expected_scalars = [
        (40, 8, "i64_le", "s"),
        (48, 16, "i128_le", "s_mah"),
        (64, 16, "i128_le", "s_span"),
        (80, 16, "i128_le", "q_step"),
        (96, 16, "i128_le", "eps_mah_sq"),
        (112, 16, "i128_le", "eps_iso_sq"),
        (128, 16, "i128_le", "eps_null_sq"),
        (144, 16, "i128_le", "eps_span_sq"),
    ]
    assert len(scalar_table) == len(expected_scalars)
    for row, (exp_off, exp_w, exp_ty, exp_field) in zip(scalar_table, expected_scalars, strict=True):
        clean = {k.lower(): re.sub(r"`", "", v).strip() for k, v in row.items()}
        assert int(clean["byte offset"]) == exp_off
        assert int(clean["width (bytes)"]) == exp_w
        assert clean["type"] == exp_ty
        assert clean["field"] == exp_field

    # Verify raw wire bytes at the table-parsed scalar offsets match `encode_weights_pcrw`
    sentinels: dict[str, int] = {
        "s": 101,
        "s_mah": 202,
        "s_span": 303,
        "q_step": 404,
        "eps_mah_sq": 505,
        "eps_iso_sq": 606,
        "eps_null_sq": 707,
        "eps_span_sq": 808,
    }
    pcrw_sentinel = encode_weights_pcrw(
        Q=[[101, 0], [0, 101], [0, 0], [0, 0]],
        W=[[202, 0]],
        W_span=[[1, 0]],
        mu_span=[11, 22],
        h=[3, 4],
        g=[3],
        tau=55,
        s=sentinels["s"],
        s_mah=sentinels["s_mah"],
        s_span=sentinels["s_span"],
        q=sentinels["q_step"],
        eps_mah_sq=sentinels["eps_mah_sq"],
        eps_iso_sq=sentinels["eps_iso_sq"],
        eps_null_sq=sentinels["eps_null_sq"],
        eps_span_sq=sentinels["eps_span_sq"],
    )
    for exp_off, exp_w, exp_ty, exp_field in expected_scalars:
        raw_slice = pcrw_sentinel[exp_off : exp_off + exp_w]
        val = int.from_bytes(raw_slice, byteorder="little", signed=True)
        assert val == sentinels[exp_field], f"Offset {exp_off} ({exp_field}): got {val} != {sentinels[exp_field]}"
        assert exp_ty in ("i64_le", "i128_le")

    # 3. Verify tensor table: a file with five different dimensions is read with the type, the element count
    #    and the byte width that each row states, and must give back the tensors and then the digest
    def tensor_layout(**dims: int) -> list[tuple[str, str, int, int]]:
        rows = [{key: text.replace("`", "") for key, text in row.items()} for row in tables[2]]
        assert [row["Order"] for row in rows] == [str(n + 1) for n in range(len(rows))]
        no_names: dict[str, Any] = {"__builtins__": {}}
        return [
            (
                row["Field"],
                row["Element Type"],
                eval(row["Element Count"], no_names, dims),
                eval(row["Byte Width"], no_names, dims),
            )
            for row in rows
        ]

    numbers = iter(range(-1, -1_000, -1))
    tensors = {
        field: [[next(numbers) for _ in range(cols)] for _ in range(n_rows)]
        for field, n_rows, cols in (
            ("Q", 7, 5),
            ("W", 3, 5),
            ("W_span", 4, 5),
            ("mu_span", 2, 5),
            ("H_heads", 2, 5),
            ("G_heads", 2, 3),
            ("tau_heads", 1, 2),
        )
    }
    pcrw_tensors = encode_weights_pcrw(
        Q=tensors["Q"],
        W=tensors["W"],
        W_span=tensors["W_span"],
        mu_span_heads=tensors["mu_span"],
        H_slots=tensors["H_heads"],
        G_slots=tensors["G_heads"],
        tau_slots=tensors["tau_heads"][0],
        s=1,
        s_mah=1,
        s_span=1,
        q=1,
        eps_mah_sq=1,
        eps_iso_sq=1,
        eps_null_sq=1,
        eps_span_sq=1,
    )
    *tensor_rows, digest_row = tensor_layout(d2=7, k=5, r=3, r_span=4, n_heads=2)
    assert [row[0] for row in tensor_rows] == list(tensors)
    offset = PCRW_HEADER_LEN + PCRW_SCALARS_LEN
    for field, elem_type, count, width in tensor_rows:
        elem = {"i64_le": 8, "i128_le": 16}[elem_type]
        assert width == elem * count, field
        assert [
            int.from_bytes(pcrw_tensors[pos : pos + elem], "little", signed=True)
            for pos in range(offset, offset + width, elem)
        ] == [value for row in tensors[field] for value in row], field
        offset += width
    assert digest_row == ("body_sha256", "[u8; 32]", 1, 32)
    assert pcrw_tensors[offset:] == hashlib.sha256(pcrw_tensors[:offset]).digest()

    # 4. Verify `r = 0` & `r_span = 0` (`len(mu_span) == 0` when `r_span == 0`) wire length & CLI parity
    cli_bin = ensure_platonic_verify_cli()
    seed = bytes([0x88] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()

    for r_dim, rs_dim in ((0, 0), (2, 0), (0, 2)):
        d2, k, n_heads = 4, 2, 1
        W_arg: list[list[int]] = [[10, 0], [0, 10]] if r_dim == 2 else []
        Ws_arg: list[list[int]] = [[1, 0], [0, 1]] if rs_dim == 2 else []
        g_arg: list[int] = [1, 0] if r_dim == 2 else []
        mu_arg: list[int] | None = [20, 10] if rs_dim == 2 else None

        pcrw_zero = encode_weights_pcrw(
            Q=[[1, 0], [0, 1], [0, 0], [0, 0]],
            W=W_arg,
            W_span=Ws_arg,
            mu_span=mu_arg,
            h=[1, 0],
            g=g_arg,
            tau=2,
            s=1,
            s_mah=10,
            s_span=1 if rs_dim > 0 else 0,
            q=2,
            eps_mah_sq=16,
            eps_iso_sq=16,
            eps_null_sq=5,
            eps_span_sq=10_000 if rs_dim > 0 else 0,
        )
        expected_mu_bytes = 0 if rs_dim == 0 else (16 * n_heads * k)
        expected_payload = (
            PCRW_SCALARS_LEN
            + 8 * (d2 * k + r_dim * k + rs_dim * k + n_heads * k + n_heads * r_dim)
            + expected_mu_bytes
            + 16 * n_heads
        )
        assert len(pcrw_zero) == PCRW_HEADER_LEN + expected_payload + SHA256_LEN
        layout_zero = tensor_layout(d2=d2, k=k, r=r_dim, r_span=rs_dim, n_heads=n_heads)
        assert len(pcrw_zero) == PCRW_HEADER_LEN + PCRW_SCALARS_LEN + sum(row[3] for row in layout_zero)

        dec_z = decode_weights_pcrw(pcrw_zero)
        assert dec_z["r"] == r_dim and dec_z["r_span"] == rs_dim
        if rs_dim == 0:
            assert len(dec_z["mu_span"]) == 0
        else:
            assert dec_z["mu_span"] == [20, 10]

        # Verify `body_sha256` vs `file_sha256` distinction
        computed_body_sha = hashlib.sha256(pcrw_zero[:-32]).digest()
        computed_file_sha = hashlib.sha256(pcrw_zero).digest()
        assert pcrw_zero[-32:] == computed_body_sha == dec_z["body_sha256"]
        assert dec_z["file_sha256"] == computed_file_sha
        assert computed_body_sha != computed_file_sha

        # Mint & verify both PLATPCR1 and signed PLATPCR2 against `platonic-verify`
        z_vec = [20, 10, 0, 0]
        pcr1 = encode_receipt_pcr(pcrw_zero, z2=z_vec)
        pcr2 = encode_receipt_pcr_v2(pcrw_zero, z2=z_vec, epoch_id=3, signing_seed=seed)

        w_f = tmp_path / f"w_{r_dim}_{rs_dim}.pcrw"
        r1_f = tmp_path / f"r1_{r_dim}_{rs_dim}.pcr"
        r2_f = tmp_path / f"r2_{r_dim}_{rs_dim}.pcr"
        w_f.write_bytes(pcrw_zero)
        r1_f.write_bytes(pcr1)
        r2_f.write_bytes(pcr2)

        assert verify_receipt_python(pcrw_zero, pcr1)["exit_code"] == EXIT_OK
        assert verify_receipt_python(pcrw_zero, pcr2, pubkey=pk_hex, min_epoch=3)["exit_code"] == EXIT_OK

        for r_file, extra in ((r1_f, []), (r2_f, ["--pubkey", pk_hex, "--min-epoch", "3"])):
            proc = subprocess.run(
                [str(cli_bin), "verify", "--weights", str(w_f), "--receipt", str(r_file), *extra, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == EXIT_OK, proc.stderr
            cli_out: dict[str, Any] = json.loads(proc.stdout.strip())
            assert cli_out["verified"] is True
            assert cli_out["weights_sha256"] == computed_file_sha.hex()


def test_both_documents_list_the_public_names_for_signing() -> None:
    """SECURITY.md and PCR_SPEC.md list each public name with `sign` or `from_seed`, or with a `signing_seed`."""
    rust = "".join(path.read_text(encoding="utf-8") for path in sorted(LIB_RS.parent.glob("*.rs")))
    functions = re.findall(r'^\s*pub (?:unsafe )?(?:extern "C" )?fn (\w+)(?:<[^>]*>)?\(([^)]*)\)', rust, flags=re.MULTILINE)
    signs = re.compile(r"(?:^|_)(?:sign|from_seed)(?:_|$)|\bsigning_seed\b")
    expected = {name for name, params in functions if signs.search(name) or signs.search(params)}
    for module in (fast_cert, receipt_codec, sdk):
        for name in module.__all__:
            value = getattr(module, name)
            parts = [name]
            if inspect.isclass(value):
                parts += [part for part in vars(value) if not part.startswith("_")]
            if callable(value):
                parts += inspect.signature(value).parameters
            if any(map(signs.search, parts)):
                expected.add(name)
    assert {"ed25519_sign", "platonic_ed25519_sign", "encode_receipt_pcr_v2", "PcrV2Signer"} <= expected
    assert {"ed25519_pubkey_from_seed", "ed25519_pubkey_from_seed_py"} <= expected
    for path, start in (
        (REPO_ROOT / "SECURITY.md", "Signing code is shipped and exported:"),
        (PCR_SPEC_MD, "4. **The signing routines are not constant time"),
    ):
        (warning,) = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(start)]
        assert expected - set(re.findall(r"`(\w+)`", warning)) == set(), path.name


def test_epoch_ratchet_store_rollback_on_commit_failure(tmp_path: Path) -> None:
    """R2 Fix: `EpochRatchetStore` must NOT mutate in-memory `producers` if `fs::rename` fails."""
    pcrw, z_pass = _make_sample_pcrw()
    seed_a = bytes([0x91] * 32)
    seed_b = bytes([0x92] * 32)
    pk_a = ed25519_pubkey_from_seed_py(seed_a).hex()
    pk_b = ed25519_pubkey_from_seed_py(seed_b).hex()

    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr_rollback",
        [
            {"spoke_id": "spoke_a", "pubkey": pk_a, "weights_pcrw": pcrw, "min_epoch": 1},
            {"spoke_id": "spoke_b", "pubkey": pk_b, "weights_pcrw": pcrw, "min_epoch": 1},
        ],
        monotonic_epochs=True,
    )
    f_a7 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=7, signing_seed=seed_a)
    f_a8 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=8, signing_seed=seed_a)
    f_b3 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=3, signing_seed=seed_b)

    state_file = tmp_path / "rollback_state.json"
    with KeyringStreamReceiptVerifier(
        kr_path, monotonic_epochs=True, state_file=state_file
    ) as kstream:
        assert kstream.verify_frame(f_a7)["exit_code"] == EXIT_OK
        saved_state = state_file.read_bytes()
        assert json.loads(saved_state.decode("utf-8")) == {
            "version": 1,
            "producers": {pk_a: 7},
        }

        # Induce deterministic `fs::rename` failure (`EISDIR`: regular tmp file -> directory)
        state_file.unlink()
        state_file.mkdir()
        fail_a8 = kstream.verify_frame(f_a8)
        assert fail_a8["verified"] is False
        assert fail_a8["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert fail_a8["error"] == "ERR_STATE_FILE_COMMIT"

        # Restore original state file; committing `spoke_b` epoch 3 MUST NOT flush failed `spoke_a` epoch 8!
        state_file.rmdir()
        state_file.write_bytes(saved_state)
        ok_b3 = kstream.verify_frame(f_b3)
        assert ok_b3["exit_code"] == EXIT_OK
        assert json.loads(state_file.read_text(encoding="utf-8")) == {
            "version": 1,
            "producers": {pk_a: 7, pk_b: 3},
        }

        # Retrying `spoke_a` epoch 8 now succeeds cleanly because in-memory state rolled back!
        retry_a8 = kstream.verify_frame(f_a8)
        assert retry_a8["exit_code"] == EXIT_OK
        assert json.loads(state_file.read_text(encoding="utf-8")) == {
            "version": 1,
            "producers": {pk_a: 8, pk_b: 3},
        }

    # Same rollback guarantee on single-weights `StreamReceiptVerifier`
    w_path = tmp_path / "op_single.pcrw"
    w_path.write_bytes(pcrw)
    single_state = tmp_path / "single_rollback.json"
    with StreamReceiptVerifier(
        w_path, pubkey=pk_a, monotonic_epochs=True, state_file=single_state
    ) as sstream:
        assert sstream.verify_frame(f_a7)["exit_code"] == EXIT_OK
        saved_single = single_state.read_bytes()
        single_state.unlink()
        single_state.mkdir()
        fail_sw = sstream.verify_frame(f_a8)
        assert fail_sw["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert fail_sw["error"] == "ERR_STATE_FILE_COMMIT"
        single_state.rmdir()
        single_state.write_bytes(saved_single)
        assert sstream.verify_frame(f_a8)["exit_code"] == EXIT_OK
        assert json.loads(single_state.read_text(encoding="utf-8")) == {
            "version": 1,
            "producers": {pk_a: 8},
        }


def test_one_shot_verify_enforces_max_frame_bytes_before_full_read(tmp_path: Path) -> None:
    """R1 Fix: One-shot `verify` enforces `--max-frame-bytes` and rejects >64 MiB sparse files before reading them.

    Asserted by default, none of it depending on wall-clock time: the exact error code; in process, peak
    Python allocation below `PY_PEAK_ALLOC_BOUND_BYTES` (`tracemalloc`); for the one-shot CLI, peak
    resident memory within `CHILD_PEAK_RSS_SLACK_BYTES` of the same binary verifying an honest frame,
    under the 512 MiB address-space cap on platforms that apply it. A verifier that read the file first
    would exceed both memory bounds by the size of the file. The CPU-time guards of the
    oversized-dimensions test are asserted here too; reading 64 MiB costs too little CPU time for them
    to catch it. Timeouts are hang guards. With `PLATONIC_STRICT_TIMING=1` wall-clock bounds
    are asserted too (`< 50 ms` in process, `< 250 ms` per one-shot CLI run).
    """
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0xA5] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()

    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)
    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr_max",
        [{"spoke_id": "s0", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 0}],
    )
    honest_frame = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed)
    assert len(honest_frame) > 128
    honest_path = tmp_path / "honest.pcr"
    honest_path.write_bytes(honest_frame)

    # 1. `--max-frame-bytes 128` and `--max-frame-bytes=128` reject 200+ byte receipt in one-shot `verify`
    for cmd in (
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(honest_path),
            "--max-frame-bytes",
            "128",
            "--json",
        ],
        [
            str(cli_bin),
            "verify",
            "--keyring",
            str(kr_path),
            "--receipt",
            str(honest_path),
            "--max-frame-bytes=128",
            "--json",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == EXIT_TAMPER_OR_CORRUPT
        out = json.loads(proc.stdout.strip())
        assert out["verified"] is False
        assert out["error"] == "ERR_PCR2_FRAME_TOO_LARGE"

    # 2. Sparse > 64 MiB (`MAX_STREAM_FRAME_BYTES + 4096`) receipt file fails via stat/bounded read:
    #    the exact error code, and no allocation or resident memory of the order of the file size
    sparse_oversized = tmp_path / "sparse_oversized.pcr"
    with sparse_oversized.open("wb") as fh:
        fh.truncate(MAX_STREAM_FRAME_BYTES + 4096)

    exc_dec = _reject_in_process(lambda: decode_receipt_pcr_v2(sparse_oversized), "sparse >64MiB decode")
    assert isinstance(exc_dec, ReceiptFormatError)
    assert exc_dec.error_code == "ERR_PCR2_FRAME_TOO_LARGE"

    py_w = _reject_in_process(
        lambda: verify_receipt_python(w_path, sparse_oversized), "sparse >64MiB verify"
    )
    assert py_w["error"] == "ERR_PCR2_FRAME_TOO_LARGE"

    py_kr = _reject_in_process(
        lambda: verify_receipt_keyring_python(kr_path, sparse_oversized), "sparse >64MiB keyring verify"
    )
    assert py_kr["error"] == "ERR_PCR2_FRAME_TOO_LARGE"

    for cli_label, cli_prefix in (
        ("--weights", [str(cli_bin), "verify", "--weights", str(w_path), "--json", "--receipt"]),
        ("--keyring", [str(cli_bin), "verify", "--keyring", str(kr_path), "--json", "--receipt"]),
    ):
        base_sp = _run_child_measured([*cli_prefix, str(honest_path)], f"honest {cli_label} CLI")
        assert base_sp["returncode"] == EXIT_OK, base_sp["stderr"]
        res_sp = _run_child_measured(
            [*cli_prefix, str(sparse_oversized)], f"sparse >64MiB {cli_label} CLI", strict_timed=True
        )
        assert res_sp["returncode"] == EXIT_TAMPER_OR_CORRUPT
        assert json.loads(res_sp["stdout"].strip())["error"] == "ERR_PCR2_FRAME_TOO_LARGE"
        _assert_child_rss_near(res_sp, base_sp, f"sparse >64MiB {cli_label} CLI")
        _assert_child_cpu_bounded(res_sp, base_sp, f"sparse >64MiB {cli_label} CLI")


def test_killed_daemon_sigkill_and_sigterm_releases_state_file_lock(tmp_path: Path) -> None:
    """Regression: OS advisory lock releases immediately on SIGKILL and SIGTERM."""
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0xB1] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()
    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)
    state_file = tmp_path / "ratchet.json"

    f1 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed)
    f2 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=2, signing_seed=seed)
    f3 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=3, signing_seed=seed)
    f4 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=4, signing_seed=seed)
    r1_p = tmp_path / "r1.pcr"
    r2_p = tmp_path / "r2.pcr"
    r3_p = tmp_path / "r3.pcr"
    r4_p = tmp_path / "r4.pcr"
    r1_p.write_bytes(f1)
    r2_p.write_bytes(f2)
    r3_p.write_bytes(f3)
    r4_p.write_bytes(f4)

    for sig_mode, first_frame, replay_p, next_p, exp_ep in (
        ("SIGKILL", f1, r1_p, r2_p, 2),
        ("SIGTERM", f3, r3_p, r4_p, 4),
    ):
        proc = subprocess.Popen(
            [
                str(cli_bin),
                "stream",
                "--weights",
                str(w_path),
                "--pubkey",
                pk_hex,
                "--monotonic-epochs",
                "--state-file",
                str(state_file),
                "--json",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(struct.pack("<I", len(first_frame)) + first_frame)
        proc.stdin.flush()
        hdr_line = proc.stdout.readline().decode("utf-8").strip()
        resp = json.loads(hdr_line)
        assert resp["verified"] is True and resp["exit_code"] == EXIT_OK, resp

        if sig_mode == "SIGKILL":
            proc.kill()
        else:
            proc.terminate()
        proc.wait(timeout=5.0)
        _assert_state_lock_released(tmp_path / "ratchet.json.lock")

        # Replaying last committed epoch fails cleanly (NOT blocked by ERR_STATE_FILE_LOCKED)
        p_replay = subprocess.run(
            [
                str(cli_bin),
                "verify",
                "--weights",
                str(w_path),
                "--pubkey",
                pk_hex,
                "--receipt",
                str(replay_p),
                "--monotonic-epochs",
                "--state-file",
                str(state_file),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_replay.returncode == EXIT_TAMPER_OR_CORRUPT
        assert json.loads(p_replay.stdout.strip())["error"] == "ERR_PCR2_NON_MONOTONIC_EPOCH"

        # Advancing to next epoch succeeds immediately
        p_next = subprocess.run(
            [
                str(cli_bin),
                "verify",
                "--weights",
                str(w_path),
                "--pubkey",
                pk_hex,
                "--receipt",
                str(next_p),
                "--monotonic-epochs",
                "--state-file",
                str(state_file),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_next.returncode == EXIT_OK, p_next.stdout + p_next.stderr
        assert json.loads(p_next.stdout.strip())["verified"] is True
        assert json.loads(state_file.read_text(encoding="utf-8")) == {
            "version": 1,
            "producers": {pk_hex: exp_ep},
        }


def test_weights_mode_ratchet_requires_pinned_pubkey(tmp_path: Path) -> None:
    """Regression: `--weights` + `--state-file`/`--monotonic-epochs` requires `--pubkey`,
    and pinned `--pubkey PK1` rejects `PK2 != PK1` without mutating `--state-file`.
    """
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed1 = bytes([0xC1] * 32)
    seed2 = bytes([0xC2] * 32)
    pk1 = ed25519_pubkey_from_seed_py(seed1).hex()

    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)
    r1 = tmp_path / "r1.pcr"
    f1 = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed1)
    f2_other = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed2)
    r1.write_bytes(f1)
    r2_other = tmp_path / "r2_other.pcr"
    r2_other.write_bytes(f2_other)
    state_file = tmp_path / "pinned_state.json"

    bad_cmds = (
        [str(cli_bin), "verify", "--weights", str(w_path), "--receipt", str(r1), "--state-file", str(state_file), "--json"],
        [str(cli_bin), "verify", "--weights", str(w_path), "--receipt", str(r1), "--monotonic-epochs", "--json"],
        [str(cli_bin), "verify", "--weights", str(w_path), "--receipt", str(r1), "--monotonic-epochs", "--state-file", str(state_file), "--json"],
        [str(cli_bin), "stream", "--weights", str(w_path), "--state-file", str(state_file), "--json"],
        [str(cli_bin), "stream", "--weights", str(w_path), "--monotonic-epochs", "--json"],
        [str(cli_bin), "stream", "--weights", str(w_path), "--monotonic-epochs", "--state-file", str(state_file), "--json"],
    )
    for cmd in bad_cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == EXIT_TAMPER_OR_CORRUPT, (cmd, proc.stdout, proc.stderr)
        err_obj = json.loads(proc.stdout.strip())
        assert err_obj["verified"] is False
        assert err_obj["error"] == "ERR_CLI_RATCHET_REQUIRES_PINNED_KEY"

    for kw in ({"monotonic_epochs": True}, {"state_file": state_file}, {"monotonic_epochs": True, "state_file": state_file}):
        with pytest.raises(ReceiptFormatError) as exc_sv:
            StreamReceiptVerifier(w_path, **kw)
        assert exc_sv.value.error_code == "ERR_CLI_RATCHET_REQUIRES_PINNED_KEY"

    # With pinned PK1, legitimate epoch=1 commits PK1 -> other key PK2 is rejected WITHOUT polluting s.json
    with StreamReceiptVerifier(w_path, pubkey=pk1, monotonic_epochs=True, state_file=state_file) as srv:
        ok = srv.verify_frame(f1)
        assert ok["exit_code"] == EXIT_OK
        bad_key = srv.verify_frame(f2_other)
        assert bad_key["exit_code"] == EXIT_TAMPER_OR_CORRUPT
        assert bad_key["error"] == "ERR_PCR2_PUBKEY_MISMATCH"
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"version": 1, "producers": {pk1: 1}}

    # Also verify one-shot `platonic-verify verify` rejects PK2 without adding PK2 to s.json
    r2_other = tmp_path / "r2_other.pcr"
    r2_other.write_bytes(f2_other)
    proc_oneshot_pk2 = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(r2_other),
            "--pubkey",
            pk1,
            "--monotonic-epochs",
            "--state-file",
            str(state_file),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_oneshot_pk2.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(proc_oneshot_pk2.stdout.strip())["error"] == "ERR_PCR2_PUBKEY_MISMATCH"
    assert json.loads(state_file.read_text(encoding="utf-8")) == {"version": 1, "producers": {pk1: 1}}


def test_pcrw_rejects_v1_header_version(tmp_path: Path) -> None:
    """Regression: `.pcrw` format version is 2; v1 weights header fails with ERR_PCRW_UNSUPPORTED_VERSION."""
    assert PCRW_FORMAT_VERSION == 2
    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0xD1] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()

    # Reconstruct a v1 header while keeping payload/footer lengths valid
    v1_body_len = len(pcrw) - SHA256_LEN
    v1_pcrw = bytearray(pcrw)
    v1_pcrw[8:12] = struct.pack("<I", 1)
    v1_body = bytes(v1_pcrw[:v1_body_len])
    v1_full = v1_body + hashlib.sha256(v1_body).digest()

    with pytest.raises(ReceiptFormatError) as exc_py:
        decode_weights_pcrw(v1_full)
    assert exc_py.value.error_code == "ERR_PCRW_UNSUPPORTED_VERSION"

    v1_w_path = tmp_path / "op_v1.pcrw"
    v1_w_path.write_bytes(v1_full)
    r_path = tmp_path / "r.pcr"
    r_path.write_bytes(encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed))
    proc = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(v1_w_path),
            "--receipt",
            str(r_path),
            "--pubkey",
            pk_hex,
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(proc.stdout.strip())["error"] == "ERR_PCRW_UNSUPPORTED_VERSION"


def test_state_file_and_lock_reject_symlinks_without_following(tmp_path: Path) -> None:
    """<state>.lock and <state> symlinks are rejected with ERR_STATE_FILE_CORRUPT without following."""
    import os

    cli_bin = ensure_platonic_verify_cli()
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0xA7] * 32)
    pk_bytes = ed25519_pubkey_from_seed_py(seed)
    pk_hex = pk_bytes.hex()

    w_path = tmp_path / "op.pcrw"
    r_path = tmp_path / "r1.pcr"
    pcr_bytes = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=1, signing_seed=seed)
    w_path.write_bytes(pcrw)
    r_path.write_bytes(pcr_bytes)

    victim_lock_target = tmp_path / "victim_lock_target.txt"
    victim_lock_target.write_text("immutable_lock_target", encoding="utf-8")
    s1 = tmp_path / "ratchet_sym_lock.json"
    os.symlink(victim_lock_target, tmp_path / "ratchet_sym_lock.json.lock")

    proc_lock_sym = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(r_path),
            "--pubkey",
            pk_hex,
            "--monotonic-epochs",
            "--state-file",
            str(s1),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lock_sym.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(proc_lock_sym.stdout.strip())["error"] == "ERR_STATE_FILE_CORRUPT"
    assert victim_lock_target.read_text(encoding="utf-8") == "immutable_lock_target"
    assert not s1.exists()

    victim_state_target = tmp_path / "victim_state_target.json"
    orig_victim_json = '{"version":1,"producers":{}}'
    victim_state_target.write_text(orig_victim_json, encoding="utf-8")
    s2 = tmp_path / "ratchet_sym_state.json"
    os.symlink(victim_state_target, s2)

    proc_state_sym = subprocess.run(
        [
            str(cli_bin),
            "verify",
            "--weights",
            str(w_path),
            "--receipt",
            str(r_path),
            "--pubkey",
            pk_hex,
            "--monotonic-epochs",
            "--state-file",
            str(s2),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_state_sym.returncode == EXIT_TAMPER_OR_CORRUPT
    assert json.loads(proc_state_sym.stdout.strip())["error"] == "ERR_STATE_FILE_CORRUPT"
    assert victim_state_target.read_text(encoding="utf-8") == orig_victim_json


def _signed_and_tampered(tmp_path: Path) -> tuple[Path, Path, str, bytes, bytes]:
    """A weights file, a keyring file, a public key, a signed receipt and a tampered copy of it."""
    pcrw, z_pass = _make_sample_pcrw()
    seed = bytes([0xE7] * 32)
    pk_hex = ed25519_pubkey_from_seed_py(seed).hex()
    w_path = tmp_path / "op.pcrw"
    w_path.write_bytes(pcrw)
    kr_path = write_keyring_bundle_dir(
        tmp_path / "kr", [{"spoke_id": "a", "pubkey": pk_hex, "weights_pcrw": pcrw, "min_epoch": 1}]
    )
    good = encode_receipt_pcr_v2(pcrw, z2=z_pass, epoch_id=5, signing_seed=seed)
    tampered = bytearray(good)
    tampered[len(good) // 2] ^= 4
    return w_path, kr_path, pk_hex, good, bytes(tampered)


@pytest.mark.parametrize("flag", ["-h", "--help", "--self-test"])
def test_help_and_self_test_do_not_replace_a_verification(tmp_path: Path, flag: str) -> None:
    """A file name chosen by the sender of a receipt must not make the program exit with 0 unverified."""
    cli_bin = str(ensure_platonic_verify_cli())
    w_path, kr_path, pk_hex, good, tampered = _signed_and_tampered(tmp_path)
    (tmp_path / flag).write_bytes(tampered)
    (tmp_path / "good.pcr").write_bytes(good)
    pinned = ["verify", "--weights", str(w_path), "--pubkey", pk_hex]

    def run(*args: str) -> tuple[int, str]:
        proc = subprocess.run(
            [cli_bin, *args], capture_output=True, text=True, check=False, cwd=tmp_path, input=""
        )
        return proc.returncode, proc.stdout + proc.stderr

    # As the value of an option, each flag is a file name like any other.
    for args in (
        [*pinned, "--receipt", flag],
        [*pinned, "--json", "--receipt", flag],
        ["verify", "--keyring", str(kr_path), "--receipt", flag],
    ):
        code, text = run(*args)
        assert code == EXIT_TAMPER_OR_CORRUPT and "ERR_PCR2_SHA256_MISMATCH" in text, (args, text)
    for args in (["verify", "--keyring", flag, "--receipt", "good.pcr"], ["stream", "--weights", flag]):
        assert run(*args)[0] == EXIT_TAMPER_OR_CORRUPT, args
    out = verify_receipt_cli(w_path, flag, pubkey=pk_hex)
    assert out["verified"] is False and out["returncode"] == EXIT_TAMPER_OR_CORRUPT

    # Next to the options of a verification they are refused, not obeyed.
    code, text = run(*pinned, "--receipt", "good.pcr", flag)
    assert code == EXIT_TAMPER_OR_CORRUPT and "ERR_CLI_UNKNOWN_ARG" in text


def test_help_and_self_test_work_as_commands(tmp_path: Path) -> None:
    cli_bin = str(ensure_platonic_verify_cli())
    for args in (["-h"], ["--help"], ["verify", "--help"], ["stream", "-h"]):
        proc = subprocess.run([cli_bin, *args], capture_output=True, text=True, check=False)
        assert proc.returncode == EXIT_OK and proc.stdout.startswith("Usage:"), args
    for args in (["--self-test"], ["--self-test", "--json"], ["--json", "--self-test"]):
        proc = subprocess.run([cli_bin, *args], capture_output=True, text=True, check=False)
        assert proc.returncode == EXIT_OK and "checks" in proc.stdout, args


class _Pipe:
    """The program's output pipe, with one read replaced."""

    def __init__(self, pipe: Any, first_read: Callable[[], bytes]) -> None:
        self._pipe = pipe
        self._first_read: Callable[[], bytes] | None = first_read

    def readline(self) -> bytes:
        read, self._first_read = self._first_read or self._pipe.readline, None
        return read()

    def close(self) -> None:
        self._pipe.close()


def _stream_verifier(kind: str, w_path: Path, kr_path: Path, pk_hex: str) -> Any:
    if kind == "weights":
        return StreamReceiptVerifier(w_path, pubkey=pk_hex)
    if kind == "keyring":
        return KeyringStreamReceiptVerifier(kr_path)
    if kind == "sdk weights":
        return sdk.PcrV2StreamVerifier(w_path, pubkey=pk_hex)
    return sdk.PcrV2KeyringStreamVerifier(kr_path)


STREAM_KINDS = ["weights", "keyring", "sdk weights", "sdk keyring"]


@pytest.mark.parametrize("kind", STREAM_KINDS)
@pytest.mark.parametrize("batch", [False, True])
def test_no_verdict_after_an_interrupted_stream_call(tmp_path: Path, kind: str, batch: bool) -> None:
    """The answer of an interrupted call stays in the pipe: it must not become the next frame's verdict."""
    w_path, kr_path, pk_hex, good, tampered = _signed_and_tampered(tmp_path)

    def interrupted() -> bytes:
        raise KeyboardInterrupt

    with _stream_verifier(kind, w_path, kr_path, pk_hex) as verifier:
        assert verifier.verify_frame(good)["verified"] is True
        proc = getattr(verifier, "_stream", verifier)._proc
        proc.stdout = _Pipe(proc.stdout, interrupted)
        with pytest.raises(KeyboardInterrupt):
            verifier.verify_frames([good, good]) if batch else verifier.verify_frame(good)
        for call in (
            lambda: verifier.verify_frame(tampered),
            lambda: verifier.verify_frames([tampered]),
            lambda: verifier.verify_frame(b""),
        ):
            with pytest.raises(RuntimeError, match="ERR_STREAM_DESYNCHRONIZED"):
                call()


@pytest.mark.parametrize("kind", STREAM_KINDS)
def test_threads_that_share_a_stream_verifier_get_their_own_verdicts(tmp_path: Path, kind: str) -> None:
    w_path, kr_path, pk_hex, good, tampered = _signed_and_tampered(tmp_path)
    wrong: list[Any] = []

    def work(frame: bytes, expected: bool) -> None:
        try:
            for _ in range(150):
                if verifier.verify_frame(frame)["verified"] is not expected:
                    wrong.append(expected)
                if [v["verified"] for v in verifier.verify_frames([frame, tampered])] != [expected, False]:
                    wrong.append(expected)
        except BaseException as exc:
            wrong.append(exc)

    with _stream_verifier(kind, w_path, kr_path, pk_hex) as verifier:
        threads = [
            threading.Thread(target=work, args=args, daemon=True)
            for args in ((good, True), (tampered, False), (good, True), (tampered, False))
        ]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 60.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        assert not any(thread.is_alive() for thread in threads) and wrong == []


@pytest.mark.parametrize("kind", STREAM_KINDS)
def test_a_verdict_that_names_another_frame_is_refused(tmp_path: Path, kind: str) -> None:
    w_path, kr_path, pk_hex, good, tampered = _signed_and_tampered(tmp_path)
    with _stream_verifier(kind, w_path, kr_path, pk_hex) as verifier:
        line = json.dumps(verifier.verify_frame(good)).encode() + b"\n"
        proc = getattr(verifier, "_stream", verifier)._proc
        proc.stdout = _Pipe(proc.stdout, lambda: line)
        with pytest.raises(RuntimeError, match="ERR_STREAM_DESYNCHRONIZED"):
            verifier.verify_frame(tampered)


def test_a_stream_verifier_says_why_its_program_stopped(tmp_path: Path) -> None:
    """The error of a failed start comes back as the first verdict; later calls must still name it."""
    w_path, _, _, good, _ = _signed_and_tampered(tmp_path)
    with StreamReceiptVerifier(w_path, pubkey="zz") as verifier:
        assert verifier.verify_frame(good)["error"] == "ERR_CLI_INVALID_PUBKEY"
        for _ in range(2):
            with pytest.raises(RuntimeError, match="ERR_STREAM_DAEMON_EXITED.*ERR_CLI_INVALID_PUBKEY"):
                verifier.verify_frame(good)
    with StreamReceiptVerifier(w_path, pubkey="zz") as verifier:
        with pytest.raises(RuntimeError, match="ERR_STREAM_DAEMON_EXITED.*ERR_CLI_INVALID_PUBKEY"):
            verifier.verify_frames([good, good])


def test_python_verifiers_refuse_monotonic_epochs_without_a_state(tmp_path: Path) -> None:
    """Without a place to keep the last epoch, `monotonic_epochs` would silently accept a replay."""
    w_path, kr_path, pk_hex, good, _ = _signed_and_tampered(tmp_path)
    manifest = json.loads(kr_path.read_text(encoding="utf-8"))
    monotonic_path = kr_path.with_name("monotonic.json")
    monotonic_path.write_text(json.dumps({**manifest, "monotonic_epochs": True}), encoding="utf-8")

    refused = {
        "verified": False,
        "exit_code": EXIT_TAMPER_OR_CORRUPT,
        "error": "ERR_CLI_MONOTONIC_REQUIRES_STATE_FILE",
    }
    assert verify_receipt_keyring_python(kr_path, good, monotonic_epochs=True) == refused
    assert verify_receipt_keyring_python(monotonic_path, good) == refused
    with sdk.PcrV2StreamVerifier(w_path, pubkey=pk_hex, monotonic_epochs=True) as verifier:
        assert verifier.verify_one_shot(good, use_cli=False) == refused
        assert verifier.verify_one_shot(good, use_cli=True) == {**refused, "returncode": 1}

    state: dict[str, int] = {}
    assert verify_receipt_keyring_python(monotonic_path, good, epoch_state=state)["verified"] is True
    replay = verify_receipt_keyring_python(monotonic_path, good, epoch_state=state)
    assert replay["error"] == "ERR_PCR2_STALE_EPOCH"
    with sdk.PcrV2KeyringStreamVerifier(monotonic_path) as verifier:
        assert verifier.verify_one_shot(good, use_cli=False)["verified"] is True
        assert verifier.verify_one_shot(good, use_cli=False)["error"] == "ERR_PCR2_STALE_EPOCH"


def test_python_refuses_the_keyring_files_that_the_program_refuses(tmp_path: Path) -> None:
    cli_bin = str(ensure_platonic_verify_cli())
    _, kr_path, _, good, _ = _signed_and_tampered(tmp_path)
    r_path = tmp_path / "good.pcr"
    r_path.write_bytes(good)
    plain = json.loads(kr_path.read_text(encoding="utf-8"))
    weights = plain["spokes"][0]["weights_pcrw_path"]

    def variant(drop: str = "", **fields: Any) -> bytes:
        spoke = {k: v for k, v in {**plain["spokes"][0], **fields}.items() if k != drop}
        return json.dumps({**plain, "spokes": [spoke]}).encode()

    cases = {
        "a pin that is null": variant(weights_sha256=None),
        "a list of pins that is null": variant("weights_sha256", allowed_weights_sha256=None),
        "a field for weights in memory": variant("weights_pcrw_path", weights_pcrw=str(kr_path.parent / weights)),
        "bytes that are not UTF-8": variant().replace(b'"a"', b'"\xff"'),
        "a path with a NUL": variant(weights_pcrw_path="w\0.pcrw"),
    }
    kr_path.write_bytes(variant())
    assert verify_receipt_keyring_python(kr_path, good)["verified"] is True
    for name, text in cases.items():
        kr_path.write_bytes(text)
        proc = subprocess.run(
            [cli_bin, "verify", "--keyring", str(kr_path), "--receipt", str(r_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        rust = json.loads(proc.stdout)
        assert rust["verified"] is False and proc.returncode == EXIT_TAMPER_OR_CORRUPT, name
        assert verify_receipt_keyring_python(kr_path, good) == rust, name

    # The program also limits how deep the file may be nested. Python refuses these files for their content.
    # The value of `weights_sha256` is at depth 3, so 13 lists around "end" reach the limit of 16.
    for lists, error in ((13, "ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH"), (14, "ERR_KEYRING_JSON_DEPTH")):
        nested: Any = "end"
        for _ in range(lists):
            nested = [nested]
        kr_path.write_bytes(variant(weights_sha256=nested))
        proc = subprocess.run(
            [cli_bin, "verify", "--keyring", str(kr_path), "--receipt", str(r_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == EXIT_TAMPER_OR_CORRUPT, lists
        assert json.loads(proc.stdout)["error"] == error, lists
        assert verify_receipt_keyring_python(kr_path, good)["verified"] is False, lists
