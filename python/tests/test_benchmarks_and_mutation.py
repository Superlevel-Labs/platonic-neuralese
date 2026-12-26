"""Tests for reproducible runtime benchmarks (`R3`), 5-operator Python AST mutation (`R5`),
and the labels (`R5`) and self-checks of `tools/diff_check.py`.
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

import platonic  # noqa: F401  (the benchmark tool leaves a stand-in in sys.modules if it is not loaded)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH_SCRIPT = REPO_ROOT / "tools" / "run_runtime_benchmarks.py"
MUTATE_SCRIPT = REPO_ROOT / "tools" / "mutate_python_ast.py"
DIFF_CHECK_SCRIPT = REPO_ROOT / "tools" / "diff_check.py"
PROOF_TOOL = REPO_ROOT / "tools" / "provenance_proof.py"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_fastcert.py"
COMMITTED_BENCH_JSON = REPO_ROOT / "results" / "v2" / "runtime_benchmarks.json"

# Hang guards, not performance claims: a run that exceeds one of these is treated as stuck.
# The limits are far above any time measured for a healthy run on a loaded machine.
RUNTIME_BUILD_TIMEOUT_S = 1800.0
QUICK_BENCH_TIMEOUT_S = 600.0
MUTATION_CHECK_TIMEOUT_S = 900.0

_GIT_ENV_OVERRIDES = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _load_source_module(mod_name: str, path: pathlib.Path) -> ModuleType:
    """Load a Python module directly from verified source without `.pyc` cache."""
    assert path.is_file() and not path.is_symlink(), f"Invalid module path: {path}"
    src = path.read_text(encoding="utf-8")
    mod = ModuleType(mod_name)
    mod.__file__ = str(path)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        exec(compile(src, str(path), "exec"), mod.__dict__)
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
    return mod


_FORBIDDEN_TMP_TARGET: str = "/" + "/".join(("tmp", "platonic-fastcert" + "-target"))
_PRIVATE_LEAK_RE = _load_source_module(
    "_pin_hygiene_shared_bench_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
).PRIVATE_LEAK_RE


def _has_torch() -> bool:
    try:
        import torch as _torch  # noqa: F401

        return True
    except ImportError:
        return False


def _assert_benchmark_payload_valid(
    data: dict[str, Any],
    *,
    raw_text: str,
    expect_full_grid: bool,
    is_live_run: bool,
) -> None:
    assert _FORBIDDEN_TMP_TARGET not in raw_text
    if m_leak := _PRIVATE_LEAK_RE.search(raw_text):
        raise AssertionError(
            f"Forbidden host/path token {m_leak.group(0)!r} found in benchmark JSON"
        )

    assert data.get("schema_version") == "platonic_runtime_benchmarks_v2"
    prov = data.get("provenance")
    assert isinstance(prov, dict), "Missing provenance object"
    assert prov.get("is_dry_run") is False
    assert isinstance(prov.get("git_dirty"), bool)
    assert prov.get("rosetta_translated") is False
    assert isinstance(prov.get("hardware"), dict) and prov["hardware"].get("rosetta_translated") is False
    assert prov.get("script_path") == "tools/run_runtime_benchmarks.py"
    git_commit = prov.get("git_commit")
    assert isinstance(git_commit, str) and len(git_commit) == 40
    int(git_commit, 16)
    script_sha = prov.get("script_sha256")
    assert isinstance(script_sha, str) and len(script_sha) == 64
    int(script_sha, 16)
    assert script_sha == __import__("hashlib").sha256(BENCH_SCRIPT.read_bytes()).hexdigest()
    for req_str in ("os_arch", "cpu_brand", "python_version", "rustc_version"):
        val = prov.get(req_str)
        assert isinstance(val, str) and val.strip(), f"Missing provenance.{req_str}"

    assert "torch_version" in prov, "Missing provenance.torch_version"
    prov_tv = prov["torch_version"]
    prov_has_torch = prov_tv is not None
    if prov_has_torch:
        assert isinstance(prov_tv, str) and prov_tv.strip()
    if is_live_run:
        assert prov_has_torch == _has_torch()
        fstype = prov.get("state_file_fstype")
        assert isinstance(fstype, str) and fstype.strip(), "Missing provenance.state_file_fstype"

    ds_hashes = prov.get("dataset_hashes")
    assert isinstance(ds_hashes, dict) and len(ds_hashes) >= 1

    rows = data.get("benchmarks")
    assert isinstance(rows, list) and len(rows) >= 2
    seen_triples: set[tuple[int, int, int]] = set()

    required_float_keys = (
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
        "pcr2_stream_persisted_state_file_us",
        "pcr2_verify_kernel_only_us",
    )

    for row in rows:
        d2 = row["d2"]
        k = row["k"]
        batch = row["batch"]
        seen_triples.add((d2, k, batch))
        assert row.get("exact_parity_verified") is True
        assert "pcr2_weights_sha256_us" not in row

        for key in required_float_keys:
            val = row.get(key)
            assert isinstance(val, (int, float)) and not isinstance(val, bool), f"Missing {key}"
            assert val > 0.0, f"Non-positive {key}={val} on {(d2, k, batch)}"
        if is_live_run or "pcr2_stream_in_memory_roundtrip_us" in row:
            im_rt = row.get("pcr2_stream_in_memory_roundtrip_us")
            assert isinstance(im_rt, (int, float)) and not isinstance(im_rt, bool) and im_rt > 0.0
            assert row.get("state_file_fstype") == prov.get("state_file_fstype")

        assert "torch_cpu" in row
        bt_us = row.get("batch_total_us")
        assert isinstance(bt_us, dict) and "torch_cpu" in bt_us
        if prov_has_torch:
            assert (
                isinstance(row["torch_cpu"], (int, float))
                and not isinstance(row["torch_cpu"], bool)
                and row["torch_cpu"] > 0.0
            )
            assert (
                isinstance(bt_us["torch_cpu"], (int, float))
                and not isinstance(bt_us["torch_cpu"], bool)
                and bt_us["torch_cpu"] > 0.0
            )
        else:
            assert row["torch_cpu"] is None
            assert bt_us["torch_cpu"] is None

        assert row["pcr2_verify_end_to_end_us"] == row["pcr2_cli_cold_oneshot_us"]
        assert row["pcr2_verify_end_to_end_us"] >= row["pcr2_verify_cached_weights_us"]
        assert row["pcr2_verify_cached_weights_us"] >= row["pcr2_verify_kernel_only_us"]
        assert row["pcr2_verify_end_to_end_us"] >= row["pcr2_verify_kernel_only_us"]
        assert (
            row["pcr2_cli_repeat_verify_with_sha256_us"]
            >= row["pcr2_cli_repeat_verify_kernel_us"]
        )

    if expect_full_grid:
        expected_triples = {
            (d2, k, b)
            for d2 in (2048, 4096, 8192)
            for k in (16, 64, 128)
            for b in (1, 256)
        }
        assert seen_triples == expected_triples
    else:
        batches_seen = {b for (_, _, b) in seen_triples}
        assert batches_seen == {1, 256}


@pytest.fixture(scope="module")
def built_runtime() -> pathlib.Path:
    """Build the Rust runtime once, outside any timed or time-limited call.

    A cold `cargo build` takes minutes; it is not what the benchmark tests measure.
    """
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(BUILD_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=RUNTIME_BUILD_TIMEOUT_S,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    build_dir = REPO_ROOT / "runtime" / "build"
    assert build_dir.is_dir()
    return build_dir


def _repo_has_commit(commit: str) -> bool:
    if not (REPO_ROOT / ".git").exists():
        return False
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=str(REPO_ROOT),
        env={**os.environ, **_GIT_ENV_OVERRIDES},
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def _root_holding_benchmark_commit(tmp_path: pathlib.Path) -> pathlib.Path:
    """A root in which the unmodified benchmark tool can ask git about the recorded commit.

    In a clone with the original history that is the repository itself. In a repository
    published without that commit (one new root commit, or an export with no `.git`) it is a
    scratch repository into which `tools/provenance_proof.py --write-git-objects` has written
    the verified proof objects; the working repository's own object store is not touched.
    """
    recorded = json.loads(COMMITTED_BENCH_JSON.read_text(encoding="utf-8"))["provenance"]["git_commit"]
    if _repo_has_commit(recorded):
        return REPO_ROOT
    scratch = tmp_path / "proof_objects_repo"
    scratch.mkdir()
    env = {**os.environ, **_GIT_ENV_OVERRIDES}
    subprocess.run(["git", "init", "-q"], cwd=str(scratch), env=env, check=True)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(PROOF_TOOL), "--write-git-objects", "--into", str(scratch)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    return scratch


def _darwin_kernel_fstypename(path: pathlib.Path) -> str | None:
    """Filesystem type name from `statfs(2)`, read independently of the tool under test."""
    import ctypes
    import ctypes.util

    lib_path = ctypes.util.find_library("c")
    if lib_path is None:
        return None
    libc = ctypes.CDLL(lib_path, use_errno=True)
    # x86_64 keeps a legacy `statfs`; the layout read below is the 64-bit-inode one.
    fn = getattr(libc, "statfs$INODE64", None) if hasattr(libc, "statfs$INODE64") else libc.statfs
    buf = ctypes.create_string_buffer(4096)
    if fn(os.fsencode(str(path)), buf) != 0:
        return None
    name = buf.raw[72:88].split(b"\0", 1)[0].decode("ascii", errors="replace")
    return name or None


def _write_archive_git_shim(shim_dir: pathlib.Path) -> pathlib.Path:
    """Create an executable `git` shim for `.git`-less archive exports returning 40 zeros for `rev-parse HEAD`."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    real_git = "/usr/bin/git" if pathlib.Path("/usr/bin/git").is_file() else (shutil.which("git") or "/usr/bin/git")
    shim_path = shim_dir / "git"
    shim_path.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "rev-parse" ] && [ "$2" = "HEAD" ]; then\n'
        '  echo "0000000000000000000000000000000000000000"\n'
        "  exit 0\n"
        "fi\n"
        f'exec "{real_git}" "$@"\n',
        encoding="utf-8",
    )
    shim_path.chmod(0o755)
    return shim_path


@pytest.mark.needs_native_python
def test_runtime_benchmarks_quick_cli_and_schema(tmp_path: pathlib.Path, built_runtime: pathlib.Path) -> None:
    assert BENCH_SCRIPT.is_file(), f"Missing {BENCH_SCRIPT}"
    del built_runtime
    out_json = tmp_path / "quick_bench.json"

    has_git_dir = (REPO_ROOT / ".git").exists()
    shim_dir = tmp_path / "git_shim"
    _write_archive_git_shim(shim_dir)

    proc_env: dict[str, str] | None = None
    if not has_git_dir:
        proc_env = dict(os.environ)
        proc_env["PATH"] = f"{shim_dir}{os.pathsep}{proc_env.get('PATH', '/usr/bin:/bin')}"

    # The runtime is already built (fixture), so this call does not include a cargo build.
    # `timeout` is a hang guard: subprocess.TimeoutExpired fails the test.
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--quick", "--allow-dirty", "--out", str(out_json)],
        cwd=str(REPO_ROOT),
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=QUICK_BENCH_TIMEOUT_S,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_json.is_file()

    raw_text = out_json.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    _assert_benchmark_payload_valid(
        data, raw_text=raw_text, expect_full_grid=False, is_live_run=True
    )
    if not has_git_dir:
        assert data["provenance"]["git_commit"] == "0" * 40

    # Verify the `.git`-less shim handles `rev-parse HEAD` and delegates other subcommands
    non_git_dir = tmp_path / "non_git_cwd"
    non_git_dir.mkdir(parents=True, exist_ok=True)
    shim_env = {
        "PATH": f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    rev_proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(non_git_dir),
        env=shim_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rev_proc.returncode == 0 and rev_proc.stdout.strip() == "0" * 40
    ver_proc = subprocess.run(
        ["git", "--version"],
        cwd=str(non_git_dir),
        env=shim_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_proc.returncode == 0 and "git version" in ver_proc.stdout.lower()


def test_committed_runtime_benchmarks_check_and_negative_controls(tmp_path: pathlib.Path) -> None:
    assert BENCH_SCRIPT.is_file(), f"Missing {BENCH_SCRIPT}"
    assert COMMITTED_BENCH_JSON.is_file(), f"Missing {COMMITTED_BENCH_JSON}"

    raw_text = COMMITTED_BENCH_JSON.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    _assert_benchmark_payload_valid(
        data, raw_text=raw_text, expect_full_grid=True, is_live_run=False
    )

    # `--check` asks git for the recorded commit. `check_root` is the repository when it holds
    # that commit, else a scratch repository holding the committed, verified proof objects.
    check_root = _root_holding_benchmark_commit(tmp_path)
    root_args = [] if check_root == REPO_ROOT else ["--root", str(check_root)]
    in_args = [] if check_root == REPO_ROOT else ["--in", str(COMMITTED_BENCH_JSON)]
    proc_ok = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--check", *in_args, *root_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stdout={proc_ok.stdout}\nstderr={proc_ok.stderr}"

    # Negative control 1: is_dry_run = True must fail --check
    bad_dry = copy.deepcopy(data)
    bad_dry["provenance"]["is_dry_run"] = True
    bad_dry_path = tmp_path / "bad_dry.json"
    bad_dry_path.write_text(json.dumps(bad_dry), encoding="utf-8")
    proc_dry = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--check", "--in", str(bad_dry_path), *root_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dry.returncode != 0
    assert "ERR_DRY_RUN_FORBIDDEN" in proc_dry.stderr, proc_dry.stderr
    assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" not in proc_dry.stderr, proc_dry.stderr

    # Negative control 2: end_to_end < kernel_only must fail --check
    bad_lat = copy.deepcopy(data)
    bad_lat["benchmarks"][0]["pcr2_verify_end_to_end_us"] = (
        bad_lat["benchmarks"][0]["pcr2_verify_kernel_only_us"] * 0.5
    )
    bad_lat_path = tmp_path / "bad_lat.json"
    bad_lat_path.write_text(json.dumps(bad_lat), encoding="utf-8")
    proc_lat = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--check", "--in", str(bad_lat_path), *root_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_lat.returncode != 0
    assert "ERR_PCR2_ORDER_E2E_LT_KERNEL" in proc_lat.stderr, proc_lat.stderr
    assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" not in proc_lat.stderr, proc_lat.stderr

    # Negative control 3: home path leak in provenance must fail --check
    bad_path_obj = copy.deepcopy(data)
    bad_path_obj["provenance"]["script_path"] = "/" + "Users" + "/alice/run_runtime_benchmarks.py"
    bad_path_file = tmp_path / "bad_path.json"
    bad_path_file.write_text(json.dumps(bad_path_obj), encoding="utf-8")
    proc_path = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--check", "--in", str(bad_path_file), *root_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_path.returncode != 0
    assert "ERR_BAD_SCRIPT_PATH" in proc_path.stderr, proc_path.stderr
    assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" not in proc_path.stderr, proc_path.stderr


def test_benchmark_torch_version_cross_env_portability(tmp_path: pathlib.Path) -> None:
    """Verify committed/artifact validation binds `torch_cpu` to `provenance.torch_version`,
    independent of whether the current test runner environment has `torch` installed.
    """
    import hashlib

    bench_mod = _load_source_module("run_runtime_benchmarks_verified", BENCH_SCRIPT)
    check_root = _root_holding_benchmark_commit(tmp_path)
    base_data = json.loads(COMMITTED_BENCH_JSON.read_text(encoding="utf-8"))
    current_bench_sha = hashlib.sha256(BENCH_SCRIPT.read_bytes()).hexdigest()
    stale_vs_live = base_data["provenance"].get("script_sha256") != current_bench_sha
    base_data["provenance"]["script_sha256"] = current_bench_sha
    base_data["provenance"].setdefault("state_file_fstype", "apfs")
    for r in base_data["benchmarks"]:
        r.setdefault("state_file_fstype", base_data["provenance"]["state_file_fstype"])
        r.setdefault("pcr2_stream_in_memory_roundtrip_us", r["pcr2_verify_cached_weights_us"])

    # Case 1: `torch_version: "2.5.0"` with populated `torch_cpu` & `batch_total_us.torch_cpu`
    mock_with_torch = copy.deepcopy(base_data)
    mock_with_torch["provenance"]["torch_version"] = "2.5.0"
    for r in mock_with_torch["benchmarks"]:
        r["torch_cpu"] = 14.25
        r["batch_total_us"]["torch_cpu"] = round(14.25 * r["batch"], 3)
    with_torch_path = tmp_path / "mock_with_torch.json"
    with_torch_txt = json.dumps(mock_with_torch)
    with_torch_path.write_text(with_torch_txt, encoding="utf-8")
    _assert_benchmark_payload_valid(
        mock_with_torch, raw_text=with_torch_txt, expect_full_grid=True, is_live_run=False
    )
    assert (
        bench_mod.validate_benchmark_json_file(
            with_torch_path, allow_dirty=stale_vs_live, repo_root=check_root
        )
        == []
    )

    # Mismatch 1a: `torch_version: "2.5.0"` with `torch_cpu: None` must fail
    bad_missing_tc = copy.deepcopy(mock_with_torch)
    bad_missing_tc["benchmarks"][0]["torch_cpu"] = None
    bad_missing_tc_path = tmp_path / "bad_missing_tc.json"
    bad_missing_tc_path.write_text(json.dumps(bad_missing_tc), encoding="utf-8")
    errs_1a = bench_mod.validate_benchmark_json_file(
        bad_missing_tc_path, allow_dirty=stale_vs_live, repo_root=check_root
    )
    assert any("ERR_TORCH_CPU_MISMATCH_WITH_PROVENANCE" in e for e in errs_1a)

    # Case 2: `torch_version: None` with `torch_cpu: None` & `batch_total_us.torch_cpu: None`
    mock_no_torch = copy.deepcopy(base_data)
    mock_no_torch["provenance"]["torch_version"] = None
    for r in mock_no_torch["benchmarks"]:
        r["torch_cpu"] = None
        r["batch_total_us"]["torch_cpu"] = None
    no_torch_path = tmp_path / "mock_no_torch.json"
    no_torch_txt = json.dumps(mock_no_torch)
    no_torch_path.write_text(no_torch_txt, encoding="utf-8")
    _assert_benchmark_payload_valid(
        mock_no_torch, raw_text=no_torch_txt, expect_full_grid=True, is_live_run=False
    )
    assert (
        bench_mod.validate_benchmark_json_file(no_torch_path, allow_dirty=stale_vs_live, repo_root=check_root)
        == []
    )

    # Mismatch 2a: `torch_version: None` with `torch_cpu: 12.5` must fail
    bad_extra_tc = copy.deepcopy(mock_no_torch)
    bad_extra_tc["benchmarks"][0]["torch_cpu"] = 12.5
    bad_extra_tc_path = tmp_path / "bad_extra_tc.json"
    bad_extra_tc_path.write_text(json.dumps(bad_extra_tc), encoding="utf-8")
    errs_2a = bench_mod.validate_benchmark_json_file(
        bad_extra_tc_path, allow_dirty=stale_vs_live, repo_root=check_root
    )
    assert any("ERR_TORCH_CPU_MISMATCH_WITH_PROVENANCE" in e for e in errs_2a)


def test_runtime_benchmarks_refuse_a_dirty_git_tree(tmp_path: pathlib.Path) -> None:
    """The benchmark tool refuses to stamp provenance from a dirty git working tree.

    The refusal needs a git working tree, and this checkout may be an export with no `.git`.
    So the tool is loaded from a scratch repository that holds a byte-identical copy of it (and
    of the one module it loads when imported) as its only commit. The refusal is then decided
    by a real `git status` there, in a full clone, a clean-root clone and an export alike.
    """
    scratch = (tmp_path / "scratch_checkout").resolve()
    (scratch / "tools").mkdir(parents=True)
    for name in (BENCH_SCRIPT.name, "_pin_hygiene_shared.py"):
        shutil.copy2(REPO_ROOT / "tools" / name, scratch / "tools" / name)
    env = {**os.environ, **_GIT_ENV_OVERRIDES}
    subprocess.run(["git", "init", "-q"], cwd=str(scratch), env=env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(scratch), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "tool copy"], cwd=str(scratch), env=env, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(scratch), env=env, text=True).strip()

    bench_copy = scratch / "tools" / BENCH_SCRIPT.name
    assert bench_copy.read_bytes() == BENCH_SCRIPT.read_bytes()
    bench_mod = _load_source_module("run_runtime_benchmarks_dirty_tree_probe", bench_copy)
    assert bench_mod.REPO_ROOT == scratch
    # The Rosetta refusal is a separate check with its own test; keep it out of this one.
    bench_mod._detect_rosetta_translated = lambda: False

    # A clean tree is not refused and is recorded as clean.
    assert bench_mod._detect_git_dirty() is False
    prov_clean = bench_mod.build_benchmark_provenance(mode="quick")
    assert prov_clean["git_dirty"] is False and prov_clean["git_commit"] == head

    def assert_refused_unless_allowed(what: str) -> None:
        assert bench_mod._detect_git_dirty() is True, what
        with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
            bench_mod.build_benchmark_provenance(mode="quick")
        prov_dirty = bench_mod.build_benchmark_provenance(mode="quick", allow_dirty=True)
        assert prov_dirty["git_dirty"] is True and prov_dirty["git_commit"] == head, what

    # An untracked file makes the tree dirty.
    untracked = scratch / "notes.txt"
    untracked.write_text("x\n", encoding="utf-8")
    assert_refused_unless_allowed("untracked file")
    untracked.unlink()
    assert bench_mod._detect_git_dirty() is False

    # So does a change to a tracked file.
    tracked = scratch / "tools" / "_pin_hygiene_shared.py"
    with tracked.open("a", encoding="utf-8") as handle:
        handle.write("# edited after the commit\n")
    assert_refused_unless_allowed("modified tracked file")


@pytest.mark.needs_native_python
def test_runtime_benchmarks_dirty_rosetta_and_persisted_ratchet_gates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """Regressions: Rosetta refusal, dirty-tree and Rosetta records rejected by
    validation, persisted --state-file validation. The refusal to run in a dirty git tree is in
    `test_runtime_benchmarks_refuse_a_dirty_git_tree`, which does not depend on this checkout
    being a git working tree."""
    del built_runtime
    if not (REPO_ROOT / ".git").exists():
        # An export with no `.git` has no HEAD; the tool then needs the documented shim that
        # answers `git rev-parse HEAD` with 40 zeros (same shim as the --quick test above).
        shim_dir = tmp_path / "git_shim"
        _write_archive_git_shim(shim_dir)
        monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}")

    bench_mod = _load_source_module("run_runtime_benchmarks_gates_probe", BENCH_SCRIPT)

    # 1. Refusal under simulated Rosetta 2 translation unless allow_rosetta=True
    orig_rosetta = bench_mod._detect_rosetta_translated
    try:
        bench_mod._detect_rosetta_translated = lambda: True
        with pytest.raises(RuntimeError, match="ERR_ROSETTA_EMULATION_REFUSED"):
            bench_mod.build_benchmark_provenance(mode="quick", allow_dirty=True)
        prov_ros = bench_mod.build_benchmark_provenance(
            mode="quick", allow_dirty=True, allow_rosetta=True
        )
        assert prov_ros["rosetta_translated"] is True
        assert prov_ros["hardware"]["rosetta_translated"] is True
    finally:
        bench_mod._detect_rosetta_translated = orig_rosetta

    # 2. Run --quick --allow-dirty output, then inject dirty/rosetta/missing persisted latency into --check
    q_path = tmp_path / "q_allow_dirty.json"
    proc_q = subprocess.run(
        [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--quick", "--allow-dirty", "--out", str(q_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=QUICK_BENCH_TIMEOUT_S,
    )
    assert proc_q.returncode == 0, proc_q.stdout + proc_q.stderr
    q_data = json.loads(q_path.read_text(encoding="utf-8"))
    assert q_data["benchmarks"][0]["pcr2_stream_persisted_state_file_us"] > 0.0

    # Dirty tree must fail validate_benchmark_json_file(..., allow_dirty=False)
    bad_dirty = copy.deepcopy(q_data)
    bad_dirty["provenance"]["git_dirty"] = True
    bad_dirty_p = tmp_path / "bad_dirty.json"
    bad_dirty_p.write_text(json.dumps(bad_dirty), encoding="utf-8")
    assert any(
        "ERR_DIRTY_PROVENANCE_TREE" in e
        for e in bench_mod.validate_benchmark_json_file(bad_dirty_p)
    )

    # Rosetta flag True must fail validate_benchmark_json_file
    bad_ros = copy.deepcopy(q_data)
    bad_ros["provenance"]["git_dirty"] = False
    bad_ros["provenance"]["rosetta_translated"] = True
    bad_ros_p = tmp_path / "bad_ros.json"
    bad_ros_p.write_text(json.dumps(bad_ros), encoding="utf-8")
    assert any(
        "ERR_ROSETTA_EMULATION_PROVENANCE" in e
        for e in bench_mod.validate_benchmark_json_file(bad_ros_p)
    )

    # Missing/non-positive pcr2_stream_persisted_state_file_us must fail validate_benchmark_json_file
    bad_pers = copy.deepcopy(q_data)
    bad_pers["provenance"]["git_dirty"] = False
    bad_pers["benchmarks"][0]["pcr2_stream_persisted_state_file_us"] = 0.0
    bad_pers_p = tmp_path / "bad_pers.json"
    bad_pers_p.write_text(json.dumps(bad_pers), encoding="utf-8")
    assert any(
        "pcr2_stream_persisted_state_file_us" in e
        for e in bench_mod.validate_benchmark_json_file(bad_pers_p)
    )


def test_five_operator_python_ast_mutator_zero_survivors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert MUTATE_SCRIPT.is_file(), f"Missing {MUTATE_SCRIPT}"

    # `timeout` is a hang guard: subprocess.TimeoutExpired fails the test. It is not a bound on
    # how fast the mutation run should be; that depends on what else the machine is doing.
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(MUTATE_SCRIPT), "--check", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=MUTATION_CHECK_TIMEOUT_S,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    report = json.loads(proc.stdout)
    # docs/REPORT.md and Section 8 of the paper state both numbers.
    assert (report["evaluated"], report["left_out"]) == (1062, 63)
    assert report["killed"] == report["evaluated"]
    assert report["survivors"] == 0
    assert report["invalid_crashes"] == 0

    expected_ops = {"RAISE_DEL", "CMP_ROR", "BINOP", "BOOLOP", "NOT_DEL"}
    assert set(report["by_operator"].keys()) == expected_ops
    for op_name, stats in report["by_operator"].items():
        assert stats["evaluated"] > 0, f"Operator {op_name} had 0 evaluated mutants"
        assert stats["survivors"] == 0, f"Operator {op_name} had survivors: {stats}"
        assert stats["invalid_crashes"] == 0, f"Operator {op_name} had crashes: {stats}"

    expected_mods = {
        "firewall_cert.py",
        "mahalanobis_cert.py",
        "dual_shift_cert.py",
        "receipt_codec.py",
    }
    assert set(report["by_module"].keys()) == expected_mods
    for mod_name, stats in report["by_module"].items():
        assert stats["evaluated"] > 0, f"Module {mod_name} had 0 evaluated mutants"
        assert stats["survivors"] == 0, f"Module {mod_name} had survivors: {stats}"
        assert stats["invalid_crashes"] == 0, f"Module {mod_name} had crashes: {stats}"

    # The split check and the functions that decode and replay `PLATPCR2` receipts are among the targets.
    assert {"assert_disjoint_splits", "polyhedral_cert"}.issubset(
        set(report["by_module"]["firewall_cert.py"]["target_functions"])
    )
    assert {"mahalanobis_polyhedral_cert"}.issubset(
        set(report["by_module"]["mahalanobis_cert.py"]["target_functions"])
    )
    assert {"evaluate_multislot_mahalanobis"}.issubset(
        set(report["by_module"]["dual_shift_cert.py"]["target_functions"])
    )
    assert {
        "decode_zigzag_leb128_i64",
        "decode_zigzag_leb128_i128",
        "decode_receipt_pcr_v2",
        "_replay_head_checked_i128",
    }.issubset(set(report["by_module"]["receipt_codec.py"]["target_functions"]))

    # How mutants are made, judged and counted, on small functions in memory
    mut_mod = _load_source_module("mutate_python_ast_verified", MUTATE_SCRIPT)

    # 1. Verify 5-target CMP_ROR and BINOP (+<->-, *<->//) generation counts + future annotations
    probe_src = (
        "def f(a: int | float, b: int | float, flag: bool) -> int | float:\n"
        "    if not flag and a <= b:\n"
        "        raise ValueError('ERR_BAD')\n"
        "    return (a + b) * (a // b)\n"
    )
    probe_tree = ast.parse(probe_src, filename="<probe>")
    probe_mutants = mut_mod.collect_function_mutants(
        probe_tree,
        module_label="probe.py",
        target_functions=("f",),
    )
    assert all(
        isinstance(m.fn_tree.body[0], ast.ImportFrom)
        and m.fn_tree.body[0].module == "__future__"
        and m.fn_tree.body[0].names[0].name == "annotations"
        for m in probe_mutants
    )
    by_kind: dict[str, int] = {}
    for m in probe_mutants:
        by_kind[m.operator] = by_kind.get(m.operator, 0) + 1
    assert by_kind == {
        "RAISE_DEL": 1,
        "CMP_ROR": 5,  # full 5-target relational replacement
        "BINOP": 3,  # +, *, //
        "BOOLOP": 1,  # and -> or
        "NOT_DEL": 1,  # not flag -> flag
    }

    # 2. Verify unexercised guard is caught as survivor (never vacuous 0)
    surv_src = (
        "def g(x):\n"
        "    if x < -999999:\n"
        "        raise ValueError('ERR_DEAD')\n"
        "    return x + 1\n"
    )
    surv_res = mut_mod.evaluate_source_mutants_with_oracle(
        source_text=surv_src,
        module_label="surv_probe.py",
        target_functions=("g",),
        oracle_fn=lambda ns: None if ns["g"](5) == 6 else "MISMATCH",
    )
    assert surv_res["survivors"] >= 1

    # 3. Verify TypeError / NameError / SystemExit crashes are NEVER counted as valid kills
    for bad_exc_expr in ("TypeError('bad')", "NameError('undef')", "SystemExit(1)"):
        crash_mut_src = f"def h(x):\n    raise {bad_exc_expr}\n"
        crash_verdict = mut_mod.classify_mutant_execution(
            ast.parse(crash_mut_src, filename="<crash>"),
            module_name="_platonic_crash_probe",
            filename="<crash>",
            oracle_fn=lambda ns: None if ns["h"](2) == 2 else "MISMATCH",
        )
        assert crash_verdict.status == "INVALID_CRASH", (
            f"Expected INVALID_CRASH for {bad_exc_expr}, got {crash_verdict}"
        )

    # 4. The changes that the rules leave out are counted: `n == 0` to `n <= 0` for a length `n`, and
    #    `_ = a - b` to `_ = a + b`
    rules_src = (
        "def f(xs, a, b):\n"
        "    n = len(xs)\n"
        "    _ = a - b\n"
        "    if n == 0:\n"
        "        return 0\n"
        "    return a + b\n"
    )
    rules_res = mut_mod.evaluate_source_mutants_with_oracle(
        source_text=rules_src,
        module_label="rules_probe.py",
        target_functions=("f",),
        oracle_fn=lambda ns: None if (ns["f"]([], 1, 2), ns["f"]([7], 1, 2)) == (0, 3) else "MISMATCH",
    )
    assert (rules_res["evaluated"], rules_res["left_out"]) == (5, 2)  # 4 CMP_ROR + 1 BINOP

    # 5. The line that `--check` prints without `--json` names that number too
    monkeypatch.setattr(mut_mod, "run_all_ast_mutations", lambda: report)
    assert mut_mod.main(["--check"]) == 0
    assert "1062/1062 AST mutants killed (survivors=0, invalid_crashes=0, left_out=63," in capsys.readouterr().out


def test_ast_mutator_intra_module_entry_to_helper_globals_resolution() -> None:
    """Verify mutating `helper` inside a shared module kills all mutants when the oracle calls
    ONLY `ns["entry"]` (`entry -> helper` resolves through shared `__globals__`).
    """
    mut_mod = _load_source_module("mutate_python_ast_helper_probe", MUTATE_SCRIPT)
    sibling_src = (
        "from __future__ import annotations\n\n"
        "def helper(x: int | None) -> int:\n"
        "    if x < 0:\n"
        "        raise ValueError('ERR_NEG_X')\n"
        "    return x * 3 + 2\n\n"
        "def entry(x: int) -> int:\n"
        "    return helper(x) + 10\n"
    )

    def _entry_only_oracle(ns: dict[str, Any]) -> str | None:
        if ns["entry"](0) != 12:
            return "MISMATCH_0"
        if ns["entry"](4) != 24:
            return "MISMATCH_4"
        try:
            ns["entry"](-1)
        except ValueError as exc:
            if "ERR_NEG_X" in str(exc):
                return None
            return f"WRONG_ERR:{exc}"
        return "MISSED_NEG_GUARD"

    res = mut_mod.evaluate_source_mutants_with_oracle(
        source_text=sibling_src,
        module_label="sibling_probe.py",
        target_functions=("helper",),
        oracle_fn=_entry_only_oracle,
    )
    assert res["evaluated"] == 8  # 1 RAISE_DEL + 5 CMP_ROR + 2 BINOP
    assert res["killed"] == 8
    assert res["survivors"] == 0
    assert res["invalid_crashes"] == 0


def test_diff_check_honest_adversarial_tamper_vector_labeling() -> None:
    assert DIFF_CHECK_SCRIPT.is_file()
    txt = DIFF_CHECK_SCRIPT.read_text(encoding="utf-8")
    lower_txt = txt.lower()

    assert "source mutant" not in lower_txt
    assert "source mutants" not in lower_txt
    assert "killed_mutants" not in lower_txt
    assert "mutants_tested" not in lower_txt
    assert "mutants_killed" not in lower_txt
    assert "mutant" not in lower_txt, "diff_check.py alters results, not code: its cases are not mutants"
    assert "adversarial_tamper_vectors" in txt

    proc_help = subprocess.run(
        [sys.executable, "-I", "-B", str(DIFF_CHECK_SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0
    assert "adversarial_tamper_vectors" in proc_help.stdout
    assert "mutant" not in proc_help.stdout.lower()


# The 135 vectors of `tools/diff_check.py` come from Lean. The tests below call parts of the tool with a
# few small inputs of their own, so they need no Lean.


def _load_diff_check() -> tuple[ModuleType, dict[str, ModuleType]]:
    """Load a fresh copy of the tool, and the modules it compares under the names its functions use."""
    diff = _load_source_module("diff_check_small_inputs", DIFF_CHECK_SCRIPT)
    names = ("rc", "fc", "mc", "dsc", "ohc", "fhc", "rcodec", "fast")
    return diff, dict(zip(names, diff.load_platonic_v06_modules()))


def _small_vector(**changes: Any) -> dict[str, Any]:
    """An input with small numbers that passes the gate, with the given fields replaced."""
    vector = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 1,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[2, 0]],
        "W_span": [[1, 0], [0, 2]],
        "mu_span": [18, -3],
        "z1": [18, -3, 0],
        "z2": [18, -3, 1, -2],
        "h": [2, 0],
        "g": [2],
        "s": 1,
        "s_mah": 2,
        "s_span": 1,
        "q": 4,
        "tau": 16,
        "eps_align_sq": 0,
        "eps_null_sq": 10,
        "eps_span_sq": 25,
        "eps_mah_sq": 4,
        "eps_iso_sq": 100,
        "eps_facet0_sq": 4,
        "eps_facet_sq": [4],
        "two_term_x_sq": 0,
        "two_term_y_sq": 0,
        "two_term_m_bound": 0,
        "H": [[2, 0]],
        "G": [[2]],
        "poly_tau": [16],
        "D": [[1, 0]],
        "sae_bias": [0],
        "sae_active_lbs": [0],
        "bus_H": [[2, 0]] * 4,
        "bus_G": [[2]] * 4,
        "bus_tau": [16] * 4,
        "bus_z2_slots": [[18, -3, 1, -2]] * 4,
    }
    return {**vector, **changes}


@pytest.mark.parametrize(
    ("reason", "failure"),
    [
        ("ERR_KEYRING_WEIGHTS_UNAUTHORIZED", "SELF_TEST_KEYRING_CROSS_SPOKE_SPOOF_SURVIVED"),
        ("ERR_KEYRING_UNKNOWN_PUBKEY", "SELF_TEST_KEYRING_UNREGISTERED_PUBKEY_SURVIVED"),
        ("ERR_PCR_UNSIGNED_DOWNGRADE", "SELF_TEST_KEYRING_UNSIGNED_DOWNGRADE_SURVIVED"),
        ("ERR_PCR2_MISSING_SIGNATURE", "SELF_TEST_KEYRING_UNSIGNED_DOWNGRADE_SURVIVED"),
        ("ERR_KEYRING_WEIGHTS_SHA256_PIN_MISMATCH", "SELF_TEST_KEYRING_MANIFEST_TAMPER_SURVIVED"),
        ("ERR_KEYRING_DUPLICATE_PUBKEY", "SELF_TEST_KEYRING_MANIFEST_TAMPER_SURVIVED"),
    ],
)
def test_diff_check_live_cases_notice_a_program_that_ignores_the_keyring(
    reason: str, failure: str, monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """In four live cases the keyring is the only reason to refuse the receipt.

    A one-shot program that accepts such a receipt, or refuses it for another reason, fails its case.
    """
    diff, mods = _load_diff_check()
    rcodec = mods["rcodec"]
    slot_2_fails = [[18, -3, 1, -2], [18, -3, 1, -2], [18, -3, 9, 9], [18, -3, 1, -2]]
    records = [
        {"id": "vec_75", "input": _small_vector()},
        {"id": "vec_76", "input": _small_vector(z2=[18, 17, 1, -2])},  # RejectInSpanShift
        {"id": "vec_79", "input": _small_vector(tau=8)},  # the second weights file
        {"id": "vec_84", "input": _small_vector(bus_z2_slots=slot_2_fails)},
        {"id": "vec_95", "input": _small_vector(bus_z2_slots=slot_2_fails)},
    ]
    real_verify = rcodec.verify_receipt_keyring_cli
    for wrong_answer in (
        {"verified": True, "exit_code": 0},
        {"verified": False, "exit_code": 1, "error": "ERR_OTHER_REASON"},
    ):
        replaced: list[str] = []

        def answer_wrongly(*args: Any, **kwargs: Any) -> dict[str, Any]:
            answer = real_verify(*args, **kwargs)
            if answer.get("error") != reason:
                return answer
            replaced.append(reason)
            return wrong_answer

        monkeypatch.setattr(rcodec, "verify_receipt_keyring_cli", answer_wrongly)
        failures, n_cases, n_refused = diff._run_live_pcr_binary_tamper_vectors(records, rcodec)
        assert replaced == [reason]  # the real program gave this reason, and only once
        assert [f.split(":")[0] for f in failures] == [failure]
        assert (n_cases, n_refused) == (18, 17)


def test_diff_check_refuses_an_export_without_the_bridge_records(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bridge records are the last 15 lines: an export cut after line 120 has none of them."""
    diff, _mods = _load_diff_check()
    export = tmp_path / "cut.jsonl"
    export.write_text("".join(f'{{"id": "vec_{i:02d}"}}\n' for i in range(120)), encoding="utf-8")
    for mode in ("--check", "--self-test"):
        assert diff.main([mode, "--jsonl", str(export)]) == 1
        assert "ERR_V2_BRIDGE_COUNT" in capsys.readouterr().err


class _AnyErrorLine(str):
    """An error line in which the self-test finds every text it looks for."""

    def __contains__(self, _text: object) -> bool:
        return True

    def startswith(self, *_args: Any) -> bool:
        return True


def test_diff_check_self_test_needs_bridge_records_and_counts_each_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without bridge records the self-test fails, and `rejected` is a count, not all or nothing."""
    diff, mods = _load_diff_check()
    clean_summary = {
        "stream_sha256": "0" * 64,
        "rust_fastpath_records": 113,
        "rust_overflow_escalated_records": 7,
        "cli_verified_records": 108,
        "cli_overflow_records": 6,
        "stream_verified_records": 108,
        "stream_overflow_records": 6,
        "weights_refused_records": 6,
    }

    def fake_verify_records(_records: Any, _evaluator: Any, **kwargs: Any) -> tuple[list[str], dict[str, Any]]:
        # The self-test passes `batch_verifier` in the runs that must be free of errors, and only there.
        return ([] if "batch_verifier" in kwargs else [_AnyErrorLine("stub")]), dict(clean_summary)

    one_live_case_fails = (["SELF_TEST_STUB_SURVIVED"], 18, 17)
    monkeypatch.setattr(diff, "verify_records", fake_verify_records)
    monkeypatch.setattr(diff, "verify_batch_group", lambda *_a, **_k: [_AnyErrorLine("stub")])
    monkeypatch.setattr(diff, "default_five_way_evaluator", lambda *_a, **_k: lambda _inp: {})
    monkeypatch.setattr(diff, "_run_live_pcr_binary_tamper_vectors", lambda *_a: one_live_case_fails)

    failures, summary = diff.run_self_test([{"id": "vec_00", "input": {}}], **mods)
    assert failures == [
        "SELF_TEST_STUB_SURVIVED",
        "SELF_TEST_V2_RECORDS_MISSING: expected 15 v2 records, got 0",
    ]
    assert summary["adversarial_tamper_vectors"] == {
        "tested": 82,
        "rejected": 81,
        "semantic": 62,
        "pcr_binary": 18,
        "grid": 2,
    }


def test_diff_check_reports_the_reason_of_a_crash_and_wrong_vector_ids() -> None:
    """A crash is reported with its text, and the ids have to be exactly `vec_00` to `vec_119`."""
    diff, _mods = _load_diff_check()
    grid_ids = [f"vec_{i:02d}" for i in range(120)]
    reason = "ERR_STUB: " + "x" * 400

    def crash(_inp: dict[str, Any]) -> dict[str, Any]:
        raise ValueError(reason)

    def errors_and_summary(ids: list[str]) -> tuple[list[str], dict[str, Any]]:
        limits = {"online_null_min": 0, "online_null_max": 0, "online_span_min": 0, "online_span_max": 0}
        steps = {"online_step_next_eps_null_sq": 0, "online_step_next_eps_span_sq": 0}
        records = [
            {"id": rec_id, "category": "clean", "input": {"n": n, **limits}, "lean": steps}
            for n, rec_id in enumerate(ids)
        ]
        records[-1]["category"] = "misspelled"
        return diff.verify_records(records, crash)

    errors, summary = errors_and_summary(grid_ids)
    assert f"ERR_PARITY[vec_00 (clean)]: EVAL_ERROR:ValueError: {reason[:300]}" in errors
    assert summary["class_counts"] == {"EVAL_ERROR:ValueError": 120}
    assert not any(e.startswith("ERR_GRID_IDS") for e in errors)

    assert "ERR_UNKNOWN_CATEGORY[vec_119]: misspelled" in errors
    assert sum(e.startswith("ERR_UNKNOWN_CATEGORY") for e in errors) == 1

    errors, _summary = errors_and_summary(["vec_186" if i == "vec_86" else i for i in grid_ids])
    assert "ERR_GRID_IDS: missing=['vec_86'], unexpected=['vec_186']" in errors


def test_diff_check_compares_codes_that_the_rust_library_computed(
    monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """A library that refuses the division is noticed: Python does not step in without a trace."""
    diff, mods = _load_diff_check()
    fast = mods["fast"]
    evaluate = diff._build_core_evaluator(
        *(mods[name] for name in ("rc", "fc", "mc", "dsc", "ohc", "fhc", "fast"))
    )

    def verdict() -> str:
        out = evaluate(_small_vector())
        return diff.classify_record(dict(out["python"]), out, rec_id="vec_75")

    assert verdict() == "AGREE"
    # An equal number of another type counts as another value, inside a list too.
    out = evaluate(_small_vector())
    number, numbers = "alignment_residual_sq", "u2"
    for field, value in (
        (number, float(out["python"][number])),
        (numbers, [float(v) for v in out["python"][numbers]]),
    ):
        lean = {**out["python"], field: value}
        assert lean == out["python"]
        assert diff.classify_record(lean, out, rec_id="vec_75") == f"OUTPUT_MISMATCH:{field}"

    assert diff._rust_quantize(fast, [18, -3], 4) == ([4, -1], True)
    # 2^63 does not fit 64 bits. Python divides it, and the flag says so.
    assert diff._rust_quantize(fast, [18, 1 << 63], 4) == ([4, 1 << 61], False)

    real_library = fast.load_fastcert_cdll()

    class RefusesDivision:
        def __getattr__(self, name: str) -> Any:
            return getattr(real_library, name)

        def platonic_ediv_i64(self, *_args: Any) -> int:
            return -2

    monkeypatch.setattr(fast, "load_fastcert_cdll", lambda: RefusesDivision())
    assert verdict() == "RUST_MISMATCH:quantized_u2"

    # Rust and the receipt programs return no fallback tokens, so nothing is compared under their names.
    copied_from_the_input = {"hybrid_fallback_tokens", "canonical_hybrid_fallback_tokens"}
    assert not copied_from_the_input & {*diff.RUST_COMPARED_FIELDS, *diff.STREAM_COMPARED_FIELDS}


def test_diff_check_reports_only_receipts_that_were_sent(
    monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """If the first weights or receipt cannot be used, the two bus receipts are not sent: no status."""
    diff, mods = _load_diff_check()
    evaluate = diff.default_five_way_evaluator(
        *(mods[name] for name in ("rc", "fc", "mc", "dsc", "ohc", "rcodec", "fast")), fhc=mods["fhc"]
    )
    overflow = _small_vector(Q=[[10**10, 0], [0, 10**10], [0, 0], [0, 0]])
    not_encodable = _small_vector(tau=1 << 130)
    for vector, status in (
        (overflow, "REPLAY_OVERFLOW_EXIT_3"),
        (not_encodable, "WEIGHTS_REFUSED_BY_PYTHON_ENCODER"),
    ):
        out = evaluate(vector)
        for program in ("cli", "stream"):
            assert out[program]["pcr_single_status"] == status
            assert out[program]["pcr_multislot_status"] is None
            assert out[program]["pcr_hybrid_status"] is None

    # Four answers have to agree on the overflow. A wrong one must be in the message.
    monkeypatch.setattr(mods["rcodec"], "verify_receipt_python", lambda *_a, **_k: {"exit_code": 0})
    with pytest.raises(ValueError, match=r"ERR_PCR_CLI_OVERFLOW_CONTRACT: .*py1=\{'exit_code': 0\}"):
        evaluate(overflow)


def test_diff_check_compares_every_field_of_the_receipt_answers(
    monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """Python and the receipt programs must report the same fields, with the same values and types."""
    diff, mods = _load_diff_check()
    evaluate = diff.default_five_way_evaluator(
        *(mods[name] for name in ("rc", "fc", "mc", "dsc", "ohc", "rcodec", "fast")), fhc=mods["fhc"]
    )
    vector = _small_vector(frontier_high_dim={"d_hi": 64, "spike_val": 40, "clip_bnd": 50})
    evaluate(vector)

    rcodec = mods["rcodec"]
    python, program = (rcodec, "verify_receipt_python"), (rcodec, "verify_receipt_cli")
    keyring_python, keyring_program = (rcodec, "verify_receipt_keyring_python"), (rcodec, "verify_receipt_keyring_cli")
    running = (rcodec.StreamReceiptVerifier, "verify_frame")
    keyring_running = (rcodec.KeyringStreamReceiptVerifier, "verify_frames")
    missing = object()

    def changing(honest: Any, number: int, change: dict[str, Any]) -> Any:
        """Call `honest`, and change the answer with this number, counted from 0 over all calls."""
        count = itertools.count()

        def changed(answer: dict[str, Any]) -> dict[str, Any]:
            if next(count) != number:
                return answer
            return {name: value for name, value in {**answer, **change}.items() if value is not missing}

        def call(*args: Any, **kwargs: Any) -> Any:
            out = honest(*args, **kwargs)
            return [*map(changed, out)] if isinstance(out, list) else changed(out)

        return call

    for functions, number, change, error in (
        ([python], 0, {"d2": 4.0}, "ERR_PCR_SINGLE_DISAGREE"),
        ([python], 1, {"decision": "AbstainMargin"}, "ERR_PCR_SINGLE_DISAGREE"),
        ([program], 1, {"mode": missing}, "ERR_PCR_SINGLE_DISAGREE"),
        *(
            ([python, program], 1, {name: None}, "ERR_PCR_SINGLE_DISAGREE")
            for name in ("decision", "slot_decisions", "code")
        ),
        *(
            ([python], 2, {name: "other"}, "ERR_PCR_MULTISLOT_PY_CLI_DISAGREE")
            for name in ("decision", "slot_decisions", "packet", "halted_slot")
        ),
        ([program], 2, {"n_slots": 3}, "ERR_PCR_MULTISLOT_PY_CLI_DISAGREE"),
        ([program], 3, {"epoch_id": missing}, "ERR_PCR2_HYBRID_PY_CLI_DISAGREE"),
        ([keyring_python], 0, {"spoke_id": missing}, "ERR_KEYRING_CANON_HYB_VERIFY_FAILED"),
        ([keyring_program], 1, {"epoch_id": 0}, "ERR_KEYRING_FRONTIER_HI_VERIFY_FAILED"),
        ([running], 0, {"weights_sha256": ""}, "ERR_PCR2_STREAM_VERIFY_FAILED.stream_single.: stream="),
        ([running], 1, {"slot_decisions": ["AbstainMargin"] * 4}, "ERR_PCR2_STREAM_VERIFY_FAILED.stream_ms"),
        ([running], 2, {"verified": 1}, "ERR_PCR2_STREAM_VERIFY_FAILED.stream_hyb"),
        ([keyring_running], 0, {"spoke_id": None}, "ERR_PCR2_STREAM_VERIFY_FAILED.stream_kr_canon"),
        ([keyring_running], 1, {"k": missing}, "ERR_KEYRING_STREAM_HI_FAILED: stream="),
    ):
        with monkeypatch.context() as patch:
            for owner, name in functions:
                patch.setattr(owner, name, changing(getattr(owner, name), number, change))
            with pytest.raises(ValueError, match=error):
                evaluate(vector)

    def giving_the_lowest_epoch(honest: Any) -> Any:  # and not the epoch of the receipt
        def call(*args: Any, **kwargs: Any) -> Any:
            lowest = {"epoch_id": kwargs["min_epoch"]} if "min_epoch" in kwargs else {}
            return {**honest(*args, **kwargs), **lowest}

        return call

    for owner, name in (python, program):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, giving_the_lowest_epoch(getattr(owner, name)))
            with pytest.raises(ValueError, match="ERR_PCR_SINGLE_DISAGREE"):
                evaluate(vector)


def test_diff_check_bridge_records_tell_a_number_from_a_boolean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, built_runtime: pathlib.Path
) -> None:
    """In Python `1 == True` and `3 == 3.0` hold, so the bridge check has to compare the types as well."""
    diff, mods = _load_diff_check()
    # One small section with one point serves all four sections of the fixture and all of their witnesses.
    vector = _small_vector()
    target = {"z2": vector["z2"], "mah_sq": 0, "iso_sq": 0, "cert_pass": True}
    pair = {"z1": vector["z1"], **target}
    section = {
        **vector,
        "p_src_cols": [[1, 0, 0], [0, 1, 0]],
        "q_dst_cols": [[1, 0, 0, 0], [0, 1, 0, 0]],
        "w_rows": vector["W"],
        "w_span_rows": vector["W_span"],
        "q_step": vector["q"],
        "clip_bounds": [100] * 4,
        **{w_name: pair for _id, _sec, w_name in diff.V2_OGM_SPECS},
        **{w_name: pair if has_z1 else target for _id, w_name, has_z1 in diff.V2_DFW_SPECS},
    }
    sections = {sec_name for _id, sec_name, _w in diff.V2_OGM_SPECS} | {"adaptive_dual_firewall"}
    fixture = tmp_path / "small_bridge.json"
    fixture.write_text(json.dumps({sec_name: section for sec_name in sections}), encoding="utf-8")

    records = diff.build_expected_v2_lean_records_from_fixture(
        fixture, **{name: mods[name] for name in ("rc", "mc", "dsc", "fhc")}
    )
    assert records[0]["lean"]["outlier_gated_mahalanobis_cert"] is True
    assert diff.verify_v2_bridge_records(records, fixture_path=fixture, **mods)[0] == []

    from_lean = copy.deepcopy(records)
    from_lean[0]["lean"]["outlier_gated_mahalanobis_cert"] = 1
    from_lean[1].update(category=None, d1=3.0, d2="4", k=2.0, r=True)
    code = from_lean[2]["lean"]["dual_firewall_code"]
    from_lean[2]["lean"]["dual_firewall_code"] = [float(x) for x in code]
    errors, _summary = diff.verify_v2_bridge_records(from_lean, fixture_path=fixture, **mods)
    assert [error.split(":")[0] for error in errors] == [
        "ERR_V2_LEAN_PY_MISMATCH[v2_cm_pass.outlier_gated_mahalanobis_cert]",
        "ERR_V2_RUST_OGM_MISMATCH[v2_cm_pass]",
        *(f"ERR_V2_LEAN_PY_MISMATCH[v2_cm_unsafe.{field}]" for field in ("category", "d1", "d2", "k", "r")),
        "ERR_V2_LEAN_PY_MISMATCH[v2_cm_tail.dual_firewall_code]",
        "ERR_V2_RUST_DFW_MISMATCH[v2_cm_tail]",
        "ERR_V2_CLI_KEYRING_MISMATCH[v2_cm_tail]",
        "ERR_V2_MT_BATCH_MISMATCH[cross_model_soundness]",
        "ERR_V2_STREAM_KEYRING_MISMATCH[v2_cm_tail]",
    ]

    def float_code(answer: dict[str, Any]) -> dict[str, Any]:
        return answer | {"code": [float(x) for x in answer["code"]]}

    def float_number(answer: tuple[int, bool]) -> tuple[float, bool]:
        return float(answer[0]), answer[1]

    fast, rcodec = mods["fast"], mods["rcodec"]
    client = rcodec.KeyringStreamReceiptVerifier
    for owner, name, changed, expected in (
        (fast, "fast_outlier_gated_mahalanobis_cert", lambda out: (int(out[0]), out[1]), "RUST_OGM"),
        (fast, "fast_batch_outlier_gated_mahalanobis_mt", lambda out: ([*map(int, out[0])], out[1]), "MT_BATCH"),
        (fast, "fast_batch_outlier_gated_mahalanobis_mt", lambda out: (out[0], float(out[1])), "MT_BATCH"),
        (fast, "fast_evaluate_dual_firewall", lambda out: (out[0], [*map(float, out[1])], out[2]), "RUST_DFW"),
        (fast, "fast_null_residual_sq", float_number, "RUST_DFW"),
        (fast, "fast_in_span_shift_sq", float_number, "RUST_DFW"),
        (fast, "fast_whitened_residual_sq", float_number, "RESIDUAL"),
        (fast, "fast_alignment_residual_sq", float_number, "RESIDUAL"),
        (rcodec, "verify_receipt_keyring_cli", float_code, "CLI_KEYRING"),
        (rcodec, "verify_receipt_keyring_cli", lambda out: out | {"verified": 1}, "CLI_KEYRING"),
        (rcodec, "verify_receipt_keyring_cli", lambda out: out | {"slot_decisions": []}, "CLI_KEYRING"),
        (rcodec, "verify_receipt_keyring_python", float_code, "CLI_KEYRING STREAM_KEYRING"),
        (rcodec, "verify_receipt_keyring_python", lambda out: out | {"spoke_id": "other"}, "CLI_KEYRING STREAM_KEYRING"),
        (client, "verify_frames", lambda out: [*map(float_code, out)], "STREAM_KEYRING"),
        (client, "verify_frames", lambda out: [a | {"n_slots": 2} for a in out], "STREAM_KEYRING"),
    ):
        honest = getattr(owner, name)
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, lambda *args, **kwargs: changed(honest(*args, **kwargs)))
            errors, _summary = diff.verify_v2_bridge_records(records, fixture_path=fixture, **mods)
        codes = {f"ERR_V2_{name}_MISMATCH" for name in expected.split()}
        count = 4 if expected == "MT_BATCH" else 15 * len(codes)
        if expected == "RESIDUAL":  # only a target that comes with its source vector has one
            codes = {"ERR_V2_RUST_OR_FIXTURE_RESIDUAL_MISMATCH", "ERR_V2_RUST_DFW_RESIDUAL_MISMATCH"}
            count = len(diff.V2_OGM_SPECS) + sum(has_z1 for _id, _w, has_z1 in diff.V2_DFW_SPECS)
        assert {error.split("[")[0] for error in errors} == codes, (name, errors)
        assert len(errors) == count, (name, errors)

    # Where Python and both programs give the same wrong answer, the values that are known here tell.
    def blanking(field: str, honest: Any) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            out = honest(*args, **kwargs)
            return [answer | {field: None} for answer in out] if isinstance(out, list) else out | {field: None}

        return call

    for field in ("verified", "exit_code", "ed25519_verified", "spoke_id", "epoch_id", "decision", "code"):
        with monkeypatch.context() as patch:
            for owner, name in (
                (rcodec, "verify_receipt_keyring_python"),
                (rcodec, "verify_receipt_keyring_cli"),
                (client, "verify_frames"),
            ):
                patch.setattr(owner, name, blanking(field, getattr(owner, name)))
            errors, _summary = diff.verify_v2_bridge_records(records, fixture_path=fixture, **mods)
        codes = [error.split("[")[0] for error in errors]
        assert sorted(codes) == ["ERR_V2_CLI_KEYRING_MISMATCH"] * 15 + ["ERR_V2_STREAM_KEYRING_MISMATCH"] * 15, field


def test_diff_check_check_line_names_the_vectors_with_a_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The receipt programs decide 108 of the 120 vectors, and the `--check` line says so."""
    diff, _mods = _load_diff_check()
    summary = {
        "agree_count": 120,
        "n_records": 120,
        "cli_verified_records": 108,
        "stream_verified_records": 107,  # not 108, to tell the two numbers apart
        "stream_sha256": "0" * 64,
    }
    monkeypatch.setattr(diff, "verify_records", lambda *_a, **_k: ([], summary))
    monkeypatch.setattr(diff, "verify_v2_bridge_records", lambda *_a, **_k: ([], {}))
    export = tmp_path / "bridge_only.jsonl"
    export.write_text('{"record_kind": "v2_bridge"}\n' * 15, encoding="utf-8")
    assert diff.main(["--check", "--jsonl", str(export)]) == 0
    assert "cli_verified=108, stream_verified=107" in capsys.readouterr().out


def test_benchmark_commit_script_sha_mismatch_rejected(tmp_path: pathlib.Path) -> None:
    """Regression: `run_runtime_benchmarks.py --check` rejects mismatched git_commit vs script_sha256.

    The test makes its own two-commit repository, so it needs no commit of this repository's
    history: commit c1 holds an altered copy of the benchmark script, commit c2 holds the real
    bytes. A record that names c1 while carrying the real script's SHA-256 must be rejected; the
    same record naming c2 must pass, which shows the rejection is caused by the mismatch alone.
    """
    import hashlib

    data = json.loads(COMMITTED_BENCH_JSON.read_text(encoding="utf-8"))
    real_bytes = BENCH_SCRIPT.read_bytes()
    real_sha = hashlib.sha256(real_bytes).hexdigest()

    repo = tmp_path / "mismatch_repo"
    (repo / "tools").mkdir(parents=True)
    env = {**os.environ, **_GIT_ENV_OVERRIDES}
    subprocess.run(["git", "init", "-q"], cwd=str(repo), env=env, check=True)
    script_in_repo = repo / "tools" / "run_runtime_benchmarks.py"
    script_in_repo.write_bytes(real_bytes + b"\n# altered copy\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c1_altered_script"], cwd=str(repo), env=env, check=True)
    c1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), env=env, text=True).strip()
    script_in_repo.write_bytes(real_bytes)
    subprocess.run(["git", "add", "."], cwd=str(repo), env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c2_real_script"], cwd=str(repo), env=env, check=True)
    c2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), env=env, text=True).strip()
    assert c1 != c2 and len(c1) == 40 and len(c2) == 40

    def _check(commit: str, name: str) -> subprocess.CompletedProcess[str]:
        record = copy.deepcopy(data)
        record["provenance"]["git_commit"] = commit
        record["provenance"]["script_sha256"] = real_sha
        record_path = tmp_path / name
        record_path.write_text(json.dumps(record), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-I", "-B", str(BENCH_SCRIPT), "--check", "--in", str(record_path), "--root", str(repo)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    proc_bad = _check(c1, "names_c1.json")
    assert proc_bad.returncode != 0
    assert "ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH" in (proc_bad.stdout + proc_bad.stderr)
    assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" not in (proc_bad.stdout + proc_bad.stderr)

    proc_good = _check(c2, "names_c2.json")
    assert proc_good.returncode == 0, proc_good.stdout + proc_good.stderr


@pytest.mark.needs_native_python
def test_runtime_benchmarks_roundtrip_fstype_and_shallow_clone_check(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, built_runtime: pathlib.Path
) -> None:
    """Round-trip in-memory vs persisted benchmarks + state_file_fstype + shallow-clone check."""
    import hashlib

    if not (REPO_ROOT / ".git").exists():
        # No HEAD in an export: answer `git rev-parse HEAD` with 40 zeros (see the --quick test).
        shim_dir = tmp_path / "git_shim"
        _write_archive_git_shim(shim_dir)
        monkeypatch.setenv("PATH", f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}")

    bench_mod = _load_source_module("run_runtime_benchmarks_roundtrip_probe", BENCH_SCRIPT)
    fstype = bench_mod.detect_filesystem_type(built_runtime)
    assert isinstance(fstype, str) and len(fstype) > 0
    if sys.platform == "darwin":
        # The tool must name the filesystem the build directory is really on. The expected
        # value comes from the kernel (statfs), not from a fixed name, so the test also holds
        # on volumes that are not APFS.
        kernel_fstype = _darwin_kernel_fstypename(built_runtime)
        assert fstype != "unknown"
        assert kernel_fstype is not None and fstype == kernel_fstype, (fstype, kernel_fstype)

    quick_out = bench_mod.run_benchmark_suite(quick=True, allow_dirty=True)
    assert quick_out["provenance"]["state_file_fstype"] == fstype
    for row in quick_out["benchmarks"]:
        assert row["pcr2_stream_in_memory_roundtrip_us"] > 0.0
        assert row["pcr2_stream_persisted_state_file_us"] > 0.0
        assert row["state_file_fstype"] == fstype

    # Build a 2-commit mini git repo where commit c1 wrote run_runtime_benchmarks.py and commit c2 touched README.md
    origin = tmp_path / "bench_origin"
    (origin / "tools").mkdir(parents=True, exist_ok=True)
    git_env = {**os.environ, **_GIT_ENV_OVERRIDES}
    subprocess.run(["git", "-C", str(origin), "init", "-q"], env=git_env, check=True)
    script_bytes = BENCH_SCRIPT.read_bytes()
    script_sha = hashlib.sha256(script_bytes).hexdigest()
    (origin / "tools" / "run_runtime_benchmarks.py").write_bytes(script_bytes)
    (origin / "README.md").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin), "add", "."], env=git_env, check=True)
    subprocess.run(["git", "-C", str(origin), "commit", "-q", "-m", "c1_bench"], env=git_env, check=True)
    c1 = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    (origin / "README.md").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin), "add", "README.md"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(origin), "commit", "-q", "-m", "c2_docs"], env=git_env, check=True)

    shallow_clone = tmp_path / "bench_shallow"
    full_clone = tmp_path / "bench_full"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{origin}", str(shallow_clone)],
        env=git_env,
        check=True,
    )
    subprocess.run(
        ["git", "clone", "-q", f"file://{origin}", str(full_clone)],
        env=git_env,
        check=True,
    )

    bench_payload = copy.deepcopy(quick_out)
    bench_payload["provenance"]["git_commit"] = c1
    bench_payload["provenance"]["git_dirty"] = False
    bench_payload["provenance"]["script_sha256"] = script_sha
    bench_json_p = tmp_path / "c1_bench.json"
    bench_json_p.write_text(json.dumps(bench_payload, indent=2) + "\n", encoding="utf-8")

    # Shallow clone lacks c1 -> emits ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT (NOT COMMIT_SCRIPT_MISMATCH)
    proc_shallow = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(BENCH_SCRIPT),
            "--check",
            "--in",
            str(bench_json_p),
            "--root",
            str(shallow_clone),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_shallow.returncode != 0
    shallow_msg = proc_shallow.stdout + proc_shallow.stderr
    assert "ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" in shallow_msg, shallow_msg
    assert "ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH" not in shallow_msg, shallow_msg

    # Full clone has c1 -> passes cleanly
    proc_full = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(BENCH_SCRIPT),
            "--check",
            "--in",
            str(bench_json_p),
            "--root",
            str(full_clone),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_full.returncode == 0, proc_full.stdout + proc_full.stderr



def test_zero_bytecode_pollution() -> None:
    """No `__pycache__` directory and no `.pyc`/`.pyo` file in the working tree.

    In a git working tree the walk leaves out directories that an ignore rule names and virtual
    environments under which git tracks no file (same rule as the gates,
    `hygiene_walk_skips_dir`); a `__pycache__` directory is reported wherever the walk meets
    one. Without `.git` every directory is walked.
    """
    shared = _load_source_module(
        "_pin_hygiene_shared_bytecode_walk", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    ignored_dirs = shared.git_ignored_directories(REPO_ROOT)
    tracked_dirs = shared.git_tracked_directories(REPO_ROOT)
    prune_dirs = {".git", ".venv", ".lake", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT, followlinks=True):
        cur = pathlib.Path(dirpath)
        rel = cur.relative_to(REPO_ROOT)
        if not rel.parts:
            dirnames[:] = [d for d in dirnames if d not in prune_dirs]
        for dname in list(dirnames):
            assert dname.lower() != "__pycache__", f"Bytecode directory found: {cur / dname}"
        dirnames[:] = [
            d
            for d in dirnames
            if not shared.hygiene_walk_skips_dir(cur / d, (rel / d).as_posix(), ignored_dirs, tracked_dirs)
        ]
        for fname in filenames:
            fpath = cur / fname
            assert fpath.suffix.lower() not in (".pyc", ".pyo"), f"Bytecode file found: {fpath}"
