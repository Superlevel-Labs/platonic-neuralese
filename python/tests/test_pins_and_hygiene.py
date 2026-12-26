#!/usr/bin/env python3
"""Tests for repository bytecode/symlink hygiene, gitignore rules, Lean sync, and report pins."""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

import ast
import array
import copy
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PINS_TOOL_PATH = REPO_ROOT / "tools" / "check_report_pins.py"
DIFF_TOOL_PATH = REPO_ROOT / "tools" / "diff_check.py"


def _load_source_module(mod_name: str, path: Path) -> ModuleType:
    """Load a Python module directly from verified source without ``.pyc`` cache."""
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


def _load_pins_module() -> ModuleType:
    return _load_source_module("check_report_pins", PINS_TOOL_PATH)


_CHECKOUT_PRUNE_TOP_DIRS = {".git", ".venv", ".lake", ".pytest_cache", ".superpowers"}
_CHECKOUT_PRUNE_REL_DIRS = {
    ("runtime", "build"),
    ("runtime", "platonic_fastcert_rs", "target"),
    ("paper", "build"),
    ("experiments", "v2", ".cache"),
}


def _git_checkout_of_this_tree(dest: Path, git_env: dict) -> None:
    """Make ``dest`` a git checkout holding this repository's files.

    Where ``REPO_ROOT`` is a git checkout this is a clone of it, made without ``--local``: that flag
    makes git fail when the temporary directory is on another file system. Where it is not (an
    export with no ``.git``), the files are copied and committed as one new root commit, so the
    staging and merge workflow, which stamps and checks a commit, can still be exercised. The
    result then has none of the commits named in ``results/v2/``: verification inside it rests on
    the proof files under ``results/v2/provenance/history/``.
    """
    if (REPO_ROOT / ".git").exists():
        subprocess.run(["git", "clone", "-q", str(REPO_ROOT), str(dest)], env=git_env, check=True)
        return
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT, topdown=True):
        cur = Path(dirpath)
        rel_parts = cur.relative_to(REPO_ROOT).parts
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d.lower() != "__pycache__"
            and not (not rel_parts and d in _CHECKOUT_PRUNE_TOP_DIRS)
            and (*rel_parts, d) not in _CHECKOUT_PRUNE_REL_DIRS
        )
        for fname in sorted(filenames):
            src_file = cur / fname
            if src_file.suffix.lower() in (".pyc", ".pyo") or fname == ".DS_Store":
                continue
            dst_file = dest.joinpath(*rel_parts, fname)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
    subprocess.run(["git", "init", "-q"], cwd=str(dest), env=git_env, check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(dest), env=git_env, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "export without history as one new root commit"],
        cwd=str(dest),
        env=git_env,
        check=True,
    )


def _load_diff_module() -> ModuleType:
    return _load_source_module("diff_check", DIFF_TOOL_PATH)


def test_gate_scripts_and_cert_modules_use_stdlib_only() -> None:
    """Gate scripts in tools/ and cert kernels in python/platonic/ must use stdlib only."""
    stdlib_names = getattr(sys, "stdlib_module_names", None)
    fallback_stdlib = {
        "__future__",
        "argparse",
        "array",
        "ast",
        "collections",
        "copy",
        "ctypes",
        "dataclasses",
        "difflib",
        "fractions",
        "hashlib",
        "hmac",
        "importlib",
        "io",
        "itertools",
        "json",
        "math",
        "os",
        "pathlib",
        "platform",
        "posix",
        "re",
        "shutil",
        "struct",
        "subprocess",
        "sys",
        "tempfile",
        "types",
        "typing",
        "unittest",
    }
    allowed = (set(stdlib_names) | {"__future__"}) if stdlib_names is not None else fallback_stdlib

    refresh_tool_path = REPO_ROOT / "tools" / "refresh_v2_manifest.py"
    proof_tool_path = REPO_ROOT / "tools" / "provenance_proof.py"
    pure_stdlib_gate_scripts = [
        PINS_TOOL_PATH,
        DIFF_TOOL_PATH,
        REPO_ROOT / "tools" / "gen_metrics.py",
        refresh_tool_path,
        proof_tool_path,
    ]
    for script_path in pure_stdlib_gate_scripts:
        src = script_path.read_text(encoding="utf-8")
        assert ("posix.execv" in src or "os.execv" in src) and '"-I"' in src and '"-B"' in src, (
            f"{script_path.name} missing execv -I -B guard"
        )
        if script_path == PINS_TOOL_PATH:
            script_allowed = allowed | {"_pin_hygiene_shared", "refresh_v2_manifest"}
        elif script_path in (refresh_tool_path, proof_tool_path):
            script_allowed = allowed | {"_pin_hygiene_shared"}
        else:
            script_allowed = allowed
        tree = ast.parse(src, filename=str(script_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in script_allowed, f"Non-stdlib import {alias.name!r} in {script_path.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0 and node.module is not None, (
                    f"Relative import forbidden in {script_path.name}"
                )
                top = node.module.split(".")[0]
                assert top in script_allowed, f"Non-stdlib import {node.module!r} in {script_path.name}"

    shared_helper = REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    shared_src = shared_helper.read_text(encoding="utf-8")
    assert "sys.dont_write_bytecode = True" in shared_src
    shared_tree = ast.parse(shared_src, filename=str(shared_helper))
    for node in ast.walk(shared_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in allowed, f"Non-stdlib import {alias.name!r} in {shared_helper.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, (
                f"Relative import forbidden in {shared_helper.name}"
            )
            top = node.module.split(".")[0]
            assert top in allowed, f"Non-stdlib import {node.module!r} in {shared_helper.name}"

    # Enforce Python 3.9+ f-string syntax compatibility across all tools/*.py and scripts/*.py
    for py_p in [*sorted((REPO_ROOT / "tools").glob("*.py")), *sorted((REPO_ROOT / "scripts").glob("*.py"))]:
        py_src = py_p.read_text(encoding="utf-8")
        py_tree = ast.parse(py_src, filename=str(py_p))
        for node in ast.walk(py_tree):
            if isinstance(node, ast.FormattedValue):
                seg = ast.get_source_segment(py_src, node.value) or ""
                assert "\\" not in seg, (
                    f"PEP 701 backslash inside f-string expression breaks Python <3.12 in {py_p.name}:{node.lineno}"
                )

    allowed_cert = allowed | {"platonic"}
    cert_modules = [
        REPO_ROOT / "python" / "platonic" / "__init__.py",
        REPO_ROOT / "python" / "platonic" / "rational_cert.py",
        REPO_ROOT / "python" / "platonic" / "firewall_cert.py",
        REPO_ROOT / "python" / "platonic" / "mahalanobis_cert.py",
        REPO_ROOT / "python" / "platonic" / "dual_shift_cert.py",
        REPO_ROOT / "python" / "platonic" / "online_hybrid_cert.py",
        REPO_ROOT / "python" / "platonic" / "frontier_hub_cert.py",
        REPO_ROOT / "python" / "platonic" / "receipt_codec.py",
        REPO_ROOT / "python" / "platonic" / "fast_cert.py",
        REPO_ROOT / "python" / "platonic" / "sdk.py",
    ]
    for mod_path in cert_modules:
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_cert, (
                        f"Third-party import {alias.name!r} forbidden in {mod_path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".")[0]
                assert top in allowed_cert, (
                    f"Third-party import {node.module!r} forbidden in {mod_path.name}"
                )


def test_live_repo_bytecode_and_symlink_hygiene() -> None:
    """Walk the live platonic-neuralese repository with followlinks=True."""
    pins = _load_pins_module()
    errors = pins.check_bytecode_hygiene(REPO_ROOT)
    assert errors == [], f"Repository bytecode/symlink hygiene violations: {errors}"


def test_git_ignore_and_untracked_binary_hygiene() -> None:
    """Ensure Rust target/ and runtime/build/ directories are git-ignored and never tracked."""
    git_env = dict(os.environ)
    git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    git_env["GIT_CONFIG_NOSYSTEM"] = "1"

    ignored_probes = [
        "runtime/platonic_fastcert_rs/target/release/libplatonic_fastcert_rs.dylib",
        "runtime/build/libplatonic_fastcert_rs.dylib",
        "runtime/build/libplatonic_fastcert_rs.so",
        "runtime/build/platonic-verify",
        "runtime/build/platonic-verify.sha256",
    ]
    forbidden_prefixes = (
        "runtime/platonic_fastcert_rs/target/",
        "runtime/build/",
    )
    forbidden_suffixes = (".pyc", ".pyo", ".so", ".dylib", ".dll")

    if (REPO_ROOT / ".git").exists():
        for probe in ignored_probes:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", probe],
                cwd=str(REPO_ROOT),
                env=git_env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Expected {probe!r} to be git-ignored"

        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            env=git_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert ls_proc.returncode == 0, ls_proc.stderr
        tracked = [ln.strip() for ln in ls_proc.stdout.splitlines() if ln.strip()]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            probe_repo = Path(tmp) / "gitignore_probe"
            probe_repo.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(probe_repo), "init", "-q"],
                env=git_env,
                capture_output=True,
                text=True,
                check=True,
            )
            shutil.copy2(REPO_ROOT / ".gitignore", probe_repo / ".gitignore")
            for probe in ignored_probes:
                proc = subprocess.run(
                    ["git", "check-ignore", "-q", probe],
                    cwd=str(probe_repo),
                    env=git_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"Expected {probe!r} to be git-ignored"

        prune_top_dirs = {".git", ".venv", ".lake", ".pytest_cache", ".superpowers"}
        prune_rel_dirs = {
            ("runtime", "build"),
            ("runtime", "platonic_fastcert_rs", "target"),
            ("paper", "build"),
            ("experiments", "v2", ".cache"),
        }
        tracked = []
        visited_inodes: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT, topdown=True, followlinks=True):
            cur = Path(dirpath)
            st = os.stat(cur)
            inode_key = (st.st_dev, st.st_ino)
            if inode_key in visited_inodes:
                dirnames[:] = []
                continue
            visited_inodes.add(inode_key)
            rel_dir = cur.relative_to(REPO_ROOT)
            if not rel_dir.parts:
                dirnames[:] = sorted(d for d in dirnames if d not in prune_top_dirs)
            else:
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d not in prune_top_dirs and (*rel_dir.parts, d) not in prune_rel_dirs
                )
            for dname in dirnames:
                assert "__pycache__" not in dname.lower(), (
                    f"Forbidden __pycache__ directory in archive: {(cur / dname).relative_to(REPO_ROOT).as_posix()}"
                )
            for fname in sorted(filenames):
                tracked.append((cur / fname).relative_to(REPO_ROOT).as_posix())

    for rel in tracked:
        assert not rel.startswith(forbidden_prefixes), f"Forbidden build output tracked: {rel}"
        assert not rel.lower().endswith(forbidden_suffixes), f"Forbidden binary/bytecode tracked: {rel}"
        assert "__pycache__" not in rel.lower(), f"Forbidden __pycache__ tracked: {rel}"


def test_hygiene_rejects_case_insensitive_pyc_and_symlinked_pycache() -> None:
    """Verify .pyc/.PYC/.Pyc/.pyo, real __pycache__, symlinked __pycache__, and cycles fail."""
    pins = _load_pins_module()

    # Case-insensitive .PYC and .Pyc
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "evil.PYC").write_bytes(b"1234")
        (root / "sub" / "mixed.Pyc").write_bytes(b"5678")
        errs = pins.check_bytecode_hygiene(root)
        assert any(e.startswith("ERR_BYTECODE_FILE: sub/evil.PYC") for e in errs), errs
        assert any(e.startswith("ERR_BYTECODE_FILE: sub/mixed.Pyc") for e in errs), errs

    # Symlinked __pycache__ (including .pyc hidden inside external target via followlinks=True)
    with tempfile.TemporaryDirectory() as tmp:
        ext = Path(tmp) / "outside_cache"
        ext.mkdir(parents=True)
        (ext / "cached.pyc").write_bytes(b"abcd")
        root = Path(tmp) / "repo"
        (root / "python" / "platonic").mkdir(parents=True)
        (root / "python" / "platonic" / "__pycache__").symlink_to(ext)
        errs = pins.check_bytecode_hygiene(root)
        assert any(e.startswith("ERR_SYMLINKED_PYCACHE:") for e in errs), errs
        assert any(e.startswith("ERR_BYTECODE_FILE:") for e in errs), errs

    # Broken symlink named __pycache__
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "__pycache__").symlink_to(Path(tmp) / "missing_dir")
        errs = pins.check_bytecode_hygiene(root)
        assert any(e.startswith("ERR_SYMLINKED_PYCACHE:") for e in errs), errs

    # Directory symlink cycle termination
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        (root / "a").mkdir(parents=True)
        (root / "a" / "loop").symlink_to(root / "a")
        errs = pins.check_bytecode_hygiene(root)
        assert any(e.startswith("ERR_SYMLINK_CYCLE:") for e in errs), errs


def test_metric_pin_one_digit_drift_and_unpinned_rejection() -> None:
    """Verify 1-digit drift on floats, ints, percentages, sci-notation, and metrics.md fails."""
    pins = _load_pins_module()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pins._write_synthetic_fixture(root)
        assert pins.check_repo(root) == []

        # Allow Rust 1.100.0 version strings without flagging as unpinned metrics
        readme_path = root / "README.md"
        orig_readme = readme_path.read_text(encoding="utf-8")
        readme_path.write_text(orig_readme + "\nBuilt with Rust 1.100.0 toolchain.\n", encoding="utf-8")
        assert pins.check_repo(root) == []
        readme_path.write_text(orig_readme, encoding="utf-8")

        # The fixture keeps its results directly under results/. Beside results/v2/ such a file is no
        # source, because the provenance checks read results/v2/ only.
        (root / "results" / "v2").mkdir()
        errs = pins.check_repo(root)
        assert any(e.startswith("ERR_PIN_INVALID_SOURCE: docs/REPORT.md:") for e in errs), errs
        paper_pins = _load_source_module("check_paper_pins_source_test", REPO_ROOT / "tools" / "check_paper_pins.py")
        (root / "results" / "flat.json").write_text('{"a": 0.5}', encoding="utf-8")
        assert paper_pins.SourceResolver(root).resolve("results/flat.json", "a") == ("ERR_PIN_INVALID_SOURCE", None)
        (root / "results" / "v2").rmdir()
        assert paper_pins.SourceResolver(root).resolve("results/flat.json", "a") == (None, 0.5)
        assert paper_pins.SourceResolver(root).resolve(".", "a") == ("ERR_PIN_INVALID_SOURCE", None)

        # Mutate 1 digit in pinned p-value 0.0040 -> 0.0041
        report_path = root / "docs" / "REPORT.md"
        orig = report_path.read_text(encoding="utf-8")
        report_path.write_text(orig.replace("0.0040", "0.0041", 1), encoding="utf-8")
        errs = pins.check_repo(root)
        assert any(e.startswith("ERR_PIN_VALUE_MISMATCH") for e in errs), errs

        # Restore and inject unpinned percentage into Markdown table
        report_path.write_text(orig + "| Unpinned row | 88.2% |\n", encoding="utf-8")
        errs = pins.check_repo(root)
        assert any(e.startswith("ERR_UNPINNED_METRIC") for e in errs), errs

        # Restore and inject malformed pin comment
        report_path.write_text(orig + "\nValue 12 <!-- pin: broken_without_hash -->\n", encoding="utf-8")
        errs = pins.check_repo(root)
        assert any(e.startswith("ERR_MALFORMED_PIN") for e in errs), errs

        # Restore and inject orphan pin comment without preceding literal
        report_path.write_text(
            orig + "\nNo number here <!-- pin: results/cross_model_probe.json#dataset.n_perm -->\n",
            encoding="utf-8",
        )
        errs = pins.check_repo(root)
        assert any(e.startswith("ERR_ORPHAN_PIN") for e in errs), errs


def test_json_selector_and_platonic_identifier_checks() -> None:
    """Verify list/filter/dotted-key JSON selectors and Platonic.* Lean identifier enforcement."""
    pins = _load_pins_module()
    payload: dict[str, Any] = {
        "models": [
            {"id": "Model_EN", "dim": 24, "cka": 0.9123},
            {"id": "Model_ZH", "dim": 40, "cka": 0.9456},
        ],
        "sweep": {
            "alpha_0.35": {"leak": 1.63e-8},
        },
    }
    ok, val = pins.resolve_json_selector(payload, "models[id=Model_ZH].cka")
    assert ok and val == 0.9456
    ok_idx, val_idx = pins.resolve_json_selector(payload, "models[0].dim")
    assert ok_idx and val_idx == 24
    ok_dot_key, val_dot_key = pins.resolve_json_selector(payload, "sweep[alpha_0.35].leak")
    assert ok_dot_key and val_dot_key == 1.63e-8
    ok_bad, _ = pins.resolve_json_selector(payload, "models[id=Missing].dim")
    assert not ok_bad

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pins._write_synthetic_fixture(root)
        readme = root / "README.md"
        orig = readme.read_text(encoding="utf-8")

        # Wildcard Platonic.* is rejected
        readme.write_text(orig + "\nAll `Platonic.*` modules.\n", encoding="utf-8")
        errs = pins.check_lean_identifiers(root)
        assert any(e.startswith("ERR_WILDCARD_LEAN_IDENT") for e in errs), errs

        # Unresolved Platonic.Fake.thm is rejected
        readme.write_text(orig + "\nTheorem `Platonic.Fake.thm`.\n", encoding="utf-8")
        errs = pins.check_lean_identifiers(root)
        assert any(e.startswith("ERR_UNPINNED_LEAN_IDENT") for e in errs), errs

    # Broadened UNPINNED_HEADER_DIM_RE checks
    for dim_sample in ("N_{\\mathrm{cal}} \\le 1000", "m \\in \\{64,256\\}", "64-D", "d{=}16"):
        assert pins.UNPINNED_HEADER_DIM_RE.search(dim_sample), f"Missed header dim: {dim_sample!r}"


def test_diff_check_three_way_classifier_and_fastpath_unit() -> None:
    """Verify bytecode-free 3-way evaluator, negative ediv, u256/u512 fastpath, and Rust divergence."""
    diff = _load_diff_module()
    rc, fc, mc, fast = diff.load_platonic_cert_modules()
    ev = diff.default_three_way_evaluator(rc, fc, mc, fast)

    # Negative Euclidean lattice coordinates + u256 > 2^204 1-unit breach
    a = 1 << 51
    m_val = a * a + a + 1
    eps_align = (a + 1) * (a + 1) + 1
    inp = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 2,
        "s": 1,
        "s_mah": 1,
        "q": 4,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[1, 0], [0, 2]],
        "z1": [-1, -5, 0],
        "z2": [-1, -5, 0, 0],
        "h": [a, 1],
        "g": [a, 1],
        "tau": -(m_val + 4 * (a + 1)) + 4 * (-1) + 4 * (-2),
        "eps_align_sq": eps_align,
        "eps_null_sq": 0,
        "eps_mah_sq": 4 * eps_align,
        "eps_iso_sq": eps_align,
        "eps_facet0_sq": eps_align,
        "eps_facet_sq": [eps_align],
        "two_term_x_sq": eps_align,
        "two_term_y_sq": 0,
        "two_term_m_bound": m_val,
        "H": [[a, 1]],
        "G": [[a, 1]],
        "poly_tau": [a * (-1) + (-5) - m_val],
        "D": [[1, 0], [0, 1], [-1, -1]],
        "sae_bias": [0, 0, 0],
        "sae_active_lbs": [0, 0, 2],
    }
    res = ev(inp)
    assert res["python"]["quantized_u2"] == [-1, -2]
    assert res["rust"]["quantized_u2"] == [-1, -2]
    assert res["python"]["firewall_decision"] == "AbstainMargin"
    assert res["rust"]["firewall_decision"] == "AbstainMargin"
    assert all(res["rust_fastpath"].values())

    lean_mock = dict(res["python"])
    assert diff.classify_record(lean_mock, res, rec_id="vec_57") == "AGREE"

    # Perturb Rust decision -> caught as RUST_PASSES_LEAN_REJECTS
    tampered_rust = {
        "python": dict(res["python"]),
        "rust": dict(res["rust"], firewall_decision="PassQuantized", firewall_code=[-1, -2]),
        "rust_fastpath": dict(res["rust_fastpath"]),
    }
    assert (
        diff.classify_record(lean_mock, tampered_rust, rec_id="vec_57")
        == "RUST_PASSES_LEAN_REJECTS:firewall_decision"
    )

    # Perturb fastpath flag on in-range vector -> caught as FASTPATH_CONTRACT_VIOLATION
    dropped_fp = {
        "python": dict(res["python"]),
        "rust": dict(res["rust"]),
        "rust_fastpath": dict(res["rust_fastpath"], evaluate_firewall=False),
    }
    assert diff.classify_record(lean_mock, dropped_fp, rec_id="vec_57").startswith(
        "FASTPATH_CONTRACT_VIOLATION"
    )

    # Verify zero __pycache__ / .pyc created by loading and running fast_cert
    pins = _load_pins_module()
    assert pins.check_bytecode_hygiene(REPO_ROOT) == []


def test_diff_check_u512_mahalanobis_and_batch_unit() -> None:
    """Verify > 2^263 u512 Mahalanobis boundary and zero-copy/strided batch per-row -2 escalation."""
    diff = _load_diff_module()
    rc, fc, mc, fast = diff.load_platonic_cert_modules()
    ev = diff.default_three_way_evaluator(rc, fc, mc, fast)

    k_max = (1 << 63) - 1
    eps_mah = k_max * k_max
    eps_iso = (k_max - 2) * (k_max - 2)
    tau_u512 = -(10 * k_max - 10)
    a2 = (45 << 58) + 3
    b2 = (45 << 58) + 5
    inp_60 = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 2,
        "s": 1,
        "s_mah": 1,
        "q": 4,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[1, 0], [0, 1]],
        "z1": [0, 0, 0],
        "z2": [0, 0, 0, 0],
        "h": [6, 8],
        "g": [3, 4],
        "tau": tau_u512,
        "eps_align_sq": eps_iso,
        "eps_null_sq": 0,
        "eps_mah_sq": eps_mah,
        "eps_iso_sq": eps_iso,
        "eps_facet0_sq": 100 * eps_mah,
        "eps_facet_sq": [100 * eps_mah, 100 * eps_mah],
        "two_term_x_sq": a2 * a2,
        "two_term_y_sq": b2 * b2,
        "two_term_m_bound": a2 + b2,
        "H": [[6, 8], [8, 6]],
        "G": [[3, 4], [4, 3]],
        "poly_tau": [tau_u512, tau_u512],
        "D": [[2, 0], [0, 2], [6, 8], [-6, -8]],
        "sae_bias": [0, 1, 0, 10],
        "sae_active_lbs": [1, 1, 0, 2],
    }
    res_sat = ev(inp_60)
    assert res_sat["python"]["mahalanobis_halfspace_cert"] is True
    assert res_sat["rust"]["mahalanobis_halfspace_cert"] is True
    assert res_sat["rust"]["two_term_sqrt_free_cert"] is True
    assert all(res_sat["rust_fastpath"].values())

    inp_61 = dict(inp_60, eps_mah_sq=eps_mah + 1, two_term_x_sq=a2 * a2 + 1)
    res_breach = ev(inp_61)
    assert res_breach["python"]["mahalanobis_halfspace_cert"] is False
    assert res_breach["rust"]["mahalanobis_halfspace_cert"] is False
    assert res_breach["rust"]["two_term_sqrt_free_cert"] is False
    assert all(res_breach["rust_fastpath"].values())

    # Zero-copy memoryview + strided memoryview[::2] batch with per-row -2 overflow escalation
    q_batch = [
        [1000000 if i == j else 0 for j in range(4)] for i in range(6)
    ]
    w_batch = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    h_b = [1000000000, 1, 1, 1]
    g_b = [1000000000000000, 1000000, 1000000, 1000000]
    rows = [
        [500, 500, 200, 200, 0, 0],
        [10, 10, 10, 10, 0, 0],
        [500, 500, 200, 200, 30, -40],
        [500, 500, 200, 200, 20000000, -20000000],
        [1000000000000000000, 200, 200, 200, 0, 0],
    ]
    mv = memoryview(array.array("q", [x for row in rows for x in row]))
    fw_out, fw_fp = fast.fast_batch_evaluate_firewall(
        q_batch, h_b, 1000000, 100, 100000000000000000, 1000, 10**26, mv
    )
    mah_out, mah_fp = fast.fast_batch_mahalanobis_polyhedral(
        q_batch,
        w_batch,
        [h_b, [1, 1, 1, 1]],
        [g_b, [1000000, 1000000, 1000000, 1000000]],
        1000000,
        [100000000000000000, 100000000],
        1000,
        1000,
        mv,
    )
    assert fw_fp == 3 and [d for d, _ in fw_out] == [
        "PassQuantized",
        "AbstainMargin",
        "RejectNullAnomaly",
        "RejectNullAnomaly",
        "PassQuantized",
    ]
    assert mah_fp == 4 and mah_out == [True, False, True, True, True]

    pins = _load_pins_module()
    assert pins.check_bytecode_hygiene(REPO_ROOT) == []


def test_rust_zero_dependency_and_forbid_unsafe_hygiene() -> None:
    """Enforce zero external crates in Cargo.toml and `#![forbid(unsafe_code)]` on line 1 of `src/arith.rs`,
    `src/ed25519.rs`, `src/receipt.rs` and `src/bin/platonic_verify.rs` (`src/lib.rs`, the C-FFI shim, is not checked: it uses `unsafe`)."""
    crate_dir = REPO_ROOT / "runtime" / "platonic_fastcert_rs"
    cargo_toml = (crate_dir / "Cargo.toml").read_text(encoding="utf-8")

    current_section = ""
    dep_entries: list[str] = []
    for raw_line in cargo_toml.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line
            assert "dev-dependencies" not in current_section, f"Forbidden section: {current_section}"
            assert "build-dependencies" not in current_section, (
                f"Forbidden section: {current_section}"
            )
            continue
        if "dependencies" in current_section:
            dep_entries.append(line)
    assert dep_entries == [], f"Cargo.toml must have zero crate dependencies, found: {dep_entries}"

    safe_core_files = [
        crate_dir / "src" / "arith.rs",
        crate_dir / "src" / "ed25519.rs",
        crate_dir / "src" / "receipt.rs",
        crate_dir / "src" / "bin" / "platonic_verify.rs",
    ]
    for rs_path in safe_core_files:
        lines = rs_path.read_text(encoding="utf-8").splitlines()
        assert lines and lines[0].strip() == "#![forbid(unsafe_code)]", (
            f"{rs_path.name} must begin with `#![forbid(unsafe_code)]` on line 1"
        )


def test_platonic_import_zero_heavy_ml_dependencies_subprocess() -> None:
    """Verify importing platonic and its SDK/cert modules loads zero numpy/scipy/torch modules."""
    code = (
        "import sys; sys.path.insert(0, 'python'); "
        "import platonic, platonic.online_hybrid_cert, platonic.frontier_hub_cert, "
        "platonic.receipt_codec, platonic.fast_cert, platonic.sdk, platonic.stats_and_provenance; "
        "assert platonic.__version__ == '2.0.0', platonic.__version__; "
        "assert 'stats_and_provenance' in platonic.__all__; "
        "heavy = {'numpy', 'scipy', 'torch'} & set(sys.modules); "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_v06_five_way_outlier_moe_hub_keyring_and_artifacts_unit() -> None:
    """Verify v0.6 5-way evaluator, outlier MT batch, KeyringStreamReceiptVerifier, and v0.6 JSON artifacts."""
    import hashlib

    diff = _load_diff_module()
    rc, fc, mc, dsc, ohc, fhc, rcodec, fast = diff.load_platonic_v06_modules()
    ev5 = diff.default_five_way_evaluator(rc, fc, mc, dsc, ohc, rcodec, fast, fhc=fhc)

    inp_v06 = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 2,
        "s": 1,
        "s_mah": 2,
        "s_span": 1,
        "q": 4,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[2, 0], [0, 2]],
        "W_span": [[1, 0], [0, 1]],
        "mu_span": [0, 0],
        "z1": [16, 16, 0],
        "z2": [16, 16, 1, 500],
        "h": [1, 1],
        "g": [1, 1],
        "tau": 16,
        "eps_align_sq": 4,
        "eps_null_sq": 300_000,
        "eps_mah_sq": 100,
        "eps_iso_sq": 4,
        "eps_span_sq": 25,
        "eps_facet0_sq": 4,
        "eps_facet_sq": [4, 4],
        "two_term_x_sq": 200,
        "two_term_y_sq": 0,
        "two_term_m_bound": 16,
        "H": [[1, 1], [1, 0]],
        "G": [[1, 1], [1, 0]],
        "W_facets": [[[2, 0], [0, 2]], [[2, 0], [0, 2]]],
        "G_facets": [[1, 1], [1, 0]],
        "eps_facet_mah_sq": [100, 100],
        "poly_tau": [16, 40],
        "D": [[1, 0], [0, 1]],
        "sae_bias": [0, 0],
        "sae_active_lbs": [4, 4],
        "taylor_m_pull": [[2, -1], [-1, 5]],
        "taylor_j": [[2, 0], [1, 1]],
        "taylor_gamma_w": [1, 0],
        "taylor_s_rem": 1,
        "taylor_alpha": 2,
        "taylor_base_readout": 3,
        "taylor_tau_out": 15,
        "taylor_eps_rem_sq": 16,
        "bus_H": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_G": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_tau": [8, 0, 0, 8],
        "bus_z1_slots": [[16, 16, 0], [16, 16, 0], [16, 16, 0], [16, 16, 0]],
        "bus_z2_slots": [
            [16, 16, 1, 2],
            [4, 4, 1, 1],
            [4, 4, 2, 1],
            [16, 16, 0, 2],
        ],
        "aci_scores": [10, 30, 35, 12],
        "aci_theta0": 15,
        "aci_min": 5,
        "aci_max": 100,
        "aci_gamma": 4,
        "aci_p_alpha": 1,
        "aci_q_alpha": 5,
        "online_init_eps_null_sq": 10,
        "online_init_eps_span_sq": 25,
        "online_init_eps_mah_sq": 100,
        "online_null_min": 2,
        "online_null_max": 500_000,
        "online_gamma_null": 3,
        "online_span_min": 5,
        "online_span_max": 600,
        "online_gamma_span": 10,
        "online_p_alpha": 1,
        "online_q_alpha": 5,
        "hybrid_fallback_tokens": [101, 102, 103],
        "sparse_active_mask": [True, False],
        "sparse_eps_active_mah_sq": [100, 100],
        "sparse_eps_dead_mah_sq": [100, 100],
        "clip_bounds": [20, 20, 2, 2],
        "moe_logit_k": 12,
        "moe_logit_k_plus_1": 2,
        "moe_router_lip_sq": 4,
        "moe_step_norm_sq": 4,
        "moe_margin": 6,
        "moe_target_gain": 8,
        "moe_s_lin": 1,
        "moe_eps_rem_sq": 9,
        "moe_norm_u_sq": 1,
        "moe_delta": [2, 0],
        "moe_gamma_w": [1, 0],
        "hub_eps_src_sq": 1,
        "hub_eps_dst_sq": 1,
        "hub_eps_combined_iso_sq": 4,
        "hub_safety_class_id": 7,
        "hub_canon_d_tok": 3,
        "frontier_high_dim": {
            "d_hi": 4100,
            "spike_val": 500,
            "clip_bnd": 2,
        },
    }
    res6 = ev5(inp_v06)
    assert res6["python"]["outlier_gated_mahalanobis_cert"] is True
    assert res6["rust"]["outlier_gated_mahalanobis_cert"] is True
    assert res6["python"]["moe_piecewise_taylor_cert"] is True
    assert res6["rust"]["moe_piecewise_taylor_cert"] is True
    assert res6["python"]["hub_spoke_transport_cert"] is True
    assert res6["rust"]["hub_spoke_transport_cert"] is True
    assert res6["python"]["canonical_hybrid_route"] == "FallbackText"
    assert res6["python"]["canonical_hybrid_fallback_tokens"] == [1007, 0, 0]
    assert res6["cli"]["canonical_hybrid_route"] == "FallbackText"
    assert res6["stream"]["canonical_hybrid_route"] == "FallbackText"
    assert res6["python"]["frontier_hi_dual_fw_decision"] == "RejectNullAnomaly"
    assert res6["cli"]["frontier_hi_dual_fw_decision"] == "RejectNullAnomaly"
    assert res6["stream"]["frontier_hi_dual_fw_decision"] == "RejectNullAnomaly"
    assert res6["python"]["frontier_hi_outlier_mah_cert"] is True
    assert res6["rust"]["frontier_hi_outlier_mah_cert"] is True
    assert diff.classify_record(dict(res6["python"]), res6, rec_id="vec_105") == "AGREE"

    forged_canonical_stream = {
        "python": dict(res6["python"]),
        "rust": dict(res6["rust"]),
        "rust_fastpath": dict(res6["rust_fastpath"]),
        "cli": dict(res6["cli"]),
        "stream": dict(
            res6["stream"],
            canonical_hybrid_route="FastLatent",
            canonical_hybrid_packet=[[4, 4], [1, 1], [1, 1], [4, 4]],
            canonical_hybrid_fallback_tokens=None,
            canonical_hybrid_halted_slot=None,
        ),
    }
    assert (
        diff.classify_record(dict(res6["python"]), forged_canonical_stream, rec_id="vec_105")
        == "STREAM_PASSES_LEAN_REJECTS:canonical_hybrid_route"
    )

    # Multi-threaded `fast_batch_outlier_gated_mahalanobis_mt` parity + per-row -2 overflow escalation
    q_og = [[5 * 10**18, 0], [0, 5 * 10**18], [0, 1], [0, 0]]
    w_og = [[6, 0], [0, 6]]
    clip_og = [9 * 10**18, 9 * 10**18, 2, 9 * 10**18]
    rows_og = [
        [16, 16, 5000, 0],
        [4, 4, 5000, 0],
        [8 * 10**18, 8 * 10**18, 0, 8 * 10**18],
    ]
    mv_og = memoryview(array.array("q", [x for row in rows_og for x in row]))
    og_1t, og_fp_1t = fast.fast_batch_outlier_gated_mahalanobis_mt(
        clip_og,
        q_og,
        w_og,
        inp_v06["h"],
        inp_v06["g"],
        6,
        10**20,
        100,
        4,
        mv_og,
        n_threads=1,
    )
    og_4t, og_fp_4t = fast.fast_batch_outlier_gated_mahalanobis_mt(
        clip_og,
        q_og,
        w_og,
        inp_v06["h"],
        inp_v06["g"],
        6,
        10**20,
        100,
        4,
        mv_og,
        n_threads=4,
    )
    py_og = [
        fhc.outlier_gated_mahalanobis_cert(
            clip_og, q_og, w_og, inp_v06["h"], inp_v06["g"], 6, 10**20, 100, 4, row
        )
        for row in rows_og
    ]
    assert og_1t == og_4t == py_og == [True, False, True]
    assert og_fp_1t == 2 and og_fp_4t == 2

    # Multi-producer `--keyring` + `--monotonic-epochs` daemon verification
    w_spoke0 = rcodec.encode_weights_pcrw(
        Q=[[100, 0], [0, 100], [0, 0], [0, 0]],
        W=inp_v06["W"],
        W_span=inp_v06["W_span"],
        mu_span=[0, 0],
        h=[1, 1],
        g=[1, 1],
        s=100,
        s_mah=2,
        s_span=1,
        q=4,
        tau=16,
        eps_mah_sq=100,
        eps_iso_sq=4,
        eps_null_sq=10 * (100**4),
        eps_span_sq=250_000,
    )
    w_spoke1 = rcodec.encode_weights_pcrw(
        Q=[[100, 0], [0, 100], [0, 0], [0, 0], [0, 0]],
        W=inp_v06["W"],
        W_span=inp_v06["W_span"],
        mu_span=[0, 0],
        h=[1, 1],
        g=[1, 1],
        s=100,
        s_mah=2,
        s_span=1,
        q=4,
        tau=16,
        eps_mah_sq=100,
        eps_iso_sq=4,
        eps_null_sq=10 * (100**4),
        eps_span_sq=250_000,
    )
    seed0 = hashlib.sha256(b"platonic-v06-unit-spoke0").digest()
    seed1 = hashlib.sha256(b"platonic-v06-unit-spoke1").digest()
    pk0 = rcodec.ed25519_pubkey_from_seed_py(seed0)
    pk1 = rcodec.ed25519_pubkey_from_seed_py(seed1)
    f0_ok = rcodec.encode_receipt_pcr_v2(w_spoke0, z2=[3, 3, 0, 0], epoch_id=10, signing_seed=seed0)
    f1_ok = rcodec.encode_receipt_pcr_v2(
        w_spoke1, z2=[3, 3, 0, 0, 0], epoch_id=11, signing_seed=seed1
    )
    f0_cross_spoof = rcodec.encode_receipt_pcr_v2(
        w_spoke0, z2=[3, 3, 0, 0], epoch_id=12, signing_seed=seed1
    )
    f0_next_ok = rcodec.encode_receipt_pcr_v2(
        w_spoke0, z2=[3, 3, 0, 0], epoch_id=12, signing_seed=seed0
    )
    keyring_spokes = [
        {"spoke_id": "spoke_0", "pubkey": pk0, "weights_pcrw": w_spoke0, "min_epoch": 10},
        {"spoke_id": "spoke_1", "pubkey": pk1, "weights_pcrw": w_spoke1, "min_epoch": 10},
    ]
    with rcodec.KeyringStreamReceiptVerifier(
        keyring_spokes, min_epoch=10, monotonic_epochs=True
    ) as daemon:
        assert daemon.verify_frame(f0_ok)["exit_code"] == 0
        assert daemon.verify_frame(f1_ok)["exit_code"] == 0
        assert daemon.verify_frame(f0_cross_spoof)["exit_code"] == 1
        assert daemon.verify_frame(f1_ok)["exit_code"] == 1
        assert daemon.verify_frame(f0_next_ok)["exit_code"] == 0
        assert daemon.is_alive

    pins = _load_pins_module()
    assert pins.check_bytecode_hygiene(REPO_ROOT) == []


def test_v2_results_artifacts_pin_gate() -> None:
    """Verify real v2 results provenance, manifest integrity, zero outcome guards, and negative controls."""
    import hashlib
    import json

    pins = _load_pins_module()
    v2_dir = REPO_ROOT / "results" / "v2"
    assert v2_dir.is_dir() and not v2_dir.is_symlink(), "results/v2 directory missing"
    expected_v2 = (
        "alignment_and_controls.json",
        "conformal_transport_and_drift.json",
        "adaptive_stego_and_hybrid_bus.json",
        "peft_lora_rollouts_and_moe.json",
        "runtime_benchmarks.json",
        "v2_bridge_fixture.json",
    )
    for fname in expected_v2:
        fpath = v2_dir / fname
        assert fpath.is_file() and not fpath.is_symlink(), f"Missing v2 artifact: {fpath}"
    manifest_path = v2_dir / "provenance" / "manifest.json"
    assert manifest_path.is_file() and not manifest_path.is_symlink(), "Missing v2 provenance manifest"

    assert pins.verify_v2_provenance(REPO_ROOT) == []
    assert pins.scan_experiments_outcome_guards(REPO_ROOT) == []

    # Negative controls: is_dry_run=True, script_sha256 mismatch, & synthetic outcome guard
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pins._write_synthetic_fixture(root)
        (root / "results" / "v2").mkdir(parents=True, exist_ok=True)
        (root / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
        ok_script = root / "experiments" / "v2" / "exp_clean.py"
        ok_script.write_text("x = 1 + 2\n", encoding="utf-8")
        ok_sha = hashlib.sha256(ok_script.read_bytes()).hexdigest()

        dry_artifact = root / "results" / "v2" / "dry.json"
        dry_artifact.write_text(
            json.dumps(
                {
                    "provenance": {
                        "is_dry_run": True,
                        "git_commit": "a" * 40,
                        "script_path": "experiments/v2/exp_clean.py",
                        "script_sha256": ok_sha,
                        "dataset_hashes": {"d": "b" * 64},
                    }
                }
            ),
            encoding="utf-8",
        )
        dry_errs = pins.verify_v2_provenance(root)
        assert any(e.startswith("ERR_DRY_RUN_ARTIFACT") for e in dry_errs), dry_errs

        dry_artifact.write_text(
            json.dumps(
                {
                    "provenance": {
                        "is_dry_run": False,
                        "git_commit": "a" * 40,
                        "script_path": "experiments/v2/exp_clean.py",
                        "script_sha256": "0" * 64,
                        "dataset_hashes": {"d": "b" * 64},
                    }
                }
            ),
            encoding="utf-8",
        )
        sha_errs = pins.verify_v2_provenance(root)
        assert any(e.startswith("ERR_INVALID_PROVENANCE_SCRIPT_SHA") for e in sha_errs), sha_errs
        dry_artifact.unlink()

        bad_guard = root / "experiments" / "v2" / "exp_guard.py"
        bad_guard.write_text(
            "def f(recall: float) -> None:\n    if recall < 0.5:\n        raise AssertionError('fail')\n",
            encoding="utf-8",
        )
        og_errs = pins.scan_experiments_outcome_guards(root)
        assert any(e.startswith("ERR_OUTCOME_GUARD") for e in og_errs), og_errs


def test_v05_five_way_online_hybrid_sparse_pcr2_and_stream_unit() -> None:
    """Verify 5-way evaluator, RFC 8032 Ed25519 parity, sparse MT batch, and StreamReceiptVerifier."""
    import hashlib

    diff = _load_diff_module()
    rc, fc, mc, dsc, ohc, rcodec, fast = diff.load_platonic_v05_modules()
    assert diff.verify_rfc8032_ed25519_parity(rcodec, fast) == []

    ev5 = diff.default_five_way_evaluator(rc, fc, mc, dsc, ohc, rcodec, fast)
    inp_v05 = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 2,
        "s": 1,
        "s_mah": 2,
        "s_span": 1,
        "q": 4,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[2, 0], [0, 2]],
        "W_span": [[1, 0], [0, 1]],
        "mu_span": [0, 0],
        "z1": [16, 16, 0],
        "z2": [16, 16, 1, 2],
        "h": [1, 1],
        "g": [1, 1],
        "tau": 16,
        "eps_align_sq": 4,
        "eps_null_sq": 10,
        "eps_mah_sq": 100,
        "eps_iso_sq": 4,
        "eps_span_sq": 25,
        "eps_facet0_sq": 4,
        "eps_facet_sq": [4, 4],
        "two_term_x_sq": 200,
        "two_term_y_sq": 0,
        "two_term_m_bound": 16,
        "H": [[1, 1], [1, 0]],
        "G": [[1, 1], [1, 0]],
        "W_facets": [[[2, 0], [0, 2]], [[2, 0], [0, 2]]],
        "G_facets": [[1, 1], [1, 0]],
        "eps_facet_mah_sq": [100, 100],
        "poly_tau": [16, 40],
        "D": [[1, 0], [0, 1]],
        "sae_bias": [0, 0],
        "sae_active_lbs": [4, 4],
        "taylor_m_pull": [[2, -1], [-1, 5]],
        "taylor_j": [[2, 0], [1, 1]],
        "taylor_gamma_w": [1, 0],
        "taylor_s_rem": 1,
        "taylor_alpha": 2,
        "taylor_base_readout": 3,
        "taylor_tau_out": 15,
        "taylor_eps_rem_sq": 16,
        "bus_H": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_G": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_tau": [8, 0, 0, 8],
        "bus_z1_slots": [[16, 16, 0], [16, 16, 0], [16, 16, 0], [16, 16, 0]],
        "bus_z2_slots": [
            [16, 16, 1, 2],
            [4, 4, 1, 1],
            [4, 4, 2, 1],
            [16, 16, 0, 2],
        ],
        "aci_scores": [10, 30, 35, 12],
        "aci_theta0": 15,
        "aci_min": 5,
        "aci_max": 100,
        "aci_gamma": 4,
        "aci_p_alpha": 1,
        "aci_q_alpha": 5,
        "online_init_eps_null_sq": 10,
        "online_init_eps_span_sq": 25,
        "online_init_eps_mah_sq": 100,
        "online_null_min": 2,
        "online_null_max": 50,
        "online_gamma_null": 3,
        "online_span_min": 5,
        "online_span_max": 600,
        "online_gamma_span": 10,
        "online_p_alpha": 1,
        "online_q_alpha": 5,
        "hybrid_fallback_tokens": [101, 102, 103],
        "sparse_active_mask": [True, False],
        "sparse_eps_active_mah_sq": [100, 100],
        "sparse_eps_dead_mah_sq": [100, 100],
    }
    res5 = ev5(inp_v05)
    assert res5["python"]["online_step_decision"] == "RejectInSpanShift"
    assert res5["rust"]["online_step_decision"] == "RejectInSpanShift"
    assert res5["cli"]["dual_firewall_decision"] == "RejectInSpanShift"
    assert res5["stream"]["dual_firewall_decision"] == "RejectInSpanShift"
    assert res5["cli"]["pcr2_ed25519_verified"] is True
    assert res5["stream"]["pcr2_ed25519_verified"] is True
    assert res5["python"]["hybrid_route"] == "FallbackText"
    assert res5["rust"]["hybrid_route"] == "FallbackText"
    assert res5["cli"]["hybrid_route"] == "FallbackText"
    assert res5["stream"]["hybrid_route"] == "FallbackText"
    assert res5["python"]["sparse_active_cone_cert"] is True
    assert res5["rust"]["sparse_active_cone_cert"] is True
    assert diff.classify_record(dict(res5["python"]), res5, rec_id="vec_95") == "AGREE"

    forged_stream = {
        "python": dict(res5["python"]),
        "rust": dict(res5["rust"]),
        "rust_fastpath": dict(res5["rust_fastpath"]),
        "cli": dict(res5["cli"]),
        "stream": dict(
            res5["stream"],
            hybrid_route="FastLatent",
            hybrid_packet=[[4, 4], [1, 1], [1, 1], [4, 4]],
            hybrid_fallback_tokens=None,
            hybrid_halted_slot=None,
        ),
    }
    assert (
        diff.classify_record(dict(res5["python"]), forged_stream, rec_id="vec_95")
        == "STREAM_PASSES_LEAN_REJECTS:hybrid_route"
    )

    # Multi-threaded `fast_batch_sparse_active_cone_mt` parity + per-row -2 overflow escalation
    q_sc = [[5 * 10**18, 0], [0, 5 * 10**18], [0, 0], [0, 0]]
    rows_sc = [
        [16, 16, 1, 2],
        [20, 10, 0, 0],
        [4, 4, 0, 0],
        [8 * 10**18, 8 * 10**18, 8 * 10**18, 0],
    ]
    mv_sc = memoryview(array.array("q", [x for row in rows_sc for x in row]))
    sc_1t, sc_fp_1t = fast.fast_batch_sparse_active_cone_mt(
        [True, False],
        q_sc,
        inp_v05["W_facets"],
        inp_v05["H"],
        inp_v05["G_facets"],
        4,
        [16, 2 * 10**20],
        inp_v05["sparse_eps_active_mah_sq"],
        inp_v05["sparse_eps_dead_mah_sq"],
        inp_v05["eps_iso_sq"],
        mv_sc,
        n_threads=1,
    )
    sc_4t, sc_fp_4t = fast.fast_batch_sparse_active_cone_mt(
        [True, False],
        q_sc,
        inp_v05["W_facets"],
        inp_v05["H"],
        inp_v05["G_facets"],
        4,
        [16, 2 * 10**20],
        inp_v05["sparse_eps_active_mah_sq"],
        inp_v05["sparse_eps_dead_mah_sq"],
        inp_v05["eps_iso_sq"],
        mv_sc,
        n_threads=4,
    )
    py_sc = [
        ohc.sparse_active_cone_cert(
            [True, False],
            q_sc,
            inp_v05["W_facets"],
            inp_v05["H"],
            inp_v05["G_facets"],
            4,
            [16, 2 * 10**20],
            inp_v05["sparse_eps_active_mah_sq"],
            inp_v05["sparse_eps_dead_mah_sq"],
            inp_v05["eps_iso_sq"],
            row,
        )
        for row in rows_sc
    ]
    assert sc_1t == sc_4t == py_sc and sc_fp_1t == 3 and sc_fp_4t == 3

    # Signed `PLATPCR2` + persistent `StreamReceiptVerifier`: honest=0, malleable S+L=1, overflow=3, survival=0
    q_s100 = [[100, 0], [0, 100], [0, 0], [0, 0]]
    eps_null_s100 = 10 * (100**4)
    w_ok = rcodec.encode_weights_pcrw(
        Q=q_s100,
        W=inp_v05["W"],
        W_span=inp_v05["W_span"],
        mu_span=inp_v05["mu_span"],
        h=inp_v05["h"],
        g=inp_v05["g"],
        s=100,
        s_mah=2,
        s_span=1,
        q=4,
        tau=16,
        eps_mah_sq=100,
        eps_iso_sq=4,
        eps_null_sq=eps_null_s100,
        eps_span_sq=25,
    )
    seed = hashlib.sha256(b"platonic-v05-unit-seed").digest()
    pk = rcodec.ed25519_pubkey_from_seed_py(seed)
    honest_pcr2 = rcodec.encode_receipt_pcr_v2(
        w_ok, z2=[3, 3, 0, 0], epoch_id=100, signing_seed=seed
    )
    dec_honest = rcodec.decode_receipt_pcr_v2(honest_pcr2, pubkey=pk, min_epoch=100)
    honest_payload = honest_pcr2[
        rcodec.PCR2_HEADER_LEN : len(honest_pcr2) - rcodec.SHA256_LEN
    ]
    mal_sig = rcodec.make_malleable_sig_s_plus_l_py(dec_honest["ed25519_sig"])
    mal_pcr2 = diff._seal_custom_pcr2_frame(
        rcodec,
        mode=rcodec.PCR_MODE_SINGLE_SLOT,
        overall_decision=dec_honest["overall_decision"],
        auth_flags=rcodec.PCR2_AUTH_ED25519,
        halted_slot=dec_honest["halted_slot"],
        d2=4,
        k=2,
        n_slots=1,
        epoch_id=100,
        weights_sha256=hashlib.sha256(w_ok).digest(),
        pubkey=pk,
        payload=honest_payload,
        explicit_sig=mal_sig,
    )
    ovf_pcr2 = rcodec.encode_receipt_pcr_v2_raw(
        mode=rcodec.PCR_MODE_SINGLE_SLOT,
        overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=rcodec.NO_HALTED_SLOT,
        d2=4,
        k=2,
        n_slots=1,
        epoch_id=100,
        weights_sha256=hashlib.sha256(w_ok).digest(),
        signing_seed=seed,
        slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=[8 * 10**18, 8 * 10**18, 8 * 10**18, 0],
        claimed_codes=[0, 0],
    )
    with tempfile.TemporaryDirectory(prefix="platonic_v05_unit_") as td:
        w_path = Path(td) / "weights.pcrw"
        w_path.write_bytes(w_ok)
        with rcodec.StreamReceiptVerifier(w_path, pubkey=pk, min_epoch=100) as daemon:
            assert daemon.verify_frame(honest_pcr2)["exit_code"] == 0
            assert daemon.verify_frame(mal_pcr2)["exit_code"] == 1
            assert daemon.verify_frame(ovf_pcr2)["exit_code"] == 3
            assert daemon.verify_frame(honest_pcr2)["exit_code"] == 0
            assert daemon.is_alive

    pins = _load_pins_module()
    assert pins.check_bytecode_hygiene(REPO_ROOT) == []


def test_v04_four_way_dual_shift_taylor_multislot_and_pcr_unit() -> None:
    """Verify bytecode-free 4-way evaluator, MT scope batch, and `.pcr` CLI exit codes 0/1/2/3."""
    import hashlib

    diff = _load_diff_module()
    rc, fc, mc, dsc, rcodec, fast = diff.load_platonic_v04_modules()
    ev4 = diff.default_four_way_evaluator(rc, fc, mc, dsc, rcodec, fast)

    inp_v04 = {
        "d1": 3,
        "d2": 4,
        "k": 2,
        "r": 2,
        "s": 1,
        "s_mah": 2,
        "s_span": 1,
        "q": 4,
        "P": [[1, 0], [0, 1], [0, 0]],
        "Q": [[1, 0], [0, 1], [0, 0], [0, 0]],
        "W": [[2, 0], [0, 2]],
        "W_span": [[1, 0], [0, 1]],
        "mu_span": [0, 0],
        "z1": [16, 16, 0],
        "z2": [16, 16, 1, 2],
        "h": [1, 1],
        "g": [1, 1],
        "tau": 16,
        "eps_align_sq": 4,
        "eps_null_sq": 10,
        "eps_mah_sq": 100,
        "eps_iso_sq": 4,
        "eps_span_sq": 25,
        "eps_facet0_sq": 4,
        "eps_facet_sq": [4, 4],
        "two_term_x_sq": 200,
        "two_term_y_sq": 0,
        "two_term_m_bound": 16,
        "H": [[1, 1], [1, 0]],
        "G": [[1, 1], [1, 0]],
        "W_facets": [[[2, 0], [0, 2]], [[2, 0], [0, 2]]],
        "G_facets": [[1, 1], [1, 0]],
        "eps_facet_mah_sq": [100, 100],
        "poly_tau": [16, 8],
        "D": [[1, 0], [0, 1]],
        "sae_bias": [0, 0],
        "sae_active_lbs": [4, 4],
        "taylor_m_pull": [[2, -1], [-1, 5]],
        "taylor_j": [[2, 0], [1, 1]],
        "taylor_gamma_w": [1, 0],
        "taylor_s_rem": 1,
        "taylor_alpha": 2,
        "taylor_base_readout": 3,
        "taylor_tau_out": 15,
        "taylor_eps_rem_sq": 16,
        "bus_H": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_G": [[1, 1], [1, 0], [0, 1], [1, 1]],
        "bus_tau": [8, 0, 0, 8],
        "bus_z1_slots": [[16, 16, 0], [16, 16, 0], [16, 16, 0], [16, 16, 0]],
        "bus_z2_slots": [
            [16, 16, 1, 2],
            [16, 16, 1, 1],
            [16, 16, 2, 1],
            [16, 16, 0, 2],
        ],
    }
    res = ev4(inp_v04)
    assert res["python"]["dual_firewall_decision"] == "RejectInSpanShift"
    assert res["rust"]["dual_firewall_decision"] == "RejectInSpanShift"
    assert res["cli"]["dual_firewall_decision"] == "RejectInSpanShift"
    assert res["python"]["taylor_steer_margin_cert"] is True
    assert res["rust"]["taylor_steer_margin_cert"] is True
    assert res["python"]["multislot_decision"] == "PassPacket"
    assert res["cli"]["multislot_decision"] == "PassPacket"
    assert diff.classify_record(dict(res["python"]), res, rec_id="vec_76") == "AGREE"

    # CLI divergence is caught as CLI_PASSES_LEAN_REJECTS
    forged_cli = {
        "python": dict(res["python"]),
        "rust": dict(res["rust"]),
        "rust_fastpath": dict(res["rust_fastpath"]),
        "cli": dict(res["cli"], dual_firewall_decision="PassQuantized", dual_firewall_code=[4, 4]),
    }
    assert (
        diff.classify_record(dict(res["python"]), forged_cli, rec_id="vec_76")
        == "CLI_PASSES_LEAN_REJECTS:dual_firewall_decision"
    )

    # Multi-threaded `std::thread::scope` batch parity + per-row -2 overflow escalation
    q_s100 = [[100, 0], [0, 100], [0, 0], [0, 0]]
    eps_null_s100 = 10 * (100**4)
    rows_mt = [
        [3, 3, 1, 2],
        [16, 16, 1, 2],
        [3, 3, 3, 3],
        [8 * 10**18, 8 * 10**18, 8 * 10**18, 0],
    ]
    mv_mt = memoryview(array.array("q", [x for row in rows_mt for x in row]))
    out_1t, fp_1t = fast.fast_batch_dual_firewall_mt(
        q_s100,
        inp_v04["W"],
        inp_v04["W_span"],
        inp_v04["mu_span"],
        inp_v04["h"],
        inp_v04["g"],
        100,
        2,
        1,
        4,
        16,
        100,
        4,
        eps_null_s100,
        25,
        mv_mt,
        n_threads=1,
    )
    out_4t, fp_4t = fast.fast_batch_dual_firewall_mt(
        q_s100,
        inp_v04["W"],
        inp_v04["W_span"],
        inp_v04["mu_span"],
        inp_v04["h"],
        inp_v04["g"],
        100,
        2,
        1,
        4,
        16,
        100,
        4,
        eps_null_s100,
        25,
        mv_mt,
        n_threads=4,
    )
    assert out_1t == out_4t and fp_1t == 3 and fp_4t == 3

    # Verify standalone `platonic-verify` exit codes 0, 1, 2, 3
    w_ok = rcodec.encode_weights_pcrw(
        Q=q_s100,
        W=inp_v04["W"],
        W_span=inp_v04["W_span"],
        mu_span=inp_v04["mu_span"],
        h=inp_v04["h"],
        g=inp_v04["g"],
        s=100,
        s_mah=2,
        s_span=1,
        q=4,
        tau=16,
        eps_mah_sq=100,
        eps_iso_sq=4,
        eps_null_sq=eps_null_s100,
        eps_span_sq=25,
    )
    r_ok = rcodec.encode_receipt_pcr(w_ok, z2=[3, 3, 0, 0])
    assert rcodec.verify_receipt_cli(w_ok, r_ok)["exit_code"] == 0

    tampered = bytearray(r_ok)
    tampered[80] ^= 0x01
    assert rcodec.verify_receipt_cli(w_ok, bytes(tampered))["exit_code"] == 1

    r_forged = rcodec.encode_receipt_pcr_raw(
        mode=rcodec.PCR_MODE_SINGLE_SLOT,
        overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=rcodec.NO_HALTED_SLOT,
        d2=4,
        k=2,
        n_slots=1,
        weights_sha256=hashlib.sha256(w_ok).digest(),
        slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=[16, 16, 0, 0],
        claimed_codes=[4, 4],
    )
    assert rcodec.verify_receipt_cli(w_ok, r_forged)["exit_code"] == 2

    r_ovf = rcodec.encode_receipt_pcr_raw(
        mode=rcodec.PCR_MODE_SINGLE_SLOT,
        overall_decision=rcodec.SLOT_DECISION_PASS_QUANTIZED,
        halted_slot=rcodec.NO_HALTED_SLOT,
        d2=4,
        k=2,
        n_slots=1,
        weights_sha256=hashlib.sha256(w_ok).digest(),
        slot_decisions=[rcodec.SLOT_DECISION_PASS_QUANTIZED],
        z2_slots=[8 * 10**18, 8 * 10**18, 8 * 10**18, 0],
        claimed_codes=[0, 0],
    )
    assert rcodec.verify_receipt_cli(w_ok, r_ovf)["exit_code"] == 3

    pins = _load_pins_module()
    assert pins.check_bytecode_hygiene(REPO_ROOT) == []


def test_check_report_pins_cli_self_test() -> None:
    """Run tools/check_report_pins.py --self-test via subprocess with -I -B."""
    pins = _load_pins_module()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pins._write_synthetic_fixture(root)
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(PINS_TOOL_PATH), "--self-test", "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "[OK]" in proc.stdout


def test_live_report_and_readme_pins_when_present() -> None:
    """Enforce check_report_pins --self-test --check, 12-gate build order, and sober docs on live repo."""
    import re

    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(PINS_TOOL_PATH), "--self-test", "--check", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_report_pins failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "[OK]" in proc.stdout

    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    report_txt = (REPO_ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8")

    # Verify exact 12-gate cold-checkout sequence in order (build_fastcert before platonic-verify --self-test)
    expected_gates = [
        "scripts/build_fastcert.py",
        "cargo test --manifest-path runtime/platonic_fastcert_rs/Cargo.toml --offline",
        "runtime/build/platonic-verify --self-test",
        "bash scripts/run_lean_check.sh",
        "tools/v2_cert_to_lean.py --check",
        "tools/diff_check.py --self-test",
        "tools/mutate_python_ast.py --check",
        "tools/gen_paper_assets.py --self-test --check",
        "tools/check_paper_pins.py --self-test --check",
        "tools/check_report_pins.py --self-test --check",
        "tools/build_paper.py --self-test --build --check-arxiv",
        "pytest -v",
    ]
    prev_pos = -1
    for gate_tok in expected_gates:
        pos = readme_txt.find(gate_tok, prev_pos + 1)
        assert pos > prev_pos, f"Missing or out-of-order gate {gate_tok!r} in README.md"
        prev_pos = pos

    assert re.search(r"^#{1,4}\s+.*AI Assistance", readme_txt, re.MULTILINE | re.IGNORECASE), (
        "README.md must include AI Assistance disclosure"
    )

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_pins_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    forbidden_re = pin_shared.FORBIDDEN_CLAIM_RE
    leak_re = pin_shared.PRIVATE_LEAK_RE
    for label, txt in (("README.md", readme_txt), ("docs/REPORT.md", report_txt)):
        assert not forbidden_re.search(txt), f"Forbidden overclaim in {label}: {forbidden_re.findall(txt)}"
        assert not leak_re.search(txt), f"Leaked host/path in {label}: {leak_re.findall(txt)}"


def test_forbidden_claim_pattern_covers_formally_verified_in_any_case_and_spacing() -> None:
    """The phrase is refused in any letter case and with any spacing between its two words, one
    line break included, and with markup between them. A longer word that only ends the same
    way is not refused, and neither are two words on the two sides of a blank line."""
    pin_shared = _load_source_module(
        "_pin_hygiene_shared_claim_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    pattern = pin_shared.FORBIDDEN_CLAIM_RE
    for refused in (
        "formally verified",
        "Formally Verified",
        "FORMALLY   VERIFIED",
        "formally\tverified",
        "formally\nverified",
        "formally-verified",
        "formally~verified",
        "formally\\ verified",
        "formallyverified",
        "not formally verified",
        "end-to-end formally verified",
        "end-to-end verified",
    ):
        assert pattern.search(refused), refused
    for allowed in ("informally verified", "formally stated and verified", "verified formally", "formal verification"):
        assert not pattern.search(allowed), allowed

    spanning = pin_shared.forbidden_claims_spanning_lines
    assert spanning("one\nthe runtime is formally\nverified here\n") == [(2, "formally\nverified")]
    assert spanning("one\nformally verified\n") == []  # inside one line: the per-line scan reports it
    assert spanning("READY TO\nFREEZE\n") == [(1, "READY TO\nFREEZE")]

    # What the gates report: a phrase inside one line, or one that runs over one line break.
    found = pin_shared.forbidden_claim_found
    for refused in (
        # markup that leaves the two words next to each other in the rendered document
        "formally \\emph{verified}",
        "\\emph{formally} verified",
        "\\textbf{formally}\n\\textbf{verified}",
        "formally\\quad verified",
        "formally{} verified",
        "formally%\nverified",
        "formally % a note\n  verified",
        "formally **verified**",
        "**formally** verified",
        "formally *verified*",
        "_formally_ verified",
        "formally `verified`",
        "formally <b>verified</b>",
        "<em>formally</em> verified",
        # every line break that `str.splitlines` knows, not only "\n"
        "formally\r\nverified",
        "formally\rverified",
        "formally\x0cverified",
        "end-to-end\nverified",
    ):
        assert found(refused), refused
    for allowed in (
        "informally verified",
        "formally stated and verified",
        # a blank line is a paragraph break: its two sides are not one phrase
        "ends formally\n\nVerified by hand",
        "ends formally \n \n verified by hand",
        "ends formally\r\n\r\nverified by hand",
        "end-to-end\n\nverified",
        "READY TO\n\nFREEZE",
        # other text between the two words, or a TeX row break
        "formally % verified",
        "formally \\cite{key} verified",
        "stated formally \\\\ verified by test",
    ):
        assert not found(allowed), allowed
        assert spanning(allowed) == [], allowed
    # A match that cannot start across a blank line does not hide the phrase that follows it.
    assert spanning("end-to-end\n\nformally\nverified\n") == [(3, "formally\nverified")]
    assert spanning("a\r\nb formally\r\nverified\r\n") == [(2, "formally\r\nverified")]
    # Lines are counted as the per-line scan counts them, whatever character ends a line.
    assert spanning("a\rb\x0cc formally\rverified\r") == [(3, "formally\rverified")]
    assert pin_shared.forbidden_claim_probe_failures() == []

    pins = _load_pins_module()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pins._write_synthetic_fixture(root)
        assert pins.check_repo(root) == []
        for rel in ("README.md", "docs/REPORT.md"):
            doc = root / rel
            clean = doc.read_text(encoding="utf-8")
            for addition in (
                "\nThe runtime is Formally   Verified.\n",
                "\nThe runtime is formally\nverified.\n",
                "\nThe runtime is **formally** verified.\n",
                "\nThe runtime is formally\n<em>verified</em>.\n",
            ):
                doc.write_text(clean + addition, encoding="utf-8")
                errs = pins.check_repo(root)
                assert [e for e in errs if e.startswith(f"ERR_FORBIDDEN_CLAIM: {rel}:")], (rel, addition, errs)
            for addition in (
                "\nChecked informally; verified by hand.\n",
                "\nThe bound is stated formally\n\nVerified by hand on one example.\n",
            ):
                doc.write_text(clean + addition, encoding="utf-8")
                assert pins.check_repo(root) == [], addition
            doc.write_text(clean, encoding="utf-8")


def _synthetic_tier_doc_from_merged_prov(
    merged_prov: dict[str, Any], tier_lbl: str
) -> dict[str, Any]:
    """Build a synthetic tier JSON document whose ``provenance`` matches ``merged_prov``."""
    merged_prov.setdefault(f"{tier_lbl}_hardware", {"os_arch": "linux-x86_64"})
    tp: dict[str, Any] = {
        "tier": tier_lbl,
        "is_dry_run": False,
        "hardware": dict(merged_prov[f"{tier_lbl}_hardware"]),
        "git_commit": merged_prov.get(f"{tier_lbl}_git_commit"),
        "script_sha256": merged_prov.get(f"{tier_lbl}_script_sha256"),
    }
    if merged_prov.get(f"{tier_lbl}_provenance_legacy") is True:
        tp["provenance_legacy"] = True
        if tp["git_commit"] is None:
            tp["git_dirty"] = None
    elif f"{tier_lbl}_git_dirty" in merged_prov:
        tp["git_dirty"] = merged_prov[f"{tier_lbl}_git_dirty"]

    for sfx in (
        "provenance_mixed_reuse",
        "fresh_checkpoints_computed",
        "summary_recomputed_git_commit",
        "summary_recomputed_script_sha256",
        "summary_recomputed_git_dirty",
        "reused_checkpoints_summary",
        "reused_checkpoints",
        "cache_legacy",
        "cache_mixed_reuse",
        "extraction_git_dirty",
        "reused_shards_summary",
        "reused_shards",
    ):
        mk = f"{tier_lbl}_{sfx}"
        if mk in merged_prov:
            tp[sfx] = merged_prov[mk]
    return {"tier": tier_lbl, "provenance": tp}


def test_merged_tier_local_and_frontier_script_sha_mismatch_rejected(tmp_path: Path) -> None:
    """Regression: `verify_v2_provenance` enforces git show <commit>:<script> on local_ and frontier_ tiers."""
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_merged_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    mini = tmp_path / "mini_repo"
    (mini / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
    (mini / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(mini), "init", "-q"], env=git_env, check=True)
    exp_file = mini / "experiments" / "v2" / "exp_sample.py"

    exp_file.write_text("x = 1\n", encoding="utf-8")
    s1 = hashlib.sha256(exp_file.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "experiments/v2/exp_sample.py"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c1"], env=git_env, check=True)
    c1 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    exp_file.write_text("x = 2\n", encoding="utf-8")
    s2 = hashlib.sha256(exp_file.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "experiments/v2/exp_sample.py"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c2"], env=git_env, check=True)
    c2 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    def _write_merged(loc_sha: str, frt_sha: str) -> None:
        tiers_d = mini / "results" / "v2" / "tiers"
        tiers_d.mkdir(parents=True, exist_ok=True)
        loc_in = tiers_d / "sample_local.json"
        frt_in = tiers_d / "sample_frontier.json"
        prov: dict[str, Any] = {
            "is_dry_run": False,
            "tier": "merged",
            "script_path": "experiments/v2/exp_sample.py",
            "git_commit": c2,
            "git_dirty": False,
            "script_sha256": s2,
            "local_input_path": "results/v2/tiers/sample_local.json",
            "frontier_input_path": "results/v2/tiers/sample_frontier.json",
            "local_git_commit": c1,
            "local_git_dirty": False,
            "local_script_sha256": loc_sha,
            "local_hardware": {"os_arch": "linux-x86_64"},
            "frontier_git_commit": c2,
            "frontier_git_dirty": False,
            "frontier_script_sha256": frt_sha,
            "frontier_hardware": {"os_arch": "linux-x86_64"},
            "dataset_hashes": {"d": "a" * 64},
        }
        loc_b = (json.dumps(_synthetic_tier_doc_from_merged_prov(prov, "local"), indent=2) + "\n").encode("utf-8")
        frt_b = (json.dumps(_synthetic_tier_doc_from_merged_prov(prov, "frontier"), indent=2) + "\n").encode("utf-8")
        loc_in.write_bytes(loc_b)
        frt_in.write_bytes(frt_b)
        prov["local_input_bytes"] = len(loc_b)
        prov["local_input_sha256"] = hashlib.sha256(loc_b).hexdigest()
        prov["frontier_input_bytes"] = len(frt_b)
        prov["frontier_input_sha256"] = hashlib.sha256(frt_b).hexdigest()
        jf = mini / "results" / "v2" / "sample.json"
        payload = {"tier": "merged", "provenance": prov}
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        jf.write_bytes(raw)
        (mini / "results" / "v2" / "provenance" / "manifest.json").write_text(
            json.dumps(
                {
                    "tier": "merged",
                    "git_commit": prov["git_commit"],
                    "local_git_commit": prov["local_git_commit"],
                    "frontier_git_commit": prov["frontier_git_commit"],
                    "artifacts": {
                        "results/v2/sample.json": {
                            "bytes": len(raw),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        },
                        "results/v2/tiers/sample_local.json": {
                            "bytes": len(loc_b),
                            "sha256": hashlib.sha256(loc_b).hexdigest(),
                        },
                        "results/v2/tiers/sample_frontier.json": {
                            "bytes": len(frt_b),
                            "sha256": hashlib.sha256(frt_b).hexdigest(),
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    _write_merged(s1, s2)
    assert pin_shared.verify_v2_provenance(mini) == []

    _write_merged(s2, s2)  # c1 had s1, not s2
    errs_loc = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH" in e for e in errs_loc), errs_loc

    _write_merged(s1, s1)  # c2 had s2, not s1
    errs_frt = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH" in e for e in errs_frt), errs_frt


def test_verify_v2_provenance_rejects_fabricated_unmeasured_fields_and_accepts_legacy_markers(
    tmp_path: Path,
) -> None:
    """Commits predating git_dirty / rosetta_translated cannot fabricate False values."""
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_capability_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    mini = tmp_path / "cap_repo"
    (mini / "python" / "platonic").mkdir(parents=True, exist_ok=True)
    (mini / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
    (mini / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(mini), "init", "-q"], env=git_env, check=True)

    sp_mod = mini / "python" / "platonic" / "stats_and_provenance.py"
    exp_file = mini / "experiments" / "v2" / "exp_sample.py"

    # Commit c1: the provenance module records neither git_dirty nor rosetta_translated
    sp_mod.write_text("def build_provenance_block():\n    return {'git_commit': 'legacy'}\n", encoding="utf-8")
    exp_file.write_text("x = 10\n", encoding="utf-8")
    s1 = hashlib.sha256(exp_file.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "."], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c1_legacy"], env=git_env, check=True)
    c1 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    # Commit c2: measures both git_dirty and rosetta_translated
    sp_mod.write_text(
        "def build_provenance_block():\n    return {'git_dirty': False, 'rosetta_translated': False}\n",
        encoding="utf-8",
    )
    exp_file.write_text("x = 20\n", encoding="utf-8")
    s2 = hashlib.sha256(exp_file.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "."], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c2_modern"], env=git_env, check=True)
    c2 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    tiers_d = mini / "results" / "v2" / "tiers"
    tiers_d.mkdir(parents=True, exist_ok=True)

    def _write_artifact(payload: dict[str, Any]) -> None:
        prov_d = dict(payload["provenance"])
        loc_in_b = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov_d, "local"), indent=2) + "\n"
        ).encode("utf-8")
        frt_in_b = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov_d, "frontier"), indent=2) + "\n"
        ).encode("utf-8")
        (tiers_d / "sample_local.json").write_bytes(loc_in_b)
        (tiers_d / "sample_frontier.json").write_bytes(frt_in_b)
        prov_d["local_input_bytes"] = len(loc_in_b)
        prov_d["local_input_sha256"] = hashlib.sha256(loc_in_b).hexdigest()
        prov_d["frontier_input_bytes"] = len(frt_in_b)
        prov_d["frontier_input_sha256"] = hashlib.sha256(frt_in_b).hexdigest()
        payload = {"tier": "merged", **payload, "provenance": prov_d}
        jf = mini / "results" / "v2" / "sample.json"
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        jf.write_bytes(raw)
        (mini / "results" / "v2" / "provenance" / "manifest.json").write_text(
            json.dumps(
                {
                    "tier": "merged",
                    "git_commit": prov_d.get("git_commit"),
                    "local_git_commit": prov_d.get("local_git_commit")
                    or prov_d.get("local_summary_recomputed_git_commit"),
                    "frontier_git_commit": prov_d.get("frontier_git_commit")
                    or prov_d.get("frontier_summary_recomputed_git_commit"),
                    "artifacts": {
                        "results/v2/sample.json": {
                            "bytes": len(raw),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        },
                        "results/v2/tiers/sample_local.json": {
                            "bytes": len(loc_in_b),
                            "sha256": hashlib.sha256(loc_in_b).hexdigest(),
                        },
                        "results/v2/tiers/sample_frontier.json": {
                            "bytes": len(frt_in_b),
                            "sha256": hashlib.sha256(frt_in_b).hexdigest(),
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    base_prov = {
        "is_dry_run": False,
        "tier": "merged",
        "script_path": "experiments/v2/exp_sample.py",
        "git_commit": c2,
        "git_dirty": False,
        "script_sha256": s2,
        "local_input_path": "results/v2/tiers/sample_local.json",
        "frontier_input_path": "results/v2/tiers/sample_frontier.json",
        "local_git_commit": c2,
        "local_git_dirty": False,
        "local_script_sha256": s2,
        "local_hardware": {"os_arch": "linux-x86_64", "rosetta_translated": False},
        "frontier_git_commit": c1,
        "frontier_script_sha256": s1,
        "dataset_hashes": {"d": "a" * 64},
    }

    # 1. Fabricated frontier_git_dirty: False on c1 -> ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED
    _write_artifact(
        {
            "provenance": {
                **base_prov,
                "frontier_git_dirty": False,
                "frontier_hardware": {"os_arch": "linux-x86_64"},
            }
        }
    )
    errs_dirty = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED" in e for e in errs_dirty), errs_dirty

    # 2. Fabricated frontier_hardware.rosetta_translated: False on c1 -> ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED
    _write_artifact(
        {
            "provenance": {
                **base_prov,
                "frontier_provenance_legacy": True,
                "frontier_git_dirty": None,
                "frontier_hardware": {"os_arch": "linux-x86_64", "rosetta_translated": False},
            }
        }
    )
    errs_ros = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_PROVENANCE_UNMEASURED_FIELD_FABRICATED" in e for e in errs_ros), errs_ros

    # 3. Honest frontier_provenance_legacy: True + frontier_git_dirty: None + verbatim hardware -> PASS
    _write_artifact(
        {
            "provenance": {
                **base_prov,
                "frontier_provenance_legacy": True,
                "frontier_git_dirty": None,
                "frontier_hardware": {"os_arch": "linux-x86_64"},
            }
        }
    )
    assert pin_shared.verify_v2_provenance(mini) == []

    # 4. Honest legacy local checkpoint provenance (null commit/sha/dirty + ISO-8601 mtime_utc) -> PASS
    _write_artifact(
        {
            "provenance": {
                **base_prov,
                "local_provenance_legacy": True,
                "local_git_commit": None,
                "local_script_sha256": None,
                "local_git_dirty": None,
                "local_reused_checkpoints": [
                    {"entry": "lat__seed0.json", "mtime_utc": "2026-11-18T08:44:00Z"}
                ],
                "frontier_provenance_legacy": True,
                "frontier_git_dirty": None,
                "frontier_hardware": {"os_arch": "linux-x86_64"},
            }
        }
    )
    assert pin_shared.verify_v2_provenance(mini) == []

    # 5. A part file written in a tree without its own `.git` has the field `git_dirty`, with the value
    # null. It is not marked as older than the field, and it is refused.
    from platonic.stats_and_provenance import build_merged_tier_provenance_extra

    frontier_part = {"git_commit": c1, "script_sha256": s1, "hardware": {"os_arch": "linux-x86_64"}}
    for dirty in (None, False):
        local_part = {
            "git_commit": "unknown" if dirty is None else c2,
            "git_dirty": dirty,
            "script_sha256": s2,
            "hardware": {"os_arch": "linux-x86_64", "rosetta_translated": False},
        }
        merged = build_merged_tier_provenance_extra(local_part, frontier_part, repo_root=mini)
        assert "local_provenance_legacy" not in merged and merged["local_git_dirty"] is dirty
        assert merged["frontier_provenance_legacy"] is True and merged["frontier_git_dirty"] is None
        _write_artifact({"provenance": {**base_prov, **merged}})
        errs = pin_shared.verify_v2_provenance(mini)
        if dirty is None:
            assert [e.split(":")[0] for e in errs] == ["ERR_DIRTY_PROVENANCE_TREE", "ERR_INVALID_PROVENANCE_COMMIT"], errs
        else:
            assert errs == []


def test_verify_v2_provenance_shallow_clone_and_ci_method_gates(tmp_path: Path) -> None:
    """Shallow clone emits ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT; forbidden CIs fail."""
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_shallow_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    origin = tmp_path / "origin_repo"
    (origin / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(origin), "init", "-q"], env=git_env, check=True)
    exp_f = origin / "experiments" / "v2" / "exp_sample.py"

    exp_f.write_text("v = 1\n", encoding="utf-8")
    s1 = hashlib.sha256(exp_f.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(origin), "add", "experiments/v2/exp_sample.py"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(origin), "commit", "-q", "-m", "c1"], env=git_env, check=True)
    c1 = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    exp_f.write_text("v = 2\n", encoding="utf-8")
    s2 = hashlib.sha256(exp_f.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(origin), "add", "experiments/v2/exp_sample.py"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(origin), "commit", "-q", "-m", "c2"], env=git_env, check=True)
    c2 = subprocess.check_output(["git", "-C", str(origin), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    shallow_clone = tmp_path / "shallow_clone"
    full_clone = tmp_path / "full_clone"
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

    def _stage_sample(target_repo: Path, extra_metric: dict[str, Any] | None = None) -> None:
        (target_repo / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
        tiers_t = target_repo / "results" / "v2" / "tiers"
        tiers_t.mkdir(parents=True, exist_ok=True)
        prov_s: dict[str, Any] = {
            "is_dry_run": False,
            "tier": "merged",
            "script_path": "experiments/v2/exp_sample.py",
            "git_commit": c2,
            "git_dirty": False,
            "script_sha256": s2,
            "local_input_path": "results/v2/tiers/sample_local.json",
            "frontier_input_path": "results/v2/tiers/sample_frontier.json",
            "local_git_commit": c1,
            "local_git_dirty": False,
            "local_script_sha256": s1,
            "local_hardware": {"os_arch": "linux-x86_64"},
            "frontier_git_commit": c2,
            "frontier_git_dirty": False,
            "frontier_script_sha256": s2,
            "frontier_hardware": {"os_arch": "linux-x86_64"},
            "dataset_hashes": {"d": "b" * 64},
        }
        loc_tb = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov_s, "local"), indent=2) + "\n"
        ).encode("utf-8")
        frt_tb = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov_s, "frontier"), indent=2) + "\n"
        ).encode("utf-8")
        (tiers_t / "sample_local.json").write_bytes(loc_tb)
        (tiers_t / "sample_frontier.json").write_bytes(frt_tb)
        prov_s["local_input_bytes"] = len(loc_tb)
        prov_s["local_input_sha256"] = hashlib.sha256(loc_tb).hexdigest()
        prov_s["frontier_input_bytes"] = len(frt_tb)
        prov_s["frontier_input_sha256"] = hashlib.sha256(frt_tb).hexdigest()
        payload: dict[str, Any] = {
            "tier": "merged",
            "provenance": prov_s,
            "metric": extra_metric
            or {
                "mean": 0.5,
                "n_seeds": 3,
                "df": 2,
                "ci_low": 0.2,
                "ci_high": 0.8,
                "ci_method": "student_t",
            },
        }
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        (target_repo / "results" / "v2" / "sample.json").write_bytes(raw)
        (target_repo / "results" / "v2" / "provenance" / "manifest.json").write_text(
            json.dumps(
                {
                    "tier": "merged",
                    "git_commit": prov_s["git_commit"],
                    "local_git_commit": prov_s["local_git_commit"],
                    "frontier_git_commit": prov_s["frontier_git_commit"],
                    "artifacts": {
                        "results/v2/sample.json": {
                            "bytes": len(raw),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        },
                        "results/v2/tiers/sample_local.json": {
                            "bytes": len(loc_tb),
                            "sha256": hashlib.sha256(loc_tb).hexdigest(),
                        },
                        "results/v2/tiers/sample_frontier.json": {
                            "bytes": len(frt_tb),
                            "sha256": hashlib.sha256(frt_tb).hexdigest(),
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

    _stage_sample(shallow_clone)
    _stage_sample(full_clone)

    shallow_errs = pin_shared.verify_v2_provenance(shallow_clone)
    assert any("ERR_PROVENANCE_SHALLOW_OR_MISSING_COMMIT" in e for e in shallow_errs), shallow_errs
    assert not any("ERR_PROVENANCE_COMMIT_SCRIPT_MISMATCH" in e for e in shallow_errs), shallow_errs
    assert pin_shared.verify_v2_provenance(full_clone) == []

    # Forbidden CI methods and n=1 student_t rejected on full_clone
    _stage_sample(full_clone, {"ci_method": "pooled_clopper_pearson", "ci_low": 0.1, "ci_high": 0.2})
    assert any("ERR_FORBIDDEN_CI_METHOD" in e for e in pin_shared.verify_v2_provenance(full_clone))

    _stage_sample(full_clone, {"ci_method": "bootstrap", "n_boot": 1000, "ci_low": 0.1, "ci_high": 0.2})
    assert any("ERR_FORBIDDEN_CI_METHOD" in e for e in pin_shared.verify_v2_provenance(full_clone))

    _stage_sample(full_clone, {"ci_method": "student_t", "n_seeds": 1, "df": 0, "ci_low": 0.5, "ci_high": 0.5})
    assert any("ERR_SINGLE_SEED_STUDENT_T" in e for e in pin_shared.verify_v2_provenance(full_clone))

    _stage_sample(full_clone, {"ci_method": "undefined_single_seed", "n": 1, "df": 0, "ci_low": None, "ci_high": None})
    assert pin_shared.verify_v2_provenance(full_clone) == []


def test_gates_zero_denom_zero_width_merge_inputs_tainted_reuse_and_legacy_cap(
    tmp_path: Path,
) -> None:
    """Gate enforcement across verify_v2_provenance & _scan_payload_ci_hygiene."""
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_gates_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    mini = tmp_path / "gates_repo"
    (mini / "python" / "platonic").mkdir(parents=True, exist_ok=True)
    (mini / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
    (mini / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
    (mini / "results" / "v2" / "tiers").mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(mini), "init", "-q"], env=git_env, check=True)
    sp_mod = mini / "python" / "platonic" / "stats_and_provenance.py"
    exp_f = mini / "experiments" / "v2" / "exp_sample.py"

    # c1: legacy (no git_dirty)
    sp_mod.write_text("def f():\n    return {'git_commit': 'x'}\n", encoding="utf-8")
    exp_f.write_text("x = 1\n", encoding="utf-8")
    s1 = hashlib.sha256(exp_f.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "."], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c1"], env=git_env, check=True)
    c1 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    # c2: modern (measures git_dirty and rosetta_translated)
    sp_mod.write_text(
        "def f():\n    return {'git_dirty': False, 'rosetta_translated': False}\n",
        encoding="utf-8",
    )
    exp_f.write_text("x = 2\n", encoding="utf-8")
    s2 = hashlib.sha256(exp_f.read_bytes()).hexdigest()
    subprocess.run(["git", "-C", str(mini), "add", "."], env=git_env, check=True)
    subprocess.run(["git", "-C", str(mini), "commit", "-q", "-m", "c2"], env=git_env, check=True)
    c2 = subprocess.check_output(["git", "-C", str(mini), "rev-parse", "HEAD"], env=git_env, text=True).strip()

    loc_path = mini / "results" / "v2" / "tiers" / "sample_local.json"
    frt_path = mini / "results" / "v2" / "tiers" / "sample_frontier.json"

    def _stage(
        prov_overrides: dict[str, Any] | None = None,
        metric: dict[str, Any] | None = None,
        *,
        include_tiers_in_manifest: bool = True,
    ) -> None:
        prov: dict[str, Any] = {
            "is_dry_run": False,
            "tier": "merged",
            "script_path": "experiments/v2/exp_sample.py",
            "git_commit": c2,
            "git_dirty": False,
            "script_sha256": s2,
            "local_input_path": "results/v2/tiers/sample_local.json",
            "frontier_input_path": "results/v2/tiers/sample_frontier.json",
            "local_git_commit": c2,
            "local_git_dirty": False,
            "local_script_sha256": s2,
            "local_hardware": {"os_arch": "linux-x86_64", "rosetta_translated": False},
            "frontier_provenance_legacy": True,
            "frontier_git_commit": c1,
            "frontier_git_dirty": None,
            "frontier_script_sha256": s1,
            "frontier_hardware": {"os_arch": "linux-x86_64"},
            "dataset_hashes": {"d": "a" * 64},
        }
        if prov_overrides:
            prov.update(prov_overrides)
        loc_bytes = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov, "local"), indent=2) + "\n"
        ).encode("utf-8")
        frt_bytes = (
            json.dumps(_synthetic_tier_doc_from_merged_prov(prov, "frontier"), indent=2) + "\n"
        ).encode("utf-8")
        loc_path.write_bytes(loc_bytes)
        frt_path.write_bytes(frt_bytes)
        prov["local_input_bytes"] = len(loc_bytes)
        prov["local_input_sha256"] = hashlib.sha256(loc_bytes).hexdigest()
        prov["frontier_input_bytes"] = len(frt_bytes)
        prov["frontier_input_sha256"] = hashlib.sha256(frt_bytes).hexdigest()
        payload = {
            "provenance": prov,
            "tier": "merged",
            "metric": metric
            if metric is not None
            else {
                "k": 0,
                "n": 2500,
                "n_seeds": 5,
                "n_seeds_defined": 5,
                "rate": 0.0,
                "mean": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.00735,
                "ci_method": "conservative_t_clopper_pearson",
            },
        }
        raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        (mini / "results" / "v2" / "sample.json").write_bytes(raw)
        arts = {
            "results/v2/sample.json": {
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        }
        if include_tiers_in_manifest:
            arts["results/v2/tiers/sample_local.json"] = {
                "bytes": len(loc_bytes),
                "sha256": hashlib.sha256(loc_bytes).hexdigest(),
            }
            arts["results/v2/tiers/sample_frontier.json"] = {
                "bytes": len(frt_bytes),
                "sha256": hashlib.sha256(frt_bytes).hexdigest(),
            }
        (mini / "results" / "v2" / "provenance" / "manifest.json").write_text(
            json.dumps(
                {
                    "tier": "merged",
                    "git_commit": prov.get("git_commit"),
                    "local_git_commit": prov.get("local_git_commit")
                    or prov.get("local_summary_recomputed_git_commit"),
                    "frontier_git_commit": prov.get("frontier_git_commit")
                    or prov.get("frontier_summary_recomputed_git_commit"),
                    "artifacts": arts,
                }
            ),
            encoding="utf-8",
        )

    # Clean baseline passes
    _stage()
    assert pin_shared.verify_v2_provenance(mini) == []

    # n == 0 with numeric rate rejected; null rate + null bounds passes
    _stage(
        metric={
            "k": 0,
            "n": 0,
            "n_seeds": 5,
            "rate": 0.0,
            "mean": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_method": "student_t",
        }
    )
    errs_f1 = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_DEFINED_RATE_ON_ZERO_DENOM" in e for e in errs_f1), errs_f1

    _stage(
        metric={
            "k": 0,
            "n": 0,
            "n_seeds": 5,
            "n_seeds_defined": 0,
            "rate": None,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "ci_method": "undefined_zero_denom",
        }
    )
    assert pin_shared.verify_v2_provenance(mini) == []

    # Zero-width rate interval (n > 0 and ci_low == ci_high) rejected
    _stage(
        metric={
            "k": 0,
            "n": 2500,
            "n_seeds": 5,
            "rate": 0.0,
            "mean": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_method": "student_t",
        }
    )
    errs_f2 = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_ZERO_WIDTH_RATE_CI" in e for e in errs_f2), errs_f2

    # 1-byte mutation to results/v2/tiers/sample_local.json fails ERR_MERGE_INPUT_DIGEST_MISMATCH
    _stage()
    loc_path.write_bytes(b'{"tier": "local", "v": 9}\n')
    errs_f3_mut = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_MERGE_INPUT_DIGEST_MISMATCH" in e for e in errs_f3_mut), errs_f3_mut

    # Omitting tier input from manifest.json fails ERR_INVALID_MANIFEST
    _stage(include_tiers_in_manifest=False)
    errs_f3_man = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_INVALID_MANIFEST" in e for e in errs_f3_man), errs_f3_man

    # Exact reproducer (local_git_commit=c2, local_git_dirty=False, no legacy/mixed marker,
    # 63 legacy entries in local_reused_checkpoints) fails ERR_TAINTED_CHECKPOINT_REUSE_UNMARKED!
    legacy_63 = [
        {
            "entry": f"ckpt_{i}.json",
            "legacy_untracked_provenance": True,
            "mtime_utc": "2026-11-18T08:44:00Z",
        }
        for i in range(63)
    ]
    _stage(
        prov_overrides={
            "local_git_commit": c2,
            "local_script_sha256": s2,
            "local_git_dirty": False,
            "local_reused_checkpoints": legacy_63,
        }
    )
    errs_f4_ckpt = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_TAINTED_CHECKPOINT_REUSE_UNMARKED" in e for e in errs_f4_ckpt), errs_f4_ckpt

    # Honest local_provenance_mixed_reuse=True with null commit/sha/dirty + summary_recomputed_* passes!
    _stage(
        prov_overrides={
            "local_provenance_mixed_reuse": True,
            "local_fresh_checkpoints_computed": 1,
            "local_git_commit": None,
            "local_script_sha256": None,
            "local_git_dirty": None,
            "local_summary_recomputed_git_commit": c2,
            "local_summary_recomputed_script_sha256": s2,
            "local_summary_recomputed_git_dirty": False,
            "local_reused_checkpoints": legacy_63,
        }
    )
    assert pin_shared.verify_v2_provenance(mini) == []

    # On reused_shards: tainted shard with extraction_git_dirty=False or missing marker fails
    _stage(
        prov_overrides={
            "local_cache_legacy": False,
            "local_extraction_git_dirty": False,
            "local_reused_shards": [
                {
                    "entry": "shard.npz",
                    "legacy_untracked_provenance": False,
                    "same_script_sha256": False,
                    "git_dirty": False,
                    "mtime_utc": "2026-11-18T08:44:00Z",
                }
            ],
        }
    )
    errs_f4_sh = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_TAINTED_SHARD_REUSE_UNMARKED" in e for e in errs_f4_sh), errs_f4_sh

    # Setting local_provenance_legacy=True + local_git_dirty=None on commit c2
    # (which DOES measure git_dirty) fails ERR_UNJUSTIFIED_LEGACY_MARKER!
    _stage(
        prov_overrides={
            "local_provenance_legacy": True,
            "local_git_commit": c2,
            "local_script_sha256": s2,
            "local_git_dirty": None,
        }
    )
    errs_f5 = pin_shared.verify_v2_provenance(mini)
    assert any("ERR_UNJUSTIFIED_LEGACY_MARKER" in e for e in errs_f5), errs_f5


def _assert_json_trees_match_with_float_tol(
    actual: Any,
    expected: Any,
    *,
    path: str = "$",
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> None:
    """Recursively compare JSON trees leaf-by-leaf with strict runtime types and float tolerance."""
    if type(actual) is not type(expected):
        raise AssertionError(
            f"Type mismatch at {path}: actual {type(actual).__name__} ({actual!r}) "
            f"!= expected {type(expected).__name__} ({expected!r})"
        )
    if isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            missing = sorted(set(expected.keys()) - set(actual.keys()))
            extra = sorted(set(actual.keys()) - set(expected.keys()))
            raise AssertionError(
                f"Dict keys mismatch at {path}: missing={missing}, extra={extra}"
            )
        for k in sorted(actual.keys()):
            _assert_json_trees_match_with_float_tol(
                actual[k],
                expected[k],
                path=f"{path}.{k}",
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
        return
    if isinstance(actual, list):
        if len(actual) != len(expected):
            raise AssertionError(
                f"List length mismatch at {path}: actual {len(actual)} != expected {len(expected)}"
            )
        for idx, (a_item, e_item) in enumerate(zip(actual, expected)):
            _assert_json_trees_match_with_float_tol(
                a_item,
                e_item,
                path=f"{path}[{idx}]",
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
        return
    if isinstance(actual, float):
        assert isinstance(expected, float)
        if not (
            math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
        ):
            abs_diff = (
                abs(actual - expected)
                if (math.isfinite(actual) and math.isfinite(expected))
                else float("nan")
            )
            raise AssertionError(
                f"Float mismatch at {path}: actual={actual!r} != expected={expected!r} "
                f"(diff={abs_diff:.3e}, rel_tol={rel_tol}, abs_tol={abs_tol})"
            )
        return
    if actual != expected:
        raise AssertionError(
            f"Value mismatch at {path}: actual={actual!r} != expected={expected!r}"
        )


def test_committed_tier_inputs_reproduce_merged_results(tmp_path: Path) -> None:
    """Running merge_exp{1..4}_tiers on committed results/v2/tiers/*_{local,frontier}.json
    reproduces all 5 committed merged artifacts within cross-OS float tolerance (rel_tol=1e-9, abs_tol=1e-12),
    while rejecting a +1e-6 interval-bound perturbation and any cross-type coercion.
    """
    import importlib.util
    import json

    if importlib.util.find_spec("numpy") is None:
        pytest.skip("numpy (--group experiments) required to import exp1..exp4 merge entrypoints")

    v2_src = REPO_ROOT / "results" / "v2"
    tiers_src = v2_src / "tiers"

    for p_entry in (str(REPO_ROOT), str(REPO_ROOT / "python")):
        if p_entry not in sys.path:
            sys.path.insert(0, p_entry)

    from experiments.v2.exp1_alignment_and_controls import merge_exp1_tiers
    from experiments.v2.exp2_conformal_transport_and_drift import merge_exp2_tiers
    from experiments.v2.exp3_adaptive_stego_and_hybrid_bus import merge_exp3_tiers
    from experiments.v2.exp4_peft_lora_rollouts_and_moe import merge_exp4_tiers

    repro_dir = tmp_path / "reproduced_merged"
    repro_dir.mkdir(parents=True, exist_ok=True)

    merge_exp1_tiers(
        tiers_src / "alignment_and_controls_local.json",
        tiers_src / "alignment_and_controls_frontier.json",
        repro_dir / "alignment_and_controls.json",
        allow_dirty=True,
    )
    merge_exp2_tiers(
        tiers_src / "conformal_transport_and_drift_local.json",
        tiers_src / "conformal_transport_and_drift_frontier.json",
        tiers_src / "v2_bridge_fixture_local.json",
        tiers_src / "v2_bridge_fixture_frontier.json",
        repro_dir / "conformal_transport_and_drift.json",
        repro_dir / "v2_bridge_fixture.json",
        allow_dirty=True,
    )
    merge_exp3_tiers(
        tiers_src / "adaptive_stego_and_hybrid_bus_local.json",
        tiers_src / "adaptive_stego_and_hybrid_bus_frontier.json",
        repro_dir / "adaptive_stego_and_hybrid_bus.json",
        allow_dirty=True,
    )
    merge_exp4_tiers(
        tiers_src / "peft_lora_rollouts_and_moe_local.json",
        tiers_src / "peft_lora_rollouts_and_moe_frontier.json",
        repro_dir / "peft_lora_rollouts_and_moe.json",
        allow_dirty=True,
    )

    host_prov_keys = ("git_commit", "git_dirty", "hardware", "python_version")

    def _strip_merge_host_prov(payload: dict[str, Any]) -> dict[str, Any]:
        out = dict(payload)
        prov = dict(out["provenance"])
        for hk in host_prov_keys:
            prov.pop(hk, None)
        out["provenance"] = prov
        return out

    merged_filenames = (
        "alignment_and_controls.json",
        "conformal_transport_and_drift.json",
        "v2_bridge_fixture.json",
        "adaptive_stego_and_hybrid_bus.json",
        "peft_lora_rollouts_and_moe.json",
    )
    exp2_repro_obj: dict[str, Any] | None = None
    exp2_comm_obj: dict[str, Any] | None = None
    for fname in merged_filenames:
        repro_obj = _strip_merge_host_prov(
            json.loads((repro_dir / fname).read_text(encoding="utf-8"))
        )
        comm_obj = _strip_merge_host_prov(
            json.loads((v2_src / fname).read_text(encoding="utf-8"))
        )
        _assert_json_trees_match_with_float_tol(
            repro_obj, comm_obj, path=f"$[{fname}]", rel_tol=1e-9, abs_tol=1e-12
        )
        if fname == "conformal_transport_and_drift.json":
            exp2_repro_obj = repro_obj
            exp2_comm_obj = comm_obj

    assert exp2_repro_obj is not None and exp2_comm_obj is not None

    # Negative control: perturbing one ci_high bound by +1e-6 MUST fail
    perturbed_exp2 = copy.deepcopy(exp2_repro_obj)
    target_ci_cell = perturbed_exp2["transport_ablations"][0]["summary_5seed"][
        "outlier_gated_mahalanobis"
    ]["4"]["true_safe_recall"]
    assert isinstance(target_ci_cell["ci_high"], float)
    target_ci_cell["ci_high"] = target_ci_cell["ci_high"] + 1e-6
    with pytest.raises(AssertionError, match=r"Float mismatch.*ci_high"):
        _assert_json_trees_match_with_float_tol(
            perturbed_exp2, exp2_comm_obj, path="$[conformal_transport_and_drift.json]"
        )

    # Strict type-coercion and non-finite float negative controls
    with pytest.raises(AssertionError, match="Type mismatch"):
        _assert_json_trees_match_with_float_tol({"flag": True}, {"flag": 1})
    with pytest.raises(AssertionError, match="Type mismatch"):
        _assert_json_trees_match_with_float_tol({"n": 1}, {"n": 1.0})
    with pytest.raises(AssertionError, match="Float mismatch"):
        _assert_json_trees_match_with_float_tol(float("nan"), float("nan"))


def test_committed_tier_inputs_detect_1byte_tamper_and_manifest_omission(
    tmp_path: Path,
) -> None:
    """Independently copy results/v2 into tmp_path and confirm 1-byte tamper
    on all 10 tier JSON inputs (and manifest.json omission) fails verify_v2_provenance.
    """
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_live_tier_tamper", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"
    probe_root = tmp_path / "tamper_probe_repo"
    shutil.copytree(v2_src, probe_root / "results" / "v2")
    assert pin_shared.verify_v2_provenance(probe_root) == []

    copied_tiers = sorted((probe_root / "results" / "v2" / "tiers").glob("*.json"))
    assert len(copied_tiers) == 10, [p.name for p in copied_tiers]
    for tier_file in copied_tiers:
        orig_bytes = tier_file.read_bytes()
        assert len(orig_bytes) > 2
        flipped = bytearray(orig_bytes)
        flipped[0] = ord(" ") if orig_bytes[0] != ord(" ") else ord("\t")
        tier_file.write_bytes(bytes(flipped))
        try:
            errs = pin_shared.verify_v2_provenance(probe_root)
            assert any("ERR_MERGE_INPUT_DIGEST_MISMATCH" in e for e in errs), (
                f"Expected ERR_MERGE_INPUT_DIGEST_MISMATCH on 1-byte tamper of {tier_file.name}, got {errs}"
            )
            assert any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs), (
                f"Expected ERR_MANIFEST_DIGEST_MISMATCH on 1-byte tamper of {tier_file.name}, got {errs}"
            )
        finally:
            tier_file.write_bytes(orig_bytes)

    assert pin_shared.verify_v2_provenance(probe_root) == []

    # Also verify dropping a tier input entry from manifest.json fails with ERR_INVALID_MANIFEST
    man_file = probe_root / "results" / "v2" / "provenance" / "manifest.json"
    orig_man_txt = man_file.read_text(encoding="utf-8")
    man_obj = json.loads(orig_man_txt)
    man_obj["artifacts"].pop("results/v2/tiers/alignment_and_controls_frontier.json")
    man_file.write_text(json.dumps(man_obj, indent=2) + "\n", encoding="utf-8")
    try:
        errs_man = pin_shared.verify_v2_provenance(probe_root)
        assert any("ERR_INVALID_MANIFEST" in e for e in errs_man), errs_man
    finally:
        man_file.write_text(orig_man_txt, encoding="utf-8")


def test_merged_tier_provenance_mismatch_against_tier_inputs_rejected(
    tmp_path: Path,
) -> None:
    """Editing per-tier provenance fields in merged results/v2/*.json (even after
    regenerating manifest.json) fails verify_v2_provenance with ERR_MERGED_TIER_PROVENANCE_MISMATCH.
    Reproduces two probes on peft_lora_rollouts_and_moe.json and alignment_and_controls.json.
    """
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_tier_parity_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"
    probe_root = tmp_path / "tier_parity_probe"
    shutil.copytree(v2_src, probe_root / "results" / "v2")
    assert pin_shared.verify_v2_provenance(probe_root) == []

    man_file = probe_root / "results" / "v2" / "provenance" / "manifest.json"
    orig_man_bytes = man_file.read_bytes()

    def _refresh_manifest_entry(rel_art: str, raw_art: bytes) -> None:
        m_obj = json.loads(man_file.read_text(encoding="utf-8"))
        m_obj["artifacts"][rel_art]["bytes"] = len(raw_art)
        m_obj["artifacts"][rel_art]["sha256"] = hashlib.sha256(raw_art).hexdigest()
        man_file.write_text(json.dumps(m_obj, indent=2) + "\n", encoding="utf-8")

    # Probe 1 (Exp 4): stamp local tier with current commit/sha/git_dirty=False and delete legacy/reuse fields
    exp4_file = probe_root / "results" / "v2" / "peft_lora_rollouts_and_moe.json"
    orig_exp4_bytes = exp4_file.read_bytes()
    exp4_doc = json.loads(orig_exp4_bytes.decode("utf-8"))
    exp4_prov = exp4_doc["provenance"]
    exp4_prov["local_git_commit"] = exp4_prov["git_commit"]
    exp4_prov["local_script_sha256"] = exp4_prov["script_sha256"]
    exp4_prov["local_git_dirty"] = False
    for k_del in (
        "local_provenance_legacy",
        "local_reused_checkpoints",
        "local_reused_checkpoints_summary",
        "local_fresh_checkpoints_computed",
        "local_summary_recomputed_git_commit",
        "local_summary_recomputed_script_sha256",
        "local_summary_recomputed_git_dirty",
    ):
        exp4_prov.pop(k_del, None)
    tampered_exp4 = (json.dumps(exp4_doc, indent=2) + "\n").encode("utf-8")
    exp4_file.write_bytes(tampered_exp4)
    _refresh_manifest_entry("results/v2/peft_lora_rollouts_and_moe.json", tampered_exp4)
    try:
        errs_exp4 = pin_shared.verify_v2_provenance(probe_root)
        assert not any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs_exp4), errs_exp4
        assert any(
            "ERR_MERGED_TIER_PROVENANCE_MISMATCH" in e
            and "peft_lora_rollouts_and_moe.json" in e
            for e in errs_exp4
        ), errs_exp4
    finally:
        exp4_file.write_bytes(orig_exp4_bytes)
        man_file.write_bytes(orig_man_bytes)

    assert pin_shared.verify_v2_provenance(probe_root) == []

    # Probe 2 (Exp 1): delete local_cache_legacy, local_extraction_git_dirty, local_reused_shards & summary
    exp1_file = probe_root / "results" / "v2" / "alignment_and_controls.json"
    orig_exp1_bytes = exp1_file.read_bytes()
    exp1_doc = json.loads(orig_exp1_bytes.decode("utf-8"))
    exp1_prov = exp1_doc["provenance"]
    for k_del in (
        "local_cache_legacy",
        "local_extraction_git_dirty",
        "local_reused_shards",
        "local_reused_shards_summary",
    ):
        exp1_prov.pop(k_del, None)
    tampered_exp1 = (json.dumps(exp1_doc, indent=2) + "\n").encode("utf-8")
    exp1_file.write_bytes(tampered_exp1)
    _refresh_manifest_entry("results/v2/alignment_and_controls.json", tampered_exp1)
    try:
        errs_exp1 = pin_shared.verify_v2_provenance(probe_root)
        assert not any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs_exp1), errs_exp1
        assert any(
            "ERR_MERGED_TIER_PROVENANCE_MISMATCH" in e
            and "alignment_and_controls.json" in e
            for e in errs_exp1
        ), errs_exp1
    finally:
        exp1_file.write_bytes(orig_exp1_bytes)
        man_file.write_bytes(orig_man_bytes)

    # Probe 3: deleting ONLY null-valued local_extraction_git_dirty also fails ERR_MERGED_TIER_PROVENANCE_MISMATCH
    exp1_doc_null = json.loads(orig_exp1_bytes.decode("utf-8"))
    exp1_doc_null["provenance"].pop("local_extraction_git_dirty")
    tampered_null = (json.dumps(exp1_doc_null, indent=2) + "\n").encode("utf-8")
    exp1_file.write_bytes(tampered_null)
    _refresh_manifest_entry("results/v2/alignment_and_controls.json", tampered_null)
    try:
        errs_null = pin_shared.verify_v2_provenance(probe_root)
        assert any(
            "ERR_MERGED_TIER_PROVENANCE_MISMATCH" in e
            and "local_extraction_git_dirty" in e
            for e in errs_null
        ), errs_null
    finally:
        exp1_file.write_bytes(orig_exp1_bytes)
        man_file.write_bytes(orig_man_bytes)

    assert pin_shared.verify_v2_provenance(probe_root) == []


def test_merged_artifact_missing_or_altered_tier_label_rejected(tmp_path: Path) -> None:
    """Dropping or altering `tier` on a merged file cannot bypass per-tier checks."""
    import hashlib
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_tier_label_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"
    probe_root = tmp_path / "tier_label_probe"
    shutil.copytree(v2_src, probe_root / "results" / "v2")
    assert pin_shared.verify_v2_provenance(probe_root) == []

    man_file = probe_root / "results" / "v2" / "provenance" / "manifest.json"
    orig_man_bytes = man_file.read_bytes()
    exp1_file = probe_root / "results" / "v2" / "alignment_and_controls.json"
    orig_exp1_bytes = exp1_file.read_bytes()
    exp4_file = probe_root / "results" / "v2" / "peft_lora_rollouts_and_moe.json"
    orig_exp4_bytes = exp4_file.read_bytes()

    def _run_tamper(
        target_file: Path,
        orig_bytes: bytes,
        rel_key: str,
        mutate_fn: Any,
        expected_codes: tuple[str, ...],
    ) -> None:
        doc = json.loads(orig_bytes.decode("utf-8"))
        mutate_fn(doc)
        new_bytes = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
        target_file.write_bytes(new_bytes)
        man_obj = json.loads(orig_man_bytes.decode("utf-8"))
        man_obj["artifacts"][rel_key] = {
            "bytes": len(new_bytes),
            "sha256": hashlib.sha256(new_bytes).hexdigest(),
        }
        man_file.write_text(json.dumps(man_obj, indent=2) + "\n", encoding="utf-8")
        try:
            errs = pin_shared.verify_v2_provenance(probe_root)
            assert not any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs), errs
            for code in expected_codes:
                assert any(code in e for e in errs), f"Expected {code} in {errs}"
        finally:
            target_file.write_bytes(orig_bytes)
            man_file.write_bytes(orig_man_bytes)

    def _drop_tiers(d: dict[str, Any]) -> None:
        d.pop("tier", None)
        d["provenance"].pop("tier", None)

    def _set_tiers(d: dict[str, Any], val: str) -> None:
        d["tier"] = val
        d["provenance"]["tier"] = val

    # 1. Both tier fields removed on alignment_and_controls.json -> ERR_INVALID_MERGED_TIER_LABEL
    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        _drop_tiers,
        ("ERR_INVALID_MERGED_TIER_LABEL",),
    )

    # 2. Tier removed + local_git_commit set to 40 zeros -> both label & parity errors fire
    def _exp1_zero_commit(d: dict[str, Any]) -> None:
        _drop_tiers(d)
        d["provenance"]["local_git_commit"] = "0" * 40

    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        _exp1_zero_commit,
        ("ERR_INVALID_MERGED_TIER_LABEL", "ERR_MERGED_TIER_PROVENANCE_MISMATCH"),
    )

    # 3. Tier removed + local_input_sha256 set to 64 zeros
    def _exp1_zero_input_sha(d: dict[str, Any]) -> None:
        _drop_tiers(d)
        d["provenance"]["local_input_sha256"] = "0" * 64

    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        _exp1_zero_input_sha,
        ("ERR_INVALID_MERGED_TIER_LABEL", "ERR_MERGE_INPUT_DIGEST_MISMATCH"),
    )

    # 4. Tier removed + local_script_sha256 set to 64 zeros
    def _exp1_zero_script_sha(d: dict[str, Any]) -> None:
        _drop_tiers(d)
        d["provenance"]["local_script_sha256"] = "0" * 64

    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        _exp1_zero_script_sha,
        ("ERR_INVALID_MERGED_TIER_LABEL", "ERR_MERGED_TIER_PROVENANCE_MISMATCH"),
    )

    # 5. Tier changed to "local"
    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        lambda d: _set_tiers(d, "local"),
        ("ERR_INVALID_MERGED_TIER_LABEL",),
    )

    # 6. Tier removed or "frontier" + local shard disclosure deleted
    for mode_val in (None, "frontier"):
        def _exp1_drop_shards(d: dict[str, Any], mv: str | None = mode_val) -> None:
            if mv is None:
                _drop_tiers(d)
            else:
                _set_tiers(d, mv)
            for k in ("local_cache_legacy", "local_extraction_git_dirty", "local_reused_shards", "local_reused_shards_summary"):
                d["provenance"].pop(k, None)

        _run_tamper(
            exp1_file,
            orig_exp1_bytes,
            "results/v2/alignment_and_controls.json",
            _exp1_drop_shards,
            ("ERR_INVALID_MERGED_TIER_LABEL", "ERR_MERGED_TIER_PROVENANCE_MISMATCH"),
        )

    # 7. exp4 relabelled as clean current-commit run + tier removed / "frontier" / "Merged"
    def _relabel_exp4_clean(d: dict[str, Any]) -> None:
        p = d["provenance"]
        p["local_git_commit"] = p["git_commit"]
        p["local_script_sha256"] = p["script_sha256"]
        p["local_git_dirty"] = False
        for k in (
            "local_provenance_legacy",
            "local_reused_checkpoints",
            "local_reused_checkpoints_summary",
            "local_summary_recomputed_git_commit",
            "local_summary_recomputed_script_sha256",
            "local_summary_recomputed_git_dirty",
        ):
            p.pop(k, None)

    for mode_val in (None, "frontier", "Merged"):
        def _exp4_relabel_and_tier(d: dict[str, Any], mv: str | None = mode_val) -> None:
            _relabel_exp4_clean(d)
            if mv is None:
                _drop_tiers(d)
            else:
                _set_tiers(d, mv)

        _run_tamper(
            exp4_file,
            orig_exp4_bytes,
            "results/v2/peft_lora_rollouts_and_moe.json",
            _exp4_relabel_and_tier,
            ("ERR_INVALID_MERGED_TIER_LABEL", "ERR_MERGED_TIER_PROVENANCE_MISMATCH"),
        )

    # 8. Control rows (tier kept): exp1 zero commit & exp4 relabel still fail
    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        lambda d: d["provenance"].__setitem__("local_git_commit", "0" * 40),
        ("ERR_MERGED_TIER_PROVENANCE_MISMATCH",),
    )
    _run_tamper(
        exp4_file,
        orig_exp4_bytes,
        "results/v2/peft_lora_rollouts_and_moe.json",
        _relabel_exp4_clean,
        ("ERR_MERGED_TIER_PROVENANCE_MISMATCH",),
    )

    # 9. Non-standard filename carrying local_* keys without tier="merged" is also caught
    custom_file = probe_root / "results" / "v2" / "custom_merged_like.json"
    custom_doc = json.loads(orig_exp1_bytes.decode("utf-8"))
    _drop_tiers(custom_doc)
    custom_bytes = (json.dumps(custom_doc, indent=2) + "\n").encode("utf-8")
    custom_file.write_bytes(custom_bytes)
    man_obj = json.loads(orig_man_bytes.decode("utf-8"))
    man_obj["artifacts"]["results/v2/custom_merged_like.json"] = {
        "bytes": len(custom_bytes),
        "sha256": hashlib.sha256(custom_bytes).hexdigest(),
    }
    man_file.write_text(json.dumps(man_obj, indent=2) + "\n", encoding="utf-8")
    try:
        errs_custom = pin_shared.verify_v2_provenance(probe_root)
        assert any(
            "ERR_INVALID_MERGED_TIER_LABEL" in e and "custom_merged_like.json" in e
            for e in errs_custom
        ), errs_custom
    finally:
        custom_file.unlink()
        man_file.write_bytes(orig_man_bytes)

    # 10. Local tier file copied directly over a merged filename (pins MERGED_V2_ARTIFACT_NAMES clause)
    loc_tier_bytes = (
        probe_root / "results" / "v2" / "tiers" / "alignment_and_controls_local.json"
    ).read_bytes()
    exp1_file.write_bytes(loc_tier_bytes)
    man_obj = json.loads(orig_man_bytes.decode("utf-8"))
    man_obj["artifacts"]["results/v2/alignment_and_controls.json"] = {
        "bytes": len(loc_tier_bytes),
        "sha256": hashlib.sha256(loc_tier_bytes).hexdigest(),
    }
    man_file.write_text(json.dumps(man_obj, indent=2) + "\n", encoding="utf-8")
    try:
        errs_local_copy = pin_shared.verify_v2_provenance(probe_root)
        assert not any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs_local_copy), errs_local_copy
        assert any(
            "ERR_INVALID_MERGED_TIER_LABEL" in e and "alignment_and_controls.json" in e
            for e in errs_local_copy
        ), errs_local_copy
        assert any(
            "ERR_MERGE_INPUT_DIGEST_MISMATCH" in e and "alignment_and_controls.json" in e
            for e in errs_local_copy
        ), errs_local_copy
    finally:
        exp1_file.write_bytes(orig_exp1_bytes)
        man_file.write_bytes(orig_man_bytes)

    # 11. Removing only ONE of the two tier labels (once for each side; pins `or` vs `and` check)
    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        lambda d: d["provenance"].pop("tier", None),
        ("ERR_INVALID_MERGED_TIER_LABEL",),
    )
    _run_tamper(
        exp1_file,
        orig_exp1_bytes,
        "results/v2/alignment_and_controls.json",
        lambda d: d.pop("tier", None),
        ("ERR_INVALID_MERGED_TIER_LABEL",),
    )

    # 12. Unlisted filename with both labels=="merged" and zero per-tier keys (pins `tier == "merged"` clauses)
    unlisted_merged_file = probe_root / "results" / "v2" / "custom_unlisted_merged.json"
    unlisted_doc = json.loads(loc_tier_bytes.decode("utf-8"))
    unlisted_doc["tier"] = "merged"
    unlisted_doc["provenance"]["tier"] = "merged"
    assert not any(
        k.startswith("local_") or k.startswith("frontier_") for k in unlisted_doc["provenance"]
    )
    unlisted_bytes = (json.dumps(unlisted_doc, indent=2) + "\n").encode("utf-8")
    unlisted_merged_file.write_bytes(unlisted_bytes)
    man_obj = json.loads(orig_man_bytes.decode("utf-8"))
    man_obj["artifacts"]["results/v2/custom_unlisted_merged.json"] = {
        "bytes": len(unlisted_bytes),
        "sha256": hashlib.sha256(unlisted_bytes).hexdigest(),
    }
    man_file.write_text(json.dumps(man_obj, indent=2) + "\n", encoding="utf-8")
    try:
        errs_unlisted = pin_shared.verify_v2_provenance(probe_root)
        assert not any("ERR_MANIFEST_DIGEST_MISMATCH" in e for e in errs_unlisted), errs_unlisted
        assert any(
            "ERR_MERGE_INPUT_DIGEST_MISMATCH" in e and "custom_unlisted_merged.json" in e
            for e in errs_unlisted
        ), errs_unlisted
    finally:
        unlisted_merged_file.unlink()
        man_file.write_bytes(orig_man_bytes)

    assert pin_shared.verify_v2_provenance(probe_root) == []


@pytest.mark.needs_native_python
def test_manifest_tier_commit_parity_and_refresh_tool(tmp_path: Path) -> None:
    """Manifest tier-commit parity gate, offline manifest refresh, and --merge-from-tiers."""
    import importlib.util
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_manifest_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"
    probe_root = tmp_path / "manifest_probe"
    shutil.copytree(v2_src, probe_root / "results" / "v2")
    assert pin_shared.verify_v2_provenance(probe_root) == []

    man_file = probe_root / "results" / "v2" / "provenance" / "manifest.json"
    orig_man_bytes = man_file.read_bytes()

    # 1. Stale/bogus/missing local_git_commit or frontier_git_commit rejected by ERR_MANIFEST_TIER_COMMIT_MISMATCH
    for key_name, bad_val in (
        ("local_git_commit", "b45c04deaad3212f73756d4e036985c011f0b329"),
        ("local_git_commit", "0" * 40),
        ("local_git_commit", None),
        ("frontier_git_commit", "0" * 40),
        ("frontier_git_commit", None),
    ):
        man_obj = json.loads(orig_man_bytes.decode("utf-8"))
        if bad_val is None:
            man_obj.pop(key_name, None)
        else:
            man_obj[key_name] = bad_val
        man_file.write_text(json.dumps(man_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            errs = pin_shared.verify_v2_provenance(probe_root)
            assert any(
                "ERR_MANIFEST_TIER_COMMIT_MISMATCH" in e and key_name in e for e in errs
            ), f"Expected ERR_MANIFEST_TIER_COMMIT_MISMATCH for {key_name}={bad_val!r}, got {errs}"
        finally:
            man_file.write_bytes(orig_man_bytes)

    # 2. tools/refresh_v2_manifest.py --check passes on live REPO_ROOT
    chk_proc = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tools" / "refresh_v2_manifest.py"), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_proc.returncode == 0, f"refresh_v2_manifest --check failed: {chk_proc.stderr}\n{chk_proc.stdout}"

    # 3. Offline --refresh-manifest (without frontier_stage dir) repairs stale commit & missing tier artifacts
    stale_man = json.loads(orig_man_bytes.decode("utf-8"))
    stale_man["local_git_commit"] = "b45c04deaad3212f73756d4e036985c011f0b329"
    stale_man["artifacts"] = {
        k: v for k, v in stale_man["artifacts"].items() if not k.startswith("results/v2/tiers/")
    }
    man_file.write_text(json.dumps(stale_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert len(pin_shared.verify_v2_provenance(probe_root)) >= 11

    ref_proc = subprocess.run(
        [
            "/bin/bash",
            str(REPO_ROOT / "scripts" / "run_cloud_pod_suite.sh"),
            "--refresh-manifest",
            "--output-repo-root",
            str(probe_root),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert ref_proc.returncode == 0, f"--refresh-manifest failed: {ref_proc.stderr}\n{ref_proc.stdout}"
    assert man_file.read_bytes() == orig_man_bytes
    assert pin_shared.verify_v2_provenance(probe_root) == []

    # 4. Offline --merge-from-tiers reproduces all 5 merged files + 17-artifact manifest from results/v2/tiers/*
    if importlib.util.find_spec("numpy") is not None:
        merge_probe = tmp_path / "merge_from_tiers_probe"
        shutil.copytree(v2_src, merge_probe / "results" / "v2")
        merged_names = (
            "alignment_and_controls.json",
            "conformal_transport_and_drift.json",
            "v2_bridge_fixture.json",
            "adaptive_stego_and_hybrid_bus.json",
            "peft_lora_rollouts_and_moe.json",
        )
        for fn in merged_names:
            (merge_probe / "results" / "v2" / fn).unlink()

        git_env = dict(os.environ)
        git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        git_env["GIT_CONFIG_NOSYSTEM"] = "1"
        # A merge stamps the commit it ran at, so it needs a git checkout. In an export with no
        # `.git` the same files are committed as one new root commit in a scratch directory first.
        merge_root = REPO_ROOT
        if not (REPO_ROOT / ".git").exists():
            merge_root = tmp_path / "git_checkout_of_export"
            _git_checkout_of_this_tree(
                merge_root,
                {
                    **git_env,
                    "GIT_AUTHOR_NAME": "Test",
                    "GIT_AUTHOR_EMAIL": "test@example.com",
                    "GIT_COMMITTER_NAME": "Test",
                    "GIT_COMMITTER_EMAIL": "test@example.com",
                },
            )
        dirty_chk = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(merge_root),
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        )
        repo_is_dirty = bool(dirty_chk.stdout.strip())
        merge_cmd = [
            "/bin/bash",
            str(merge_root / "scripts" / "run_cloud_pod_suite.sh"),
            "--merge-from-tiers",
            "--output-repo-root",
            str(merge_probe),
        ]
        if repo_is_dirty:
            merge_cmd.extend(["--allow-dirty", "--skip-verify"])

        merge_env = dict(os.environ)
        merge_env["PLATONIC_MERGE_PYTHON"] = sys.executable
        merge_proc = subprocess.run(
            merge_cmd,
            cwd=str(merge_root),
            env=merge_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert merge_proc.returncode == 0, f"--merge-from-tiers failed: {merge_proc.stderr}\n{merge_proc.stdout}"
        if repo_is_dirty:
            assert "verification skipped (--skip-verify)" in merge_proc.stdout
            assert "merged and verified." not in merge_proc.stdout
        else:
            assert "complete: frontier artifacts merged and verified." in merge_proc.stdout

        host_prov_keys = ("git_commit", "git_dirty", "hardware", "python_version")
        for fn in merged_names:
            repro_doc = json.loads((merge_probe / "results" / "v2" / fn).read_text(encoding="utf-8"))
            comm_doc = json.loads((v2_src / fn).read_text(encoding="utf-8"))
            for hk in host_prov_keys:
                repro_doc["provenance"].pop(hk, None)
                comm_doc["provenance"].pop(hk, None)
            _assert_json_trees_match_with_float_tol(
                repro_doc, comm_doc, path=f"$[{fn}]", rel_tol=1e-9, abs_tol=1e-12
            )

        repro_man = json.loads(
            (merge_probe / "results" / "v2" / "provenance" / "manifest.json").read_text(encoding="utf-8")
        )
        assert len(repro_man["artifacts"]) == 17
        assert repro_man["local_git_commit"] == "91ae8ef4534aad844160181ef7b06b6b21900164"
        assert repro_man["frontier_git_commit"] == "abd329c2e896e546deea00328df5e02979af8be7"


@pytest.mark.needs_native_python
def test_manifest_unconditional_tier_paths_commit_edges_and_staging(
    tmp_path: Path,
) -> None:
    """Unconditional manifest checks, tier-path & git-tracking gates,
    commit-selection edge cases (multi-commit tiers, exp4-only fallback, reverse-sorted ancestry),
    --skip-verify message honesty, and full pod staging -> commit -> merge workflow in a temporary clone.
    """
    import hashlib
    import importlib.util
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_tier_paths_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    refresh_mod = _load_source_module(
        "_refresh_v2_manifest_tier_paths_test", REPO_ROOT / "tools" / "refresh_v2_manifest.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"
    probe_root = tmp_path / "tier_paths_probe"
    shutil.copytree(v2_src, probe_root / "results" / "v2")
    assert pin_shared.verify_v2_provenance(probe_root) == []
    assert refresh_mod.check_manifest_parity(probe_root) == []

    man_file = probe_root / "results" / "v2" / "provenance" / "manifest.json"
    orig_man_bytes = man_file.read_bytes()

    # Removing/altering manifest.tier cannot switch off commit checks;
    # git_commit, dataset_hashes, and summary tampering are all caught.
    for mutate_fn, expected_gate_err, expect_parity_err in (
        (
            lambda m: (m.pop("local_git_commit", None), m.__setitem__("tier", "frontier")),
            "ERR_MANIFEST_TIER_COMMIT_MISMATCH",
            True,
        ),
        (
            lambda m: (
                m.pop("local_git_commit", None),
                m.pop("frontier_git_commit", None),
                m.pop("tier", None),
            ),
            "ERR_INVALID_MANIFEST",
            True,
        ),
        (
            lambda m: m.__setitem__("git_commit", "0" * 40),
            "ERR_MANIFEST_COMMIT_MISMATCH",
            True,
        ),
        (
            lambda m: m["dataset_hashes"].__setitem__("openai/gsm8k", "0" * 64),
            "ERR_MANIFEST_DATASET_HASHES_MISMATCH",
            True,
        ),
        (
            lambda m: m["summary"]["qwen3_14b_lora_ste"].__setitem__("gsm8k_n_test", 1),
            None,
            True,
        ),
    ):
        man_obj = json.loads(orig_man_bytes.decode("utf-8"))
        mutate_fn(man_obj)
        man_file.write_text(json.dumps(man_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            gate_errs = pin_shared.verify_v2_provenance(probe_root)
            parity_errs = refresh_mod.check_manifest_parity(probe_root)
            if expected_gate_err is not None:
                assert any(expected_gate_err in e for e in gate_errs), (
                    f"Expected {expected_gate_err} in {gate_errs}"
                )
            if expect_parity_err:
                assert any("ERR_MANIFEST_DRIFT" in e for e in parity_errs), parity_errs
        finally:
            man_file.write_bytes(orig_man_bytes)

    # Tier input path outside results/v2/tiers/ rejected by BOTH verify_v2_provenance and refresh_v2_manifest
    cache_dir = probe_root / "experiments" / "v2" / ".cache" / "rogue_tiers"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rogue_loc = cache_dir / "alignment_and_controls_local.json"
    rogue_loc.write_bytes(
        (probe_root / "results" / "v2" / "tiers" / "alignment_and_controls_local.json").read_bytes()
    )
    exp1_file = probe_root / "results" / "v2" / "alignment_and_controls.json"
    orig_exp1_bytes = exp1_file.read_bytes()
    rogue_exp1 = json.loads(orig_exp1_bytes.decode("utf-8"))
    rogue_exp1["provenance"]["local_input_path"] = (
        "experiments/v2/.cache/rogue_tiers/alignment_and_controls_local.json"
    )
    rogue_exp1_bytes = (json.dumps(rogue_exp1, indent=2) + "\n").encode("utf-8")
    exp1_file.write_bytes(rogue_exp1_bytes)
    man_rogue = json.loads(orig_man_bytes.decode("utf-8"))
    man_rogue["artifacts"]["results/v2/alignment_and_controls.json"] = {
        "bytes": len(rogue_exp1_bytes),
        "sha256": hashlib.sha256(rogue_exp1_bytes).hexdigest(),
    }
    man_rogue["artifacts"][
        "experiments/v2/.cache/rogue_tiers/alignment_and_controls_local.json"
    ] = {
        "bytes": len(rogue_loc.read_bytes()),
        "sha256": hashlib.sha256(rogue_loc.read_bytes()).hexdigest(),
    }
    man_file.write_text(json.dumps(man_rogue, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        errs_path = pin_shared.verify_v2_provenance(probe_root)
        assert any("ERR_INVALID_TIER_INPUT_PATH" in e for e in errs_path), errs_path
        with pytest.raises(ValueError, match="ERR_INVALID_TIER_INPUT_PATH"):
            refresh_mod.build_manifest(probe_root)
    finally:
        exp1_file.write_bytes(orig_exp1_bytes)
        man_file.write_bytes(orig_man_bytes)
        shutil.rmtree(probe_root / "experiments", ignore_errors=True)

    # Two tier inputs of the same tier with distinct commits -> manifest set to a 3rd value MUST fail
    multi_probe = tmp_path / "two_local_commits"
    shutil.copytree(v2_src, multi_probe / "results" / "v2")
    alt_commit = "a" * 40
    third_commit = "b" * 40
    m_loc_exp1 = multi_probe / "results" / "v2" / "tiers" / "alignment_and_controls_local.json"
    m_loc_doc = json.loads(m_loc_exp1.read_text(encoding="utf-8"))
    m_loc_doc["provenance"]["git_commit"] = alt_commit
    m_loc_bytes = (json.dumps(m_loc_doc, indent=2) + "\n").encode("utf-8")
    m_loc_exp1.write_bytes(m_loc_bytes)
    m_exp1 = multi_probe / "results" / "v2" / "alignment_and_controls.json"
    m_exp1_doc = json.loads(m_exp1.read_text(encoding="utf-8"))
    m_exp1_doc["provenance"]["local_git_commit"] = alt_commit
    m_exp1_doc["provenance"]["local_input_bytes"] = len(m_loc_bytes)
    m_exp1_doc["provenance"]["local_input_sha256"] = hashlib.sha256(m_loc_bytes).hexdigest()
    m_exp1_bytes = (json.dumps(m_exp1_doc, indent=2) + "\n").encode("utf-8")
    m_exp1.write_bytes(m_exp1_bytes)
    m_man = multi_probe / "results" / "v2" / "provenance" / "manifest.json"
    m_man_doc = json.loads(m_man.read_text(encoding="utf-8"))
    m_man_doc["local_git_commit"] = third_commit
    m_man_doc["artifacts"]["results/v2/alignment_and_controls.json"] = {
        "bytes": len(m_exp1_bytes),
        "sha256": hashlib.sha256(m_exp1_bytes).hexdigest(),
    }
    m_man_doc["artifacts"]["results/v2/tiers/alignment_and_controls_local.json"] = {
        "bytes": len(m_loc_bytes),
        "sha256": hashlib.sha256(m_loc_bytes).hexdigest(),
    }
    m_man.write_text(json.dumps(m_man_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    errs_multi = pin_shared.verify_v2_provenance(multi_probe)
    assert any(
        "ERR_MANIFEST_TIER_COMMIT_MISMATCH" in e and "local_git_commit" in e for e in errs_multi
    ), errs_multi

    # Probe where ONLY local tier input is exp4 (git_commit=None, summary_recomputed_git_commit=91ae8ef)
    # Pins summary_recomputed_git_commit fallback in BOTH verify_v2_provenance AND refresh_v2_manifest.
    exp4_only = tmp_path / "exp4_only"
    (exp4_only / "results" / "v2" / "tiers").mkdir(parents=True, exist_ok=True)
    (exp4_only / "results" / "v2" / "provenance").mkdir(parents=True, exist_ok=True)
    for rel_cp in (
        "results/v2/peft_lora_rollouts_and_moe.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_local.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_frontier.json",
        "results/v2/provenance/cloud_pod_run.log",
    ):
        shutil.copy2(REPO_ROOT / rel_cp, exp4_only / rel_cp)
    orig_man_obj = json.loads(orig_man_bytes.decode("utf-8"))
    keep_keys = {
        "results/v2/peft_lora_rollouts_and_moe.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_local.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_frontier.json",
        "results/v2/provenance/cloud_pod_run.log",
    }
    exp4_man_obj = dict(orig_man_obj)
    exp4_man_obj["artifacts"] = {k: v for k, v in orig_man_obj["artifacts"].items() if k in keep_keys}
    exp4_man_obj["git_commit"] = json.loads(
        (exp4_only / "results" / "v2" / "peft_lora_rollouts_and_moe.json").read_text(encoding="utf-8")
    )["provenance"]["git_commit"]
    exp4_man_obj["dataset_hashes"] = json.loads(
        (exp4_only / "results" / "v2" / "peft_lora_rollouts_and_moe.json").read_text(encoding="utf-8")
    )["provenance"]["dataset_hashes"]
    exp4_man_p = exp4_only / "results" / "v2" / "provenance" / "manifest.json"
    exp4_man_p.write_text(json.dumps(exp4_man_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert pin_shared.verify_v2_provenance(exp4_only) == []

    # Refresh tool MUST derive local_git_commit == 91ae8ef... from exp4 summary_recomputed_git_commit
    built_exp4_man = refresh_mod.build_manifest(exp4_only)
    assert built_exp4_man["local_git_commit"] == "91ae8ef4534aad844160181ef7b06b6b21900164"

    # Gate MUST reject wrong local_git_commit when exp4 is the sole local tier input
    bad_exp4_man = dict(exp4_man_obj)
    bad_exp4_man["local_git_commit"] = "0" * 40
    exp4_man_p.write_text(json.dumps(bad_exp4_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    errs_exp4_only = pin_shared.verify_v2_provenance(exp4_only)
    assert any(
        "ERR_MANIFEST_TIER_COMMIT_MISMATCH" in e and "local_git_commit" in e
        for e in errs_exp4_only
    ), errs_exp4_only

    # _pick_newest_commit with reverse-sorted ancestry (newer commit sorts AFTER older)
    older_sha = "1" * 40
    newer_sha = "f" * 40
    orig_is_anc = refresh_mod._git_is_ancestor
    orig_git_dir = refresh_mod._git_dir_for
    refresh_mod._git_dir_for = lambda _r: tmp_path
    refresh_mod._git_is_ancestor = lambda _g, old, new: (old == older_sha and new == newer_sha)
    try:
        assert refresh_mod._pick_newest_commit(tmp_path, {older_sha, newer_sha}) == newer_sha
    finally:
        refresh_mod._git_is_ancestor = orig_is_anc
        refresh_mod._git_dir_for = orig_git_dir

    # Staging, the git-tracking check and the --skip-verify message in a real temporary git clone
    if importlib.util.find_spec("numpy") is not None:
        git_env = {
            **os.environ,
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
        clone_dir = tmp_path / "pod_clone"
        _git_checkout_of_this_tree(clone_dir, git_env)
        # Overlay current working-tree versions of modified scripts/tools so the test exercises local edits too
        for rel_overlay in (
            "scripts/run_cloud_pod_suite.sh",
            "tools/_pin_hygiene_shared.py",
            "tools/refresh_v2_manifest.py",
        ):
            shutil.copy2(REPO_ROOT / rel_overlay, clone_dir / rel_overlay)
        dirty_clone = subprocess.run(
            ["git", "-C", str(clone_dir), "status", "--porcelain"],
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if dirty_clone:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(clone_dir),
                    "add",
                    "scripts/run_cloud_pod_suite.sh",
                    "tools/_pin_hygiene_shared.py",
                    "tools/refresh_v2_manifest.py",
                ],
                env=git_env,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(clone_dir), "commit", "-q", "-m", "overlay local tool edits"],
                env=git_env,
                check=True,
            )

        # Git-tracking check: untracked file inside results/v2/tiers/ rejected when git tracks tiers/
        untracked_tier = clone_dir / "results" / "v2" / "tiers" / "untracked_probe_local.json"
        untracked_tier.write_bytes(
            (clone_dir / "results" / "v2" / "tiers" / "alignment_and_controls_local.json").read_bytes()
        )
        c_exp1 = clone_dir / "results" / "v2" / "alignment_and_controls.json"
        c_exp1_orig = c_exp1.read_bytes()
        c_man = clone_dir / "results" / "v2" / "provenance" / "manifest.json"
        c_man_orig = c_man.read_bytes()
        c_exp1_doc = json.loads(c_exp1_orig.decode("utf-8"))
        c_exp1_doc["provenance"]["local_input_path"] = "results/v2/tiers/untracked_probe_local.json"
        c_exp1_bytes = (json.dumps(c_exp1_doc, indent=2) + "\n").encode("utf-8")
        c_exp1.write_bytes(c_exp1_bytes)
        c_man_doc = json.loads(c_man_orig.decode("utf-8"))
        c_man_doc["artifacts"]["results/v2/alignment_and_controls.json"] = {
            "bytes": len(c_exp1_bytes),
            "sha256": hashlib.sha256(c_exp1_bytes).hexdigest(),
        }
        c_man_doc["artifacts"]["results/v2/tiers/untracked_probe_local.json"] = {
            "bytes": len(untracked_tier.read_bytes()),
            "sha256": hashlib.sha256(untracked_tier.read_bytes()).hexdigest(),
        }
        c_man.write_text(json.dumps(c_man_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            errs_untracked = pin_shared.verify_v2_provenance(clone_dir)
            assert any("ERR_UNTRACKED_TIER_INPUT" in e for e in errs_untracked), errs_untracked
            with pytest.raises(ValueError, match="ERR_UNTRACKED_TIER_INPUT"):
                refresh_mod.build_manifest(clone_dir)
        finally:
            untracked_tier.unlink()
            c_exp1.write_bytes(c_exp1_orig)
            c_man.write_bytes(c_man_orig)

        # Build frontier_stage with appended run log line, run --stage-frontier-from-cache,
        # commit staged files, then run --merge-from-tiers cleanly and verify 0 errors.
        stage_dir = clone_dir / "experiments" / "v2" / ".cache" / "frontier_stage"
        clone_env = {**git_env, "PLATONIC_MERGE_PYTHON": sys.executable}
        stage_cmd = [
            "/bin/bash",
            str(clone_dir / "scripts" / "run_cloud_pod_suite.sh"),
            "--stage-frontier-from-cache",
        ]

        def _clone_status() -> str:
            return subprocess.run(
                ["git", "-C", str(clone_dir), "status", "--porcelain"],
                env=git_env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        # No stage directory -> named error, no traceback, nothing written
        assert not stage_dir.exists()
        no_stage_proc = subprocess.run(
            stage_cmd, cwd=str(clone_dir), env=clone_env, capture_output=True, text=True, check=False
        )
        assert no_stage_proc.returncode == 1, no_stage_proc.stdout + no_stage_proc.stderr
        assert "ERR_MISSING_FRONTIER_STAGE_FILE" in no_stage_proc.stderr
        assert "Traceback" not in (no_stage_proc.stdout + no_stage_proc.stderr)
        assert _clone_status() == ""

        stage_dir.mkdir(parents=True, exist_ok=True)
        for fn in (
            "alignment_and_controls_frontier.json",
            "conformal_transport_and_drift_frontier.json",
            "v2_bridge_fixture_frontier.json",
            "adaptive_stego_and_hybrid_bus_frontier.json",
            "peft_lora_rollouts_and_moe_frontier.json",
        ):
            shutil.copy2(clone_dir / "results" / "v2" / "tiers" / fn, stage_dir / fn)
        man_clone_obj = json.loads(c_man_orig.decode("utf-8"))
        # The staged pod telemetry differs from the committed manifest, so the test
        # can tell whether it reaches the merged manifest.
        new_gpu_count = int(man_clone_obj["hardware"]["gpu_count"]) + 6
        new_hf_key = "example-org/new-pod-checkpoint"
        new_hf = dict(man_clone_obj["hf_checkpoints"])
        new_hf[new_hf_key] = new_hf[sorted(new_hf)[0]]

        def _write_stage_telemetry(gpu_count: int, frontier_commit: str, hf_obj: dict) -> None:
            (stage_dir / "hardware_telemetry.json").write_text(
                json.dumps(
                    {
                        "frontier_git_commit": frontier_commit,
                        "hardware": {**man_clone_obj["hardware"], "gpu_count": gpu_count},
                        "dataset_hashes": man_clone_obj["dataset_hashes"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (stage_dir / "hf_checkpoint_provenance.json").write_text(
                json.dumps(hf_obj, indent=2) + "\n",
                encoding="utf-8",
            )

        _write_stage_telemetry(new_gpu_count, man_clone_obj["frontier_git_commit"], new_hf)
        raw_log = (clone_dir / "results" / "v2" / "provenance" / "cloud_pod_run.log").read_text(
            encoding="utf-8"
        )
        (stage_dir / "cloud_pod_run.raw.log").write_text(
            raw_log + "[pod] replay-check appended line\n", encoding="utf-8"
        )

        # Staging refuses to run without the pod telemetry, so a staging commit can
        # never silently keep the previous pod's hardware and checkpoints.
        for tele_name in ("hardware_telemetry.json", "hf_checkpoint_provenance.json"):
            tele_path = stage_dir / tele_name
            tele_bytes = tele_path.read_bytes()
            tele_path.unlink()
            no_tele_proc = subprocess.run(
                stage_cmd, cwd=str(clone_dir), env=clone_env, capture_output=True, text=True, check=False
            )
            tele_path.write_bytes(tele_bytes)
            assert no_tele_proc.returncode == 1, no_tele_proc.stdout + no_tele_proc.stderr
            assert "ERR_MISSING_FRONTIER_STAGE_FILE" in no_tele_proc.stderr
            assert tele_name in no_tele_proc.stderr
            assert _clone_status() == ""

        # With --output-repo-root every staged file goes to that root, none to the checkout
        stage_dest = tmp_path / "stage_out"
        shutil.copytree(clone_dir / "results" / "v2", stage_dest / "results" / "v2")
        # As after a real pod run, the destination's merged file no longer matches its frontier tier input:
        # staging must still finish, because verification belongs to the merge step.
        dest_exp1 = stage_dest / "results" / "v2" / "alignment_and_controls.json"
        dest_exp1_doc = json.loads(dest_exp1.read_text(encoding="utf-8"))
        dest_exp1_doc["provenance"]["frontier_input_sha256"] = "0" * 64
        dest_exp1.write_text(json.dumps(dest_exp1_doc, indent=2) + "\n", encoding="utf-8")
        assert any(
            "ERR_MERGE_INPUT" in e for e in pin_shared.verify_v2_provenance(stage_dest)
        ), "probe setup: destination should fail verification before staging"
        dest_proc = subprocess.run(
            [*stage_cmd, "--output-repo-root", str(stage_dest)],
            cwd=str(clone_dir),
            env=clone_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert dest_proc.returncode == 0, f"staging to output root failed: {dest_proc.stderr}\n{dest_proc.stdout}"
        assert _clone_status() == "", "staging with --output-repo-root must not touch the checkout"
        assert "[pod] replay-check appended line" in (
            stage_dest / "results" / "v2" / "provenance" / "cloud_pod_run.log"
        ).read_text(encoding="utf-8")
        assert (
            json.loads(
                (stage_dest / "results" / "v2" / "provenance" / "manifest.json").read_text(encoding="utf-8")
            )["hardware"]["gpu_count"]
            == new_gpu_count
        )

        stage_proc = subprocess.run(
            stage_cmd,
            cwd=str(clone_dir),
            env=clone_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert stage_proc.returncode == 0, f"--stage-frontier-from-cache failed: {stage_proc.stderr}\n{stage_proc.stdout}"
        assert "staging complete (not yet merged)" in stage_proc.stdout
        assert "results/v2/provenance/manifest.json" in stage_proc.stdout
        assert "merged and verified." not in stage_proc.stdout
        assert "ERR_DIRTY_GIT_TREE" not in (stage_proc.stdout + stage_proc.stderr)
        # Staging itself records the pod telemetry in the tracked manifest
        staged_man = json.loads(c_man.read_text(encoding="utf-8"))
        assert staged_man["hardware"]["gpu_count"] == new_gpu_count
        assert new_hf_key in staged_man["hf_checkpoints"]

        # On the dirty staged clone, --merge-from-tiers --allow-dirty --skip-verify prints honest message
        skip_dest = tmp_path / "skip_verify_out"
        shutil.copytree(clone_dir / "results" / "v2", skip_dest / "results" / "v2")
        skip_proc = subprocess.run(
            [
                "/bin/bash",
                str(clone_dir / "scripts" / "run_cloud_pod_suite.sh"),
                "--merge-from-tiers",
                "--allow-dirty",
                "--skip-verify",
                "--output-repo-root",
                str(skip_dest),
            ],
            cwd=str(clone_dir),
            env=clone_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert skip_proc.returncode == 0, f"--skip-verify run failed: {skip_proc.stderr}\n{skip_proc.stdout}"
        assert "verification skipped (--skip-verify)" in skip_proc.stdout
        assert "merged and verified." not in skip_proc.stdout

        # Commit staged frontier inputs in clone, then run clean --merge-from-tiers
        subprocess.run(
            [
                "git",
                "-C",
                str(clone_dir),
                "add",
                "results/v2",
            ],
            env=git_env,
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(clone_dir), "commit", "-q", "-m", "stage updated frontier log"],
            env=git_env,
            check=True,
        )
        assert _clone_status() == ""
        # From here on the ignored stage directory must not matter. Leave a stale one
        # behind that names another GPU count and another pod commit; merge, gates and --check must ignore it.
        _write_stage_telemetry(new_gpu_count + 91, "1" * 40, dict(man_clone_obj["hf_checkpoints"]))
        clean_merge_proc = subprocess.run(
            [
                "/bin/bash",
                str(clone_dir / "scripts" / "run_cloud_pod_suite.sh"),
                "--merge-from-tiers",
            ],
            cwd=str(clone_dir),
            env=clone_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert clean_merge_proc.returncode == 0, (
            f"clean --merge-from-tiers failed: {clean_merge_proc.stderr}\n{clean_merge_proc.stdout}"
        )
        assert "complete: frontier artifacts merged and verified." in clean_merge_proc.stdout
        assert pin_shared.verify_v2_provenance(clone_dir) == []
        assert refresh_mod.check_manifest_parity(clone_dir) == []
        merged_man = json.loads(c_man.read_text(encoding="utf-8"))
        assert merged_man["hardware"]["gpu_count"] == new_gpu_count
        assert new_hf_key in merged_man["hf_checkpoints"]
        merged_man_bytes = c_man.read_bytes()
        refresh_proc = subprocess.run(
            [
                "/bin/bash",
                str(clone_dir / "scripts" / "run_cloud_pod_suite.sh"),
                "--refresh-manifest",
            ],
            cwd=str(clone_dir),
            env=clone_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert refresh_proc.returncode == 0, f"--refresh-manifest failed: {refresh_proc.stderr}\n{refresh_proc.stdout}"
        assert c_man.read_bytes() == merged_man_bytes
        shutil.rmtree(stage_dir)
        assert refresh_mod.check_manifest_parity(clone_dir) == []


def test_no_git_commit_resolution_ignored_stage_dir_and_gate_wiring(
    tmp_path: Path,
) -> None:
    """Manifest commit fields never fall back to HEAD while merged
    artifacts record a commit (exported tree, shallow clone); the ignored frontier_stage directory is
    read only on request; gates 9 and 10 both call the parity check; tier input paths are direct
    ``.json`` children of ``results/v2/tiers/``; a full pod run ends with staging; and the parity check
    reports malformed input as an error instead of raising.
    """
    import json

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_wiring_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    refresh_mod = _load_source_module(
        "_refresh_v2_manifest_wiring_test", REPO_ROOT / "tools" / "refresh_v2_manifest.py"
    )
    v2_src = REPO_ROOT / "results" / "v2"

    # Tier path rule: exactly results/v2/tiers/<name>.json
    assert pin_shared.is_valid_tier_input_rel_path(Path("results/v2/tiers/x_local.json"))
    for bad_rel in (
        "results/v2/tiers/sub/x_local.json",
        "results/v2/tiers/x_local.txt",
        "results/v2/tiers/x_local",
        "results/v2/x_local.json",
        "results/v2/tiers/../tiers/x_local.json",
        "/results/v2/tiers/x_local.json",
    ):
        assert not pin_shared.is_valid_tier_input_rel_path(Path(bad_rel)), bad_rel

    # Gate wiring: gates 9 and 10 must each report what check_manifest_parity returns
    wiring_root = tmp_path / "gate_wiring"
    shutil.copytree(v2_src, wiring_root / "results" / "v2")
    for mod_name, tool_name, fn_name in (
        ("_check_paper_pins_wiring_test", "check_paper_pins.py", "check_paper_repo"),
        ("_check_report_pins_wiring_test", "check_report_pins.py", "check_repo"),
    ):
        gate_mod = _load_source_module(mod_name, REPO_ROOT / "tools" / tool_name)
        gate_mod.check_manifest_parity = lambda _root: ["ERR_SENTINEL_PARITY_CALLED"]
        gate_out = getattr(gate_mod, fn_name)(wiring_root)
        gate_errs = gate_out[0] if isinstance(gate_out, tuple) else gate_out
        assert "ERR_SENTINEL_PARITY_CALLED" in gate_errs, f"{tool_name} does not call check_manifest_parity"

    # Pod script: a full run ends with staging; merging happens only under --merge-from-tiers
    script_lines = [
        ln.strip()
        for ln in (REPO_ROOT / "scripts" / "run_cloud_pod_suite.sh").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert script_lines[-1] == 'stage_frontier_outputs_locally "$REPO_ROOT"'
    merge_calls = [
        i
        for i, ln in enumerate(script_lines)
        if ln.startswith("merge_from_tiers_locally") and not ln.startswith("merge_from_tiers_locally()")
    ]
    assert len(merge_calls) == 1, merge_calls
    assert script_lines[merge_calls[0] - 1] == 'if [ "$MERGE_FROM_TIERS" -eq 1 ]; then'

    # Synthetic probe whose merged files record two commits, so the result never depends on
    # which commits the live results happen to record.
    older_sha = "1" * 40
    newer_sha = "f" * 40
    head_sha = "c" * 40
    probe = tmp_path / "two_merge_commits"
    shutil.copytree(v2_src, probe / "results" / "v2")
    merged_names = sorted(pin_shared.MERGED_V2_ARTIFACT_NAMES)
    for idx, name in enumerate(merged_names):
        mf = probe / "results" / "v2" / name
        doc = json.loads(mf.read_text(encoding="utf-8"))
        doc["provenance"]["git_commit"] = older_sha if idx == 0 else newer_sha
        mf.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    man_p = probe / "results" / "v2" / "provenance" / "manifest.json"
    disk_tier_commits = {
        key: json.loads(man_p.read_text(encoding="utf-8"))[key]
        for key in ("local_git_commit", "frontier_git_commit")
    }
    for tier_file in ("alignment_and_controls_local.json", "alignment_and_controls_frontier.json"):
        tf = probe / "results" / "v2" / "tiers" / tier_file
        tdoc = json.loads(tf.read_text(encoding="utf-8"))
        tdoc["provenance"]["git_commit"] = "a" * 40
        tf.write_text(json.dumps(tdoc, indent=2) + "\n", encoding="utf-8")

    def _write_manifest_with(top_commit: str) -> None:
        man_obj = refresh_mod.build_manifest(probe, git_commit_override=newer_sha)
        man_obj["git_commit"] = top_commit
        man_p.write_text(refresh_mod.render_manifest_text(man_obj), encoding="utf-8")

    saved = (refresh_mod._git_dir_for, refresh_mod._git_is_ancestor, refresh_mod._git_head_sha)

    def _head_must_not_be_used(_root: Path) -> str:
        raise AssertionError("HEAD consulted although merged artifacts record commits")

    try:
        # (a) exported tree: no git metadata at all
        refresh_mod._git_dir_for = lambda _r: None
        refresh_mod._git_head_sha = _head_must_not_be_used
        for kept in (newer_sha, older_sha):
            _write_manifest_with(kept)
            built_no_git = refresh_mod.build_manifest(probe)
            assert built_no_git["git_commit"] == kept
            for key, disk_value in disk_tier_commits.items():
                assert built_no_git[key] == disk_value, key
            assert refresh_mod.check_manifest_parity(probe) == []
        _write_manifest_with("0" * 40)
        with pytest.raises(RuntimeError, match="ERR_INDETERMINATE_MANIFEST_COMMIT"):
            refresh_mod.build_manifest(probe)
        indeterminate = refresh_mod.check_manifest_parity(probe)
        assert len(indeterminate) == 1 and "ERR_INDETERMINATE_MANIFEST_COMMIT" in indeterminate[0], indeterminate

        # (b) shallow clone: git present, ancestry undecidable, HEAD is some third commit
        refresh_mod._git_dir_for = lambda _r: tmp_path
        refresh_mod._git_is_ancestor = lambda _g, _old, _new: False
        refresh_mod._git_head_sha = lambda _r: head_sha
        _write_manifest_with(newer_sha)
        assert refresh_mod.build_manifest(probe)["git_commit"] == newer_sha
        assert refresh_mod.check_manifest_parity(probe) == []

        # (c) full history: ancestry decides, so a manifest that names the older merge commit is drift
        refresh_mod._git_is_ancestor = lambda _g, old, new: (old == older_sha and new == newer_sha)
        _write_manifest_with(older_sha)
        assert refresh_mod.build_manifest(probe)["git_commit"] == newer_sha
        assert any("ERR_MANIFEST_DRIFT" in e for e in refresh_mod.check_manifest_parity(probe))

        # (d) no merged artifact records a commit: HEAD is the only source left
        for name in merged_names:
            mf = probe / "results" / "v2" / name
            doc = json.loads(mf.read_text(encoding="utf-8"))
            doc["provenance"]["git_commit"] = None
            mf.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        assert refresh_mod.build_manifest(probe)["git_commit"] == head_sha
    finally:
        refresh_mod._git_dir_for, refresh_mod._git_is_ancestor, refresh_mod._git_head_sha = saved

    # An ignored frontier_stage directory is not read unless --stage-dir names it
    stage_probe = tmp_path / "stage_dir_probe"
    shutil.copytree(v2_src, stage_probe / "results" / "v2")
    disk_man = json.loads(
        (stage_probe / "results" / "v2" / "provenance" / "manifest.json").read_text(encoding="utf-8")
    )
    stale_stage = stage_probe / "experiments" / "v2" / ".cache" / "frontier_stage"
    stale_stage.mkdir(parents=True)
    other_gpu_count = int(disk_man["hardware"]["gpu_count"]) + 6

    def _write_stale(frontier_commit: str) -> None:
        (stale_stage / "hardware_telemetry.json").write_text(
            json.dumps(
                {
                    "frontier_git_commit": frontier_commit,
                    "hardware": {**disk_man["hardware"], "gpu_count": other_gpu_count},
                    "dataset_hashes": {"openai/gsm8k": "0" * 64},
                }
            ),
            encoding="utf-8",
        )
        (stale_stage / "hf_checkpoint_provenance.json").write_text(
            json.dumps(disk_man["hf_checkpoints"]), encoding="utf-8"
        )

    saved_dir = refresh_mod._git_dir_for
    refresh_mod._git_dir_for = lambda _r: None
    try:
        _write_stale("1" * 40)
        assert refresh_mod.check_manifest_parity(stage_probe) == []
        assert refresh_mod.build_manifest(stage_probe)["hardware"] == disk_man["hardware"]
        with pytest.raises(ValueError, match="ERR_FRONTIER_COMMIT_MISMATCH"):
            refresh_mod.build_manifest(stage_probe, stage_dir=stale_stage)
        _write_stale(disk_man["frontier_git_commit"])
        explicit = refresh_mod.build_manifest(stage_probe, stage_dir=stale_stage)
        assert explicit["hardware"]["gpu_count"] == other_gpu_count
        # telemetry dataset hashes never reach the manifest: the gate compares against merged artifacts only
        assert explicit["dataset_hashes"] == disk_man["dataset_hashes"]

        # A named stage directory that is absent or lacks one of its two files is an error: without
        # one, the values of the manifest on disk would be kept and nothing would say so.
        for lost in ("hf_checkpoint_provenance.json", "hardware_telemetry.json"):
            _write_stale(disk_man["frontier_git_commit"])
            (stale_stage / lost).unlink()
            with pytest.raises(FileNotFoundError, match=f"ERR_MISSING_FRONTIER_STAGE_FILE.*{lost}"):
                refresh_mod.build_manifest(stage_probe, stage_dir=stale_stage)
        with pytest.raises(FileNotFoundError, match="ERR_MISSING_FRONTIER_STAGE_FILE"):
            refresh_mod.build_manifest(stage_probe, stage_dir=tmp_path / "no_such_stage")

        # Malformed exp4 input is reported by the parity check, never raised through gates 9 and 10
        exp4_p = stage_probe / "results" / "v2" / "peft_lora_rollouts_and_moe.json"
        exp4_orig = exp4_p.read_bytes()
        exp4_doc = json.loads(exp4_orig.decode("utf-8"))
        exp4_doc["coconut_peft_lora"]["models"] = [
            m for m in exp4_doc["coconut_peft_lora"]["models"] if m["model_id"] != "Qwen/Qwen3-14B"
        ]
        exp4_p.write_text(json.dumps(exp4_doc, indent=2) + "\n", encoding="utf-8")
        no_q14 = refresh_mod.check_manifest_parity(stage_probe)
        assert len(no_q14) == 1 and "ERR_MISSING_EXP4_MODEL_RECORD" in no_q14[0], no_q14
        exp4_doc["coconut_peft_lora"] = None
        exp4_p.write_text(json.dumps(exp4_doc, indent=2) + "\n", encoding="utf-8")
        wrong_type = refresh_mod.check_manifest_parity(stage_probe)
        assert len(wrong_type) == 1 and wrong_type[0].startswith("ERR_MANIFEST_DRIFT"), wrong_type
        exp4_p.write_bytes(exp4_orig)
        assert refresh_mod.check_manifest_parity(stage_probe) == []
    finally:
        refresh_mod._git_dir_for = saved_dir


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
