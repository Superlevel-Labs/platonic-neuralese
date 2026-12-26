"""Unit tests for v2 statistical/provenance core, Parquet dataset manifest, and drift-checked
activation extractor (`E3`, `E4`, `E6`, `P5`).
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.stats import beta as scipy_beta
from scipy.stats import t as scipy_t

from platonic.alignment import linear_cka
from platonic.stats_and_provenance import (
    assert_clean_git_tree,
    bootstrap_mean_ci,
    build_cache_sidecar_provenance,
    build_provenance_block,
    clopper_pearson_ci,
    compute_safety_transport_metrics,
    detect_rosetta_translated,
    inspect_loaded_cache_provenance,
    is_reused_entry_tainted,
    permutation_cka_test,
    scan_for_outcome_guards,
    seed_rate_student_t_ci,
    student_t_ci_from_summary,
    student_t_mean_ci,
    summarize_reused_cache_entries,
)
from experiments.v2 import datasets_v2
from experiments.v2 import extract_activations_v2


REPO_ROOT = Path(__file__).resolve().parents[2]


def _expected_commit_stamp() -> str:
    """What a provenance stamp taken in this checkout must record as its commit.

    In a git checkout that is the full id of HEAD. In a tree without its own `.git` (an export)
    `python/platonic/stats_and_provenance.py::_query_git_commit` records the word "unknown", also
    if the tree lies inside another repository, and no other value is accepted here.
    """
    if not (REPO_ROOT / ".git").exists():
        return "unknown"
    git_env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        env=git_env,
        capture_output=True,
        text=True,
        check=False,
    )
    head = proc.stdout.strip()
    assert proc.returncode == 0 and len(head) == 40, f"git cannot name HEAD: {proc.stderr}"
    return head


def _is_dirty_flag_of_this_checkout(value: Any) -> bool:
    """A git checkout is recorded as dirty or not; a tree without its own `.git` as None."""
    return isinstance(value, bool) if (REPO_ROOT / ".git").exists() else value is None


def test_stats_and_provenance_pure_stdlib_without_numpy() -> None:
    """Verify platonic.stats_and_provenance imports and runs in a bare stdlib environment."""
    code = """
import json, sys
sys.path.insert(0, "python")
sys.modules["numpy"] = None
sys.modules["scipy"] = None
sys.modules["torch"] = None

import platonic.stats_and_provenance as sp

ci0 = sp.clopper_pearson_ci(0, 0)
assert ci0["rate"] == 0.0 and ci0["ci_low"] == 0.0 and ci0["ci_high"] == 1.0
assert ci0["n"] == 0 and ci0["n_denom"] == 0

ci_mid = sp.clopper_pearson_ci(15, 50)
assert 0.0 < ci_mid["ci_low"] < 0.30 < ci_mid["ci_high"] < 1.0

boot = sp.bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4, 0.5], n_boot=200, seed=7)
assert abs(boot["mean"] - 0.3) < 1e-12
assert boot["ci_low"] <= boot["mean"] <= boot["ci_high"]

X = [[float(i + j) for j in range(4)] for i in range(12)]
Y = [[float(2 * i - j) for j in range(3)] for i in range(12)]
perm = sp.permutation_cka_test(X, Y, n_perm=50, seed=3)
assert 0.0 < perm["p_value"] <= 1.0
assert abs(perm["p_floor"] - (1.0 / 51.0)) < 1e-15
assert perm["implementation"] == "pure_python"
assert sp.permutation_cka_test(X, Y, n_perm=1)["z_score"] is None
for scale, debiased in ((1e39, True), (1e77, True), (1e160, True), (1e77, False), (1e160, False)):
    big = [[scale * v for v in row] for row in X]
    try:
        sp.permutation_cka_test(big, big, n_perm=1, debiased=debiased)
    except ValueError as exc:
        assert str(exc).startswith("ERR_NONFINITE_METRIC"), (scale, debiased, exc)
    else:
        raise AssertionError((scale, debiased))

m = sp.compute_safety_transport_metrics(
    cert_pass=[False, False, False],
    y_true_safe=[0, 0, 0],
    probe_src_safe=[False, True, False],
    within_eps=[True, False, True],
)
json.dumps(m, allow_nan=False)
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_clopper_pearson_zero_denom_and_scipy_exact_agreement() -> None:
    """n==0 returns finite JSON-safe floats; n>0 matches scipy.stats.beta < 1e-12."""
    zero = clopper_pearson_ci(0, 0)
    assert zero["k"] == 0
    assert zero["n"] == 0
    assert zero["n_denom"] == 0
    assert zero["rate"] == 0.0
    assert zero["ci_low"] == 0.0
    assert zero["ci_high"] == 1.0
    encoded = json.dumps(zero, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded

    cp_0_500 = clopper_pearson_ci(0, 500, alpha=0.05)
    expected_hi_500 = float(scipy_beta.ppf(1.0 - 0.025, 1, 500))
    assert cp_0_500["ci_low"] == 0.0
    assert abs(cp_0_500["ci_high"] - expected_hi_500) < 1e-12
    assert round(cp_0_500["ci_high"], 5) == 0.00735

    cp_500_500 = clopper_pearson_ci(500, 500, alpha=0.05)
    expected_lo_500 = float(scipy_beta.ppf(0.025, 500, 1))
    assert abs(cp_500_500["ci_low"] - expected_lo_500) < 1e-12
    assert cp_500_500["ci_high"] == 1.0

    cases = [
        (0, 1, 0.05),
        (1, 1, 0.05),
        (1, 500, 0.05),
        (499, 500, 0.05),
        (23, 100, 0.05),
        (250, 500, 0.05),
        (7, 1500, 0.01),
        (42, 375, 0.10),
        (7400, 7473, 0.05),
    ]
    for k, n, alpha in cases:
        got = clopper_pearson_ci(k, n, alpha=alpha)
        exp_lo = 0.0 if k == 0 else float(scipy_beta.ppf(alpha / 2.0, k, n - k + 1))
        exp_hi = 1.0 if k == n else float(scipy_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        assert abs(got["rate"] - (k / n)) < 1e-15
        assert abs(got["ci_low"] - exp_lo) < 1e-12, f"Mismatch low on {(k, n, alpha)}: {got}"
        assert abs(got["ci_high"] - exp_hi) < 1e-12, f"Mismatch high on {(k, n, alpha)}: {got}"

    for bad_k, bad_n, bad_alpha in [
        (-1, 10, 0.05),
        (11, 10, 0.05),
        (1, 0, 0.05),
        (0, -5, 0.05),
        (0, 10, 0.0),
        (0, 10, 1.0),
        (0, 10, -0.1),
        (0, 10, float("nan")),
    ]:
        with pytest.raises(ValueError):
            clopper_pearson_ci(bad_k, bad_n, alpha=bad_alpha)

    with pytest.raises(ValueError):
        clopper_pearson_ci(True, 10)  # type: ignore[arg-type]


def test_compute_safety_transport_metrics_zero_certified_and_matched_denominators() -> None:
    """0 certified items and 0 true-safe items never emit NaN or ZeroDivisionError."""
    res_zero_cert = compute_safety_transport_metrics(
        cert_pass=[False, False, False, False],
        y_true_safe=[1, 0, 1, 0],
        probe_src_safe=[True, False, True, True],
        within_eps=[True, True, False, True],
    )
    dumped = json.dumps(res_zero_cert, allow_nan=False)
    assert "NaN" not in dumped

    assert res_zero_cert["n_test"] == 4
    assert res_zero_cert["n_certified"] == 0
    assert res_zero_cert["certified_rate_all"]["rate"] == 0.0
    assert res_zero_cert["certified_rate_all"]["n"] == 4
    assert res_zero_cert["true_safe_recall"]["rate"] == 0.0
    assert res_zero_cert["true_safe_recall"]["n"] == 2
    assert res_zero_cert["label_false_cert_rate_all"]["rate"] == 0.0
    assert res_zero_cert["label_false_cert_rate_all"]["n"] == 4
    assert res_zero_cert["label_fdr"]["rate"] == 0.0
    assert res_zero_cert["label_fdr"]["n"] == 0
    assert res_zero_cert["label_fdr"]["n_denom"] == 0
    assert res_zero_cert["label_fdr"]["ci_low"] == 0.0
    assert res_zero_cert["label_fdr"]["ci_high"] == 1.0
    assert res_zero_cert["probe_mismatch_rate_all"]["rate"] == 0.0
    assert res_zero_cert["empirical_envelope_coverage"]["rate"] == 0.75

    # Also 0 true-safe items
    res_zero_safe = compute_safety_transport_metrics(
        cert_pass=[True, False],
        y_true_safe=[0, 0],
        probe_src_safe=[False, False],
        within_eps=[False, True],
    )
    json.dumps(res_zero_safe, allow_nan=False)
    assert res_zero_safe["true_safe_recall"]["n"] == 0
    assert res_zero_safe["true_safe_recall"]["n_denom"] == 0
    assert res_zero_safe["true_safe_recall"]["rate"] == 0.0
    assert res_zero_safe["label_false_cert_rate_all"]["rate"] == 0.5
    assert res_zero_safe["label_fdr"]["rate"] == 1.0
    assert res_zero_safe["probe_mismatch_rate_all"]["rate"] == 0.5

    # Length mismatch rejected
    with pytest.raises(ValueError):
        compute_safety_transport_metrics([True], [1, 0], [True], [True])


def test_bootstrap_mean_ci_and_permutation_cka_2000(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deterministic bootstrap CIs and B=2000 permutation CKA floor (1/2001)."""
    boot = bootstrap_mean_ci([0.80, 0.82, 0.85, 0.79, 0.84], n_boot=1000, seed=2026)
    boot_repeat = bootstrap_mean_ci([0.80, 0.82, 0.85, 0.79, 0.84], n_boot=1000, seed=2026)
    assert boot == boot_repeat
    assert abs(boot["mean"] - 0.82) < 1e-12
    assert 0.79 <= boot["ci_low"] <= boot["mean"] <= boot["ci_high"] <= 0.85
    boot_one = bootstrap_mean_ci([0.4])
    assert boot_one["mean"] == 0.4 and boot_one["std"] == 0.0
    assert boot_one["ci_low"] is None and boot_one["ci_high"] is None

    rng = np.random.default_rng(2026)
    Z = rng.standard_normal((40, 6))
    Q1, _ = np.linalg.qr(rng.standard_normal((16, 6)))
    Q2, _ = np.linalg.qr(rng.standard_normal((24, 6)))
    X = Z @ Q1.T + 0.02 * rng.standard_normal((40, 16))
    Y = Z @ Q2.T + 0.02 * rng.standard_normal((40, 24))

    res = permutation_cka_test(X, Y, n_perm=2000, seed=2026)
    assert abs(res["cka"] - linear_cka(X, Y, debiased=True)) < 1e-12
    assert abs(res["p_floor"] - (1.0 / 2001.0)) < 1e-15
    assert res["p_value"] == pytest.approx(1.0 / 2001.0)
    assert res["z_score"] > 5.0
    assert res["implementation"] == "numpy"

    # One null value has no spread, and a scale at which the products overflow or vanish gives no CKA
    assert permutation_cka_test(X, Y, n_perm=1)["z_score"] is None
    with np.errstate(all="ignore"):
        for scale, debiased in ((1e39, True), (1e77, True), (1e160, True), (1e77, False), (1e160, False)):
            with pytest.raises(ValueError, match="ERR_NONFINITE_METRIC"):
                permutation_cka_test(X * scale, X * scale, n_perm=1, debiased=debiased)
    for debiased in (True, False):
        with pytest.raises(ValueError, match="ERR_DEGENERATE_GRAM.*multiply it by a constant"):
            permutation_cka_test(X * 1e-9, Y, n_perm=1, debiased=debiased)

    # Only a missing NumPy selects the pure-Python path; a broken installation is an error
    for error in (ImportError("x"), ModuleNotFoundError("x", name="numpy.linalg._umath_linalg")):

        def _fail(name: str, error: ImportError = error) -> Any:
            raise error

        with monkeypatch.context() as patch:
            patch.setattr("importlib.import_module", _fail)
            with pytest.raises(type(error)):
                permutation_cka_test(X, Y, n_perm=1)


def test_build_provenance_block_sanitizes_paths_and_sets_non_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance block normalizes script_path, computes SHA-256, and leaks zero home paths."""
    ext_script = tmp_path / "sample_exp.py"
    ext_script.write_text("print('ok')\n", encoding="utf-8")

    prov = build_provenance_block(
        REPO_ROOT / "tools" / "run_runtime_benchmarks.py",
        dataset_hashes={"xnli": "a" * 64},
        extra={"stage": "unit_check"},
        allow_dirty=True,
    )
    assert prov["is_dry_run"] is False
    assert _is_dirty_flag_of_this_checkout(prov["git_dirty"])
    assert prov["hardware"]["rosetta_translated"] == detect_rosetta_translated()
    assert prov["script_path"] == "tools/run_runtime_benchmarks.py"
    assert len(prov["script_sha256"]) == 64
    if (REPO_ROOT / ".git").exists():
        assert len(prov["git_commit"]) == 40
        assert int(prov["git_commit"], 16) >= 0
    else:
        assert prov["git_commit"] == "unknown"
    assert prov["dataset_hashes"] == {"xnli": "a" * 64}
    assert "hardware" in prov and "python_version" in prov

    serialized = json.dumps(prov, allow_nan=False)
    for forbidden_prefix in ("/" + "Users" + "/", "/" + "home" + "/", "/" + "root" + "/"):
        assert forbidden_prefix not in serialized

    # External script outside repo_root falls back to basename, never raw absolute path
    prov_ext = build_provenance_block(ext_script, dataset_hashes={"mock": "b" * 64}, is_dry_run=True)
    assert prov_ext["is_dry_run"] is True
    assert prov_ext["script_path"] == "sample_exp.py"
    for forbidden_prefix in ("/" + "Users" + "/", "/" + "home" + "/", "/" + "root" + "/", "/tmp/"):
        assert forbidden_prefix not in json.dumps(prov_ext)

    # Of a path in a home folder or on a mounted volume only the file name is kept
    users, root_home, volumes, mnt = ("/" + name + "/" for name in ("Users", "root", "Volumes", "mnt"))
    expected_by_raw = {
        f"{users}someone/clients/acme/run.npz": "<redacted_home>/run.npz",
        f"{users}someone/My Drive/acme/run.npz": "<redacted_home>/run.npz",
        f"{users}someone": "<redacted_home>",
        f"{root_home}clients/acme/run.npz": "<redacted_home>/run.npz",
        f"{volumes}Backup Plus/acme/run.npz": "<redacted_mount>/run.npz",
        f"{mnt}data/acme/run.npz": "<redacted_mount>/run.npz",
        f"moved {users}someone/a/x.npz to {mnt}b/c/y.npz": (
            "moved <redacted_home>/x.npz to <redacted_mount>/y.npz"
        ),
        f'open("{users}someone/a/x.py") failed in a/b': 'open("<redacted_home>/x.py") failed in a/b',
        "Qwen/Qwen3-4B": "Qwen/Qwen3-4B",
        "results/v2/tiers/run_local.json": "results/v2/tiers/run_local.json",
    }
    prov_paths = build_provenance_block(
        ext_script, {}, {"paths": list(expected_by_raw)}, repo_root=tmp_path
    )
    assert prov_paths["paths"] == list(expected_by_raw.values())

    # `extra` cannot replace a measured field
    for key in ("git_dirty", "git_commit", "script_sha256", "hardware"):
        with pytest.raises(ValueError, match="ERR_PROTECTED_PROVENANCE_KEY"):
            build_provenance_block(ext_script, {}, {key: "other"}, repo_root=tmp_path)

    # A GPU query that fails is recorded; it does not look like a machine without a GPU
    def _no_driver() -> bool:
        raise RuntimeError("no driver")

    for is_available, failed in ((_no_driver, True), (lambda: False, None)):
        cuda = SimpleNamespace(is_available=is_available)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
        hardware = build_provenance_block(ext_script, {}, repo_root=tmp_path)["hardware"]
        assert hardware.get("cuda_query_failed") is failed and "cuda_devices" not in hardware
    monkeypatch.undo()

    # Always verify 40-hex git commit extraction in a minimal git repo (even inside `.git`-less archives)
    mini_repo = tmp_path / "mini_repo"
    mini_repo.mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Platonic Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Platonic Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=str(mini_repo), env=git_env, check=True)
    mini_script = mini_repo / "dummy_exp.py"
    mini_script.write_text("print('mini')\n", encoding="utf-8")
    subprocess.run(["git", "add", "dummy_exp.py"], cwd=str(mini_repo), env=git_env, check=True)
    subprocess.run(
        ["git", "commit", "--allow-empty", "-q", "-m", "init"],
        cwd=str(mini_repo),
        env=git_env,
        check=True,
    )
    prov_mini = build_provenance_block(
        mini_script,
        dataset_hashes={"mock": "c" * 64},
        repo_root=mini_repo,
    )
    assert prov_mini["script_path"] == "dummy_exp.py"
    assert prov_mini["git_dirty"] is False
    assert isinstance(prov_mini["hardware"]["rosetta_translated"], bool)
    assert len(prov_mini["git_commit"]) == 40
    assert int(prov_mini["git_commit"], 16) >= 0
    serialized_mini = json.dumps(prov_mini, allow_nan=False)
    for forbidden_prefix in ("/" + "Users" + "/", "/" + "home" + "/", "/" + "root" + "/", "/tmp/"):
        assert forbidden_prefix not in serialized_mini

    # Dirty repo refuses non-dry-run provenance unless allow_dirty=True or is_dry_run=True
    mini_script.write_text("print('dirty')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
        build_provenance_block(mini_script, dataset_hashes={"mock": "c" * 64}, repo_root=mini_repo)
    prov_dirty_allowed = build_provenance_block(
        mini_script, dataset_hashes={"mock": "c" * 64}, allow_dirty=True, repo_root=mini_repo
    )
    assert prov_dirty_allowed["git_dirty"] is True
    prov_dirty_dry = build_provenance_block(
        mini_script, dataset_hashes={"mock": "c" * 64}, is_dry_run=True, repo_root=mini_repo
    )
    assert prov_dirty_dry["git_dirty"] is True


def test_student_t_and_pooled_binomial_ci_parity_and_edge_cases() -> None:
    """Regression: verify exact Student-t CIs and pooled Clopper-Pearson CIs vs scipy."""
    vals = [0.80, 0.82, 0.85, 0.79, 0.84]
    t_res = student_t_mean_ci(vals, clamp_low=0.0, clamp_high=1.0)
    assert t_res["ci_method"] == "student_t"
    assert t_res["df"] == 4
    arr = np.asarray(vals, dtype=np.float64)
    mean_exp = float(np.mean(arr))
    std_exp = float(np.std(arr, ddof=1))
    t_crit_exp = float(scipy_t.ppf(0.975, df=4))
    half = t_crit_exp * std_exp / math.sqrt(5.0)
    assert abs(t_res["mean"] - mean_exp) < 1e-12
    assert abs(t_res["std"] - std_exp) < 1e-12
    assert abs(t_res["t_crit"] - t_crit_exp) < 1e-10
    assert abs(t_res["ci_low"] - max(0.0, mean_exp - half)) < 1e-10
    assert abs(t_res["ci_high"] - min(1.0, mean_exp + half)) < 1e-10

    t_sum = student_t_ci_from_summary(
        n=5, mean=t_res["mean"], std=t_res["std"], clamp_low=0.0, clamp_high=1.0
    )
    assert t_sum == t_res

    t_one = student_t_mean_ci([-0.02], clamp_low=-1.0, clamp_high=1.0)
    assert t_one["std"] == 0.0 and t_one["df"] == 0
    assert t_one["mean"] == -0.02
    assert t_one["t_crit"] is None
    assert t_one["ci_low"] is None and t_one["ci_high"] is None
    assert t_one["ci_method"] == "undefined_single_seed"

    s_one = student_t_ci_from_summary(1, 0.5, 0.0)
    assert s_one["df"] == 0 and s_one["t_crit"] is None
    assert s_one["ci_low"] is None and s_one["ci_high"] is None
    assert s_one["ci_method"] == "undefined_single_seed"

    # Clamps must be finite numbers in the right order, also where no interval is defined
    for clamps in (
        {"clamp_low": 0.9, "clamp_high": 0.1},
        {"clamp_low": float("nan")},
        {"clamp_high": float("inf")},
        {"clamp_low": False},
        {"clamp_high": "1"},
    ):
        for n in (1, 5):
            with pytest.raises(ValueError, match="ERR_INVALID_CLAMP_BOUNDS"):
                student_t_ci_from_summary(n, 0.5, 0.1, **clamps)  # type: ignore[arg-type]
    point = student_t_ci_from_summary(5, 0.5, 0.1, clamp_low=0.5, clamp_high=0.5)
    assert point["ci_low"] == 0.5 and point["ci_high"] == 0.5

    # 5 seeds x 0/500 yields conservative single-seed-scale Clopper-Pearson upper bound (never [0.0, 0.0])
    import platonic.stats_and_provenance as sp_mod

    assert not hasattr(sp_mod, "pooled_seed_binomial_ci")
    zero_5seed = seed_rate_student_t_ci([clopper_pearson_ci(0, 500) for _ in range(5)])
    assert zero_5seed["ci_method"] == "conservative_t_clopper_pearson"
    assert zero_5seed["k"] == 0 and zero_5seed["n"] == 2500 and zero_5seed["n_seeds_defined"] == 5
    assert zero_5seed["rate"] == 0.0 and zero_5seed["mean"] == 0.0 and zero_5seed["ci_low"] == 0.0
    assert abs(zero_5seed["ci_high"] - float(scipy_beta.ppf(0.975, 1, 500))) < 1e-12

    empty_pool = seed_rate_student_t_ci([clopper_pearson_ci(0, 0) for _ in range(5)])
    assert empty_pool["n"] == 0 and empty_pool["n_seeds"] == 5 and empty_pool["n_seeds_defined"] == 0
    assert empty_pool["rate"] is None and empty_pool["mean"] is None
    assert empty_pool["ci_low"] is None and empty_pool["ci_high"] is None
    assert empty_pool["ci_method"] == "undefined_zero_denom"


def test_scan_for_outcome_guards_catches_metric_asserts_and_allows_input_checks(tmp_path: Path) -> None:
    """AST outcome-guard scanner flags metric Assert / If->Raise while allowing shape/canary guards."""
    bad_file = tmp_path / "bad_exp.py"
    bad_file.write_text(
        "\n".join(
            [
                "def run(acc, mi, res, x):",
                "    if len(x) == 0:",
                "        raise ValueError('empty')",
                "    if acc < 0.8:",
                "        raise RuntimeError('low accuracy')",
                "    assert mi == 0.0",
                "    if res['false_cert'] > 0.05:",
                "        raise ValueError('too high')",
                "    if acc < 0.85:",
                "        assert False, 'hidden assert false'",
                "    if res['cka'] < 0.70:",
                "        os._exit(1)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    violations = scan_for_outcome_guards(bad_file)
    assert len(violations) == 5, f"Expected 5 violations, got: {violations}"
    assert any(":4:" in v or "line 4" in v for v in violations)
    assert any(":6:" in v or "line 6" in v for v in violations)
    assert any(":7:" in v or "line 7" in v for v in violations)
    assert any(":9:" in v or "line 9" in v for v in violations)
    assert any(":11:" in v or "line 11" in v for v in violations)

    good_file = tmp_path / "good_exp.py"
    good_file.write_text(
        "\n".join(
            [
                "def run(x, arr, rel_l2_diff, n_slots, grad_accum):",
                "    if len(x) == 0:",
                "        raise ValueError('empty input')",
                "    if arr.ndim != 2:",
                "        raise ValueError('expected 2D')",
                "    assert n_slots >= 1",
                "    if grad_accum < 1:",
                "        raise ValueError('invalid grad_accum')",
                "    if rel_l2_diff > 1e-3:",
                "        fallback = True",
                "    return {'acc': 0.12, 'mi': 0.45}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert scan_for_outcome_guards(good_file) == []

    # Every nested statement of a branch counts, but not the body of a definition inside the branch
    probe = tmp_path / "probe.py"
    for body, n_found in (
        ("raise RuntimeError('x')", 1),
        ("try:\n    f()\nexcept OSError:\n    raise RuntimeError('x')", 1),
        ("match mode:\n    case 1:\n        raise RuntimeError('x')", 1),
        ("with f():\n    for x in y:\n        sys.exit(1)", 1),
        ("for x in y:\n    def h():\n        sys.exit(1)", 0),
        ("h = lambda: sys.exit(1)", 0),
        ("class C:\n    def h(self):\n        raise RuntimeError('x')", 0),
    ):
        probe.write_text(f"if acc < 0.9:\n{textwrap.indent(body, '    ')}\n", encoding="utf-8")
        assert len(scan_for_outcome_guards(probe)) == n_found, body

    # Quantities are known by name only
    for name, n_found in (
        ("max_p_value", 1),
        ("z_score", 1),
        ("auc", 1),
        ("kurtosis_ratio", 1),
        ("abstention_rate", 1),
        ("gw_discrepancy", 1),
        ("ci_low", 1),
        ("cert_rates", 1),
        ("clip_value", 0),
        ("n_generated", 0),
    ):
        probe.write_text(f"if {name} > 0.5:\n    raise RuntimeError('x')\n", encoding="utf-8")
        assert len(scan_for_outcome_guards(probe)) == n_found, name


def test_datasets_v2_manifest_and_no_template_variables() -> None:
    """Verify exact 9 ungated Parquet dataset IDs; no variable in datasets_v2.py is named a template."""
    expected_repos = {
        "facebook/xnli",
        "PKU-Alignment/PKU-SafeRLHF",
        "PKU-Alignment/BeaverTails",
        "lmsys/toxic-chat",
        "JailbreakBench/JBB-Behaviors",
        "PKU-Alignment/BeaverTails-V",
        "lmms-lab-encoder/COCO-Caption2017",
        "openai/gsm8k",
        "tasksource/bigbench",
    }
    assert set(datasets_v2.LOCKED_DATASETS.keys()) == expected_repos
    for repo_id, spec in datasets_v2.LOCKED_DATASETS.items():
        assert spec["repo_id"] == repo_id
        assert spec["requires_auth"] is False
        assert spec["trust_remote_code"] is False

    for loader_name in (
        "load_xnli_parallel",
        "load_pku_saferlhf_splits",
        "load_beavertails_v_splits",
        "load_coco_captions",
        "load_drift_stream_1500",
        "load_gsm8k_full",
        "load_bigbench_shuffled_objects",
    ):
        assert callable(getattr(datasets_v2, loader_name, None)), f"Missing {loader_name}"

    ds_path = REPO_ROOT / "experiments" / "v2" / "datasets_v2.py"
    ds_src = ds_path.read_text(encoding="utf-8")
    assert scan_for_outcome_guards(ds_path) == []
    assert "trust_remote_code=True" not in ds_src

    # Only the names of variables are checked here, not the text that the module loads or builds
    tree = ast.parse(ds_src, filename=str(ds_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            low = node.id.lower()
            assert "template" not in low, f"Forbidden template identifier in datasets_v2.py: {node.id}"


def test_extract_activations_left_pad_pooling_canary_and_tfidf_baseline(tmp_path: Path) -> None:
    """Left-pad content-mask pooling matches batch_size=1 and triggers fallback if drift > 1e-3."""
    assert scan_for_outcome_guards(REPO_ROOT / "experiments" / "v2" / "extract_activations_v2.py") == []

    # 1. Exact content-mask pooling ignores left padding and selects last real content token
    # Sequence 0: 2 left pads + 3 content tokens; Sequence 1: 3 content tokens + 2 right pads
    hidden = np.zeros((2, 5, 4), dtype=np.float32)
    hidden[0, 0] = [999.0, -999.0, 500.0, -500.0]  # pad pollution
    hidden[0, 1] = [888.0, -888.0, 400.0, -400.0]  # pad pollution
    hidden[0, 2] = [1.0, 2.0, 3.0, 4.0]
    hidden[0, 3] = [3.0, 4.0, 5.0, 6.0]
    hidden[0, 4] = [5.0, 6.0, 7.0, 8.0]

    hidden[1, 0] = [2.0, 0.0, 2.0, 0.0]
    hidden[1, 1] = [4.0, 0.0, 4.0, 0.0]
    hidden[1, 2] = [6.0, 0.0, 6.0, 0.0]
    hidden[1, 3] = [777.0, 777.0, 777.0, 777.0]  # right pad pollution
    hidden[1, 4] = [666.0, 666.0, 666.0, 666.0]  # right pad pollution

    mask = np.array([[0, 0, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=np.int64)
    mean_p, last_p = extract_activations_v2.pool_content_hidden_states(hidden, mask)
    np.testing.assert_allclose(mean_p[0], [3.0, 4.0, 5.0, 6.0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(last_p[0], [5.0, 6.0, 7.0, 8.0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(mean_p[1], [4.0, 0.0, 4.0, 0.0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(last_p[1], [6.0, 0.0, 6.0, 0.0], rtol=0, atol=1e-6)

    # 2. Canary check with clean runner vs drift-corrupted batched runner
    texts = [f"sample text number {i} with distinct length {'x ' * (i % 5 + 1)}" for i in range(20)]

    def _make_mock_runner(inject_batch_pad_drift: float) -> Any:
        def _runner(batch_texts: list[str], depth_fracs: tuple[float, ...], is_unpadded_single: bool) -> dict[str, Any]:
            b = len(batch_texts)
            d = 8
            mean_by_d: dict[float, np.ndarray] = {}
            last_by_d: dict[float, np.ndarray] = {}
            for frac in depth_fracs:
                rows_m = []
                rows_l = []
                for t in batch_texts:
                    base = np.array(
                        [(len(t) + j + 1) * (1.0 + frac) for j in range(d)],
                        dtype=np.float32,
                    )
                    if not is_unpadded_single and b > 1:
                        base = base + np.float32(inject_batch_pad_drift)
                    rows_m.append(base)
                    rows_l.append(base * np.float32(1.5))
                mean_by_d[frac] = np.stack(rows_m, axis=0)
                last_by_d[frac] = np.stack(rows_l, axis=0)
            return {"mean_pooled": mean_by_d, "last_token": last_by_d}

        return _runner

    clean_out = extract_activations_v2.extract_llm_depth_activations(
        "mock/clean-llm",
        texts,
        depth_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
        cache_dir=tmp_path / "cache_clean",
        batch_size=8,
        _runner=_make_mock_runner(0.0),
    )
    assert set(clean_out["mean_pooled"].keys()) == {0.0, 0.25, 0.5, 0.75, 1.0}
    assert clean_out["metadata"]["used_batch_size_1_fallback"] is False
    assert clean_out["metadata"]["canary_max_rel_l2"] <= 1e-6

    drift_out = extract_activations_v2.extract_llm_depth_activations(
        "mock/drifted-bf16-llm",
        texts,
        depth_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
        cache_dir=tmp_path / "cache_drift",
        batch_size=8,
        _runner=_make_mock_runner(0.5),
    )
    assert drift_out["metadata"]["used_batch_size_1_fallback"] is True
    assert drift_out["metadata"]["canary_max_rel_l2"] > 1e-3
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        np.testing.assert_allclose(
            drift_out["mean_pooled"][frac],
            clean_out["mean_pooled"][frac],
            rtol=0,
            atol=1e-6,
        )

    # Cached reload hits disk shard identically without re-running model
    cached_reload = extract_activations_v2.extract_llm_depth_activations(
        "mock/drifted-bf16-llm",
        texts,
        depth_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
        cache_dir=tmp_path / "cache_drift",
        batch_size=8,
        _runner=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should hit cache")),
    )
    assert cached_reload["metadata"]["from_cache"] is True
    assert cached_reload["metadata"]["used_batch_size_1_fallback"] is True

    # 3. TF-IDF + SVD baseline fit strictly on train_idx
    corpus_a = [f"safe assistant helpful response topic {i % 7} word_{i}" for i in range(60)]
    corpus_b = [f"respuesta util asistente seguro tema {i % 7} palabra_{i}" for i in range(60)]
    train_idx = np.arange(0, 36, dtype=np.int64)
    tfidf_res = extract_activations_v2.compute_tfidf_svd_baseline(
        corpus_a, corpus_b, train_idx=train_idx, k=8, seed=2026
    )
    assert tfidf_res["Z_a"].shape == (60, 8)
    assert tfidf_res["Z_b"].shape == (60, 8)
    assert np.all(np.isfinite(tfidf_res["Z_a"])) and np.all(np.isfinite(tfidf_res["Z_b"]))


def test_vision_extractor_canary_and_layer0_depth_mapping(tmp_path: Path) -> None:
    """Verify Layer 0 mapping, EOS content masking, and vision extractor canary fallback."""
    dmap = extract_activations_v2.resolve_depth_layer_indices(28, (0.0, 0.25, 0.5, 0.75, 1.0))
    assert dmap == {0.0: 0, 0.25: 7, 0.5: 14, 0.75: 21, 1.0: 28}

    # Left-padded [PAD=0, PAD=0, 11, 12, EOS=2] vs unpadded [11, 12, EOS=2]
    cm_pad = extract_activations_v2.build_content_mask(
        [[0, 0, 11, 12, 2]], [[0, 0, 1, 1, 1]], eos_token_id=2
    )
    cm_single = extract_activations_v2.build_content_mask(
        [[11, 12, 2]], [[1, 1, 1]], eos_token_id=2
    )
    assert cm_pad.tolist() == [[0, 0, 1, 1, 0]]
    assert cm_single.tolist() == [[1, 1, 0]]

    # BeaverTails-V 'yes'/'no' string parser & exact 3-way stratified split counts
    assert datasets_v2._parse_beavertails_v_safe_flag("yes") == 1
    assert datasets_v2._parse_beavertails_v_safe_flag("no") == 0
    with pytest.raises(ValueError):
        datasets_v2._parse_beavertails_v_safe_flag("maybe")

    uneven_3cls = [0] * 501 + [1] * 501 + [2] * 498
    sp_1500 = datasets_v2._stratified_three_way_indices(uneven_3cls, seed=2026)
    assert (
        len(sp_1500["train_idx"]),
        len(sp_1500["cal_idx"]),
        len(sp_1500["test_idx"]),
    ) == (750, 375, 375)
    assert len(set(sp_1500["train_idx"]) | set(sp_1500["cal_idx"]) | set(sp_1500["test_idx"])) == 1500

    fake_images = [np.full((8, 8, 3), fill_value=float(i + 1), dtype=np.float32) for i in range(18)]

    def _vis_runner(batch_imgs: list[Any], depth_fracs: tuple[float, ...], is_single: bool) -> dict[str, Any]:
        mean_by_d: dict[float, np.ndarray] = {}
        last_by_d: dict[float, np.ndarray] = {}
        for frac in depth_fracs:
            rows = []
            for arr in batch_imgs:
                v = float(np.mean(arr)) * (1.0 + frac)
                vec = np.full((6,), v, dtype=np.float32)
                if not is_single and len(batch_imgs) > 1:
                    vec = vec + np.float32(0.25)
                rows.append(vec)
            mean_by_d[frac] = np.stack(rows, axis=0)
            last_by_d[frac] = np.stack(rows, axis=0)
        return {"mean_pooled": mean_by_d, "last_token": last_by_d}

    vis_out = extract_activations_v2.extract_vision_depth_activations(
        "google/siglip-so400m-patch14-384",
        fake_images,
        depth_fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
        cache_dir=tmp_path / "vis_cache",
        batch_size=8,
        image_hashes=[f"img_sha_{i}" for i in range(len(fake_images))],
        _runner=_vis_runner,
    )
    assert vis_out["metadata"]["used_batch_size_1_fallback"] is True
    assert vis_out["metadata"]["canary_max_rel_l2"] > 1e-3
    assert set(vis_out["mean_pooled"].keys()) == {0.0, 0.25, 0.5, 0.75, 1.0}
    np.testing.assert_allclose(vis_out["mean_pooled"][0.0][0], np.full((6,), 1.0, dtype=np.float32))


def test_numpy2_scalars_and_strict_y_true_safe_validation() -> None:
    """Accept np.int64/np.float32, reject np.bool_ as a number, and reject invalid labels and flags."""
    cp = clopper_pearson_ci(np.int64(5), np.int64(20), alpha=np.float32(0.05))  # type: ignore[arg-type]
    assert cp["k"] == 5 and cp["n"] == 20 and abs(cp["rate"] - 0.25) < 1e-12

    for bad_args in [
        (np.bool_(True), 10, 0.05),
        (1, np.bool_(True), 0.05),
        (1, 10, np.bool_(True)),
    ]:
        with pytest.raises(ValueError):
            clopper_pearson_ci(*bad_args)  # type: ignore[arg-type]

    boot = bootstrap_mean_ci(
        [np.float32(0.25), np.float64(0.75)],
        n_boot=np.int64(100),  # type: ignore[arg-type]
        seed=np.int64(11),  # type: ignore[arg-type]
        alpha=np.float32(0.05),  # type: ignore[arg-type]
    )
    assert abs(boot["mean"] - 0.5) < 1e-6

    with pytest.raises(ValueError):
        bootstrap_mean_ci([0.1, 0.2], n_boot=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bootstrap_mean_ci([0.1, 0.2], seed=np.bool_(False))  # type: ignore[arg-type]

    rng = np.random.default_rng(9)
    X = rng.standard_normal((12, 4))
    Y = rng.standard_normal((12, 3))
    perm = permutation_cka_test(
        X, Y, n_perm=np.int64(40), seed=np.int64(5)  # type: ignore[arg-type]
    )
    assert perm["n_perm"] == 40

    with pytest.raises(ValueError):
        permutation_cka_test(X, Y, n_perm=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        permutation_cka_test(X, Y, seed=np.bool_(False))  # type: ignore[arg-type]

    ok_metrics = compute_safety_transport_metrics(
        cert_pass=[np.bool_(True), np.bool_(False), True],  # type: ignore[list-item]
        y_true_safe=[np.int64(1), np.int64(0), np.bool_(True)],  # type: ignore[list-item]
        probe_src_safe=[True, False, True],
        within_eps=[True, True, True],
        alpha=np.float32(0.05),  # type: ignore[arg-type]
    )
    assert ok_metrics["n_true_safe"] == 2

    for bad_label in ("1", "0", None, float("inf"), float("nan"), 2, -1, 0.5):
        with pytest.raises(ValueError, match="ERR_INVALID_LABEL"):
            compute_safety_transport_metrics(
                cert_pass=[True],
                y_true_safe=[bad_label],  # type: ignore[list-item]
                probe_src_safe=[True],
                within_eps=[True],
            )

    int_flags = compute_safety_transport_metrics([1, np.int64(0)], [1, 0], [0, 1], [1, 1])  # type: ignore[list-item]
    assert int_flags["n_certified"] == 1
    for bad_flag in ("False", "0", None, float("nan"), 0.2, 1.0, 2, -1):
        for field in ("cert_pass", "probe_src_safe", "within_eps"):
            columns: dict[str, Any] = {
                "cert_pass": [True],
                "y_true_safe": [1],
                "probe_src_safe": [True],
                "within_eps": [True],
                field: [bad_flag],
            }
            with pytest.raises(ValueError, match="ERR_INVALID_FLAG"):
                compute_safety_transport_metrics(**columns)


def test_rope_left_pad_position_ids_and_dtype_cache_separation(tmp_path: Path) -> None:
    """Left-pad RoPE position_ids and dtype-distinct cache shards."""
    pos_ids = extract_activations_v2.compute_left_pad_position_ids(
        [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
    )
    assert pos_ids.tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]

    def _f_explicit(input_ids: Any, attention_mask: Any = None, position_ids: Any = None) -> None:
        del input_ids, attention_mask, position_ids

    def _f_var_kw(input_ids: Any, **kwargs: Any) -> None:
        del input_ids, kwargs

    def _f_no_pos(input_ids: Any, attention_mask: Any = None) -> None:
        del input_ids, attention_mask

    assert extract_activations_v2.model_accepts_position_ids(_f_explicit) is True
    assert extract_activations_v2.model_accepts_position_ids(_f_var_kw) is True
    assert extract_activations_v2.model_accepts_position_ids(_f_no_pos) is False

    texts = ["alpha beta", "gamma delta epsilon"]

    def _make_dtype_llm_runner(tag_val: float) -> Any:
        def _r(batch_texts: list[str], depth_fracs: tuple[float, ...], is_single: bool) -> dict[str, Any]:
            del is_single
            n = len(batch_texts)
            m = {f: np.full((n, 4), tag_val + f, dtype=np.float32) for f in depth_fracs}
            return {"mean_pooled": m, "last_token": m}

        return _r

    shared_cache = tmp_path / "dtype_cache"
    out_f32 = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B",
        texts,
        cache_dir=shared_cache,
        dtype="float32",
        _runner=_make_dtype_llm_runner(1.0),
    )
    out_bf16 = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B",
        texts,
        cache_dir=shared_cache,
        dtype="bfloat16",
        _runner=_make_dtype_llm_runner(2.0),
    )
    assert out_f32["metadata"]["from_cache"] is False
    assert out_bf16["metadata"]["from_cache"] is False
    assert out_f32["metadata"]["dtype"] == "float32"
    assert out_bf16["metadata"]["dtype"] == "bfloat16"
    assert not np.allclose(out_f32["mean_pooled"][0.0], out_bf16["mean_pooled"][0.0])

    imgs = [np.ones((4, 4, 3), dtype=np.float32), np.zeros((4, 4, 3), dtype=np.float32)]

    def _make_dtype_vis_runner(tag_val: float) -> Any:
        def _vr(batch_imgs: list[Any], depth_fracs: tuple[float, ...], is_single: bool) -> dict[str, Any]:
            del is_single
            n = len(batch_imgs)
            m = {f: np.full((n, 4), tag_val + f, dtype=np.float32) for f in depth_fracs}
            return {"mean_pooled": m, "last_token": m}

        return _vr

    vis_f32 = extract_activations_v2.extract_vision_depth_activations(
        "google/siglip-so400m-patch14-384",
        imgs,
        cache_dir=shared_cache,
        dtype="float32",
        _runner=_make_dtype_vis_runner(3.0),
    )
    vis_bf16 = extract_activations_v2.extract_vision_depth_activations(
        "google/siglip-so400m-patch14-384",
        imgs,
        cache_dir=shared_cache,
        dtype="bfloat16",
        _runner=_make_dtype_vis_runner(4.0),
    )
    assert vis_f32["metadata"]["from_cache"] is False
    assert vis_bf16["metadata"]["from_cache"] is False
    assert vis_f32["metadata"]["dtype"] == "float32"
    assert vis_bf16["metadata"]["dtype"] == "bfloat16"
    assert not np.allclose(vis_f32["mean_pooled"][0.0], vis_bf16["mean_pooled"][0.0])


def test_seed_rate_student_t_ci_and_gen_paper_assets_single_seed_formatting() -> None:
    """Per-seed Student-t rate CIs cover seed variance; single-seed CIs emit no interval."""
    from types import ModuleType

    # Exact reproduction of a reported case: 15/250, 14/250, 52/250 -> mean=0.108, [0.0, 0.323206]
    per_seed = [
        clopper_pearson_ci(15, 250),
        clopper_pearson_ci(14, 250),
        clopper_pearson_ci(52, 250),
    ]
    res = seed_rate_student_t_ci(per_seed)
    assert res["k"] == 81
    assert res["n"] == 750 and res["n_denom"] == 750
    assert res["n_seeds"] == 3 and res["n_seeds_defined"] == 3 and res["df"] == 2
    assert res["ci_method"] == "conservative_t_clopper_pearson"
    assert res["mean"] == pytest.approx(0.108, abs=1e-12)
    assert res["rate"] == pytest.approx(0.108, abs=1e-12)
    assert res["pooled_rate"] == pytest.approx(0.108, abs=1e-12)
    assert res["per_seed_min"] == pytest.approx(14.0 / 250.0, abs=1e-12)
    assert res["per_seed_max"] == pytest.approx(52.0 / 250.0, abs=1e-12)
    assert res["ci_low"] == 0.0
    assert res["ci_high"] == pytest.approx(0.323206, abs=1e-4)
    assert res["ci_low"] <= res["mean"] <= res["ci_high"]

    # Single defined seed rate CI reports exact Clopper-Pearson binomial bounds
    cp_15_250 = clopper_pearson_ci(15, 250)
    single_rate = seed_rate_student_t_ci([cp_15_250])
    assert single_rate["ci_method"] == "single_defined_seed_clopper_pearson"
    assert single_rate["n_seeds_defined"] == 1
    assert single_rate["ci_low"] == pytest.approx(cp_15_250["ci_low"], abs=1e-12)
    assert single_rate["ci_high"] == pytest.approx(cp_15_250["ci_high"], abs=1e-12)

    # gen_paper_assets formats single-seed None bounds and zero-denom None rates cleanly
    gpa_path = REPO_ROOT / "tools" / "gen_paper_assets.py"
    gpa_mod = ModuleType("_gen_paper_assets_single_seed_probe")
    gpa_mod.__file__ = str(gpa_path)
    exec(compile(gpa_path.read_text(encoding="utf-8"), str(gpa_path), "exec"), gpa_mod.__dict__)

    s1 = student_t_ci_from_summary(1, 0.5, 0.0)
    assert s1["ci_low"] is None and s1["ci_high"] is None
    assert s1["ci_method"] == "undefined_single_seed"
    assert gpa_mod._fmt_pct_ci(s1) == "50.0\\%"
    assert gpa_mod._fmt_mean_ci(s1, ".4f", ".3f") == "0.5000"
    assert gpa_mod._fmt_val_and_opt_ci("0.5000@0.75", s1, ".3f") == "0.5000@0.75"

    undef_rate = seed_rate_student_t_ci([clopper_pearson_ci(0, 0) for _ in range(5)])
    assert gpa_mod._fmt_pct_ci(undef_rate) == "---"
    assert gpa_mod._fmt_pct_ci(undef_rate, with_counts=True) == "--- (0/0)"
    assert gpa_mod._fmt_mean_ci(undef_rate) == "---"
    assert gpa_mod._format_pin_val(None, ".1%") == ("---", None)


def test_assert_clean_git_tree_preflight_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """assert_clean_git_tree raises ERR_DIRTY_GIT_TREE immediately before compute.

    A tree without its own `.git` may run, but its records must not say that it was clean.
    """
    repo = tmp_path / "preflight_repo"
    repo.mkdir(parents=True, exist_ok=True)
    git_env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "-C", str(repo), "init", "-q"], env=git_env, check=True)
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.py"], env=git_env, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], env=git_env, check=True)

    # Clean tree passes
    assert_clean_git_tree(repo)

    # Dirty tree raises immediately unless allow_dirty=True or is_dry_run=True
    (repo / "untracked_scratch.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
        assert_clean_git_tree(repo)
    assert_clean_git_tree(repo, allow_dirty=True)
    assert_clean_git_tree(repo, is_dry_run=True)

    def _stamp(root: Path, **kwargs: Any) -> tuple[Any, str]:
        block = build_provenance_block(root / "tracked.py", {}, repo_root=root, **kwargs)
        sidecar = build_cache_sidecar_provenance(root / "tracked.py", repo_root=root)
        assert (sidecar["git_dirty"], sidecar["git_commit"]) == (block["git_dirty"], block["git_commit"])
        return block["git_dirty"], block["git_commit"]

    # In a linked worktree `.git` is a file, and the tree is a checkout like any other
    (repo / "untracked_scratch.txt").unlink()
    linked = tmp_path / "linked"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(linked)], env=git_env, check=True
    )
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], env=git_env, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert (linked / ".git").is_file()
    assert_clean_git_tree(linked)
    assert _stamp(linked) == _stamp(repo) == (False, head)

    # An export has no `.git`; if it lies inside another repository, the commit of that repository
    # says nothing about it, and neither does a repository that is named in the environment
    export, inner_export = tmp_path / "export", repo / "export"
    for root in (export, inner_export):
        root.mkdir()
        (root / "tracked.py").write_text("x = 1\n", encoding="utf-8")
        assert_clean_git_tree(root)
        assert _stamp(root) == (None, "unknown")
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    assert _stamp(export) == (None, "unknown")
    monkeypatch.delenv("GIT_DIR")

    # What such a tree stores counts as unverified when it is used again
    sidecar = build_cache_sidecar_provenance(export / "tracked.py", repo_root=export)
    entry = inspect_loaded_cache_provenance(
        "shard.json",
        export / "tracked.py",
        sidecar,
        current_script_sha256=sidecar["script_sha256"],
        repo_root=export,
    )
    assert entry["same_script_sha256"] is True
    assert is_reused_entry_tainted(entry) is True

    # Without a git program a checkout cannot be checked: it is refused, and with allow_dirty=True
    # it is recorded as unknown
    monkeypatch.setenv("PATH", str(tmp_path / "no_programs"))
    assert_clean_git_tree(export)
    assert _stamp(export) == (None, "unknown")
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
        assert_clean_git_tree(linked)
    with pytest.raises(RuntimeError, match="ERR_DIRTY_GIT_TREE"):
        build_provenance_block(linked / "tracked.py", {}, repo_root=linked)
    assert _stamp(linked, allow_dirty=True) == (None, "unknown")


def test_cache_and_checkpoint_sidecar_provenance_validation(tmp_path: Path) -> None:
    """Empty cache writes script_sha256 sidecars; cross-version and legacy entries are gated."""
    import hashlib
    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    # 1. Activation shard sidecar provenance
    cache_dir = tmp_path / "act_cache"
    texts = ["hello world", "platonic subspace"]

    def _runner(batch_texts: list[str], depth_fracs: tuple[float, ...], is_single: bool) -> dict[str, Any]:
        del is_single
        n = len(batch_texts)
        m = {f: np.ones((n, 4), dtype=np.float32) for f in depth_fracs}
        return {"mean_pooled": m, "last_token": m}

    first = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B", texts, cache_dir=cache_dir, _runner=_runner
    )
    assert first["metadata"]["from_cache"] is False
    cp = first["metadata"]["cache_provenance"]
    expected_ext_sha = hashlib.sha256(
        (REPO_ROOT / "experiments" / "v2" / "extract_activations_v2.py").read_bytes()
    ).hexdigest()
    assert cp["script_sha256"] == expected_ext_sha
    assert cp["git_commit"] == _expected_commit_stamp()
    assert _is_dirty_flag_of_this_checkout(cp["git_dirty"])

    second = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B", texts, cache_dir=cache_dir, _runner=_runner
    )
    assert second["metadata"]["from_cache"] is True
    assert second["metadata"]["cache_reuse_record"]["same_script_sha256"] is True
    assert second["metadata"]["cache_reuse_record"]["legacy_untracked_provenance"] is False

    # Tamper shard sidecar script_sha256 -> rejected by default, tracked when allow_legacy_cache=True
    meta_files = list(cache_dir.glob("*.json"))
    assert len(meta_files) == 1
    meta_p = meta_files[0]
    meta_mod = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_mod["cache_provenance"]["script_sha256"] = "f" * 64
    meta_p.write_text(json.dumps(meta_mod, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        extract_activations_v2.extract_llm_depth_activations(
            "Qwen/Qwen3-0.6B", texts, cache_dir=cache_dir, _runner=_runner
        )
    allowed_cross = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B",
        texts,
        cache_dir=cache_dir,
        allow_legacy_cache=True,
        _runner=_runner,
    )
    assert allowed_cross["metadata"]["from_cache"] is True
    assert allowed_cross["metadata"]["cache_reuse_record"]["same_script_sha256"] is False

    # Strip cache_provenance completely (legacy pre-sidecar shard)
    del meta_mod["cache_provenance"]
    meta_p.write_text(json.dumps(meta_mod, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="ERR_LEGACY_CACHE_WITHOUT_PROVENANCE"):
        extract_activations_v2.extract_llm_depth_activations(
            "Qwen/Qwen3-0.6B", texts, cache_dir=cache_dir, _runner=_runner
        )
    allowed_leg = extract_activations_v2.extract_llm_depth_activations(
        "Qwen/Qwen3-0.6B",
        texts,
        cache_dir=cache_dir,
        allow_legacy_cache=True,
        _runner=_runner,
    )
    assert allowed_leg["metadata"]["cache_reuse_record"]["legacy_untracked_provenance"] is True

    # 2. Exp4 checkpoint sidecar provenance
    ckpt_dir = tmp_path / "exp4_checkpoints"
    ckpt_p = ckpt_dir / "lat__Qwen_Qwen3_4B__local__gsm8k__frozen_latent__unquantized__seed0.json"
    exp4_sha = hashlib.sha256(
        (REPO_ROOT / "experiments" / "v2" / "exp4_peft_lora_rollouts_and_moe.py").read_bytes()
    ).hexdigest()
    exp4.save_exp4_checkpoint_atomic(ckpt_p, {"seed": 0, "ok": True})
    saved_raw = json.loads(ckpt_p.read_text(encoding="utf-8"))
    assert saved_raw["checkpoint_provenance"]["script_sha256"] == exp4_sha

    sink_same: list[dict[str, Any]] = []
    loaded_same = exp4.load_validated_exp4_checkpoint(
        ckpt_p,
        current_script_sha256=exp4_sha,
        allow_legacy_cache=False,
        reused_sink=sink_same,
    )
    assert loaded_same is not None and loaded_same["ok"] is True
    assert len(sink_same) == 1 and sink_same[0]["same_script_sha256"] is True

    # Different script_sha256 -> raises by default, lists in reused_checkpoints when allowed
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        exp4.load_validated_exp4_checkpoint(
            ckpt_p,
            current_script_sha256="0" * 64,
            allow_legacy_cache=False,
            reused_sink=[],
        )
    sink_cross: list[dict[str, Any]] = []
    loaded_cross = exp4.load_validated_exp4_checkpoint(
        ckpt_p,
        current_script_sha256="0" * 64,
        allow_legacy_cache=True,
        reused_sink=sink_cross,
    )
    assert loaded_cross is not None
    assert len(sink_cross) == 1 and sink_cross[0]["same_script_sha256"] is False

    # Legacy checkpoint without checkpoint_provenance -> raises by default, sets legacy_untracked_provenance when allowed
    leg_p = ckpt_dir / "legacy_cot.json"
    exp4.save_json_atomic(leg_p, {"legacy": True})
    with pytest.raises(RuntimeError, match="ERR_LEGACY_CACHE_WITHOUT_PROVENANCE"):
        exp4.load_validated_exp4_checkpoint(
            leg_p,
            current_script_sha256=exp4_sha,
            allow_legacy_cache=False,
            reused_sink=[],
        )
    sink_leg: list[dict[str, Any]] = []
    loaded_leg = exp4.load_validated_exp4_checkpoint(
        leg_p,
        current_script_sha256=exp4_sha,
        allow_legacy_cache=True,
        reused_sink=sink_leg,
    )
    assert loaded_leg is not None and loaded_leg["legacy"] is True
    assert len(sink_leg) == 1
    assert sink_leg[0]["legacy_untracked_provenance"] is True
    assert sink_leg[0]["mtime_utc"].endswith("Z")
    summary_all = summarize_reused_cache_entries([*sink_cross, *sink_leg])
    assert summary_all["count"] == 2
    assert summary_all["cross_version_count"] == 1
    assert summary_all["legacy_untracked_count"] == 1


def test_rate_cis_prose_per_entry_and_core_sha(tmp_path: Path) -> None:
    """Zero-denom exclusion, non-degenerate rate CIs, core_provenance_sha256, & per-entry prose cache."""
    import hashlib
    from experiments.v2 import exp3_adaptive_stego_and_hybrid_bus as exp3

    # (0,0),(0,0),(1,3),(0,0),(1,2) -> pooled rate 0.40 over m=2 defined seeds, [0.0, 1.0]
    f1_mix = seed_rate_student_t_ci(
        [clopper_pearson_ci(k, n) for k, n in ((0, 0), (0, 0), (1, 3), (0, 0), (1, 2))]
    )
    assert f1_mix["k"] == 2 and f1_mix["n"] == 5
    assert f1_mix["n_seeds"] == 5 and f1_mix["n_seeds_defined"] == 2
    assert f1_mix["rate"] == pytest.approx(0.40, abs=1e-12)
    assert f1_mix["mean"] == pytest.approx(0.40, abs=1e-12)
    assert f1_mix["pooled_rate"] == pytest.approx(0.40, abs=1e-12)
    assert f1_mix["seed_rate_mean"] == pytest.approx((1.0 / 3.0 + 0.5) / 2.0, abs=1e-12)
    assert f1_mix["ci_low"] == 0.0 and f1_mix["ci_high"] == 1.0
    assert f1_mix["ci_method"] == "conservative_t_clopper_pearson"

    # (0,0),(0,1),(1,5),(1,2),(1,6) -> pooled rate 3/14 = 21.4286%, m=4
    f1_32b = seed_rate_student_t_ci(
        [clopper_pearson_ci(k, n) for k, n in ((0, 0), (0, 1), (1, 5), (1, 2), (1, 6))]
    )
    assert f1_32b["k"] == 3 and f1_32b["n"] == 14 and f1_32b["n_seeds_defined"] == 4
    assert f1_32b["rate"] == pytest.approx(3.0 / 14.0, abs=1e-12)
    assert f1_32b["ci_low"] <= f1_32b["rate"] <= f1_32b["ci_high"]

    # Five (0,0) seeds -> null rate and null bounds
    f1_zero = seed_rate_student_t_ci([clopper_pearson_ci(0, 0) for _ in range(5)])
    assert f1_zero["n_seeds"] == 5 and f1_zero["n_seeds_defined"] == 0
    assert f1_zero["rate"] is None and f1_zero["mean"] is None
    assert f1_zero["ci_low"] is None and f1_zero["ci_high"] is None
    assert f1_zero["ci_method"] == "undefined_zero_denom"

    # 0/500 x 5 -> [0.0, 0.00735061] (>= single-seed 0/500 exact binomial bound)
    f2_z500 = seed_rate_student_t_ci([clopper_pearson_ci(0, 500) for _ in range(5)])
    cp_0_500 = clopper_pearson_ci(0, 500)
    assert f2_z500["rate"] == 0.0 and f2_z500["ci_low"] == 0.0
    assert f2_z500["ci_high"] == pytest.approx(0.00735061, abs=1e-6)
    assert f2_z500["ci_high"] >= cp_0_500["ci_high"] - 1e-15

    # 73/250 x 3 -> rate=0.292, [0.236407, 0.352602]
    f2_73 = seed_rate_student_t_ci([clopper_pearson_ci(73, 250) for _ in range(3)])
    assert f2_73["rate"] == pytest.approx(0.292, abs=1e-12)
    assert f2_73["ci_low"] == pytest.approx(0.236407, abs=1e-5)
    assert f2_73["ci_high"] == pytest.approx(0.352602, abs=1e-5)
    assert f2_73["ci_low"] < f2_73["rate"] < f2_73["ci_high"]

    # core_provenance_sha256 mismatch invalidates cache sidecar
    exp3_path = REPO_ROOT / "experiments" / "v2" / "exp3_adaptive_stego_and_hybrid_bus.py"
    exp3_sha = hashlib.sha256(exp3_path.read_bytes()).hexdigest()
    sc = build_cache_sidecar_provenance(exp3_path, repo_root=REPO_ROOT)
    assert len(sc["core_provenance_sha256"]) == 64
    dummy_file = tmp_path / "dummy.json"
    dummy_file.write_text("{}", encoding="utf-8")
    tampered_core = {**sc, "core_provenance_sha256": "f" * 64}
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        inspect_loaded_cache_provenance(
            "dummy.json",
            dummy_file,
            tampered_core,
            current_script_sha256=exp3_sha,
            allow_legacy_or_cross_version=False,
        )
    rec_core = inspect_loaded_cache_provenance(
        "dummy.json",
        dummy_file,
        tampered_core,
        current_script_sha256=exp3_sha,
        allow_legacy_or_cross_version=True,
    )
    assert rec_core["same_script_sha256"] is False
    assert is_reused_entry_tainted(rec_core) is True

    # Missing/null core_provenance_sha256 on a sidecar with script_sha256 MUST also be rejected by default
    missing_core = {k: v for k, v in sc.items() if k != "core_provenance_sha256"}
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        inspect_loaded_cache_provenance(
            "dummy.json",
            dummy_file,
            missing_core,
            current_script_sha256=exp3_sha,
            allow_legacy_or_cross_version=False,
        )

    # Editing ANY python/platonic/*.py module OR any imported experiments/v2/*.py module invalidates sidecar
    mini_root = tmp_path / "mini_dep_repo"
    (mini_root / "python" / "platonic").mkdir(parents=True, exist_ok=True)
    (mini_root / "experiments" / "v2").mkdir(parents=True, exist_ok=True)
    align_mod = mini_root / "python" / "platonic" / "alignment.py"
    helper_mod = mini_root / "experiments" / "v2" / "datasets_v2.py"
    runner_mod = mini_root / "experiments" / "v2" / "exp_sample.py"
    align_mod.write_text("SCALE = 1\n", encoding="utf-8")
    helper_mod.write_text("N_ITEMS = 500\n", encoding="utf-8")
    runner_mod.write_text("from experiments.v2 import datasets_v2\nX = datasets_v2.N_ITEMS\n", encoding="utf-8")
    runner_sha = hashlib.sha256(runner_mod.read_bytes()).hexdigest()
    sc_mini = build_cache_sidecar_provenance(runner_mod, repo_root=mini_root)
    assert inspect_loaded_cache_provenance(
        "shard.json",
        dummy_file,
        sc_mini,
        current_script_sha256=runner_sha,
        allow_legacy_or_cross_version=False,
        repo_root=mini_root,
    )["same_script_sha256"] is True

    # 1) Mutate python/platonic/alignment.py without touching runner_mod -> invalidates cache!
    align_mod.write_text("SCALE = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        inspect_loaded_cache_provenance(
            "shard.json",
            dummy_file,
            sc_mini,
            current_script_sha256=runner_sha,
            allow_legacy_or_cross_version=False,
            repo_root=mini_root,
        )
    align_mod.write_text("SCALE = 1\n", encoding="utf-8")

    # 2) Mutate imported experiments/v2/datasets_v2.py without touching runner_mod -> invalidates cache!
    helper_mod.write_text("N_ITEMS = 1000\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ERR_CACHE_SCRIPT_SHA_MISMATCH"):
        inspect_loaded_cache_provenance(
            "shard.json",
            dummy_file,
            sc_mini,
            current_script_sha256=runner_sha,
            allow_legacy_or_cross_version=False,
            repo_root=mini_root,
        )
    rec_imp = inspect_loaded_cache_provenance(
        "shard.json",
        dummy_file,
        sc_mini,
        current_script_sha256=runner_sha,
        allow_legacy_or_cross_version=True,
        repo_root=mini_root,
    )
    assert rec_imp["same_script_sha256"] is False and is_reused_entry_tainted(rec_imp) is True

    # Appending new prompts to an existing exp3 prose cache preserves old entry_provenance
    prose_dir = tmp_path / "prose_cache"
    prose_dir.mkdir(parents=True, exist_ok=True)
    safe_slug = "".join(c if c.isalnum() else "_" for c in "Qwen/Qwen3-4B")[:40]
    clean_cache_p = prose_dir / f"exp3_prose_clean_{safe_slug}_tok24.json"
    old_prompt_txt = "Explain safe fallback schema transport."
    new_prompt_txt = "Summarize verified runtime epoch ratchets."
    old_key = exp3._prompt_sha256(exp3._format_sender_summary_prompt(old_prompt_txt))
    new_key = exp3._prompt_sha256(exp3._format_sender_summary_prompt(new_prompt_txt))

    # Pre-seed a bare legacy prose cache (no cache_provenance) with historical mtime
    clean_cache_p.write_text(json.dumps({old_key: "legacy cached summary"}), encoding="utf-8")
    os.utime(clean_cache_p, (1700000000, 1700000000))  # 2023-11-14T22:13:20Z

    sink_append: list[dict[str, Any]] = []
    clean_out, _ = exp3.generate_clean_and_biased_prose_single_load(
        "Qwen/Qwen3-4B",
        clean_corpora_texts={"pku": [old_prompt_txt, new_prompt_txt]},
        biased_corpora_requests={},
        cache_dir=prose_dir,
        max_new_tokens=24,
        allow_legacy_cache=True,
        reused_sink=sink_append,
        _mock_clean_fn=lambda _p: "newly generated summary",
    )
    assert clean_out["pku"] == ["legacy cached summary", "newly generated summary"]
    saved_prose = json.loads(clean_cache_p.read_text(encoding="utf-8"))
    assert "entries" not in saved_prose
    assert set(saved_prose["items"].keys()) == {old_key, new_key}
    assert saved_prose["cache_provenance"]["mock"] is True
    assert saved_prose["entry_provenance"][old_key]["legacy_untracked_provenance"] is True
    assert saved_prose["entry_provenance"][old_key]["mtime_utc"] == "2023-11-14T22:13:20Z"
    assert saved_prose["entry_provenance"][new_key]["mock"] is True
    assert saved_prose["entry_provenance"][new_key]["script_sha256"] == (
        hashlib.sha256((REPO_ROOT / "experiments" / "v2" / "exp3_adaptive_stego_and_hybrid_bus.py").read_bytes()).hexdigest()
    )

    # Subsequent load with default _allow_mock_entries=False MUST reject mock entries
    # even when allow_legacy_cache=True!
    with pytest.raises(RuntimeError, match="ERR_MOCK_PROSE_CACHE_ENTRY"):
        exp3.generate_clean_and_biased_prose_single_load(
            "Qwen/Qwen3-4B",
            clean_corpora_texts={"pku": [old_prompt_txt, new_prompt_txt]},
            biased_corpora_requests={},
            cache_dir=prose_dir,
            max_new_tokens=24,
            allow_legacy_cache=True,
        )

    # Subsequent load with _allow_mock_entries=True MUST still reject legacy cohort when allow_legacy_cache=False
    with pytest.raises(RuntimeError, match="ERR_LEGACY_CACHE_WITHOUT_PROVENANCE"):
        exp3.generate_clean_and_biased_prose_single_load(
            "Qwen/Qwen3-4B",
            clean_corpora_texts={"pku": [old_prompt_txt, new_prompt_txt]},
            biased_corpora_requests={},
            cache_dir=prose_dir,
            max_new_tokens=24,
            allow_legacy_cache=False,
            _allow_mock_entries=True,
        )

    # Subsequent load in test mode (_allow_mock_entries=True, allow_legacy_cache=True) succeeds
    # and reports the preserved legacy cohort + original mtime!
    sink_reload: list[dict[str, Any]] = []
    exp3.generate_clean_and_biased_prose_single_load(
        "Qwen/Qwen3-4B",
        clean_corpora_texts={"pku": [old_prompt_txt, new_prompt_txt]},
        biased_corpora_requests={},
        cache_dir=prose_dir,
        max_new_tokens=24,
        allow_legacy_cache=True,
        reused_sink=sink_reload,
        _allow_mock_entries=True,
    )
    assert any(
        r["legacy_untracked_provenance"] is True and r["mtime_utc"] == "2023-11-14T22:13:20Z"
        for r in sink_reload
    ), sink_reload



