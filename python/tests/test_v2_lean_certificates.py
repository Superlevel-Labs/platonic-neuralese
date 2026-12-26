"""Tests for the generated Lean 4.34.1 certificates and the parity check of their vectors (`L1`, `L2`, `L5`)."""

from __future__ import annotations

import ast
import copy
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from types import ModuleType

import pytest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GEN_SCRIPT = REPO_ROOT / "tools" / "v2_cert_to_lean.py"
DIFF_EXPORT_LEAN = REPO_ROOT / "tools" / "DiffExport.lean"
DIFF_CHECK_PY = REPO_ROOT / "tools" / "diff_check.py"
GEN_METRICS_PY = REPO_ROOT / "tools" / "gen_metrics.py"
PLATONIC_ROOT_LEAN = REPO_ROOT / "Platonic.lean"
HEADLINES_TOML = REPO_ROOT / "docs" / "headlines.toml"
METRICS_MD = REPO_ROOT / "docs" / "metrics.md"
BRIDGE_FIXTURE_JSON = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"
CONFORMAL_JSON = REPO_ROOT / "results" / "v2" / "conformal_transport_and_drift.json"

CERT_DIR = REPO_ROOT / "Platonic" / "Certificates"
CROSS_MODEL_CERT = CERT_DIR / "CrossModelSoundnessCert.lean"
ADAPTIVE_FW_CERT = CERT_DIR / "AdaptiveFirewallCert.lean"
FRONTIER_72B_CERT = CERT_DIR / "Frontier72BSoundnessCert.lean"

FORBIDDEN_LEAN_TOKENS = (
    r"\bsorry\b",
    r"\badmit\b",
    r"\baxiom\b",
    r"\bopaque\b",
    r"\bpartial\b",
    r"\bunsafe\b",
    r"\bextern\b",
    r"\bimplemented_by\b",
    r"\bcsimp\b",
    r"\bnative_decide\b",
    r"Classical\.choice",
)


def _load_source_module(mod_name: str, path: pathlib.Path) -> ModuleType:
    """Load a Python module directly from verified source without `.pyc` cache."""
    assert path.is_file() and not path.is_symlink(), f"Missing module: {path}"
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


def _extract_theorem_block(lean_text: str, thm_name: str) -> tuple[str, str]:
    """Return `(statement, body)` for `theorem <thm_name> ... := ...` up to next top-level decl."""
    pattern = re.compile(
        rf"(?m)^theorem\s+{re.escape(thm_name)}\b(?P<stmt>(?:(?!(?:^theorem\s|^private\s|^def\s|^abbrev\s|^end\s))[\s\S])*?):=\s*(?P<body>(?:(?!(?:^/--|^theorem\s|^private\s|^def\s|^abbrev\s|^end\s))[\s\S])*)"
    )
    m = pattern.search(lean_text)
    assert m is not None, f"Missing `theorem {thm_name}`"
    return m.group("stmt"), m.group("body")


def test_v2_cert_to_lean_zero_backsolving_and_cal_idx_threshold_parity(
    tmp_path: pathlib.Path,
) -> None:
    """Assert zero `min`/`max` back-solving in `v2_cert_to_lean.py` and thresholds equal to the results file (`L1`)."""
    assert GEN_SCRIPT.is_file(), f"Missing {GEN_SCRIPT}"
    src = GEN_SCRIPT.read_text(encoding="utf-8")
    assert ("posix.execv" in src or "os.execv" in src) and '"-I"' in src and '"-B"' in src

    # Stdlib-only + local `platonic.*` check, and AST check forbidding any `min`/`max` back-solving
    stdlib_names = set(getattr(sys, "stdlib_module_names", ())) | {"__future__", "platonic"}
    tree = ast.parse(src, filename=str(GEN_SCRIPT))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib_names, (
                    f"Non-stdlib import {alias.name!r} in v2_cert_to_lean.py"
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] in stdlib_names, (
                f"Non-stdlib import {node.module!r} in v2_cert_to_lean.py"
            )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"min", "max"}:
                call_src = ast.get_source_segment(src, node) or ""
                for threshold_tok in ("tau", "eps_", "mah_sq", "iso_sq", "null_sq", "span_sq"):
                    assert threshold_tok not in call_src, (
                        f"Forbidden min/max threshold back-solving in v2_cert_to_lean.py: {call_src!r}"
                    )

    # Bit-for-bit threshold equality between `v2_bridge_fixture.json` and `conformal_transport_and_drift.json`
    fx = json.loads(BRIDGE_FIXTURE_JSON.read_text(encoding="utf-8"))
    ct = json.loads(CONFORMAL_JSON.read_text(encoding="utf-8"))
    assert fx["tier"] == "merged"
    assert fx["provenance"]["is_dry_run"] is False
    assert ct["provenance"]["is_dry_run"] is False

    pairs_by_id = {p["pair_id"]: p for p in ct["transport_ablations"]}
    expected_map = (
        ("cross_model_soundness", "Qwen3-4B__to__Qwen3-8B"),
        ("adaptive_dual_firewall", "Qwen3-4B__to__Qwen3-8B"),
        ("cross_family_abstention", "OLMo-2-7B__to__Qwen3-8B"),
        ("frontier_soundness", "Qwen3-8B__to__Qwen2.5-72B"),
    )
    for fx_key, pair_id in expected_map:
        sec = fx[fx_key]
        seed0 = pairs_by_id[pair_id]["per_seed"][0]
        ogm8 = seed0["arms"]["outlier_gated_mahalanobis"]["by_rank"]["8"]
        assert sec["seed"] == seed0["seed"] == 2026
        assert sec["tau"] == seed0["tau_int"], f"{fx_key}: tau mismatch vs train_idx"
        assert sec["eps_mah_sq"] == ogm8["eps_mah_sq"], f"{fx_key}: eps_mah_sq mismatch vs cal_idx"
        assert sec["eps_iso_sq"] == ogm8["eps_iso_sq"], f"{fx_key}: eps_iso_sq mismatch vs cal_idx"

    # Negative controls: +1/-1 threshold tampering in `v2_bridge_fixture.json` must fail validation
    gen_mod = _load_source_module("v2_cert_to_lean_verified", GEN_SCRIPT)
    gen_mod.validate_v2_bridge_against_conformal(fx, ct)

    for fx_key, field, delta in (
        ("frontier_soundness", "tau", -1),
        ("frontier_soundness", "eps_mah_sq", 1),
        ("cross_model_soundness", "eps_iso_sq", 1),
        ("adaptive_dual_firewall", "eps_mah_sq", 10),
        ("cross_family_abstention", "tau", 1),
    ):
        bad_fx = copy.deepcopy(fx)
        bad_fx[fx_key][field] = int(bad_fx[fx_key][field]) + delta
        bad_fx_path = tmp_path / f"bad_{fx_key}_{field}.json"
        bad_fx_path.write_text(json.dumps(bad_fx), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(GEN_SCRIPT),
                "--check",
                "--fixture",
                str(bad_fx_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure on tampered {fx_key}.{field}"
        assert "ERR_CAL_THRESHOLD_MISMATCH" in (proc.stdout + proc.stderr)


def test_v2_generated_lean_certificates_structure_soundness_and_compactness() -> None:
    """Verify all 3 certificate modules bind `pSrcCols`/`z1Pass`, instantiate fast-eval & soundness, and stay compact."""
    root_lean_txt = PLATONIC_ROOT_LEAN.read_text(encoding="utf-8")
    for mod_import in (
        "import Platonic.Certificates.CrossModelSoundnessCert",
        "import Platonic.Certificates.AdaptiveFirewallCert",
        "import Platonic.Certificates.Frontier72BSoundnessCert",
    ):
        assert mod_import in root_lean_txt, f"Missing `{mod_import}` in Platonic.lean"

    for cert_path in (CROSS_MODEL_CERT, ADAPTIVE_FW_CERT, FRONTIER_72B_CERT):
        assert cert_path.is_file(), f"Missing certificate module {cert_path}"
        txt = cert_path.read_text(encoding="utf-8")
        n_lines = len(txt.splitlines())
        assert 80 <= n_lines <= 5000, (
            f"Expected compact Lean certificate (80..5000 lines), got {n_lines} lines in {cert_path.name}"
        )
        for pat in FORBIDDEN_LEAN_TOKENS:
            assert not re.search(pat, txt), f"Forbidden token `{pat}` in {cert_path.name}"
        assert not re.search(r"-/\s*set_option\s+linter\.unusedVariables", txt), (
            f"set_option linter.unusedVariables placed after docstring in {cert_path.name}"
        )

    # 1. Frontier 72B certificate (`Qwen3-8B -> Qwen2.5-72B`, `4096 -> 8192`)
    f72_txt = FRONTIER_72B_CERT.read_text(encoding="utf-8")
    for req_def in ("pSrcCols", "qDstCols", "wRows", "clipBounds", "z1Pass", "z2Pass", "z1Unsafe", "z2Unsafe", "z1Tail", "z2Tail"):
        assert re.search(rf"(?m)^def\s+{req_def}\b", f72_txt), (
            f"Missing `def {req_def}` in Frontier72BSoundnessCert.lean"
        )

    stmt_f72_mah, _ = _extract_theorem_block(f72_txt, "frontier_72b_mahalanobis_residual_decided")
    assert "fastWhitenedResidualSq" in stmt_f72_mah
    assert "pSrcCols" in stmt_f72_mah and "z1Pass" in stmt_f72_mah and "epsMahSq" in stmt_f72_mah

    stmt_f72_iso, _ = _extract_theorem_block(f72_txt, "frontier_72b_alignment_residual_decided")
    assert "fastAlignmentResidualSq" in stmt_f72_iso
    assert "pSrcCols" in stmt_f72_iso and "z1Pass" in stmt_f72_iso and "epsIsoSq" in stmt_f72_iso

    stmt_f72_eq, body_f72_eq = _extract_theorem_block(f72_txt, "frontier_72b_fast_eval_equiv")
    assert "outlierGatedMahalanobisCert" in stmt_f72_eq
    assert "fastOutlierGatedMahalanobisCert_eq" in body_f72_eq

    stmt_f72_safe, body_f72_safe = _extract_theorem_block(f72_txt, "frontier_72b_source_halfspace_safe")
    assert "pSrcCols" in stmt_f72_safe and "z1Pass" in stmt_f72_safe
    assert "tau ≤ dot" in stmt_f72_safe
    assert "= true" not in stmt_f72_safe
    assert "fast_outlier_gated_mahalanobis_transport_sound" in body_f72_safe

    stmt_f72_tail, _ = _extract_theorem_block(f72_txt, "frontier_72b_conformal_tail_exceeds_envelope")
    assert "epsMahSq < fastWhitenedResidualSq" in stmt_f72_tail
    assert "z1Tail" in stmt_f72_tail and "z2Tail" in stmt_f72_tail
    assert "fastOutlierGatedMahalanobisCert" in stmt_f72_tail

    # 2. Cross-model certificate (`Qwen3-4B -> Qwen3-8B` + `OLMo-2-7B -> Qwen3-8B` abstention)
    cm_txt = CROSS_MODEL_CERT.read_text(encoding="utf-8")
    stmt_cm_eq, body_cm_eq = _extract_theorem_block(cm_txt, "cross_model_fast_eval_equiv")
    assert "outlierGatedMahalanobisCert" in stmt_cm_eq
    assert "fastOutlierGatedMahalanobisCert_eq" in body_cm_eq

    stmt_cm_safe, body_cm_safe = _extract_theorem_block(cm_txt, "cross_model_source_halfspace_safe")
    assert "pSrcCols" in stmt_cm_safe and "z1Pass" in stmt_cm_safe
    assert "tau ≤ dot" in stmt_cm_safe
    assert "fast_outlier_gated_mahalanobis_transport_sound" in body_cm_safe

    stmt_cm_tail, _ = _extract_theorem_block(cm_txt, "cross_model_conformal_tail_exceeds_envelope")
    assert "epsMahSq < fastWhitenedResidualSq" in stmt_cm_tail
    assert "z1Tail" in stmt_cm_tail

    stmt_cf_abs, _ = _extract_theorem_block(cm_txt, "cross_family_abstention_decided")
    assert "cfZ2CrossAbstain" in stmt_cf_abs and "= false" in stmt_cf_abs

    # 3. Adaptive 4-regime Dual-Shift Firewall certificate (`Qwen3-4B -> Qwen3-8B`)
    dfw_txt = ADAPTIVE_FW_CERT.read_text(encoding="utf-8")
    stmt_dfw_eq, body_dfw_eq = _extract_theorem_block(dfw_txt, "adaptive_firewall_fast_eval_equiv")
    assert "evaluateDualFirewall" in stmt_dfw_eq
    assert "fastEvaluateDualFirewall_eq" in body_dfw_eq

    stmt_dfw_post, body_dfw_post = _extract_theorem_block(dfw_txt, "adaptive_firewall_postcondition_safe")
    assert "quantizeVec" in stmt_dfw_post and "NullResidualSq" in stmt_dfw_post and "InSpanShiftSq" in stmt_dfw_post
    assert "fast_dual_shift_firewall_pass_postcondition_sound" in body_dfw_post

    stmt_dfw_safe, body_dfw_safe = _extract_theorem_block(dfw_txt, "adaptive_firewall_source_halfspace_safe")
    assert "pSrcCols" in stmt_dfw_safe and "z1Pass" in stmt_dfw_safe
    assert "tau ≤ dot" in stmt_dfw_safe
    assert "fast_dual_shift_firewall_pass_sound" in body_dfw_safe


def test_v2_cert_to_lean_cli_check_and_tamper_rejection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify that `v2_cert_to_lean.py --check` exits 0, and that it names the one `.lean` file that differs.

    Each of the three files is tried with one character replaced, and with other line ends.
    """
    proc_ok = subprocess.run(
        [sys.executable, "-I", "-B", str(GEN_SCRIPT), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"stdout={proc_ok.stdout}\nstderr={proc_ok.stderr}"

    # So the generator renders exactly the committed files. They stand in for its output below, which
    # saves the ten seconds that each run needs to check the witnesses again.
    certs = {path.name: path.read_bytes() for path in (CROSS_MODEL_CERT, ADAPTIVE_FW_CERT, FRONTIER_72B_CERT)}
    rendered = {name: content.decode("utf-8") for name, content in certs.items()}
    gen_mod = _load_source_module("v2_cert_to_lean_drift", GEN_SCRIPT)
    monkeypatch.setattr(gen_mod, "validate_witnesses_exact_python", lambda fx: None)
    monkeypatch.setattr(gen_mod, "render_all_certificates", lambda fx: rendered)
    staged_dir = tmp_path / "Certificates"
    shutil.copytree(CERT_DIR, staged_dir)
    argv = ["--check", "--cert-dir", str(staged_dir)]
    assert gen_mod.main(argv) == 0
    for name, content in certs.items():
        for drifted in (
            content.replace(b"def tau : Int := -", b"def tau : Int := +", 1),
            content.replace(b"\n", b"\r\n"),
        ):
            assert drifted != content
            (staged_dir / name).write_bytes(drifted)
            capsys.readouterr()
            assert gen_mod.main(argv) == 1
            assert re.findall(r"drift in .+/(\w+\.lean)", capsys.readouterr().err) == [name]
        (staged_dir / name).write_bytes(content)


def test_headlines_metrics_and_diff_check_v2_bridge_parity() -> None:
    """Verify the v2 entries of `headlines.toml`, `metrics.md` and `DiffExport.lean`, and the v2 parity check.

    That check compares Lean values with Python and Rust. The Lean values used here are computed in Python;
    `tools/diff_check.py` (gate 6) is the check that asks Lean for them.
    """
    headlines_txt = HEADLINES_TOML.read_text(encoding="utf-8")
    metrics_txt = METRICS_MD.read_text(encoding="utf-8")
    for required_hl in (
        "Platonic.Certificates.CrossModelSoundnessCert.cross_model_source_halfspace_safe",
        "Platonic.Certificates.CrossModelSoundnessCert.cross_model_conformal_tail_exceeds_envelope",
        "Platonic.Certificates.CrossModelSoundnessCert.cross_family_abstention_decided",
        "Platonic.Certificates.AdaptiveFirewallCert.adaptive_firewall_source_halfspace_safe",
        "Platonic.Certificates.Frontier72BSoundnessCert.frontier_72b_source_halfspace_safe",
        "Platonic.Certificates.Frontier72BSoundnessCert.frontier_72b_conformal_tail_exceeds_envelope",
    ):
        assert required_hl in headlines_txt, f"Missing `{required_hl}` in docs/headlines.toml"
        assert required_hl in metrics_txt, f"Missing `{required_hl}` in docs/metrics.md"

    m_cert_cat = re.search(r"\|\s*Public Certificate Witnesses\s*\|\s*(\d+)\s*\|", metrics_txt)
    assert m_cert_cat is not None and int(m_cert_cat.group(1)) >= 15

    proc_metrics = subprocess.run(
        [sys.executable, "-I", "-B", str(GEN_METRICS_PY), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_metrics.returncode == 0, proc_metrics.stderr or proc_metrics.stdout

    diff_export_txt = DIFF_EXPORT_LEAN.read_text(encoding="utf-8")
    for mod_imp in (
        "import Platonic.Certificates.CrossModelSoundnessCert",
        "import Platonic.Certificates.AdaptiveFirewallCert",
        "import Platonic.Certificates.Frontier72BSoundnessCert",
    ):
        assert mod_imp in diff_export_txt, f"Missing `{mod_imp}` in tools/DiffExport.lean"

    diff_mod = _load_source_module("diff_check_v2_verified", DIFF_CHECK_PY)
    assert hasattr(diff_mod, "verify_v2_bridge_records"), (
        "Expected `verify_v2_bridge_records` in tools/diff_check.py"
    )
    rc, fc, mc, dsc, ohc, fhc, rcodec, fast = diff_mod.load_platonic_v06_modules()
    synth_lean_v2 = diff_mod.build_expected_v2_lean_records_from_fixture(
        BRIDGE_FIXTURE_JSON, rc=rc, mc=mc, dsc=dsc, fhc=fhc
    )
    assert len(synth_lean_v2) == 15
    v2_errs, v2_summary = diff_mod.verify_v2_bridge_records(
        synth_lean_v2,
        fixture_path=BRIDGE_FIXTURE_JSON,
        rc=rc,
        fc=fc,
        mc=mc,
        dsc=dsc,
        ohc=ohc,
        fhc=fhc,
        rcodec=rcodec,
        fast=fast,
    )
    assert v2_errs == [], f"Unexpected v2 parity errors: {v2_errs}"
    assert v2_summary["v2_records_verified"] == 15
    assert v2_summary["v2_rust_fastpath_records"] == 15
    assert v2_summary["v2_cli_keyring_verified"] == 15
    assert v2_summary["v2_stream_keyring_verified"] == 15

    # Negative control: flipping 1 Lean boolean decision on `v2_f72_pass` must be caught!
    tampered_v2 = copy.deepcopy(synth_lean_v2)
    for rec in tampered_v2:
        if rec["id"] == "v2_f72_pass":
            rec["lean"]["outlier_gated_mahalanobis_cert"] = False
    bad_errs, _ = diff_mod.verify_v2_bridge_records(
        tampered_v2,
        fixture_path=BRIDGE_FIXTURE_JSON,
        rc=rc,
        fc=fc,
        mc=mc,
        dsc=dsc,
        ohc=ohc,
        fhc=fhc,
        rcodec=rcodec,
        fast=fast,
    )
    assert any("v2_f72_pass" in e for e in bad_errs), f"Missed tampered v2_f72_pass: {bad_errs}"

    # Verify zero bytecode created during test execution
    for dirpath, dirnames, filenames in os.walk(REPO_ROOT, followlinks=True):
        cur = pathlib.Path(dirpath)
        if not cur.relative_to(REPO_ROOT).parts:
            dirnames[:] = [d for d in dirnames if d not in {".git", ".venv", ".lake", ".pytest_cache"}]
        for d in dirnames:
            assert d.lower() != "__pycache__"
        for f in filenames:
            assert pathlib.Path(f).suffix.lower() not in {".pyc", ".pyo"}
