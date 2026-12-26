#!/usr/bin/env python3
"""Tests for the LaTeX arXiv monograph asset generator, pin gate, and standalone builder."""

from __future__ import annotations

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_PAPER_TOOL = REPO_ROOT / "tools" / "gen_paper_assets.py"
CHECK_PAPER_TOOL = REPO_ROOT / "tools" / "check_paper_pins.py"
BUILD_PAPER_TOOL = REPO_ROOT / "tools" / "build_paper.py"


def _git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _load_source_module(mod_name: str, path: Path) -> ModuleType:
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


def test_paper_tools_use_stdlib_only_and_execv_guard() -> None:
    """Enforce pure-stdlib imports and `posix.execv` `-I -B` guard on all 3 paper tools."""
    stdlib_names = getattr(sys, "stdlib_module_names", None)
    fallback_stdlib = {
        "__future__",
        "argparse",
        "ast",
        "fractions",
        "gzip",
        "hashlib",
        "html",
        "io",
        "json",
        "math",
        "os",
        "pathlib",
        "posix",
        "re",
        "shutil",
        "subprocess",
        "sys",
        "tarfile",
        "tempfile",
        "time",
        "tomllib",
        "typing",
        "urllib",
        "xml",
    }
    allowed = (set(stdlib_names) | {"__future__"}) if stdlib_names is not None else fallback_stdlib

    for script_path in (GEN_PAPER_TOOL, CHECK_PAPER_TOOL, BUILD_PAPER_TOOL):
        assert script_path.is_file() and not script_path.is_symlink(), f"Missing tool: {script_path}"
        src = script_path.read_text(encoding="utf-8")
        assert ("posix.execv" in src or "os.execv" in src) and '"-I"' in src and '"-B"' in src, (
            f"{script_path.name} missing execv -I -B guard"
        )
        script_allowed = (
            allowed | {"_pin_hygiene_shared", "refresh_v2_manifest"}
            if script_path == CHECK_PAPER_TOOL
            else allowed
        )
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
    assert shared_helper.is_file() and not shared_helper.is_symlink(), f"Missing shared helper: {shared_helper}"
    shared_src = shared_helper.read_text(encoding="utf-8")
    assert "sys.dont_write_bytecode = True" in shared_src
    shared_tree = ast.parse(shared_src, filename=str(shared_helper))
    for node in ast.walk(shared_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in allowed, f"Non-stdlib import {alias.name!r} in {shared_helper.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, f"Relative import forbidden in {shared_helper.name}"
            top = node.module.split(".")[0]
            assert top in allowed, f"Non-stdlib import {node.module!r} in {shared_helper.name}"


def test_gen_paper_assets_and_check_paper_pins_gates() -> None:
    """Enforce v2 paper asset generation, provenance/outcome-guard checks, bib fixes, and sober disclosures."""
    gen_proc = subprocess.run(
        [sys.executable, "-I", "-B", str(GEN_PAPER_TOOL), "--self-test", "--check", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen_proc.returncode == 0, f"gen_paper_assets failed:\nstdout={gen_proc.stdout}\nstderr={gen_proc.stderr}"
    assert "[OK]" in gen_proc.stdout

    chk_proc = subprocess.run(
        [sys.executable, "-I", "-B", str(CHECK_PAPER_TOOL), "--self-test", "--check", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_proc.returncode == 0, f"check_paper_pins failed:\nstdout={chk_proc.stdout}\nstderr={chk_proc.stderr}"
    assert "[OK]" in chk_proc.stdout

    help_proc = subprocess.run(
        [sys.executable, "-I", "-B", str(CHECK_PAPER_TOOL), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0 and "--verify-online" in help_proc.stdout

    cpins = _load_source_module("check_paper_pins", CHECK_PAPER_TOOL)

    # 1. Synthetic dry-run artifact (is_dry_run=True), outcome guard, 1-digit drift, & unpinned header dims
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        cpins._write_synthetic_paper_fixture(root)
        # Ensure clean v2 fixture passes
        errs_ok, _, _, _, _ = cpins.check_paper_repo(root)
        assert errs_ok == [], f"Synthetic fixture failed unexpectedly: {errs_ok}"

        # (a) Synthetic dry-run JSON in results/v2/
        v2_dir = root / "results" / "v2"
        v2_dir.mkdir(parents=True, exist_ok=True)
        dry_json = v2_dir / "synthetic_dry.json"
        dry_json.write_text(
            json.dumps(
                {
                    "provenance": {
                        "is_dry_run": True,
                        "git_dirty": False,
                        "git_commit": "0" * 40,
                        "script_path": "experiments/v2/exp_ok.py",
                        "script_sha256": "0" * 64,
                        "dataset_hashes": {"dummy": "0" * 64},
                    }
                }
            ),
            encoding="utf-8",
        )
        dry_errs = cpins.verify_v2_provenance(root)
        assert any(e.startswith("ERR_DRY_RUN_ARTIFACT") for e in dry_errs), dry_errs
        shutil.rmtree(v2_dir)

        # (b) Synthetic outcome-threshold guard in experiments/v2/
        exp_dir = root / "experiments" / "v2"
        exp_dir.mkdir(parents=True, exist_ok=True)
        bad_exp = exp_dir / "exp_bad_guard.py"
        bad_exp.write_text(
            "def eval_fn(acc: float) -> None:\n    if acc < 0.9:\n        raise ValueError('gate')\n",
            encoding="utf-8",
        )
        og_errs = cpins.scan_experiments_outcome_guards(root)
        assert any(e.startswith("ERR_OUTCOME_GUARD") for e in og_errs), og_errs
        shutil.rmtree(exp_dir)

        # (c) 1-digit drift in paper/generated/pins.tex
        pins_tex = root / "paper" / "generated" / "pins.tex"
        orig_pins = pins_tex.read_text(encoding="utf-8")
        pins_tex.write_text(orig_pins.replace("{0.9122}", "{0.9123}", 1), encoding="utf-8")
        drift_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert any(e.startswith("ERR_PIN_VALUE_MISMATCH") for e in drift_errs), drift_errs
        pins_tex.write_text(orig_pins, encoding="utf-8")

        # (d) Unpinned raw dimension/dataset header in .tex
        sec_path = root / "paper" / "sections" / "01_introduction.tex"
        orig_sec = sec_path.read_text(encoding="utf-8")
        sec_path.write_text(
            orig_sec + "\n\\subsection{Ablation at d=16 and N=200}\n",
            encoding="utf-8",
        )
        hdr_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert any(e.startswith("ERR_UNPINNED_HEADER_DIM") for e in hdr_errs), hdr_errs

        # (e) Forbidden overclaims
        sec_path.write_text(orig_sec + "\nZERO-STEGANOGRAPHY FIREWALLS READY TO FREEZE.\n", encoding="utf-8")
        claim_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert any(e.startswith("ERR_FORBIDDEN_CLAIM") for e in claim_errs), claim_errs
        # "formally verified" in any case and with any spacing: a LaTeX tie, a line break,
        # markup between the two words, a comment that ends the line
        for claim in (
            "\nThe runtime is formally verified.\n",
            "\nThe runtime is Formally~VERIFIED.\n",
            "\nThe runtime is formally\nverified.\n",
            "\nThe runtime is formally \\emph{verified}.\n",
            "\nThe runtime is \\textbf{formally} % note\n  verified.\n",
        ):
            sec_path.write_text(orig_sec + claim, encoding="utf-8")
            claim_errs, _, _, _, _ = cpins.check_paper_repo(root)
            assert any(
                e.startswith("ERR_FORBIDDEN_CLAIM: paper/sections/01_introduction.tex:") for e in claim_errs
            ), (claim, claim_errs)
        for plain in (
            "\nChecked informally; verified by hand.\n",
            # a blank line is a paragraph break: its two sides are not one phrase
            "\nThe bound is stated formally\n\nVerified by hand on one example.\n",
        ):
            sec_path.write_text(orig_sec + plain, encoding="utf-8")
            plain_errs, _, _, _, _ = cpins.check_paper_repo(root)
            assert not any(e.startswith("ERR_FORBIDDEN_CLAIM") for e in plain_errs), (plain, plain_errs)
        sec_path.write_text(orig_sec, encoding="utf-8")

        # (f) bib_verification.json moura2021lean4 volume check
        verif_p = root / "paper" / "bib_verification.json"
        orig_verif = verif_p.read_text(encoding="utf-8")
        bad_bib_ref = root / "paper" / "references.bib"
        orig_bib_ref = bad_bib_ref.read_text(encoding="utf-8")
        bad_bib_ref.write_text(
            orig_bib_ref
            + "\n@inproceedings{moura2021lean4,\n  title={The Lean 4 Theorem Prover},\n  author={Moura, L.},\n  year={2021},\n  volume={12699},\n  doi={10.1007/978-3-030-79876-5_37}\n}\n",
            encoding="utf-8",
        )
        vp_data = json.loads(orig_verif)
        vp_data["entries"].append(
            {
                "bib_key": "moura2021lean4",
                "identifier_type": "doi",
                "identifier": "10.1007/978-3-030-79876-5_37",
                "source_url": "https://doi.org/10.1007/978-3-030-79876-5_37",
                "http_status": 200,
                "volume": "12799",
                "verified_title": "The Lean 4 Theorem Prover",
                "verified_authors": ["Moura, L."],
                "year": 2021,
            }
        )
        vp_data["entry_count"] = len(vp_data["entries"])
        verif_p.write_text(json.dumps(vp_data), encoding="utf-8")
        bib_vol_errs, _ = cpins.check_bibliography(root)
        assert any(e.startswith("ERR_BIB_METADATA_MISMATCH") and "12699" in e for e in bib_vol_errs), bib_vol_errs
        bad_bib_ref.write_text(orig_bib_ref, encoding="utf-8")
        verif_p.write_text(orig_verif, encoding="utf-8")

        # (g) Generated table caption & header scanner
        gen_tbl_dir = root / "paper" / "generated" / "tables"
        gen_tbl_dir.mkdir(parents=True, exist_ok=True)
        probe_tbl = gen_tbl_dir / "tab_probe.tex"
        probe_tbl.write_text(
            "\\begin{table}[htbp]\n  \\caption{Grid at $\\alpha=0.05$ with $m \\in \\{64,256\\}$.}\n"
            "  \\begin{tabular}{lr}\n    \\toprule\n    A & B \\\\\n    \\midrule\n    x & 1 \\\\\n    \\bottomrule\n  \\end{tabular}\n\\end{table}\n",
            encoding="utf-8",
        )
        tbl_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert any(e.startswith("ERR_UNPINNED_METRIC") for e in tbl_errs), tbl_errs
        assert any(e.startswith("ERR_UNPINNED_HEADER_DIM") for e in tbl_errs), tbl_errs
        probe_tbl.unlink()

        # (g2) Generated figure caption scanner (ERR_UNPINNED_METRIC, ERR_UNPINNED_HEADER_DIM incl. batch=256)
        gen_fig_dir = root / "paper" / "generated" / "figures"
        gen_fig_dir.mkdir(parents=True, exist_ok=True)
        probe_fig = gen_fig_dir / "fig_probe.tex"
        probe_fig.write_text(
            "\\begin{figure}[htbp]\n"
            "  \\centering\n"
            "  \\begin{tikzpicture}\n"
            "    \\draw (0.15, 0.85) -- (1.25, 2.50);\n"
            "  \\end{tikzpicture}\n"
            "  \\caption{Throughput reaches 58.9 us at $k=64$, $\\mathrm{batch}=256$, $8,192$-D.}\n"
            "  \\label{fig:probe}\n"
            "\\end{figure}\n",
            encoding="utf-8",
        )
        fig_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert any(e.startswith("ERR_UNPINNED_METRIC") for e in fig_errs), fig_errs
        assert sum(1 for e in fig_errs if e.startswith("ERR_UNPINNED_HEADER_DIM")) >= 3, fig_errs
        probe_fig.write_text(
            "\\begin{figure}[htbp]\n"
            "  \\centering\n"
            "  \\begin{tikzpicture}\n"
            "    \\draw (0.15, 0.85) -- (1.25, 2.50);\n"
            "  \\end{tikzpicture}\n"
            "  \\caption{Verified CKA \\Pin{SiglipCka} and rate \\Pin{TrueSafePct}.}\n"
            "  \\label{fig:probe}\n"
            "\\end{figure}\n",
            encoding="utf-8",
        )
        fig_ok_errs, _, _, _, _ = cpins.check_paper_repo(root)
        assert fig_ok_errs == [], f"Pinned figure caption failed unexpectedly: {fig_ok_errs}"
        probe_fig.unlink()

        # (h) Missing manifest-listed artifact & unmanifested v2 JSON probes
        exp_dir.mkdir(parents=True, exist_ok=True)
        clean_exp = exp_dir / "exp_clean.py"
        clean_exp.write_text("x = 1\n", encoding="utf-8")
        clean_sha = hashlib.sha256(clean_exp.read_bytes()).hexdigest()
        v2_prov_dir = v2_dir / "provenance"
        v2_prov_dir.mkdir(parents=True, exist_ok=True)
        clean_json = v2_dir / "clean.json"
        clean_json.write_text(
            json.dumps(
                {
                    "provenance": {
                        "is_dry_run": False,
                        "git_dirty": False,
                        "git_commit": "0" * 40,
                        "script_path": "experiments/v2/exp_clean.py",
                        "script_sha256": clean_sha,
                        "dataset_hashes": {"d": "0" * 64},
                    }
                }
            ),
            encoding="utf-8",
        )
        man_bytes = clean_json.read_bytes()
        (v2_prov_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "artifacts": {
                        "results/v2/clean.json": {
                            "bytes": len(man_bytes),
                            "sha256": hashlib.sha256(man_bytes).hexdigest(),
                        },
                        "results/v2/provenance/cloud_pod_run.log": {
                            "bytes": 3,
                            "sha256": hashlib.sha256(b"ok\n").hexdigest(),
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        rogue_json = v2_dir / "rogue.json"
        rogue_json.write_text(clean_json.read_text(encoding="utf-8"), encoding="utf-8")
        man_errs = cpins.verify_v2_provenance(root)
        assert any(e.startswith("ERR_MISSING_MANIFEST_ARTIFACT") for e in man_errs), man_errs
        assert any(e.startswith("ERR_UNMANIFESTED_V2_ARTIFACT") for e in man_errs), man_errs
        shutil.rmtree(v2_dir)

        # (i) Offline mocked verify_bibliography_online: unknown identifier_type & empty moura2021lean4 volume
        (root / "paper" / "bib_verification.json").write_text(
            json.dumps(
                {
                    "entries": [
                        {
                            "bib_key": "badtype",
                            "identifier_type": "isbn",
                            "identifier": "978-0",
                            "verified_title": "Bad",
                        },
                        {
                            "bib_key": "moura2021lean4",
                            "identifier_type": "doi",
                            "identifier": "10.1007/978-3-030-79876-5_37",
                            "verified_title": "The Lean 4 Theorem Prover and Programming Language",
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

        class _MockResp:
            status = 200

            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self) -> "_MockResp":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        orig_urlopen = cpins.urllib.request.urlopen
        cpins.urllib.request.urlopen = lambda req, timeout=15.0: _MockResp(
            json.dumps({"message": {"title": ["The Lean 4 Theorem Prover and Programming Language"]}}).encode("utf-8")
        )
        try:
            onl_errs, onl_cnt = cpins.verify_bibliography_online(root)
        finally:
            cpins.urllib.request.urlopen = orig_urlopen
        assert any(e.startswith("ERR_ONLINE_BIB_UNSUPPORTED_TYPE") for e in onl_errs), onl_errs
        assert any(e.startswith("ERR_ONLINE_BIB_VOLUME_MISMATCH") for e in onl_errs), onl_errs
        assert onl_cnt == 0, onl_cnt

    # 2. Bibliography volume/date invariants, bib_verification.json sync, and main.tex metadata
    bib_text = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    assert re.search(r"@inproceedings\{moura2021lean4.*?volume\s*=\s*\{12699\}", bib_text, re.DOTALL), (
        "moura2021lean4 must use LNCS volume 12699"
    )
    assert re.search(r"@article\{balestriero2026jepa.*?year\s*=\s*\{2026\}", bib_text, re.DOTALL), (
        "balestriero2026jepa must have year 2026"
    )
    verif_live = json.loads((REPO_ROOT / "paper" / "bib_verification.json").read_text(encoding="utf-8"))
    moura_recs = [e for e in verif_live["entries"] if e.get("bib_key") == "moura2021lean4"]
    assert len(moura_recs) == 1 and str(moura_recs[0].get("volume")) == "12699", moura_recs
    bbl_text = (REPO_ROOT / "paper" / "main.bbl").read_text(encoding="utf-8")
    assert "12699" in bbl_text and "12799" not in bbl_text, "paper/main.bbl must cite LNCS volume 12699"
    main_tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    assert "\\hypersetup{" in main_tex and "Platonic Safe-Latent Firewalls" in main_tex and "v2.0" in main_tex
    sae_tbl_txt = (REPO_ROOT / "paper" / "generated" / "tables" / "tab_sae_polyhedral_cells.tex").read_text(encoding="utf-8")
    assert "0.05" not in sae_tbl_txt and "\\Pin{SaeConformalAlpha}" in sae_tbl_txt
    kurt_tbl_txt = (REPO_ROOT / "paper" / "generated" / "tables" / "tab_kurtosis_scale_depths.tex").read_text(encoding="utf-8")
    assert "84.0" in kurt_tbl_txt and "6,805.3" in kurt_tbl_txt and "\\Pin{KurtSiglipPeakDepth}" in kurt_tbl_txt
    pareto_tbl_txt = (REPO_ROOT / "paper" / "generated" / "tables" / "tab_hybrid_bus_pareto.tex").read_text(encoding="utf-8")
    assert "PCR2} B [CI]" in pareto_tbl_txt and "[3,022.3,3,362.6]" in pareto_tbl_txt
    coc_tbl_txt = (REPO_ROOT / "paper" / "generated" / "tables" / "tab_coconut_peft_lora.tex").read_text(encoding="utf-8")
    assert "\\Pin{CocTransferNSafe}/\\Pin{CocTransferNTest}" in coc_tbl_txt and "(250/500)" in coc_tbl_txt
    repro_tex = (REPO_ROOT / "paper" / "appendices" / "C_reproducibility_ledger.tex").read_text(encoding="utf-8")
    assert "\\texttt{premise\\textbackslash nhypothesis}" in repro_tex
    assert "\\texttt{premise\\textbackslash n\\textbackslash hypothesis}" not in repro_tex

    # 3. Disclosures, zero forbidden overclaims, and zero leaked IPs/paths across paper/ and README.md
    paper_texts = [
        p.read_text(encoding="utf-8")
        for p in sorted((REPO_ROOT / "paper").rglob("*"))
        if p.is_file() and "build/" not in p.as_posix() and p.suffix in {".tex", ".bib", ".bbl"}
    ]
    joined_paper = "\n".join(paper_texts)
    assert re.search(r"\\(?:sub)*section\*?\{[^}]*AI Assistance", joined_paper, re.IGNORECASE), (
        "paper/ must contain an explicit AI Assistance disclosure section"
    )
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^#{1,4}\s+.*AI Assistance", readme_text, re.MULTILINE | re.IGNORECASE), (
        "README.md must contain an explicit AI Assistance disclosure section"
    )

    pin_shared = _load_source_module(
        "_pin_hygiene_shared_paper_test", REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    )
    forbidden_re = pin_shared.FORBIDDEN_CLAIM_RE
    leak_re = pin_shared.PRIVATE_LEAK_RE
    for label, txt in (("paper/", joined_paper), ("README.md", readme_text)):
        assert not forbidden_re.search(txt), f"Forbidden overclaim in {label}: {forbidden_re.findall(txt)}"
        assert not leak_re.search(txt), f"Leaked host/path in {label}: {leak_re.findall(txt)}"


def test_build_paper_selftest_and_abstract_length() -> None:
    """Run `build_paper.py --self-test` and check the limits on the abstract's length and on layout.

    This does not compile the paper. `tools/build_paper.py --build --check-arxiv` (gate 11) does.
    """
    bld = _load_source_module("build_paper", BUILD_PAPER_TOOL)
    assert bld.MAX_OVERFULL_HBOX_PT <= 10.0, f"Expected MAX_OVERFULL_HBOX_PT <= 10.0, got {bld.MAX_OVERFULL_HBOX_PT}"

    st_proc = subprocess.run(
        [sys.executable, "-I", "-B", str(BUILD_PAPER_TOOL), "--self-test", "--root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert st_proc.returncode == 0, f"stdout={st_proc.stdout}\nstderr={st_proc.stderr}"
    assert "[OK]" in st_proc.stdout

    # Expanded abstract length gate: live abstract <= 1850 chars AND 2,000-char abstract rejected
    abs_len, _ = bld.measure_expanded_abstract_chars(REPO_ROOT)
    assert 400 <= abs_len <= 1850, f"Expanded abstract length {abs_len} violates <= 1850 limit"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_repo = Path(tmp) / "repo"
        (tmp_repo / "paper" / "generated").mkdir(parents=True, exist_ok=True)
        (tmp_repo / "paper" / "generated" / "pins.tex").write_text("", encoding="utf-8")
        (tmp_repo / "paper" / "metadata.tex").write_text(
            "\\begin{abstract}\n" + ("word " * 420) + "\n\\end{abstract}\n",
            encoding="utf-8",
        )
        abs_errs = bld.check_abstract_length(tmp_repo)
        assert any(e.startswith("ERR_ABSTRACT_TOO_LONG") for e in abs_errs), abs_errs


def test_a_failed_build_leaves_no_final_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--copy-pdf` calls the final PDF verified, so only a build that passed may leave one."""
    bld = _load_source_module("build_paper_final_pdf", BUILD_PAPER_TOOL)
    build_dir = tmp_path / "paper" / "build"
    build_dir.mkdir(parents=True)
    (tmp_path / "paper" / "main.tex").write_text("", encoding="utf-8")
    metadata = tmp_path / "paper" / "metadata.tex"
    pages = f"Output written on main.pdf ({bld.MIN_EXPECTED_PAGES} pages, 9 bytes).\n"

    def build(log: str = "", exit_code: int = 0, abstract: str = "Short.") -> None:
        def imitated_compile(*_: object, **__: object) -> subprocess.CompletedProcess[str]:
            (build_dir / "main.pdf").write_bytes(b"%PDF " + log.encode("utf-8"))
            (build_dir / "main.bbl").write_text(
                "\\begin{thebibliography}{1}\n\\bibitem{a}\n", encoding="utf-8"
            )
            (build_dir / "main.log").write_text(log + pages, encoding="utf-8")
            return subprocess.CompletedProcess([], exit_code, "", "")

        monkeypatch.setattr(bld, "run_tectonic_compile", imitated_compile)
        metadata.write_text(f"\\begin{{abstract}}{abstract}\\end{{abstract}}\n", encoding="utf-8")
        bld.build_monograph(tmp_path)

    missing_entry = "LaTeX Warning: Citation `ghost2020' on page 3 undefined on input line 7.\n"
    for error, failure in (
        ("ERR_LOG_AUDIT_FAILED", {"log": missing_entry}),
        ("ERR_TECTONIC_BUILD_FAILED", {"exit_code": 1}),
        ("ERR_ABSTRACT_CHECK_FAILED", {"abstract": "word " * 420}),
    ):
        build()
        bld.copy_verified_pdf(tmp_path, tmp_path / "copy.pdf")
        assert (tmp_path / "copy.pdf").read_bytes() == b"%PDF "
        with pytest.raises(RuntimeError, match=error):
            build(**failure)
        with pytest.raises(FileNotFoundError, match="ERR_MISSING_BUILT_PDF"):
            bld.copy_verified_pdf(tmp_path, tmp_path / "copy.pdf")


def test_paper_gitignore_and_main_bbl_hygiene() -> None:
    """Verify `paper/build/` artifacts are git-ignored, generated TeX & `main.bbl` tracked, zero binaries."""
    env = _git_env()
    ignored_probes = (
        "paper/build/platonic_neuralese_monograph.pdf",
        "paper/build/platonic_neuralese_arxiv.tar.gz",
    )
    if (REPO_ROOT / ".git").exists():
        for rel_ignored in ignored_probes:
            ign = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", rel_ignored],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert ign.returncode == 0, f"{rel_ignored} is not matched by .gitignore"

        tracked = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            env=env,
            text=True,
        ).splitlines()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            probe_repo = Path(tmp) / "gitignore_probe"
            probe_repo.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "-C", str(probe_repo), "init", "-q"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            shutil.copy2(REPO_ROOT / ".gitignore", probe_repo / ".gitignore")
            paper_gitignore = REPO_ROOT / "paper" / ".gitignore"
            if paper_gitignore.is_file():
                (probe_repo / "paper").mkdir(parents=True, exist_ok=True)
                shutil.copy2(paper_gitignore, probe_repo / "paper" / ".gitignore")
            for rel_ignored in ignored_probes:
                ign = subprocess.run(
                    ["git", "-C", str(probe_repo), "check-ignore", "-q", rel_ignored],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert ign.returncode == 0, f"{rel_ignored} is not matched by .gitignore"

        prune_top_dirs = {".git", ".venv", ".lake", ".pytest_cache", ".superpowers"}
        prune_rel_dirs = {
            ("paper", "build"),
            ("runtime", "build"),
            ("runtime", "platonic_fastcert_rs", "target"),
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
            for fname in sorted(filenames):
                tracked.append((cur / fname).relative_to(REPO_ROOT).as_posix())

    bad_tracked = [
        p for p in tracked if p.lower().endswith((".pdf", ".tar.gz", ".tgz", ".pyc", ".pyo"))
    ]
    assert bad_tracked == [], f"Forbidden binary/archive files tracked in git: {bad_tracked}"

    tracked_set = set(tracked)
    for req_tracked in ("paper/generated/pins.tex", "paper/generated/appendix_headlines.tex", "paper/main.bbl"):
        assert req_tracked in tracked_set, f"{req_tracked} must be git-tracked for cold-checkout arXiv builds"

    main_bbl = REPO_ROOT / "paper" / "main.bbl"
    assert main_bbl.is_file() and not main_bbl.is_symlink(), "paper/main.bbl must exist"
    bbl_txt = main_bbl.read_text(encoding="utf-8")
    assert "\\begin{thebibliography}" in bbl_txt and "\\bibitem" in bbl_txt


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
