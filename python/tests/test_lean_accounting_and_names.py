from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]

OLD_OVERCLAIMING_THEOREMS = (
    "softmax_linear_identifiability",
    "hybrid_protocol_unconditional_safety",
    "frontier_hybrid_unconditional_safety",
    "canonical_hybrid_unconditional_safety",
    "canonical_hybrid_eliminates_both_continuous_and_lexical_stego",
    "hub_linear_calibration_complexity_strict_saving",
    "six_spoke_hub_beats_fifteen_pairwise_calibration_witness",
    "null_space_steganography_undetectable",
    "projected_firewall_annihilates_null_stego",
    "quantized_bottleneck_kills_subquantum_in_span",
    "multislot_bus_annihilates_null_and_subquantum",
    "hybrid_protocol_annihilates_continuous_stego",
    "massive_outlier_kills_isotropic_while_clipped_succeeds_witness",
    "dual_firewall_annihilates_null_and_subquantum",
    "hybrid_protocol_within_envelope_annihilates_stego",
)

RENAMED_THEOREMS = {
    "Platonic/SoftmaxIdentifiability.lean": "centered_logit_shift_affine_factorization",
    "Platonic/HybridProtocol.lean": "hybrid_protocol_conditional_envelope_safety",
    "Platonic/HubSwitchboard.lean": "canonical_hybrid_nullspace_and_within_class_fallback_invariance",
    "Platonic/HubSwitchboard.lean#edges": "star_graph_fewer_edges_than_complete_graph",
    "Platonic/HubSwitchboard.lean#witness": "six_spoke_star_edge_count_lt_fifteen_witness",
    "Platonic/NullSpaceStego.lean": "kernel_perturbation_invariant_under_linear_map",
    "Platonic/QuantizedFirewall.lean#kernel": "projection_invariant_under_kernel_perturbation",
    "Platonic/QuantizedFirewall.lean#cell": "quantized_code_invariant_within_cell_margin",
    "Platonic/MultiSlotBus.lean": "multislot_packet_invariant_under_kernel_and_cell_margin",
    "Platonic/HybridProtocol.lean#gate": "hybrid_bus_invariant_under_gate_preserving_perturbation",
    "Platonic/OutlierMoE.lean": "spike_defeats_unclipped_cert_clipped_passes_witness",
}

RENAMED_HELPER_THEOREMS = {
    "Platonic/HubSwitchboard.lean#frontier": "frontier_hybrid_conditional_envelope_safety",
    "Platonic/HubSwitchboard.lean#canonical": "canonical_hybrid_conditional_envelope_safety",
    "Platonic/HybridProtocol.lean#dual": "dual_firewall_invariant_under_gate_preserving_perturbation",
    "Platonic/HybridProtocol.lean#envelope": "hybrid_bus_invariant_within_envelope",
}


def test_old_overclaiming_theorem_names_absent() -> None:
    checked_paths = sorted((REPO_ROOT / "Platonic").rglob("*.lean")) + [
        REPO_ROOT / "Platonic.lean",
        REPO_ROOT / "scripts" / "run_lean_check.sh",
        REPO_ROOT / "tools" / "AxiomReport.lean",
        REPO_ROOT / "tools" / "DiffExport.lean",
        REPO_ROOT / "tools" / "gen_metrics.py",
        REPO_ROOT / "docs" / "headlines.toml",
        REPO_ROOT / "docs" / "metrics.md",
    ]
    hits: list[str] = []
    for path in checked_paths:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for old_name in OLD_OVERCLAIMING_THEOREMS:
            if re.search(rf"\b{re.escape(old_name)}\b", text):
                hits.append(f"{rel}: contains deprecated theorem name `{old_name}`")
    assert not hits, "Deprecated overclaiming theorem names remain:\n" + "\n".join(hits)


def test_renamed_theorems_present_and_identifiability_mode_updated() -> None:
    headlines_text = (REPO_ROOT / "docs" / "headlines.toml").read_text(encoding="utf-8")
    metrics_text = (REPO_ROOT / "docs" / "metrics.md").read_text(encoding="utf-8")
    for rel_key, new_name in RENAMED_THEOREMS.items():
        rel_path = rel_key.split("#", 1)[0]
        lean_text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert re.search(
            rf"^\s*theorem\s+{re.escape(new_name)}\b", lean_text, flags=re.MULTILINE
        ), f"Expected `theorem {new_name}` in {rel_path}"
        assert new_name in headlines_text, f"Expected `{new_name}` in docs/headlines.toml"
        assert re.search(
            rf"^#### `Platonic\.[A-Za-z0-9_.]+\.{re.escape(new_name)}`$",
            metrics_text,
            flags=re.MULTILINE,
        ), f"Expected `#### \\`Platonic.*.{new_name}\\`` in docs/metrics.md"

    for rel_key, new_helper in RENAMED_HELPER_THEOREMS.items():
        rel_path = rel_key.split("#", 1)[0]
        lean_text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert re.search(
            rf"^\s*theorem\s+{re.escape(new_helper)}\b", lean_text, flags=re.MULTILINE
        ), f"Expected `theorem {new_helper}` in {rel_path}"
        assert new_helper in metrics_text, f"Expected `{new_helper}` in docs/metrics.md"

    lean_check_sh = (REPO_ROOT / "scripts" / "run_lean_check.sh").read_text(encoding="utf-8")
    assert (
        "Platonic.SoftmaxIdentifiability.centered_logit_shift_affine_factorization"
        in lean_check_sh
    )


def test_spherical_bisim_cites_strict_contraction_caveat() -> None:
    spherical_text = (REPO_ROOT / "Platonic" / "SphericalBisim.lean").read_text(
        encoding="utf-8"
    )
    match = re.search(
        r"/--(?P<doc>(?:(?!-/).)*?)-/\s*theorem\s+contractive_neuralese_uniform_horizon_bound\b",
        spherical_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Missing docstring on contractive_neuralese_uniform_horizon_bound"
    assert (
        "scaledContractive_strict_forces_constant" in match.group("doc")
    ), "contractive_neuralese_uniform_horizon_bound docstring must cite scaledContractive_strict_forces_constant"

    headlines_text = (REPO_ROOT / "docs" / "headlines.toml").read_text(encoding="utf-8")
    hl_block = re.search(
        r'name\s*=\s*"Platonic\.SphericalBisim\.contractive_neuralese_uniform_horizon_bound"[\s\S]*?(?=\n\[\[(?:case|case\.headline)\]\]|\Z)',
        headlines_text,
    )
    assert hl_block is not None
    assert "scaledContractive_strict_forces_constant" in hl_block.group(0)


def test_linalg_shared_helpers_consolidated() -> None:
    linalg_text = (REPO_ROOT / "Platonic" / "LinAlg.lean").read_text(encoding="utf-8")
    for helper in (
        "bool_and_elim",
        "int_sq_nonneg",
        "mul_le_mul_nonneg_left",
        "mul_le_mul_nonneg_right",
        "int_le_of_sq_le_sq",
        "nonneg_of_pos_mul_nonneg",
    ):
        assert re.search(
            rf"^\s*theorem\s+{helper}\b", linalg_text, flags=re.MULTILINE
        ), f"Expected shared helper `theorem {helper}` in Platonic/LinAlg.lean"


def test_fast_residual_evaluators_and_soundness_wrappers() -> None:
    fast_eval_text = (REPO_ROOT / "Platonic" / "FastEval.lean").read_text(encoding="utf-8")
    for required_decl in (
        r"def\s+fastAlignmentResidualSq\b",
        r"def\s+fastWhitenedResidualSq\b",
        r"theorem\s+fastAlignmentResidualSq_eq_AlignmentResidualSq\b",
        r"theorem\s+fastWhitenedResidualSq_eq_WhitenedResidualSq\b",
        r"def\s+fastLen16384\b",
        r"def\s+fastAllRowsLen16384\b",
        r"m8Run16384\b",
        r"dotRun16384\b",
        r"n16Run16384\b",
    ):
        assert re.search(required_decl, fast_eval_text), (
            f"Missing `{required_decl}` in Platonic/FastEval.lean"
        )

    outlier_text = (REPO_ROOT / "Platonic" / "OutlierMoE.lean").read_text(encoding="utf-8")
    assert re.search(r"\bfastClipVec\b", outlier_text), (
        "Expected `fastClipVec` alias/definition in Platonic/OutlierMoE.lean"
    )
    outlier_thm = re.search(
        r"theorem\s+fast_outlier_gated_mahalanobis_transport_sound\b[^:]*:(?:(?![\r\n]\s*(?:theorem|private|def|example)\b)[\s\S])*?:=",
        outlier_text,
    )
    assert outlier_thm is not None, (
        "Missing `theorem fast_outlier_gated_mahalanobis_transport_sound` in Platonic/OutlierMoE.lean"
    )
    sig_om = outlier_thm.group(0)
    assert "fastOutlierGatedMahalanobisCert" in sig_om
    assert "fastWhitenedResidualSq" in sig_om
    assert "fastAlignmentResidualSq" in sig_om
    assert "tau ≤ dot" in sig_om

    dsf_text = (REPO_ROOT / "Platonic" / "DualShiftFirewall.lean").read_text(encoding="utf-8")
    assert "dsfM16Run16384" in dsf_text
    assert re.search(r"\bfastDualShiftFirewall\b", dsf_text), (
        "Expected `fastDualShiftFirewall` alias/definition in Platonic/DualShiftFirewall.lean"
    )
    dsf_thm = re.search(
        r"theorem\s+fast_dual_shift_firewall_pass_sound\b[^:]*:(?:(?![\r\n]\s*(?:theorem|private|def|example)\b)[\s\S])*?:=",
        dsf_text,
    )
    assert dsf_thm is not None, (
        "Missing `theorem fast_dual_shift_firewall_pass_sound` in Platonic/DualShiftFirewall.lean"
    )
    sig_dsf = dsf_thm.group(0)
    assert "PassQuantized" in sig_dsf
    assert "fastWhitenedResidualSq" in sig_dsf
    assert "fastAlignmentResidualSq" in sig_dsf
    assert "tau ≤ dot" in sig_dsf


def test_transparent_theorem_accounting_and_gen_metrics_hygiene() -> None:
    axiom_report_text = (REPO_ROOT / "tools" / "AxiomReport.lean").read_text(encoding="utf-8")
    for token in (
        "public_math_theorems",
        "public_evaluator_equiv_theorems",
        "public_certificate_theorems",
        "private_helper_theorems",
        "closedDecideCertificates",
        "requiresZeroAxioms",
        "_decided",
        "_exceeds_envelope",
    ):
        assert token in axiom_report_text, f"Missing `{token}` in tools/AxiomReport.lean"
    assert (
        "if certificateHeadlines.contains n || (`Platonic.Certificates).isPrefixOf m then"
        not in axiom_report_text
    ), "Blanket (`Platonic.Certificates).isPrefixOf m axs.isEmpty check must be replaced by requiresZeroAxioms"

    gen_metrics_text = (REPO_ROOT / "tools" / "gen_metrics.py").read_text(encoding="utf-8")
    # tools/gen_metrics.py must not name the machine that runs Lean: the host comes from
    # `--ssh-host` or PLATONIC_SSH_HOST. The scan looks for any mDNS host name: a run of
    # host-name characters followed by `.local`. The pattern has no lookbehind and no lookahead,
    # so the text around a name cannot hide it; the price is that an attribute access such as
    # `time.localtime` in tools/gen_metrics.py would be reported as well. The made-up probe host
    # shows that the scan sees a name in a string, in a URL, before a path, under a sub-domain
    # and with a longer suffix.
    mdns_host_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\.local")
    mdns_probe = "build-host" + ".local"
    for probe_text in (
        f'SSH_HOST = "{mdns_probe}"',
        f"ssh://{mdns_probe}",
        f"{mdns_probe}/x",
        f"lab.{mdns_probe}",
        f"{mdns_probe}domain",
    ):
        assert mdns_host_re.search(probe_text) is not None, (
            f"The mDNS host scan must see the made-up probe host in {probe_text!r}"
        )
    assert mdns_host_re.search("/usr/local/bin") is None, (
        "The mDNS host scan must not report a path component named `local`"
    )
    mdns_hit = mdns_host_re.search(gen_metrics_text)
    assert mdns_hit is None, (
        "Residual hardcoded mDNS host literal must be removed from tools/gen_metrics.py: "
        f"{mdns_hit.group(0)!r} (an attribute access such as time.localtime is reported too; "
        "rename or split it)"
    )
    assert "--ssh-host" in gen_metrics_text
    assert "PLATONIC_SSH_HOST" in gen_metrics_text

    metrics_text = (REPO_ROOT / "docs" / "metrics.md").read_text(encoding="utf-8")
    cat_values: dict[str, int] = {}
    for label in (
        "Public Mathematical Theorems",
        "Public Evaluator-Equivalence Lemmas",
        "Public Certificate Witnesses",
        "Private Helper Theorems",
    ):
        m = re.search(rf"\|\s*{re.escape(label)}\s*\|\s*(\d+)\s*\|", metrics_text)
        assert m is not None, f"Missing `{label}` row in docs/metrics.md"
        cat_values[label] = int(m.group(1))

    total_row = re.search(
        r"\|\s*(?:\*\*Total\*\*|TOTAL)\s*\|\s*(?:\*\*)?(\d+)(?:\*\*)?\s*\|\s*(?:\*\*)?(\d+)(?:\*\*)?\s*\|\s*(?:\*\*)?(\d+)(?:\*\*)?\s*\|",
        metrics_text,
    )
    assert total_row is not None, "Missing TOTAL row in docs/metrics.md"
    total_public = int(total_row.group(1)) + int(total_row.group(2))
    total_choice = int(total_row.group(3))
    assert total_choice == 0
    assert (
        cat_values["Public Mathematical Theorems"]
        + cat_values["Public Evaluator-Equivalence Lemmas"]
        + cat_values["Public Certificate Witnesses"]
        == total_public
    ), (
        "Public theorem categories must partition total public theorems cleanly "
        "(excluding Private Helper Theorems)"
    )
    assert cat_values["Public Mathematical Theorems"] > 0
    assert cat_values["Public Evaluator-Equivalence Lemmas"] > 0
    assert cat_values["Private Helper Theorems"] > 0

    choice_any = re.search(
        r"Constants of any kind using `Classical\.choice`[^:]*:\s*`?(\d+)`?",
        metrics_text,
    )
    assert choice_any is not None and int(choice_any.group(1)) == 0

    proc_selftest = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tools" / "gen_metrics.py"), "--self-test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_selftest.returncode == 0, proc_selftest.stderr or proc_selftest.stdout

    proc_check = subprocess.run(
        [sys.executable, "-I", "-B", str(REPO_ROOT / "tools" / "gen_metrics.py"), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_check.returncode == 0, proc_check.stderr or proc_check.stdout


def test_metrics_check_refuses_one_changed_number(tmp_path: Path) -> None:
    """`gen_metrics.py --check` accepts the committed docs/metrics.md, and refuses it with one count changed."""
    shutil.copytree(REPO_ROOT / "Platonic", tmp_path / "Platonic")
    for rel in (
        "lakefile.toml",
        "Platonic.lean",
        "docs/headlines.toml",
        "docs/metrics.md",
        "tools/AxiomReport.lean",
        "tools/gen_metrics.py",
    ):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, tmp_path / rel)
    # There is no `lake` on this PATH, so the file is compared with the Lean report embedded in it
    env = {name: value for name, value in os.environ.items() if name != "PLATONIC_SSH_HOST"}
    env["PATH"] = str(tmp_path)

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-B", str(tmp_path / "tools" / "gen_metrics.py"), "--check"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    committed = check()
    assert committed.returncode == 0, committed.stdout + committed.stderr

    metrics_path = tmp_path / "docs" / "metrics.md"
    changed, n_changed = re.subn(
        r"(?<=\| Public Mathematical Theorems \| )\d+",
        lambda count: str(int(count.group()) + 1),
        metrics_path.read_text(encoding="utf-8"),
    )
    assert n_changed == 1
    metrics_path.write_text(changed, encoding="utf-8")
    stale = check()
    assert stale.returncode == 1 and "docs/metrics.md is stale" in stale.stdout, stale.stdout + stale.stderr
