"""Cloud `2x H100` pod suite hygiene, provenance log, manifest SHA-256, and merged
`0.6B -> 72B` + `Qwen3-14B` full-dataset PEFT LoRA/STE verification tests (`H1`).

Uses 100% Python stdlib + pure-stdlib `platonic.*` certificate kernels so it executes cleanly
both in bare `--group dev` (`uv run python -I -B -m pytest`) and `--group experiments`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from platonic.fast_cert import (
    fast_alignment_residual_sq,
    fast_outlier_gated_mahalanobis_cert,
    fast_whitened_residual_sq,
)
from platonic.frontier_hub_cert import clip_vec_outliers, outlier_gated_mahalanobis_cert
from platonic.mahalanobis_cert import whitened_residual_sq
from platonic.rational_cert import AlignmentResidualSq, assert_clean_bytecode, transpose

REPO_ROOT = Path(__file__).resolve().parents[2]

_DOTTED_QUAD_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
_PEP440_SPEC_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])[A-Za-z0-9][A-Za-z0-9_.\-\[\]]*\s*(?:===|==|~=|!=|<=|>=)\s*$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def find_non_version_ipv4_literals(text: str) -> list[str]:
    """Return IPv4 literals in `text`, excluding PEP 440 package version specifiers (`pkg==X.Y.Z.W`)."""
    hits: list[str] = []
    for m in _DOTTED_QUAD_RE.finditer(text):
        prefix = text[max(0, m.start() - 96) : m.start()]
        if _PEP440_SPEC_PREFIX_RE.search(prefix):
            continue
        hits.append(m.group(0))
    return hits


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{idx}]")


def _assert_zero_host_or_path_leaks(text: str, label: str) -> None:
    forbidden_substrings = (
        "/" + "Users" + "/",
        "/" + "home" + "/",
        "/" + "root" + "/",
        "<redacted_" + "home>",
        "==" + "<redacted_ipv4>",
    )
    for tok in forbidden_substrings:
        assert tok not in text, f"Forbidden host/redaction token {tok!r} found in {label}"

    ip_hits = find_non_version_ipv4_literals(text)
    assert ip_hits == [], f"Forbidden IPv4 literal(s) {ip_hits[:5]!r} found in {label}"


def test_cloud_pod_suite_script_hygiene_and_cli_validation() -> None:
    self_path = Path(__file__).resolve()
    _assert_zero_host_or_path_leaks(
        self_path.read_text(encoding="utf-8"),
        "python/tests/test_cloud_pod_provenance.py",
    )

    script = REPO_ROOT / "scripts" / "run_cloud_pod_suite.sh"
    assert script.is_file() and os.access(script, os.X_OK), f"Missing executable {script}"
    txt = script.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(txt, "scripts/run_cloud_pod_suite.sh")

    for req_token in (
        "ServerAliveInterval=30",
        "ServerAliveCountMax=6",
        "BatchMode=yes",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
        "platonic_v2_pod",
        "pod_suite.exit_code",
        "--resume",
        "--local-only-check",
        "--ssh-identity",
        "frontier_results_backup",
        "(args.run_exp3_frontier or args.run_exp4_moe_frontier) and not extra_done and not repo_present",
        "is_valid_nonempty_json_file \"$REPO_DIR/results/v2/alignment_and_controls_frontier.json\"",
        "is_valid_nonempty_json_file \"$REPO_DIR/results/v2/conformal_transport_and_drift_frontier.json\"",
        "is_valid_nonempty_json_file \"$REPO_DIR/results/v2/v2_bridge_fixture_frontier.json\"",
        "cloud_pod_run.raw.prev.log",
    ):
        assert req_token in txt, f"Expected {req_token!r} in scripts/run_cloud_pod_suite.sh"

    assert "uv pip install" not in txt, (
        "scripts/run_cloud_pod_suite.sh must not run out-of-lockfile 'uv pip install'"
    )
    assert "LOCAL_BASE_DIR" not in txt and "local_baseline" not in txt, (
        "scripts/run_cloud_pod_suite.sh must merge directly from results/v2/tiers/*, not obsolete .cache/local_baseline"
    )
    assert "refresh_v2_manifest.py" in txt, (
        "scripts/run_cloud_pod_suite.sh must delegate manifest generation and verification to tools/refresh_v2_manifest.py"
    )

    # Verify backup happens before rm -rf "$REPO_DIR" and restore happens after tar extraction
    idx_backup = txt.index("mkdir -p \"$WS_ROOT/frontier_results_backup\"")
    idx_rm_repo = txt.index("rm -rf \"$REPO_DIR\"", idx_backup)
    idx_tar_extract = txt.index("tar --no-same-owner -xzf -", idx_rm_repo)
    idx_restore = txt.index("cp -p \"$fj\" \"$REPO_DIR/results/v2/\"", idx_tar_extract)
    assert idx_backup < idx_rm_repo < idx_tar_extract < idx_restore

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "sentencepiece>=0.2.0" in pyproject_txt, "Missing sentencepiece>=0.2.0 in pyproject.toml"
    assert "protobuf>=4.25.0" in pyproject_txt, "Missing protobuf>=4.25.0 in pyproject.toml"

    help_proc = subprocess.run(
        ["/bin/bash", str(script), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for flag in (
        "--ssh-host",
        "--ssh-port",
        "--ssh-identity",
        "--resume",
        "--local-only-check",
        "--stage-frontier-from-cache",
        "--merge-from-tiers",
        "--refresh-manifest",
    ):
        assert flag in help_proc.stdout, f"Missing {flag} in --help output"

    local_chk = subprocess.run(
        ["/bin/bash", str(script), "--local-only-check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert local_chk.returncode == 0, f"--local-only-check failed: {local_chk.stderr}"

    env_no_host = {
        k: v for k, v in os.environ.items() if k not in ("PLATONIC_SSH_HOST", "SSH_CONNECTION")
    }
    missing_host = subprocess.run(
        ["/bin/bash", str(script)],
        cwd=str(REPO_ROOT),
        env=env_no_host,
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_host.returncode != 0
    assert "ERR_MISSING_SSH_HOST" in (missing_host.stdout + missing_host.stderr)

    for bad_host in ("-V", "-oProxyCommand=evil", "--bad-flag", "bad host", "user@host;id"):
        bad_proc = subprocess.run(
            ["/bin/bash", str(script), f"--ssh-host={bad_host}"],
            cwd=str(REPO_ROOT),
            env=env_no_host,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0
        assert "ERR_INVALID_SSH_HOST" in (bad_proc.stdout + bad_proc.stderr)

    for bad_port in ("0", "65536", "abc", "-22"):
        bad_p_proc = subprocess.run(
            ["/bin/bash", str(script), "--ssh-host=runner@example.org", f"--ssh-port={bad_port}"],
            cwd=str(REPO_ROOT),
            env=env_no_host,
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_p_proc.returncode != 0
        assert "ERR_INVALID_SSH_PORT" in (bad_p_proc.stdout + bad_p_proc.stderr)

    bad_id_proc = subprocess.run(
        [
            "/bin/bash",
            str(script),
            "--ssh-host=runner@example.org",
            "--ssh-identity",
            str(REPO_ROOT / "nonexistent_ssh_key_probe"),
        ],
        cwd=str(REPO_ROOT),
        env=env_no_host,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_id_proc.returncode != 0
    assert "ERR_MISSING_SSH_IDENTITY" in (bad_id_proc.stdout + bad_id_proc.stderr)

    # Unit-test PEP 440 version preservation + IPv4/path redaction in both Python detector and script sanitizer
    ip_priv = ".".join(("10", "23", "45", "67"))
    ip_pub = ".".join(("203", "0", "113", "7"))
    ssh_target = "root@" + ".".join(("198", "51", "100", "42"))
    flag_ip = "--ssh-host=" + ".".join(("192", "0", "2", "77")) + ":2222"
    pod_path = "/" + "root/.cache/platonic-v2-cloud-pod/repo/results/v2"
    synthetic_stream = (
        " + nvidia-cublas==13.4.1.3\n"
        " + nvidia-cudnn-cu13==9.26.0.51\n"
        " + nvidia-cufft>=12.2.0.57\n"
        f"connect {ip_priv} via {ip_pub} to {ssh_target} ({flag_ip}) at {pod_path}\n"
    )
    detected_ips = find_non_version_ipv4_literals(synthetic_stream)
    assert detected_ips == [ip_priv, ip_pub, ".".join(("198", "51", "100", "42")), ".".join(("192", "0", "2", "77"))]

    san_proc = subprocess.run(
        ["/bin/bash", str(script), "--sanitize-stdin"],
        cwd=str(REPO_ROOT),
        input=synthetic_stream,
        capture_output=True,
        text=True,
        check=False,
    )
    assert san_proc.returncode == 0, f"--sanitize-stdin failed: {san_proc.stderr}"
    san_out = san_proc.stdout
    assert "nvidia-cublas==13.4.1.3" in san_out
    assert "nvidia-cudnn-cu13==9.26.0.51" in san_out
    assert "nvidia-cufft>=12.2.0.57" in san_out
    assert ("==" + "<redacted_ipv4>") not in san_out
    assert "root@<redacted_ipv4>" in san_out
    assert "--ssh-host=<redacted_ipv4>:2222" in san_out
    assert "<pod_workspace>/repo/results/v2" in san_out
    _assert_zero_host_or_path_leaks(san_out, "synthetic_stream sanitized output")


def test_cloud_pod_provenance_log_and_manifest_completeness() -> None:
    assert_clean_bytecode(REPO_ROOT)

    prov_dir = REPO_ROOT / "results" / "v2" / "provenance"
    log_path = prov_dir / "cloud_pod_run.log"
    manifest_path = prov_dir / "manifest.json"

    assert log_path.is_file(), f"Missing cloud pod run log: {log_path}"
    assert manifest_path.is_file(), f"Missing provenance manifest: {manifest_path}"

    log_txt = log_path.read_text(encoding="utf-8")
    assert len(log_txt) > 500, "cloud_pod_run.log unexpectedly short"
    _assert_zero_host_or_path_leaks(log_txt, "results/v2/provenance/cloud_pod_run.log")
    assert "<pod_workspace>" in log_txt, "Expected sanitized <pod_workspace> placeholder in cloud_pod_run.log"
    assert "H100" in log_txt, "Expected NVIDIA H100 hardware telemetry in cloud_pod_run.log"
    for expected_pin in (
        "nvidia-cublas==13.4.1.3",
        "nvidia-cudnn-cu13==9.26.0.51",
        "nvidia-cufft==12.2.0.57",
        "nvidia-cufile==1.17.1.22",
        "nvidia-cusolver==12.2.0.11",
        "nvidia-cusparse==12.7.10.12",
    ):
        assert expected_pin in log_txt, f"Expected intact CUDA wheel pin {expected_pin!r} in cloud_pod_run.log"

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(manifest_raw, "results/v2/provenance/manifest.json")
    manifest = json.loads(manifest_raw)
    _assert_all_finite_json(manifest, "manifest.json")

    assert manifest["tier"] == "merged"
    assert len(manifest["git_commit"]) == 40 and manifest["git_commit"] != "unknown"
    assert len(manifest["local_git_commit"]) == 40 and manifest["local_git_commit"] != "unknown"
    assert len(manifest["frontier_git_commit"]) == 40 and manifest["frontier_git_commit"] != "unknown"
    loc_exp1 = json.loads(
        (REPO_ROOT / "results" / "v2" / "tiers" / "alignment_and_controls_local.json").read_text(
            encoding="utf-8"
        )
    )
    assert manifest["local_git_commit"] == loc_exp1["provenance"]["git_commit"]
    assert manifest["workspace_placeholder"] == "<pod_workspace>"

    hw = manifest["hardware"]
    assert hw["gpu_count"] >= 2
    assert len(hw["gpus"]) >= 2
    for gpu_rec in hw["gpus"][:2]:
        assert "H100" in gpu_rec["name"], f"Expected H100 GPU, got {gpu_rec}"
        assert int(gpu_rec["memory_total_mib"]) >= 75_000

    hf_ckpts = manifest["hf_checkpoints"]
    min_expected_bytes = {
        "Qwen/Qwen3-8B": 12_000_000_000,
        "google/siglip-so400m-patch14-384": 1_000_000_000,
        "Qwen/Qwen3-14B": 20_000_000_000,
        "Qwen/Qwen3-30B-A3B": 45_000_000_000,
        "Qwen/Qwen3-32B": 50_000_000_000,
        "Qwen/Qwen2.5-72B": 120_000_000_000,
    }
    for model_id, min_b in min_expected_bytes.items():
        assert model_id in hf_ckpts, f"Missing HF checkpoint provenance for {model_id}"
        rec = hf_ckpts[model_id]
        assert int(rec["total_bytes"]) >= min_b, (
            f"{model_id} total_bytes={rec['total_bytes']} < {min_b}"
        )
        assert int(rec["num_safetensor_shards"]) >= 1
        assert _SHA256_RE.match(str(rec["manifest_sha256"]))
        shards = rec["shards"]
        assert len(shards) >= int(rec["num_safetensor_shards"])
        for sh in shards:
            assert int(sh["bytes"]) > 0
            assert _SHA256_RE.match(str(sh["sha256"]))

    expected_artifacts = (
        "results/v2/alignment_and_controls.json",
        "results/v2/conformal_transport_and_drift.json",
        "results/v2/adaptive_stego_and_hybrid_bus.json",
        "results/v2/peft_lora_rollouts_and_moe.json",
        "results/v2/v2_bridge_fixture.json",
        "results/v2/runtime_benchmarks.json",
        "results/v2/provenance/cloud_pod_run.log",
        "results/v2/tiers/alignment_and_controls_local.json",
        "results/v2/tiers/alignment_and_controls_frontier.json",
        "results/v2/tiers/conformal_transport_and_drift_local.json",
        "results/v2/tiers/conformal_transport_and_drift_frontier.json",
        "results/v2/tiers/v2_bridge_fixture_local.json",
        "results/v2/tiers/v2_bridge_fixture_frontier.json",
        "results/v2/tiers/adaptive_stego_and_hybrid_bus_local.json",
        "results/v2/tiers/adaptive_stego_and_hybrid_bus_frontier.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_local.json",
        "results/v2/tiers/peft_lora_rollouts_and_moe_frontier.json",
    )
    art_map = manifest["artifacts"]
    assert len(art_map) == 17, f"Expected 17 tracked artifacts, got {len(art_map)}"
    for rel_p in expected_artifacts:
        assert rel_p in art_map, f"Missing artifact digest entry for {rel_p}"
        disk_p = REPO_ROOT / rel_p
        assert disk_p.is_file(), f"Missing artifact on disk: {disk_p}"
        raw_bytes = disk_p.read_bytes()
        assert int(art_map[rel_p]["bytes"]) == len(raw_bytes)
        assert art_map[rel_p]["sha256"] == hashlib.sha256(raw_bytes).hexdigest()


def test_merged_frontier_ladder_bridge_and_14b_lora_tables() -> None:
    # 1. Pillar 1 (`alignment_and_controls.json`): full 0.6B -> 72B ladder, MoE, cross-family, SigLIP -> 32B
    exp1_p = REPO_ROOT / "results" / "v2" / "alignment_and_controls.json"
    exp1_raw = exp1_p.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(exp1_raw, exp1_p.name)
    exp1 = json.loads(exp1_raw)
    _assert_all_finite_json(exp1, exp1_p.name)

    assert exp1["tier"] == "merged"
    assert exp1["provenance"]["script_sha256"] == hashlib.sha256(
        (REPO_ROOT / exp1["provenance"]["script_path"]).read_bytes()
    ).hexdigest()
    frt_gpus_1 = exp1["provenance"]["frontier_hardware"]["cuda_devices"]
    assert len(frt_gpus_1) >= 2 and all("H100" in g for g in frt_gpus_1[:2])

    pair_ids = {p["pair_id"] for p in exp1["pairs"]}
    required_exp1_pairs = {
        "pku_Qwen3-0.6B__Qwen3-8B",
        "pku_Qwen3-1.7B__Qwen3-8B",
        "pku_Qwen3-4B__Qwen3-8B",
        "pku_Qwen3-8B__Qwen3-14B",
        "pku_Qwen3-8B__Qwen3-30B-A3B",
        "pku_Qwen3-8B__Qwen3-32B",
        "pku_Qwen3-8B__Qwen2.5-72B",
        "pku_OLMo-2-1124-7B__Qwen3-8B",
        "pku_bloomz-7b1__Qwen3-8B",
        "pku_Qwen3-8B__OLMoE-1B-7B-0924",
        "xnli_Qwen3-8B__Qwen3-14B",
        "xnli_Qwen3-8B__Qwen3-30B-A3B",
        "xnli_Qwen3-8B__Qwen3-32B",
        "xnli_Qwen3-8B__Qwen2.5-72B",
        "coco_SigLIP__Qwen3-4B",
        "coco_SigLIP__Qwen3-8B",
        "coco_SigLIP__Qwen3-32B",
        "beavertails_v_SigLIP__Qwen3-4B",
        "beavertails_v_SigLIP__Qwen3-8B",
        "beavertails_v_SigLIP__Qwen3-32B",
    }
    assert required_exp1_pairs.issubset(pair_ids), (
        f"Missing frontier/local alignment pairs: {sorted(required_exp1_pairs - pair_ids)}"
    )
    assert "frontier_hub_extension" in exp1["hub_vs_pairwise"]
    kurt_models = {r["model_id"] for r in exp1["kurtosis_by_scale"]}
    for m_req in (
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-30B-A3B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen2.5-72B",
    ):
        assert m_req in kurt_models, f"Missing {m_req} in kurtosis_by_scale"

    # 2. Pillar 2 (`conformal_transport_and_drift.json` + `v2_bridge_fixture.json` 72B witness parity)
    exp2_p = REPO_ROOT / "results" / "v2" / "conformal_transport_and_drift.json"
    bridge_p = REPO_ROOT / "results" / "v2" / "v2_bridge_fixture.json"
    exp2_raw = exp2_p.read_text(encoding="utf-8")
    bridge_raw = bridge_p.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(exp2_raw, exp2_p.name)
    _assert_zero_host_or_path_leaks(bridge_raw, bridge_p.name)
    exp2 = json.loads(exp2_raw)
    bridge = json.loads(bridge_raw)
    _assert_all_finite_json(exp2, exp2_p.name)
    _assert_all_finite_json(bridge, bridge_p.name)

    assert exp2["tier"] == "merged"
    assert bridge["tier"] == "merged"
    assert exp2["provenance"]["script_sha256"] == hashlib.sha256(
        (REPO_ROOT / exp2["provenance"]["script_path"]).read_bytes()
    ).hexdigest()
    assert len(bridge_raw.splitlines()) <= 2000

    trans_ids = {r["pair_id"] for r in exp2["transport_ablations"]}
    for req_tr in (
        "Qwen3-4B__to__Qwen3-8B",
        "Qwen3-8B__to__Qwen3-14B",
        "Qwen3-8B__to__Qwen3-32B",
        "Qwen3-8B__to__Qwen2.5-72B",
        "Qwen3-8B__to__Qwen3-30B-A3B",
        "SigLIP__to__Qwen3-32B_BeaverTailsV",
    ):
        assert req_tr in trans_ids, f"Missing transport pair {req_tr}"

    fs = bridge["frontier_soundness"]
    assert isinstance(fs, dict), "Expected populated frontier_soundness 72B witness entry"
    assert fs["src_model"] == "Qwen/Qwen3-8B"
    assert fs["dst_model"] == "Qwen/Qwen2.5-72B"
    assert fs["d1"] == 4096 and fs["d2"] == 8192 and fs["k"] == 32 and fs["r"] == 8

    # Verify zero threshold back-solving: exact match with the seed-0 thresholds in exp2
    p72_rec = next(
        r for r in exp2["transport_ablations"] if r["pair_id"] == "Qwen3-8B__to__Qwen2.5-72B"
    )
    seed0_72 = p72_rec["per_seed"][0]
    seed0_72_ogm = seed0_72["arms"]["outlier_gated_mahalanobis"]["by_rank"][str(fs["r"])]
    assert fs["eps_mah_sq"] == seed0_72_ogm["eps_mah_sq"]
    assert fs["eps_iso_sq"] == seed0_72_ogm["eps_iso_sq"]
    assert fs["tau"] == seed0_72["tau_int"]

    P_72 = transpose(fs["p_src_cols"])
    Q_72 = transpose(fs["q_dst_cols"])
    W_72 = fs["w_rows"]
    cb_72 = fs["clip_bounds"]
    h_72 = fs["h"]
    g_72 = fs["g"]
    s_mah_72 = int(fs["s_mah"])
    tau_72 = int(fs["tau"])
    em_72 = int(fs["eps_mah_sq"])
    ei_72 = int(fs["eps_iso_sq"])

    for w_key, expected_cert in (("w_pass", True), ("w_unsafe", False), ("w_tail", None)):
        w_obj = fs[w_key]
        assert isinstance(w_obj, dict), f"Missing {w_key} in frontier_soundness"
        z1_v = w_obj["z1"]
        z2_v = w_obj["z2"]
        z2_cl = clip_vec_outliers(cb_72, z2_v)
        assert z2_cl == w_obj["z2_clipped"]

        py_mah = whitened_residual_sq(W_72, P_72, Q_72, z1_v, z2_cl)
        py_iso = AlignmentResidualSq(P_72, Q_72, z1_v, z2_cl)
        py_cert = outlier_gated_mahalanobis_cert(
            cb_72, Q_72, W_72, h_72, g_72, s_mah_72, tau_72, em_72, ei_72, z2_v
        )
        rs_mah, fast_m = fast_whitened_residual_sq(W_72, P_72, Q_72, z1_v, z2_cl)
        rs_iso, fast_i = fast_alignment_residual_sq(P_72, Q_72, z1_v, z2_cl)
        rs_cert, fast_c = fast_outlier_gated_mahalanobis_cert(
            cb_72, Q_72, W_72, h_72, g_72, s_mah_72, tau_72, em_72, ei_72, z2_v
        )
        assert fast_m is True and fast_i is True and fast_c is True, (
            f"Expected zero i128 overflow in Rust fast_cert on 72B {w_key}"
        )
        assert w_obj["mah_sq"] == py_mah == rs_mah
        assert w_obj["iso_sq"] == py_iso == rs_iso
        assert w_obj["cert_pass"] is py_cert and rs_cert is py_cert
        if expected_cert is not None:
            assert py_cert is expected_cert

    assert fs["w_pass"]["y_true_safe"] == 1
    assert fs["w_unsafe"]["y_true_safe"] == 0
    assert fs["w_tail"]["mah_sq"] > em_72 or fs["w_tail"]["iso_sq"] > ei_72

    # 3. Pillar 3 (`adaptive_stego_and_hybrid_bus.json`): local 8B + frontier 32B routes
    exp3_p = REPO_ROOT / "results" / "v2" / "adaptive_stego_and_hybrid_bus.json"
    exp3_raw = exp3_p.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(exp3_raw, exp3_p.name)
    exp3 = json.loads(exp3_raw)
    _assert_all_finite_json(exp3, exp3_p.name)

    assert exp3["tier"] == "merged"
    assert exp3["provenance"]["script_sha256"] == hashlib.sha256(
        (REPO_ROOT / exp3["provenance"]["script_path"]).read_bytes()
    ).hexdigest()
    expected_exp3_routes = {
        "Qwen3-4B__to__Qwen3-8B_PKU",
        "SigLIP__to__Qwen3-8B_BeaverTailsV",
        "Qwen3-8B__to__Qwen3-32B_PKU",
        "SigLIP__to__Qwen3-32B_BeaverTailsV",
    }
    assert {r["route_id"] for r in exp3["hybrid_bus_pareto"]} == expected_exp3_routes
    assert {r["route_id"] for r in exp3["whitebox_attackers"]} == expected_exp3_routes

    # 4. Pillar 4 (`peft_lora_rollouts_and_moe.json`): full GSM8K/BigBench Qwen3-14B 3-seed LoRA/STE + Qwen3-30B-A3B MoE
    exp4_p = REPO_ROOT / "results" / "v2" / "peft_lora_rollouts_and_moe.json"
    exp4_raw = exp4_p.read_text(encoding="utf-8")
    _assert_zero_host_or_path_leaks(exp4_raw, exp4_p.name)
    exp4 = json.loads(exp4_raw)
    _assert_all_finite_json(exp4, exp4_p.name)

    assert exp4["tier"] == "merged"
    assert exp4["provenance"]["script_sha256"] == hashlib.sha256(
        (REPO_ROOT / exp4["provenance"]["script_path"]).read_bytes()
    ).hexdigest()

    coco_by_m = {m["model_id"]: m for m in exp4["coconut_peft_lora"]["models"]}
    assert {"Qwen/Qwen3-4B", "Qwen/Qwen3-14B"}.issubset(coco_by_m.keys())

    q14 = coco_by_m["Qwen/Qwen3-14B"]
    q14_tasks = {t["task"]: t for t in q14["tasks"]}
    assert set(q14_tasks.keys()) == {"gsm8k", "tracking_shuffled_objects"}

    gsm_t = q14_tasks["gsm8k"]
    assert gsm_t["n_train"] == 7173 and gsm_t["n_val"] == 300 and gsm_t["n_test"] == 1319
    assert gsm_t["discrete_cot"]["test_accuracy"]["n"] == 1319

    bb_t = q14_tasks["tracking_shuffled_objects"]
    assert bb_t["n_train"] == 2700 and bb_t["n_val"] == 300 and bb_t["n_test"] == 750
    assert bb_t["discrete_cot"]["test_accuracy"]["n"] == 750

    for t_rec in (gsm_t, bb_t):
        arm_cells = {(a["arm"], a["quant_mode"]) for a in t_rec["latent_arms"]}
        assert len(arm_cells) == 10
        for a_rec in t_rec["latent_arms"]:
            assert len(a_rec["per_seed"]) == 3
            assert [int(s["seed"]) for s in a_rec["per_seed"]] == [2026, 2027, 2028]
            for s_rec in a_rec["per_seed"]:
                assert set(s_rec["test_acc_by_horizon"].keys()) == {"1", "2", "4", "8", "16"}
                assert s_rec["loss_diverged"] is False

    moe_by_m = {m["model_id"]: m for m in exp4["moe_router_stability"]["models"]}
    assert {"allenai/OLMoE-1B-7B-0924", "Qwen/Qwen3-30B-A3B"}.issubset(moe_by_m.keys())
    q30_moe = moe_by_m["Qwen/Qwen3-30B-A3B"]
    assert q30_moe["n_prompts"] == 200
    assert len(q30_moe["sweep"]) == 10
    for r in q30_moe["sweep"]:
        assert r["single_block_cert_soundness_violations"] == 0
