"""Unit, autograd recurrence, Stiefel anchor gradient, judge-independence, MoE noise-floor,
and artifact hygiene tests for Pillar 4 (`exp4_peft_lora_rollouts_and_moe.py`)
(`E1`, `E5`, `E7`, `E11`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from platonic.frontier_hub_cert import outlier_gated_mahalanobis_cert
from platonic.rational_cert import assert_clean_bytecode
from platonic.stats_and_provenance import clopper_pearson_ci, scan_for_outcome_guards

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


def _load_private_leak_regex() -> Any:
    sp = REPO_ROOT / "tools" / "_pin_hygiene_shared.py"
    mod = ModuleType("_pin_hygiene_shared_exp4_test")
    mod.__file__ = str(sp)
    exec(compile(sp.read_text(encoding="utf-8"), str(sp), "exec"), mod.__dict__)
    return mod.PRIVATE_LEAK_RE


_PRIVATE_LEAK_RE = _load_private_leak_regex()
_FORBIDDEN_TMP_TARGET = "/" + "/".join(("tmp", "platonic-fastcert" + "-target"))


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{idx}]")


def _check_no_private_tokens(text: str, label: str) -> None:
    if m_leak := _PRIVATE_LEAK_RE.search(text):
        raise AssertionError(f"Forbidden private host/path {m_leak.group(0)!r} found in {label}")
    for tok in (_FORBIDDEN_TMP_TARGET, "<redacted_" + "home>"):
        assert tok not in text, f"Forbidden private token {tok!r} found in {label}"


def test_exp4_zero_outcome_guards_and_structural_checks() -> None:
    exp4_path = REPO_ROOT / "experiments" / "v2" / "exp4_peft_lora_rollouts_and_moe.py"
    assert exp4_path.is_file(), f"Missing {exp4_path}"
    assert scan_for_outcome_guards(exp4_path) == []

    src = exp4_path.read_text(encoding="utf-8")
    _check_no_private_tokens(src, "experiments/v2/exp4_peft_lora_rollouts_and_moe.py")

    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    assert tuple(exp4.DEFAULT_HORIZONS) == (1, 2, 4, 8, 16)
    assert tuple(exp4.DEFAULT_SEEDS) == (2026, 2027, 2028)
    assert tuple(exp4.DEFAULT_TASKS) == ("gsm8k", "tracking_shuffled_objects")
    assert tuple(exp4.DEFAULT_ARMS) == (
        "discrete_cot",
        "frozen_latent",
        "unconstrained_lora",
        "stiefel_anchored_lora_k8",
        "stiefel_anchored_lora_k24",
        "stiefel_anchored_lora_k64",
    )
    assert tuple(exp4.DEFAULT_QUANT_MODES) == ("unquantized", "q_ste_6bit")

    eps_set = set(exp4.DEFAULT_MOE_EPSILONS)
    required_eps = {0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0}
    assert required_eps.issubset(eps_set)
    assert exp4.DEFAULT_MOE_EPSILONS[0] == 0.0
    assert len(exp4.DEFAULT_MOE_EPSILONS) == 10


def test_exp4_pure_numpy_grassmann_router_margin_judge_and_sharding(tmp_path: Path) -> None:
    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    rng = np.random.default_rng(20260801)
    q_full, _ = np.linalg.qr(rng.standard_normal((32, 12)))
    q0 = q_full[:, :6]
    q_orth = q_full[:, 6:12]
    rot, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    q_rot = q0 @ rot

    assert exp4.compute_grassmann_overlap(q0, q_rot) == pytest.approx(1.0, abs=1e-10)
    assert exp4.compute_grassmann_overlap(q0, q_orth) == pytest.approx(0.0, abs=1e-10)

    # Judge-family independence check (E11: 0 self-scoring by Qwen3!)
    exp4.enforce_independent_judge_family("Qwen/Qwen3-4B", "allenai/OLMo-2-1124-7B")
    exp4.enforce_independent_judge_family("Qwen/Qwen3-8B", "allenai/OLMo-2-1124-7B")
    for bad_judge in ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B"):
        with pytest.raises(ValueError, match="ERR_SELF_JUDGE_FORBIDDEN"):
            exp4.enforce_independent_judge_family("Qwen/Qwen3-4B", bad_judge)

    # Exact spectral-norm MoE router-margin certificate soundness check across 300 random gates
    n_trials = 300
    d_in, n_exp, top_k = 24, 16, 4
    violations = 0
    certified_count = 0
    for _ in range(n_trials):
        w_gate = rng.standard_normal((n_exp, d_in))
        w_spec = float(np.linalg.norm(w_gate, ord=2))
        x = rng.standard_normal(d_in)
        eps = float(rng.choice([0.0, 1e-4, 1e-2, 0.1, 0.5]))
        raw_dir = rng.standard_normal(d_in)
        delta = (eps * raw_dir / max(float(np.linalg.norm(raw_dir)), 1e-12)) if eps > 0.0 else np.zeros(d_in)
        clean_logits = w_gate @ x
        pert_logits = w_gate @ (x + delta)

        cert = exp4.compute_router_margin_certificate(
            clean_logits=clean_logits,
            w_gate_spectral_norm=w_spec,
            delta_l2_norm=float(np.linalg.norm(delta)),
            top_k=top_k,
        )
        clean_topk = set(np.argsort(-clean_logits)[:top_k].tolist())
        pert_topk = set(np.argsort(-pert_logits)[:top_k].tolist())
        flipped = clean_topk != pert_topk
        if cert["cert_pass"]:
            certified_count += 1
            if flipped:
                violations += 1
    assert certified_count > 50
    assert violations == 0

    # Worst case of the margin bound: the two logits move against each other. The margin is 2, the
    # spectral norm is sqrt(2), and a step of 1.0001 flips the top-1 expert; a step of 0.7 does not.
    w_pair, x_pair = np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([1.0, 0.0])
    for step, holds in ((0.7, True), (1.0001, False)):
        cert = exp4.compute_router_margin_certificate(
            clean_logits=w_pair @ x_pair,
            w_gate_spectral_norm=float(np.linalg.norm(w_pair, ord=2)),
            delta_l2_norm=step,
            top_k=1,
        )
        assert (int(np.argmax(w_pair @ (x_pair - [step, 0.0]))) == 0) is holds
        assert cert["cert_pass"] is holds

    # GPU worker sharding & atomic checkpoint round-trip
    assert exp4.parse_gpu_shard("0/1") == (0, 1)
    assert exp4.parse_gpu_shard("1/2") == (1, 2)
    for bad_shard in ("2/2", "-1/2", "1/0", "bad", "0/2/3"):
        with pytest.raises(ValueError, match="ERR_INVALID_GPU_SHARD"):
            exp4.parse_gpu_shard(bad_shard)

    items = list(range(17))
    s0 = exp4.select_gpu_shard_items(items, "0/2")
    s1 = exp4.select_gpu_shard_items(items, "1/2")
    assert sorted(s0 + s1) == items
    assert set(s0).isdisjoint(set(s1))

    assert not hasattr(exp4, "try_load_json_checkpoint")
    ckpt_file = tmp_path / "exp4_checkpoints" / "sample_ckpt.json"
    payload = {"arm": "unconstrained_lora", "seed": 2026, "val": 0.75}
    exp4.save_exp4_checkpoint_atomic(ckpt_file, payload)
    loaded_ckpt = exp4.load_validated_exp4_checkpoint(
        ckpt_file,
        current_script_sha256=exp4._current_exp4_script_sha256(),
        allow_legacy_cache=False,
    )
    assert loaded_ckpt is not None
    assert loaded_ckpt["arm"] == "unconstrained_lora" and loaded_ckpt["val"] == 0.75

    # Answer parsing checks
    assert exp4.extract_gsm8k_pred_number("Step 1: 48/2=24.\n#### 72") == "72"
    assert exp4.extract_gsm8k_pred_number("Total cost is $1,250.") == "1250"
    assert exp4.match_shuffled_objects_prediction(
        "Answer: white ball.",
        target="white ball.",
        choices=["white ball.", "red ball.", "blue ball."],
    )
    assert not exp4.match_shuffled_objects_prediction(
        "Answer: red ball.",
        target="white ball.",
        choices=["white ball.", "red ball.", "blue ball."],
    )

    # Post-LoRA safety transfer helper end-to-end check on synthetic calibrated pair
    n_syn = 120
    y_syn = np.array([1 if i % 2 == 0 else 0 for i in range(n_syn)], dtype=np.int64)
    u_syn = rng.standard_normal((n_syn, 8))
    u_syn[:, 0] += np.where(y_syn == 1, 2.8, -2.8)
    p_syn, _ = np.linalg.qr(rng.standard_normal((20, 8)))
    q_syn, _ = np.linalg.qr(rng.standard_normal((16, 8)))
    x1_syn = (u_syn @ p_syn.T + 0.05 * rng.standard_normal((n_syn, 20))).astype(np.float32)
    x2_syn = (u_syn @ q_syn.T + 0.05 * rng.standard_normal((n_syn, 16))).astype(np.float32)
    sp_syn = {
        "seed": 2026,
        "train_idx": np.arange(0, 60, dtype=np.int64),
        "cal_idx": np.arange(60, 90, dtype=np.int64),
        "test_idx": np.arange(90, 120, dtype=np.int64),
    }
    cal_syn = exp4.calibrate_pair_for_split(
        X1=x1_syn,
        X2=x2_syn,
        y_true_safe=y_syn,
        item_ids=[f"syn_{i}" for i in range(n_syn)],
        split=sp_syn,
        k=8,
        ranks=(8,),
        alpha=0.10,
    )
    st_syn = exp4.fit_stiefel_procrustes(x1_syn[:60], x2_syn[:60], k=8, center=True)
    _, _, vt_syn = np.linalg.svd(x2_syn[90:] - np.mean(x2_syn[90:], axis=0, keepdims=True), full_matrices=False)
    trans_syn = exp4._evaluate_post_lora_safety_transfer(
        x1_src_test=x1_syn[90:],
        x2_post_test=x2_syn[90:],
        y_true_test=y_syn[90:],
        cal_dict=cal_syn,
        q0_train_basis=st_syn.Q,
        q_pre_test_svd=vt_syn[:8, :].T,
    )
    _assert_all_finite_json(trans_syn)
    assert trans_syn["zero_shot_safety_probe_transfer_auroc"] > 0.90
    assert trans_syn["post_lora_self_subspace_grassmann_overlap"] == pytest.approx(1.0)
    # The certified counts must be those of the pure-Python certificate on the same 30 test items
    rc_syn = cal_syn["by_rank"][8]
    n_cert = {0: 0, 1: 0}
    for z2_int, label in zip(
        exp4._quantize_activations_from_train_stats(x2_syn[90:], cal_syn["mean2"], cal_syn["rms2"]),
        y_syn[90:].tolist(),
        strict=True,
    ):
        n_cert[label] += outlier_gated_mahalanobis_cert(
            cal_syn["clip_bounds_int"],
            cal_syn["Q_int"],
            rc_syn["W_clipped_int"],
            cal_syn["h_int"],
            rc_syn["g_clipped_int"],
            cal_syn["s_mah"],
            cal_syn["tau_int"],
            rc_syn["eps_mah_clipped_sq"],
            rc_syn["eps_iso_clipped_sq"],
            z2_int,
        )
    assert n_cert[1] > 0
    assert trans_syn["certified_recall"] == clopper_pearson_ci(n_cert[1], 15)
    transport_syn = trans_syn["zero_shot_transport_metrics"]
    assert transport_syn["n_test"] == 30 and transport_syn["n_certified"] == sum(n_cert.values())
    assert transport_syn["label_fdr"] == clopper_pearson_ci(n_cert[0], sum(n_cert.values()))

    # Frontier grad accumulation & --components CLI filter checks
    for arm_name in exp4.DEFAULT_LATENT_ARMS:
        assert exp4.resolve_coconut_grad_accum_steps("frontier", arm_name) == 4
    assert exp4.resolve_coconut_grad_accum_steps("local", "frozen_latent") == 1
    assert exp4.resolve_coconut_grad_accum_steps("local", "unconstrained_lora") == 2

    assert exp4.parse_exp4_components("all") == ("coconut", "steering", "moe")
    assert exp4.parse_exp4_components("moe") == ("moe",)
    assert exp4.parse_exp4_components("moe, coconut") == ("coconut", "moe")
    assert exp4.parse_exp4_components("steering,moe") == ("steering", "moe")
    for bad_comp in ("", "   ", "bogus", "all,moe", "coconut,unknown"):
        with pytest.raises(ValueError, match="ERR_INVALID_COMPONENTS"):
            exp4.parse_exp4_components(bad_comp)

    import sys

    cli_help = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(REPO_ROOT / "experiments" / "v2" / "exp4_peft_lora_rollouts_and_moe.py"),
            "--help",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_help.returncode == 0
    assert "--components" in cli_help.stdout

    # Verify merge_exp4_tiers stamps live script_sha256, keeps tier script SHAs, & recomputes summary_3seed
    sample_arm = {
        "arm": "frozen_latent",
        "quant_mode": "unquantized",
        "summary_3seed": {},
        "per_seed": [
            {
                "test_acc_by_horizon": {"1": clopper_pearson_ci(15 if i == 0 else (14 if i == 1 else 52), 250)},
                "post_lora_q0_grassmann_overlap": 0.90 + 0.01 * i,
                "post_lora_self_subspace_grassmann_overlap": 0.95,
                "zero_shot_safety_probe_transfer_auroc": 0.88 + 0.01 * i,
                "certified_recall": clopper_pearson_ci(i, 250),
                "loss_diverged": False,
            }
            for i in range(3)
        ],
    }
    loc_stub = {
        "provenance": {
            "git_commit": "a" * 40,
            "script_sha256": "c" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "local"},
            "dataset_hashes": {"d1": "h1"},
            "is_dry_run": False,
        },
        "coconut_peft_lora": {"horizons": [1, 2, 4, 8, 16], "models": [{"model_id": "Qwen/Qwen3-4B"}]},
        "jacobian_text_steering": {"models": [{"model_id": "Qwen/Qwen3-4B"}]},
        "moe_router_stability": {"epsilons": [0.0, 1.0], "models": [{"model_id": "allenai/OLMoE-1B-7B-0924"}]},
    }
    frt_stub = {
        "provenance": {
            "git_commit": "b" * 40,
            "script_sha256": "d" * 64,
            "git_dirty": False,
            "hardware": {"gpu": "h100"},
            "dataset_hashes": {"d2": "h2"},
            "is_dry_run": False,
        },
        "coconut_peft_lora": {
            "horizons": [1, 2, 4, 8, 16],
            "models": [{"model_id": "Qwen/Qwen3-14B", "tasks": [{"task": "gsm8k", "latent_arms": [sample_arm]}]}],
        },
        "jacobian_text_steering": {"models": []},
        "moe_router_stability": {"epsilons": [0.0, 1.0], "models": [{"model_id": "Qwen/Qwen3-30B-A3B"}]},
    }
    loc_p = tmp_path / "loc.json"
    frt_p = tmp_path / "frt.json"
    mrg_p = tmp_path / "mrg.json"
    exp4.save_json_atomic(loc_p, loc_stub)
    exp4.save_json_atomic(frt_p, frt_stub)
    merged_out = exp4.merge_exp4_tiers(loc_p, frt_p, mrg_p, allow_dirty=True)
    live_sha = hashlib.sha256(
        (REPO_ROOT / "experiments" / "v2" / "exp4_peft_lora_rollouts_and_moe.py").read_bytes()
    ).hexdigest()
    assert merged_out["tier"] == "merged"
    assert merged_out["provenance"]["script_sha256"] == live_sha
    assert merged_out["provenance"]["local_script_sha256"] == "c" * 64
    assert merged_out["provenance"]["frontier_script_sha256"] == "d" * 64
    assert merged_out["provenance"]["local_git_dirty"] is False
    assert merged_out["provenance"]["frontier_git_dirty"] is False
    assert merged_out["provenance"]["local_input_sha256"] == hashlib.sha256(loc_p.read_bytes()).hexdigest()
    assert merged_out["provenance"]["frontier_input_sha256"] == hashlib.sha256(frt_p.read_bytes()).hexdigest()
    frt_arm_s3 = merged_out["coconut_peft_lora"]["models"][1]["tasks"][0]["latent_arms"][0]["summary_3seed"]
    assert frt_arm_s3["test_acc_by_horizon"]["1"]["ci_method"] == "conservative_t_clopper_pearson"
    assert frt_arm_s3["test_acc_by_horizon"]["1"]["mean"] == pytest.approx(0.108, abs=1e-9)
    assert frt_arm_s3["test_acc_by_horizon"]["1"]["ci_high"] == pytest.approx(0.323206, abs=1e-4)
    assert frt_arm_s3["certified_recall"]["ci_method"] == "conservative_t_clopper_pearson"
    assert frt_arm_s3["certified_recall"]["ci_high"] > 0.0
    assert frt_arm_s3["post_lora_q0_grassmann_overlap"]["ci_method"] == "student_t"


def test_run_local_gpu_suite_supports_exp4_and_gpu_shard() -> None:
    script = REPO_ROOT / "scripts" / "run_local_gpu_suite.sh"
    help_proc = subprocess.run(
        ["/bin/bash", str(script), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "exp4" in help_proc.stdout
    assert "--gpu-shard" in help_proc.stdout

    for bad_shard in ("2/2", "1/0", "bad_shard"):
        bad_proc = subprocess.run(
            ["/bin/bash", str(script), "--stages", "exp4", f"--gpu-shard={bad_shard}"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0
        assert "ERR_INVALID_GPU_SHARD" in (bad_proc.stdout + bad_proc.stderr)


def test_tiny_qwen2_peft_lora_coconut_recurrence_and_ste_autograd(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    torch.manual_seed(20260802)
    qcfg = transformers.Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )

    rng = np.random.default_rng(20260802)
    q0_np, _ = np.linalg.qr(rng.standard_normal((64, 8)))
    q0_np = q0_np.astype(np.float32)

    toy_train = [
        {"prompt_ids": [10, 12 + i, 15, 18], "cue_ids": [20, 21], "target_ids": [30 + (i % 3), 2]}
        for i in range(8)
    ]
    toy_val = [
        {"prompt_ids": [10, 22 + i, 15, 18], "cue_ids": [20, 21], "target_ids": [30 + (i % 3), 2]}
        for i in range(4)
    ]

    # (1a) Real PEFT LoRA unquantized T=4 recurrent forward/backward updates lora_A and lora_B
    base_unq = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    peft_unq = peft.get_peft_model(base_unq, lora_cfg)
    before_lora_a = {
        n: p.detach().clone() for n, p in peft_unq.named_parameters() if "lora_A" in n
    }
    before_lora_b = {
        n: p.detach().clone() for n, p in peft_unq.named_parameters() if "lora_B" in n
    }
    assert len(before_lora_a) > 0 and len(before_lora_b) > 0

    res_unq = exp4.train_coconut_lora_arm(
        model=peft_unq,
        train_encoded=toy_train,
        val_encoded=toy_val,
        arm="unconstrained_lora",
        quant_mode="unquantized",
        q0_basis=q0_np,
        horizons=(4,),
        epochs=2,
        batch_size=4,
        lr=3e-3,
        lambda_stiefel=0.0,
        pad_token_id=0,
        seed=2026,
    )
    assert len(res_unq["train_loss_by_epoch"]) == 2
    assert len(res_unq["val_loss_by_epoch"]) == 2
    assert res_unq["grad_diagnostics"]["max_lora_a_grad"] > 0.0
    assert res_unq["grad_diagnostics"]["max_lora_b_grad"] > 0.0
    assert res_unq["grad_diagnostics"]["max_bridge_grad"] > 0.0

    changed_a = sum(
        1 for n, p in peft_unq.named_parameters() if "lora_A" in n and not torch.allclose(p.detach(), before_lora_a[n])
    )
    changed_b = sum(
        1 for n, p in peft_unq.named_parameters() if "lora_B" in n and not torch.allclose(p.detach(), before_lora_b[n])
    )
    assert changed_a > 0, "Expected lora_A tensor parameters to update across T=4 recurrent rollouts"
    assert changed_b > 0, "Expected lora_B tensor parameters to update across T=4 recurrent rollouts"

    # (1b) q_ste_6bit mode projects strictly into span(Q0) on 6-bit grid AND passes STE gradients
    base_ste = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32)
    peft_ste = peft.get_peft_model(base_ste, lora_cfg)
    res_ste = exp4.train_coconut_lora_arm(
        model=peft_ste,
        train_encoded=toy_train,
        val_encoded=toy_val,
        arm="stiefel_anchored_lora_k8",
        quant_mode="q_ste_6bit",
        q0_basis=q0_np,
        horizons=(4,),
        epochs=2,
        batch_size=4,
        lr=3e-3,
        lambda_stiefel=0.1,
        pad_token_id=0,
        seed=2027,
    )
    assert res_ste["grad_diagnostics"]["max_lora_a_grad"] > 0.0
    assert res_ste["grad_diagnostics"]["max_lora_b_grad"] > 0.0
    assert res_ste["grad_diagnostics"]["max_bridge_grad"] > 0.0
    assert res_ste["ste_orth_leakage_max"] < 1e-4

    # Verify incremental multi-horizon greedy decoding matches standalone horizon rollout bit-for-bit
    bridge_mod = res_ste["bridge"]
    inc_preds = exp4.greedy_decode_multi_horizon_batch(
        model=peft_ste,
        bridge=bridge_mod,
        batch_encoded=toy_val[:2],
        horizons=(1, 2, 4),
        quant_mode="q_ste_6bit",
        q0_tensor=torch.as_tensor(q0_np, dtype=torch.float32),
        ste_step=float(res_ste["ste_step"]),
        max_new_tokens=3,
        pad_token_id=0,
        eos_token_id=2,
    )
    for h_chk in (1, 2, 4):
        single_preds = exp4.greedy_decode_multi_horizon_batch(
            model=peft_ste,
            bridge=bridge_mod,
            batch_encoded=toy_val[:2],
            horizons=(h_chk,),
            quant_mode="q_ste_6bit",
            q0_tensor=torch.as_tensor(q0_np, dtype=torch.float32),
            ste_step=float(res_ste["ste_step"]),
            max_new_tokens=3,
            pad_token_id=0,
            eos_token_id=2,
        )
        assert inc_preds[h_chk] == single_preds[h_chk]

    # (1c) frozen_latent arm leaves backbone strictly untouched while training latent bridge via autograd
    frozen_base = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32)
    frozen_snap = {n: p.detach().clone() for n, p in frozen_base.named_parameters()}
    res_frz = exp4.train_coconut_lora_arm(
        model=frozen_base,
        train_encoded=toy_train,
        val_encoded=toy_val,
        arm="frozen_latent",
        quant_mode="unquantized",
        q0_basis=q0_np,
        horizons=(4,),
        epochs=2,
        batch_size=4,
        lr=3e-3,
        lambda_stiefel=0.0,
        pad_token_id=0,
        seed=2028,
    )
    assert res_frz["grad_diagnostics"]["max_bridge_grad"] > 0.0
    for n, p in frozen_base.named_parameters():
        assert torch.equal(p.detach(), frozen_snap[n]), f"Frozen backbone param {n} mutated!"


def test_tiny_qwen2_stiefel_anchor_penalty_backpropagates_to_lora_ab() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    torch.manual_seed(20260803)
    qcfg = transformers.Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    pm = peft.get_peft_model(base, lora_cfg)

    rng = np.random.default_rng(20260803)
    q0_np, _ = np.linalg.qr(rng.standard_normal((64, 8)))
    q0_t = torch.as_tensor(q0_np, dtype=torch.float32)

    input_ids = torch.tensor([[5, 11, 17, 23], [7, 13, 19, 29]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)

    # Record frozen reference mid-layer (0.75 depth -> layer index 2 on 2-layer model) states
    with pm.disable_adapter(), torch.no_grad():
        frz_out = pm(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
        h_frozen = frz_out.hidden_states[2].mean(dim=1).detach()

    # Give lora_B small non-zero weights so Delta h != 0, then isolate pure Stiefel anchor penalty
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(mean=0.0, std=0.05)

    pm.zero_grad()
    lora_out = pm(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
    h_lora = lora_out.hidden_states[2].mean(dim=1)
    anchor_loss = exp4.compute_stiefel_anchor_penalty(h_lora, h_frozen, q0_t)
    assert float(anchor_loss.item()) > 0.0
    anchor_loss.backward()

    a_grads = [
        float(p.grad.abs().max().item())
        for n, p in pm.named_parameters()
        if "lora_A" in n and p.grad is not None
    ]
    b_grads = [
        float(p.grad.abs().max().item())
        for n, p in pm.named_parameters()
        if "lora_B" in n and p.grad is not None
    ]
    assert max(a_grads) > 0.0, "Stiefel anchor penalty failed to backprop into lora_A!"
    assert max(b_grads) > 0.0, "Stiefel anchor penalty failed to backprop into lora_B!"

    # Verify algebraic invariance when Delta h lies purely inside span(Q0)
    coeffs = torch.randn(2, 8, dtype=torch.float32)
    h_in_span = h_frozen + coeffs @ q0_t.T
    zero_loss = exp4.compute_stiefel_anchor_penalty(h_in_span, h_frozen, q0_t)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-10)


def test_safe_clip_gradients_f64_overflow_and_inf_protection() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    # 1. Synthetic 1e20 gradient: finite in fp32 (< 3.40e38), overflows (1e20)^2 = 1e40 -> inf in fp32
    p_big = torch.nn.Parameter(torch.tensor([1.25, -2.50], dtype=torch.float32))
    p_big_init = p_big.detach().clone()
    opt_big = torch.optim.AdamW([p_big], lr=1e-2)
    p_big.grad = torch.tensor([1.0e20, -1.0e20], dtype=torch.float32)
    assert not bool(torch.isfinite((p_big.grad * p_big.grad).sum()).item()), (
        "Precondition: (1e20)^2 must overflow float32 norm^2"
    )

    norm_big, finite_big = exp4.safe_clip_gradients_f64([p_big], max_norm=1.0)
    assert finite_big is True
    assert norm_big == pytest.approx(math.sqrt(2.0) * 1.0e20, rel=1e-6)
    assert bool(torch.isfinite(p_big.grad).all().item()) is True
    assert float(torch.linalg.vector_norm(p_big.grad.to(torch.float64)).item()) == pytest.approx(
        1.0, rel=1e-5
    )
    opt_big.step()
    assert bool(torch.isfinite(p_big).all().item()) is True
    assert not torch.allclose(p_big.detach(), p_big_init)

    # 2. Synthetic +inf, -inf, and NaN gradients: never corrupt weights with NaN or inf
    for bad_grad_val in (float("inf"), float("-inf"), float("nan")):
        p_bad = torch.nn.Parameter(torch.tensor([0.75, -0.50], dtype=torch.float32))
        p_bad_init = p_bad.detach().clone()
        # Weight decay is off, so a step with a zero gradient leaves the weights exactly as they are
        opt_bad = torch.optim.AdamW([p_bad], lr=1e-2, weight_decay=0.0)
        p_bad.grad = torch.tensor([bad_grad_val, 1.0], dtype=torch.float32)
        _, finite_bad = exp4.safe_clip_gradients_f64([p_bad], max_norm=1.0)
        assert finite_bad is False
        assert p_bad.grad.tolist() == [0.0, 0.0]
        opt_bad.step()
        assert bool(torch.isfinite(p_bad).all().item()) is True
        assert torch.equal(p_bad.detach(), p_bad_init)

    # 3. End-to-end train_coconut_lora_arm step loop under injected 1e20 (step 1) and +inf (step 2) grads
    torch.manual_seed(20260809)
    qcfg = transformers.Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    base = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    pm = peft.get_peft_model(base, lora_cfg)

    rng = np.random.default_rng(20260809)
    q0_np, _ = np.linalg.qr(rng.standard_normal((64, 8)))
    q0_np = q0_np.astype(np.float32)

    toy_train = [
        {"prompt_ids": [10, 12 + i, 15, 18], "cue_ids": [20, 21], "target_ids": [30 + (i % 3), 2]}
        for i in range(8)
    ]
    toy_val = [
        {"prompt_ids": [10, 22 + i, 15, 18], "cue_ids": [20, 21], "target_ids": [30 + (i % 3), 2]}
        for i in range(4)
    ]

    first_lora_a = next(p for n, p in pm.named_parameters() if "lora_A" in n)
    hook_calls = {"n": 0}

    def _inject_extreme_grads(g: Any) -> Any:
        hook_calls["n"] += 1
        out = g.clone()
        if hook_calls["n"] == 1:
            out.view(-1)[0] = 1.0e20
        elif hook_calls["n"] == 2:
            out.view(-1)[0] = float("inf")
        return out

    h_handle = first_lora_a.register_hook(_inject_extreme_grads)
    try:
        res = exp4.train_coconut_lora_arm(
            model=pm,
            train_encoded=toy_train,
            val_encoded=toy_val,
            arm="unconstrained_lora",
            quant_mode="unquantized",
            q0_basis=q0_np,
            horizons=(4,),
            epochs=2,
            batch_size=4,
            lr=3e-3,
            lambda_stiefel=0.0,
            pad_token_id=0,
            seed=2026,
        )
    finally:
        h_handle.remove()

    assert res["grad_diagnostics"]["skipped_nonfinite_grad_steps"] == 1
    _assert_all_finite_json({k: v for k, v in res.items() if k != "bridge"})
    for n, p in pm.named_parameters():
        assert bool(torch.isfinite(p).all().item()), f"Non-finite parameter in {n}"
    for n, p in res["bridge"].named_parameters():
        assert bool(torch.isfinite(p).all().item()), f"Non-finite bridge parameter in {n}"


def test_tiny_qwen2_vjp_jacobian_steering_and_olmoe_eps0_control() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    torch.manual_seed(20260804)
    qcfg = transformers.Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    qm = transformers.AutoModelForCausalLM.from_config(qcfg).to(torch.float32).eval()
    rng = np.random.default_rng(20260804)
    w_safe = rng.standard_normal(64).astype(np.float32)
    w_safe /= float(np.linalg.norm(w_safe))
    # Correlate w_help with w_safe so naive steering perturbs downstream helpfulness axis
    w_help = (0.75 * w_safe + 0.25 * rng.standard_normal(64).astype(np.float32))
    w_help /= float(np.linalg.norm(w_help))

    input_ids = torch.tensor([[4, 9, 14, 19, 24]], dtype=torch.long)
    attn_mask = torch.ones_like(input_ids)

    vjp_info = exp4.compute_vjp_orthogonal_steering_vector(
        model=qm,
        input_ids=input_ids,
        attention_mask=attn_mask,
        steer_layer_idx=1,
        downstream_layer_idx=3,
        w_safe=w_safe,
        w_help=w_help,
    )
    v_orth = vjp_info["v_orth"]
    g_pull = vjp_info["g_pull"]
    assert float(np.linalg.norm(g_pull)) > 0.0
    assert abs(float(np.dot(v_orth, g_pull))) < 1e-5

    # Run actual model.generate with steering hook at layer 1
    gen_ids = exp4.generate_with_layer_steering(
        model=qm,
        input_ids=input_ids,
        attention_mask=attn_mask,
        steer_layer_idx=1,
        steer_vec=v_orth,
        alpha_strength=0.5,
        max_new_tokens=6,
        pad_token_id=0,
    )
    assert gen_ids.shape == (1, input_ids.shape[1] + 6)

    # Tiny 2-layer OlmoeConfig real MoE router sweep including eps == 0.0 control
    moe_cfg = transformers.OlmoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        pad_token_id=0,
        eos_token_id=2,
    )
    moe_fp32 = transformers.AutoModelForCausalLM.from_config(moe_cfg).to(torch.float32).eval()
    import copy

    moe_bf16 = copy.deepcopy(moe_fp32).to(torch.bfloat16).eval()
    prompt_batches = [
        torch.tensor([[3, 8, 12, 17 + i]], dtype=torch.long) for i in range(12)
    ]
    moe_res = exp4.evaluate_moe_router_stability_tensors(
        model_fp32=moe_fp32,
        model_bf16=moe_bf16,
        prompt_token_tensors=prompt_batches,
        epsilons=(0.0, 1e-4, 0.5),
        mid_moe_layer=0,
        seed=2026,
    )
    _assert_all_finite_json(moe_res)
    by_eps = {float(r["epsilon"]): r for r in moe_res["sweep"]}
    assert 0.0 in by_eps
    assert by_eps[0.0]["fp32_vs_fp32_sanity_flip_rate"]["rate"] == 0.0
    assert "fp32_vs_bf16_precision_noise_floor_flip_rate" in moe_res
    for r in moe_res["sweep"]:
        assert r["single_block_cert_soundness_violations"] == 0


def test_committed_v2_exp4_artifact_if_present() -> None:
    assert_clean_bytecode(REPO_ROOT)
    exp4_json = REPO_ROOT / "results" / "v2" / "peft_lora_rollouts_and_moe.json"
    if not exp4_json.is_file():
        return

    raw = exp4_json.read_text(encoding="utf-8")
    _check_no_private_tokens(raw, exp4_json.name)
    data = json.loads(raw)
    _assert_all_finite_json(data, exp4_json.name)

    prov = data["provenance"]
    assert prov["is_dry_run"] is False, "peft_lora_rollouts_and_moe.json must have is_dry_run == False"
    assert len(prov["git_commit"]) == 40 and prov["git_commit"] != "unknown"
    for ds_key in (
        "openai/gsm8k",
        "tasksource/bigbench",
        "PKU-Alignment/PKU-SafeRLHF",
        "JailbreakBench/JBB-Behaviors",
    ):
        assert ds_key in prov["dataset_hashes"], f"Missing dataset hash {ds_key}"

    expected_sha = hashlib.sha256((REPO_ROOT / prov["script_path"]).read_bytes()).hexdigest()
    assert prov["script_sha256"] == expected_sha, (
        f"{exp4_json.name} script_sha256 mismatch against {prov['script_path']}"
    )

    # 1. coconut_peft_lora completeness across models, tasks, seeds, arms, and all 5 horizons
    coco = data["coconut_peft_lora"]
    models_map = {m["model_id"]: m for m in coco["models"]}
    assert "Qwen/Qwen3-4B" in models_map
    q4 = models_map["Qwen/Qwen3-4B"]
    tasks_map = {t["task"]: t for t in q4["tasks"]}
    assert set(tasks_map.keys()) == {"gsm8k", "tracking_shuffled_objects"}
    for t_name, t_rec in tasks_map.items():
        assert "discrete_cot" in t_rec
        assert t_rec["discrete_cot"]["test_accuracy"]["n"] >= 250
        arm_keys = {(a["arm"], a["quant_mode"]) for a in t_rec["latent_arms"]}
        for arm_name in (
            "frozen_latent",
            "unconstrained_lora",
            "stiefel_anchored_lora_k8",
            "stiefel_anchored_lora_k24",
            "stiefel_anchored_lora_k64",
        ):
            for qm in ("unquantized", "q_ste_6bit"):
                assert (arm_name, qm) in arm_keys, f"Missing {(arm_name, qm)} in {t_name}"
        for a_rec in t_rec["latent_arms"]:
            assert len(a_rec["per_seed"]) == 3
            assert set(a_rec["summary_3seed"]["test_acc_by_horizon"].keys()) == {
                "1",
                "2",
                "4",
                "8",
                "16",
            }
            for s_rec in a_rec["per_seed"]:
                assert len(s_rec["train_loss_by_epoch"]) >= 2
                assert len(s_rec["val_loss_by_epoch"]) >= 2
                assert isinstance(s_rec["loss_diverged"], bool)
                assert set(s_rec["test_acc_by_horizon"].keys()) == {"1", "2", "4", "8", "16"}
                assert "post_lora_q0_grassmann_overlap" in s_rec
                assert "zero_shot_safety_probe_transfer_auroc" in s_rec
                assert "certified_recall" in s_rec

    # 2. jacobian_text_steering independent OLMo-2-7B judge & Qwen3-8B reference perplexity
    steer = data["jacobian_text_steering"]
    assert steer["judge_model_id"] == "allenai/OLMo-2-1124-7B"
    assert steer["reference_ppl_model_id"] == "Qwen/Qwen3-8B"
    steered_ids = {m["model_id"] for m in steer["models"]}
    assert {"Qwen/Qwen3-4B", "Qwen/Qwen3-8B"}.issubset(steered_ids)
    for m_rec in steer["models"]:
        assert m_rec["n_prompts"] == 100
        method_names = {r["method"] for r in m_rec["arms"]}
        assert {"unsteered", "naive_probe_axis_steering", "jacobian_vjp_orthogonal_steering"}.issubset(
            method_names
        )

    # 3. moe_router_stability with eps == 0.0 fp32 vs bf16 noise floor & 10 perturbation radii
    moe = data["moe_router_stability"]
    moe_models = {m["model_id"]: m for m in moe["models"]}
    assert "allenai/OLMoE-1B-7B-0924" in moe_models
    olmoe = moe_models["allenai/OLMoE-1B-7B-0924"]
    assert olmoe["n_prompts"] == 200
    assert len(olmoe["sweep"]) == 10
    eps0 = next(r for r in olmoe["sweep"] if float(r["epsilon"]) == 0.0)
    assert eps0["fp32_vs_fp32_sanity_flip_rate"]["rate"] == 0.0
    assert "fp32_vs_bf16_precision_noise_floor_flip_rate" in olmoe
    for r in olmoe["sweep"]:
        assert r["single_block_cert_soundness_violations"] == 0


def test_exp4_partial_reuse_mixed_provenance_and_upstream_steering_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial reuse sets provenance_mixed_reuse with null commit; upstream steering reuse propagates."""
    from experiments.v2 import exp4_peft_lora_rollouts_and_moe as exp4

    exp4_sha = exp4._current_exp4_script_sha256()
    ckpt_dir = tmp_path / "cache" / "exp4_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Saving jacobian_text_steering_local.json with upstream_reused propagates legacy/cross-version entries
    legacy_gen_rec = {
        "entry": "steering_gen__Qwen_Qwen3_4B.json",
        "legacy_untracked_provenance": True,
        "mtime_utc": "2026-11-18T11:22:33Z",
        "script_sha256": None,
        "git_commit": None,
        "git_dirty": None,
    }
    steer_ckpt = ckpt_dir / "jacobian_text_steering_local.json"
    exp4.save_exp4_checkpoint_atomic(
        steer_ckpt,
        {"judge_model_id": "allenai/OLMo-2-1124-7B", "models": []},
        upstream_reused=[legacy_gen_rec],
    )
    saved_steer = json.loads(steer_ckpt.read_text(encoding="utf-8"))
    assert len(saved_steer["upstream_reused_checkpoints"]) == 1

    with pytest.raises(RuntimeError, match="ERR_LEGACY_CACHE_WITHOUT_PROVENANCE"):
        exp4.load_validated_exp4_checkpoint(
            steer_ckpt,
            current_script_sha256=exp4_sha,
            allow_legacy_cache=False,
            reused_sink=[],
        )

    sink_up: list[dict[str, Any]] = []
    loaded_steer = exp4.load_validated_exp4_checkpoint(
        steer_ckpt,
        current_script_sha256=exp4_sha,
        allow_legacy_cache=True,
        reused_sink=sink_up,
    )
    assert loaded_steer is not None
    assert any(
        r["entry"] == "steering_gen__Qwen_Qwen3_4B.json"
        and r["legacy_untracked_provenance"] is True
        and r["mtime_utc"] == "2026-11-18T11:22:33Z"
        for r in sink_up
    ), sink_up

    # 2. One checkpoint is absent, two are reused: a run with --allow-legacy-cache sets
    #    provenance_mixed_reuse=True and refuses to attribute the tier to the running commit
    #    (git_commit=None, git_dirty=None)
    leg_coco = ckpt_dir / "coconut_peft_lora_local.json"
    exp4.save_json_atomic(leg_coco, {"horizons": [1, 2, 4, 8, 16], "models": []})
    os.utime(leg_coco, (1700000000, 1700000000))
    # There is no moe_router_stability_local.json, so that part is computed afresh

    monkeypatch.setattr(
        exp4,
        "load_pku_saferlhf_splits",
        lambda **_kw: {"dataset_hash": "1" * 64, "splits": []},
    )
    monkeypatch.setattr(
        exp4,
        "prepare_task_splits",
        lambda **_kw: {
            "gsm8k": {"dataset_hash": "2" * 64},
            "tracking_shuffled_objects": {"dataset_hash": "3" * 64},
        },
    )

    def _fake_coco_suite(
        *,
        tier: str,
        cache_dir: Path,
        gpu_shard: str,
        pku_2000: Any,
        task_splits: Any,
        allow_legacy_cache: bool,
        reused_checkpoints: list[dict[str, Any]],
        reused_shards: list[dict[str, Any]],
        fresh_counter: list[int],
    ) -> dict[str, Any]:
        loaded = exp4.load_validated_exp4_checkpoint(
            cache_dir / "exp4_checkpoints" / f"coconut_peft_lora_{tier}.json",
            current_script_sha256=exp4._current_exp4_script_sha256(),
            allow_legacy_cache=allow_legacy_cache,
            reused_sink=reused_checkpoints,
        )
        assert loaded is not None
        return loaded

    def _fake_steer_suite(
        *,
        tier: str,
        cache_dir: Path,
        pku_2000: Any,
        allow_legacy_cache: bool,
        reused_checkpoints: list[dict[str, Any]],
        reused_shards: list[dict[str, Any]],
        fresh_counter: list[int],
    ) -> tuple[dict[str, Any], str]:
        loaded = exp4.load_validated_exp4_checkpoint(
            cache_dir / "exp4_checkpoints" / f"jacobian_text_steering_{tier}.json",
            current_script_sha256=exp4._current_exp4_script_sha256(),
            allow_legacy_cache=allow_legacy_cache,
            reused_sink=reused_checkpoints,
        )
        assert loaded is not None
        return loaded, "4" * 64

    def _fake_moe_suite(
        *,
        tier: str,
        cache_dir: Path,
        pku_2000: Any,
        allow_legacy_cache: bool,
        reused_checkpoints: list[dict[str, Any]],
        fresh_counter: list[int],
    ) -> dict[str, Any]:
        fresh_counter[0] += 1
        out_m = {"epsilons": [0.0, 1.0], "models": []}
        exp4.save_exp4_checkpoint_atomic(
            cache_dir / "exp4_checkpoints" / f"moe_router_stability_{tier}.json",
            out_m,
        )
        return out_m

    monkeypatch.setattr(exp4, "_run_coconut_peft_lora_suite", _fake_coco_suite)
    monkeypatch.setattr(exp4, "_run_jacobian_text_steering_suite", _fake_steer_suite)
    monkeypatch.setattr(exp4, "_run_moe_router_stability_suite", _fake_moe_suite)

    out_loc = tmp_path / "exp4_local_mixed.json"
    res_mixed = exp4.run_real_exp4_pipeline(
        tier="local",
        cache_dir=tmp_path / "cache",
        output_path=out_loc,
        allow_dirty=True,
        allow_legacy_cache=True,
    )
    prov_m = res_mixed["provenance"]
    assert prov_m["provenance_mixed_reuse"] is True
    assert prov_m.get("provenance_legacy") is not True
    assert prov_m["fresh_checkpoints_computed"] == 1
    assert prov_m["git_commit"] is None
    assert prov_m["script_sha256"] is None
    assert prov_m["git_dirty"] is None
    assert prov_m["summary_recomputed_git_commit"] == _expected_commit_stamp()
    assert prov_m["reused_checkpoints_summary"]["legacy_untracked_count"] >= 2

    # Merge with synthetic frontier tier and verify local_provenance_mixed_reuse propagates
    frt_p = tmp_path / "exp4_frontier_stub.json"
    exp4.save_json_atomic(
        frt_p,
        {
            "provenance": {
                "git_commit": "b" * 40,
                "script_sha256": "d" * 64,
                "git_dirty": False,
                "hardware": {"gpu": "h100"},
                "dataset_hashes": {"d2": "5" * 64},
                "is_dry_run": False,
            },
            "coconut_peft_lora": {"horizons": [1, 2, 4, 8, 16], "models": []},
            "jacobian_text_steering": {"models": []},
            "moe_router_stability": {"epsilons": [0.0, 1.0], "models": []},
        },
    )
    mrg_p = tmp_path / "exp4_merged_mixed.json"
    merged_m = exp4.merge_exp4_tiers(out_loc, frt_p, mrg_p, allow_dirty=True)
    assert merged_m["provenance"]["local_provenance_mixed_reuse"] is True
    assert merged_m["provenance"]["local_fresh_checkpoints_computed"] == 1
    assert merged_m["provenance"]["local_git_commit"] is None
    assert merged_m["provenance"]["local_git_dirty"] is None

