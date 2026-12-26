#!/usr/bin/env python3
"""Deterministic, stdlib-only generator and checker for ``results/v2/provenance/manifest.json``.

Derives all tracked artifact byte counts and SHA-256 digests directly from the
committed ``results/v2/*.json`` files, their recorded tier merge inputs under
``results/v2/tiers/*.json`` (rejecting paths outside ``results/v2/tiers/`` or
untracked tier inputs when git tracks ``results/v2/tiers/``), and
``results/v2/provenance/cloud_pod_run.log``.
Also derives ``local_git_commit`` and ``frontier_git_commit`` from the parsed
tier input files (falling back to ``summary_recomputed_git_commit`` for
legacy-checkpoint local tiers) and preserves ``hardware`` and ``hf_checkpoints``
from the existing manifest unless ``--stage-dir`` is passed explicitly.

Inputs: only files under ``results/v2/`` are read by default. The untracked
``experiments/v2/.cache/frontier_stage`` directory is never read implicitly, so
``--check`` and the pin gates give the same answer on every checkout of a commit.
Pod telemetry enters the manifest in one place only: the staging step of
``scripts/run_cloud_pod_suite.sh`` passes ``--stage-dir``, and the manifest it
writes is committed together with the staged frontier tier inputs.

Commit ordering needs git history. Where ancestry cannot be decided (an exported
tree without ``.git``, a shallow clone, a repository published as one new root
commit, unrelated commits), a commit field keeps its on-disk value if that value
is one of the candidates, and the tool prints a ``[manifest] note:`` line saying
that the order was not decided; the tool never substitutes ``HEAD`` while merged
artifacts record a commit. The committed git-object proofs under
``results/v2/provenance/history/`` prove each commit's script bytes, not the order
of the commits, so they do not change this.

Note on ``--check`` and write mode:
- Without ``--stage-dir``, ``--check`` preserves ``hardware`` and
  ``hf_checkpoints`` from the on-disk manifest it is checking, so edits solely
  inside those two telemetry sections are not detected by ``--check`` alone.
- In write mode (without ``--check``), the tool writes ``manifest.json`` before
  running ``verify_v2_provenance``; if verification fails, the newly written
  manifest remains on disk and the process exits with status 1.
- In a checkout with ``.git``, ``--check`` also requires that the committed proof
  files under ``results/v2/provenance/history/`` settle, on their own, every commit
  binding that git history settled (``ERR_PROVENANCE_PROOF_MISSING`` or
  ``ERR_PROVENANCE_PROOF_INVALID`` otherwise; see docs/PROVENANCE.md). In every
  checkout it requires that each row of ``ledger.json`` there belongs to a results
  file. Write mode does neither: it runs when new results have just been recorded,
  before ``tools/provenance_proof.py --export`` has been run for them.

Usage:
    python3 -I -B tools/refresh_v2_manifest.py [--repo-root DIR] [--stage-dir DIR]
    python3 -I -B tools/refresh_v2_manifest.py --check [--repo-root DIR]
"""

import posix
import sys

if __name__ == "__main__" and not (sys.flags.isolated and sys.flags.dont_write_bytecode):
    posix.execv(sys.executable, [sys.executable, "-I", "-B", *sys.argv])

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from _pin_hygiene_shared import (
    DEFAULT_ROOT,
    GIT_HEX_RE,
    MERGED_V2_ARTIFACT_NAMES,
    _git_tracked_tiers,
    format_proof_bundle_status_line,
    format_provenance_status_line,
    is_valid_tier_input_rel_path,
    verify_v2_provenance,
)

DOTTED_QUAD_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
PEP440_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])[A-Za-z0-9][A-Za-z0-9_.\-\[\]]*\s*(?:===|==|~=|!=|<=|>=)\s*$"
)
TIER_INPUT_PATH_KEYS: Tuple[Tuple[str, str], ...] = (
    ("local", "local_input_path"),
    ("frontier", "frontier_input_path"),
    ("local", "local_bridge_input_path"),
    ("frontier", "frontier_bridge_input_path"),
)


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return env


def _git_dir_for(repo_root: Path) -> Optional[Path]:
    if (repo_root / ".git").exists():
        return repo_root
    if (DEFAULT_ROOT / ".git").exists():
        return DEFAULT_ROOT
    return None


def _git_head_sha(repo_root: Path) -> str:
    git_root = _git_dir_for(repo_root)
    if git_root is None:
        raise RuntimeError("ERR_NO_GIT_REPO: unable to determine git HEAD")
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(git_root),
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _git_is_ancestor(git_root: Path, older: str, newer: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", older, newer],
        cwd=str(git_root),
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def _pick_newest_commit(repo_root: Path, commits: Set[str]) -> Optional[str]:
    if not commits:
        return None
    if len(commits) == 1:
        return next(iter(commits))
    git_root = _git_dir_for(repo_root)
    if git_root is None:
        return None
    ordered = sorted(commits)
    for cand in ordered:
        if all(cand == other or _git_is_ancestor(git_root, other, cand) for other in ordered):
            return cand
    return None


def _resolve_commit(
    repo_root: Path,
    commits: Set[str],
    on_disk: Any,
    notes: Optional[List[str]] = None,
    field: str = "git_commit",
) -> Optional[str]:
    """Newest of ``commits`` by git ancestry; if ancestry is undecidable, the on-disk value when it is a candidate.

    When the on-disk value is kept for that reason, a sentence saying so is appended to ``notes``.
    """
    picked = _pick_newest_commit(repo_root, commits)
    if picked is None and isinstance(on_disk, str) and on_disk in commits:
        if notes is not None:
            notes.append(
                f"{field}: which of {', '.join(c[:7] for c in sorted(commits))} is newest was not decided "
                f"(their ancestry is not in the git history available here); kept the committed value {on_disk[:7]}"
            )
        return on_disk
    return picked


def redact_non_version_ipv4(text: str) -> str:
    def _repl(match: Any) -> str:
        prefix = text[max(0, match.start() - 96) : match.start()]
        if PEP440_PREFIX_RE.search(prefix):
            return match.group(0)
        return "<redacted_ipv4>"

    return DOTTED_QUAD_RE.sub(_repl, text)


def _safe_rel_path(repo_root: Path, rel_str: str) -> Path:
    rel_p = Path(rel_str)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise ValueError(f"ERR_UNSAFE_MANIFEST_PATH: {rel_str!r}")
    cur = repo_root
    for part in rel_p.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"ERR_SYMLINKED_MANIFEST_PATH: {rel_str!r}")
    if not cur.is_file():
        raise FileNotFoundError(f"ERR_MISSING_MANIFEST_INPUT: {rel_str!r}")
    return cur


def build_manifest(
    repo_root: Path,
    *,
    stage_dir: Optional[Path] = None,
    git_commit_override: Optional[str] = None,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    root = repo_root.resolve()
    v2_dir = root / "results" / "v2"
    prov_dir = v2_dir / "provenance"
    existing_manifest_path = prov_dir / "manifest.json"

    if not v2_dir.is_dir():
        raise FileNotFoundError(f"ERR_MISSING_V2_DIR: {v2_dir}")

    existing_manifest: Optional[Dict[str, Any]] = None
    if existing_manifest_path.is_file() and not existing_manifest_path.is_symlink():
        existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))

    on_disk: Dict[str, Any] = existing_manifest if isinstance(existing_manifest, dict) else {}
    # Deliberately no default: an ignored cache directory must not change what a checkout derives.
    resolved_stage = stage_dir

    hw_tele: Optional[Dict[str, Any]] = None
    hf_prov: Optional[Dict[str, Any]] = None
    if resolved_stage is not None:
        hw_p = resolved_stage / "hardware_telemetry.json"
        hf_p = resolved_stage / "hf_checkpoint_provenance.json"
        for stage_p in (hw_p, hf_p):
            if not stage_p.is_file():
                raise FileNotFoundError(f"ERR_MISSING_FRONTIER_STAGE_FILE: {stage_p}")
        hw_tele = json.loads(hw_p.read_text(encoding="utf-8"))
        hf_prov = json.loads(hf_p.read_text(encoding="utf-8"))

    if hw_tele is not None and hf_prov is not None:
        hardware_obj = hw_tele["hardware"]
        hf_checkpoints_obj = hf_prov
    elif isinstance(existing_manifest, dict) and "hardware" in existing_manifest and "hf_checkpoints" in existing_manifest:
        hardware_obj = existing_manifest["hardware"]
        hf_checkpoints_obj = existing_manifest["hf_checkpoints"]
    else:
        raise RuntimeError(
            "ERR_MISSING_MANIFEST_TELEMETRY: neither frontier_stage telemetry nor existing manifest hardware/hf_checkpoints found"
        )

    top_json_files = sorted(v2_dir.glob("*.json"))
    if not top_json_files:
        raise FileNotFoundError(f"ERR_EMPTY_V2_DIR: no JSON files in {v2_dir}")

    tracked_rel_paths: Set[str] = set()
    tracked_tiers = _git_tracked_tiers(root) if (root / ".git").exists() else None
    tier_commits: Dict[str, Set[str]] = {"local": set(), "frontier": set()}
    merged_commits: Set[str] = set()
    # dataset_hashes come from the merged artifacts only: that is what verify_v2_provenance compares against,
    # and at staging time the merged files still describe the previous pod run.
    combined_ds_hashes: Dict[str, str] = {}

    exp4_doc: Optional[Dict[str, Any]] = None

    for jf in top_json_files:
        if jf.is_symlink():
            raise ValueError(f"ERR_SYMLINKED_ARTIFACT: {jf}")
        rel_j = jf.relative_to(root).as_posix()
        tracked_rel_paths.add(rel_j)
        doc = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError(f"ERR_INVALID_ARTIFACT_JSON: {rel_j}")
        if jf.name == "peft_lora_rollouts_and_moe.json":
            exp4_doc = doc
        prov = doc.get("provenance")
        if not isinstance(prov, dict):
            raise ValueError(f"ERR_MISSING_PROVENANCE: {rel_j}")

        is_merged = (
            jf.name in MERGED_V2_ARTIFACT_NAMES
            or doc.get("tier") == "merged"
            or prov.get("tier") == "merged"
        )
        if is_merged:
            ds_map = prov.get("dataset_hashes")
            if isinstance(ds_map, dict):
                for dk, dv in ds_map.items():
                    dk_s = str(dk)
                    dv_s = str(dv)
                    if dk_s in combined_ds_hashes and combined_ds_hashes[dk_s] != dv_s:
                        raise ValueError(
                            f"ERR_CONFLICTING_DATASET_HASH: {dk_s}: {combined_ds_hashes[dk_s]} vs {dv_s}"
                        )
                    combined_ds_hashes[dk_s] = dv_s
            mc = prov.get("git_commit")
            if isinstance(mc, str) and GIT_HEX_RE.match(mc):
                merged_commits.add(mc)
            for tier_lbl, key_name in TIER_INPUT_PATH_KEYS:
                in_path_raw = prov.get(key_name)
                if not isinstance(in_path_raw, str) or not in_path_raw.strip():
                    continue
                in_rel = Path(in_path_raw)
                if not is_valid_tier_input_rel_path(in_rel):
                    raise ValueError(
                        f"ERR_INVALID_TIER_INPUT_PATH: {rel_j}: {key_name}={in_path_raw!r} "
                        "must be directly under results/v2/tiers/*.json"
                    )
                if tracked_tiers is not None and in_rel.as_posix() not in tracked_tiers:
                    raise ValueError(
                        f"ERR_UNTRACKED_TIER_INPUT: {rel_j}: {key_name}={in_path_raw!r} "
                        "is not tracked by git"
                    )
                in_path = _safe_rel_path(root, in_path_raw)
                tracked_rel_paths.add(in_rel.as_posix())
                tier_doc = json.loads(in_path.read_text(encoding="utf-8"))
                tier_prov = tier_doc.get("provenance") if isinstance(tier_doc, dict) else None
                if isinstance(tier_prov, dict):
                    tc = tier_prov.get("git_commit")
                    if tc is None:
                        tc = tier_prov.get("summary_recomputed_git_commit")
                    if isinstance(tc, str) and GIT_HEX_RE.match(tc):
                        tier_commits[tier_lbl].add(tc)

    cloud_log_rel = "results/v2/provenance/cloud_pod_run.log"
    cloud_log_path = root / cloud_log_rel
    if cloud_log_path.is_file() and not cloud_log_path.is_symlink():
        tracked_rel_paths.add(cloud_log_rel)

    local_git_commit = _resolve_commit(
        root, tier_commits["local"], on_disk.get("local_git_commit"), notes, "local_git_commit"
    )
    if local_git_commit is None:
        raise RuntimeError(
            f"ERR_INDETERMINATE_LOCAL_COMMIT: parsed local tier commits={sorted(tier_commits['local'])!r}"
        )

    frontier_git_commit = _resolve_commit(
        root, tier_commits["frontier"], on_disk.get("frontier_git_commit"), notes, "frontier_git_commit"
    )
    if frontier_git_commit is None:
        raise RuntimeError(
            f"ERR_INDETERMINATE_FRONTIER_COMMIT: parsed frontier tier commits={sorted(tier_commits['frontier'])!r}"
        )
    if hw_tele is not None and hw_tele.get("frontier_git_commit"):
        tele_frt = str(hw_tele["frontier_git_commit"])
        if tele_frt != frontier_git_commit:
            raise ValueError(
                f"ERR_FRONTIER_COMMIT_MISMATCH: hardware_telemetry={tele_frt} != tier inputs={frontier_git_commit}"
            )

    if git_commit_override is not None:
        if not GIT_HEX_RE.match(git_commit_override):
            raise ValueError(f"ERR_INVALID_GIT_COMMIT: {git_commit_override!r}")
        top_git_commit = git_commit_override
    else:
        top_git_commit = _resolve_commit(root, merged_commits, on_disk.get("git_commit"), notes, "git_commit")
        if top_git_commit is None:
            if merged_commits:
                raise RuntimeError(
                    "ERR_INDETERMINATE_MANIFEST_COMMIT: cannot order merged artifact commits "
                    f"{sorted(merged_commits)!r}: the git history here does not show which is the newest, and manifest "
                    f"git_commit={on_disk.get('git_commit')!r} is not one of them; pass --git-commit with the newest "
                    "of them, or merge all four experiments again (docs/PROVENANCE.md, section 11, step 2)"
                )
            top_git_commit = _git_head_sha(root)

    artifacts_map: Dict[str, Dict[str, Any]] = {}
    for rel in sorted(tracked_rel_paths):
        p = _safe_rel_path(root, rel)
        raw_b = p.read_bytes()
        artifacts_map[rel] = {
            "bytes": len(raw_b),
            "sha256": hashlib.sha256(raw_b).hexdigest(),
        }

    if exp4_doc is None:
        raise FileNotFoundError("ERR_MISSING_EXP4_ARTIFACT: results/v2/peft_lora_rollouts_and_moe.json")
    q14_rec = next(
        (m for m in exp4_doc["coconut_peft_lora"]["models"] if m["model_id"] == "Qwen/Qwen3-14B"),
        None,
    )
    if q14_rec is None:
        raise ValueError(
            "ERR_MISSING_EXP4_MODEL_RECORD: results/v2/peft_lora_rollouts_and_moe.json has no "
            "coconut_peft_lora.models entry for Qwen/Qwen3-14B"
        )
    q14_by_t = {t["task"]: t for t in q14_rec["tasks"]}

    summary_obj: Dict[str, Any] = {
        "dense_scale_ladder_models": [
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-1.7B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen3-8B",
            "Qwen/Qwen3-14B",
            "Qwen/Qwen3-32B",
            "Qwen/Qwen2.5-72B",
        ],
        "sparse_moe_models": [
            "allenai/OLMoE-1B-7B-0924",
            "Qwen/Qwen3-30B-A3B",
        ],
        "cross_family_models": [
            "allenai/OLMo-2-1124-7B",
            "bigscience/bloomz-7b1",
        ],
        "vision_language_bridges": [
            "google/siglip-so400m-patch14-384 -> Qwen/Qwen3-4B",
            "google/siglip-so400m-patch14-384 -> Qwen/Qwen3-8B",
            "google/siglip-so400m-patch14-384 -> Qwen/Qwen3-32B",
        ],
        "qwen3_14b_lora_ste": {
            "model_id": "Qwen/Qwen3-14B",
            "gsm8k_n_train_pool": q14_by_t["gsm8k"]["n_train"] + q14_by_t["gsm8k"]["n_val"],
            "gsm8k_n_train": q14_by_t["gsm8k"]["n_train"],
            "gsm8k_n_val": q14_by_t["gsm8k"]["n_val"],
            "gsm8k_n_test": q14_by_t["gsm8k"]["n_test"],
            "bigbench_n_train_pool": (
                q14_by_t["tracking_shuffled_objects"]["n_train"]
                + q14_by_t["tracking_shuffled_objects"]["n_val"]
            ),
            "bigbench_n_train": q14_by_t["tracking_shuffled_objects"]["n_train"],
            "bigbench_n_val": q14_by_t["tracking_shuffled_objects"]["n_val"],
            "bigbench_n_test": q14_by_t["tracking_shuffled_objects"]["n_test"],
            "seeds": exp4_doc["coconut_peft_lora"]["seeds"],
            "horizons": exp4_doc["coconut_peft_lora"]["horizons"],
            "n_latent_arm_quant_cells_per_task": len(q14_by_t["gsm8k"]["latent_arms"]),
        },
    }

    return {
        "schema_version": "platonic_v2_cloud_pod_manifest_1.0",
        "tier": "merged",
        "git_commit": top_git_commit,
        "local_git_commit": local_git_commit,
        "frontier_git_commit": frontier_git_commit,
        "workspace_placeholder": "<pod_workspace>",
        "hardware": hardware_obj,
        "hf_checkpoints": hf_checkpoints_obj,
        "dataset_hashes": combined_ds_hashes,
        "artifacts": artifacts_map,
        "summary": summary_obj,
    }


def render_manifest_text(manifest: Dict[str, Any]) -> str:
    raw = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    return redact_non_version_ipv4(raw)


def check_manifest_parity(repo_root: Path) -> List[str]:
    """Compare on-disk ``manifest.json`` against the derived manifest when all 5 merged v2 files exist."""
    root = repo_root.resolve()
    v2_dir = root / "results" / "v2"
    manifest_path = v2_dir / "provenance" / "manifest.json"
    if not v2_dir.is_dir() or not manifest_path.is_file() or manifest_path.is_symlink():
        return []
    present = {p.name for p in v2_dir.iterdir() if p.is_file() and not p.is_symlink()}
    if not MERGED_V2_ARTIFACT_NAMES.issubset(present):
        return []
    try:
        derived = render_manifest_text(build_manifest(root))
    except Exception as exc:  # gates 9 and 10 call this: report any failure as an error, never a traceback
        return [f"ERR_MANIFEST_DRIFT: {type(exc).__name__}: {exc}"]
    disk_txt = manifest_path.read_text(encoding="utf-8")
    if disk_txt != derived:
        return [
            "ERR_MANIFEST_DRIFT: results/v2/provenance/manifest.json differs from "
            "python3 -I -B tools/refresh_v2_manifest.py output"
        ]
    return []


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Refresh or verify results/v2/provenance/manifest.json. "
            "Write mode writes manifest.json before verifying (leaving it on disk if verification exits 1). "
            "Without --stage-dir, hardware and hf_checkpoints are preserved from the on-disk manifest, so "
            "--check cannot detect edits confined to those two telemetry sections."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Repository root containing results/v2 (default: auto-detected).",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help=(
            "Cloud-pod frontier_stage directory containing hardware_telemetry.json and "
            "hf_checkpoint_provenance.json (both must be there). Never read unless this flag is given."
        ),
    )
    parser.add_argument(
        "--git-commit",
        type=str,
        default=None,
        help="Optional explicit 40-char git commit for top-level manifest git_commit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Verify on-disk manifest.json matches the derived manifest and passes verify_v2_provenance "
            "(preserves hardware and hf_checkpoints from the on-disk manifest unless --stage-dir is given)."
        ),
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip running verify_v2_provenance after writing (ignored with --check).",
    )
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    prov_dir = root / "results" / "v2" / "provenance"
    manifest_path = prov_dir / "manifest.json"

    notes: List[str] = []
    try:
        manifest = build_manifest(
            root,
            stage_dir=args.stage_dir,
            git_commit_override=args.git_commit,
            notes=notes,
        )
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out_txt = render_manifest_text(manifest)
    for note in notes:
        print(f"[manifest] note: {note}")

    if args.check:
        if not manifest_path.is_file() or manifest_path.is_symlink():
            print(f"ERR_MISSING_MANIFEST: {manifest_path}", file=sys.stderr)
            return 1
        disk_txt = manifest_path.read_text(encoding="utf-8")
        if disk_txt != out_txt:
            print(
                "ERR_MANIFEST_DRIFT: results/v2/provenance/manifest.json differs from "
                "python3 -I -B tools/refresh_v2_manifest.py output",
                file=sys.stderr,
            )
            return 1
        prov_stats: Dict[str, Any] = {}
        # In a checkout with .git the committed proof files must also settle every binding.
        errs = verify_v2_provenance(root, stats_out=prov_stats, require_proof_bundle=True)
        print(format_provenance_status_line(prov_stats))
        bundle_line = format_proof_bundle_status_line(prov_stats)
        if bundle_line is not None:
            print(bundle_line)
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            return 1
        print(
            f"[OK] manifest.json matches derived manifest ({len(manifest['artifacts'])} artifacts, "
            f"local={manifest['local_git_commit'][:7]}, frontier={manifest['frontier_git_commit'][:7]}) "
            "and passed verify_v2_provenance"
        )
        return 0

    prov_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(out_txt, encoding="utf-8")
    print(
        f"[manifest] wrote {manifest_path.relative_to(root).as_posix()} "
        f"({len(manifest['artifacts'])} artifacts, local={manifest['local_git_commit'][:7]}, "
        f"frontier={manifest['frontier_git_commit'][:7]}, git_commit={manifest['git_commit'][:7]})"
    )
    if not args.no_verify:
        prov_stats = {}
        errs = verify_v2_provenance(root, stats_out=prov_stats)
        print(format_provenance_status_line(prov_stats))
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            return 1
        print("[manifest] verify_v2_provenance PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
