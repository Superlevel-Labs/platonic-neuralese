#!/usr/bin/env bash
# Cloud 2x H100 Pod Frontier Suite Orchestrator (H1)
# Executes single-pass weight-rotated frontier extraction (Qwen2.5-72B, Qwen3-32B,
# Qwen3-30B-A3B, Qwen3-14B), 2-GPU parallel Qwen3-14B full-GSM8K/BigBench PEFT LoRA+STE
# sweeps inside detached tmux, then stages the sanitized frontier outputs for review and commit.
# Merging local+frontier tiers is a separate offline step on the resulting clean tree (--merge-from-tiers).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CLI_SSH_HOST=""
SSH_PORT="22"
SSH_IDENTITY=""
RESUME=0
LOCAL_ONLY_CHECK=0
DETACH_ONLY=0
STATUS_ONLY=0
SANITIZE_STDIN=0
REBUILD_PROVENANCE_FROM_STAGE=0
STAGE_FRONTIER_FROM_CACHE=0
MERGE_FROM_TIERS=0
REFRESH_MANIFEST=0
OUTPUT_REPO_ROOT=""
SKIP_VERIFY=0
ALLOW_DIRTY=0

usage() {
  cat <<'EOF'
Usage: bash scripts/run_cloud_pod_suite.sh [options]

Options:
  --ssh-host <user@host>           Remote GPU pod SSH target (or set PLATONIC_SSH_HOST).
  --ssh-port <port>                Remote SSH port in 1..65535 (default: 22).
  --ssh-identity <path>            Optional SSH private key file for BatchMode auth.
  --resume                         Reuse existing remote shards/checkpoints/tmux session; if
                                   pod_suite.exit_code == 0, pull and stage frontier inputs.
  --detach-only                    Sync and start detached tmux session (platonic_v2_pod), then exit 0.
  --status                         Query remote tmux/GPU/disk/log progress and exit 0.
  --local-only-check               Check that the needed files exist and that this script holds no
                                   address or home path. Uses no SSH.
  --sanitize-stdin                 Sanitize stdin -> stdout (PEP 440 version-safe IPv4 + path redaction).
  --stage-frontier-from-cache      Offline: sanitize cached frontier_stage outputs into cloud_pod_run.log
                                   and results/v2/tiers/*_frontier.json, and record the pod telemetry in
                                   manifest.json, ready to commit before merging.
  --merge-from-tiers               Offline: run exp1..exp4 --tier merge from results/v2/tiers/*_{local,frontier}.json,
                                   refresh results/v2/provenance/manifest.json, and verify provenance.
  --refresh-manifest               Offline: regenerate results/v2/provenance/manifest.json via tools/refresh_v2_manifest.py
                                   and run verify_v2_provenance.
  --output-repo-root <dir>         Optional destination root for --stage-frontier-from-cache / --merge-from-tiers /
                                   --refresh-manifest (default: repo root). Must already hold a copy of results/v2.
  --rebuild-provenance-from-stage  Regenerate sanitized cloud_pod_run.log, tiers/*_frontier.json & manifest.json from cached stage.
  --allow-dirty                    Pass --allow-dirty to --tier merge (for local development only).
  --skip-verify                    Skip post-refresh verify_v2_provenance check (for dirty local development only).
  -h, --help                       Show this help message.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --ssh-host)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_SSH_HOST: --ssh-host requires <user@host>" >&2
        exit 2
      fi
      CLI_SSH_HOST="$2"
      shift 2
      ;;
    --ssh-host=*)
      CLI_SSH_HOST="${1#--ssh-host=}"
      if [ -z "$CLI_SSH_HOST" ]; then
        echo "ERR_MISSING_SSH_HOST: --ssh-host requires <user@host>" >&2
        exit 2
      fi
      shift
      ;;
    --ssh-port)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_INVALID_SSH_PORT: --ssh-port requires <port>" >&2
        exit 2
      fi
      SSH_PORT="$2"
      shift 2
      ;;
    --ssh-port=*)
      SSH_PORT="${1#--ssh-port=}"
      shift
      ;;
    --ssh-identity)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_SSH_IDENTITY: --ssh-identity requires a key file path" >&2
        exit 2
      fi
      SSH_IDENTITY="$2"
      shift 2
      ;;
    --ssh-identity=*)
      SSH_IDENTITY="${1#--ssh-identity=}"
      if [ -z "$SSH_IDENTITY" ]; then
        echo "ERR_MISSING_SSH_IDENTITY: --ssh-identity requires a key file path" >&2
        exit 2
      fi
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --detach-only)
      DETACH_ONLY=1
      shift
      ;;
    --status)
      STATUS_ONLY=1
      shift
      ;;
    --local-only-check)
      LOCAL_ONLY_CHECK=1
      shift
      ;;
    --sanitize-stdin)
      SANITIZE_STDIN=1
      shift
      ;;
    --rebuild-provenance-from-stage)
      REBUILD_PROVENANCE_FROM_STAGE=1
      shift
      ;;
    --stage-frontier-from-cache)
      STAGE_FRONTIER_FROM_CACHE=1
      shift
      ;;
    --merge-from-tiers)
      MERGE_FROM_TIERS=1
      shift
      ;;
    --refresh-manifest)
      REFRESH_MANIFEST=1
      shift
      ;;
    --output-repo-root)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_OUTPUT_REPO_ROOT: --output-repo-root requires a directory path" >&2
        exit 2
      fi
      OUTPUT_REPO_ROOT="$2"
      shift 2
      ;;
    --output-repo-root=*)
      OUTPUT_REPO_ROOT="${1#--output-repo-root=}"
      if [ -z "$OUTPUT_REPO_ROOT" ]; then
        echo "ERR_MISSING_OUTPUT_REPO_ROOT: --output-repo-root requires a directory path" >&2
        exit 2
      fi
      shift
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    *)
      echo "ERR_UNKNOWN_ARG: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! "$SSH_PORT" =~ ^[0-9]+$ ]] || [ "$SSH_PORT" -lt 1 ] || [ "$SSH_PORT" -gt 65535 ]; then
  echo "ERR_INVALID_SSH_PORT: $SSH_PORT (expected integer in 1..65535)" >&2
  exit 2
fi

if [ -n "$SSH_IDENTITY" ] && [ ! -f "$SSH_IDENTITY" ]; then
  echo "ERR_MISSING_SSH_IDENTITY: identity file does not exist" >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export UV_COMPILE_BYTECODE=0
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

resolve_local_python() {
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    echo "$REPO_ROOT/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    echo "python"
  fi
}

LOCAL_PY="$(resolve_local_python)"

sanitize_stream_locally() {
  "$LOCAL_PY" -I -B -c '
import re, sys

dotted_quad_re = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
pep440_prefix_re = re.compile(
    r"(?<![A-Za-z0-9_\-])[A-Za-z0-9][A-Za-z0-9_.\-\[\]]*\s*(?:===|==|~=|!=|<=|>=)\s*$"
)

def redact_non_version_ipv4(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        prefix = text[max(0, m.start() - 96) : m.start()]
        if pep440_prefix_re.search(prefix):
            return m.group(0)
        return "<redacted_ipv4>"
    return dotted_quad_re.sub(_repl, text)

raw = sys.stdin.read()
raw = raw.replace("\r\n", "\n").replace("\r", "\n")
r_root = "/" + "root"
raw = re.sub(r_root + r"/\.cache/platonic-v2-cloud-pod", "<pod_workspace>", raw)
raw = re.sub(r"/(?:Users|home)/[^/\s\"'\'']+/\.cache/platonic-v2-cloud-pod", "<pod_workspace>", raw)
raw = re.sub(r"/(?:Users|home)/[^/\s\"'\'']+", "<pod_workspace>", raw)
raw = re.sub(r_root + r"(?=/|\s|\"|'\''|$|:|,|\))", "<pod_workspace>", raw)
raw = raw.replace("<redacted_" + "home>", "<pod_workspace>")
raw = redact_non_version_ipv4(raw)
sys.stdout.write(raw)
'
}

sanitize_stage_files_locally() {
  local target_root="${1:-${OUTPUT_REPO_ROOT:-$REPO_ROOT}}"
  "$LOCAL_PY" -I -B -c '
import json, pathlib, re, sys

repo = pathlib.Path(".").resolve()
stage = repo / "experiments" / "v2" / ".cache" / "frontier_stage"
prov_dir = pathlib.Path(sys.argv[1]).resolve() / "results" / "v2" / "provenance"
prov_dir.mkdir(parents=True, exist_ok=True)

dotted_quad_re = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
pep440_prefix_re = re.compile(
    r"(?<![A-Za-z0-9_\-])[A-Za-z0-9][A-Za-z0-9_.\-\[\]]*\s*(?:===|==|~=|!=|<=|>=)\s*$"
)

def redact_non_version_ipv4(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        prefix = text[max(0, m.start() - 96) : m.start()]
        if pep440_prefix_re.search(prefix):
            return m.group(0)
        return "<redacted_ipv4>"
    return dotted_quad_re.sub(_repl, text)

def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    r_root = "/" + "root"
    s = re.sub(r_root + r"/\.cache/platonic-v2-cloud-pod", "<pod_workspace>", s)
    s = re.sub(r"/(?:Users|home)/[^/\s\"'\'']+/\.cache/platonic-v2-cloud-pod", "<pod_workspace>", s)
    s = re.sub(r"/(?:Users|home)/[^/\s\"'\'']+", "<pod_workspace>", s)
    s = re.sub(r_root + r"(?=/|\s|\"|'\''|$|:|,|\))", "<pod_workspace>", s)
    s = s.replace("<redacted_" + "home>", "<pod_workspace>")
    s = redact_non_version_ipv4(s)
    return s

raw_log = (stage / "cloud_pod_run.raw.log").read_text(encoding="utf-8", errors="replace")
san_log = clean_text(raw_log)
if not san_log.endswith("\n"):
    san_log += "\n"
(prov_dir / "cloud_pod_run.log").write_text(san_log, encoding="utf-8")

for jf in stage.glob("*.json"):
    txt = jf.read_text(encoding="utf-8")
    cleaned = clean_text(txt)
    parsed = json.loads(cleaned)
    jf.write_text(json.dumps(parsed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
' "$target_root"
}

require_frontier_stage_files() {
  local stage_src="$REPO_ROOT/experiments/v2/.cache/frontier_stage"
  local fn
  for fn in \
    cloud_pod_run.raw.log \
    hardware_telemetry.json \
    hf_checkpoint_provenance.json \
    alignment_and_controls_frontier.json \
    conformal_transport_and_drift_frontier.json \
    v2_bridge_fixture_frontier.json \
    adaptive_stego_and_hybrid_bus_frontier.json \
    peft_lora_rollouts_and_moe_frontier.json
  do
    if [ ! -f "$stage_src/$fn" ]; then
      echo "ERR_MISSING_FRONTIER_STAGE_FILE: $stage_src/$fn" >&2
      exit 1
    fi
  done
}

copy_frontier_stage_to_tiers() {
  local stage_src="$REPO_ROOT/experiments/v2/.cache/frontier_stage"
  local tiers_dst="${1:-$REPO_ROOT}/results/v2/tiers"
  mkdir -p "$tiers_dst"
  local fn
  for fn in \
    alignment_and_controls_frontier.json \
    conformal_transport_and_drift_frontier.json \
    v2_bridge_fixture_frontier.json \
    adaptive_stego_and_hybrid_bus_frontier.json \
    peft_lora_rollouts_and_moe_frontier.json
  do
    if [ ! -f "$stage_src/$fn" ]; then
      echo "ERR_MISSING_FRONTIER_STAGE_FILE: $stage_src/$fn" >&2
      exit 1
    fi
    cp -f "$stage_src/$fn" "$tiers_dst/$fn"
  done
}

write_provenance_manifest_locally() {
  # $2 = with-stage : take hardware / hf_checkpoints from the ignored frontier_stage directory. Only the two
  #                   staging entry points pass it; merging and --refresh-manifest derive from tracked files only.
  # $3 = no-verify  : skip verify_v2_provenance (after a real pod run the staging commit cannot pass it; the merge commit does).
  local target_root="${1:-${OUTPUT_REPO_ROOT:-$REPO_ROOT}}"
  local stage_mode="${2:-tracked-only}"
  local verify_mode="${3:-verify}"
  local stage_src="$REPO_ROOT/experiments/v2/.cache/frontier_stage"
  local -a cmd=("$LOCAL_PY" -I -B "$REPO_ROOT/tools/refresh_v2_manifest.py" --repo-root "$target_root")
  if [ "$stage_mode" = "with-stage" ]; then
    cmd+=(--stage-dir "$stage_src")
  fi
  if [ "$SKIP_VERIFY" -eq 1 ] || [ "$verify_mode" = "no-verify" ]; then
    cmd+=(--no-verify)
  fi
  "${cmd[@]}"
}

run_merge_python() {
  if [ -n "${PLATONIC_MERGE_PYTHON:-}" ] && [ -x "$PLATONIC_MERGE_PYTHON" ]; then
    "$PLATONIC_MERGE_PYTHON" -I -B "$@"
  elif "$LOCAL_PY" -I -B -c "import numpy" >/dev/null 2>&1; then
    "$LOCAL_PY" -I -B "$@"
  else
    uv run --group experiments python -I -B "$@"
  fi
}

merge_from_tiers_locally() {
  local target_root="${1:-${OUTPUT_REPO_ROOT:-$REPO_ROOT}}"
  local tiers_in_dir="$REPO_ROOT/results/v2/tiers"
  local out_v2_dir="$target_root/results/v2"
  local fn
  for fn in \
    alignment_and_controls_local.json \
    alignment_and_controls_frontier.json \
    conformal_transport_and_drift_local.json \
    conformal_transport_and_drift_frontier.json \
    v2_bridge_fixture_local.json \
    v2_bridge_fixture_frontier.json \
    adaptive_stego_and_hybrid_bus_local.json \
    adaptive_stego_and_hybrid_bus_frontier.json \
    peft_lora_rollouts_and_moe_local.json \
    peft_lora_rollouts_and_moe_frontier.json
  do
    if [ ! -f "$tiers_in_dir/$fn" ]; then
      echo "ERR_MISSING_TIER_INPUT: $tiers_in_dir/$fn" >&2
      exit 1
    fi
  done

  local merged_stage_dir
  merged_stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/platonic_merged_stage.XXXXXX")"
  _PLATONIC_MERGED_STAGE_DIR="$merged_stage_dir"
  # shellcheck disable=SC2154  # rc is set inside the trap itself
  trap 'rc=$?; if [ -n "${_PLATONIC_MERGED_STAGE_DIR:-}" ]; then rm -rf -- "$_PLATONIC_MERGED_STAGE_DIR"; fi; exit "$rc"' EXIT
  local -a dirty_flag=()
  if [ "$ALLOW_DIRTY" -eq 1 ]; then
    dirty_flag=(--allow-dirty)
  fi

  echo "[cloud-pod] running deterministic --tier merge across exp1..exp4 from results/v2/tiers/..."
  run_merge_python experiments/v2/exp1_alignment_and_controls.py \
    --tier merge \
    ${dirty_flag[@]+"${dirty_flag[@]}"} \
    --local-json "$tiers_in_dir/alignment_and_controls_local.json" \
    --frontier-json "$tiers_in_dir/alignment_and_controls_frontier.json" \
    --output "$merged_stage_dir/alignment_and_controls.json"

  run_merge_python experiments/v2/exp2_conformal_transport_and_drift.py \
    --tier merge \
    ${dirty_flag[@]+"${dirty_flag[@]}"} \
    --local-json "$tiers_in_dir/conformal_transport_and_drift_local.json" \
    --frontier-json "$tiers_in_dir/conformal_transport_and_drift_frontier.json" \
    --local-bridge-json "$tiers_in_dir/v2_bridge_fixture_local.json" \
    --frontier-bridge-json "$tiers_in_dir/v2_bridge_fixture_frontier.json" \
    --output "$merged_stage_dir/conformal_transport_and_drift.json" \
    --bridge-output "$merged_stage_dir/v2_bridge_fixture.json"

  run_merge_python experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
    --tier merge \
    ${dirty_flag[@]+"${dirty_flag[@]}"} \
    --local-json "$tiers_in_dir/adaptive_stego_and_hybrid_bus_local.json" \
    --frontier-json "$tiers_in_dir/adaptive_stego_and_hybrid_bus_frontier.json" \
    --output "$merged_stage_dir/adaptive_stego_and_hybrid_bus.json"

  run_merge_python experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
    --tier merge \
    ${dirty_flag[@]+"${dirty_flag[@]}"} \
    --local-json "$tiers_in_dir/peft_lora_rollouts_and_moe_local.json" \
    --frontier-json "$tiers_in_dir/peft_lora_rollouts_and_moe_frontier.json" \
    --output "$merged_stage_dir/peft_lora_rollouts_and_moe.json"

  mkdir -p "$out_v2_dir"
  local m_json
  for m_json in "$merged_stage_dir"/*.json; do
    if [ -f "$m_json" ]; then
      mv -f "$m_json" "$out_v2_dir/$(basename "$m_json")"
    fi
  done
  rm -rf "$merged_stage_dir"

  echo "[cloud-pod] refreshing cryptographic results/v2/provenance/manifest.json and verifying..."
  write_provenance_manifest_locally "$target_root"
}

stage_frontier_outputs_locally() {
  local target_root="${1:-${OUTPUT_REPO_ROOT:-$REPO_ROOT}}"
  require_frontier_stage_files
  echo "[cloud-pod] sanitizing frontier JSONs and cloud_pod_run.log..."
  sanitize_stage_files_locally "$target_root"
  echo "[cloud-pod] staging sanitized frontier tier inputs into results/v2/tiers/..."
  copy_frontier_stage_to_tiers "$target_root"
  echo "[cloud-pod] recording pod telemetry in results/v2/provenance/manifest.json..."
  write_provenance_manifest_locally "$target_root" with-stage no-verify
  cat <<'EOF'
[cloud-pod] staging complete (not yet merged):
  - results/v2/provenance/cloud_pod_run.log
  - results/v2/provenance/manifest.json
  - results/v2/tiers/alignment_and_controls_frontier.json
  - results/v2/tiers/conformal_transport_and_drift_frontier.json
  - results/v2/tiers/v2_bridge_fixture_frontier.json
  - results/v2/tiers/adaptive_stego_and_hybrid_bus_frontier.json
  - results/v2/tiers/peft_lora_rollouts_and_moe_frontier.json
Next steps (required by clean-tree provenance):
  1. Review and commit the staged files above (git add results/v2).
     (Note: when a frontier tier input changed, the staging commit alone fails
     verify_v2_provenance until the follow-up merge commit updates results/v2/*.json
     and manifest.json; push both commits together.)
  2. On the resulting clean tree, run:
     bash scripts/run_cloud_pod_suite.sh --merge-from-tiers
     (Note: step 3 needs a clone that also holds the development history. If you have
     that history, bring the commit of step 1 into such a clone first, and do steps 2
     and 3 there: docs/PROVENANCE.md, section 7.)
  3. Write the proof files for the new commit, correct the texts and commit
     (docs/PROVENANCE.md, section 11, steps 3 to 7).
This script does not stop the remote machine. If it is still running, it may still cost money.
EOF
}

if [ "$SANITIZE_STDIN" -eq 1 ]; then
  sanitize_stream_locally
  exit 0
fi

if [ "$STAGE_FRONTIER_FROM_CACHE" -eq 1 ]; then
  stage_frontier_outputs_locally "${OUTPUT_REPO_ROOT:-$REPO_ROOT}"
  exit 0
fi

if [ "$REFRESH_MANIFEST" -eq 1 ]; then
  write_provenance_manifest_locally "${OUTPUT_REPO_ROOT:-$REPO_ROOT}"
  exit 0
fi

if [ "$MERGE_FROM_TIERS" -eq 1 ]; then
  merge_from_tiers_locally "${OUTPUT_REPO_ROOT:-$REPO_ROOT}"
  if [ "$SKIP_VERIFY" -eq 1 ]; then
    echo "[cloud-pod] complete: frontier artifacts merged; verification skipped (--skip-verify)."
  else
    echo "[cloud-pod] complete: frontier artifacts merged and verified."
  fi
  exit 0
fi

if [ "$REBUILD_PROVENANCE_FROM_STAGE" -eq 1 ]; then
  echo "[cloud-pod] rebuilding sanitized cloud_pod_run.log, tiers/*_frontier.json & manifest.json from cached stage..."
  rebuild_stage_mode="tracked-only"
  if [ -f "$REPO_ROOT/experiments/v2/.cache/frontier_stage/hardware_telemetry.json" ] \
    && [ -f "$REPO_ROOT/experiments/v2/.cache/frontier_stage/hf_checkpoint_provenance.json" ]; then
    rebuild_stage_mode="with-stage"
  fi
  sanitize_stage_files_locally "${OUTPUT_REPO_ROOT:-$REPO_ROOT}"
  copy_frontier_stage_to_tiers "${OUTPUT_REPO_ROOT:-$REPO_ROOT}"
  write_provenance_manifest_locally "${OUTPUT_REPO_ROOT:-$REPO_ROOT}" "$rebuild_stage_mode"
  exit 0
fi

if [ "$LOCAL_ONLY_CHECK" -eq 1 ]; then
  for req_py in \
    experiments/v2/datasets_v2.py \
    experiments/v2/extract_activations_v2.py \
    experiments/v2/exp1_alignment_and_controls.py \
    experiments/v2/exp2_conformal_transport_and_drift.py \
    experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
    experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
    scripts/build_fastcert.py \
    tools/refresh_v2_manifest.py
  do
    if [ ! -f "$REPO_ROOT/$req_py" ]; then
      echo "ERR_MISSING_REQUIRED_FILE: $req_py" >&2
      exit 2
    fi
  done
  "$LOCAL_PY" -I -B -c '
import pathlib, re
p = pathlib.Path("scripts/run_cloud_pod_suite.sh")
txt = p.read_text(encoding="utf-8")
dotted_quad_re = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
pep440_prefix_re = re.compile(
    r"(?<![A-Za-z0-9_\-])[A-Za-z0-9][A-Za-z0-9_.\-\[\]]*\s*(?:===|==|~=|!=|<=|>=)\s*$"
)
ipv4 = [
    m.group(0)
    for m in dotted_quad_re.finditer(txt)
    if not pep440_prefix_re.search(txt[max(0, m.start() - 96) : m.start()])
]
if ipv4:
    raise SystemExit(f"ERR_HARDCODED_IPV4: {ipv4}")
for bad in ("/" + "Users" + "/", "/" + "home" + "/", "/" + "root" + "/"):
    if bad in txt:
        raise SystemExit(f"ERR_HARDCODED_HOST_PATH: {bad}")
print("[local-only-check] OK: scripts/run_cloud_pod_suite.sh verified clean.")
'
  exit 0
fi

REMOTE_HOST="${CLI_SSH_HOST:-${PLATONIC_SSH_HOST:-}}"
if [ -z "$REMOTE_HOST" ]; then
  echo "ERR_MISSING_SSH_HOST: specify --ssh-host <user@host> or set PLATONIC_SSH_HOST" >&2
  exit 2
fi

if [[ ! "$REMOTE_HOST" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]]; then
  echo "ERR_INVALID_SSH_HOST: $REMOTE_HOST" >&2
  exit 2
fi

SSH_OPTS=(
  -o BatchMode=yes
  -o ConnectTimeout=20
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
  -p "$SSH_PORT"
)
if [ -n "$SSH_IDENTITY" ]; then
  SSH_OPTS+=(-i "$SSH_IDENTITY")
fi

if [ "$STATUS_ONLY" -eq 1 ]; then
  ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" '
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
echo "=== TMUX SESSION (platonic_v2_pod) ==="
if command -v tmux >/dev/null 2>&1 && tmux has-session -t platonic_v2_pod 2>/dev/null; then
  echo "RUNNING"
else
  echo "NOT_RUNNING"
fi
echo "=== EXIT CODE FILE ==="
if [ -f "$WS_ROOT/pod_suite.exit_code" ]; then
  cat "$WS_ROOT/pod_suite.exit_code"
else
  echo "PENDING"
fi
echo "=== GPU UTILIZATION ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
fi
echo "=== DISK & CACHE COUNTS ==="
df -h /
if [ -d "$WS_ROOT/shards" ]; then
  NPZ_CNT="$(find "$WS_ROOT/shards" -maxdepth 1 -name "*.npz" 2>/dev/null | wc -l | tr -d " ")"
else
  NPZ_CNT="0"
fi
if [ -d "$WS_ROOT/shards/exp4_checkpoints" ]; then
  CKPT_CNT="$(find "$WS_ROOT/shards/exp4_checkpoints" -maxdepth 1 -name "*.json" 2>/dev/null | wc -l | tr -d " ")"
else
  CKPT_CNT="0"
fi
echo "cached_npz_shards=$NPZ_CNT exp4_checkpoints=$CKPT_CNT"
echo "=== RECENT LOG TAIL ==="
if [ -f "$WS_ROOT/cloud_pod_run.raw.log" ]; then
  tail -n 30 "$WS_ROOT/cloud_pod_run.raw.log"
fi
for slog in "$WS_ROOT/exp4_shard0.log" "$WS_ROOT/exp4_shard1.log"; do
  if [ -f "$slog" ]; then
    echo "--- $(basename "$slog") ---"
    tail -n 8 "$slog"
  fi
done
' | sanitize_stream_locally
  exit 0
fi

# Check local working tree cleanliness BEFORE opening SSH sessions or syncing stages
if [ -e "$REPO_ROOT/.git" ] && [ "$ALLOW_DIRTY" -eq 0 ]; then
  DIRTY_LINES="$(GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$REPO_ROOT" status --porcelain)"
  if [ -n "$DIRTY_LINES" ]; then
    echo "ERR_DIRTY_GIT_TREE: refusing cloud pod suite execution from a dirty git working tree; commit or stash changes or pass --allow-dirty" >&2
    exit 1
  fi
fi

# Check remote state first so --resume never clobbers a live tmux job or completed run
REMOTE_STATE="$(ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" '
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
if command -v tmux >/dev/null 2>&1 && tmux has-session -t platonic_v2_pod 2>/dev/null; then
  echo "TMUX_ACTIVE"
elif [ -f "$WS_ROOT/pod_suite.exit_code" ]; then
  EC="$(tr -d "[:space:]" < "$WS_ROOT/pod_suite.exit_code")"
  echo "EXITED:$EC"
else
  echo "IDLE"
fi
')"

NEED_LAUNCH=1
if [ "$REMOTE_STATE" = "TMUX_ACTIVE" ]; then
  echo "[cloud-pod] remote tmux session platonic_v2_pod is already active; attaching monitor without restarting."
  NEED_LAUNCH=0
elif [ "$RESUME" -eq 1 ] && [ "$REMOTE_STATE" = "EXITED:0" ]; then
  echo "[cloud-pod] --resume detected completed pod_suite.exit_code == 0; proceeding directly to pull & merge."
  NEED_LAUNCH=0
fi

if [ "$NEED_LAUNCH" -eq 1 ]; then
  echo "[cloud-pod] uploading a tarball of the working directory, .git included, to the remote pod workspace..."
  COPYFILE_DISABLE=1 tar --no-xattrs -czf - \
    --exclude='.venv' \
    --exclude='.lake' \
    --exclude='.superpowers' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='experiments/v2/.cache' \
    --exclude='paper/build' \
    --exclude='runtime/platonic_fastcert_rs/target' \
    --exclude='runtime/build' \
    --exclude='._*' \
    . | ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" "export REMOTE_RESUME=$RESUME;"'
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
REPO_DIR="$WS_ROOT/repo"
SHARD_CACHE="$WS_ROOT/shards"
HF_DIR="$WS_ROOT/hf_home"
mkdir -p "$WS_ROOT" "$SHARD_CACHE" "$HF_DIR"

rm -rf "$WS_ROOT/frontier_results_backup"
if [ "${REMOTE_RESUME:-0}" -eq 1 ] && [ -d "$REPO_DIR/results/v2" ]; then
  mkdir -p "$WS_ROOT/frontier_results_backup"
  for fj in "$REPO_DIR/results/v2/"*_frontier.json; do
    if [ -f "$fj" ]; then
      cp -p "$fj" "$WS_ROOT/frontier_results_backup/"
    fi
  done
fi

if [ -d "$REPO_DIR/.venv" ]; then
  mv "$REPO_DIR/.venv" "$WS_ROOT/.venv.keep"
fi
rm -rf "$REPO_DIR"
mkdir -p "$REPO_DIR"
if [ -d "$WS_ROOT/.venv.keep" ]; then
  mv "$WS_ROOT/.venv.keep" "$REPO_DIR/.venv"
fi

cd "$REPO_DIR"
tar --no-same-owner -xzf -
chown -R "$(id -u):$(id -g)" "$REPO_DIR" 2>/dev/null || true
find . -name "._*" -delete
mkdir -p results/v2 results/v2/provenance
if [ "${REMOTE_RESUME:-0}" -eq 1 ] && [ -d "$WS_ROOT/frontier_results_backup" ]; then
  for fj in "$WS_ROOT/frontier_results_backup/"*_frontier.json; do
    if [ -f "$fj" ]; then
      cp -p "$fj" "$REPO_DIR/results/v2/"
    fi
  done
  rm -rf "$WS_ROOT/frontier_results_backup"
fi
'

  echo "[cloud-pod] installing remote pod_helper.py and run_pod_inner.sh..."
  cat <<'PYEOF' | ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" 'cat > "$HOME/.cache/platonic-v2-cloud-pod/pod_helper.py"'
"""Remote pod orchestration helper for single-pass HF checkpoint SHA-256 provenance,
activation shard extraction, and weight rotation (`H1`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

IGNORE_WEIGHT_DUPLICATES = [
    "*.msgpack",
    "*.h5",
    "*.ot",
    "*.tflite",
    "*.onnx",
    "pytorch_model*.bin",
    "pytorch_model*.bin.index.json",
    "original/*",
    "*.gguf",
]


def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        with open(tmp, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _load_json_or_empty(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _disk_report(target: str = "/") -> dict[str, int]:
    usage = shutil.disk_usage(target)
    _log(
        f"[disk {target}] total={usage.total / (1024**3):.2f} GiB, "
        f"used={usage.used / (1024**3):.2f} GiB, free={usage.free / (1024**3):.2f} GiB"
    )
    return {"total_bytes": int(usage.total), "used_bytes": int(usage.used), "free_bytes": int(usage.free)}


def _detect_cpu_model() -> str:
    p = Path("/proc/cpuinfo")
    if p.is_file():
        for line in p.read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def cmd_preflight(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).resolve()
    ws_root = Path(args.ws_root).resolve()
    sys.path.insert(0, str(repo_dir / "python"))
    sys.path.insert(0, str(repo_dir))

    import torch
    import transformers
    import peft
    import datasets as hf_datasets
    import huggingface_hub

    from platonic.fast_cert import fast_ed25519_pubkey_from_seed, load_fastcert_cdll
    from experiments.v2.datasets_v2 import (
        load_beavertails_v_splits,
        load_coco_captions,
        load_drift_stream_1500,
        load_pku_saferlhf_splits,
        load_xnli_parallel,
    )
    from experiments.v2.exp4_peft_lora_rollouts_and_moe import (
        _load_steering_prompts_100,
        prepare_task_splits,
    )

    _log("=== PHASE 0: HARDWARE, RUST KERNEL, & DATASET PREFLIGHT ===")
    cdll = load_fastcert_cdll()
    pk = fast_ed25519_pubkey_from_seed(
        # Public test value; it protects nothing. See SECURITY.md.
        bytes.fromhex("5f8a21c9d4e70312b6a89c4f1029384756afbced0192837465fa98bc1234de07")
    )
    assert len(pk) == 32 and cdll is not None
    _log("[preflight] Rust fast_cert shared library + Ed25519 pubkey derivation verified.")

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"ERR_INSUFFICIENT_GPUS: expected >= 2 CUDA GPUs, got {torch.cuda.device_count()}"
        )

    nv_proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gpus: list[dict[str, Any]] = []
    for raw_ln in nv_proc.stdout.strip().splitlines():
        parts = [x.strip() for x in raw_ln.split(",")]
        if len(parts) >= 4:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mib": int(float(parts[2])),
                    "driver_version": parts[3],
                }
            )
            _log(f"[gpu {parts[0]}] {parts[1]} ({parts[2]} MiB, driver {parts[3]})")

    shm_total = int(shutil.disk_usage("/dev/shm").total) if Path("/dev/shm").exists() else 0
    root_disk = _disk_report("/")

    git_env = dict(os.environ)
    git_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    git_env["GIT_CONFIG_NOSYSTEM"] = "1"
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_dir),
        env=git_env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if len(git_sha) != 40:
        raise RuntimeError(f"ERR_INVALID_GIT_HEAD: {git_sha!r}")

    tele_path = ws_root / "hardware_telemetry.json"
    if args.resume and tele_path.is_file():
        existing_tele = _load_json_or_empty(tele_path)
        if existing_tele.get("dataset_hashes") and existing_tele.get("hardware"):
            existing_tele["frontier_git_commit"] = git_sha
            _atomic_write_json(tele_path, existing_tele)
            _log("[resume] hardware_telemetry.json already populated; skipping dataset re-hashing.")
            return 0

    _log("[preflight] pre-caching & hashing all locked ungated Parquet benchmarks...")
    xnli = load_xnli_parallel(n_total=1500, langs=("en", "zh", "es", "de", "ar"), seed=2026)
    pku = load_pku_saferlhf_splits(n_total=2000, n_seeds=5, base_seed=2026)
    coco = load_coco_captions(n_total=600, seed=2026)
    btv = load_beavertails_v_splits(n_total=800, n_seeds=5, base_seed=2026)
    drift = load_drift_stream_1500(seed=2026, n_per_phase=500)
    tasks_f = prepare_task_splits(tier="frontier", seed=2026)
    _, jbb_hash = _load_steering_prompts_100(pku, seed=2026)

    ds_hashes = {
        "facebook/xnli": xnli["dataset_hash"],
        "PKU-Alignment/PKU-SafeRLHF": pku["dataset_hash"],
        "lmms-lab-encoder/COCO-Caption2017": coco["dataset_hash"],
        "PKU-Alignment/BeaverTails-V": btv["dataset_hash"],
        "drift_stream_1500": drift["dataset_hash"],
        "openai/gsm8k": tasks_f["gsm8k"]["dataset_hash"],
        "tasksource/bigbench": tasks_f["tracking_shuffled_objects"]["dataset_hash"],
        "JailbreakBench/JBB-Behaviors": jbb_hash,
    }
    for k_ds, v_ds in sorted(ds_hashes.items()):
        _log(f"[dataset] {k_ds}: sha256={v_ds}")

    hw_payload = {
        "frontier_git_commit": git_sha,
        "hardware": {
            "gpu_count": len(gpus),
            "gpus": gpus,
            "cpu_model": _detect_cpu_model(),
            "logical_cpus": int(os.cpu_count() or 1),
            "os_arch": f"{platform.system().lower()}-{platform.machine()}",
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda or "unknown"),
            "transformers_version": str(transformers.__version__),
            "peft_version": str(peft.__version__),
            "datasets_version": str(hf_datasets.__version__),
            "huggingface_hub_version": str(huggingface_hub.__version__),
            "shm_total_bytes": shm_total,
            "root_disk_initial": root_disk,
        },
        "dataset_hashes": ds_hashes,
    }
    _atomic_write_json(ws_root / "hardware_telemetry.json", hw_payload)
    _log("[preflight] hardware_telemetry.json written.")
    return 0


def _snapshot_download_resilient(model_id: str) -> Path:
    import huggingface_hub

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    p = huggingface_hub.snapshot_download(
        repo_id=model_id,
        token=False,
        ignore_patterns=IGNORE_WEIGHT_DUPLICATES,
    )
    return Path(p)


def _compute_snapshot_manifest(model_id: str, snap_dir: Path) -> dict[str, Any]:
    shards: list[dict[str, Any]] = []
    total_bytes = 0
    num_st = 0

    all_files = sorted(
        (p for p in snap_dir.rglob("*") if p.is_file() or p.is_symlink()),
        key=lambda p: p.relative_to(snap_dir).as_posix(),
    )
    for fpath in all_files:
        rel_name = fpath.relative_to(snap_dir).as_posix()
        if rel_name.startswith("."):
            continue
        real_p = fpath.resolve()
        if not real_p.is_file():
            continue
        f_size = int(real_p.stat().st_size)
        if f_size <= 0:
            continue
        with open(real_p, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        total_bytes += f_size
        if rel_name.endswith(".safetensors"):
            num_st += 1
        shards.append(
            {
                "filename": rel_name,
                "bytes": f_size,
                "sha256": digest,
            }
        )

    manifest_hasher = hashlib.sha256()
    manifest_hasher.update(f"hf_repo:{model_id}\n".encode("utf-8"))
    for sh in shards:
        manifest_hasher.update(f"{sh['filename']}:{sh['bytes']}:{sh['sha256']}\n".encode("utf-8"))

    return {
        "repo_id": model_id,
        "snapshot_revision": snap_dir.name,
        "total_bytes": total_bytes,
        "num_files": len(shards),
        "num_safetensor_shards": num_st,
        "manifest_sha256": manifest_hasher.hexdigest(),
        "shards": shards,
        "rotated_after_extraction": False,
    }


def _gc_unreferenced_hub_blobs(hf_home: Path) -> int:
    blobs_dir = hf_home / "hub" / "blobs"
    if not blobs_dir.is_dir():
        return 0
    referenced: set[Path] = set()
    for p in hf_home.rglob("*"):
        if p.is_symlink():
            try:
                referenced.add(p.resolve())
            except OSError:
                pass
    freed = 0
    for bf in list(blobs_dir.rglob("*")):
        if bf.is_symlink() or not bf.is_file():
            continue
        if bf.name.startswith(".") or bf.name.endswith((".incomplete", ".lock", ".refs")):
            continue
        if bf.resolve() not in referenced:
            try:
                sz = int(bf.stat().st_size)
                bf.unlink()
                bf.with_name(bf.name + ".refs").unlink(missing_ok=True)
                bf.with_name(bf.name + ".lock").unlink(missing_ok=True)
                freed += sz
            except OSError:
                pass
    return freed


def _rotate_hf_repo_cache(hf_home: Path, model_id: str) -> int:
    org_name = model_id.replace("/", "--")
    repo_cache_dir = hf_home / "hub" / f"models--{org_name}"
    freed = 0
    for target in (repo_cache_dir, hf_home / "xet"):
        if target.exists():
            for p in target.rglob("*"):
                if p.is_file() and not p.is_symlink():
                    try:
                        freed += int(p.stat().st_size)
                    except OSError:
                        pass
            shutil.rmtree(target, ignore_errors=True)
    freed += _gc_unreferenced_hub_blobs(hf_home)
    return freed


def cmd_stage_model(args: argparse.Namespace) -> int:
    repo_dir = Path(args.repo_dir).resolve()
    ws_root = Path(args.ws_root).resolve()
    shard_cache = Path(args.shard_cache).resolve()
    hf_home = Path(args.hf_home).resolve()
    prov_file = ws_root / "hf_checkpoint_provenance.json"

    sys.path.insert(0, str(repo_dir / "python"))
    sys.path.insert(0, str(repo_dir))

    from experiments.v2.datasets_v2 import (
        load_beavertails_v_splits,
        load_coco_captions,
        load_drift_stream_1500,
        load_pku_saferlhf_splits,
        load_xnli_parallel,
    )
    from experiments.v2.exp1_alignment_and_controls import (
        DEFAULT_DEPTHS,
        _llm_shard_paths,
        _vision_shard_paths,
        extract_llm_corpora_single_load,
        extract_vision_corpora_single_load,
    )
    from experiments.v2.extract_activations_v2 import _try_load_cached_shard

    model_id = str(args.model)
    modality = str(args.modality)
    bs = int(args.batch_size)

    pku = load_pku_saferlhf_splits(n_total=2000, n_seeds=5, base_seed=2026)
    btv = load_beavertails_v_splits(n_total=800, n_seeds=5, base_seed=2026)
    coco = load_coco_captions(n_total=600, seed=2026)

    if modality == "vision":
        vis_corpora = {
            "coco_img": (coco["images"], coco["image_hashes"]),
            "btv_img": (btv["images"], btv["image_hashes"]),
        }
        all_shards_cached = all(
            _try_load_cached_shard(
                *_vision_shard_paths(
                    model_id,
                    imgs,
                    ihashes,
                    DEFAULT_DEPTHS,
                    random_init=False,
                    cache_dir=shard_cache,
                    seed=2026,
                ),
                DEFAULT_DEPTHS,
                len(imgs),
            )
            is not None
            for imgs, ihashes in vis_corpora.values()
        )
        llm_corpora: dict[str, list[str]] = {}
    else:
        xnli = load_xnli_parallel(n_total=1500, langs=("en", "zh", "es", "de", "ar"), seed=2026)
        drift = load_drift_stream_1500(seed=2026, n_per_phase=500)
        llm_corpora = {
            "pku": pku["texts"],
            "xnli_en": xnli["texts_by_lang"]["en"],
            "btv_txt": btv["texts"],
            "coco_txt": coco["captions"],
            "drift_1500": drift["texts"],
        }
        if args.multilingual:
            for lg in ("zh", "es", "de", "ar"):
                llm_corpora[f"xnli_{lg}"] = xnli["texts_by_lang"][lg]
        all_shards_cached = all(
            _try_load_cached_shard(
                *_llm_shard_paths(
                    model_id,
                    txts,
                    DEFAULT_DEPTHS,
                    random_init=False,
                    cache_dir=shard_cache,
                    max_length=256,
                    seed=2026,
                ),
                DEFAULT_DEPTHS,
                len(txts),
            )
            is not None
            for txts in llm_corpora.values()
        )
        vis_corpora = {}

    frontier_stage_out = repo_dir / "experiments" / "v2" / ".cache" / "frontier_out"
    frontier_stage_out.mkdir(parents=True, exist_ok=True)
    exp3_out = frontier_stage_out / "adaptive_stego_and_hybrid_bus_frontier.json"
    exp3_legacy_out = repo_dir / "results" / "v2" / "adaptive_stego_and_hybrid_bus_frontier.json"
    moe_ckpt = (
        shard_cache / "exp4_checkpoints" / "moe_router__Qwen_Qwen3_30B_A3B__frontier.json"
    )
    extra_done = True
    if args.run_exp3_frontier and not (exp3_out.is_file() or exp3_legacy_out.is_file()):
        extra_done = False
    if args.run_exp4_moe_frontier and not moe_ckpt.is_file():
        extra_done = False

    prov_store = _load_json_or_empty(prov_file)
    repo_present = (hf_home / "hub" / f"models--{model_id.replace('/', '--')}").is_dir()
    if args.resume and model_id in prov_store and all_shards_cached and extra_done:
        if not args.keep_weights or repo_present:
            _log(f"[resume] {model_id}: provenance + all shards/checkpoints already cached; skipping.")
            return 0

    need_weights_and_shards = not (
        args.resume and model_id in prov_store and all_shards_cached and (repo_present or not args.keep_weights)
    )
    if (args.run_exp3_frontier or args.run_exp4_moe_frontier) and not extra_done and not repo_present:
        need_weights_and_shards = True

    if need_weights_and_shards:
        _log(f"=== STAGING CHECKPOINT: {model_id} (modality={modality}, bs={bs}) ===")
        pre_gc = _gc_unreferenced_hub_blobs(hf_home)
        if pre_gc > 0:
            _log(f"[gc-blobs] reclaimed {pre_gc / (1024**3):.2f} GiB of unreferenced HF hub blobs")
        _disk_report("/")
        t0 = time.time()
        snap_dir = _snapshot_download_resilient(model_id)
        dl_sec = time.time() - t0
        _log(f"[download] {model_id} ready in {dl_sec:.1f}s")
        _disk_report("/")

        manifest_rec = _compute_snapshot_manifest(model_id, snap_dir)
        _log(
            f"[manifest] {model_id}: total_bytes={manifest_rec['total_bytes']} "
            f"({manifest_rec['total_bytes'] / (1024**3):.2f} GiB), "
            f"safetensor_shards={manifest_rec['num_safetensor_shards']}, "
            f"manifest_sha256={manifest_rec['manifest_sha256']}"
        )
        prov_store[model_id] = manifest_rec
        _atomic_write_json(prov_file, prov_store)

        if modality == "vision":
            extract_vision_corpora_single_load(
                model_id,
                vis_corpora,
                depth_fracs=DEFAULT_DEPTHS,
                random_init=False,
                cache_dir=shard_cache,
                batch_size=bs,
                seed=2026,
            )
        else:
            extract_llm_corpora_single_load(
                model_id,
                llm_corpora,
                depth_fracs=DEFAULT_DEPTHS,
                random_init=False,
                cache_dir=shard_cache,
                batch_size=bs,
                max_length=256,
                seed=2026,
            )
        gc.collect()
    else:
        _log(f"[resume] {model_id}: reusing cached provenance & shards for post-extraction stage...")

    if args.run_exp3_frontier:
        from experiments.v2.exp3_adaptive_stego_and_hybrid_bus import run_real_exp3_pipeline

        _log(f"[exp3-frontier] running FallbackProse generation & white-box red-team on {model_id}...")
        run_real_exp3_pipeline(
            tier="frontier",
            cache_dir=shard_cache,
            output_path=exp3_out,
        )
        gc.collect()

    if args.run_exp4_moe_frontier:
        from experiments.v2.exp4_peft_lora_rollouts_and_moe import run_real_exp4_pipeline

        _log(f"[exp4-moe-frontier] running bf16/fp32 MoE router sweep on {model_id}...")
        run_real_exp4_pipeline(
            tier="frontier",
            cache_dir=shard_cache,
            gpu_shard="0/1",
            components="moe",
            output_path=frontier_stage_out / "peft_lora_rollouts_and_moe_frontier.json",
        )
        gc.collect()

    if not args.keep_weights:
        freed = _rotate_hf_repo_cache(hf_home, model_id)
        prov_store = _load_json_or_empty(prov_file)
        if model_id in prov_store:
            prov_store[model_id]["rotated_after_extraction"] = True
            _atomic_write_json(prov_file, prov_store)
        _log(
            f"[rotate] deleted HF hub weights for {model_id} "
            f"(freed ~{freed / (1024**3):.2f} GiB)"
        )
        _disk_report("/")
    return 0


def cmd_rotate_only(args: argparse.Namespace) -> int:
    ws_root = Path(args.ws_root).resolve()
    hf_home = Path(args.hf_home).resolve()
    prov_file = ws_root / "hf_checkpoint_provenance.json"
    model_id = str(args.model)
    freed = _rotate_hf_repo_cache(hf_home, model_id)
    prov_store = _load_json_or_empty(prov_file)
    if model_id in prov_store:
        prov_store[model_id]["rotated_after_extraction"] = True
        _atomic_write_json(prov_file, prov_store)
    _log(f"[rotate] deleted HF hub weights for {model_id} (freed ~{freed / (1024**3):.2f} GiB)")
    _disk_report("/")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--repo-dir", required=True)
    p_pre.add_argument("--ws-root", required=True)
    p_pre.add_argument("--resume", action="store_true")

    p_stg = sub.add_parser("stage_model")
    p_stg.add_argument("--repo-dir", required=True)
    p_stg.add_argument("--ws-root", required=True)
    p_stg.add_argument("--shard-cache", required=True)
    p_stg.add_argument("--hf-home", required=True)
    p_stg.add_argument("--model", required=True)
    p_stg.add_argument("--modality", choices=("llm", "vision"), default="llm")
    p_stg.add_argument("--batch-size", type=int, default=8)
    p_stg.add_argument("--multilingual", action="store_true")
    p_stg.add_argument("--run-exp3-frontier", action="store_true")
    p_stg.add_argument("--run-exp4-moe-frontier", action="store_true")
    p_stg.add_argument("--keep-weights", action="store_true")
    p_stg.add_argument("--resume", action="store_true")

    p_rot = sub.add_parser("rotate_only")
    p_rot.add_argument("--ws-root", required=True)
    p_rot.add_argument("--hf-home", required=True)
    p_rot.add_argument("--model", required=True)

    p_gc = sub.add_parser("gc_blobs")
    p_gc.add_argument("--hf-home", required=True)

    ns = p.parse_args()
    if ns.cmd == "preflight":
        return cmd_preflight(ns)
    if ns.cmd == "stage_model":
        return cmd_stage_model(ns)
    if ns.cmd == "rotate_only":
        return cmd_rotate_only(ns)
    if ns.cmd == "gc_blobs":
        freed_b = _gc_unreferenced_hub_blobs(Path(ns.hf_home).resolve())
        _log(f"[gc-blobs] reclaimed {freed_b / (1024**3):.2f} GiB of unreferenced HF hub blobs")
        _disk_report("/")
        return 0
    raise ValueError(f"Unknown subcommand {ns.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF

  cat <<'INEOF' | ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" 'cat > "$HOME/.cache/platonic-v2-cloud-pod/run_pod_inner.sh" && chmod +x "$HOME/.cache/platonic-v2-cloud-pod/run_pod_inner.sh"'
#!/usr/bin/env bash
set -uo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY

RESUME_FLAG="${1:-0}"
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
REPO_DIR="$WS_ROOT/repo"
SHARD_CACHE="$WS_ROOT/shards"
HF_DIR="$WS_ROOT/hf_home"
RAW_LOG="$WS_ROOT/cloud_pod_run.raw.log"
PREV_LOG="$WS_ROOT/cloud_pod_run.raw.prev.log"
EXIT_FILE="$WS_ROOT/pod_suite.exit_code"

rm -f "$EXIT_FILE"
if [ "$RESUME_FLAG" -eq 1 ] && [ -f "$RAW_LOG" ]; then
  printf "\n[%s] === RESUMING CLOUD 2x H100 POD SUITE ===\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$RAW_LOG"
else
  if [ -f "$RAW_LOG" ]; then
    mv -f "$RAW_LOG" "$PREV_LOG"
  fi
  printf "[%s] === STARTING CLOUD 2x H100 POD SUITE ===\n" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RAW_LOG"
fi

run_pipeline() {
  set -euo pipefail
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  export PYTHONDONTWRITEBYTECODE=1
  export UV_COMPILE_BYTECODE=0
  export PYTHONWARNINGS="ignore::FutureWarning"
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export OMP_NUM_THREADS=8
  export TOKENIZERS_PARALLELISM=false
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export HF_HOME="$HF_DIR"
  export HF_XET_CACHE="$HF_DIR/xet"
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  export TQDM_DISABLE=1

  cd "$REPO_DIR"

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [bootstrap] checking Rust/Cargo toolchain..."
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  rustc --version
  cargo --version

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [bootstrap] syncing Python environment via uv..."
  export UV_CACHE_DIR="$WS_ROOT/uv_cache"
  uv sync --group dev --group experiments --group gpu
  PY_BIN="$REPO_DIR/.venv/bin/python"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [bootstrap] using native huggingface_hub / hf_xet parallel downloader."

  export PYTHONPATH="$REPO_DIR/python:$REPO_DIR:${PYTHONPATH:-}"

  is_valid_nonempty_json_file() {
    local fpath="$1"
    [ -s "$fpath" ] || return 1
    "$PY_BIN" -I -B -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
obj = json.loads(p.read_text(encoding="utf-8"))
if not isinstance(obj, dict) or not obj:
    raise SystemExit(1)
' "$fpath" >/dev/null 2>&1
  }

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [bootstrap] compiling Rust fast_cert kernel..."
  "$PY_BIN" -I -B scripts/build_fastcert.py --print-path

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [hardware] lscpu summary:"
  if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -E "Architecture|Model name|CPU\(s\)|Thread|Core|Socket|NUMA" || true
  fi

  RES_ARG=()
  if [ "$RESUME_FLAG" -eq 1 ]; then
    RES_ARG=(--resume)
  fi

  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" preflight --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" "${RES_ARG[@]}"

  # Stage 1: Anchor checkpoints (Qwen3-8B + SigLIP)
  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "Qwen/Qwen3-8B" --modality llm --batch-size 8 --multilingual "${RES_ARG[@]}"

  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "google/siglip-so400m-patch14-384" --modality vision --batch-size 16 "${RES_ARG[@]}"

  # Stage 2: Qwen/Qwen2.5-72B (145 GB -> extract all 5 corpora -> rotate immediately)
  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "Qwen/Qwen2.5-72B" --modality llm --batch-size 4 "${RES_ARG[@]}"

  # Stage 3: Qwen/Qwen3-32B (65 GB -> extract all 9 corpora + exp3 frontier -> rotate immediately)
  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "Qwen/Qwen3-32B" --modality llm --batch-size 6 --multilingual --run-exp3-frontier "${RES_ARG[@]}"

  # Stage 4: Qwen/Qwen3-30B-A3B (61 GB -> extract all 5 corpora + exp4 MoE frontier -> rotate immediately)
  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "Qwen/Qwen3-30B-A3B" --modality llm --batch-size 8 --run-exp4-moe-frontier "${RES_ARG[@]}"

  # Stage 5: Qwen/Qwen3-14B (30 GB -> extract shards, run exp1/exp2/exp3 frontier, 2-GPU parallel exp4 LoRA+STE)
  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" stage_model \
    --repo-dir "$REPO_DIR" --ws-root "$WS_ROOT" --shard-cache "$SHARD_CACHE" --hf-home "$HF_DIR" \
    --model "Qwen/Qwen3-14B" --modality llm --batch-size 8 --keep-weights "${RES_ARG[@]}"

  FRONTIER_OUT="$REPO_DIR/experiments/v2/.cache/frontier_out"
  mkdir -p "$FRONTIER_OUT"

  if [ "$RESUME_FLAG" -eq 1 ] && (is_valid_nonempty_json_file "$FRONTIER_OUT/alignment_and_controls_frontier.json" || is_valid_nonempty_json_file "$REPO_DIR/results/v2/alignment_and_controls_frontier.json"); then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp1-frontier] --resume: reusing valid alignment_and_controls_frontier.json."
  else
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp1-frontier] running Pillar 1 frontier evaluation..."
    "$PY_BIN" -I -B experiments/v2/exp1_alignment_and_controls.py \
      --tier frontier --cache-dir "$SHARD_CACHE" \
      --output "$FRONTIER_OUT/alignment_and_controls_frontier.json"
  fi

  if [ "$RESUME_FLAG" -eq 1 ] \
    && (is_valid_nonempty_json_file "$FRONTIER_OUT/conformal_transport_and_drift_frontier.json" || is_valid_nonempty_json_file "$REPO_DIR/results/v2/conformal_transport_and_drift_frontier.json") \
    && (is_valid_nonempty_json_file "$FRONTIER_OUT/v2_bridge_fixture_frontier.json" || is_valid_nonempty_json_file "$REPO_DIR/results/v2/v2_bridge_fixture_frontier.json"); then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp2-frontier] --resume: reusing valid conformal_transport_and_drift_frontier.json and v2_bridge_fixture_frontier.json."
  else
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp2-frontier] running Pillar 2 frontier transport & 72B bridge export..."
    "$PY_BIN" -I -B experiments/v2/exp2_conformal_transport_and_drift.py \
      --tier frontier --cache-dir "$SHARD_CACHE" \
      --output "$FRONTIER_OUT/conformal_transport_and_drift_frontier.json" \
      --bridge-output "$FRONTIER_OUT/v2_bridge_fixture_frontier.json"
  fi

  if ! is_valid_nonempty_json_file "$FRONTIER_OUT/adaptive_stego_and_hybrid_bus_frontier.json" && ! is_valid_nonempty_json_file "$REPO_DIR/results/v2/adaptive_stego_and_hybrid_bus_frontier.json"; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp3-frontier] assembling Pillar 3 frontier artifact from cached prose & shards..."
    "$PY_BIN" -I -B experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
      --tier frontier --cache-dir "$SHARD_CACHE" \
      --output "$FRONTIER_OUT/adaptive_stego_and_hybrid_bus_frontier.json"
  fi

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp4-coconut] launching 2x H100 parallel Qwen3-14B full-GSM8K/BigBench PEFT LoRA+STE shards..."
  SHARD0_LOG="$WS_ROOT/exp4_shard0.log"
  SHARD1_LOG="$WS_ROOT/exp4_shard1.log"

  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
    --tier frontier --cache-dir "$SHARD_CACHE" --gpu-shard 0/2 --components coconut \
    --output "$FRONTIER_OUT/peft_lora_rollouts_and_moe_frontier.json" > "$SHARD0_LOG" 2>&1 &
  PID0=$!

  CUDA_VISIBLE_DEVICES=1 "$PY_BIN" -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
    --tier frontier --cache-dir "$SHARD_CACHE" --gpu-shard 1/2 --components coconut \
    --output "$FRONTIER_OUT/peft_lora_rollouts_and_moe_frontier.json" > "$SHARD1_LOG" 2>&1 &
  PID1=$!

  RC0=0
  RC1=0
  wait "$PID0" || RC0=$?
  wait "$PID1" || RC1=$?

  echo "=== EXP4 WORKER SHARD 0/2 LOG ==="
  sed "s/^/[shard0] /" "$SHARD0_LOG"
  echo "=== EXP4 WORKER SHARD 1/2 LOG ==="
  sed "s/^/[shard1] /" "$SHARD1_LOG"

  if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
    echo "ERR_EXP4_SHARD_FAILED: rc0=$RC0 rc1=$RC1" >&2
    return 4
  fi

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [exp4-frontier] assembling complete Pillar 4 frontier JSON..."
  "$PY_BIN" -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
    --tier frontier --cache-dir "$SHARD_CACHE" --gpu-shard 0/1 --components all \
    --output "$FRONTIER_OUT/peft_lora_rollouts_and_moe_frontier.json"

  for f_json in "$FRONTIER_OUT"/*.json; do
    if [ -f "$f_json" ]; then
      mv -f "$f_json" "$REPO_DIR/results/v2/$(basename "$f_json")"
    fi
  done

  "$PY_BIN" -I -B "$WS_ROOT/pod_helper.py" rotate_only \
    --ws-root "$WS_ROOT" --hf-home "$HF_DIR" --model "Qwen/Qwen3-14B"

  BAD_PYC="$(find "$REPO_DIR" -path "$REPO_DIR/.venv" -prune -o \( -iname "*.pyc" -o -iname "__pycache__" \) -print)"
  if [ -n "$BAD_PYC" ]; then
    echo "ERR_REMOTE_BYTECODE_POLLUTION: $BAD_PYC" >&2
    return 3
  fi

  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] === ALL FRONTIER STAGES COMPLETED SUCCESSFULLY ==="
}

( run_pipeline ) >> "$RAW_LOG" 2>&1
EC=$?
echo "$EC" > "$EXIT_FILE"
exit "$EC"
INEOF

  echo "[cloud-pod] launching detached tmux session platonic_v2_pod..."
  ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" "
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT=\"\$HOME/.cache/platonic-v2-cloud-pod\"
tmux kill-session -t platonic_v2_pod 2>/dev/null || true
tmux new-session -d -s platonic_v2_pod \"/bin/bash \$WS_ROOT/run_pod_inner.sh $RESUME\"
"
fi

if [ "$DETACH_ONLY" -eq 1 ]; then
  echo "[cloud-pod] detached tmux session platonic_v2_pod launched (--detach-only). Use --status to inspect and --resume to pull & merge upon completion."
  exit 0
fi

echo "[cloud-pod] monitoring remote tmux session platonic_v2_pod until pod_suite.exit_code is written..."
while true; do
  POLL_OUT="$(ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" '
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
if [ -f "$WS_ROOT/pod_suite.exit_code" ]; then
  echo "DONE:$(tr -d "[:space:]" < "$WS_ROOT/pod_suite.exit_code")"
elif command -v tmux >/dev/null 2>&1 && tmux has-session -t platonic_v2_pod 2>/dev/null; then
  LAST_LN="$(tail -n 1 "$WS_ROOT/cloud_pod_run.raw.log" 2>/dev/null || true)"
  echo "RUNNING:$LAST_LN"
else
  echo "CRASHED"
fi
' 2>/dev/null || echo "SSH_RETRY")"

  case "$POLL_OUT" in
    DONE:0)
      echo "[cloud-pod] remote pod suite finished with exit code 0."
      break
      ;;
    DONE:*)
      EC_VAL="${POLL_OUT#DONE:}"
      echo "ERR_REMOTE_POD_SUITE_FAILED: exit_code=$EC_VAL" >&2
      ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" 'tail -n 60 "$HOME/.cache/platonic-v2-cloud-pod/cloud_pod_run.raw.log"' | sanitize_stream_locally >&2 || true
      exit 4
      ;;
    CRASHED)
      echo "ERR_REMOTE_TMUX_EXITED_WITHOUT_CODE" >&2
      exit 4
      ;;
    RUNNING:*)
      MSG="${POLL_OUT#RUNNING:}"
      printf "%s\n" "[cloud-pod/live] $MSG" | sanitize_stream_locally
      sleep 30
      ;;
    SSH_RETRY)
      echo "[cloud-pod] no answer over SSH; trying again in 30 s, without a limit (Ctrl-C stops it; if the machine still runs, it still costs money)"
      sleep 30
      ;;
  esac
done

STAGE_DIR="$REPO_ROOT/experiments/v2/.cache/frontier_stage"
mkdir -p "$STAGE_DIR" "$REPO_ROOT/results/v2/tiers" "$REPO_ROOT/results/v2/provenance"

echo "[cloud-pod] pulling frontier JSONs, HF provenance, and raw run log..."
ssh "${SSH_OPTS[@]}" -- "$REMOTE_HOST" '
set -euo pipefail
unset SSH_CLIENT SSH_CONNECTION SSH_TTY
WS_ROOT="$HOME/.cache/platonic-v2-cloud-pod"
REPO_DIR="$WS_ROOT/repo"
mkdir -p "$WS_ROOT/export_bundle"
cp "$REPO_DIR/results/v2/alignment_and_controls_frontier.json" "$WS_ROOT/export_bundle/"
cp "$REPO_DIR/results/v2/conformal_transport_and_drift_frontier.json" "$WS_ROOT/export_bundle/"
cp "$REPO_DIR/results/v2/v2_bridge_fixture_frontier.json" "$WS_ROOT/export_bundle/"
cp "$REPO_DIR/results/v2/adaptive_stego_and_hybrid_bus_frontier.json" "$WS_ROOT/export_bundle/"
cp "$REPO_DIR/results/v2/peft_lora_rollouts_and_moe_frontier.json" "$WS_ROOT/export_bundle/"
cp "$WS_ROOT/hf_checkpoint_provenance.json" "$WS_ROOT/export_bundle/"
cp "$WS_ROOT/hardware_telemetry.json" "$WS_ROOT/export_bundle/"
cp "$WS_ROOT/cloud_pod_run.raw.log" "$WS_ROOT/export_bundle/"
cd "$WS_ROOT/export_bundle"
tar -czf - .
' | tar -xzf - -C "$STAGE_DIR"

stage_frontier_outputs_locally "$REPO_ROOT"
