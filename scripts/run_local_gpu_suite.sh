#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CLI_SSH_HOST=""
SSH_PORT="22"
STAGES_CSV="exp1,exp2"
TIER="local"
CUSTOM_CACHE_DIR=""
GPU_SHARD="0/1"
EXP4_COMPONENTS="all"
ALLOW_DIRTY="0"
ALLOW_LEGACY_CACHE="0"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_local_gpu_suite.sh [options]

Options:
  --ssh-host <user@host>   Execute on remote GPU host via SSH (or set PLATONIC_SSH_HOST).
                           Omit to run locally when local CUDA/PyTorch environment is ready.
  --ssh-port <port>        SSH port for remote execution (default: 22).
  --stages <csv>           Comma-separated stages from {exp1,exp2,exp3,exp4,all} (default: exp1,exp2).
  --tier <tier>            Tier mode for exp1..exp4: local | frontier | merge (default: local).
  --gpu-shard <i/N>        Worker shard index/count for exp4 multi-GPU runs (default: 0/1).
  --components <csv>       Component filter for exp4: all | subset of coconut,steering,moe (default: all).
  --cache-dir <path>       Activation shard cache directory (remote default: $HOME/.cache/platonic-v2-shards).
  --allow-dirty            Allow running on a dirty git working tree (for local dev checks).
  --allow-legacy-cache     Allow reusing legacy or cross-version cached shards/checkpoints with provenance tracking.
  -h, --help               Show this help message.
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
        echo "ERR_MISSING_SSH_HOST_VALUE: --ssh-host requires <user@host>" >&2
        exit 2
      fi
      CLI_SSH_HOST="$2"
      shift 2
      ;;
    --ssh-host=*)
      CLI_SSH_HOST="${1#--ssh-host=}"
      if [ -z "$CLI_SSH_HOST" ]; then
        echo "ERR_MISSING_SSH_HOST_VALUE: --ssh-host requires <user@host>" >&2
        exit 2
      fi
      shift
      ;;
    --ssh-port)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_SSH_PORT: --ssh-port requires <port>" >&2
        exit 2
      fi
      SSH_PORT="$2"
      shift 2
      ;;
    --ssh-port=*)
      SSH_PORT="${1#--ssh-port=}"
      shift
      ;;
    --stages)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_STAGES: --stages requires comma-separated stage names" >&2
        exit 2
      fi
      STAGES_CSV="$2"
      shift 2
      ;;
    --stages=*)
      STAGES_CSV="${1#--stages=}"
      shift
      ;;
    --tier)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_TIER: --tier requires local|frontier|merge" >&2
        exit 2
      fi
      TIER="$2"
      shift 2
      ;;
    --tier=*)
      TIER="${1#--tier=}"
      shift
      ;;
    --cache-dir)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_MISSING_CACHE_DIR: --cache-dir requires a directory path" >&2
        exit 2
      fi
      CUSTOM_CACHE_DIR="$2"
      shift 2
      ;;
    --cache-dir=*)
      CUSTOM_CACHE_DIR="${1#--cache-dir=}"
      shift
      ;;
    --gpu-shard)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_INVALID_GPU_SHARD: --gpu-shard requires <i/N>" >&2
        exit 2
      fi
      GPU_SHARD="$2"
      shift 2
      ;;
    --gpu-shard=*)
      GPU_SHARD="${1#--gpu-shard=}"
      shift
      ;;
    --components)
      if [ $# -lt 2 ] || [ -z "${2:-}" ]; then
        echo "ERR_INVALID_COMPONENTS: --components requires all or subset of coconut,steering,moe" >&2
        exit 2
      fi
      EXP4_COMPONENTS="$2"
      shift 2
      ;;
    --components=*)
      EXP4_COMPONENTS="${1#--components=}"
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY="1"
      shift
      ;;
    --allow-legacy-cache)
      ALLOW_LEGACY_CACHE="1"
      shift
      ;;
    *)
      echo "ERR_UNKNOWN_ARG: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! "$GPU_SHARD" =~ ^[0-9]+/[1-9][0-9]*$ ]]; then
  echo "ERR_INVALID_GPU_SHARD: $GPU_SHARD (expected i/N with 0 <= i < N)" >&2
  exit 2
fi
SHARD_IDX="${GPU_SHARD%/*}"
SHARD_TOT="${GPU_SHARD#*/}"
if [ "$SHARD_IDX" -ge "$SHARD_TOT" ]; then
  echo "ERR_INVALID_GPU_SHARD: $GPU_SHARD (require shard index < shard count)" >&2
  exit 2
fi

if [[ ! "$SSH_PORT" =~ ^[0-9]+$ ]] || [ "$SSH_PORT" -lt 1 ] || [ "$SSH_PORT" -gt 65535 ]; then
  echo "ERR_INVALID_SSH_PORT: $SSH_PORT" >&2
  exit 2
fi

if [[ ! "$TIER" =~ ^(local|frontier|merge)$ ]]; then
  echo "ERR_INVALID_TIER: $TIER (expected local, frontier, or merge)" >&2
  exit 2
fi

if [ "$STAGES_CSV" = "all" ]; then
  STAGES_CSV="exp1,exp2,exp3,exp4"
fi

IFS=',' read -r -a STAGE_ARR <<< "$STAGES_CSV"
if [ "${#STAGE_ARR[@]}" -eq 0 ]; then
  echo "ERR_EMPTY_STAGES: specify at least one stage" >&2
  exit 2
fi
for st in "${STAGE_ARR[@]}"; do
  if [[ ! "$st" =~ ^(exp1|exp2|exp3|exp4)$ ]]; then
    echo "ERR_INVALID_STAGE: $st (expected exp1, exp2, exp3, or exp4)" >&2
    exit 2
  fi
done

REMOTE_HOST="${CLI_SSH_HOST:-${PLATONIC_SSH_HOST:-}}"
if [ -n "$REMOTE_HOST" ] && [[ ! "$REMOTE_HOST" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@-]*$ ]]; then
  echo "ERR_INVALID_SSH_HOST: $REMOTE_HOST" >&2
  exit 2
fi

# No `~`: it would not be expanded here, and a directory of that name would be made.
if [ -n "$CUSTOM_CACHE_DIR" ] && [[ ! "$CUSTOM_CACHE_DIR" =~ ^[A-Za-z0-9_./+-]+$ ]]; then
  echo "ERR_INVALID_CACHE_DIR: $CUSTOM_CACHE_DIR" >&2
  exit 2
fi

if [[ ! "$EXP4_COMPONENTS" =~ ^[A-Za-z_,]+$ ]]; then
  echo "ERR_INVALID_COMPONENTS: $EXP4_COMPONENTS" >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

if [ -e "$REPO_ROOT/.git" ] && [ "$ALLOW_DIRTY" -eq 0 ]; then
  DIRTY_LINES="$(GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$REPO_ROOT" status --porcelain)"
  if [ -n "$DIRTY_LINES" ]; then
    echo "ERR_DIRTY_GIT_TREE: refusing GPU suite execution from a dirty git working tree; commit or stash changes or pass --allow-dirty" >&2
    exit 1
  fi
fi

EXTRA_EXP_ARGS=()
if [ "$ALLOW_DIRTY" -eq 1 ]; then
  EXTRA_EXP_ARGS+=(--allow-dirty)
fi
if [ "$ALLOW_LEGACY_CACHE" -eq 1 ]; then
  EXTRA_EXP_ARGS+=(--allow-legacy-cache)
fi

run_stage_locally() {
  local stage="$1"
  local cdir="$2"
  local sdir="$3"
  local tier_sfx=""
  if [ "$TIER" = "local" ]; then
    tier_sfx="_local"
  elif [ "$TIER" = "frontier" ]; then
    tier_sfx="_frontier"
  fi
  case "$stage" in
    exp1)
      if [ "$TIER" = "merge" ]; then
        uv run --group experiments python -I -B experiments/v2/exp1_alignment_and_controls.py \
          --tier merge --output "$sdir/alignment_and_controls.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      else
        uv run --group experiments --group gpu python -I -B experiments/v2/exp1_alignment_and_controls.py \
          --tier "$TIER" --cache-dir "$cdir" --output "$sdir/alignment_and_controls${tier_sfx}.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      fi
      ;;
    exp2)
      if [ "$TIER" = "merge" ]; then
        uv run --group experiments python -I -B experiments/v2/exp2_conformal_transport_and_drift.py \
          --tier merge --output "$sdir/conformal_transport_and_drift.json" \
          --bridge-output "$sdir/v2_bridge_fixture.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      else
        uv run --group experiments --group gpu python -I -B experiments/v2/exp2_conformal_transport_and_drift.py \
          --tier "$TIER" --cache-dir "$cdir" \
          --output "$sdir/conformal_transport_and_drift${tier_sfx}.json" \
          --bridge-output "$sdir/v2_bridge_fixture${tier_sfx}.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      fi
      ;;
    exp3)
      if [ "$TIER" = "merge" ]; then
        uv run --group experiments python -I -B experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
          --tier merge --output "$sdir/adaptive_stego_and_hybrid_bus.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      else
        uv run --group experiments --group gpu python -I -B experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
          --tier "$TIER" --cache-dir "$cdir" --output "$sdir/adaptive_stego_and_hybrid_bus${tier_sfx}.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      fi
      ;;
    exp4)
      if [ "$TIER" = "merge" ]; then
        uv run --group experiments python -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
          --tier merge --output "$sdir/peft_lora_rollouts_and_moe.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      else
        uv run --group experiments --group gpu python -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
          --tier "$TIER" --cache-dir "$cdir" --gpu-shard "$GPU_SHARD" --components "$EXP4_COMPONENTS" \
          --output "$sdir/peft_lora_rollouts_and_moe${tier_sfx}.json" ${EXTRA_EXP_ARGS[@]+"${EXTRA_EXP_ARGS[@]}"}
      fi
      ;;
  esac
}

if [ -z "$REMOTE_HOST" ]; then
  LOCAL_CACHE="${CUSTOM_CACHE_DIR:-$REPO_ROOT/experiments/v2/.cache}"
  STAGE_OUT="$REPO_ROOT/experiments/v2/.cache/staged_v2"
  rm -rf "$STAGE_OUT"
  mkdir -p "$LOCAL_CACHE" "$STAGE_OUT" "$REPO_ROOT/results/v2" "$REPO_ROOT/results/v2/tiers"
  if [ "$TIER" != "merge" ]; then
    uv run --group experiments --group gpu python -I -B scripts/build_fastcert.py
  fi
  for st in "${STAGE_ARR[@]}"; do
    run_stage_locally "$st" "$LOCAL_CACHE" "$STAGE_OUT"
  done
  if [ "$TIER" = "merge" ]; then
    DEST_DIR="$REPO_ROOT/results/v2"
  else
    DEST_DIR="$REPO_ROOT/results/v2/tiers"
  fi
  for out_json in "$STAGE_OUT"/*.json; do
    if [ -f "$out_json" ]; then
      mv -f "$out_json" "$DEST_DIR/$(basename "$out_json")"
    fi
  done
  rm -rf "$STAGE_OUT"
  exit 0
fi

echo "[gpu-suite] syncing repository to remote GPU workspace on $REMOTE_HOST (port $SSH_PORT)..."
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
  . | ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$SSH_PORT" -- "$REMOTE_HOST" \
  'STAGES_CSV="'"$STAGES_CSV"'" TIER="'"$TIER"'" CUSTOM_CACHE="'"$CUSTOM_CACHE_DIR"'" GPU_SHARD="'"$GPU_SHARD"'" EXP4_COMPONENTS="'"$EXP4_COMPONENTS"'" ALLOW_DIRTY="'"$ALLOW_DIRTY"'" ALLOW_LEGACY_CACHE="'"$ALLOW_LEGACY_CACHE"'"
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$HOME/.elan/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export UV_COMPILE_BYTECODE=0
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

WS_ROOT="$HOME/.cache/platonic-v2-workspace"
REPO_DIR="$WS_ROOT/repo"
TIERS_OUT="$WS_ROOT/tiers_out"
SHARD_CACHE="${CUSTOM_CACHE:-$HOME/.cache/platonic-v2-shards}"
mkdir -p "$REPO_DIR" "$SHARD_CACHE"

# Preserve persistent .venv across runs if uv is used
if [ -d "$REPO_DIR/.venv" ]; then
  mv "$REPO_DIR/.venv" "$WS_ROOT/.venv.keep"
fi
rm -rf "$REPO_DIR"
mkdir -p "$REPO_DIR"
if [ -d "$WS_ROOT/.venv.keep" ]; then
  mv "$WS_ROOT/.venv.keep" "$REPO_DIR/.venv"
fi

cd "$REPO_DIR"
tar -xzf -
find . -name "._*" -delete
mkdir -p results/v2

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi

if command -v uv >/dev/null 2>&1; then
  if ! uv sync --frozen --group dev --group experiments --group gpu; then
    echo "[remote-gpu] the locked packages did not install; resolving other versions" >&2
    uv sync --group dev --group experiments --group gpu
  fi
  PY_BIN="$REPO_DIR/.venv/bin/python"
else
  VENV_DIR="$HOME/.cache/platonic-gpu-venv"
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    python3 -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/python" -I -B -c "import pytest, numpy, scipy, sklearn, torch, transformers, peft, datasets, accelerate, PIL, safetensors, pyarrow, sentencepiece, google.protobuf" 2>/dev/null || \
    "$VENV_DIR/bin/pip" install --no-compile --quiet \
      "pytest>=8" "numpy>=2.0" "scipy>=1.13" "scikit-learn>=1.5" \
      "torch>=2.4" "transformers>=4.46" "peft>=0.13" "datasets>=3.0" \
      "accelerate>=1.0" "pillow>=10.0" "safetensors>=0.4" "pyarrow>=17.0" \
      "sentencepiece" "protobuf"
  PY_BIN="$VENV_DIR/bin/python"
fi

if [ "$TIER" != "merge" ]; then
  "$PY_BIN" -I -B scripts/build_fastcert.py
fi

STAGE_OUT="$REPO_DIR/experiments/v2/.cache/staged_v2"
rm -rf "$STAGE_OUT"
mkdir -p "$STAGE_OUT"
TIER_SFX=""
if [ "$TIER" = "local" ]; then
  TIER_SFX="_local"
elif [ "$TIER" = "frontier" ]; then
  TIER_SFX="_frontier"
fi

R_EXTRA_ARGS=()
if [ "$ALLOW_DIRTY" -eq 1 ]; then
  R_EXTRA_ARGS+=(--allow-dirty)
fi
if [ "$ALLOW_LEGACY_CACHE" -eq 1 ]; then
  R_EXTRA_ARGS+=(--allow-legacy-cache)
fi

IFS="," read -r -a R_STAGES <<< "$STAGES_CSV"
for st in "${R_STAGES[@]}"; do
  echo "[remote-gpu] starting stage=$st tier=$TIER shard=$GPU_SHARD cache=$SHARD_CACHE"
  case "$st" in
    exp1)
      if [ "$TIER" = "merge" ]; then
        "$PY_BIN" -I -B experiments/v2/exp1_alignment_and_controls.py \
          --tier merge --output "$STAGE_OUT/alignment_and_controls.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      else
        "$PY_BIN" -I -B experiments/v2/exp1_alignment_and_controls.py \
          --tier "$TIER" --cache-dir "$SHARD_CACHE" \
          --output "$STAGE_OUT/alignment_and_controls${TIER_SFX}.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      fi
      ;;
    exp2)
      if [ "$TIER" = "merge" ]; then
        "$PY_BIN" -I -B experiments/v2/exp2_conformal_transport_and_drift.py \
          --tier merge --output "$STAGE_OUT/conformal_transport_and_drift.json" \
          --bridge-output "$STAGE_OUT/v2_bridge_fixture.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      else
        "$PY_BIN" -I -B experiments/v2/exp2_conformal_transport_and_drift.py \
          --tier "$TIER" --cache-dir "$SHARD_CACHE" \
          --output "$STAGE_OUT/conformal_transport_and_drift${TIER_SFX}.json" \
          --bridge-output "$STAGE_OUT/v2_bridge_fixture${TIER_SFX}.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      fi
      ;;
    exp3)
      if [ "$TIER" = "merge" ]; then
        "$PY_BIN" -I -B experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
          --tier merge --output "$STAGE_OUT/adaptive_stego_and_hybrid_bus.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      else
        "$PY_BIN" -I -B experiments/v2/exp3_adaptive_stego_and_hybrid_bus.py \
          --tier "$TIER" --cache-dir "$SHARD_CACHE" \
          --output "$STAGE_OUT/adaptive_stego_and_hybrid_bus${TIER_SFX}.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      fi
      ;;
    exp4)
      if [ "$TIER" = "merge" ]; then
        "$PY_BIN" -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
          --tier merge --output "$STAGE_OUT/peft_lora_rollouts_and_moe.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      else
        "$PY_BIN" -I -B experiments/v2/exp4_peft_lora_rollouts_and_moe.py \
          --tier "$TIER" --cache-dir "$SHARD_CACHE" --gpu-shard "$GPU_SHARD" --components "$EXP4_COMPONENTS" \
          --output "$STAGE_OUT/peft_lora_rollouts_and_moe${TIER_SFX}.json" ${R_EXTRA_ARGS[@]+"${R_EXTRA_ARGS[@]}"}
      fi
      ;;
  esac
done

if [ "$TIER" = "merge" ]; then
  for out_json in "$STAGE_OUT"/*.json; do
    if [ -f "$out_json" ]; then
      mv -f "$out_json" "$REPO_DIR/results/v2/$(basename "$out_json")"
    fi
  done
  rm -rf "$STAGE_OUT"
else
  rm -rf "$TIERS_OUT"
  mkdir -p "$TIERS_OUT"
  for out_json in "$STAGE_OUT"/*.json; do
    if [ -f "$out_json" ]; then
      mv -f "$out_json" "$TIERS_OUT/$(basename "$out_json")"
    fi
  done
  rm -rf "$STAGE_OUT"
  if [ -e "$REPO_DIR/.git" ] && [ "$ALLOW_DIRTY" -eq 0 ]; then
    REM_DIRTY="$(GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$REPO_DIR" status --porcelain)"
    if [ -n "$REM_DIRTY" ]; then
      echo "ERR_REMOTE_DIRTY_GIT_TREE: $REM_DIRTY" >&2
      exit 4
    fi
  fi
fi

BAD_PYC="$(find . -path './.venv' -prune -o \( -name '*.pyc' -o -name '__pycache__' \) -print)"
if [ -n "$BAD_PYC" ]; then
  echo "ERR_REMOTE_BYTECODE_POLLUTION: $BAD_PYC" >&2
  exit 3
fi
'

if [ "$TIER" = "merge" ]; then
  echo "[gpu-suite] pulling results/v2 merged artifacts from $REMOTE_HOST..."
  mkdir -p "$REPO_ROOT/results/v2"
  ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$SSH_PORT" -- "$REMOTE_HOST" \
    'set -euo pipefail
cd "$HOME/.cache/platonic-v2-workspace/repo"
tar -czf - results/v2' | tar -xzf - -C "$REPO_ROOT"
else
  echo "[gpu-suite] pulling tier=$TIER artifacts into results/v2/tiers/ from $REMOTE_HOST..."
  mkdir -p "$REPO_ROOT/results/v2/tiers"
  ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$SSH_PORT" -- "$REMOTE_HOST" \
    'set -euo pipefail
cd "$HOME/.cache/platonic-v2-workspace/tiers_out"
tar -czf - .' | tar -xzf - -C "$REPO_ROOT/results/v2/tiers"
fi

echo "[gpu-suite] completed stages=$STAGES_CSV (tier=$TIER)."
