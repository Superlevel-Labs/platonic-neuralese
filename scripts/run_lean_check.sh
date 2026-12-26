#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="default"
CLI_SSH_HOST=""
TARGETS_STR=""

usage() {
  cat <<'EOF'
Usage: bash scripts/run_lean_check.sh [--ssh-host <user@host>] [--identifiability] [TargetModule ...]

Runs Lean 4.34.1 kernel verification (`lake build --wfail`, `tools/AxiomReport.lean`, and `leanchecker`).
- Runs locally when `lake` is found on PATH (unless `--ssh-host` is explicitly passed).
- Otherwise streams a clean repository archive over SSH when `--ssh-host <user@host>` or
  `PLATONIC_SSH_HOST` is provided (with optional `PLATONIC_REMOTE_LEAN_BIN` override).
- With `--identifiability`, builds, audits and replays four modules only: `Types`, `LinAlg`,
  `SoftmaxIdentifiability` and `CausalGeometry`. With module names as arguments, builds and
  replays those modules and runs no axiom report.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --identifiability)
      MODE="identifiability"
      shift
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
    *)
      if [[ ! "$1" =~ ^[A-Za-z0-9_./+-]+$ ]]; then
        echo "ERR_INVALID_ARG: $1" >&2
        exit 2
      fi
      TARGETS_STR="$TARGETS_STR $1"
      shift
      ;;
  esac
done

# The kernel replay is part of this gate. A missing `leanchecker` is an error, not a skip.
require_leanchecker() {
  if ! command -v leanchecker >/dev/null 2>&1; then
    echo "ERR_LEANCHECKER_NOT_FOUND: 'lake' is on PATH but 'leanchecker' is not, so the kernel replay cannot run. Install Lean 4.34.1 with elan (it provides lake, lean and leanchecker together)." >&2
    exit 2
  fi
}

# Kernel replay of every module, one certificate module per process.
# `leanchecker` with no module argument, or with the root name `Platonic` (a prefix of every
# module name), replays all modules at once in one process, and the three certificate modules
# then need their memory at the same time. Named one by one, each is a process of its own.
# The root module `Platonic` holds only imports, so it has nothing to replay.
replay_all_modules() {
  local light_mods cert_file cert_mod
  light_mods="$(find Platonic -name "*.lean" ! -path "Platonic/Certificates/*" | LC_ALL=C sort | sed -e "s/\.lean\$//" -e "s|/|.|g" | tr "\n" " ")"
  if [ -z "$(printf "%s" "$light_mods" | tr -d " ")" ]; then
    echo "ERR_NO_LIBRARY_MODULES: no Platonic/*.lean found outside Platonic/Certificates" >&2
    exit 2
  fi
  # shellcheck disable=SC2086
  lake env leanchecker --verbose $light_mods
  for cert_file in Platonic/Certificates/*.lean; do
    [ -f "$cert_file" ] || continue
    cert_mod="$(printf "%s" "${cert_file%.lean}" | tr "/" ".")"
    lake env leanchecker --verbose "$cert_mod"
  done
}

run_local_checks() {
  require_leanchecker
  if [ "$MODE" = "identifiability" ]; then
    lake build --wfail Platonic.Types Platonic.LinAlg Platonic.SoftmaxIdentifiability Platonic.CausalGeometry
    TMP_LEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/platonic-identifiability.XXXXXX")"
    trap 'rm -rf "$TMP_LEAN_DIR"' EXIT
    local tmp_lean="$TMP_LEAN_DIR/CheckIdentifiabilityAxioms.lean"
    cat > "$tmp_lean" <<'EOF'
import Lean
import Platonic.Types
import Platonic.LinAlg
import Platonic.SoftmaxIdentifiability
import Platonic.CausalGeometry

open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let targetMods : List Name := [
    `Platonic.Types,
    `Platonic.LinAlg,
    `Platonic.SoftmaxIdentifiability,
    `Platonic.CausalGeometry
  ]
  let allowed : List Name := [``propext, ``Quot.sound]
  let mut checked := 0
  let mut bad : Array String := #[]
  for (n, ci) in env.constants.toList do
    let some idx := env.getModuleIdxFor? n | continue
    let m := env.header.moduleNames[idx.toNat]!
    unless targetMods.contains m do continue
    checked := checked + 1
    if ci.isUnsafe then
      bad := bad.push s!"unsafe {n}"
    if let .opaqueInfo _ := ci then
      bad := bad.push s!"opaque {n}"
    if let .axiomInfo _ := ci then
      bad := bad.push s!"axiom {n}"
    let axs ← collectAxioms n
    for a in axs do
      unless allowed.contains a do
        bad := bad.push s!"{n} uses disallowed axiom {a}"
  for req in [
    `Platonic.SoftmaxIdentifiability.centered_logit_shift_affine_factorization,
    `Platonic.SoftmaxIdentifiability.uncentered_logit_shift_breaks_naive_identifiability,
    `Platonic.CausalGeometry.causal_orthogonal_steering_noninterference,
    `Platonic.CausalGeometry.euclidean_orthogonal_steers_correlated_concept
  ] do
    unless env.find? req matches some (.thmInfo _) do
      bad := bad.push s!"missing required headline theorem {req}"
  unless bad.isEmpty do
    throwError m!"IDENTIFIABILITY AXIOM AUDIT FAILED:\n{String.intercalate "\n" bad.toList}"
  logInfo m!"IDENTIFIABILITY_AXIOM_OK checked={checked} classical_choice=0"
EOF
    lake env lean -DwarningAsError=true "$tmp_lean"
    lake env leanchecker --verbose Platonic.Types Platonic.LinAlg Platonic.SoftmaxIdentifiability Platonic.CausalGeometry
  elif [ -n "$TARGETS_STR" ]; then
    # shellcheck disable=SC2086
    lake build --wfail $TARGETS_STR
    # shellcheck disable=SC2086
    lake env leanchecker --verbose $TARGETS_STR
  else
    # One certificate module at a time: built together they need their memory at the same time.
    for cert_file in Platonic/Certificates/*.lean; do
      [ -f "$cert_file" ] || continue
      cert_mod="$(printf '%s' "${cert_file%.lean}" | tr '/' '.')"
      lake build --wfail "$cert_mod"
    done
    lake build --wfail
    lake env lean -DwarningAsError=true tools/AxiomReport.lean
    replay_all_modules
  fi
}

if [ -z "$CLI_SSH_HOST" ] && command -v lake >/dev/null 2>&1; then
  run_local_checks
  exit 0
fi

REMOTE_HOST="${CLI_SSH_HOST:-${PLATONIC_SSH_HOST:-}}"
if [ -z "$REMOTE_HOST" ]; then
  echo "ERR_NO_LEAN_TOOLCHAIN: 'lake' not found on PATH and neither --ssh-host <user@host> nor PLATONIC_SSH_HOST was provided." >&2
  exit 2
fi

if [[ ! "$REMOTE_HOST" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]]; then
  echo "ERR_INVALID_SSH_HOST: $REMOTE_HOST" >&2
  exit 2
fi

REMOTE_LEAN_BIN_HINT="${PLATONIC_REMOTE_LEAN_BIN:-}"
if [ -n "$REMOTE_LEAN_BIN_HINT" ] && [[ ! "$REMOTE_LEAN_BIN_HINT" =~ ^[A-Za-z0-9_./+-]+$ ]]; then
  echo "ERR_INVALID_REMOTE_LEAN_BIN: $REMOTE_LEAN_BIN_HINT" >&2
  exit 2
fi

COPYFILE_DISABLE=1 tar --no-xattrs -czf - \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='.lake' \
  --exclude='.superpowers' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='experiments/v2/.cache' \
  --exclude='paper/build' \
  --exclude='runtime/platonic_fastcert_rs/target' \
  --exclude='runtime/build' \
  --exclude='results/*.json' \
  --exclude='._*' \
  . | ssh -o BatchMode=yes -o ConnectTimeout=15 -- "$REMOTE_HOST" \
  'MODE="'"$MODE"'" TARGETS_STR="'"$TARGETS_STR"'" REMOTE_LEAN_HINT="'"$REMOTE_LEAN_BIN_HINT"'"
set -euo pipefail
EXTRA_LEAN_PATH=""
if [ -n "${PLATONIC_REMOTE_LEAN_BIN:-}" ] && [ -d "${PLATONIC_REMOTE_LEAN_BIN}" ]; then
  EXTRA_LEAN_PATH="${PLATONIC_REMOTE_LEAN_BIN}:"
elif [ -n "$REMOTE_LEAN_HINT" ] && [ -d "$REMOTE_LEAN_HINT" ]; then
  EXTRA_LEAN_PATH="${REMOTE_LEAN_HINT}:"
fi
export PATH="${EXTRA_LEAN_PATH}$HOME/.elan/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
if ! command -v lake >/dev/null 2>&1; then
  DISCOVERED_BIN="$(find "$HOME" -maxdepth 6 -path "*/lean-4.34.1*/bin" -type d 2>/dev/null | head -n 1 || true)"
  if [ -z "$DISCOVERED_BIN" ]; then
    DISCOVERED_DIR="$(find "$HOME" -maxdepth 5 -path "*/lean-4.34.1*" -type d 2>/dev/null | head -n 1 || true)"
    if [ -n "$DISCOVERED_DIR" ] && [ -d "$DISCOVERED_DIR/bin" ]; then
      DISCOVERED_BIN="$DISCOVERED_DIR/bin"
    fi
  fi
  if [ -n "$DISCOVERED_BIN" ]; then
    export PATH="$DISCOVERED_BIN:$PATH"
  fi
fi
if ! command -v lake >/dev/null 2>&1; then
  echo "ERR_REMOTE_LAKE_NOT_FOUND: could not locate lake in PLATONIC_REMOTE_LEAN_BIN, ~/.elan/bin, or ~/.../lean-4.34.1*/bin" >&2
  exit 2
fi
if ! command -v leanchecker >/dev/null 2>&1; then
  echo "ERR_REMOTE_LEANCHECKER_NOT_FOUND: lake was found on the remote host but leanchecker was not, so the kernel replay cannot run" >&2
  exit 2
fi
TMPDIR="$(mktemp -d /tmp/platonic-build.XXXXXX)"
trap '\''rm -rf "$TMPDIR"'\'' EXIT
cd "$TMPDIR"
tar -xzf -
find . -name "._*" -delete
if [ "$MODE" = "identifiability" ]; then
  lake build --wfail Platonic.Types Platonic.LinAlg Platonic.SoftmaxIdentifiability Platonic.CausalGeometry
  cat > CheckIdentifiabilityAxioms.lean <<'\''EOF'\''
import Lean
import Platonic.Types
import Platonic.LinAlg
import Platonic.SoftmaxIdentifiability
import Platonic.CausalGeometry

open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let targetMods : List Name := [
    `Platonic.Types,
    `Platonic.LinAlg,
    `Platonic.SoftmaxIdentifiability,
    `Platonic.CausalGeometry
  ]
  let allowed : List Name := [``propext, ``Quot.sound]
  let mut checked := 0
  let mut bad : Array String := #[]
  for (n, ci) in env.constants.toList do
    let some idx := env.getModuleIdxFor? n | continue
    let m := env.header.moduleNames[idx.toNat]!
    unless targetMods.contains m do continue
    checked := checked + 1
    if ci.isUnsafe then
      bad := bad.push s!"unsafe {n}"
    if let .opaqueInfo _ := ci then
      bad := bad.push s!"opaque {n}"
    if let .axiomInfo _ := ci then
      bad := bad.push s!"axiom {n}"
    let axs ← collectAxioms n
    for a in axs do
      unless allowed.contains a do
        bad := bad.push s!"{n} uses disallowed axiom {a}"
  for req in [
    `Platonic.SoftmaxIdentifiability.centered_logit_shift_affine_factorization,
    `Platonic.SoftmaxIdentifiability.uncentered_logit_shift_breaks_naive_identifiability,
    `Platonic.CausalGeometry.causal_orthogonal_steering_noninterference,
    `Platonic.CausalGeometry.euclidean_orthogonal_steers_correlated_concept
  ] do
    unless env.find? req matches some (.thmInfo _) do
      bad := bad.push s!"missing required headline theorem {req}"
  unless bad.isEmpty do
    throwError m!"IDENTIFIABILITY AXIOM AUDIT FAILED:\n{String.intercalate "\n" bad.toList}"
  logInfo m!"IDENTIFIABILITY_AXIOM_OK checked={checked} classical_choice=0"
EOF
  lake env lean -DwarningAsError=true CheckIdentifiabilityAxioms.lean
  lake env leanchecker --verbose Platonic.Types Platonic.LinAlg Platonic.SoftmaxIdentifiability Platonic.CausalGeometry
elif [ -n "$TARGETS_STR" ]; then
  lake build --wfail $TARGETS_STR
  lake env leanchecker --verbose $TARGETS_STR
else
  for cert_file in Platonic/Certificates/*.lean; do
    [ -f "$cert_file" ] || continue
    cert_mod="$(printf '\''%s'\'' "${cert_file%.lean}" | tr '\''/'\'' '\''.'\'')"
    lake build --wfail "$cert_mod"
  done
  lake build --wfail
  lake env lean -DwarningAsError=true tools/AxiomReport.lean
  LIGHT_MODS="$(find Platonic -name "*.lean" ! -path "Platonic/Certificates/*" | LC_ALL=C sort | sed -e "s/\.lean\$//" -e "s|/|.|g" | tr "\n" " ")"
  if [ -z "$(printf "%s" "$LIGHT_MODS" | tr -d " ")" ]; then
    echo "ERR_NO_LIBRARY_MODULES: no Platonic/*.lean found outside Platonic/Certificates" >&2
    exit 2
  fi
  lake env leanchecker --verbose $LIGHT_MODS
  for cert_file in Platonic/Certificates/*.lean; do
    [ -f "$cert_file" ] || continue
    cert_mod="$(printf "%s" "${cert_file%.lean}" | tr "/" ".")"
    lake env leanchecker --verbose "$cert_mod"
  done
fi'
