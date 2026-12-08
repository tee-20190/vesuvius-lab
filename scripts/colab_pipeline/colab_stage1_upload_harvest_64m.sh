#!/usr/bin/env bash
# Parameterized 64 MiB parallel SHA-256 verified Colab upload & harvest helper (MAIN-039).
#
# Uses MSYS_NO_PATHCONV=1 (safe under Git Bash on Windows) and calls /home/tee-/.local/bin/colab
# (directly in WSL/Linux or via `wsl.exe -d "$WSL_DISTRO"` on Windows). All paths are
# parameterized via CLI flags or environment variables (no hardcoded user or temp paths).
#
# Usage:
#   colab_stage1_upload_harvest_64m.sh upload \
#       --local-tar <path> --local-parts-dir <dir> \
#       --remote-parts-dir <vm-dir> --remote-tar <vm-tar> \
#       [--chunk-mb 64] [--workers 6] [--retries 3]
#
#   colab_stage1_upload_harvest_64m.sh harvest \
#       --remote-tar <vm-tar> --remote-parts-dir <vm-dir> \
#       --local-parts-dir <dir> --local-tar <path> \
#       [--done-sentinel <vm-sentinel>] [--remote-splitter <vm-py>] \
#       [--chunk-mb 64] [--workers 6] [--retries 3]

set -euo pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB_BIN="${COLAB_BIN:-/home/tee-/.local/bin/colab}"
WSL_DISTRO="${WSL_DISTRO:-Ubuntu-22.04}"
USE_WSL="${USE_WSL:-auto}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

CHUNK_MB=64
WORKERS=6
RETRIES=3
LOCAL_TAR=""
LOCAL_PARTS_DIR=""
REMOTE_PARTS_DIR=""
REMOTE_TAR=""
DONE_SENTINEL=""
REMOTE_SPLITTER="/content/repo/scripts/colab_pipeline/vm_split_results_64m.py"

usage() {
  sed -n '2,18p' "$0"
  exit "${1:-0}"
}

is_windows_msys() {
  case "$(uname -s 2>/dev/null || echo unknown)" in
    MINGW*|MSYS*|CYGWIN*) return 0 ;;
    *) return 1 ;;
  esac
}

use_wsl_bridge() {
  if [[ "$USE_WSL" == "1" ]]; then
    return 0
  elif [[ "$USE_WSL" == "0" ]]; then
    return 1
  fi
  is_windows_msys
}

to_colab_host_path() {
  local p="$1"
  if use_wsl_bridge; then
    if command -v wslpath >/dev/null 2>&1; then
      wslpath -a "$p"
    else
      wsl.exe -d "$WSL_DISTRO" -- wslpath -a "$(cygpath -w "$p" 2>/dev/null || echo "$p")"
    fi
  else
    printf '%s\n' "$p"
  fi
}

run_colab() {
  if use_wsl_bridge; then
    wsl.exe -d "$WSL_DISTRO" -- "$COLAB_BIN" "$@"
  else
    "$COLAB_BIN" "$@"
  fi
}

run_with_retries() {
  local attempt=1
  while true; do
    if "$@"; then
      return 0
    fi
    if [[ "$attempt" -ge "$RETRIES" ]]; then
      echo "[error] command failed after ${attempt} attempts: $*" >&2
      return 1
    fi
    sleep $((attempt * 2))
    attempt=$((attempt + 1))
  done
}

upload_one_part() {
  local part_name="$1"
  local local_file="${LOCAL_PARTS_DIR}/${part_name}"
  local host_path
  host_path="$(to_colab_host_path "$local_file")"
  run_with_retries run_colab files upload "$host_path" "${REMOTE_PARTS_DIR}/${part_name}"
}

download_one_part() {
  local part_name="$1"
  local local_file="${LOCAL_PARTS_DIR}/${part_name}"
  local host_path
  host_path="$(to_colab_host_path "$local_file")"
  run_with_retries run_colab files download "${REMOTE_PARTS_DIR}/${part_name}" "$host_path"
}

cmd_upload() {
  [[ -n "$LOCAL_PARTS_DIR" && -n "$REMOTE_PARTS_DIR" && -n "$REMOTE_TAR" ]] || {
    echo "[error] upload requires --local-parts-dir, --remote-parts-dir, and --remote-tar" >&2
    exit 2
  }
  local manifest="${LOCAL_PARTS_DIR}/parts_manifest.json"
  if [[ ! -f "$manifest" ]]; then
    [[ -n "$LOCAL_TAR" ]] || {
      echo "[error] ${manifest} not found and --local-tar not provided" >&2
      exit 2
    }
    "$PYTHON_BIN" "${SCRIPT_DIR}/colab_bank_transfer.py" split \
      "$LOCAL_TAR" "$LOCAL_PARTS_DIR" --chunk-mb "$CHUNK_MB"
  fi

  run_colab exec -- "mkdir -p '${REMOTE_PARTS_DIR}'"
  local host_manifest
  host_manifest="$(to_colab_host_path "$manifest")"
  run_with_retries run_colab files upload "$host_manifest" "${REMOTE_PARTS_DIR}/parts_manifest.json"

  mapfile -t parts < <("$PYTHON_BIN" -c '
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
for p in m["parts"]:
    print(p["name"])
' "$manifest")

  local active=0
  local pids=()
  for name in "${parts[@]}"; do
    upload_one_part "$name" &
    pids+=("$!")
    active=$((active + 1))
    if [[ "$active" -ge "$WORKERS" ]]; then
      wait -n
      active=$((active - 1))
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done

  # Verify every part SHA-256 on the VM and reassemble atomically to REMOTE_TAR.
  local verify_py='import hashlib, json, sys; from pathlib import Path
pdir, dst = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((pdir / "parts_manifest.json").read_text(encoding="utf-8"))
tmp = dst.with_suffix(dst.suffix + ".part")
full_h = hashlib.sha256()
total = 0
with tmp.open("wb") as out_fh:
    for p in manifest["parts"]:
        lp = pdir / p["name"]
        part_h = hashlib.sha256()
        n = 0
        with lp.open("rb") as fh:
            for blk in iter(lambda: fh.read(4 << 20), b""):
                out_fh.write(blk)
                part_h.update(blk)
                full_h.update(blk)
                n += len(blk)
        if n != int(p["bytes"]) or part_h.hexdigest().lower() != str(p["sha256"]).lower():
            raise SystemExit(f"Part verification failed for {lp.name}")
        total += n
if total != int(manifest["tar_bytes"]) or full_h.hexdigest().lower() != str(manifest["tar_sha256"]).lower():
    raise SystemExit("Full tar SHA-256 verification failed on VM")
tmp.replace(dst)
print(json.dumps({"remote_tar": str(dst), "tar_bytes": total, "tar_sha256": full_h.hexdigest(), "verified": True}))'
  run_colab exec -- python3 -c "$verify_py" "$REMOTE_PARTS_DIR" "$REMOTE_TAR"
}

cmd_harvest() {
  [[ -n "$REMOTE_TAR" && -n "$REMOTE_PARTS_DIR" && -n "$LOCAL_PARTS_DIR" && -n "$LOCAL_TAR" ]] || {
    echo "[error] harvest requires --remote-tar, --remote-parts-dir, --local-parts-dir, and --local-tar" >&2
    exit 2
  }
  mkdir -p "$LOCAL_PARTS_DIR"

  local split_cmd="python3 '${REMOTE_SPLITTER}' --tar '${REMOTE_TAR}' --out-dir '${REMOTE_PARTS_DIR}' --chunk-mb '${CHUNK_MB}'"
  if [[ -n "$DONE_SENTINEL" ]]; then
    split_cmd="${split_cmd} --done-sentinel '${DONE_SENTINEL}'"
  fi
  run_colab exec -- "$split_cmd"

  local local_manifest="${LOCAL_PARTS_DIR}/manifest.json"
  local host_manifest
  host_manifest="$(to_colab_host_path "$local_manifest")"
  run_with_retries run_colab files download "${REMOTE_PARTS_DIR}/manifest.json" "$host_manifest"

  mapfile -t parts < <("$PYTHON_BIN" -c '
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
for p in m["parts"]:
    print(p["name"])
' "$local_manifest")

  local active=0
  local pids=()
  for name in "${parts[@]}"; do
    download_one_part "$name" &
    pids+=("$!")
    active=$((active + 1))
    if [[ "$active" -ge "$WORKERS" ]]; then
      wait -n
      active=$((active - 1))
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done

  "$PYTHON_BIN" "${SCRIPT_DIR}/colab_bank_transfer.py" reassemble \
    "$LOCAL_PARTS_DIR" "$LOCAL_TAR" --manifest "$local_manifest"
}

[[ $# -ge 1 ]] || usage 2
SUBCMD="$1"
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-tar) LOCAL_TAR="$2"; shift 2 ;;
    --local-parts-dir) LOCAL_PARTS_DIR="$2"; shift 2 ;;
    --remote-parts-dir) REMOTE_PARTS_DIR="$2"; shift 2 ;;
    --remote-tar) REMOTE_TAR="$2"; shift 2 ;;
    --done-sentinel) DONE_SENTINEL="$2"; shift 2 ;;
    --remote-splitter) REMOTE_SPLITTER="$2"; shift 2 ;;
    --chunk-mb) CHUNK_MB="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --retries) RETRIES="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "[error] unknown argument: $1" >&2; usage 2 ;;
  esac
done

case "$SUBCMD" in
  upload) cmd_upload ;;
  harvest) cmd_harvest ;;
  -h|--help) usage 0 ;;
  *) echo "[error] unknown subcommand: ${SUBCMD}" >&2; usage 2 ;;
esac
