#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET="${1:-all}"
PYTHON="${PYTHON:-python}"
GPU_ID="${GPU_ID:-0}"
DRY_RUN="${DRY_RUN:-1}"

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" == "0" ]]; then
    "$@"
  fi
}

run_pair() {
  local pair="$1"
  local cl_weight="$2"
  cp "props/release/pretrain_${pair}.yaml" props/pretrain.yaml
  run_cmd "$PYTHON" fed_pretrain_LLMCD_CL.py -d "$pair" --cl_weight "$cl_weight" --gpu_id "$GPU_ID"
}

case "$TARGET" in
  OA) run_pair OA 0.01 ;;
  OP) run_pair OP 0.1 ;;
  all)
    run_pair OA 0.01
    run_pair OP 0.1
    ;;
  *)
    echo "Usage: $0 [OA|OP|all]" >&2
    exit 2
    ;;
esac
