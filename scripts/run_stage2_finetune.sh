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

run_target() {
  local target="$1"
  local dataset="$2"
  local ckpt="$3"
  local cl_weight="$4"
  local easycdr_weight="$5"
  local patient_delta="$6"

  cp "props/release/finetune_${target}.yaml" props/finetune.yaml
  run_cmd "$PYTHON" single_train_final.py -m VQRec -d "$dataset" -p "$ckpt" \
    --learning_rate 0.001 \
    --cl_weight "$cl_weight" \
    --easycdr_weight "$easycdr_weight" \
    --patient_delta "$patient_delta" \
    --gpu_id "$GPU_ID"
}

case "$TARGET" in
  OA-O) run_target OA_O O save_OA/VQRec_LLMCDCL-O-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth 0.01 0.01 0.025 ;;
  OA-A) run_target OA_A A save_OA/VQRec_LLMCDCL-A-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth 0.01 0.1 1 ;;
  OP-O) run_target OP_O O save_OP/VQRec_LLMCDCL-O-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth 0.1 0.001 1 ;;
  OP-P) run_target OP_P P save_OP/VQRec_LLMCDCL-P-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth 0.1 0.1 1 ;;
  all)
    run_target OA_O O save_OA/VQRec_LLMCDCL-O-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth 0.01 0.01 0.025
    run_target OA_A A save_OA/VQRec_LLMCDCL-A-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth 0.01 0.1 1
    run_target OP_O O save_OP/VQRec_LLMCDCL-O-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth 0.1 0.001 1
    run_target OP_P P save_OP/VQRec_LLMCDCL-P-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth 0.1 0.1 1
    ;;
  *)
    echo "Usage: $0 [OA-O|OA-A|OP-O|OP-P|all]" >&2
    exit 2
    ;;
esac
