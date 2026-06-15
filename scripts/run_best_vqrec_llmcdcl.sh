#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DRY_RUN="${DRY_RUN:-1}"
PYTHON="${PYTHON:-python}"
GPU_ID="${GPU_ID:-0}"

echo "DRY_RUN=$DRY_RUN"
echo "GPU_ID=$GPU_ID"

echo
echo "Best VQRec_LLMCDCL stage-1 pretrain path:"
echo "  fed_pretrain_LLMCD_CL.py + FLtrainer/fedtrainer_rq.py"
echo
echo "Best VQRec_LLMCDCL stage-2 finetune path:"
echo "  single_train_final.py + trainer.VQRecTrainer + model.full_prompt.model_mlp_id"
echo

cat <<'BEST_HPARAMS'
Best fine-tune hyper-parameters:

target  dataset  checkpoint                                                       lr     cl     easycdr  patient_delta  test
OA-O    O        save_OA/VQRec_LLMCDCL-O-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth  0.001  0.01   0.01     0.025          R10=0.1205 R50=0.1910 N10=0.0865 N50=0.1018
OA-A    A        save_OA/VQRec_LLMCDCL-A-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth  0.001  0.01   0.1      1              R10=0.1134 R50=0.2122 N10=0.0743 N50=0.0957
OP-O    O        save_OP/VQRec_LLMCDCL-O-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth   0.001  0.1    0.001    1              R10=0.1641 R50=0.3945 N10=0.0852 N50=0.1354
OP-P    P        save_OP/VQRec_LLMCDCL-P-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth   0.001  0.1    0.1      1              R10=0.0536 R50=0.1497 N10=0.0261 N50=0.0469

Shared model/easyCDR settings:
  code_dim=48, code_cap=256, index_suffix=OPQ48,IVF1,PQ48x8.strict.index
  n_layers=2, n_heads=4, hidden_size=300, inner_size=256
  hidden_dropout_prob=0.3, attn_dropout_prob=0.3
  train_batch_size=2048, eval_batch_size=1024, epochs=100
  mode=easyCDR, CD_mode=qwen3-8b, cross_information_type=seq_emb
  coarse_range_topk=20, SMALL_TOPK=5, easycdr_positive_topk=5, hard_negative_topk=5
BEST_HPARAMS

if [[ "$DRY_RUN" == "0" ]]; then
  GPU_ID="$GPU_ID" PYTHON="$PYTHON" DRY_RUN=0 bash scripts/run_stage1_pretrain.sh all
  GPU_ID="$GPU_ID" PYTHON="$PYTHON" DRY_RUN=0 bash scripts/run_stage2_finetune.sh all
else
  echo
  echo "Dry-run only. To launch all jobs:"
  echo "  DRY_RUN=0 GPU_ID=0 bash scripts/run_best_vqrec_llmcdcl.sh"
  echo
  echo "To run one stage/target:"
  echo "  DRY_RUN=0 GPU_ID=0 bash scripts/run_stage1_pretrain.sh OA"
  echo "  DRY_RUN=0 GPU_ID=0 bash scripts/run_stage2_finetune.sh OA-O"
fi
