# VQRec_LLMCDCL Release Package

This folder is a trimmed copy of the original PFCR project for reproducing the
VQRec_LLMCDCL best-result training pipeline. Source files were copied, not
moved.

## Package Variants

- `release_vqrec_llmcdcl_github`: lightweight code/config/docs package for
  GitHub or web upload. It intentionally excludes large data, pickle, FAISS
  index, and checkpoint files.
- `release_vqrec_llmcdcl_runnable`: local runnable package with the same code
  layout plus the required OA/OP data, easyCDR files, FAISS indexes, and the
  four best-run pretrain checkpoints.

## Training Pipeline

VQRec_LLMCDCL has two stages.

1. Stage 1 federated pretrain:
   - entry: `fed_pretrain_LLMCD_CL.py`
   - trainer: `FLtrainer/fedtrainer_rq.py::FedtrainTrainer`
   - model: `model/vqrec.py::VQRec_LLMCDCL`
   - purpose: train two domain models and use contrastive learning to exchange
     information between their PQ-code embedding tables.

2. Stage 2 single-domain fine-tune:
   - entry: `single_train_final.py`
   - trainer: `trainer.py::VQRecTrainer`
   - wrapper: `model/full_prompt.py::model_mlp_id`
   - purpose: load one stage-1 checkpoint, fine-tune on one target domain, and
     optimize recommendation CE loss plus easyCDR sequence-level contrastive
     loss.

## SID / PQ Codes

The item SID used by VQRec_LLMCDCL is `pq_codes`. It is loaded from the FAISS
OPQ/PQ index. The intended generation process is:

1. concatenate all item text embeddings from the two domains;
2. train/build an OPQ/PQ FAISS index over the joint embedding matrix;
3. parse the index with `utils.parse_faiss_index`;
4. map the resulting PQ codes back to RecBole item ids through `.filtered_id`.

During training these SIDs are fixed offline features.

## Best Checkpoints

The best fine-tune runs use these stage-1 checkpoints:

| Target | Pretrain checkpoint |
| --- | --- |
| OA-O | `save_OA/VQRec_LLMCDCL-O-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth` |
| OA-A | `save_OA/VQRec_LLMCDCL-A-10-2026-03-06-None-ucodeNone-noUserSID-cl0.01.pth` |
| OP-O | `save_OP/VQRec_LLMCDCL-O-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth` |
| OP-P | `save_OP/VQRec_LLMCDCL-P-10-2026-03-23-None-ucodeNone-noUserSID-cl0.1.pth` |

The matching logs are copied under `log/VQRec_LLMCDCL/BEST_*.log`.

## How To Run

Use dry-run first:

```bash
bash scripts/run_best_vqrec_llmcdcl.sh
```

Run all best-path jobs:

```bash
DRY_RUN=0 GPU_ID=0 bash scripts/run_best_vqrec_llmcdcl.sh
```

Run one stage or one target:

```bash
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage1_pretrain.sh OA
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage1_pretrain.sh OP
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage2_finetune.sh OA-O
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage2_finetune.sh OA-A
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage2_finetune.sh OP-O
DRY_RUN=0 GPU_ID=0 bash scripts/run_stage2_finetune.sh OP-P
```

The scripts copy the corresponding file from `props/release/` to
`props/pretrain.yaml` or `props/finetune.yaml` before launching the original
Python entry.

## Best Fine-Tune Hyper-Parameters

| Target | Dataset arg | LR | CL weight | easyCDR weight | patient_delta | Test result |
| --- | --- | --- | --- | --- | --- | --- |
| OA-O | `-d O` | 0.001 | 0.01 | 0.01 | 0.025 | R10 0.1205, R50 0.1910, N10 0.0865, N50 0.1018 |
| OA-A | `-d A` | 0.001 | 0.01 | 0.1 | 1 | R10 0.1134, R50 0.2122, N10 0.0743, N50 0.0957 |
| OP-O | `-d O` | 0.001 | 0.1 | 0.001 | 1 | R10 0.1641, R50 0.3945, N10 0.0852, N50 0.1354 |
| OP-P | `-d P` | 0.001 | 0.1 | 0.1 | 1 | R10 0.0536, R50 0.1497, N10 0.0261, N50 0.0469 |

Shared settings are in `props/VQRec.yaml`:

- `code_dim: 48`
- `code_cap: 256`
- `index_suffix: OPQ48,IVF1,PQ48x8.strict.index`
- `mode: easyCDR`
- `CD_mode: qwen3-8b`
- `cross_information_type: seq_emb`
- `coarse_range_topk: 20`
- `SMALL_TOPK: 5`
- `easycdr_positive_topk: 5`
- `hard_negative_topk: 5`
- `seqEmb_filename: VQRec_Single`

## Large Files

The GitHub package does not contain large files. For a runnable copy, use the
local `release_vqrec_llmcdcl_runnable` folder or restore these paths manually:

- `dataset/office-arts/...`
- `dataset/or-pantry/...`
- `save_OA/*.pth`
- `save_OP/*.pth`
