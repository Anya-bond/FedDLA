<<<<<<< HEAD
# Bridging Domains with LLM-Selected Preference Neighbors: Dual-level Alignment for Privacy-Preserving Federated Cross-Domain Recommendation

## Method

### Stage 1: Federated Pre-training

Given two recommendation domains (source and target), the framework pre-trains domain-specific models collaboratively under federated learning without sharing raw interaction data. Each domain maintains a VQRec encoder whose item embeddings are quantized into PQ codes via a FAISS OPQ index. LLM-selected preference neighbors are used to identify positive and negative candidates across domains. Contrastive learning is applied across the PQ-code embedding tables of the two domains, enabling information exchange through shared codebook representations at the **code level**, while sequence-level alignment is enforced via contrastive loss over user behavior sequences at the **instance level**.

### Stage 2: Single-Domain Fine-tuning

After pre-training, each domain model is independently fine-tuned on its target domain. The fine-tuning objective combines the standard recommendation cross-entropy loss with an easyCDR sequence-level contrastive loss, which enforces similarity between user sequence representations and positive/negative item candidates identified by the LLM.

## Experimental Setup

### Datasets

| Target | Domain | Description |
|--------|--------|-------------|
| OA-O | Office-Arts → Office | Cross-DR fine-tune on Office |
| OA-A | Office-Arts → Arts | Cross-DR fine-tune on Arts |
| OP-O | Or-Pantry → Office | Cross-DR fine-tune on Office |
| OP-P | Or-Pantry → Pantry | Cross-DR fine-tune on Pantry |

### Implementation Details

- **PQ Code Settings**: `code_dim=48`, `code_cap=256`, `index=OPQ48,IVF1,PQ48x8.strict.index`
- **Cross-DR Mode**: `easyCDR` with Qwen3-8B as the LLM bridge
- **Sequence Embedding**: `seqEmb_filename=VQRec_Single`
- **Candidate Selection**: `coarse_range_topk=20`, `SMALL_TOPK=5`, `easycdr_positive_topk=5`, `hard_negative_topk=5`

### Fine-tuning Hyper-Parameters

| Target | Dataset arg | LR | CL weight | easyCDR weight | patient_delta |
|--------|------------|-----|-----------|----------------|--------------|
| OA-O | `-d O` | 0.001 | 0.01 | 0.01 | 0.025 |
| OA-A | `-d A` | 0.001 | 0.01 | 0.1 | 1 |
| OP-O | `-d O` | 0.001 | 0.1 | 0.001 | 1 |
| OP-P | `-d P` | 0.001 | 0.1 | 0.1 | 1 |

Shared settings are in `props/VQRec.yaml`.

## Repository Structure

```
.
├── model/                  # VQRec model definitions
├── FLtrainer/              # Federated training trainer
├── trainer.py              # Single-domain fine-tuning trainer
├── fed_pretrain_LLMCD_CL.py   # Stage-1 entry point
├── single_train_final.py   # Stage-2 entry point
├── utils.py                # FAISS index parsing and utilities
├── props/                  # YAML configuration files
├── scripts/                # Execution scripts
└── data/                   # Processed dataset files
```

## Citation

If this work is helpful for your research, please cite our paper:

```bibtex
@misc{feddla2026,
  title={Bridging Domains with LLM-Selected Preference Neighbors: Dual-level Alignment for Privacy-Preserving Federated Cross-Domain Recommendation},
  author={...},
  year={2026}
}
```