# Sequence contrastive loss and EMA correction

For a batch of B source sequences, the first B columns of the logits contain
source-to-prototype similarities. The positive for row i is column i, so the
cross-entropy targets are `arange(B)`. The previous all-zero targets incorrectly
selected prototype 0 for every source sequence.

EMA targets are now indexed by the complete source sequence returned by
`get_batch_list`, rather than by batch row. Both VQRec's loss path and the
`model_mlp_id` fine-tuning path supply these stable sequence keys. Histories
survive shuffled batches and changes in batch size. A new sequence starts from
its own current positive vector. Repeated occurrences of a sequence are averaged
before one EMA update, and are excluded from each other's in-batch negatives.
The diagonal positive is always retained when masking false negatives.

The defaults remain temperature=0.07 (from configuration), EMA coefficient=0.9,
false-negative threshold=0.85 and L2 coefficient=0.01. Neighbor selection, the
offline embedding bank and recommendation losses are unchanged.

Cached EMA targets are detached CPU tensors, so memory use scales with the number
of distinct source sequences observed, without retaining graphs or occupying
dataset-sized GPU memory. The cache is saved through the loss module's extra
state and restored with model checkpoints. During evaluation it is not updated.
The existing fine-tuning entry point loads older pretrained checkpoints with
`strict=False`; these start with an empty EMA cache.

Run the CPU regression tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests require PyTorch and NumPy but not RecBole, FAISS or experiment data. They cover
diagonal positives, batch permutation, shuffled EMA updates, variable batch
sizes, new and duplicate sequences, masking, finite gradients, checkpoint
restoration, evaluation immutability and the existing VQRec wrapper. The two
production `calculate_loss` methods are also exercised with small tensor fixtures
to check that both call paths pass complete sequence keys.

These are implementation corrections. Existing experiment results are not
recomputed by this change; a training run using this corrected objective may
produce different results.
