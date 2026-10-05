"""Sequence contrast with diagonal positives and sequence-keyed EMA targets."""

import torch
from torch import nn
from torch.nn import functional as F


class SequenceContrastiveLoss(nn.Module):
    """Keep each sequence's positive target independent of batch ordering.

    Keys must identify complete source sequences, not their row in a batch.
    Cached targets are detached CPU tensors to avoid retaining computation
    graphs or a dataset-sized GPU allocation. They are included in checkpoints.
    """

    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self._ema_by_sequence = {}

    def get_extra_state(self):
        return {"ema_by_sequence": self._ema_by_sequence}

    def set_extra_state(self, state):
        self._ema_by_sequence = {
            key: value.detach().cpu().clone()
            for key, value in state["ema_by_sequence"].items()
        }

    def _positive_targets(self, positive_emb, sequence_keys, ema_alpha):
        observations = positive_emb.detach().cpu()
        groups = {}
        for row, key in enumerate(sequence_keys):
            groups.setdefault(key, []).append(row)

        targets = {}
        # Update once per sequence, even when it occurs repeatedly in a batch.
        for key, rows in groups.items():
            current = observations[rows[0]] if len(rows) == 1 else observations[rows].mean(dim=0)
            previous = self._ema_by_sequence.get(key)
            if previous is None:
                target = current.clone()
            elif self.training:
                target = ema_alpha * previous.to(current.dtype) + (1 - ema_alpha) * current
            else:
                target = previous
            targets[key] = target
            if self.training:
                self._ema_by_sequence[key] = target.clone()

        return torch.stack([targets[key] for key in sequence_keys]).to(positive_emb)

    def forward(
        self, seq_output, positive_emb, hard_neg_embs, sequence_keys,
        mask_threshold=0.85, l2_coeff=0.01, ema_alpha=0.9,
    ):
        if self.temperature <= 0:
            raise ValueError("Contrastive temperature must be positive")
        if sequence_keys is None:
            raise ValueError("Stable sequence_keys are required for EMA targets")
        sequence_keys = list(sequence_keys)
        batch_size, hidden_size = seq_output.shape
        if batch_size == 0:
            raise ValueError("Sequence contrast requires a non-empty batch")
        if positive_emb.shape != seq_output.shape:
            raise ValueError("Positive and source embeddings must have the same shape")
        if (hard_neg_embs.ndim != 3 or hard_neg_embs.shape[0] != batch_size
                or hard_neg_embs.shape[2] != hidden_size):
            raise ValueError("Hard negatives must have shape [batch, negatives, hidden]")
        if len(sequence_keys) != batch_size or any(
            not isinstance(key, str) or not key for key in sequence_keys
        ):
            raise ValueError("Provide one non-empty string sequence key per source row")
        if not 0 <= ema_alpha < 1:
            raise ValueError("ema_alpha must be in [0, 1)")

        targets = self._positive_targets(positive_emb, sequence_keys, ema_alpha)
        seq_norm = F.normalize(seq_output, dim=1)
        pos_norm = F.normalize(targets, dim=1)
        hard_norm = F.normalize(hard_neg_embs, dim=2)

        diagonal = torch.eye(batch_size, dtype=torch.bool, device=seq_output.device)
        false_negative_mask = (pos_norm @ pos_norm.t()) > mask_threshold
        # Repeated source sequences must never become each other's negatives.
        key_ids = {key: index for index, key in enumerate(dict.fromkeys(sequence_keys))}
        row_ids = torch.tensor([key_ids[key] for key in sequence_keys], device=seq_output.device)
        false_negative_mask |= row_ids[:, None] == row_ids[None, :]
        false_negative_mask.masked_fill_(diagonal, False)

        in_batch_logits = seq_norm @ pos_norm.t() / self.temperature
        in_batch_logits = in_batch_logits.masked_fill(false_negative_mask, float("-inf"))
        hard_logits = F.cosine_similarity(seq_norm.unsqueeze(1), hard_norm, dim=2) / self.temperature
        logits = torch.cat([in_batch_logits, hard_logits], dim=1)
        # The positive for row i is column i; hard negatives are appended after B.
        labels = torch.arange(batch_size, dtype=torch.long, device=seq_output.device)
        return F.cross_entropy(logits, labels) + l2_coeff * seq_output.square().mean()
