"""CPU regression tests; no RecBole, FAISS, dataset or checkpoint is required."""

import ast
import io
import math
from pathlib import Path
from types import SimpleNamespace, MethodType
import unittest

import numpy as np
import torch

from model.sequence_contrastive import SequenceContrastiveLoss


class SequenceContrastiveTests(unittest.TestCase):
    @staticmethod
    def load_method(filename, class_name, method_name):
        path = Path(__file__).resolve().parents[1] / "model" / filename
        tree = ast.parse(path.read_text(encoding="utf-8"))
        model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        method = next(node for node in model.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
        namespace = {"torch": torch, "np": np, "F": torch.nn.functional}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[method_name]

    def make_loss_host(self):
        host = SimpleNamespace(
            ITEM_SEQ="history", ITEM_SEQ_LEN="length", POS_ITEM_ID="next_item",
            train_stage="single_ft", training=True, pretrain_mode="CL",
            mode="easyCDR", CD_mode="qwen3-8b", is_fuse_text_emb=False,
            temperature=0.2, easycdr_weight=0.1,
            another_domain_layer=torch.nn.Identity(), LayerNorm=torch.nn.Identity(),
            dropout=torch.nn.Identity(), loss_fct=torch.nn.CrossEntropyLoss(),
            id_dict={i: str(i) for i in range(1, 7)},
        )
        host.sequence_contrastive_loss = SequenceContrastiveLoss(host.temperature)
        host.get_batch_list = MethodType(self.load_method("vqrec.py", "VQRec_LLMCDCL", "get_batch_list"), host)
        host.contrastive_loss_with_inbatch_and_hardneg = MethodType(
            self.load_method("vqrec.py", "VQRec_LLMCDCL", "contrastive_loss_with_inbatch_and_hardneg"), host,
        )
        host.forward = lambda items, lengths: torch.eye(3)[(items[:, 0] - 1) // 2]
        host.calculate_item_emb = lambda: torch.eye(3)
        host.get_Emb_other_domain = lambda items: (
            host.forward(items, None).numpy(), -host.forward(items, None).unsqueeze(1).numpy(),
        )
        return host

    @staticmethod
    def interaction_fixture():
        return {
            "history": torch.tensor([[1, 2, 0], [3, 4, 0], [5, 6, 0]]),
            "length": torch.tensor([2, 2, 2]), "next_item": torch.tensor([0, 1, 2]),
        }

    def test_each_row_matches_its_diagonal_positive(self):
        seq = torch.eye(3)
        loss = SequenceContrastiveLoss(0.1)(
            seq, seq.clone(), -seq.unsqueeze(1), ["a", "b", "c"], l2_coeff=0,
        )
        expected = math.log(1 + 2 * math.exp(-10) + math.exp(-20))
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_loss_is_invariant_to_joint_batch_permutation(self):
        torch.manual_seed(8)
        seq, pos, hard = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 2, 6)
        keys = ["a", "b", "c", "d"]
        order = torch.tensor([2, 0, 3, 1])
        expected = SequenceContrastiveLoss(0.2)(seq, pos, hard, keys)
        actual = SequenceContrastiveLoss(0.2)(
            seq[order], pos[order], hard[order], [keys[i] for i in order],
        )
        torch.testing.assert_close(actual, expected)

    def test_shuffled_batches_update_the_matching_sequence(self):
        loss_fn = SequenceContrastiveLoss(0.2)
        first = torch.tensor([[1., 0.], [0., 2.]])
        loss_fn(first, first, torch.empty(2, 0, 2), ["a", "b"])
        second = torch.tensor([[0., 4.], [3., 0.]])
        loss_fn(second, second, torch.empty(2, 0, 2), ["b", "a"], ema_alpha=0.5)
        torch.testing.assert_close(loss_fn._ema_by_sequence["a"], torch.tensor([2., 0.]))
        torch.testing.assert_close(loss_fn._ema_by_sequence["b"], torch.tensor([0., 3.]))

    def test_batch_size_change_keeps_existing_sequences(self):
        loss_fn = SequenceContrastiveLoss(0.2)
        first = torch.eye(3)
        loss_fn(first, first, torch.empty(3, 0, 3), ["a", "b", "c"])
        new = torch.tensor([[0., 0., 3.]])
        loss_fn(new, new, torch.empty(1, 0, 3), ["c"], ema_alpha=0.5)
        torch.testing.assert_close(loss_fn._ema_by_sequence["c"], torch.tensor([0., 0., 2.]))
        torch.testing.assert_close(loss_fn._ema_by_sequence["a"], first[0])
        self.assertEqual(len(loss_fn._ema_by_sequence), 3)

    def test_new_sequence_does_not_inherit_the_previous_row(self):
        loss_fn = SequenceContrastiveLoss(0.2)
        first, second = torch.tensor([[1., 0.]]), torch.tensor([[0., 2.]])
        loss_fn(first, first, torch.empty(1, 0, 2), ["old"])
        loss_fn(second, second, torch.empty(1, 0, 2), ["new"])
        torch.testing.assert_close(loss_fn._ema_by_sequence["new"], second[0])

    def test_duplicate_sequences_update_once_and_are_not_negatives(self):
        loss_fn = SequenceContrastiveLoss(0.2)
        first = torch.tensor([[1., 0.]])
        loss_fn(first, first, torch.empty(1, 0, 2), ["a"])
        duplicate = torch.tensor([[3., 0.], [5., 0.]])
        loss = loss_fn(
            duplicate, duplicate, torch.empty(2, 0, 2), ["a", "a"],
            ema_alpha=0.5, mask_threshold=1.1, l2_coeff=0,
        )
        torch.testing.assert_close(loss_fn._ema_by_sequence["a"], torch.tensor([2.5, 0.]))
        self.assertEqual(loss.item(), 0.)

    def test_positive_is_kept_even_when_mask_threshold_is_low(self):
        seq = torch.eye(3)
        loss = SequenceContrastiveLoss(0.2)(
            seq, seq, torch.empty(3, 0, 3), ["a", "b", "c"],
            mask_threshold=-0.1, l2_coeff=0,
        )
        self.assertEqual(loss.item(), 0.)

    def test_mask_excludes_false_negatives_but_keeps_the_target(self):
        seq = torch.tensor([[1., 0.], [1., 0.]])
        loss = SequenceContrastiveLoss(0.2)(
            seq, seq, -seq.unsqueeze(1), ["a", "b"], l2_coeff=0,
        )
        self.assertAlmostEqual(loss.item(), math.log(1 + math.exp(-10)), places=6)

    def test_backward_is_finite_and_ema_has_no_graph(self):
        torch.manual_seed(5)
        seq = torch.randn(3, 5, requires_grad=True)
        pos = torch.randn(3, 5, requires_grad=True)
        hard = torch.randn(3, 2, 5, requires_grad=True)
        loss_fn = SequenceContrastiveLoss(0.2)
        loss_fn(seq, pos, hard, ["a", "b", "c"]).backward()
        self.assertTrue(torch.isfinite(seq.grad).all())
        self.assertTrue(torch.isfinite(hard.grad).all())
        self.assertIsNone(pos.grad)
        for target in loss_fn._ema_by_sequence.values():
            self.assertFalse(target.requires_grad)
            self.assertIsNone(target.grad_fn)
            self.assertEqual(target.device.type, "cpu")

    def test_checkpoint_restores_sequence_histories(self):
        source = SequenceContrastiveLoss(0.2)
        first = torch.eye(2)
        source(first, first, torch.empty(2, 0, 2), ["a", "b"])
        checkpoint = io.BytesIO()
        torch.save(source.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = SequenceContrastiveLoss(0.2)
        restored.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        second = 3 * first
        expected = source(second, second, torch.empty(2, 0, 2), ["a", "b"], ema_alpha=0.5)
        actual = restored(second, second, torch.empty(2, 0, 2), ["a", "b"], ema_alpha=0.5)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(restored._ema_by_sequence["a"], torch.tensor([2., 0.]))

    def test_evaluation_does_not_change_ema_history(self):
        loss_fn = SequenceContrastiveLoss(0.2)
        first = torch.eye(2)
        loss_fn(first, first, torch.empty(2, 0, 2), ["a", "b"])
        loss_fn.eval()
        loss_fn(first, 4 * first, torch.empty(2, 0, 2), ["a", "new"])
        torch.testing.assert_close(loss_fn._ema_by_sequence["a"], first[0])
        self.assertNotIn("new", loss_fn._ema_by_sequence)

    def test_ema_requires_stable_keys(self):
        with self.assertRaisesRegex(ValueError, "sequence_keys"):
            SequenceContrastiveLoss(0.2)(torch.eye(2), torch.eye(2), torch.empty(2, 0, 2), None)

    def test_existing_vqrec_wrapper_uses_sequence_keyed_loss(self):
        # Exercise the real method without importing the unrelated RecBole stack.
        method = self.load_method("vqrec.py", "VQRec_LLMCDCL", "contrastive_loss_with_inbatch_and_hardneg")
        host = type("Host", (), {})()
        host.sequence_contrastive_loss = SequenceContrastiveLoss(0.1)
        seq = torch.eye(3)
        loss = method(
            host, seq, seq, -seq.unsqueeze(1), sequence_keys=["a", "b", "c"], l2_coeff=0,
        )
        self.assertLess(loss.item(), 0.001)

    def test_vqrec_calculate_loss_passes_complete_sequence_keys(self):
        host = self.make_loss_host()
        method = self.load_method("vqrec.py", "VQRec_LLMCDCL", "calculate_loss")
        loss = method(host, self.interaction_fixture())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(host.sequence_contrastive_loss._ema_by_sequence), {"1 2", "3 4", "5 6"})

    def test_fused_finetuning_loss_passes_complete_sequence_keys(self):
        vqrec = self.make_loss_host()
        host = SimpleNamespace(
            vqrec=vqrec, ITEM_SEQ=vqrec.ITEM_SEQ, ITEM_SEQ_LEN=vqrec.ITEM_SEQ_LEN,
            POS_ITEM_ID=vqrec.POS_ITEM_ID, forward=vqrec.forward,
            calculate_item_emb=vqrec.calculate_item_emb,
            temperature=vqrec.temperature, loss_fct=vqrec.loss_fct,
        )
        method = self.load_method("full_prompt.py", "model_mlp_id", "calculate_loss")
        loss = method(host, self.interaction_fixture())
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(vqrec.sequence_contrastive_loss._ema_by_sequence), {"1 2", "3 4", "5 6"})


if __name__ == "__main__":
    unittest.main()
