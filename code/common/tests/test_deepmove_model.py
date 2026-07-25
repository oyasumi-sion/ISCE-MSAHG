import unittest
import importlib.util
from pathlib import Path

import torch

DEEPMOVE_ROOT = (
    Path(__file__).resolve().parents[2] / "baselines" / "DeepMove")
MODEL_PATH = DEEPMOVE_ROOT / "model.py"
SPEC = importlib.util.spec_from_file_location("deepmove_model", MODEL_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
DeepMove = MODULE.DeepMove


class DeepMoveModelTest(unittest.TestCase):
    def test_batched_port_matches_scalar_upstream_equivalent(self):
        torch.manual_seed(19)
        model = DeepMove(
            num_users=3, num_pois=11, loc_emb_size=5,
            tim_emb_size=3, uid_emb_size=4, hidden_size=7,
            dropout=0.0)
        model.eval()
        batch = {
            "user_seq": torch.tensor([[1, 2, 3, -1], [3, 4, 5, 6]]),
            "time_seq": torch.tensor([[2, 3, 4, -1], [50, 4, 5, 6]]),
            "user_seq_len": torch.tensor([3, 4]),
            "history_seq": torch.tensor([[2, 4, 5, -1], [1, 7, 8, 9]]),
            "history_time_seq": torch.tensor([[3, 3, 8, -1], [1, 2, 2, 9]]),
            "history_len": torch.tensor([3, 4]),
            "user_idx": torch.tensor([0, 2]),
        }
        batched, _, _ = model(None, batch)
        scalar = torch.stack([
            model.reference_one(batch, row) for row in range(2)])
        self.assertTrue(torch.allclose(
            batched, scalar, atol=1e-6, rtol=1e-6))

    def test_declared_paper_dimensions(self):
        model = DeepMove(num_users=5, num_pois=13)
        self.assertEqual(model.emb_loc.embedding_dim, 100)
        self.assertEqual(model.emb_tim.embedding_dim, 10)
        self.assertEqual(model.emb_uid.embedding_dim, 30)
        self.assertEqual(model.rnn.hidden_size, 300)
        self.assertIsInstance(model.rnn, torch.nn.LSTM)


if __name__ == "__main__":
    unittest.main()
