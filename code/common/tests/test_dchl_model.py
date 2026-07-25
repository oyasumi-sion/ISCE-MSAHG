import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


DCHL_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "DCHL"
sys.path.insert(0, str(DCHL_ROOT))

from model import DCHL


def sparse_identity(rows, cols):
    size = min(rows, cols)
    indices = torch.arange(size).repeat(2, 1)
    values = torch.ones(size)
    return torch.sparse_coo_tensor(
        indices, values, (rows, cols)).coalesce()


class DummyDataset:
    def __init__(self, users, pois):
        self.pad_all_train_sessions = None
        self.HG_up = sparse_identity(users, pois)
        self.HG_pu = sparse_identity(pois, users)
        self.poi_geo_graph = sparse_identity(pois, pois)
        self.HG_poi_src = sparse_identity(pois, pois)
        self.HG_poi_tar = sparse_identity(pois, pois)


class DCHLModelTest(unittest.TestCase):
    def make_model(self):
        args = SimpleNamespace(
            emb_dim=8, temperature=0.1, num_mv_layers=1,
            num_geo_layers=1, num_di_layers=1, dropout=0.3)
        return DCHL(5, 7, args, torch.device("cpu"))

    def test_output_shapes(self):
        model = self.make_model()
        dataset = DummyDataset(5, 7)
        batch = {"user_idx": torch.tensor([0, 2, 4])}
        scores, user_loss, poi_loss = model(dataset, batch)
        self.assertEqual(scores.shape, (3, 7))
        self.assertEqual(user_loss.ndim, 0)
        self.assertEqual(poi_loss.ndim, 0)

    def test_eval_is_deterministic(self):
        model = self.make_model()
        model.eval()
        dataset = DummyDataset(5, 7)
        batch = {"user_idx": torch.tensor([0, 2, 4])}
        first = model(dataset, batch)[0]
        second = model(dataset, batch)[0]
        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
