import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

MSAHG_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "MSAHG"
sys.path.insert(0, str(MSAHG_ROOT))

from model_devide import MSAHG
from train_nash import add_missing_optimizer_parameters


def make_args():
    return SimpleNamespace(
        emb_dim=8,
        temperature=0.2,
        num_mv_layers=1,
        dropout=0.0,
        num_geo_layers=1,
        num_di_layers=1,
    )


class APSOptimizerTest(unittest.TestCase):
    def test_new_task_branch_is_persistently_added(self):
        model = MSAHG(
            num_users=5,
            num_pois=7,
            args=make_args(),
            device=torch.device("cpu"),
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, weight_decay=5e-4)
        original_optimizer = optimizer
        original_count = sum(
            len(group["params"]) for group in optimizer.param_groups)

        model.add_task_specific_params(
            {"b_gate_geo": {0: [0, 2], 1: [1, 3]}})
        added = add_missing_optimizer_parameters(optimizer, model)

        self.assertIs(optimizer, original_optimizer)
        self.assertEqual(added, 1)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual(
            sum(len(group["params"]) for group in optimizer.param_groups),
            original_count + 1)
        self.assertEqual(
            optimizer.param_groups[-1]["weight_decay"], 5e-4)
        self.assertEqual(
            add_missing_optimizer_parameters(optimizer, model), 0)


if __name__ == "__main__":
    unittest.main()
