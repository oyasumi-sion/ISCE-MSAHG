"""Regression test for unequal scenario-loader lengths in MSAHG training."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


COMMON_ROOT = Path(__file__).resolve().parents[1]
MSAHG_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "MSAHG"
sys.path.insert(0, str(COMMON_ROOT))
sys.path.insert(0, str(MSAHG_ROOT))

import train_nash  # noqa: E402


class DummyModel:
    task_specific_parameters = {}

    def train(self):
        return self


class DummyOptimizer:
    def zero_grad(self, set_to_none=True):
        del set_to_none

    def step(self):
        pass


class SynchronizedLoaderTest(unittest.TestCase):
    def test_shortest_loader_defines_joint_epoch(self):
        args = SimpleNamespace(
            device=torch.device("cpu"),
            divide_group={"User": 2, "Time": 2, "POI": 2},
            accu_loss=20,
        )
        loaders = {
            "User": [object(), object(), object()],
            "Time": [object(), object()],
            "POI": [object(), object(), object(), object()],
        }
        calls = []

        def fake_train(*_args, **_kwargs):
            calls.append(True)
            return torch.ones(6, requires_grad=True)

        with patch.object(train_nash, "train_woMeta", side_effect=fake_train):
            loss, specific, groups = train_nash.train(
                args=args,
                model=DummyModel(),
                dataset={},
                criterion=None,
                dataloader=loaders,
                optimizer=DummyOptimizer(),
                specific_parameters_set=set(),
                task_groups={},
                divide=False,
            )

        self.assertEqual(len(calls), 2)
        self.assertEqual(loss, 6.0)
        self.assertEqual(specific, set())
        self.assertEqual(groups, {})


if __name__ == "__main__":
    unittest.main()
