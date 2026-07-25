import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

MSAHG_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "MSAHG"
sys.path.insert(0, str(MSAHG_ROOT))

from model_devide import MSAHG


def make_args():
    return SimpleNamespace(
        emb_dim=8,
        temperature=0.2,
        num_mv_layers=1,
        dropout=0.0,
        num_geo_layers=1,
        num_di_layers=1,
    )


class APSCheckpointRoundTripTest(unittest.TestCase):
    def make_model(self):
        return MSAHG(
            num_users=5,
            num_pois=7,
            args=make_args(),
            device=torch.device("cpu"),
        )

    def test_all_task_branches_are_registered_and_reloadable(self):
        task_groups = {
            "b_gate_geo": {0: [0, 2], 1: [1, 3]},
            "poi_embedding.weight": {0: [0, 1], 1: [2, 3]},
        }
        model = self.make_model()
        model.add_task_specific_params(task_groups)

        named = dict(model.named_parameters())
        self.assertIs(
            model.task_specific_parameters[0]["b_gate_geo"],
            named["b_gate_geo"],
        )
        self.assertIs(
            model.task_specific_parameters[1]["b_gate_geo"],
            named["task_b_gate_geo_group1"],
        )
        self.assertIs(
            model.task_specific_parameters[2]["poi_embedding.weight"],
            named["task_poi_embedding_weight_group1"],
        )

        with torch.no_grad():
            named["b_gate_geo"].fill_(1.25)
            named["task_b_gate_geo_group1"].fill_(2.5)
            named["poi_embedding.weight"].fill_(3.75)
            named["task_poi_embedding_weight_group1"].fill_(5.0)

        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)

        restored = self.make_model()
        restored.add_task_specific_params(task_groups)
        restored.load_state_dict(
            torch.load(buffer, map_location="cpu", weights_only=True),
            strict=True,
        )

        original_state = model.state_dict()
        restored_state = restored.state_dict()
        self.assertEqual(set(original_state), set(restored_state))
        for name in original_state:
            self.assertTrue(
                torch.equal(original_state[name], restored_state[name]),
                msg=name,
            )

    def test_later_split_does_not_destroy_earlier_mapping(self):
        model = self.make_model()
        model.add_task_specific_params(
            {"b_gate_geo": {0: [0, 2], 1: [1, 3]}}
        )
        earlier = model.task_specific_parameters[1]["b_gate_geo"]

        model.add_task_specific_params(
            {"w_gate_seq": {0: [0, 1], 1: [2, 3]}}
        )

        self.assertIs(
            earlier,
            model.task_specific_parameters[1]["b_gate_geo"],
        )
        self.assertIn("task_b_gate_geo_group1", model.state_dict())
        self.assertIn("task_w_gate_seq_group1", model.state_dict())


if __name__ == "__main__":
    unittest.main()
