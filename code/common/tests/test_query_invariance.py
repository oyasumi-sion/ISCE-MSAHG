import inspect
import sys
import unittest
from pathlib import Path

MSAHG_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "MSAHG"
sys.path.insert(0, str(MSAHG_ROOT))

from model_devide import MSAHG


class QueryInvarianceStructureTest(unittest.TestCase):
    def test_forward_does_not_read_current_query_fields(self):
        source = inspect.getsource(MSAHG.forward)
        for field in [
            "user_seq", "time_seq", "user_seq_len", "user_seq_mask",
            "last_time", "poi_group",
        ]:
            self.assertNotIn(f'batch["{field}"]', source)

    def test_forward_reads_identity_and_coarse_group(self):
        source = inspect.getsource(MSAHG.forward)
        self.assertIn('batch["user_idx"]', source)
        self.assertIn('batch["group"]', source)


if __name__ == "__main__":
    unittest.main()
