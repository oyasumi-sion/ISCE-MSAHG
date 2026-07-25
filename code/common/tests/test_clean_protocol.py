import json
import pickle
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA = REPO_ROOT / "data" / "processed" / "NYC_clean"
SOURCE = REPO_ROOT / "data" / "processed" / "NYC_source"
MSAHG_RUNNER = REPO_ROOT / "code" / "baselines" / "MSAHG" / "run_clean.py"


def load(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


class CleanProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DATA / "split_manifest.json").is_file() or not SOURCE.is_dir():
            raise unittest.SkipTest(
                "prepare datasets/NYC_source and datasets/NYC_clean first")
        cls.manifest = json.loads((DATA / "split_manifest.json").read_text())

    def test_temporal_train_valid_partition(self):
        train_source = load(SOURCE / "train.pkl")[0]
        train_indices = self.manifest["indices"]["train_from_official_train"]
        valid_indices = self.manifest["indices"]["valid_from_official_train"]
        for user, sessions in train_source.items():
            left = train_indices[user]
            right = valid_indices[user]
            self.assertTrue(left)
            self.assertTrue(right)
            self.assertLess(max(left), min(right))
            self.assertEqual(
                sorted(left + right), list(range(len(sessions))))
            self.assertTrue(set(left).isdisjoint(right))

    def test_official_test_is_unchanged(self):
        self.assertEqual(load(DATA / "test.pkl"), load(SOURCE / "test.pkl"))
        self.assertEqual(
            load(DATA / "test_time.pkl"), load(SOURCE / "test_time.pkl"))
        self.assertEqual(
            load(DATA / "test_poi_time.pkl"), load(SOURCE / "test_poi_time.pkl"))

    def test_aligned_session_counts(self):
        for split in ["train", "valid", "test"]:
            sessions, labels = load(DATA / f"{split}.pkl")
            time_sessions, last_times, time_labels = load(DATA / f"{split}_time.pkl")
            poi_times = load(DATA / f"{split}_poi_time.pkl")
            expected = self.manifest["stats"][split]["sessions"]
            self.assertEqual(sum(map(len, sessions.values())), expected)
            for user in sessions:
                count = len(sessions[user])
                self.assertEqual(count, len(labels[user]))
                self.assertEqual(count, len(time_sessions[user]))
                self.assertEqual(count, len(last_times[user]))
                self.assertEqual(count, len(time_labels[user]))
                self.assertEqual(count, len(poi_times[user]))

    def test_every_query_has_one_group_per_view(self):
        user_group = load(DATA / "user_group.pkl")
        for split in ["valid", "test"]:
            sessions, _ = load(DATA / f"{split}.pkl")
            time_sessions = load(DATA / f"{split}_time.pkl")[0]
            poi_data = load(DATA / f"{split}_poi.pkl")
            total = sum(map(len, sessions.values()))
            counts = {"User": [0, 0], "Time": [0, 0], "POI": [0, 0]}
            for user, user_sessions in sessions.items():
                for index, session in enumerate(user_sessions):
                    counts["User"][user_group[user]] += 1
                    counts["Time"][int(time_sessions[user][index][-1] >= 48)] += 1
                    poi_group = int(poi_data[session[-1]][0][2])
                    counts["POI"][poi_group] += 1
            for view_counts in counts.values():
                self.assertEqual(sum(view_counts), total)

    def test_no_heldout_graph_cache(self):
        names = [path.name for path in DATA.iterdir()]
        self.assertFalse(any(name.startswith("valid_H") for name in names))
        self.assertFalse(any(name.startswith("test_H") for name in names))
        self.assertFalse(any(name.startswith("time_valid_H") for name in names))
        self.assertFalse(any(name.startswith("time_test_H") for name in names))

    def test_runner_documents_sample_safe_aps(self):
        text = MSAHG_RUNNER.read_text(encoding="utf-8")
        self.assertIn('choices=["auto", "on", "off"]', text)
        self.assertIn("can_trigger_aps = available_batches > args.accu_loss", text)


if __name__ == "__main__":
    unittest.main()
