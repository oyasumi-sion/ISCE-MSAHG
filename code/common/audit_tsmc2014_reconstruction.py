"""Audit the reconstructed TSMC2014 NYC dataset before model training."""

import argparse
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path


def load(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    data = args.data_dir.resolve()
    manifest = json.loads((data / "split_manifest.json").read_text())
    provenance = json.loads((data / "provenance.json").read_text())
    poi = load(data / "poi.pkl")
    user_group = load(data / "user_group.pkl")
    num_users = manifest["num_users"]
    num_pois = manifest["num_pois"]

    checks = {}
    checks["contiguous_user_ids"] = (
        sorted(map(int, user_group)) == list(range(num_users)))
    checks["contiguous_poi_ids"] = sorted(poi) == list(range(num_pois))
    checks["user_groups_binary"] = set(user_group.values()) == {0, 1}
    checks["poi_groups_binary"] = {value[0][2] for value in poi.values()} == {0, 1}
    checks["raw_hash_matches_manifest"] = (
        sha256(Path(manifest["source"]["file"]))
        == manifest["source"]["sha256"])
    checks["provenance_user_count"] = (
        len(provenance["user_id_map"]) == num_users)
    checks["provenance_poi_count"] = (
        len(provenance["poi_id_map"]) == num_pois)

    split_summaries = {}
    train_observed = set()
    for split in ["train", "valid", "test"]:
        sessions, labels = load(data / f"{split}.pkl")
        times, last_times, time_labels = load(data / f"{split}_time.pkl")
        poi_times = load(data / f"{split}_poi_time.pkl")
        split_poi = load(data / f"{split}_poi.pkl")
        expected_users = {str(index) for index in range(num_users)}
        aligned = (
            set(sessions) == expected_users == set(labels) == set(times)
            == set(last_times) == set(time_labels) == set(poi_times))
        ids = set()
        scenario = {
            "user": Counter(), "time": Counter(), "poi": Counter()}
        trajectory_count = 0
        length_ok = True
        time_ok = True
        for user in sessions:
            count = len(sessions[user])
            aligned &= (
                count == len(labels[user]) == len(times[user])
                == len(last_times[user]) == len(time_labels[user])
                == len(poi_times[user]))
            for index in range(count):
                seq = sessions[user][index]
                seq_times = times[user][index]
                target = labels[user][index]
                target_time = time_labels[user][index]
                full_poi_times = poi_times[user][index]
                length_ok &= (
                    len(seq) >= 1 and len(seq) == len(seq_times)
                    and len(full_poi_times) == len(seq) + 1)
                time_ok &= (
                    all(0 <= value < 96 for value in seq_times)
                    and 0 <= target_time < 96
                    and last_times[user][index] == seq_times[-1]
                    and all((value >= 48) == (seq_times[-1] >= 48)
                            for value in seq_times + [target_time]))
                ids.update(seq)
                ids.add(target)
                scenario["user"][user_group[user]] += 1
                scenario["time"][int(seq_times[-1] >= 48)] += 1
                scenario["poi"][poi[seq[-1]][0][2]] += 1
                trajectory_count += 1

        checks[f"{split}_alignment"] = bool(aligned)
        checks[f"{split}_lengths"] = bool(length_ok)
        checks[f"{split}_time_encoding"] = bool(time_ok)
        checks[f"{split}_poi_metadata_coverage"] = ids == set(split_poi)
        checks[f"{split}_all_scenarios_nonempty"] = all(
            set(counter) == {0, 1} for counter in scenario.values())
        if split == "train":
            train_observed = ids
        split_summaries[split] = {
            "trajectories": trajectory_count,
            "observed_pois": len(ids),
            "scenario_counts": {
                name: dict(sorted(counter.items()))
                for name, counter in scenario.items()
            },
        }

    chronological = True
    for dates in provenance["trajectory_dates"].values():
        chronological &= (
            bool(dates["train"] and dates["valid"] and dates["test"])
            and dates["train"][-1] < dates["valid"][0]
            and dates["valid"][-1] < dates["test"][0])
    checks["strict_per_user_chronology"] = bool(chronological)
    checks["all_candidates_seen_in_train"] = set(range(num_pois)) == train_observed
    checks["no_heldout_graph_caches"] = not any(
        path.name.startswith((
            "valid_H", "test_H", "time_valid_H", "time_test_H"))
        for path in data.iterdir())

    report = {
        "dataset": manifest["dataset"],
        "passed": all(checks.values()),
        "checks": checks,
        "splits": split_summaries,
    }
    (data / "audit_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        raise SystemExit("dataset audit failed")


if __name__ == "__main__":
    main()
