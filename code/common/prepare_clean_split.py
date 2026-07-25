"""Create a deterministic user-wise temporal train/valid/test split for NYC.

The official test set remains untouched.  For each user, the final 20% of the
official training sessions (at least one) become validation queries.  Every
graph used by MSAHG is subsequently built from the reduced training prefix.
"""

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(path, value):
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_by_user(mapping, selected_indices):
    return {
        user: [values[index] for index in selected_indices[user]]
        for user, values in mapping.items()
    }


def validate_alignment(data, time_data, poi_time):
    sessions, labels = data
    time_sessions, last_times, time_labels = time_data
    assert sessions.keys() == labels.keys() == time_sessions.keys()
    assert sessions.keys() == last_times.keys() == time_labels.keys() == poi_time.keys()
    for user in sessions:
        count = len(sessions[user])
        assert count == len(labels[user])
        assert count == len(time_sessions[user]) == len(last_times[user])
        assert count == len(time_labels[user]) == len(poi_time[user])
        for index in range(count):
            assert len(sessions[user][index]) == len(time_sessions[user][index])
            assert len(poi_time[user][index]) == len(sessions[user][index]) + 1


def observed_pois(data):
    sessions, labels = data
    result = set()
    for user in sessions:
        for session, label in zip(sessions[user], labels[user]):
            result.update(session)
            result.add(label)
    return result


def write_split(output_dir, name, data, time_data, poi_time, poi_master):
    validate_alignment(data, time_data, poi_time)
    save_pickle(output_dir / f"{name}.pkl", data)
    save_pickle(output_dir / f"{name}_time.pkl", time_data)
    save_pickle(output_dir / f"{name}_poi_time.pkl", poi_time)
    ids = observed_pois(data)
    split_pois = {poi: poi_master[poi] for poi in ids}
    save_pickle(output_dir / f"{name}_poi.pkl", split_pois)
    return {
        "users": len(data[0]),
        "sessions": sum(len(value) for value in data[0].values()),
        "pois_observed": len(ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path("datasets/NYC_source"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/NYC_clean"))
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.valid_ratio < 1:
        raise ValueError("--valid-ratio must be between 0 and 1")

    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    official_train = load_pickle(source / "train.pkl")
    official_train_time = load_pickle(source / "train_time.pkl")
    official_train_poi_time = load_pickle(source / "train_poi_time.pkl")
    official_test = load_pickle(source / "test.pkl")
    official_test_time = load_pickle(source / "test_time.pkl")
    official_test_poi_time = load_pickle(source / "test_poi_time.pkl")
    poi_master = load_pickle(source / "poi.pkl")
    user_group = load_pickle(source / "user_group.pkl")

    validate_alignment(official_train, official_train_time, official_train_poi_time)
    validate_alignment(official_test, official_test_time, official_test_poi_time)

    train_indices = {}
    valid_indices = {}
    for user, sessions in official_train[0].items():
        valid_count = max(1, math.ceil(len(sessions) * args.valid_ratio))
        if valid_count >= len(sessions):
            raise ValueError(f"user {user} has too few sessions for temporal split")
        boundary = len(sessions) - valid_count
        train_indices[user] = list(range(boundary))
        valid_indices[user] = list(range(boundary, len(sessions)))

    train_data = [
        select_by_user(official_train[0], train_indices),
        select_by_user(official_train[1], train_indices),
    ]
    valid_data = [
        select_by_user(official_train[0], valid_indices),
        select_by_user(official_train[1], valid_indices),
    ]
    train_time = [select_by_user(part, train_indices) for part in official_train_time]
    valid_time = [select_by_user(part, valid_indices) for part in official_train_time]
    train_poi_time = select_by_user(official_train_poi_time, train_indices)
    valid_poi_time = select_by_user(official_train_poi_time, valid_indices)

    stats = {
        "train": write_split(output, "train", train_data, train_time, train_poi_time, poi_master),
        "valid": write_split(output, "valid", valid_data, valid_time, valid_poi_time, poi_master),
        "test": write_split(
            output, "test", official_test, official_test_time, official_test_poi_time, poi_master
        ),
    }
    save_pickle(output / "poi.pkl", poi_master)
    save_pickle(output / "user_group.pkl", user_group)

    manifest = {
        "protocol": "user-wise temporal holdout",
        "valid_rule": "last ceil(20%) sessions from each official-train user",
        "test_rule": "official test kept sealed and unchanged",
        "graph_rule": "all learned interaction graphs are built from clean train only",
        "valid_ratio": args.valid_ratio,
        "source_sha256": {
            name: sha256(source / name)
            for name in [
                "train.pkl",
                "train_time.pkl",
                "train_poi_time.pkl",
                "test.pkl",
                "test_time.pkl",
                "test_poi_time.pkl",
                "poi.pkl",
                "user_group.pkl",
            ]
        },
        "stats": stats,
        "indices": {
            "train_from_official_train": train_indices,
            "valid_from_official_train": valid_indices,
        },
    }
    with (output / "split_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
