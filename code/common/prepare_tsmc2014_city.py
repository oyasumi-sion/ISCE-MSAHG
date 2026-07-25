"""Reconstruct an auditable city benchmark from TSMC2014 check-ins.

This is a transparent reconstruction from the public raw data, not the
unreleased full preprocessing used for the MSAHG paper.  The output follows
the pickle schema expected by this repository's clean MSAHG/ISCE runners.

Protocol
--------
* one trajectory is one user's check-ins on one local calendar day;
* trajectories with fewer than two check-ins are discarded;
* each user's trajectories are split chronologically 60/20/20;
* the closed candidate vocabulary contains train POIs occurring at least
  ``--min-train-poi-count`` times;
* users must retain at least one trajectory in every split;
* tourist iff Hotel check-ins exceed 5% of all that user's raw check-ins;
* temporal IDs encode workday/weekend x 48 half-hour slots;
* an optional deterministic user-hash sample preserves complete user histories;
* POI group is downtown iff it is within a configured city-centre radius.

The tourist label deliberately follows the paper's "percentage of total
check-ins" definition and is therefore a static, transductive scenario label.
All candidate selection and interaction graph inputs remain train-only.
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


TIME_FORMAT = "%a %b %d %H:%M:%S %z %Y"
ACCOMMODATION_CATEGORIES = {"Hotel", "Resort", "Hostel", "Motel", "Bed & Breakfast"}


def save_pickle(path, value):
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    value = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(value))


def time_id(moment):
    """Workday slots 0..47; weekend slots 48..95."""
    weekend = int(moment.weekday() >= 5)
    return weekend * 48 + moment.hour * 2 + moment.minute // 30


def temporal_split(sessions):
    count = len(sessions)
    train_end = max(3, int(math.floor(0.6 * count)))
    valid_count = max(1, int(math.floor(0.2 * count)))
    valid_end = min(count - 1, train_end + valid_count)
    return {
        "train": sessions[:train_end],
        "valid": sessions[train_end:valid_end],
        "test": sessions[valid_end:],
    }


def load_raw(path):
    events = defaultdict(list)
    poi_votes = defaultdict(Counter)
    poi_coords = {}
    raw_user_counts = Counter()
    accommodation_counts = Counter()
    malformed = 0

    # The official file contains Latin-1 category text.
    with path.open(encoding="latin-1", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 8:
                malformed += 1
                continue
            user, venue, _category_id, category, lat, lon, offset, utc_text = row
            utc = datetime.strptime(utc_text, TIME_FORMAT)
            local = utc + timedelta(minutes=int(offset))
            events[user].append((local, venue))
            raw_user_counts[user] += 1
            if category in ACCOMMODATION_CATEGORIES:
                accommodation_counts[user] += 1
            poi_votes[venue][category] += 1
            poi_coords.setdefault(venue, (float(lat), float(lon)))

    for values in events.values():
        values.sort()
    poi_meta = {
        venue: {
            "lat": poi_coords[venue][0],
            "lon": poi_coords[venue][1],
            "category": poi_votes[venue].most_common(1)[0][0],
        }
        for venue in poi_coords
    }
    return events, poi_meta, raw_user_counts, accommodation_counts, malformed


def daily_sessions(events):
    result = {}
    for user, values in events.items():
        days = defaultdict(list)
        for event in values:
            days[event[0].date()].append(event)
        sessions = [
            sorted(day_events)
            for _date, day_events in sorted(days.items())
            if len(day_events) >= 2
        ]
        if len(sessions) >= 5:
            result[user] = sessions
    return result


def observed_pois(split_sessions):
    return {
        poi
        for sessions in split_sessions.values()
        for session in sessions
        for _moment, poi in session
    }


def deterministic_user_sample(users, fraction, seed):
    """Select an exact fraction by stable hash, independent of trajectories."""
    if not 0 < fraction <= 1:
        raise ValueError("user fraction must be in (0, 1]")
    users = list(users)
    if fraction == 1 or not users:
        return sorted(users, key=lambda value: int(value))
    keep = max(1, int(math.floor(len(users) * fraction)))
    ranked = sorted(
        users,
        key=lambda user: (
            hashlib.sha256(f"{seed}:{user}".encode("utf-8")).hexdigest(),
            int(user),
        ),
    )
    return sorted(ranked[:keep], key=lambda value: int(value))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--city-name", required=True)
    parser.add_argument("--city-center-lat", type=float, required=True)
    parser.add_argument("--city-center-lon", type=float, required=True)
    parser.add_argument("--user-fraction", type=float, default=1.0)
    parser.add_argument("--sampling-seed", type=int, default=2023)
    parser.add_argument("--min-train-poi-count", type=int, default=5)
    parser.add_argument("--tourist-threshold", type=float, default=0.05)
    parser.add_argument("--downtown-radius-km", type=float, default=10.0)
    args = parser.parse_args()

    raw_path = args.raw_file.resolve()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    events, poi_meta, raw_counts, hotel_counts, malformed = load_raw(raw_path)
    sessions = daily_sessions(events)
    split_raw = {user: temporal_split(values) for user, values in sessions.items()}

    eligible_before_sampling = sorted(
        split_raw, key=lambda value: int(value))
    selected_by_hash = deterministic_user_sample(
        eligible_before_sampling, args.user_fraction, args.sampling_seed)
    selected_by_hash_set = set(selected_by_hash)
    split_raw = {
        user: value for user, value in split_raw.items()
        if user in selected_by_hash_set
    }

    train_counts = Counter(
        poi
        for user_splits in split_raw.values()
        for session in user_splits["train"]
        for _moment, poi in session
    )
    vocabulary = {
        poi for poi, count in train_counts.items()
        if count >= args.min_train_poi_count
    }

    # Closed-world filtering uses train statistics only.  A trajectory remains
    # valid only if at least one input check-in and one next-POI label survive.
    for user in list(split_raw):
        for split in ["train", "valid", "test"]:
            kept_sessions = []
            for session in split_raw[user][split]:
                kept = [event for event in session if event[1] in vocabulary]
                if len(kept) >= 2:
                    kept_sessions.append(kept)
            split_raw[user][split] = kept_sessions
        if any(not split_raw[user][name] for name in ["train", "valid", "test"]):
            del split_raw[user]

    # Removing users can leave a POI with no retained train occurrence while
    # it still appears in held-out data.  Stabilize the closed vocabulary and
    # user set so every candidate is demonstrably train-observed.
    while True:
        retained_train_pois = observed_pois({
            user: split_raw[user]["train"] for user in split_raw
        })
        changed = False
        for user in list(split_raw):
            for split in ["train", "valid", "test"]:
                filtered = []
                for session in split_raw[user][split]:
                    kept = [
                        event for event in session
                        if event[1] in retained_train_pois
                    ]
                    if len(kept) >= 2:
                        filtered.append(kept)
                if len(filtered) != len(split_raw[user][split]):
                    changed = True
                split_raw[user][split] = filtered
            if any(not split_raw[user][name]
                   for name in ["train", "valid", "test"]):
                del split_raw[user]
                changed = True
        if not changed:
            break

    selected_users = sorted(split_raw, key=lambda value: int(value))
    vocabulary = sorted(observed_pois({
        user: split_raw[user]["train"] for user in selected_users
    }))
    user_id = {user: index for index, user in enumerate(selected_users)}
    poi_id = {poi: index for index, poi in enumerate(vocabulary)}
    provenance = {
        "user_id_map": user_id,
        "poi_id_map": poi_id,
        "trajectory_dates": {
            str(user_id[user]): {
                split: [session[0][0].date().isoformat()
                        for session in split_raw[user][split]]
                for split in ["train", "valid", "test"]
            }
            for user in selected_users
        },
    }
    for uid, dates in provenance["trajectory_dates"].items():
        assert dates["train"] and dates["valid"] and dates["test"], uid
        assert dates["train"][-1] < dates["valid"][0], uid
        assert dates["valid"][-1] < dates["test"][0], uid

    user_group = {
        str(user_id[user]): int(
            hotel_counts[user] / raw_counts[user] > args.tourist_threshold)
        for user in selected_users
    }
    poi_master = {}
    for venue in vocabulary:
        meta = poi_meta[venue]
        distance = haversine_km(
            meta["lat"], meta["lon"],
            args.city_center_lat, args.city_center_lon)
        # Match the released artifact convention: 0=suburban, 1=downtown.
        poi_master[poi_id[venue]] = [(
            meta["lat"],
            meta["lon"],
            int(distance <= args.downtown_radius_km),
            meta["category"],
        )]

    stats = {}
    scenario_counts = {}
    for split in ["train", "valid", "test"]:
        session_dict, label_dict = {}, {}
        time_dict, last_time_dict, time_label_dict = {}, {}, {}
        poi_time_dict = {}
        user_scenario = Counter()
        time_scenario = Counter()
        poi_scenario = Counter()

        for user in selected_users:
            uid = str(user_id[user])
            mapped_sessions, labels = [], []
            time_sessions, last_times, time_labels, poi_times = [], [], [], []
            for session in split_raw[user][split]:
                mapped = [(moment, poi_id[venue]) for moment, venue in session]
                prefix, target = mapped[:-1], mapped[-1]
                mapped_sessions.append([poi for _moment, poi in prefix])
                labels.append(target[1])
                buckets = [time_id(moment) for moment, _poi in prefix]
                target_bucket = time_id(target[0])
                time_sessions.append(buckets)
                last_times.append(buckets[-1])
                time_labels.append(target_bucket)
                poi_times.append([
                    (poi, time_id(moment)) for moment, poi in mapped
                ])
                user_scenario[user_group[uid]] += 1
                time_scenario[int(buckets[-1] >= 48)] += 1
                poi_scenario[poi_master[prefix[-1][1]][0][2]] += 1

            session_dict[uid] = mapped_sessions
            label_dict[uid] = labels
            time_dict[uid] = time_sessions
            last_time_dict[uid] = last_times
            time_label_dict[uid] = time_labels
            poi_time_dict[uid] = poi_times

        data = [session_dict, label_dict]
        time_data = [time_dict, last_time_dict, time_label_dict]
        save_pickle(output / f"{split}.pkl", data)
        save_pickle(output / f"{split}_time.pkl", time_data)
        save_pickle(output / f"{split}_poi_time.pkl", poi_time_dict)
        split_pois = {
            poi_id[venue]: poi_master[poi_id[venue]]
            for venue in observed_pois({
                user: split_raw[user][split] for user in selected_users
            })
        }
        save_pickle(output / f"{split}_poi.pkl", split_pois)
        stats[split] = {
            "users": len(selected_users),
            "trajectories": sum(map(len, session_dict.values())),
            "checkins_after_closed_world_filter": sum(
                len(session) + 1
                for values in session_dict.values() for session in values),
            "observed_pois": len(split_pois),
        }
        scenario_counts[split] = {
            "user": {"local_0": user_scenario[0], "tourist_1": user_scenario[1]},
            "time": {"workday_0": time_scenario[0], "weekend_1": time_scenario[1]},
            "poi": {"suburban_0": poi_scenario[0], "downtown_1": poi_scenario[1]},
        }

    save_pickle(output / "poi.pkl", poi_master)
    save_pickle(output / "user_group.pkl", user_group)
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "dataset": args.dataset_name,
        "comparability_warning": (
            "Public raw-data reconstruction; not the unreleased full "
            "preprocessing behind the MSAHG paper tables."),
        "source": {
            "file": str(raw_path),
            "sha256": sha256(raw_path),
            "raw_checkins": sum(raw_counts.values()),
            "raw_users": len(raw_counts),
            "raw_pois": len(poi_meta),
            "malformed_rows": malformed,
        },
        "city": {
            "name": args.city_name,
            "center": [args.city_center_lat, args.city_center_lon],
        },
        "user_sampling": {
            "rule": (
                "exact floor(fraction*N) stable SHA-256 ranking of raw user ID; "
                "sampling never reads model outputs or query targets"),
            "fraction_requested": args.user_fraction,
            "sampling_seed": args.sampling_seed,
            "eligible_users_before_sampling": len(eligible_before_sampling),
            "users_selected_by_hash": len(selected_by_hash),
            "selected_raw_user_ids": selected_by_hash,
            "users_after_closed_world_filter": len(selected_users),
            "realized_fraction_after_filter": (
                len(selected_users) / len(eligible_before_sampling)
                if eligible_before_sampling else 0.0),
        },
        "trajectory_rule": "same user and same local calendar day (24h), length >= 2",
        "split_rule": "per-user chronological 60/20/20 trajectories",
        "candidate_rule": (
            f"train occurrence >= {args.min_train_poi_count}; closed-world "
            "filter; users must retain >=1 trajectory per split"),
        "user_scenario_rule": (
            f"tourist iff accommodation/raw check-ins > {args.tourist_threshold}; "
            f"accommodation categories={sorted(ACCOMMODATION_CATEGORIES)}"),
        "user_scenario_scope": (
            "static transductive label from the user's complete raw history, "
            "matching the paper's total-check-in wording"),
        "time_encoding": (
            "workday 0..47 and weekend 48..95; each day uses 48 half-hour slots"),
        "time_scenario_rule": "scenario of the final observed input check-in",
        "poi_scenario_rule": (
            f"downtown iff within {args.downtown_radius_km} km of configured "
            f"{args.city_name} centre "
            f"{(args.city_center_lat, args.city_center_lon)}; "
            "stored as suburban=0,downtown=1"),
        "graph_rule": "model runners construct interaction graphs from train only",
        "provenance_file": "provenance.json (raw-to-model IDs and trajectory dates)",
        "num_users": len(selected_users),
        "num_pois": len(poi_master),
        "user_counts": {
            "local_0": sum(value == 0 for value in user_group.values()),
            "tourist_1": sum(value == 1 for value in user_group.values()),
        },
        "poi_counts": {
            "suburban_0": sum(value[0][2] == 0 for value in poi_master.values()),
            "downtown_1": sum(value[0][2] == 1 for value in poi_master.values()),
        },
        "stats": stats,
        "trajectory_scenario_counts": scenario_counts,
        "parameters": vars(args) | {
            "raw_file": str(raw_path),
            "output_dir": str(output),
        },
    }
    (output / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
