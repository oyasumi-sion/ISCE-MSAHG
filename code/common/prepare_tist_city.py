"""Build a protocol-clean MSAHG dataset from one filtered TIST2015 city.

The output matches the pickle schema used by the released MSAHG code while
keeping model selection clean: POI vocabulary, soft role labels, and urban
core labels are all estimated from train observations only.
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


TIME_FORMAT = "%a %b %d %H:%M:%S %z %Y"
PRIVATE_CATEGORIES = {"Home (private)", "Residential Building (Apartment / Condo)"}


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


def load_pois(path, remove_private):
    pois = {}
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if remove_private and row["category"] in PRIVATE_CATEGORIES:
                continue
            pois[row["venue_id"]] = {
                "lat": float(row["latitude"]),
                "lon": float(row["longitude"]),
                "category": row["category"],
                "centre_distance_km": float(row["centre_distance_km"]),
            }
    return pois


def load_events(path, allowed_pois):
    events = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row["venue_id"] not in allowed_pois:
                continue
            utc = datetime.strptime(row["utc_time"], TIME_FORMAT)
            local = utc + timedelta(minutes=int(row["timezone_offset_minutes"]))
            events[row["user_id"]].append((local, row["venue_id"]))
    for user in events:
        events[user].sort()
    return events


def event_k_core(events, min_user_events, min_poi_events):
    active = {user: list(values) for user, values in events.items()}
    while True:
        poi_counts = Counter(poi for values in active.values() for _, poi in values)
        valid_pois = {poi for poi, count in poi_counts.items() if count >= min_poi_events}
        updated = {
            user: [(time, poi) for time, poi in values if poi in valid_pois]
            for user, values in active.items()
        }
        updated = {
            user: values for user, values in updated.items()
            if len(values) >= min_user_events
        }
        if set(updated) == set(active) and all(
                len(updated[user]) == len(active[user]) for user in updated):
            return updated
        active = updated


def sessionize(values, max_gap_hours):
    sessions = []
    current = []
    for event in values:
        if current:
            gap = (event[0] - current[-1][0]).total_seconds() / 3600.0
            if event[0].date() != current[-1][0].date() or gap > max_gap_hours:
                if len(current) >= 2:
                    sessions.append(current)
                current = []
        current.append(event)
    if len(current) >= 2:
        sessions.append(current)
    return sessions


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


def time_bucket(moment):
    return moment.hour * 4 + moment.minute // 15


def observed_pois(split_sessions):
    return {
        poi for user_sessions in split_sessions.values()
        for session in user_sessions for _, poi in session
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-user-events", type=int, default=20)
    parser.add_argument("--min-poi-events", type=int, default=5)
    parser.add_argument("--min-sessions", type=int, default=5)
    parser.add_argument("--max-gap-hours", type=float, default=8.0)
    parser.add_argument("--max-users", type=int, default=200)
    parser.add_argument("--max-pois", type=int, default=5000)
    parser.add_argument("--keep-private", action="store_true")
    args = parser.parse_args()

    stem = args.city.replace(" ", "_")
    poi_path = args.input_dir / f"{stem}_pois.tsv"
    checkin_path = args.input_dir / f"{stem}_checkins.tsv"
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    poi_meta = load_pois(poi_path, remove_private=not args.keep_private)
    events = load_events(checkin_path, poi_meta)
    events = event_k_core(events, args.min_user_events, args.min_poi_events)
    sessions = {
        user: sessionize(values, args.max_gap_hours)
        for user, values in events.items()
    }
    sessions = {
        user: values for user, values in sessions.items()
        if len(values) >= args.min_sessions
    }

    # Rank users from train prefixes only, with a seeded shuffle as a stable
    # tie breaker.  No held-out metric or held-out POI popularity is used.
    rng = random.Random(args.seed)
    tie_break = list(sessions)
    rng.shuffle(tie_break)
    tie_rank = {user: index for index, user in enumerate(tie_break)}
    split_raw = {user: temporal_split(values) for user, values in sessions.items()}
    ranked_users = sorted(
        sessions,
        key=lambda user: (-len(split_raw[user]["train"]), tie_rank[user]))
    selected_users = ranked_users[:args.max_users]
    split_raw = {user: split_raw[user] for user in selected_users}

    train_poi_counts = Counter(
        poi for user in selected_users for session in split_raw[user]["train"]
        for _, poi in session)
    vocabulary = {
        poi for poi, _ in train_poi_counts.most_common(args.max_pois)
    }
    for user in list(split_raw):
        for split in ["train", "valid", "test"]:
            filtered = []
            for session in split_raw[user][split]:
                kept = [(time, poi) for time, poi in session if poi in vocabulary]
                if len(kept) >= 2:
                    filtered.append(kept)
            split_raw[user][split] = filtered
        if any(not split_raw[user][split] for split in ["train", "valid", "test"]):
            del split_raw[user]

    selected_users = sorted(split_raw)
    # Keep the train-derived vocabulary fixed after users with an empty heldout
    # split are removed.  Recomputing it here could accidentally drop a POI
    # that remains in another user's valid/test sequence.
    vocabulary = sorted(vocabulary)
    user_id = {user: index for index, user in enumerate(selected_users)}
    poi_id = {poi: index for index, poi in enumerate(vocabulary)}

    # Data-derived role: exploratory versus habitual based on the train-only
    # unique-POI ratio.  POI role: train-only median distance core/periphery.
    exploration = {}
    for user in selected_users:
        train_events = [
            poi for session in split_raw[user]["train"] for _, poi in session]
        exploration[user] = len(set(train_events)) / len(train_events)
    exploration_median = sorted(exploration.values())[len(exploration) // 2]
    user_group = {
        str(user_id[user]): int(exploration[user] >= exploration_median)
        for user in selected_users
    }
    train_distances = sorted(poi_meta[poi]["centre_distance_km"] for poi in vocabulary)
    core_threshold = train_distances[len(train_distances) // 2]
    poi_master = {
        poi_id[poi]: [(
            poi_meta[poi]["lat"], poi_meta[poi]["lon"],
            int(poi_meta[poi]["centre_distance_km"] >= core_threshold),
            poi_meta[poi]["category"],
        )]
        for poi in vocabulary
    }

    stats = {}
    for split in ["train", "valid", "test"]:
        session_dict, label_dict = {}, {}
        time_dict, last_time_dict, time_label_dict = {}, {}, {}
        poi_time_dict = {}
        for user in selected_users:
            uid = str(user_id[user])
            mapped_sessions = []
            labels = []
            time_sessions = []
            last_times = []
            time_labels = []
            poi_times = []
            for session in split_raw[user][split]:
                mapped = [(moment, poi_id[poi]) for moment, poi in session]
                prefix, target = mapped[:-1], mapped[-1]
                mapped_sessions.append([poi for _, poi in prefix])
                labels.append(target[1])
                buckets = [time_bucket(moment) for moment, _ in prefix]
                time_sessions.append(buckets)
                last_times.append(buckets[-1])
                time_labels.append(time_bucket(target[0]))
                poi_times.append([
                    (poi, time_bucket(moment)) for moment, poi in mapped])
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
        seen = observed_pois({user: split_raw[user][split] for user in selected_users})
        split_pois = {poi_id[poi]: poi_master[poi_id[poi]] for poi in seen if poi in poi_id}
        save_pickle(output / f"{split}_poi.pkl", split_pois)
        stats[split] = {
            "sessions": sum(len(value) for value in session_dict.values()),
            "observed_pois": len(split_pois),
            "targets": sum(len(value) for value in label_dict.values()),
        }

    save_pickle(output / "poi.pkl", poi_master)
    save_pickle(output / "user_group.pkl", user_group)
    manifest = {
        "dataset": "Foursquare TIST2015",
        "city": args.city,
        "protocol": "user-wise chronological 60/20/20 sessions",
        "selection_rule": "users ranked by train session count only",
        "vocabulary_rule": "top train-only POIs; held-out unseen POIs excluded",
        "user_group_rule": "train-only unique-POI ratio split at median",
        "poi_group_rule": "train-vocabulary centre distance split at median",
        "private_locations_removed": not args.keep_private,
        "num_users": len(selected_users),
        "num_pois": len(poi_master),
        "user_group_counts": dict(Counter(user_group.values())),
        "poi_group_counts": dict(Counter(value[0][2] for value in poi_master.values())),
        "exploration_median": exploration_median,
        "core_distance_threshold_km": core_threshold,
        "parameters": {
            "seed": args.seed,
            "min_user_events": args.min_user_events,
            "min_poi_events": args.min_poi_events,
            "min_sessions": args.min_sessions,
            "max_gap_hours": args.max_gap_hours,
            "max_users": args.max_users,
            "max_pois": args.max_pois,
        },
        "source_sha256": {
            poi_path.name: sha256(poi_path),
            checkin_path.name: sha256(checkin_path),
        },
        "stats": stats,
    }
    (output / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
