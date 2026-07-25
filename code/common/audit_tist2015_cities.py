"""Stream TIST2015 once and audit candidate cities for next-POI experiments.

The script assigns a POI to the nearest requested city centre within a
configurable radius and matching country.  It then counts only check-ins whose
venue was assigned, so the 2.2 GB check-in file never needs to be loaded into
memory.  Filtered city files are reproducible intermediate data, not model
train/test splits.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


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


def load_city_centres(path, requested):
    centres = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) >= 6 and row[0] in requested:
                centres[row[0]] = {
                    "lat": float(row[1]),
                    "lon": float(row[2]),
                    "country_code": row[3],
                    "country": row[4],
                    "type": row[5],
                }
    missing = sorted(set(requested) - set(centres))
    if missing:
        raise ValueError(f"cities absent from TIST2015 city table: {missing}")
    return centres


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cities", nargs="+", default=["London", "Singapore", "Chicago"])
    parser.add_argument("--radius-km", type=float, default=40.0)
    args = parser.parse_args()

    raw = args.raw_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    centres = load_city_centres(raw / "dataset_TIST2015_Cities.txt", args.cities)

    venue_to_city = {}
    poi_categories = {city: Counter() for city in args.cities}
    poi_rows = {city: [] for city in args.cities}
    with (raw / "dataset_TIST2015_POIs.txt").open(encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) != 5:
                continue
            venue, lat_text, lon_text, category, country_code = row
            candidates = []
            try:
                lat, lon = float(lat_text), float(lon_text)
            except ValueError:
                continue
            for city, centre in centres.items():
                if country_code != centre["country_code"]:
                    continue
                distance = haversine_km(lat, lon, centre["lat"], centre["lon"])
                if distance <= args.radius_km:
                    candidates.append((distance, city))
            if not candidates:
                continue
            distance, city = min(candidates)
            venue_to_city[venue] = city
            poi_categories[city][category] += 1
            poi_rows[city].append((venue, lat, lon, category, distance))

    for city, rows in poi_rows.items():
        path = output / f"{city.replace(' ', '_')}_pois.tsv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["venue_id", "latitude", "longitude", "category", "centre_distance_km"])
            writer.writerows(rows)

    user_counts = {city: Counter() for city in args.cities}
    poi_counts = {city: Counter() for city in args.cities}
    event_counts = Counter()
    writers = {}
    handles = []
    try:
        for city in args.cities:
            path = output / f"{city.replace(' ', '_')}_checkins.tsv"
            handle = path.open("w", encoding="utf-8", newline="")
            handles.append(handle)
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["user_id", "venue_id", "utc_time", "timezone_offset_minutes"])
            writers[city] = writer
        with (raw / "dataset_TIST2015_Checkins.txt").open(encoding="utf-8") as source:
            for row in csv.reader(source, delimiter="\t"):
                if len(row) != 4:
                    continue
                user, venue, _, _ = row
                city = venue_to_city.get(venue)
                if city is None:
                    continue
                writers[city].writerow(row)
                event_counts[city] += 1
                user_counts[city][user] += 1
                poi_counts[city][venue] += 1
    finally:
        for handle in handles:
            handle.close()

    result = {
        "source": "Foursquare TIST2015",
        "assignment": {
            "rule": "matching country and nearest requested city centre",
            "radius_km": args.radius_km,
        },
        "cities": {},
    }
    for city in args.cities:
        users = user_counts[city]
        pois = poi_counts[city]
        result["cities"][city] = {
            **centres[city],
            "assigned_pois": len(poi_rows[city]),
            "observed_pois": len(pois),
            "checkins": event_counts[city],
            "users": len(users),
            "users_ge_5_checkins": sum(value >= 5 for value in users.values()),
            "users_ge_10_checkins": sum(value >= 10 for value in users.values()),
            "pois_ge_5_checkins": sum(value >= 5 for value in pois.values()),
            "pois_ge_10_checkins": sum(value >= 10 for value in pois.values()),
            "top_categories_by_poi_count": poi_categories[city].most_common(10),
        }
    (output / "city_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
