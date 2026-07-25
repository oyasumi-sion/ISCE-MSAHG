"""Collect Tokyo test metrics without changing or recomputing them."""

import argparse
import json
from pathlib import Path


RUNS = [
    ("MSAHG", "MSAHG"),
    ("DeepMove", "DeepMove"),
    ("DCHL", "DCHL"),
    ("State only", "ISCE_v2_state_only"),
    ("ISCE-v2 w/o soft scenes", "ISCE_v2_no_scenes"),
    ("ISCE-MSAHG v2", "ISCE_v2"),
]
METRICS = ["Acc@1", "Acc@5", "Acc@10", "Acc@20", "MRR"]


def find_metric(payload, aliases):
    for key in aliases:
        if key in payload:
            return float(payload[key])
    for value in payload.values():
        if isinstance(value, dict):
            found = find_metric(value, aliases)
            if found is not None:
                return found
    return None


ALIASES = {
    "Acc@1": ["Acc@1", "acc@1", "acc1", "Rec1", "Recall@1", "recall@1"],
    "Acc@5": ["Acc@5", "acc@5", "acc5", "Rec5", "Recall@5", "recall@5"],
    "Acc@10": ["Acc@10", "acc@10", "acc10", "Rec10", "Recall@10", "recall@10"],
    "Acc@20": ["Acc@20", "acc@20", "acc20", "Rec20", "Recall@20", "recall@20"],
    "MRR": ["MRR", "mrr"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    rows = []
    for label, dirname in RUNS:
        result_file = args.output_root / dirname / "test_results.json"
        if not result_file.exists():
            raise FileNotFoundError(result_file)
        payload = json.loads(result_file.read_text(encoding="utf-8"))
        macro = payload.get("macro_over_six_overlapping_groups")
        if not isinstance(macro, dict):
            raise KeyError(
                f"{result_file}: missing macro_over_six_overlapping_groups")
        metrics = {name: find_metric(macro, ALIASES[name]) for name in METRICS}
        if any(value is None for value in metrics.values()):
            missing = [key for key, value in metrics.items() if value is None]
            raise KeyError(f"{result_file}: missing metrics {missing}")
        rows.append((label, metrics, result_file))

    lines = [
        f"# {args.dataset} results (seed 2023)",
        "",
        "All entries below are copied from each run's immutable "
        "`test_results.json`; Acc@K is the single-label Top-K hit rate.",
        "",
        "| Method | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, metrics, _ in rows:
        values = " | ".join(f"{metrics[name]:.4f}" for name in METRICS)
        lines.append(f"| {label} | {values} |")
    lines.extend(["", "## Provenance", ""])
    for label, _metrics, result_file in rows:
        lines.append(f"- {label}: `{result_file}`")

    destination = args.output_root / "TOKYO_results.md"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
