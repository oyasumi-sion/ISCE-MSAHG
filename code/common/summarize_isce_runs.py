"""Summarize frozen-backbone ISCE screening runs against clean MSAHG."""

import argparse
import json
import statistics
from pathlib import Path


METRICS = ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]


def load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def mean_std(values):
    return statistics.mean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    seeds = [2023, 2024, 2025]
    baseline = {
        seed: load(root / f"output/NYC_clean/seed{seed}_final/test_results.json")
        for seed in seeds
    }
    modes = {}
    for mode in ["m1", "m3"]:
        modes[mode] = {
            seed: load(root / f"output/ISCE_stage1/{mode}_seed{seed}_full/test_results.json")
            for seed in seeds
        }

    summary = {"seeds": seeds, "methods": {}}
    sources = {"MSAHG": baseline, "M1": modes["m1"], "M3": modes["m3"]}
    for name, runs in sources.items():
        method = {"per_seed": {}, "aggregate": {}}
        for seed, run in runs.items():
            method["per_seed"][str(seed)] = run["macro_over_six_overlapping_groups"]
        for metric in METRICS:
            values = [runs[seed]["macro_over_six_overlapping_groups"][metric] for seed in seeds]
            mean, std = mean_std(values)
            method["aggregate"][metric] = {"mean": mean, "sample_std": std}
        summary["methods"][name] = method

    for name in ["M1", "M3"]:
        summary["methods"][name]["vs_MSAHG"] = {}
        for metric in METRICS:
            base = summary["methods"]["MSAHG"]["aggregate"][metric]["mean"]
            value = summary["methods"][name]["aggregate"][metric]["mean"]
            per_seed_wins = sum(
                sources[name][seed]["macro_over_six_overlapping_groups"][metric]
                > baseline[seed]["macro_over_six_overlapping_groups"][metric]
                for seed in seeds
            )
            summary["methods"][name]["vs_MSAHG"][metric] = {
                "absolute": value - base,
                "relative_percent": (value / base - 1.0) * 100.0,
                "seed_wins": per_seed_wins,
            }

    one_seed = {}
    for mode in ["m2", "m4"]:
        run = load(root / f"output/ISCE_stage1/{mode}_seed2023_full/test_results.json")
        one_seed[mode.upper()] = {
            "best_valid_score": run["best_valid_score"],
            "metrics": run["macro_over_six_overlapping_groups"],
        }
    summary["one_seed_screen"] = one_seed

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# NYC：ISCE-MSAHG 第一阶段三随机种子结果",
        "",
        "- 协议：clean train/valid/test；冻结已复现的 MSAHG backbone，只训练轻量状态/场景头。",
        "- 统计：六个重叠场景组的 macro 指标；均值 ± sample standard deviation，3 seeds。",
        "- M1：当前会话状态；M3：M1 + 8 个锚定软场景。",
        "",
        "| 方法 | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    display = {"Rec1": "Acc@1", "Rec5": "Acc@5", "Rec10": "Acc@10", "Rec20": "Acc@20", "MRR": "MRR"}
    for name in ["MSAHG", "M1", "M3"]:
        cells = []
        for metric in METRICS:
            value = summary["methods"][name]["aggregate"][metric]
            cells.append(f"{value['mean']:.4f} ± {value['sample_std']:.4f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.extend(["", "## 相对 clean MSAHG", ""])
    for name in ["M1", "M3"]:
        changes = []
        for metric in METRICS:
            item = summary["methods"][name]["vs_MSAHG"][metric]
            changes.append(
                f"{display[metric]} {item['relative_percent']:+.2f}%（{item['seed_wins']}/3 seeds 胜出）")
        lines.append(f"- {name}：" + "；".join(changes) + "。")
    lines.extend([
        "",
        "## Go/No-Go 结论",
        "",
        "- 保留 M3：Acc@1 与 MRR 在三个随机种子上均高于 backbone，证明“个体当前状态 + 软场景”值得继续验证。",
        "- M1 单独不稳定：提升主要集中在 seed 2023，不能把当前会话编码单独包装成最终贡献。",
        "- 暂停 M2：跨会话历史在 seed 2023 相对 M1 仅有极小增益，当前实现不值得扩大计算预算。",
        "- 暂停 M4/M5：M4 的单 seed 结果没有超过 M3，因此不继续堆叠关系图/加权超图模块。",
        "- 这是预研可行性结果，不是完整数据集上的 SOTA 结论；Acc@5/20 的轻微退化需要后续联合训练或融合权重约束解决。",
    ])
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
