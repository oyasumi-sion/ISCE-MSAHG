"""Aggregate protocol-clean MSAHG runs into JSON and Markdown."""

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]
GROUP_NAMES = {
    ("User", 0): "Local",
    ("User", 1): "Tourist",
    ("Time", 0): "Weekday",
    ("Time", 1): "Weekend",
    ("POI", 0): "Downtown",
    ("POI", 1): "Suburban",
}


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()

    runs = []
    for run_dir in args.run_dirs:
        with (run_dir / "test_results.json").open(encoding="utf-8") as handle:
            runs.append(json.load(handle))
    seeds = [run["seed"] for run in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate seeds")
    if not all(run["protocol"] == "clean_train_valid_test" for run in runs):
        raise ValueError("mixed protocols")
    if not all(run["aps_enabled"] is False for run in runs):
        raise ValueError("mixed APS settings")
    if not all(run["task_groups"] == {} for run in runs):
        raise ValueError("unexpected task-specific parameters")

    aggregate = {}
    for group_mode, group_num in {"User": 2, "Time": 2, "POI": 2}.items():
        aggregate[group_mode] = {}
        for task in range(group_num):
            task_key = str(task)
            counts = [run["test"][group_mode][task_key]["count"] for run in runs]
            if len(set(counts)) != 1:
                raise ValueError(f"query-count mismatch for {group_mode}/{task}")
            aggregate[group_mode][task_key] = {
                "name": GROUP_NAMES[(group_mode, task)],
                "count": counts[0],
                **{
                    metric: mean_std([
                        run["test"][group_mode][task_key][metric] for run in runs
                    ])
                    for metric in METRICS
                },
            }

    macro = {
        metric: mean_std([
            run["macro_over_six_overlapping_groups"][metric] for run in runs
        ])
        for metric in METRICS
    }
    result = {
        "protocol": "clean_train_valid_test",
        "seeds": seeds,
        "best_epochs": [run["best_epoch"] for run in runs],
        "wall_minutes": [run["wall_seconds"] / 60.0 for run in runs],
        "aps_enabled": False,
        "aps_reason": runs[0]["aps_reason"],
        "groups": aggregate,
        "macro_over_six_overlapping_groups": macro,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# NYC clean MSAHG baseline（3 seeds）",
        "",
        "## 协议",
        "",
        "- 用户内时序切分：官方 train 的最后 `ceil(20%)` 会话作为 valid；官方 test 原样封存。",
        "- 规模：train 1874、valid 544、test 943，用户数 159。",
        "- 所有交互/转移超图只由 clean train 构建；valid 只选 checkpoint；test 只运行一次。",
        "- valid/test 确定性全量遍历，无 `BalancedSampler`，每个场景视图均覆盖全部 943 条 test 查询。",
        f"- seeds：{', '.join(map(str, seeds))}；最佳 epoch：{result['best_epochs']}。",
        f"- APS：关闭。原因：{result['aps_reason']}；三个 checkpoint 的 `task_groups` 均为空。",
        "",
        "## 测试结果",
        "",
        "单标签 next-POI 任务中 Rec@K 等价于 Acc@K。下表为均值 ± 样本标准差。",
        "",
        "| View | Group | N | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group_mode in ["User", "Time", "POI"]:
        for task in ["0", "1"]:
            row = aggregate[group_mode][task]
            formatted = []
            for metric in METRICS:
                value = row[metric]
                formatted.append(f"{value['mean']:.4f} ± {value['std']:.4f}")
            lines.append(
                f"| {group_mode} | {row['name']} | {row['count']} | "
                + " | ".join(formatted) + " |")
    macro_values = [
        f"{macro[metric]['mean']:.4f} ± {macro[metric]['std']:.4f}"
        for metric in METRICS
    ]
    lines.extend([
        "",
        "六组简单宏平均（六组互相重叠，不是全局 micro 指标）：",
        "",
        "| Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR |",
        "|---:|---:|---:|---:|---:|",
        "| " + " | ".join(macro_values) + " |",
        "",
        "## 运行开销",
        "",
        f"单 seed 墙钟时间（分钟）：{', '.join(f'{x:.1f}' for x in result['wall_minutes'])}。",
        "这些数字仅适用于本地 NYC sample 和 RTX 4060 8GB，不能与论文完整 NYC 直接比较。",
        "",
        "## 使用边界",
        "",
        "该结果可作为考核中的规范预研 baseline，但不是论文全量三数据集复现。旧目录中的单 seed 结果使用了 test 选模和随机测试采样，不应与本表混合统计。",
        "",
    ])
    args.markdown_out.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "seeds": seeds,
        "best_epochs": result["best_epochs"],
        "wall_minutes": result["wall_minutes"],
        "macro": macro,
    }, indent=2))


if __name__ == "__main__":
    main()
