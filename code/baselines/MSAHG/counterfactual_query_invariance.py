"""Counterfactual test for MSAHG's current-query invariance.

For each pair of consecutive, distinct histories from the same user and the
same scenario task, keep the base query identity/label fixed and replace only
its current-history fields with the donor history.  A query-aware model should
generally change its scores; the released MSAHG forward pass does not read
those fields.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
sys.path.insert(0, str(CODE_ROOT / "common"))

from dataset import collate_fn_single
from model_devide import MSAHG
from run_clean import load_checkpoint, make_dataset


TASK_NAMES = {
    ("User", 0): "Local",
    ("User", 1): "Tourist",
    ("Time", 0): "Weekday",
    ("Time", 1): "Weekend",
    ("POI", 0): "Downtown",
    ("POI", 1): "Suburban",
}
QUERY_FIELDS = (
    "user_seq", "time_seq", "user_seq_len", "user_seq_mask",
    "last_time", "poi_group",
)


def load_args(run_dir, device_id):
    config = json.loads((run_dir / "run_config.json").read_text())
    config["device"] = torch.device(
        f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    return SimpleNamespace(**config)


def build_pairs(dataset, task):
    """Return adjacent real-query pairs sharing user and scenario task."""
    by_user = defaultdict(list)
    keys = list(dataset.users_trajs_dict.keys())
    for index in dataset.samples[task]:
        user = int(dataset.users_trajs_dict[keys[index]][0])
        by_user[user].append(index)

    pairs = []
    for user, indices in by_user.items():
        for base_index, donor_index in zip(indices[:-1], indices[1:]):
            base_key, donor_key = keys[base_index], keys[donor_index]
            base_seq = tuple(dataset.users_trajs_dict[base_key][1])
            donor_seq = tuple(dataset.users_trajs_dict[donor_key][1])
            base_time = tuple(dataset.users_traj_time_dict[base_key][1])
            donor_time = tuple(dataset.users_traj_time_dict[donor_key][1])
            if base_seq == donor_seq and base_time == donor_time:
                continue
            pairs.append({
                "user": user,
                "base_index": base_index,
                "donor_index": donor_index,
                "base_key": base_key,
                "donor_key": donor_key,
                "base_label": int(dataset.users_trajs_labels_dict[base_key]),
                "donor_label": int(dataset.users_trajs_labels_dict[donor_key]),
                "base_length": len(base_seq),
                "donor_length": len(donor_seq),
                "base_last_poi": int(base_seq[-1]),
                "donor_last_poi": int(donor_seq[-1]),
                "base_last_time": int(base_time[-1]),
                "donor_last_time": int(donor_time[-1]),
            })
    return pairs, len(by_user)


def counterfactual_item(dataset, pair):
    base = dataset[pair["base_index"]]
    donor = dataset[pair["donor_index"]]
    changed = dict(base)
    for field in QUERY_FIELDS:
        changed[field] = donor[field]
    # Identity, coarse task and supervision remain those of the base query.
    changed["user_idx"] = base["user_idx"]
    changed["group"] = base["group"]
    changed["label"] = base["label"]
    changed["time_label"] = base["time_label"]
    return base, changed


def analyse_task(model, graph_dataset, query_dataset, task_index, task,
                 pair_batch_size, example_limit):
    pairs, context_count = build_pairs(query_dataset, task)
    if not pairs:
        raise RuntimeError(f"no counterfactual pairs for task {task_index}")

    max_deltas = []
    mean_deltas = []
    jaccards = []
    js_values = []
    top10_equal = []
    examples = []

    for start in range(0, len(pairs), pair_batch_size):
        pair_batch = pairs[start:start + pair_batch_size]
        items = []
        for pair in pair_batch:
            base, changed = counterfactual_item(query_dataset, pair)
            items.extend([base, changed])
        batch = collate_fn_single(items)
        with torch.no_grad():
            logits, _, _ = model(graph_dataset, batch, task_index)

        base_logits = logits[0::2]
        changed_logits = logits[1::2]
        delta = (base_logits - changed_logits).abs()
        max_deltas.extend(delta.amax(dim=1).detach().cpu().tolist())
        mean_deltas.extend(delta.mean(dim=1).detach().cpu().tolist())

        base_top10 = torch.topk(base_logits, k=10, dim=1).indices
        changed_top10 = torch.topk(changed_logits, k=10, dim=1).indices
        for row_a, row_b in zip(base_top10.cpu().tolist(), changed_top10.cpu().tolist()):
            set_a, set_b = set(row_a), set(row_b)
            jaccards.append(len(set_a & set_b) / len(set_a | set_b))
            top10_equal.append(row_a == row_b)

        log_p = F.log_softmax(base_logits, dim=1)
        log_q = F.log_softmax(changed_logits, dim=1)
        p, q = log_p.exp(), log_q.exp()
        m = 0.5 * (p + q)
        log_m = torch.log(m.clamp_min(torch.finfo(m.dtype).tiny))
        js = 0.5 * (
            (p * (log_p - log_m)).sum(dim=1)
            + (q * (log_q - log_m)).sum(dim=1)
        )
        js_values.extend(js.clamp_min(0).detach().cpu().tolist())

        if len(examples) < example_limit:
            needed = example_limit - len(examples)
            for pair, top10_a, top10_b, pair_delta in zip(
                    pair_batch[:needed], base_top10[:needed].cpu().tolist(),
                    changed_top10[:needed].cpu().tolist(),
                    delta.amax(dim=1)[:needed].cpu().tolist()):
                examples.append({
                    **pair,
                    "base_top10": top10_a,
                    "counterfactual_top10": top10_b,
                    "max_abs_logit_delta": pair_delta,
                })

    different_targets = sum(pair["base_label"] != pair["donor_label"] for pair in pairs)
    different_last_pois = sum(
        pair["base_last_poi"] != pair["donor_last_poi"] for pair in pairs)
    return {
        "pairs": len(pairs),
        "unique_user_task_contexts": context_count,
        "different_real_targets_rate": different_targets / len(pairs),
        "different_last_poi_rate": different_last_pois / len(pairs),
        "max_abs_logit_delta": float(max(max_deltas)),
        "mean_pair_max_abs_logit_delta": float(np.mean(max_deltas)),
        "mean_abs_logit_delta": float(np.mean(mean_deltas)),
        "top10_exact_match_rate": float(np.mean(top10_equal)),
        "mean_top10_jaccard": float(np.mean(jaccards)),
        "mean_js_divergence": float(np.mean(js_values)),
        "examples": examples,
    }


def run_seed(run_dir, device_id, pair_batch_size, example_limit):
    args = load_args(run_dir, device_id)
    data_dir = Path(args.data_dir)
    num_users, num_pois, padding_idx = 159, 6870, 6871
    train_datasets = {}
    test_datasets = {}
    for group_mode in args.divide_group:
        train_datasets[group_mode] = make_dataset(
            args, data_dir, "train", group_mode, num_users, num_pois,
            padding_idx, build_graphs=True)
        test_datasets[group_mode] = make_dataset(
            args, data_dir, "test", group_mode, num_users, num_pois,
            padding_idx, build_graphs=False)

    model = MSAHG(num_users, num_pois, args, args.device).to(args.device)
    checkpoint = load_checkpoint(model, run_dir / "NYC.pt", args.device)
    model.eval()
    result = {
        "seed": args.seed,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "changed_fields": list(QUERY_FIELDS),
        "fixed_fields": ["user_idx", "group", "label", "time_label"],
        "tasks": {},
    }
    task_index = 0
    for group_mode, group_num in args.divide_group.items():
        result["tasks"][group_mode] = {}
        for task in range(group_num):
            task_result = analyse_task(
                model, train_datasets[group_mode], test_datasets[group_mode],
                task_index, task, pair_batch_size, example_limit)
            task_result["name"] = TASK_NAMES[(group_mode, task)]
            result["tasks"][group_mode][str(task)] = task_result
            task_index += 1
    return result


def aggregate(seed_results):
    output = {
        "experiment": "same-user same-scenario history-only counterfactual",
        "seeds": [item["seed"] for item in seed_results],
        "changed_fields": list(QUERY_FIELDS),
        "groups": {},
    }
    metrics = [
        "different_real_targets_rate", "different_last_poi_rate",
        "max_abs_logit_delta", "mean_pair_max_abs_logit_delta",
        "mean_abs_logit_delta", "top10_exact_match_rate",
        "mean_top10_jaccard", "mean_js_divergence",
    ]
    for group_mode in ["User", "Time", "POI"]:
        output["groups"][group_mode] = {}
        for task in ["0", "1"]:
            rows = [item["tasks"][group_mode][task] for item in seed_results]
            if len({row["pairs"] for row in rows}) != 1:
                raise RuntimeError("pair count differs across seeds")
            output["groups"][group_mode][task] = {
                "name": rows[0]["name"],
                "pairs": rows[0]["pairs"],
                "unique_user_task_contexts": rows[0]["unique_user_task_contexts"],
                **{
                    metric: {
                        "mean": float(np.mean([row[metric] for row in rows])),
                        "std": float(np.std([row[metric] for row in rows], ddof=1)),
                    }
                    for metric in metrics
                },
                "example_seed2023": rows[0]["examples"][0],
            }
    all_rows = [
        output["groups"][mode][task]
        for mode in ["User", "Time", "POI"] for task in ["0", "1"]
    ]
    total_pairs = sum(row["pairs"] for row in all_rows)
    output["total_pairs_per_seed"] = total_pairs
    for metric in metrics:
        output[f"weighted_{metric}"] = sum(
            row["pairs"] * row[metric]["mean"] for row in all_rows
        ) / total_pairs
    output["global_max_abs_logit_delta"] = max(
        row["max_abs_logit_delta"]["mean"] for row in all_rows)
    return output


def render_markdown(result):
    lines = [
        "# MSAHG query-invariance 反事实实验",
        "",
        "## 设计",
        "",
        "在同一用户、同一场景任务内，将真实查询的当前轨迹与时间序列替换为该用户另一条不同历史；用户 ID、粗粒度场景任务和监督标签保持不变。三个正式 baseline checkpoint 分别测试，训练图和模型参数完全冻结。",
        "",
        f"每个 seed 共构造 **{result['total_pairs_per_seed']}** 个反事实对。改变字段：`user_seq`、`time_seq`、长度/mask、`last_time`、`poi_group`。",
        "",
        "## 结果（3 seeds）",
        "",
        "| View | Group | Pairs | 真实目标不同 | Last POI 不同 | max abs(Δlogit) | Top-10 完全相同 | Top-10 Jaccard | JS divergence |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ["User", "Time", "POI"]:
        for task in ["0", "1"]:
            row = result["groups"][mode][task]
            lines.append(
                f"| {mode} | {row['name']} | {row['pairs']} | "
                f"{row['different_real_targets_rate']['mean']:.1%} | "
                f"{row['different_last_poi_rate']['mean']:.1%} | "
                f"{row['max_abs_logit_delta']['mean']:.3e} | "
                f"{row['top10_exact_match_rate']['mean']:.1%} | "
                f"{row['mean_top10_jaccard']['mean']:.4f} | "
                f"{row['mean_js_divergence']['mean']:.3e} |")
    lines.extend([
        "",
        "## 结论",
        "",
        f"- 三个 checkpoint、每个 seed 的 {result['total_pairs_per_seed']} 个反事实对中，Top-10 保持率为 **{result['weighted_top10_exact_match_rate']:.1%}**。",
        f"- 其中 **{result['weighted_different_real_targets_rate']:.1%}** 的真实相邻查询具有不同目标 POI，**{result['weighted_different_last_poi_rate']:.1%}** 具有不同 Last POI。",
        f"- 加权 Top-10 Jaccard 为 **{result['weighted_mean_top10_jaccard']:.4f}**，全局最大 logit 变化为 **{result['global_max_abs_logit_delta']:.3e}**，JS divergence 为 **{result['weighted_mean_js_divergence']:.3e}**。",
        "- 这不是训练不足造成的偶然现象，而是前向结构决定的：最终打分只使用用户 ID 对应的四视图结构表示和粗场景分支，没有读取当前轨迹张量。",
        "- 因此，同一用户和同一场景下，即使当前轨迹、最后 POI 与时间序列变化，MSAHG 仍返回完全相同的排序。这为 trajectory-query conditioning 提供了直接实验动机。",
        "",
        "## 使用边界",
        "",
        "实验验证的是本地官方架构/clean checkpoint 的查询不变性，不应扩张为“所有多场景超图方法都忽略轨迹”。后续改进必须在相同反事实集上显著降低 Top-10 保持率，同时提升正常 test 指标，避免仅制造无意义的输出扰动。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--pair-batch-size", type=int, default=32)
    parser.add_argument("--example-limit", type=int, default=2)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []
    for run_dir in args.run_dirs:
        result = run_seed(
            run_dir.resolve(), args.device_id, args.pair_batch_size,
            args.example_limit)
        seed_results.append(result)
        (args.output_dir / f"seed{result['seed']}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    summary = aggregate(seed_results)
    (args.output_dir / "query_invariance_3seed.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "query_invariance_3seed.md").write_text(
        render_markdown(summary), encoding="utf-8")
    print(json.dumps({
        "seeds": summary["seeds"],
        "total_pairs_per_seed": summary["total_pairs_per_seed"],
        "weighted_max_abs_logit_delta": summary["weighted_max_abs_logit_delta"],
        "weighted_top10_exact_match_rate": summary["weighted_top10_exact_match_rate"],
        "weighted_mean_top10_jaccard": summary["weighted_mean_top10_jaccard"],
        "weighted_mean_js_divergence": summary["weighted_mean_js_divergence"],
    }, indent=2))


if __name__ == "__main__":
    main()
