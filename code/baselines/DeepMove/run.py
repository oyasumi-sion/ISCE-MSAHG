"""Train DeepMove under the shared chronological evaluation protocol."""

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
COMMON_ROOT = CODE_ROOT / "common"
MSAHG_ROOT = CODE_ROOT / "baselines" / "MSAHG"
sys.path.insert(0, str(COMMON_ROOT))
sys.path.insert(0, str(MSAHG_ROOT))

from dataset import POIDataset, collate_fn_single  # noqa: E402
from run_clean import dataset_dimensions  # noqa: E402
from train_nash import eval_clean  # noqa: E402
from model import DeepMove  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--deviceID", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--poi_dim", type=int, default=100)
    parser.add_argument("--time_dim", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=300)
    parser.add_argument("--user_dim", type=int, default=30)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--selection_metric", choices=["top1_mrr", "balanced"],
        default="top1_mrr")
    parser.add_argument("--max_history_len", type=int, default=200)
    parser.add_argument("--distance_threshold", type=float, default=2.5)
    parser.add_argument("--keep_rate", type=float, default=1.0)
    parser.add_argument("--keep_rate_poi", type=float, default=1.0)
    parser.add_argument(
        "--divide_group", default='{"User": 2, "Time": 2, "POI": 2}')
    return parser.parse_args()


def configure_logging(save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=save_dir / "log_training.txt", filemode="w")
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(
        "%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger("").addHandler(console)


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_dataset(args, data_dir, split, group, num_users, num_pois):
    prefixes = [] if split == "train" else ["train"]
    if split == "test":
        prefixes.append("valid")
    return POIDataset(
        data_filename=str(data_dir / f"{split}.pkl"),
        data_time_filename=str(data_dir / f"{split}_time.pkl"),
        data_poitime_filename=str(data_dir / f"{split}_poi_time.pkl"),
        pois_coos_filename=str(data_dir / f"{split}_poi.pkl"),
        group_filename=str(data_dir / "user_group.pkl"),
        last_poi_group_filename=str(data_dir / f"{split}_city_tag.pkl"),
        divide_group=group, num_users=num_users, num_pois=num_pois,
        padding_idx=num_pois, args=args, device=args.device,
        build_graphs=False,
        history_prefixes=[str(data_dir / name) for name in prefixes])


def make_eval_loaders(args, datasets):
    return {
        group: {
            task: DataLoader(
                Subset(dataset, indices), batch_size=args.eval_batch_size,
                shuffle=False, num_workers=0, collate_fn=collate_fn_single)
            for task, indices in dataset.samples.items()}
        for group, dataset in datasets.items()}


def macro_metrics(results):
    return {
        metric: float(np.mean([
            task[metric] for group in results.values()
            for task in group.values()]))
        for metric in ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]}


def selection_score(metrics, mode):
    if mode == "balanced":
        return sum(metrics.values())
    return (
        2.0 * metrics["Rec1"] + metrics["MRR"]
        + 0.25 * metrics["Rec5"] + 0.10 * metrics["Rec10"])


def train_epoch(args, model, loader, criterion, optimizer):
    model.train()
    losses = []
    for step, batch in enumerate(loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        scores, _, _ = model(None, batch)
        loss = criterion(scores, batch["label"].to(args.device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.item()))
    if not losses:
        raise RuntimeError("training loader produced zero batches")
    return float(np.mean(losses)), len(losses)


def main():
    args = parse_args()
    args.divide_group = json.loads(args.divide_group)
    args.device = torch.device(
        f"cuda:{args.deviceID}" if torch.cuda.is_available() else "cpu")
    data_dir, save_dir = Path(args.data_dir).resolve(), Path(args.save_dir).resolve()
    configure_logging(save_dir)
    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    num_users, num_pois = dataset_dimensions(data_dir)
    train_dataset = make_dataset(
        args, data_dir, "train", "POI", num_users, num_pois)
    graph_datasets = {group: train_dataset for group in args.divide_group}
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_fn_single)
    valid_datasets = {group: make_dataset(
        args, data_dir, "valid", group, num_users, num_pois)
        for group in args.divide_group}
    valid_loaders = make_eval_loaders(args, valid_datasets)

    model = DeepMove(
        num_users, num_pois, loc_emb_size=args.poi_dim,
        tim_emb_size=args.time_dim, hidden_size=args.hidden_dim,
        uid_emb_size=args.user_dim,
        dropout=args.dropout).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.NLLLoss().to(args.device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("DeepMove seed=%d device=%s users=%d pois=%d params=%d",
                 args.seed, args.device, num_users, num_pois, trainable)

    config = vars(args).copy()
    config["device"], config["trainable_parameters"] = str(args.device), trainable
    config["upstream"] = {
        "repository": "https://github.com/vonfeng/DeepMove",
        "commit": "6a969a430e177e87004ca39bea4adba93072bcad",
        "model": "TrajPreAttnAvgLongUser",
    }
    config["source_sha256"] = {
        "runner": sha256_file(Path(__file__)),
        "model": sha256_file(Path(__file__).with_name("model.py")),
    }
    manifest = data_dir / "split_manifest.json"
    if manifest.exists():
        config["source_sha256"]["split_manifest"] = sha256_file(manifest)
    (save_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checkpoint = save_dir / "DeepMove.pt"
    best_score, best_epoch, stale, history = float("-inf"), -1, 0, []
    started = time.time()
    for epoch in range(args.num_epochs):
        epoch_started = time.time()
        loss, steps = train_epoch(args, model, train_loader, criterion, optimizer)
        valid = eval_clean(
            args, model, graph_datasets, valid_loaders, [1, 5, 10, 20])
        macro = macro_metrics(valid)
        score = selection_score(macro, args.selection_metric)
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({"epoch": epoch, "model_dict": model.state_dict(),
                        "valid_score": score}, checkpoint)
        else:
            stale += 1
        history.append({
            "epoch": epoch, "loss": loss, "steps": steps,
            "valid_score": score, "valid_macro": macro,
            "improved": improved, "seconds": time.time() - epoch_started})
        logging.info("Epoch=%d loss=%.6f valid=%s improved=%s stale=%d",
                     epoch, loss, macro, improved, stale)
        if stale > args.patience:
            break
    (save_dir / "validation_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8")

    best = torch.load(checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(best["model_dict"])
    test_datasets = {group: make_dataset(
        args, data_dir, "test", group, num_users, num_pois)
        for group in args.divide_group}
    test = eval_clean(
        args, model, graph_datasets, make_eval_loaders(args, test_datasets),
        [1, 5, 10, 20])
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    summary = {
        "method": "DeepMove",
        "seed": args.seed,
        "protocol": "clean_chronological_history_valid_select_test_once",
        "upstream": config["upstream"],
        "source_sha256": config["source_sha256"],
        "best_epoch": best_epoch, "best_valid_score": best_score,
        "trainable_parameters": trainable,
        "peak_memory_allocated_bytes": peak, "test": test,
        "macro_over_six_overlapping_groups": macro_metrics(test),
        "wall_seconds": time.time() - started}
    (save_dir / "test_results.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logging.info("Test macro=%s peak=%.3fGB wall=%.1fmin",
                 summary["macro_over_six_overlapping_groups"],
                 peak / 1024 ** 3, summary["wall_seconds"] / 60.0)


if __name__ == "__main__":
    main()
