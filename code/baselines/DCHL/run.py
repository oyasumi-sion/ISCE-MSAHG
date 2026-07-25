"""Run DCHL under the shared leakage-free evaluation protocol."""

import argparse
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
from model import DCHL  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--deviceID", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--lambda_cl", type=float, default=0.1)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--distance_threshold", type=float, default=2.5)
    parser.add_argument("--num_mv_layers", type=int, default=3)
    parser.add_argument("--num_geo_layers", type=int, default=3)
    parser.add_argument("--num_di_layers", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--keep_rate", type=float, default=1.0)
    parser.add_argument("--keep_rate_poi", type=float, default=1.0)
    parser.add_argument("--max_history_len", type=int, default=200)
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


def make_dataset(args, data_dir, split, group_mode, num_users, num_pois,
                 build_graphs):
    prefixes = []
    if split == "valid":
        prefixes = ["train"]
    elif split == "test":
        prefixes = ["train", "valid"]
    return POIDataset(
        data_filename=str(data_dir / f"{split}.pkl"),
        data_time_filename=str(data_dir / f"{split}_time.pkl"),
        data_poitime_filename=str(data_dir / f"{split}_poi_time.pkl"),
        pois_coos_filename=str(data_dir / f"{split}_poi.pkl"),
        group_filename=str(data_dir / "user_group.pkl"),
        last_poi_group_filename=str(data_dir / f"{split}_city_tag.pkl"),
        divide_group=group_mode, num_users=num_users, num_pois=num_pois,
        padding_idx=num_pois, args=args, device=args.device,
        build_graphs=build_graphs,
        history_prefixes=[str(data_dir / name) for name in prefixes])


def make_eval_loaders(args, datasets):
    loaders = {}
    for group_mode, dataset in datasets.items():
        loaders[group_mode] = {}
        for task, indices in dataset.samples.items():
            loaders[group_mode][task] = DataLoader(
                Subset(dataset, indices), batch_size=args.eval_batch_size,
                shuffle=False, num_workers=0, collate_fn=collate_fn_single)
    return loaders


def macro_metrics(results):
    return {
        metric: float(np.mean([
            task_result[metric]
            for group_result in results.values()
            for task_result in group_result.values()]))
        for metric in ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]}


def selection_score(results):
    macro = macro_metrics(results)
    return macro["Rec1"] + 4.0 * macro["Rec20"]


def train_epoch(args, model, dataset, loader, criterion, optimizer):
    model.train()
    losses = []
    for step, batch in enumerate(loader):
        if args.max_train_batches and step >= args.max_train_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        scores, user_cl, poi_cl = model(dataset, batch)
        rec_loss = criterion(scores, batch["label"].to(args.device))
        loss = rec_loss + args.lambda_cl * (user_cl + poi_cl)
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
    data_dir = Path(args.data_dir).resolve()
    save_dir = Path(args.save_dir).resolve()
    configure_logging(save_dir)
    seed_everything(args.seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    num_users, num_pois = dataset_dimensions(data_dir)
    # POI view leaves the user-POI, transition and geographic graphs global;
    # DCHL itself is scenario-agnostic, so the same train-only graph is used
    # for every evaluation group.
    train_dataset = make_dataset(
        args, data_dir, "train", "POI", num_users, num_pois, True)
    graph_datasets = {group: train_dataset for group in args.divide_group}
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_fn_single)
    valid_datasets = {
        group: make_dataset(
            args, data_dir, "valid", group, num_users, num_pois, False)
        for group in args.divide_group}
    valid_loaders = make_eval_loaders(args, valid_datasets)

    model = DCHL(num_users, num_pois, args, args.device).to(args.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss().to(args.device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(
        "DCHL seed=%d device=%s users=%d pois=%d parameters=%d",
        args.seed, args.device, num_users, num_pois, trainable)

    config = vars(args).copy()
    config["device"] = str(args.device)
    config["trainable_parameters"] = trainable
    (save_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    best_score = float("-inf")
    best_epoch = -1
    stale = 0
    history = []
    checkpoint = save_dir / "DCHL.pt"
    started = time.time()
    for epoch in range(args.num_epochs):
        epoch_started = time.time()
        loss, steps = train_epoch(
            args, model, train_dataset, train_loader, criterion, optimizer)
        valid = eval_clean(
            args, model, graph_datasets, valid_loaders, [1, 5, 10, 20])
        score = selection_score(valid)
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            torch.save({"epoch": epoch, "model_dict": model.state_dict(),
                        "valid_score": score}, checkpoint)
        else:
            stale += 1
        record = {
            "epoch": epoch, "loss": loss, "steps": steps,
            "valid_score": score, "valid_macro": macro_metrics(valid),
            "improved": improved, "seconds": time.time() - epoch_started}
        history.append(record)
        logging.info("Epoch=%d loss=%.6f valid=%s improved=%s stale=%d",
                     epoch, loss, record["valid_macro"], improved, stale)
        if stale > args.patience:
            break
    (save_dir / "validation_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8")

    best = torch.load(checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(best["model_dict"])
    test_datasets = {
        group: make_dataset(
            args, data_dir, "test", group, num_users, num_pois, False)
        for group in args.divide_group}
    test_loaders = make_eval_loaders(args, test_datasets)
    test = eval_clean(
        args, model, graph_datasets, test_loaders, [1, 5, 10, 20])
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    summary = {
        "method": "DCHL", "protocol": "clean_train_graph_valid_select_test_once",
        "seed": args.seed, "best_epoch": best_epoch,
        "best_valid_score": best_score, "trainable_parameters": trainable,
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
