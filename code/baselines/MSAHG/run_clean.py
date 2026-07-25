"""Protocol-clean MSAHG runner with an independent validation split."""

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
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
COMMON_ROOT = CODE_ROOT / "common"
sys.path.insert(0, str(COMMON_ROOT))

from dataset import BalancedSampler, POIDataset, collate_fn_4sq, collate_fn_single
from model_devide import MSAHG
from train_nash import eval_clean, train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="NYC")
    parser.add_argument("--data_dir", default="datasets/NYC_clean")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--distance_threshold", type=float, default=2.5)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--deviceID", type=int, default=0)
    parser.add_argument("--lambda_cl", type=float, default=0.1)
    parser.add_argument("--num_mv_layers", type=int, default=3)
    parser.add_argument("--num_geo_layers", type=int, default=3)
    parser.add_argument("--num_di_layers", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--keep_rate", type=float, default=1.0)
    parser.add_argument("--keep_rate_poi", type=float, default=1.0)
    parser.add_argument("--lr-scheduler-factor", type=float, default=0.1)
    parser.add_argument("--save_dir", default="output/NYC_clean/seed2023")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--divide_lr", type=float, default=5e-5)
    parser.add_argument("--finetune_batch_size", type=int, default=20)
    parser.add_argument("--divide_epoch", type=int, default=20)
    parser.add_argument(
        "--divide_group", default='{"User": 2, "Time": 2, "POI": 2}')
    parser.add_argument("--lrdecay", type=float, default=0.75)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--time_embed_dim", type=int, default=32)
    parser.add_argument("--transformer_nhid", type=int, default=1024)
    parser.add_argument("--transformer_nlayers", type=int, default=2)
    parser.add_argument("--transformer_nhead", type=int, default=2)
    parser.add_argument("--transformer_dropout", type=float, default=0.3)
    parser.add_argument("--accu_loss", type=int, default=20)
    parser.add_argument(
        "--aps_mode", choices=["auto", "on", "off"], default="auto",
        help="auto disables APS when the sample has too few batches to trigger it")
    parser.add_argument("--weight_decay", action="store_true")
    return parser.parse_args()


def configure_logging(save_dir):
    save_dir.mkdir(parents=True, exist_ok=True)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filename=save_dir / "log_training.txt",
        filemode="w",
    )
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


def json_safe(value):
    """Recursively convert APS sets and path-like values for audit JSON."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, tuple, list)):
        converted = [json_safe(item) for item in value]
        return sorted(converted) if isinstance(value, set) else converted
    if isinstance(value, Path):
        return str(value)
    return value


def make_dataset(args, data_dir, split, group_mode, num_users, num_pois,
                 padding_idx, build_graphs):
    return POIDataset(
        data_filename=str(data_dir / f"{split}.pkl"),
        data_time_filename=str(data_dir / f"{split}_time.pkl"),
        data_poitime_filename=str(data_dir / f"{split}_poi_time.pkl"),
        pois_coos_filename=str(data_dir / f"{split}_poi.pkl"),
        group_filename=str(data_dir / "user_group.pkl"),
        last_poi_group_filename=str(data_dir / f"{split}_city_tag.pkl"),
        divide_group=group_mode,
        num_users=num_users,
        num_pois=num_pois,
        padding_idx=padding_idx,
        args=args,
        device=args.device,
        build_graphs=build_graphs,
    )


def make_eval_loaders(args, datasets):
    loaders = {}
    for group_mode, dataset in datasets.items():
        flattened = []
        loaders[group_mode] = {}
        for task, indices in dataset.samples.items():
            flattened.extend(indices)
            loaders[group_mode][task] = DataLoader(
                Subset(dataset, indices),
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn_single,
            )
        expected = list(range(len(dataset)))
        if sorted(flattened) != expected:
            raise RuntimeError(f"evaluation coverage failure for {group_mode}")
    return loaders


def selection_score(results):
    return sum(
        task_result["Rec1"] + 4.0 * task_result["Rec20"]
        for group_result in results.values()
        for task_result in group_result.values()
    )


def log_results(prefix, results):
    logging.info("%s results:", prefix)
    for group_mode, group_result in results.items():
        for task, metrics in group_result.items():
            logging.info(
                "%s Group %s: count=%d Rec@1=%.4f Rec@5=%.4f "
                "Rec@10=%.4f Rec@20=%.4f MRR=%.4f",
                group_mode, task, metrics["count"], metrics["Rec1"],
                metrics["Rec5"], metrics["Rec10"], metrics["Rec20"],
                metrics["MRR"],
            )


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    try:
        model.load_state_dict(checkpoint["MSAHG_dict"])
    except RuntimeError:
        model.add_task_specific_params(checkpoint["task_groups"])
        model.load_state_dict(checkpoint["MSAHG_dict"])
    return checkpoint


def dataset_dimensions(data_dir):
    """Read dynamic dimensions while remaining compatible with NYC_clean."""
    manifest_path = data_dir / "split_manifest.json"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if "num_users" in manifest and "num_pois" in manifest:
            return int(manifest["num_users"]), int(manifest["num_pois"])
    import pickle
    with (data_dir / "user_group.pkl").open("rb") as handle:
        num_users = len(pickle.load(handle))
    with (data_dir / "poi.pkl").open("rb") as handle:
        num_pois = len(pickle.load(handle))
    return num_users, num_pois


def main():
    args = parse_args()
    args.divide_group = json.loads(args.divide_group)
    args.device = torch.device(
        f"cuda:{args.deviceID}" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    configure_logging(save_dir)
    seed_everything(args.seed)

    num_users, num_pois = dataset_dimensions(data_dir)
    padding_idx = -1
    logging.info("Protocol: train graphs only; valid selects checkpoint; test runs once")
    logging.info("Seed=%d Device=%s Data=%s", args.seed, args.device, data_dir)

    train_datasets = {}
    valid_datasets = {}
    train_loaders = {}
    for group_mode in args.divide_group:
        train_datasets[group_mode] = make_dataset(
            args, data_dir, "train", group_mode, num_users, num_pois,
            padding_idx, build_graphs=True)
        valid_datasets[group_mode] = make_dataset(
            args, data_dir, "valid", group_mode, num_users, num_pois,
            padding_idx, build_graphs=False)
        train_loaders[group_mode] = DataLoader(
            train_datasets[group_mode],
            batch_size=args.batch_size,
            sampler=BalancedSampler(
                train_datasets[group_mode].samples, args.batch_size),
            num_workers=0,
            collate_fn=lambda batch: collate_fn_4sq(batch, padding_idx),
        )
    valid_loaders = make_eval_loaders(args, valid_datasets)

    available_batches = min(len(loader) for loader in train_loaders.values())
    can_trigger_aps = available_batches > args.accu_loss
    if args.aps_mode == "on" and not can_trigger_aps:
        raise ValueError(
            f"APS needs more than accu_loss={args.accu_loss} batches, "
            f"but the clean sample has only {available_batches}")
    aps_enabled = args.aps_mode == "on" or (
        args.aps_mode == "auto" and can_trigger_aps)
    aps_reason = (
        "enabled" if aps_enabled else
        f"disabled: {available_batches} batches cannot reach accu_loss={args.accu_loss}"
    )
    logging.info("APS %s", aps_reason)

    serializable_args = vars(args).copy()
    serializable_args["device"] = str(args.device)
    serializable_args["available_train_batches"] = available_batches
    serializable_args["aps_enabled"] = aps_enabled
    serializable_args["aps_reason"] = aps_reason
    serializable_args["source_sha256"] = {
        name: sha256_file(Path(__file__).with_name(filename))
        for name, filename in {
            "runner": "run_clean.py",
            "model": "model_devide.py",
            "training": "train_nash.py",
            "aps": "adaptive_par.py",
        }.items()
    }
    manifest = data_dir / "split_manifest.json"
    if manifest.exists():
        serializable_args["source_sha256"]["split_manifest"] = sha256_file(
            manifest)
    with (save_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(serializable_args, handle, indent=2, sort_keys=True)

    model = MSAHG(num_users, num_pois, args, args.device).to(args.device)
    criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=-1).to(args.device)
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr,
        weight_decay=args.decay if args.weight_decay else 0.0)

    checkpoint_path = save_dir / f"{args.dataset}.pt"
    history = []
    best_score = float("-inf")
    best_epoch = -1
    stop_counter = 0
    specific_parameters_set = set()
    task_groups = {}
    started = time.time()

    for epoch in range(args.num_epochs):
        if stop_counter > args.patience and epoch > args.divide_epoch + 10:
            break
        divide = aps_enabled and epoch in {args.divide_epoch, args.divide_epoch + 10}
        epoch_started = time.time()
        train_loss, specific_parameters_set, task_groups = train(
            args, model, train_datasets, criterion, train_loaders, optimizer,
            specific_parameters_set, task_groups, divide)
        valid_results = eval_clean(
            args, model, train_datasets, valid_loaders, [1, 5, 10, 20])
        score = selection_score(valid_results)
        improved = score >= best_score
        if improved:
            best_score = score
            best_epoch = epoch
            stop_counter = 0
            torch.save({
                "epoch": epoch,
                "MSAHG_dict": model.state_dict(),
                "task_groups": task_groups,
                "valid_score": score,
                "protocol": "clean_train_valid_test",
            }, checkpoint_path)
        else:
            stop_counter += 1

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_score": score,
            "improved": improved,
            "valid": valid_results,
            "seconds": time.time() - epoch_started,
        })
        logging.info(
            "Epoch %d loss=%.6f valid_score=%.6f improved=%s "
            "stop=%d seconds=%.1f",
            epoch, train_loss, score, improved, stop_counter,
            time.time() - epoch_started)

    with (save_dir / "validation_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    # APS may add task-specific parameters after the best validation epoch.
    # Rebuild the model from the checkpoint's own structure before final test,
    # so a pre-split best checkpoint is not loaded into a post-split model.
    eval_model = MSAHG(num_users, num_pois, args, args.device).to(args.device)
    checkpoint = load_checkpoint(eval_model, checkpoint_path, args.device)
    model = eval_model
    if best_epoch < 0:
        best_epoch = int(checkpoint.get("epoch", -1))
        best_score = float(checkpoint.get("valid_score", float("nan")))
    logging.info("Best checkpoint: epoch=%d valid_score=%.6f", best_epoch, best_score)

    # The official test set is instantiated only after all model selection has
    # finished.  It is evaluated once, deterministically, with train graphs.
    test_datasets = {}
    for group_mode in args.divide_group:
        test_datasets[group_mode] = make_dataset(
            args, data_dir, "test", group_mode, num_users, num_pois,
            padding_idx, build_graphs=False)
    test_loaders = make_eval_loaders(args, test_datasets)
    test_results = eval_clean(
        args, model, train_datasets, test_loaders, [1, 5, 10, 20])
    log_results("Test", test_results)

    macro = {}
    for metric in ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]:
        values = [
            task_result[metric]
            for group_result in test_results.values()
            for task_result in group_result.values()
        ]
        macro[metric] = float(np.mean(values))
    summary = {
        "protocol": "clean_train_valid_test",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_valid_score": best_score,
        "aps_enabled": aps_enabled,
        "aps_reason": aps_reason,
        "task_groups": json_safe(checkpoint.get("task_groups", {})),
        "test": test_results,
        "macro_over_six_overlapping_groups": macro,
        "macro_acc_named": {
            "Acc@1": macro["Rec1"],
            "Acc@5": macro["Rec5"],
            "Acc@10": macro["Rec10"],
            "Acc@20": macro["Rec20"],
            "MRR": macro["MRR"],
        },
        "source_sha256": serializable_args["source_sha256"],
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "wall_seconds": time.time() - started,
    }
    with (save_dir / "test_results.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    with (save_dir / "group_result.txt").open("w", encoding="utf-8") as handle:
        for group_mode, group_result in test_results.items():
            for task, metrics in group_result.items():
                handle.write(
                    f"{group_mode} {task}: count={metrics['count']} "
                    f"Rec1={metrics['Rec1']:.8f} Rec5={metrics['Rec5']:.8f} "
                    f"Rec10={metrics['Rec10']:.8f} Rec20={metrics['Rec20']:.8f} "
                    f"MRR={metrics['MRR']:.8f}\n")
    logging.info("Finished clean run in %.1f minutes", (time.time() - started) / 60.0)


if __name__ == "__main__":
    main()
