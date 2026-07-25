"""Train ISCE-MSAHG under the chronological evaluation protocol."""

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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
COMMON_ROOT = CODE_ROOT / "common"
MSAHG_ROOT = CODE_ROOT / "baselines" / "MSAHG"
sys.path.insert(0, str(COMMON_ROOT))
sys.path.insert(0, str(MSAHG_ROOT))

from dataset import BalancedSampler, POIDataset, collate_fn_4sq, collate_fn_single
from model import ISCEMSAHGV2
from model_devide import MSAHG
from run_clean import dataset_dimensions
from train_nash import eval_clean


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="datasets/NYC_clean")
    parser.add_argument("--backbone_checkpoint", required=True)
    parser.add_argument("--state_checkpoint", default="")
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--num_epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--poi_dim", type=int, default=64)
    parser.add_argument("--time_dim", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--user_dim", type=int, default=32)
    parser.add_argument("--state_dropout", type=float, default=0.2)
    parser.add_argument("--num_scenes", type=int, default=8)
    parser.add_argument("--adapter_rank", type=int, default=16)
    parser.add_argument("--anchor_weight", type=float, default=0.35)
    parser.add_argument("--scene_temperature", type=float, default=0.25)
    parser.add_argument("--graph_weight", type=float, default=0.12)
    parser.add_argument("--scene_init_scale", type=float, default=0.0)
    parser.add_argument("--scene_lr_multiplier", type=float, default=1.0)
    parser.add_argument("--disable_scenes", action="store_true")
    parser.add_argument("--disable_graph", action="store_true")
    parser.add_argument("--max_history_len", type=int, default=200)
    parser.add_argument("--state_aux_weight", type=float, default=0.30)
    parser.add_argument("--distill_weight", type=float, default=0.03)
    parser.add_argument("--distill_temperature", type=float, default=2.0)
    parser.add_argument(
        "--selection_metric", choices=["top1_mrr", "balanced", "legacy"],
        default="top1_mrr")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument(
        "--skip_test", action="store_true",
        help="Tune/select on validation only; do not instantiate the test split.")
    parser.add_argument("--deviceID", type=int, default=0)

    # Backbone architecture must match the clean checkpoint.
    parser.add_argument("--distance_threshold", type=float, default=2.5)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lambda_cl", type=float, default=0.1)
    parser.add_argument("--num_mv_layers", type=int, default=3)
    parser.add_argument("--num_geo_layers", type=int, default=3)
    parser.add_argument("--num_di_layers", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--keep_rate", type=float, default=1.0)
    parser.add_argument("--keep_rate_poi", type=float, default=1.0)
    parser.add_argument("--divide_group", default='{"User": 2, "Time": 2, "POI": 2}')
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


def load_backbone(args, num_users, num_pois):
    backbone = MSAHG(num_users, num_pois, args, args.device).to(args.device)
    checkpoint = torch.load(
        args.backbone_checkpoint, map_location=args.device, weights_only=False)
    try:
        backbone.load_state_dict(checkpoint["MSAHG_dict"])
    except RuntimeError:
        backbone.add_task_specific_params(checkpoint.get("task_groups", {}))
        backbone.load_state_dict(checkpoint["MSAHG_dict"])
    backbone.eval()
    return backbone, checkpoint


def make_dataset(args, data_dir, split, group_mode, num_users, num_pois,
                 build_graphs, history_splits):
    history_prefixes = [str(data_dir / name) for name in history_splits]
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
        padding_idx=num_pois,
        args=args,
        device=args.device,
        build_graphs=build_graphs,
        history_prefixes=history_prefixes,
    )


def make_eval_loaders(args, datasets):
    loaders = {}
    for group_mode, dataset in datasets.items():
        loaders[group_mode] = {}
        flattened = []
        for task, indices in dataset.samples.items():
            flattened.extend(indices)
            loaders[group_mode][task] = DataLoader(
                Subset(dataset, indices),
                batch_size=args.eval_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn_single,
            )
        if sorted(flattened) != list(range(len(dataset))):
            raise RuntimeError(f"evaluation coverage failure for {group_mode}")
    return loaders


def selection_score(results, metric="top1_mrr"):
    macro = macro_metrics(results)
    if metric == "legacy":
        return macro["Rec1"] + 4.0 * macro["Rec20"]
    if metric == "balanced":
        return (
            macro["Rec1"] + macro["Rec5"] + macro["Rec10"]
            + macro["Rec20"] + macro["MRR"])
    # Pre-register rank-one accuracy and MRR as primary outcomes.  Small
    # auxiliary terms prevent selecting a checkpoint that damages the list
    # metrics while preserving the stated primary objective.
    return (
        2.0 * macro["Rec1"] + macro["MRR"]
        + 0.25 * macro["Rec5"] + 0.10 * macro["Rec10"])


def macro_metrics(results):
    return {
        metric: float(np.mean([
            task_result[metric]
            for group_result in results.values()
            for task_result in group_result.values()
        ]))
        for metric in ["Rec1", "Rec5", "Rec10", "Rec20", "MRR"]
    }


def train_epoch(args, model, graph_datasets, train_loaders, criterion, optimizer):
    model.train()
    total_loss = 0.0
    steps = 0
    iterators = [iter(train_loaders[name]) for name in args.divide_group]
    while True:
        try:
            grouped_batches = [next(iterator) for iterator in iterators]
        except StopIteration:
            break
        if args.max_train_batches and steps >= args.max_train_batches:
            break

        optimizer.zero_grad(set_to_none=True)
        losses = []
        task_index = 0
        for group_index, group_mode in enumerate(args.divide_group):
            for group_task in range(args.divide_group[group_mode]):
                batch = grouped_batches[group_index][group_task]
                scores, state_scores, base_scores = model(
                    graph_datasets[group_mode], batch, task_index)
                rec_loss = criterion(scores, batch["label"].to(args.device))
                if args.state_aux_weight > 0:
                    rec_loss = rec_loss + args.state_aux_weight * criterion(
                        state_scores, batch["label"].to(args.device))
                if args.distill_weight > 0:
                    temperature = args.distill_temperature
                    distill_loss = F.kl_div(
                        F.log_softmax(scores / temperature, dim=1),
                        F.softmax(base_scores / temperature, dim=1),
                        reduction="batchmean") * (temperature ** 2)
                    rec_loss = rec_loss + args.distill_weight * distill_loss
                losses.append(rec_loss)
                task_index += 1
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1

    if not steps:
        raise RuntimeError("training loader produced zero batches")
    return total_loss / steps, steps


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
    logging.info(
        "ISCE-v2 seed=%d device=%s data=%s", args.seed, args.device, data_dir)
    logging.info(
        "History protocol: train uses earlier train; valid adds completed train; "
        "test adds completed train+valid; each split uses only earlier own sessions")

    train_datasets = {}
    valid_datasets = {}
    train_loaders = {}
    for group_mode in args.divide_group:
        train_datasets[group_mode] = make_dataset(
            args, data_dir, "train", group_mode, num_users, num_pois,
            build_graphs=True, history_splits=[])
        valid_datasets[group_mode] = make_dataset(
            args, data_dir, "valid", group_mode, num_users, num_pois,
            build_graphs=False, history_splits=["train"])
        train_loaders[group_mode] = DataLoader(
            train_datasets[group_mode],
            batch_size=args.batch_size,
            sampler=BalancedSampler(
                train_datasets[group_mode].samples, args.batch_size),
            num_workers=0,
            collate_fn=lambda batch: collate_fn_4sq(batch, -1),
        )
    valid_loaders = make_eval_loaders(args, valid_datasets)

    backbone, backbone_checkpoint = load_backbone(args, num_users, num_pois)
    model = ISCEMSAHGV2(
        backbone, num_users, num_pois, poi_dim=args.poi_dim,
        time_dim=args.time_dim, hidden_dim=args.hidden_dim,
        user_dim=args.user_dim, num_scenes=args.num_scenes,
        adapter_rank=args.adapter_rank, dropout=args.state_dropout,
        scene_temperature=args.scene_temperature,
        anchor_weight=args.anchor_weight,
        graph_weight=args.graph_weight,
        use_scenes=not args.disable_scenes,
        use_graph=not args.disable_graph,
        scene_init_scale=args.scene_init_scale).to(args.device)
    loaded_state_keys = 0
    if args.state_checkpoint:
        state_checkpoint = torch.load(
            args.state_checkpoint, map_location=args.device,
            weights_only=False)
        loaded_state_keys, missing, unexpected = model.load_state_checkpoint(
            state_checkpoint)
        logging.info(
            "Loaded state checkpoint keys=%d missing=%d unexpected=%d",
            loaded_state_keys, len(missing), len(unexpected))
    trainable = model.trainable_parameter_count()
    total = sum(p.numel() for p in model.parameters())
    logging.info("Parameters trainable=%d total=%d", trainable, total)

    config = vars(args).copy()
    config["device"] = str(args.device)
    config["trainable_parameters"] = trainable
    config["total_parameters"] = total
    config["backbone_best_epoch"] = backbone_checkpoint.get("epoch")
    config["backbone_valid_score"] = backbone_checkpoint.get("valid_score")
    config["loaded_state_keys"] = loaded_state_keys
    with (save_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)

    criterion = nn.CrossEntropyLoss().to(args.device)
    scene_names = {
        "scene_prototypes", "scene_log_temperature", "route_gate",
        "scene_context", "context_gate", "adapter_down",
        "scene_coefficients", "adapter_out"}
    scene_parameters, other_parameters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        root_name = name.split(".", 1)[0]
        target = scene_parameters if root_name in scene_names else other_parameters
        target.append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": other_parameters, "lr": args.lr},
        {"params": scene_parameters,
         "lr": args.lr * args.scene_lr_multiplier}],
        weight_decay=args.weight_decay)

    best_score = float("-inf")
    best_epoch = -1
    stop_counter = 0
    history = []
    checkpoint_path = save_dir / "ISCE_v2.pt"
    started = time.time()

    for epoch in range(args.num_epochs):
        epoch_started = time.time()
        loss, steps = train_epoch(
            args, model, train_datasets, train_loaders, criterion, optimizer)
        valid_results = eval_clean(
            args, model, train_datasets, valid_loaders, [1, 5, 10, 20])
        score = selection_score(valid_results, args.selection_metric)
        valid_macro = macro_metrics(valid_results)
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            stop_counter = 0
            torch.save({
                "epoch": epoch,
                "model_dict": model.state_dict(),
                "valid_score": score,
                "valid_macro": valid_macro,
                "method": "ISCE-MSAHG-v2",
            }, checkpoint_path)
        else:
            stop_counter += 1

        record = {
            "epoch": epoch,
            "train_loss": loss,
            "steps": steps,
            "valid_score": score,
            "valid_macro": valid_macro,
            "improved": improved,
            "seconds": time.time() - epoch_started,
        }
        record["scene_temperature"] = float(
            model.scene_log_temperature.detach().exp().clamp(
                0.04, 1.0).cpu().item())
        history.append(record)
        logging.info(
            "Epoch=%d loss=%.6f valid_score=%.6f macro=%s "
            "improved=%s stop=%d seconds=%.1f",
            epoch, loss, score, record["valid_macro"], improved, stop_counter,
            record["seconds"])
        if stop_counter > args.patience:
            break

    with (save_dir / "validation_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    best = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    model.load_state_dict(best["model_dict"])

    if args.skip_test:
        tuning_summary = {
            "protocol": "validation_only_no_test_instantiation",
            "method": "ISCE-MSAHG-v2",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "best_valid_score": best_score,
            "best_valid_macro": best.get("valid_macro"),
            "trainable_parameters": trainable,
            "wall_seconds": time.time() - started,
        }
        with (save_dir / "validation_summary.json").open(
                "w", encoding="utf-8") as handle:
            json.dump(tuning_summary, handle, indent=2, sort_keys=True)
        logging.info("Validation-only run finished: %s", tuning_summary)
        return

    # Final test is instantiated and evaluated only after validation selection.
    test_datasets = {}
    for group_mode in args.divide_group:
        test_datasets[group_mode] = make_dataset(
            args, data_dir, "test", group_mode, num_users, num_pois,
            build_graphs=False, history_splits=["train", "valid"])
    test_loaders = make_eval_loaders(args, test_datasets)
    test_results = eval_clean(
        args, model, train_datasets, test_loaders, [1, 5, 10, 20])

    peak_memory = (
        int(torch.cuda.max_memory_allocated())
        if torch.cuda.is_available() else 0)
    summary = {
        "protocol": "clean_chronological_state_soft_scene_frozen_graph",
        "method": "ISCE-MSAHG-v2",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_valid_score": best_score,
        "backbone_valid_score": backbone_checkpoint.get("valid_score"),
        "trainable_parameters": trainable,
        "peak_memory_allocated_bytes": peak_memory,
        "test": test_results,
        "macro_over_six_overlapping_groups": macro_metrics(test_results),
        "wall_seconds": time.time() - started,
    }
    with (save_dir / "test_results.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    logging.info("Test macro=%s", summary["macro_over_six_overlapping_groups"])
    logging.info(
        "Finished ISCE-v2 best_epoch=%d wall=%.1f min peak_alloc=%.3f GB",
        best_epoch, summary["wall_seconds"] / 60.0,
        peak_memory / (1024 ** 3))


if __name__ == "__main__":
    main()
