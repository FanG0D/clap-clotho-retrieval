#!/usr/bin/env python
"""Train a MatchingMLP on frozen CLAP embeddings."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.metrics import accuracy, f1, mae, pearson_corr, rmse, roc_auc, spearman_corr
from clap_repro.models import MatchingMLP
from clap_repro.train_utils import EmbeddingPairDataset, build_split_indices
from clap_repro.utils import ensure_dir, set_seed, setup_logging, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--task", choices=["binary_matching", "score_regression"], default="binary_matching")
    parser.add_argument("--score_column", default="match_score")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early_stopping", type=int, default=10)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def evaluate(model, loader, task: str, device: torch.device) -> tuple[float, dict[str, float]]:
    model.eval()
    losses = []
    targets = []
    preds = []
    criterion = nn.BCEWithLogitsLoss() if task == "binary_matching" else nn.SmoothL1Loss()
    with torch.no_grad():
        for audio, text, y in loader:
            audio, text, y = audio.to(device), text.to(device), y.to(device)
            logits = model(audio, text)
            loss = criterion(logits, y)
            losses.append(float(loss.item()))
            targets.extend(y.detach().cpu().numpy().tolist())
            if task == "binary_matching":
                preds.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            else:
                preds.extend(logits.detach().cpu().numpy().tolist())
    if task == "binary_matching":
        metrics = {
            "loss": float(np.mean(losses)) if losses else math.inf,
            "accuracy": accuracy(targets, preds),
            "f1": f1(targets, preds),
            "auc": roc_auc(targets, preds),
        }
        score = metrics["auc"] if not math.isnan(metrics["auc"]) else metrics["f1"]
    else:
        metrics = {
            "loss": float(np.mean(losses)) if losses else math.inf,
            "mae": mae(targets, preds),
            "rmse": rmse(targets, preds),
            "pearson": pearson_corr(targets, preds),
            "spearman": spearman_corr(targets, preds),
        }
        score = -metrics["mae"]
    return score, metrics


def save_checkpoint(path: Path, model, embedding_dim: int, task: str, metrics: dict, config: dict) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_type": "MatchingMLP",
            "embedding_dim": embedding_dim,
            "task": task,
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def main() -> None:
    setup_logging()
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    data = np.load(args.npz, allow_pickle=True)
    audio = data["audio_embeddings"].astype("float32")
    text = data["text_embeddings"].astype("float32")
    split = data["split"] if "split" in data else np.asarray(["train"] * len(audio))
    if args.task == "binary_matching":
        if "labels" in data:
            targets = data["labels"].astype("float32")
        elif "label" in data:
            targets = data["label"].astype("float32")
        else:
            targets = np.ones(len(audio), dtype="float32")
    else:
        if args.score_column not in data:
            raise ValueError(f"Score column not found in NPZ: {args.score_column}")
        targets = data[args.score_column].astype("float32")

    indices = build_split_indices(split, seed=args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = MatchingMLP(audio.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss() if args.task == "binary_matching" else nn.SmoothL1Loss()

    train_loader = DataLoader(
        EmbeddingPairDataset(audio[indices.train], text[indices.train], targets[indices.train]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_idx = indices.val if len(indices.val) else indices.train
    val_loader = DataLoader(EmbeddingPairDataset(audio[val_idx], text[val_idx], targets[val_idx]), batch_size=args.batch_size)
    test_loader = None
    if len(indices.test):
        test_loader = DataLoader(
            EmbeddingPairDataset(audio[indices.test], text[indices.test], targets[indices.test]),
            batch_size=args.batch_size,
        )

    config = vars(args).copy()
    config["embedding_dim"] = int(audio.shape[1])
    write_json(config, output_dir / "config.json")

    best_score = -math.inf
    best_metrics = {}
    patience = 0
    log_rows = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_audio, batch_text, batch_y in train_loader:
            batch_audio, batch_text, batch_y = batch_audio.to(device), batch_text.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_audio, batch_text)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        val_score, val_metrics = evaluate(model, val_loader, args.task, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}}
        log_rows.append(row)
        print(row)
        save_checkpoint(output_dir / "last.pt", model, audio.shape[1], args.task, val_metrics, config)
        if val_score > best_score:
            best_score = val_score
            best_metrics = val_metrics
            save_checkpoint(output_dir / "best.pt", model, audio.shape[1], args.task, val_metrics, config)
            patience = 0
        else:
            patience += 1
        if args.early_stopping > 0 and patience >= args.early_stopping:
            break

    metrics_out = {"best_val": best_metrics}
    if test_loader is not None:
        _, test_metrics = evaluate(model, test_loader, args.task, device)
        metrics_out["test"] = test_metrics
    write_json(metrics_out, output_dir / "metrics.json")

    with (output_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in log_rows for k in row}))
        writer.writeheader()
        writer.writerows(log_rows)


if __name__ == "__main__":
    main()
