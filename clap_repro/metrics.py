"""Metrics for retrieval, binary classification, and regression."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _to_numpy(values) -> np.ndarray:
    try:
        import torch

        if isinstance(values, torch.Tensor):
            return values.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(values)


def recall_at_k(similarity, k: int = 1) -> float:
    sim = _to_numpy(similarity)
    if sim.size == 0:
        return 0.0
    n = min(sim.shape[0], sim.shape[1])
    hits = 0
    for i in range(n):
        top = np.argsort(-sim[i])[:k]
        hits += int(i in top)
    return hits / max(n, 1)


def ranks(similarity) -> np.ndarray:
    sim = _to_numpy(similarity)
    n = min(sim.shape[0], sim.shape[1])
    output = []
    for i in range(n):
        order = np.argsort(-sim[i])
        match = np.where(order == i)[0]
        output.append(int(match[0]) + 1 if len(match) else sim.shape[1] + 1)
    return np.asarray(output, dtype=np.float32)


def mean_rank(similarity) -> float:
    r = ranks(similarity)
    return float(np.mean(r)) if len(r) else 0.0


def median_rank(similarity) -> float:
    r = ranks(similarity)
    return float(np.median(r)) if len(r) else 0.0


def map_at_k(similarity, k: int = 10) -> float:
    sim = _to_numpy(similarity)
    n = min(sim.shape[0], sim.shape[1])
    if n == 0:
        return 0.0
    scores = []
    for i in range(n):
        top = np.argsort(-sim[i])[:k]
        if i in top:
            rank = int(np.where(top == i)[0][0]) + 1
            scores.append(1.0 / rank)
        else:
            scores.append(0.0)
    return float(np.mean(scores))


def accuracy(y_true, y_score, threshold: float = 0.5) -> float:
    y = _to_numpy(y_true).astype(int)
    pred = (_to_numpy(y_score) >= threshold).astype(int)
    return float((y == pred).mean()) if len(y) else 0.0


def precision(y_true, y_score, threshold: float = 0.5) -> float:
    y = _to_numpy(y_true).astype(int)
    pred = (_to_numpy(y_score) >= threshold).astype(int)
    tp = np.logical_and(y == 1, pred == 1).sum()
    fp = np.logical_and(y == 0, pred == 1).sum()
    return float(tp / max(tp + fp, 1))


def recall(y_true, y_score, threshold: float = 0.5) -> float:
    y = _to_numpy(y_true).astype(int)
    pred = (_to_numpy(y_score) >= threshold).astype(int)
    tp = np.logical_and(y == 1, pred == 1).sum()
    fn = np.logical_and(y == 1, pred == 0).sum()
    return float(tp / max(tp + fn, 1))


def f1(y_true, y_score, threshold: float = 0.5) -> float:
    p = precision(y_true, y_score, threshold)
    r = recall(y_true, y_score, threshold)
    return float(2 * p * r / max(p + r, 1e-12))


def roc_auc(y_true, y_score) -> float:
    y = _to_numpy(y_true).astype(int)
    s = _to_numpy(y_score).astype(float)
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y, s))
    except Exception:
        order = np.argsort(s)
        ranks_arr = np.empty_like(order, dtype=float)
        ranks_arr[order] = np.arange(1, len(s) + 1)
        pos = y == 1
        n_pos = pos.sum()
        n_neg = len(y) - n_pos
        return float((ranks_arr[pos].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1))


def mae(y_true, y_pred) -> float:
    y = _to_numpy(y_true).astype(float)
    p = _to_numpy(y_pred).astype(float)
    return float(np.mean(np.abs(y - p))) if len(y) else 0.0


def rmse(y_true, y_pred) -> float:
    y = _to_numpy(y_true).astype(float)
    p = _to_numpy(y_pred).astype(float)
    return float(math.sqrt(np.mean((y - p) ** 2))) if len(y) else 0.0


def pearson_corr(y_true, y_pred) -> float:
    y = _to_numpy(y_true).astype(float)
    p = _to_numpy(y_pred).astype(float)
    if len(y) < 2 or np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def spearman_corr(y_true, y_pred) -> float:
    try:
        from scipy.stats import spearmanr

        corr = spearmanr(_to_numpy(y_true), _to_numpy(y_pred)).correlation
        return float(corr)
    except Exception:
        return pearson_corr(np.argsort(np.argsort(_to_numpy(y_true))), np.argsort(np.argsort(_to_numpy(y_pred))))


def retrieval_report(similarity, ks: Iterable[int] = (1, 5, 10)) -> dict[str, float]:
    report = {f"R@{k}": recall_at_k(similarity, k) for k in ks}
    report["mean_rank"] = mean_rank(similarity)
    report["median_rank"] = median_rank(similarity)
    report["mAP@10"] = map_at_k(similarity, 10)
    return report
