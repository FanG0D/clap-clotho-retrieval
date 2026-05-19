"""Retrieval metrics for audio-text embedding evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def l2_normalize(x, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(denom, eps)


def compute_similarity(audio_embeds, text_embeds) -> np.ndarray:
    audio = l2_normalize(audio_embeds)
    text = l2_normalize(text_embeds)
    return audio @ text.T


def _rank_metrics(ranks: list[int], ks: Sequence[int]) -> dict[str, float]:
    if not ranks:
        return {f"R@{k}": 0.0 for k in ks} | {"mean_rank": 0.0, "median_rank": 0.0}
    ranks_arr = np.asarray(ranks, dtype=np.float32)
    metrics = {f"R@{k}": float(np.mean(ranks_arr <= k)) for k in ks}
    metrics["mean_rank"] = float(np.mean(ranks_arr))
    metrics["median_rank"] = float(np.median(ranks_arr))
    return metrics


def evaluate_text_to_audio(
    similarity,
    text_to_audio_index: Sequence[int],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    sim = np.asarray(similarity)
    if sim.ndim != 2:
        raise ValueError("similarity must have shape [num_audio, num_text]")
    if sim.shape[1] != len(text_to_audio_index):
        raise ValueError("text_to_audio_index length must match number of text embeddings")

    ranks = []
    for text_idx, correct_audio in enumerate(text_to_audio_index):
        order = np.argsort(-sim[:, text_idx])
        rank = int(np.where(order == correct_audio)[0][0]) + 1
        ranks.append(rank)
    return _rank_metrics(ranks, ks)


def evaluate_audio_to_text(
    similarity,
    audio_to_text_indices: Sequence[Sequence[int]],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    sim = np.asarray(similarity)
    if sim.ndim != 2:
        raise ValueError("similarity must have shape [num_audio, num_text]")
    if sim.shape[0] != len(audio_to_text_indices):
        raise ValueError("audio_to_text_indices length must match number of audio embeddings")

    ranks = []
    for audio_idx, correct_texts in enumerate(audio_to_text_indices):
        correct = set(correct_texts)
        if not correct:
            continue
        order = np.argsort(-sim[audio_idx, :])
        first_hit = next(rank for rank, text_idx in enumerate(order, start=1) if int(text_idx) in correct)
        ranks.append(first_hit)
    return _rank_metrics(ranks, ks)
