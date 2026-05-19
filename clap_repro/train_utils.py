"""Training helpers for frozen-embedding experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


class EmbeddingPairDataset(Dataset):
    def __init__(self, audio_embeddings, text_embeddings, targets):
        self.audio_embeddings = torch.as_tensor(audio_embeddings, dtype=torch.float32)
        self.text_embeddings = torch.as_tensor(text_embeddings, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return self.audio_embeddings[idx], self.text_embeddings[idx], self.targets[idx]


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def build_split_indices(split_values, seed: int = 42, val_ratio: float = 0.15) -> SplitIndices:
    split = np.asarray(split_values).astype(str)
    train_idx = np.where(split == "train")[0]
    val_idx = np.where(np.isin(split, ["val", "valid", "validation"]))[0]
    test_idx = np.where(split == "test")[0]

    if len(train_idx) == 0:
        all_idx = np.arange(len(split))
        rng = np.random.default_rng(seed)
        rng.shuffle(all_idx)
        train_cut = max(1, int(len(all_idx) * 0.7))
        val_cut = max(train_cut + 1, int(len(all_idx) * 0.85)) if len(all_idx) > 2 else train_cut
        train_idx = all_idx[:train_cut]
        val_idx = all_idx[train_cut:val_cut]
        test_idx = all_idx[val_cut:]
    elif len(val_idx) == 0 and len(train_idx) > 1:
        rng = np.random.default_rng(seed)
        shuffled = train_idx.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(len(shuffled) * val_ratio))
        val_idx = shuffled[:n_val]
        train_idx = shuffled[n_val:]
    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)
