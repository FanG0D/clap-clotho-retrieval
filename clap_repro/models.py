"""Small models trained on frozen CLAP embeddings."""

from __future__ import annotations

import torch
from torch import nn


class MatchingMLP(nn.Module):
    """MLP matching head for audio-text embedding pairs."""

    def __init__(self, dim: int, hidden_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        in_dim = dim * 4
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, audio_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            [audio_emb, text_emb, torch.abs(audio_emb - text_emb), audio_emb * text_emb],
            dim=-1,
        )
        return self.net(features).squeeze(-1)
