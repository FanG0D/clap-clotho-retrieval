from __future__ import annotations

import torch

from clap_repro.clap_api import compute_similarity


def test_similarity_shape():
    audio = torch.randn(2, 8)
    text = torch.randn(3, 8)
    sim = compute_similarity(audio, text)
    assert sim.shape == (2, 3)
