from __future__ import annotations

import torch

from clap_repro.models import MatchingMLP


def test_matching_head_shape():
    model = MatchingMLP(dim=512)
    audio = torch.randn(4, 512)
    text = torch.randn(4, 512)
    output = model(audio, text)
    assert output.shape == (4,)
