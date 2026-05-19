#!/usr/bin/env python
"""Prepare a model-only CLAP checkpoint for official fine-tuning scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Original laion_clap checkpoint, e.g. 630k-audioset-best.pt")
    parser.add_argument("--output", required=True, help="Output model-only state_dict checkpoint")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    if next(iter(state_dict)).startswith("module."):
        state_dict = {key[len("module.") :]: value for key, value in state_dict.items()}
    state_dict.pop("text_branch.embeddings.position_ids", None)
    torch.save(state_dict, output_path)
    print(f"Saved model-only checkpoint with {len(state_dict)} tensors to {output_path}")


if __name__ == "__main__":
    main()
