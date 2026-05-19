#!/usr/bin/env python
"""Create dummy embeddings for smoke-testing the training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.utils import ensure_parent, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.num_samples
    d = args.embedding_dim
    labels = rng.integers(0, 2, size=n).astype("float32")
    audio = rng.normal(size=(n, d)).astype("float32")
    text = rng.normal(size=(n, d)).astype("float32")
    text += labels[:, None] * audio * 0.6
    audio /= np.maximum(np.linalg.norm(audio, axis=1, keepdims=True), 1e-12)
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    split = np.asarray(["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val))
    output = ensure_parent(args.output)
    np.savez_compressed(
        output,
        audio_embeddings=audio,
        text_embeddings=text,
        labels=labels,
        split=split,
        audio_paths=np.asarray([f"dummy_audio_{i:04d}.wav" for i in range(n)]),
        texts=np.asarray([f"dummy text {i:04d}" for i in range(n)]),
    )
    print(f"Saved dummy embeddings to {output}")


if __name__ == "__main__":
    main()
