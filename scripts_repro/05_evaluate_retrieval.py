#!/usr/bin/env python
"""Evaluate audio-text retrieval from saved embeddings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.metrics import retrieval_report
from clap_repro.utils import ensure_parent, setup_logging, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def main() -> None:
    setup_logging()
    args = parse_args()
    data = np.load(args.npz, allow_pickle=True)
    audio = data["audio_embeddings"].astype("float32")
    text = data["text_embeddings"].astype("float32")
    split = data["split"].astype(str) if "split" in data else np.asarray(["test"] * len(audio))
    mask = split == args.split
    if not mask.any():
        raise ValueError(f"No samples found for split: {args.split}")
    audio = normalize(audio[mask])
    text = normalize(text[mask])
    sim = audio @ text.T
    report = {
        "audio_to_text": retrieval_report(sim),
        "text_to_audio": retrieval_report(sim.T),
    }
    write_json(report, ensure_parent(args.output))
    print(report)


if __name__ == "__main__":
    main()
