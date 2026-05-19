#!/usr/bin/env python
"""Build positive and negative audio-text matching pairs from a paired CSV."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.data import load_audio_text_csv
from clap_repro.utils import ensure_parent, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--num_negatives", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard_negative", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    rng = random.Random(args.seed)
    df = load_audio_text_csv(args.input_csv)
    rows = []
    for split, part in df.groupby("split"):
        texts = part["text"].tolist()
        for _, row in part.iterrows():
            rows.append({"audio_path": row["audio_path"], "text": row["text"], "label": 1, "split": split})
            candidates = [t for t in texts if t != row["text"]]
            rng.shuffle(candidates)
            for neg_text in candidates[: args.num_negatives]:
                rows.append({"audio_path": row["audio_path"], "text": neg_text, "label": 0, "split": split})
    output = ensure_parent(args.output_csv)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
