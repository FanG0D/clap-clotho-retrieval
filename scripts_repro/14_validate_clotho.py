#!/usr/bin/env python
"""Validate generated Clotho manifests."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clotho import read_jsonl
from clap_repro.utils import ensure_parent, setup_logging, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--audio_level_jsonl", required=True)
    parser.add_argument("--output_json", default="outputs_repro/reports/clotho_validation_report.json")
    parser.add_argument("--output_csv", default="outputs_repro/reports/clotho_validation_errors.csv")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    pairs = pd.read_csv(args.pairs_csv)
    audio_rows = read_jsonl(args.audio_level_jsonl)
    errors = []

    for idx, row in pairs.iterrows():
        if not Path(str(row["audio_path"])).exists():
            errors.append({"type": "missing_audio", "row": int(idx), "detail": row["audio_path"]})
        if not str(row["text"]).strip():
            errors.append({"type": "empty_text", "row": int(idx), "detail": row.get("file_name", "")})
        if row["split"] not in {"train", "val", "test"}:
            errors.append({"type": "bad_split", "row": int(idx), "detail": row["split"]})

    duplicate_count = int(pairs.duplicated(subset=["audio_path", "text"]).sum())
    for audio_row in audio_rows:
        captions = audio_row.get("captions", [])
        if len(captions) != 5:
            errors.append({"type": "caption_count", "row": "", "detail": f"{audio_row.get('file_name')}: {len(captions)}"})

    split_counts = Counter(pairs["split"].astype(str))
    report = {
        "num_pairs": int(len(pairs)),
        "num_audio": int(len(audio_rows)),
        "splits": dict(split_counts),
        "duplicate_pairs": duplicate_count,
        "num_errors": len(errors),
    }
    write_json(report, args.output_json)
    output_csv = ensure_parent(args.output_csv)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "row", "detail"])
        writer.writeheader()
        writer.writerows(errors)
    print(report)


if __name__ == "__main__":
    main()
