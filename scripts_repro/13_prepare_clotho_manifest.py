#!/usr/bin/env python
"""Prepare pair-level CSV and audio-level JSONL manifests for Clotho v2."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clotho import build_audio_level_manifest, build_pair_manifest, write_jsonl
from clap_repro.utils import setup_logging, write_json


RAW_SPLITS = ["development", "validation", "evaluation"]
FIELDNAMES = ["audio_path", "text", "split", "dataset", "file_name", "caption_id"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data_repro/clotho_v2")
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def write_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    setup_logging()
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "manifests"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_pairs = []
    all_audio_rows = []
    all_missing = []
    stats = {"dataset": "clotho", "splits": {}}

    for raw_split in RAW_SPLITS:
        captions_csv = root / "raw" / f"clotho_captions_{raw_split}.csv"
        audio_root = root / "audio" / raw_split
        if not captions_csv.exists():
            continue
        pair_rows, missing_rows = build_pair_manifest(captions_csv, audio_root, raw_split)
        audio_rows = build_audio_level_manifest(pair_rows)
        split = pair_rows[0]["split"] if pair_rows else {"development": "train", "validation": "val", "evaluation": "test"}[raw_split]

        write_csv(pair_rows, output_dir / f"clotho_pairs_{split}.csv", FIELDNAMES)
        write_jsonl(audio_rows, output_dir / f"clotho_audio_level_{split}.jsonl")
        all_pairs.extend(pair_rows)
        all_audio_rows.extend(audio_rows)
        all_missing.extend(missing_rows)
        stats["splits"][split] = {
            "num_audio": len(audio_rows),
            "num_pairs": len(pair_rows),
            "missing_audio": len(missing_rows),
        }

    write_csv(all_pairs, output_dir / "clotho_pairs_all.csv", FIELDNAMES)
    write_jsonl(all_audio_rows, output_dir / "clotho_audio_level_all.jsonl")
    write_csv(all_missing, output_dir / "missing_audio.csv", ["file_name", "split", "reason"])
    write_json(stats, output_dir / "stats.json")
    print(f"Wrote manifests to {output_dir}")


if __name__ == "__main__":
    main()
