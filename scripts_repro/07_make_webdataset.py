#!/usr/bin/env python
"""Convert an audio-text CSV into CLAP-style WebDataset shards."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.data import load_audio_text_csv
from clap_repro.utils import ensure_dir, setup_logging
from clap_repro.webdataset_utils import encode_audio, load_audio_mono, write_size_files

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--audio_format", choices=["flac", "wav"], default="flac")
    parser.add_argument("--sample_rate", type=int, default=48000)
    parser.add_argument("--shard_size", type=int, default=1000)
    return parser.parse_args()


def normalize_split(split: str) -> str:
    if split == "val":
        return "valid"
    return split


def main() -> None:
    setup_logging()
    args = parse_args()
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required. Install it with `pip install webdataset`.") from exc

    df = load_audio_text_csv(args.csv)
    root = ensure_dir(args.output_dir)
    for split, part in df.groupby("split"):
        split_name = normalize_split(str(split))
        split_dir = ensure_dir(root / split_name)
        count = 0
        shard_index = 0
        shard_counts = {}
        current_shard_name = None
        writer = None
        try:
            for _, row in part.iterrows():
                if writer is None or (count > 0 and count % args.shard_size == 0):
                    if writer is not None:
                        writer.close()
                    current_shard_name = f"{shard_index:06d}.tar"
                    shard_counts[current_shard_name] = 0
                    writer = wds.TarWriter(str(split_dir / current_shard_name))
                    shard_index += 1
                try:
                    audio, sr = load_audio_mono(row["audio_path"], args.sample_rate)
                    audio_bytes = encode_audio(audio, sr, args.audio_format)
                except Exception as exc:
                    LOGGER.warning("Skipping broken audio %s: %s", row["audio_path"], exc)
                    continue
                key = f"{count:09d}"
                metadata = {
                    "text": row["text"],
                    "tag": [],
                    "split": row.get("split", split),
                    "dataset": row.get("dataset", ""),
                    "file_name": row.get("file_name", ""),
                    "caption_id": row.get("caption_id", ""),
                }
                sample = {
                    "__key__": key,
                    args.audio_format: audio_bytes,
                    "json": json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
                }
                writer.write(sample)
                count += 1
                if current_shard_name is not None:
                    shard_counts[current_shard_name] += 1
        finally:
            if writer is not None:
                writer.close()
        write_size_files(split_dir, shard_counts)
        LOGGER.info("Wrote %d samples for split %s", count, split_name)


if __name__ == "__main__":
    main()
