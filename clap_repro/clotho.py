"""Clotho v2 manifest helpers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


SPLIT_MAP = {
    "development": "train",
    "validation": "val",
    "evaluation": "test",
    "train": "train",
    "val": "val",
    "valid": "val",
    "test": "test",
}


def normalize_split_name(split: str) -> str:
    normalized = split.strip().lower()
    if normalized not in SPLIT_MAP:
        raise ValueError(f"Unsupported Clotho split: {split}")
    return SPLIT_MAP[normalized]


def read_clotho_captions(csv_path: str | Path) -> list[dict]:
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return []

    fieldnames = [name.strip() for name in (reader.fieldnames or [])]
    file_candidates = ["file_name", "filename", "file", "audio_file"]
    file_col = next((name for name in fieldnames if name.lower() in file_candidates), None)
    if file_col is None:
        raise ValueError(f"Cannot find file name column in {path}")

    caption_cols = [name for name in fieldnames if name.lower().startswith("caption")]
    if not caption_cols:
        caption_cols = [name for name in fieldnames if "caption" in name.lower()]
    if not caption_cols:
        raise ValueError(f"Cannot find caption columns in {path}")

    normalized_rows = []
    for row in rows:
        normalized_rows.append(
            {
                "file_name": str(row[file_col]).strip(),
                "captions": {col: str(row.get(col, "")).strip() for col in caption_cols},
            }
        )
    return normalized_rows


def build_audio_index(audio_root: str | Path) -> dict[str, str]:
    root = Path(audio_root)
    audio_paths = []
    for pattern in ["*.wav", "*.flac", "*.mp3", "*.ogg"]:
        audio_paths.extend(root.rglob(pattern))
    return {path.name: str(path.resolve()) for path in audio_paths}


def build_pair_manifest(
    captions_csv: str | Path,
    audio_root: str | Path,
    split: str,
    dataset_name: str = "clotho",
) -> tuple[list[dict], list[dict]]:
    project_split = normalize_split_name(split)
    audio_index = build_audio_index(audio_root)
    pair_rows = []
    missing_rows = []

    for row in read_clotho_captions(captions_csv):
        file_name = row["file_name"]
        audio_path = audio_index.get(file_name)
        if audio_path is None:
            missing_rows.append({"file_name": file_name, "split": project_split, "reason": "audio_not_found"})
            continue
        for caption_id, text in row["captions"].items():
            if not text:
                continue
            pair_rows.append(
                {
                    "audio_path": audio_path,
                    "text": text,
                    "split": project_split,
                    "dataset": dataset_name,
                    "file_name": file_name,
                    "caption_id": caption_id,
                }
            )
    return pair_rows, missing_rows


def build_audio_level_manifest(pair_rows: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    captions_by_audio: dict[str, list[str]] = defaultdict(list)
    for row in pair_rows:
        audio_path = row["audio_path"]
        if audio_path not in grouped:
            grouped[audio_path] = {
                "audio_path": audio_path,
                "captions": captions_by_audio[audio_path],
                "split": row["split"],
                "dataset": row.get("dataset", "clotho"),
                "file_name": row["file_name"],
            }
        captions_by_audio[audio_path].append(row["text"])
    return list(grouped.values())


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
