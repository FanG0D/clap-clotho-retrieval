"""Data loading helpers for CSV-based CLAP reproduction workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_PAIR_COLUMNS = {"audio_path", "text"}


def load_audio_text_csv(path: str | Path, require_split: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_PAIR_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["audio_path"] = df["audio_path"].astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    if require_split and "split" not in df.columns:
        raise ValueError("CSV must contain a split column")
    if "split" not in df.columns:
        df["split"] = "train"
    df["split"] = df["split"].fillna("train").astype(str)
    return df


def read_text_candidates(texts: Iterable[str] | None, text_file: str | Path | None) -> list[str]:
    candidates: list[str] = []
    if texts:
        candidates.extend([t.strip() for t in texts if t and t.strip()])
    if text_file:
        with Path(text_file).open("r", encoding="utf-8") as f:
            candidates.extend([line.strip() for line in f if line.strip()])
    if not candidates:
        raise ValueError("No candidate texts were provided")
    return candidates
