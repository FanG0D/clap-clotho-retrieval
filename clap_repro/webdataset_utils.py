"""WebDataset conversion helpers."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)


def load_audio_mono(path: str | Path, sample_rate: int):
    import math

    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != sample_rate:
        gcd = math.gcd(int(sr), int(sample_rate))
        audio = resample_poly(audio, sample_rate // gcd, sr // gcd).astype(np.float32)
    return audio.astype(np.float32), sample_rate


def encode_audio(audio: np.ndarray, sample_rate: int, fmt: str) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format=fmt.upper())
    return buffer.getvalue()


def write_size_files(split_dir: Path, shard_counts: int | dict[str, int]) -> None:
    if isinstance(shard_counts, int):
        sizes = {"000000.tar": shard_counts}
        total = shard_counts
    else:
        sizes = dict(shard_counts)
        total = sum(sizes.values())
    with (split_dir / "sizes.json").open("w", encoding="utf-8") as f:
        json.dump(sizes, f, indent=2)
    with (split_dir / "__len__").open("w", encoding="utf-8") as f:
        f.write(str(total))
