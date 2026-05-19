"""Thin CLAP API wrapper used by reproduction scripts."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from clap_repro.utils import resolve_device

LOGGER = logging.getLogger(__name__)


def load_clap_model(
    device: str = "cuda",
    enable_fusion: bool = False,
    checkpoint_path: str | None = None,
    amodel: str | None = None,
):
    """Load a LAION-CLAP model and checkpoint."""
    try:
        import laion_clap
    except ImportError as exc:
        raise ImportError("laion_clap is not installed. Install it with `pip install laion-clap`.") from exc

    torch_device = resolve_device(device)
    kwargs = {"enable_fusion": enable_fusion}
    if amodel:
        kwargs["amodel"] = amodel

    model = laion_clap.CLAP_Module(**kwargs)
    if checkpoint_path:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        LOGGER.info("Loading CLAP checkpoint from %s", checkpoint)
        model.load_ckpt(str(checkpoint))
    else:
        LOGGER.info("Loading default CLAP checkpoint")
        model.load_ckpt()

    if hasattr(model, "to"):
        model = model.to(torch_device)
    if hasattr(model, "eval"):
        model.eval()
    return model


def _as_tensor(value, device: torch.device | None = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    if device is not None:
        tensor = tensor.to(device)
    return tensor.float()


def get_audio_embeddings(
    model,
    audio_paths: list[str],
    use_tensor: bool = True,
):
    """Return audio embeddings for existing audio files."""
    if not audio_paths:
        raise ValueError("audio_paths must not be empty")
    for path in audio_paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Audio file does not exist: {path}")

    LOGGER.info("Extracting audio embeddings for %d files", len(audio_paths))
    try:
        embeddings = model.get_audio_embedding_from_filelist(x=audio_paths, use_tensor=use_tensor)
    except TypeError:
        embeddings = model.get_audio_embedding_from_filelist(audio_paths, use_tensor=use_tensor)
    if use_tensor:
        return _as_tensor(embeddings)
    return embeddings


def get_text_embeddings(
    model,
    texts: list[str],
    use_tensor: bool = True,
):
    """Return text embeddings for non-empty texts."""
    cleaned = [text.strip() for text in texts]
    if not cleaned or any(not text for text in cleaned):
        raise ValueError("texts must contain non-empty strings")

    LOGGER.info("Extracting text embeddings for %d texts", len(cleaned))
    try:
        embeddings = model.get_text_embedding(cleaned, use_tensor=use_tensor)
    except TypeError:
        embeddings = model.get_text_embedding(x=cleaned, use_tensor=use_tensor)
    if use_tensor:
        return _as_tensor(embeddings)
    return embeddings


def compute_similarity(audio_emb, text_emb, normalize: bool = True) -> torch.Tensor:
    """Return a cosine similarity matrix with shape [num_audio, num_text]."""
    audio_tensor = _as_tensor(audio_emb)
    text_tensor = _as_tensor(text_emb, device=audio_tensor.device)
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0)
    if text_tensor.ndim == 1:
        text_tensor = text_tensor.unsqueeze(0)
    if normalize:
        audio_tensor = F.normalize(audio_tensor, dim=-1)
        text_tensor = F.normalize(text_tensor, dim=-1)
    return audio_tensor @ text_tensor.T


def normalize_embeddings(embeddings) -> torch.Tensor:
    return F.normalize(_as_tensor(embeddings), dim=-1)


def validate_audio_paths(audio_paths: Sequence[str]) -> list[str]:
    valid = []
    for path in audio_paths:
        if Path(path).exists():
            valid.append(str(path))
        else:
            LOGGER.warning("Skipping missing audio file: %s", path)
    return valid
