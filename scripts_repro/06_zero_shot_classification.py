#!/usr/bin/env python
"""Zero-shot audio classification with CLAP text prompts."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clap_api import compute_similarity, get_audio_embeddings, get_text_embeddings, load_clap_model
from clap_repro.utils import ensure_parent, read_json, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--class_prompt_json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint_path")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    prompts = read_json(args.class_prompt_json)
    labels = list(prompts.keys())
    texts = [prompts[label] for label in labels]
    audio_paths = sorted(
        str(p) for p in Path(args.audio_dir).glob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    )
    model = load_clap_model(device=args.device, checkpoint_path=args.checkpoint_path)
    text_emb = get_text_embeddings(model, texts, use_tensor=True)
    rows = []
    for audio_path in audio_paths:
        audio_emb = get_audio_embeddings(model, [audio_path], use_tensor=True)
        scores = torch.softmax(compute_similarity(audio_emb, text_emb, normalize=True).squeeze(0), dim=0)
        order = torch.argsort(scores, descending=True).detach().cpu().numpy().tolist()
        top = [f"{labels[i]}:{float(scores[i]):.4f}" for i in order[:5]]
        rows.append(
            {
                "audio_path": audio_path,
                "pred_label": labels[order[0]],
                "pred_score": float(scores[order[0]]),
                "top5": ";".join(top),
            }
        )
    output = ensure_parent(args.output)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "pred_label", "pred_score", "top5"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
