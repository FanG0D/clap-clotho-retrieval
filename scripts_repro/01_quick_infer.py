#!/usr/bin/env python
"""Run quick audio-to-text CLAP similarity inference."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clap_api import compute_similarity, get_audio_embeddings, get_text_embeddings, load_clap_model
from clap_repro.data import read_text_candidates
from clap_repro.utils import ensure_parent, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--texts", nargs="*")
    parser.add_argument("--text_file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--enable_fusion", default="false")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--amodel")
    parser.add_argument("--output", default="outputs_repro/predictions/quick_infer_result.csv")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    texts = read_text_candidates(args.texts, args.text_file)
    model = load_clap_model(
        device=args.device,
        enable_fusion=args.enable_fusion.lower() == "true",
        checkpoint_path=args.checkpoint_path,
        amodel=args.amodel,
    )
    audio_emb = get_audio_embeddings(model, [args.audio], use_tensor=True)
    text_emb = get_text_embeddings(model, texts, use_tensor=True)
    scores = compute_similarity(audio_emb, text_emb, normalize=True).squeeze(0).detach().cpu().numpy()
    order = scores.argsort()[::-1]

    print(f"Audio: {args.audio}\n")
    print("Rank\tScore\tText")
    rows = []
    for rank, idx in enumerate(order, 1):
        row = {"rank": rank, "score": float(scores[idx]), "text": texts[idx], "audio_path": args.audio}
        rows.append(row)
        print(f"{rank}\t{scores[idx]:.4f}\t{texts[idx]}")

    output = ensure_parent(args.output)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "score", "text", "audio_path"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
