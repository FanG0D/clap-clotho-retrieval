#!/usr/bin/env python
"""Gradio demo for CLAP audio-text matching."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clap_api import compute_similarity, get_audio_embeddings, get_text_embeddings, load_clap_model
from clap_repro.models import MatchingMLP
from clap_repro.utils import ensure_parent, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--matching_checkpoint")
    parser.add_argument("--server_name", default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=7860)
    return parser.parse_args()


def load_matching_head(path: str | None, device: torch.device):
    if not path:
        return None
    ckpt = torch.load(path, map_location=device)
    model = MatchingMLP(ckpt["embedding_dim"], **{k: ckpt["config"].get(k) for k in ["hidden_dim", "dropout"]})
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    setup_logging()
    args = parse_args()
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("gradio is required. Install it with `pip install gradio`.") from exc

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    clap_model = load_clap_model(device=str(device))
    matching_head = load_matching_head(args.matching_checkpoint, device)

    def rank(audio_path, candidate_texts, match_score=0.0, naturalness=0.0, immersion=0.0):
        texts = [line.strip() for line in candidate_texts.splitlines() if line.strip()]
        if not audio_path or not texts:
            return [], "Missing audio or candidate texts."
        audio_emb = get_audio_embeddings(clap_model, [audio_path], use_tensor=True).to(device)
        text_emb = get_text_embeddings(clap_model, texts, use_tensor=True).to(device)
        scores = compute_similarity(audio_emb, text_emb, normalize=True).squeeze(0)
        if matching_head is not None:
            with torch.no_grad():
                head_scores = torch.sigmoid(matching_head(audio_emb.repeat(len(texts), 1), text_emb))
            scores = 0.5 * scores + 0.5 * head_scores
        order = torch.argsort(scores, descending=True).detach().cpu().numpy().tolist()
        rows = [[i + 1, texts[idx], float(scores[idx])] for i, idx in enumerate(order)]
        feedback_path = ensure_parent("outputs_repro/reports/user_feedback.csv")
        write_header = not feedback_path.exists()
        with feedback_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["audio_path", "match_score", "naturalness", "immersion"])
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "audio_path": audio_path,
                    "match_score": match_score,
                    "naturalness": naturalness,
                    "immersion": immersion,
                }
            )
        return rows, "Saved feedback."

    with gr.Blocks(title="CLAP Audio-Text Matching") as demo:
        gr.Markdown("# CLAP Audio-Text Matching")
        audio = gr.Audio(type="filepath", label="Audio")
        texts = gr.Textbox(lines=6, label="Candidate texts", value="forest ambience\ncity traffic\npiano music")
        with gr.Row():
            match_score = gr.Slider(0, 5, value=0, step=0.1, label="Match score")
            naturalness = gr.Slider(0, 5, value=0, step=0.1, label="Naturalness")
            immersion = gr.Slider(0, 5, value=0, step=0.1, label="Immersion")
        button = gr.Button("Rank")
        table = gr.Dataframe(headers=["Rank", "Text", "Score"], label="Results")
        status = gr.Textbox(label="Status")
        button.click(rank, inputs=[audio, texts, match_score, naturalness, immersion], outputs=[table, status])

    demo.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
