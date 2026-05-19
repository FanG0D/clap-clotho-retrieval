#!/usr/bin/env python
"""Interactive Clotho retrieval dashboard from saved CLAP embeddings."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "outputs_repro/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clotho import read_jsonl
from clap_repro.retrieval_eval import compute_similarity


MODEL_LABELS = {
    "pretrained": "Pretrained CLAP",
    "epoch5": "Fine-tuned epoch 5",
}


@dataclass
class ModelView:
    label: str
    similarity: np.ndarray
    metrics: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_level_jsonl", default="data_repro/clotho_v2/manifests/clotho_audio_level_test.jsonl")
    parser.add_argument("--comparison_json", default="outputs_repro/reports/clotho_test_retrieval_comparison.json")
    parser.add_argument("--pretrained_embeddings", default="outputs_repro/embeddings/clotho_pairs_embeddings.npz")
    parser.add_argument("--epoch5_embeddings", default="outputs_repro/embeddings/clotho_pairs_embeddings_epoch5.npz")
    parser.add_argument("--split", default="test")
    parser.add_argument("--server_name", default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=7861)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def _clean_label(text: str, limit: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "..."


def _load_metrics(path: str | Path) -> dict[str, dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    metrics = {}
    for row in rows:
        model = row["model"]
        if model in MODEL_LABELS:
            metrics[model] = row
    missing = set(MODEL_LABELS).difference(metrics)
    if missing:
        raise ValueError(f"Missing metrics for models: {sorted(missing)}")
    return metrics


def _load_split_embeddings(path: str | Path, split: str) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    splits = data["split"].astype(str)
    mask = splits == split
    return {
        "audio_embeddings": data["audio_embeddings"][mask].astype(np.float32),
        "text_embeddings": data["text_embeddings"][mask].astype(np.float32),
        "audio_paths": data["audio_paths"][mask].astype(str),
        "texts": data["texts"][mask].astype(str),
        "caption_ids": data["caption_id"][mask].astype(str) if "caption_id" in data.files else np.asarray([""] * int(mask.sum())),
    }


class DashboardData:
    def __init__(self, args: argparse.Namespace):
        self.split = args.split
        self.audio_rows = [row for row in read_jsonl(args.audio_level_jsonl) if row.get("split") == args.split]
        if not self.audio_rows:
            raise ValueError(f"No audio rows found for split: {args.split}")

        self.audio_paths = [row["audio_path"] for row in self.audio_rows]
        self.audio_names = [row["file_name"] for row in self.audio_rows]
        self.audio_to_captions = {row["audio_path"]: row["captions"] for row in self.audio_rows}
        self.audio_index = {path: idx for idx, path in enumerate(self.audio_paths)}

        self.metrics = _load_metrics(args.comparison_json)
        self.models = {
            "pretrained": self._load_model("pretrained", args.pretrained_embeddings),
            "epoch5": self._load_model("epoch5", args.epoch5_embeddings),
        }

        self.caption_choices = self._build_caption_choices()
        self.audio_choices = [
            f"{idx:04d} | {self.audio_names[idx]}" for idx in range(len(self.audio_paths))
        ]

    def _load_model(self, key: str, embeddings_path: str | Path) -> ModelView:
        emb = _load_split_embeddings(embeddings_path, self.split)
        audio_embedding_by_path: dict[str, np.ndarray] = {}
        for audio_path, audio_emb in zip(emb["audio_paths"], emb["audio_embeddings"]):
            audio_embedding_by_path.setdefault(str(audio_path), audio_emb)

        missing = [path for path in self.audio_paths if path not in audio_embedding_by_path]
        if missing:
            raise ValueError(f"{key} embeddings missing {len(missing)} manifest audio paths")
        audio_embeddings = np.stack([audio_embedding_by_path[path] for path in self.audio_paths])

        text_embeddings = []
        text_values = []
        text_audio_indices = []
        text_caption_ids = []
        for text, audio_path, text_emb, caption_id in zip(
            emb["texts"], emb["audio_paths"], emb["text_embeddings"], emb["caption_ids"]
        ):
            audio_path = str(audio_path)
            if audio_path not in self.audio_index:
                continue
            text_values.append(str(text))
            text_audio_indices.append(self.audio_index[audio_path])
            text_caption_ids.append(str(caption_id))
            text_embeddings.append(text_emb)

        if not text_embeddings:
            raise ValueError(f"{key} embeddings have no text rows for split {self.split}")
        if not hasattr(self, "texts"):
            self.texts = text_values
            self.text_audio_indices = text_audio_indices
            self.text_caption_ids = text_caption_ids
        elif self.texts != text_values:
            raise ValueError(f"{key} text order differs from the first loaded embedding file")

        similarity = compute_similarity(audio_embeddings, np.stack(text_embeddings))
        return ModelView(label=MODEL_LABELS[key], similarity=similarity, metrics=self.metrics[key])

    def _build_caption_choices(self) -> list[str]:
        choices = []
        for idx, (text, audio_idx, caption_id) in enumerate(
            zip(self.texts, self.text_audio_indices, self.text_caption_ids)
        ):
            name = self.audio_names[audio_idx]
            cap = caption_id or f"caption_{idx}"
            choices.append(f"{idx:05d} | {name} | {cap} | {_clean_label(text)}")
        return choices

    @staticmethod
    def index_from_choice(choice: str) -> int:
        return int(str(choice).split("|", 1)[0].strip())


def make_metrics_table(data: DashboardData) -> pd.DataFrame:
    rows = []
    for key in MODEL_LABELS:
        row = data.metrics[key]
        rows.append(
            {
                "model": MODEL_LABELS[key],
                "T2A R@1": row["text_to_audio_R@1"],
                "T2A R@5": row["text_to_audio_R@5"],
                "T2A R@10": row["text_to_audio_R@10"],
                "T2A median rank": row["text_to_audio_median_rank"],
                "A2T R@1": row["audio_to_text_R@1"],
                "A2T R@5": row["audio_to_text_R@5"],
                "A2T R@10": row["audio_to_text_R@10"],
                "A2T median rank": row["audio_to_text_median_rank"],
            }
        )
    return pd.DataFrame(rows)


def make_metrics_plot(data: DashboardData):
    metrics = ["R@1", "R@5", "R@10"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    colors = ["#4C78A8", "#F58518"]
    for ax, direction, title in [
        (axes[0], "text_to_audio", "Text to Audio"),
        (axes[1], "audio_to_text", "Audio to Text"),
    ]:
        x = np.arange(len(metrics))
        width = 0.36
        for offset, key in [(-width / 2, "pretrained"), (width / 2, "epoch5")]:
            vals = [data.metrics[key][f"{direction}_{metric}"] for metric in metrics]
            ax.bar(x + offset, vals, width=width, label=MODEL_LABELS[key], color=colors[0 if key == "pretrained" else 1])
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 0.7)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Recall")
    axes[1].legend(loc="upper left", fontsize=8)
    return fig


def caption_search(data: DashboardData, model_key: str, caption_choice: str, top_k: int):
    text_idx = data.index_from_choice(caption_choice)
    model = data.models[model_key]
    correct_audio_idx = data.text_audio_indices[text_idx]
    scores = model.similarity[:, text_idx]
    order = np.argsort(-scores)[: int(top_k)]
    rank = int(np.where(np.argsort(-scores) == correct_audio_idx)[0][0]) + 1

    rows = []
    for display_rank, audio_idx in enumerate(order, start=1):
        hit = audio_idx == correct_audio_idx
        rows.append(
            {
                "rank": display_rank,
                "hit": "YES" if hit else "",
                "score": float(scores[audio_idx]),
                "file_name": data.audio_names[audio_idx],
                "captions": " | ".join(data.audio_to_captions[data.audio_paths[audio_idx]]),
            }
        )
    summary = (
        f"**Model:** {model.label}\n\n"
        f"**Query caption:** {data.texts[text_idx]}\n\n"
        f"**Ground truth audio:** `{data.audio_names[correct_audio_idx]}`\n\n"
        f"**Ground truth rank:** {rank}"
    )
    return summary, data.audio_paths[correct_audio_idx], data.audio_paths[int(order[0])], pd.DataFrame(rows)


def audio_search(data: DashboardData, model_key: str, audio_choice: str, top_k: int):
    audio_idx = data.index_from_choice(audio_choice)
    model = data.models[model_key]
    scores = model.similarity[audio_idx, :]
    correct_texts = {i for i, idx in enumerate(data.text_audio_indices) if idx == audio_idx}
    order = np.argsort(-scores)[: int(top_k)]
    all_order = np.argsort(-scores)
    first_hit = next(rank for rank, text_idx in enumerate(all_order, start=1) if int(text_idx) in correct_texts)

    rows = []
    for display_rank, text_idx in enumerate(order, start=1):
        hit = int(text_idx) in correct_texts
        rows.append(
            {
                "rank": display_rank,
                "hit": "YES" if hit else "",
                "score": float(scores[text_idx]),
                "caption": data.texts[text_idx],
                "source_audio": data.audio_names[data.text_audio_indices[text_idx]],
            }
        )
    summary = (
        f"**Model:** {model.label}\n\n"
        f"**Query audio:** `{data.audio_names[audio_idx]}`\n\n"
        f"**Ground truth captions:**\n"
        + "\n".join(f"- {caption}" for caption in data.audio_to_captions[data.audio_paths[audio_idx]])
        + f"\n\n**First correct caption rank:** {first_hit}"
    )
    return summary, data.audio_paths[audio_idx], pd.DataFrame(rows)


def build_app(data: DashboardData):
    import gradio as gr

    with gr.Blocks(title="Clotho Retrieval Dashboard") as demo:
        gr.Markdown("# Clotho Retrieval Dashboard")
        gr.Markdown("Pretrained CLAP and the epoch 5 fine-tuned checkpoint are compared on the same Clotho test embeddings.")

        with gr.Row():
            metrics_plot = gr.Plot(value=make_metrics_plot(data), label="Recall comparison")
            metrics_table = gr.Dataframe(value=make_metrics_table(data), label="Metrics", interactive=False)

        with gr.Tabs():
            with gr.Tab("Text to Audio"):
                with gr.Row():
                    t_model = gr.Radio(
                        choices=[("Pretrained CLAP", "pretrained"), ("Fine-tuned epoch 5", "epoch5")],
                        value="epoch5",
                        label="Model",
                    )
                    t_top_k = gr.Slider(3, 20, value=10, step=1, label="Top K")
                t_caption = gr.Dropdown(choices=data.caption_choices, value=data.caption_choices[0], label="Query caption")
                t_button = gr.Button("Search audio")
                t_summary = gr.Markdown()
                with gr.Row():
                    t_gt_audio = gr.Audio(type="filepath", label="Ground truth audio")
                    t_top_audio = gr.Audio(type="filepath", label="Rank 1 prediction")
                t_results = gr.Dataframe(label="Top audio results", interactive=False)
                t_button.click(
                    lambda model_key, caption_choice, top_k: caption_search(data, model_key, caption_choice, top_k),
                    inputs=[t_model, t_caption, t_top_k],
                    outputs=[t_summary, t_gt_audio, t_top_audio, t_results],
                )

            with gr.Tab("Audio to Text"):
                with gr.Row():
                    a_model = gr.Radio(
                        choices=[("Pretrained CLAP", "pretrained"), ("Fine-tuned epoch 5", "epoch5")],
                        value="epoch5",
                        label="Model",
                    )
                    a_top_k = gr.Slider(3, 20, value=10, step=1, label="Top K")
                a_audio = gr.Dropdown(choices=data.audio_choices, value=data.audio_choices[0], label="Query audio")
                a_button = gr.Button("Search captions")
                a_summary = gr.Markdown()
                a_player = gr.Audio(type="filepath", label="Query audio")
                a_results = gr.Dataframe(label="Top caption results", interactive=False)
                a_button.click(
                    lambda model_key, audio_choice, top_k: audio_search(data, model_key, audio_choice, top_k),
                    inputs=[a_model, a_audio, a_top_k],
                    outputs=[a_summary, a_player, a_results],
                )

    return demo


def main() -> None:
    args = parse_args()
    data = DashboardData(args)
    demo = build_app(data)
    demo.launch(server_name=args.server_name, server_port=args.server_port, share=args.share)


if __name__ == "__main__":
    main()
