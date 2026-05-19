#!/usr/bin/env python
"""Evaluate Clotho text-audio retrieval from extracted CLAP embeddings."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clotho import read_jsonl
from clap_repro.retrieval_eval import compute_similarity, evaluate_audio_to_text, evaluate_text_to_audio
from clap_repro.utils import ensure_parent, setup_logging, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--audio_level_jsonl", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--max_examples", type=int, default=50)
    return parser.parse_args()


def _load_split_embeddings(path: str | Path, split: str) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    split_key = "split" if "split" in data else "splits"
    splits = data[split_key].astype(str) if split_key in data else np.asarray(["train"] * len(data["audio_paths"]))
    mask = splits == split
    return {
        "audio_embeddings": data["audio_embeddings"][mask].astype(np.float32),
        "text_embeddings": data["text_embeddings"][mask].astype(np.float32),
        "audio_paths": data["audio_paths"][mask].astype(str),
        "texts": data["texts"][mask].astype(str),
    }


def _rank_of_target(scores: np.ndarray, target: int) -> tuple[int, int]:
    order = np.argsort(-scores)
    rank = int(np.where(order == target)[0][0]) + 1
    return rank, int(order[0])


def _rank_of_any(scores: np.ndarray, targets: set[int]) -> tuple[int, int]:
    order = np.argsort(-scores)
    for rank, idx in enumerate(order, start=1):
        if int(idx) in targets:
            return rank, int(order[0])
    raise ValueError("No target index was found in ranking")


def main() -> None:
    setup_logging()
    args = parse_args()

    split_rows = [row for row in read_jsonl(args.audio_level_jsonl) if row.get("split") == args.split]
    if not split_rows:
        raise ValueError(f"No audio-level rows found for split: {args.split}")

    emb = _load_split_embeddings(args.embeddings, args.split)
    audio_embedding_by_path: dict[str, np.ndarray] = {}
    for audio_path, audio_emb in zip(emb["audio_paths"], emb["audio_embeddings"]):
        audio_embedding_by_path.setdefault(str(audio_path), audio_emb)

    candidate_audio_paths = [row["audio_path"] for row in split_rows if row["audio_path"] in audio_embedding_by_path]
    if not candidate_audio_paths:
        raise ValueError("No manifest audio paths were found in the embedding file")

    audio_index = {path: idx for idx, path in enumerate(candidate_audio_paths)}
    audio_embeddings = np.stack([audio_embedding_by_path[path] for path in candidate_audio_paths])

    text_embeddings = []
    text_audio_indices = []
    text_values = []
    text_audio_paths = []
    for audio_path, text, text_emb in zip(emb["audio_paths"], emb["texts"], emb["text_embeddings"]):
        audio_path = str(audio_path)
        if audio_path not in audio_index:
            continue
        text_embeddings.append(text_emb)
        text_audio_indices.append(audio_index[audio_path])
        text_values.append(str(text))
        text_audio_paths.append(audio_path)
    if not text_embeddings:
        raise ValueError("No text embeddings matched the selected audio candidates")

    text_embeddings_arr = np.stack(text_embeddings)
    audio_to_text_indices = [[] for _ in candidate_audio_paths]
    for text_idx, audio_idx in enumerate(text_audio_indices):
        audio_to_text_indices[audio_idx].append(text_idx)

    similarity = compute_similarity(audio_embeddings, text_embeddings_arr)
    metrics = {
        "split": args.split,
        "num_audio": len(candidate_audio_paths),
        "num_text": len(text_values),
        "text_to_audio": evaluate_text_to_audio(similarity, text_audio_indices),
        "audio_to_text": evaluate_audio_to_text(similarity, audio_to_text_indices),
    }
    write_json(metrics, args.output_json)

    examples = []
    for text_idx, correct_audio_idx in enumerate(text_audio_indices):
        rank, pred_audio_idx = _rank_of_target(similarity[:, text_idx], correct_audio_idx)
        if rank > 1:
            examples.append(
                {
                    "query_type": "text_to_audio",
                    "query": text_values[text_idx],
                    "rank1_prediction": Path(candidate_audio_paths[pred_audio_idx]).name,
                    "ground_truth": Path(candidate_audio_paths[correct_audio_idx]).name,
                    "rank": rank,
                    "split": args.split,
                }
            )
        if len(examples) >= args.max_examples:
            break

    if len(examples) < args.max_examples:
        for audio_idx, correct_texts in enumerate(audio_to_text_indices):
            rank, pred_text_idx = _rank_of_any(similarity[audio_idx, :], set(correct_texts))
            if rank > 1:
                examples.append(
                    {
                        "query_type": "audio_to_text",
                        "query": Path(candidate_audio_paths[audio_idx]).name,
                        "rank1_prediction": text_values[pred_text_idx],
                        "ground_truth": " | ".join(text_values[i] for i in correct_texts[:5]),
                        "rank": rank,
                        "split": args.split,
                    }
                )
            if len(examples) >= args.max_examples:
                break

    output_csv = ensure_parent(args.output_csv)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query_type", "query", "rank1_prediction", "ground_truth", "rank", "split"])
        writer.writeheader()
        writer.writerows(examples)
    print(metrics)


if __name__ == "__main__":
    main()
