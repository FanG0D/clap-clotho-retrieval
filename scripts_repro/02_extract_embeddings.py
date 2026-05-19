#!/usr/bin/env python
"""Extract CLAP embeddings from an audio-text CSV."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clap_repro.clap_api import get_audio_embeddings, get_text_embeddings, load_clap_model
from clap_repro.data import load_audio_text_csv
from clap_repro.utils import ensure_parent, setup_logging

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--enable_fusion", default="false")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--amodel")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    df = load_audio_text_csv(args.csv)
    model = load_clap_model(
        device=args.device,
        enable_fusion=args.enable_fusion.lower() == "true",
        checkpoint_path=args.checkpoint_path,
        amodel=args.amodel,
    )

    output = ensure_parent(args.output)
    audio_cache = {}
    text_embeddings = []
    audio_embeddings = []
    kept_rows = []
    log_rows = []
    done_keys = set()

    if args.resume and output.exists():
        previous = np.load(output, allow_pickle=True)
        audio_embeddings = list(previous["audio_embeddings"])
        text_embeddings = list(previous["text_embeddings"])
        audio_paths = previous["audio_paths"].astype(str)
        texts = previous["texts"].astype(str)
        splits = previous["split"].astype(str) if "split" in previous else np.asarray(["train"] * len(audio_paths))
        for i, (audio_path, text, split) in enumerate(zip(audio_paths, texts, splits)):
            row = {"audio_path": audio_path, "text": text, "split": split}
            for key in previous.files:
                if key not in {"audio_embeddings", "text_embeddings", "audio_paths", "texts", "split"}:
                    row[key] = previous[key][i]
            kept_rows.append(row)
            done_keys.add((audio_path, text))
        LOGGER.info("Resuming from %s with %d existing samples", output, len(done_keys))

    pending = df[~df.apply(lambda row: (row["audio_path"], row["text"]) in done_keys, axis=1)]
    for start in range(0, len(pending), args.batch_size):
        batch = pending.iloc[start : start + args.batch_size]
        rows = [row.to_dict() for _, row in batch.iterrows()]
        new_audio_paths = list(dict.fromkeys(row["audio_path"] for row in rows if row["audio_path"] not in audio_cache))
        if new_audio_paths:
            try:
                audio_emb = get_audio_embeddings(model, new_audio_paths, use_tensor=True)
                audio_emb = F.normalize(audio_emb, dim=-1).detach().cpu().numpy()
                for audio_path, emb in zip(new_audio_paths, audio_emb):
                    audio_cache[audio_path] = emb
            except Exception as exc:
                LOGGER.warning("Batch audio extraction failed; falling back to per-file extraction: %s", exc)
                for audio_path in new_audio_paths:
                    try:
                        emb = get_audio_embeddings(model, [audio_path], use_tensor=True)
                        audio_cache[audio_path] = F.normalize(emb, dim=-1).detach().cpu().numpy()[0]
                    except Exception as audio_exc:
                        LOGGER.warning("Skipping audio %s: %s", audio_path, audio_exc)
                        log_rows.append({"audio_path": audio_path, "status": "failed", "message": str(audio_exc)})

        valid_rows = [row for row in rows if row["audio_path"] in audio_cache]
        if not valid_rows:
            continue
        try:
            text_emb_batch = get_text_embeddings(model, [row["text"] for row in valid_rows], use_tensor=True)
            text_emb_batch = F.normalize(text_emb_batch, dim=-1).detach().cpu().numpy()
        except Exception as exc:
            LOGGER.warning("Batch text extraction failed; falling back to per-text extraction: %s", exc)
            text_emb_batch = []
            fallback_rows = []
            for row in valid_rows:
                try:
                    emb = get_text_embeddings(model, [row["text"]], use_tensor=True)
                    text_emb_batch.append(F.normalize(emb, dim=-1).detach().cpu().numpy()[0])
                    fallback_rows.append(row)
                except Exception as text_exc:
                    LOGGER.warning("Skipping sample %s: %s", row["audio_path"], text_exc)
                    log_rows.append({"audio_path": row["audio_path"], "status": "failed", "message": str(text_exc)})
            valid_rows = fallback_rows

        for row, text_emb in zip(valid_rows, text_emb_batch):
            audio_embeddings.append(audio_cache[row["audio_path"]])
            text_embeddings.append(text_emb)
            kept_rows.append(row)
            log_rows.append({"audio_path": row["audio_path"], "status": "ok", "message": ""})

    if not kept_rows:
        raise RuntimeError("No valid samples were extracted")

    arrays = {
        "audio_embeddings": np.asarray(audio_embeddings, dtype=np.float32),
        "text_embeddings": np.asarray(text_embeddings, dtype=np.float32),
        "audio_paths": np.asarray([r["audio_path"] for r in kept_rows]),
        "texts": np.asarray([r["text"] for r in kept_rows]),
        "split": np.asarray([r.get("split", "train") for r in kept_rows]),
    }
    for column in df.columns:
        if column not in {"audio_path", "text", "split"}:
            arrays[column] = np.asarray([r.get(column, "") for r in kept_rows])
    np.savez_compressed(output, **arrays)

    log_path = output.with_name("extraction_log.csv")
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "status", "message"])
        writer.writeheader()
        writer.writerows(log_rows)
    LOGGER.info("Saved embeddings to %s", output)


if __name__ == "__main__":
    main()
