#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python}

"${PYTHON_BIN}" scripts_repro/07_make_webdataset.py \
  --csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --output_dir data_repro/webdataset/clotho_v2 \
  --audio_format flac \
  --sample_rate 48000 \
  --shard_size 1000
