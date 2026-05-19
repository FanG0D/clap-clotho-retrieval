#!/usr/bin/env bash
set -e

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=${HF_HOME:-./outputs_repro/hf_cache}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-./outputs_repro/hf_cache/transformers}
export WANDB_MODE=${WANDB_MODE:-offline}

PYTHON_BIN=${PYTHON_BIN:-python}
TORCHRUN_BIN=${TORCHRUN_BIN:-torchrun}
CLAP_PACKAGE_DIR=${CLAP_PACKAGE_DIR:-$($PYTHON_BIN -c 'import importlib.util, pathlib; spec=importlib.util.find_spec("laion_clap"); print(pathlib.Path(spec.origin).parent if spec else "")')}
export PYTHONPATH="${CLAP_PACKAGE_DIR}:${PYTHONPATH:-}"

NPROC_PER_NODE=${NPROC_PER_NODE:-2}
MASTER_PORT=${MASTER_PORT:-29501}
DATASET_PATH=${DATASET_PATH:-./data_repro/webdataset}
LOG_DIR=${LOG_DIR:-./outputs_repro/logs/clap_finetune_ddp}
DATASET_NAME=${DATASET_NAME:-clotho_like}
DATASET_INFO=${DATASET_INFO:-train}
RUN_NAME=${RUN_NAME:-clap_torchrun}
PRETRAINED_CLAP=${PRETRAINED_CLAP:-./outputs_repro/checkpoints/clap_pretrained_state_dict.pt}
BATCH_SIZE=${BATCH_SIZE:-16}
EPOCHS=${EPOCHS:-5}
WORKERS=${WORKERS:-4}
LR=${LR:-1e-5}
WARMUP=${WARMUP:-100}
SAVE_TOP_PERFORMANCE=${SAVE_TOP_PERFORMANCE:-0}
FREEZE_TEXT=${FREEZE_TEXT:-true}
NO_EVAL=${NO_EVAL:-false}

EXTRA_ARGS=()
if [[ -n "$PRETRAINED_CLAP" ]]; then
  EXTRA_ARGS+=(--resume "$PRETRAINED_CLAP")
fi
if [[ "$FREEZE_TEXT" == "true" ]]; then
  EXTRA_ARGS+=(--freeze-text)
fi
if [[ "$NO_EVAL" == "true" ]]; then
  EXTRA_ARGS+=(--no-eval)
fi

"$TORCHRUN_BIN" --nproc_per_node=$NPROC_PER_NODE --master_port=$MASTER_PORT \
  -m laion_clap.training.main \
  -- \
  --save-frequency 1 \
  --save-top-performance "$SAVE_TOP_PERFORMANCE" \
  --save-most-recent \
  --name "$RUN_NAME" \
  --dataset-type="webdataset" \
  --datasetpath "$DATASET_PATH" \
  --precision="fp32" \
  --batch-size="$BATCH_SIZE" \
  --lr="$LR" \
  --wd=0.0 \
  --epochs="$EPOCHS" \
  --workers="$WORKERS" \
  --amodel HTSAT-tiny \
  --tmodel roberta \
  --warmup "$WARMUP" \
  --datasetnames "$DATASET_NAME" \
  --datasetinfos "$DATASET_INFO" \
  --top-k-checkpoint-select-dataset="${DATASET_NAME}-test" \
  --top-k-checkpoint-select-metric="mAP@10" \
  --logs "$LOG_DIR" \
  --seed 3407 \
  --gather-with-grad \
  --optimizer "adam" \
  --data-filling "repeatpad" \
  --data-truncating "rand_trunc" \
  "${EXTRA_ARGS[@]}"
