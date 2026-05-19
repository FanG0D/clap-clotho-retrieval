# CLAP 复现工作区

本工作区用于复现 LAION-CLAP 的文本-音频语义匹配流程，并在冻结 CLAP embedding 的基础上训练轻量 matching head。

## 基本原理

CLAP 将音频和文本编码到同一个向量空间。推理时分别提取 audio embedding 与 text embedding，再用余弦相似度得到匹配分数。完整预训练依赖大规模音频-文本数据和 WebDataset，因此本项目主线先做推理复现、embedding 提取和轻量训练。

## 环境安装

推荐 Python 3.10。GPU 环境可按服务器 CUDA 版本安装 PyTorch，例如 CUDA 12.1：

```bash
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_repro.txt
```

检查环境：

```bash
python scripts_repro/00_check_env.py
```

## 快速推理

```bash
python scripts_repro/01_quick_infer.py \
  --audio data_repro/examples/test.wav \
  --texts "forest ambience" "city traffic" "piano music" \
  --device cuda
```

也可以从文本文件读取候选：

```bash
python scripts_repro/01_quick_infer.py \
  --audio data_repro/examples/test.wav \
  --text_file data_repro/examples/candidate_texts.txt \
  --device cuda
```

结果保存到 `outputs_repro/predictions/quick_infer_result.csv`。

## 数据格式

音频-文本配对 CSV 至少包含：

```csv
audio_path,text,split
data/audio/forest_001.wav,forest ambience with birds and wind,train
```

如果做体验评分，可增加 `match_score`、`naturalness`、`immersion` 等列。

## Embedding 提取

```bash
python scripts_repro/02_extract_embeddings.py \
  --csv data_repro/examples/audio_text_pairs.csv \
  --output outputs_repro/embeddings/audio_text_embeddings.npz \
  --device cuda
```

NPZ 中包含 `audio_embeddings`、`text_embeddings`、`audio_paths`、`texts`、`split`，并保留额外标签或评分列。

## 轻量 Matching Head

先构造或准备包含标签的 embedding NPZ。最小 dummy 流程：

```bash
python scripts_repro/11_make_dummy_data.py \
  --output outputs_repro/embeddings/dummy_embeddings.npz \
  --num_samples 200 \
  --embedding_dim 512
```

训练：

```bash
python scripts_repro/04_train_matching_head.py \
  --npz outputs_repro/embeddings/dummy_embeddings.npz \
  --task binary_matching \
  --epochs 3 \
  --batch_size 32 \
  --output_dir outputs_repro/checkpoints/dummy_matching
```

输出包含 `best.pt`、`last.pt`、`config.json`、`train_log.csv`、`metrics.json`。

## 检索评估

```bash
python scripts_repro/05_evaluate_retrieval.py \
  --npz outputs_repro/embeddings/audio_text_embeddings.npz \
  --split test \
  --output outputs_repro/reports/retrieval_metrics.json
```

指标包含 R@K、mean rank、median rank 和 mAP@10。

## Clotho v2.1 数据集

当前工作区已经支持 Clotho v2.1 下载、manifest 生成、完整性验证、检索评估和 WebDataset 构建。

```bash
python scripts_repro/12_download_clotho_v2.py \
  --root data_repro/clotho_v2 \
  --splits development validation evaluation \
  --check_md5

python scripts_repro/13_prepare_clotho_manifest.py \
  --root data_repro/clotho_v2 \
  --output_dir data_repro/clotho_v2/manifests

python scripts_repro/14_validate_clotho.py \
  --pairs_csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --audio_level_jsonl data_repro/clotho_v2/manifests/clotho_audio_level_all.jsonl
```

提取 Clotho embeddings 后可做 text-audio retrieval：

```bash
python scripts_repro/02_extract_embeddings.py \
  --csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --output outputs_repro/embeddings/clotho_pairs_embeddings.npz \
  --device cuda \
  --batch_size 32 \
  --enable_fusion false

python scripts_repro/15_eval_clotho_retrieval.py \
  --embeddings outputs_repro/embeddings/clotho_pairs_embeddings.npz \
  --audio_level_jsonl data_repro/clotho_v2/manifests/clotho_audio_level_test.jsonl \
  --split test \
  --output_json outputs_repro/reports/clotho_test_retrieval_metrics.json \
  --output_csv outputs_repro/predictions/clotho_test_retrieval_examples.csv
```

可视化对比 pretrained 和 fine-tuned epoch 5 的 Clotho retrieval 结果：

```bash
python scripts_repro/17_clotho_retrieval_dashboard.py \
  --server_name 127.0.0.1 \
  --server_port 17861
```

如果要用官方 CLAP 训练入口微调，先构建 WebDataset：

```bash
bash scripts_repro/16_prepare_clotho_webdataset.sh
```

## 零样本分类

```bash
python scripts_repro/06_zero_shot_classification.py \
  --audio_dir data_repro/examples \
  --class_prompt_json data_repro/examples/class_labels.json \
  --output outputs_repro/predictions/zero_shot_predictions.csv \
  --device cuda
```

## Gradio Demo

```bash
python scripts_repro/10_app_gradio.py --device cuda
```

可选加载 matching head：

```bash
python scripts_repro/10_app_gradio.py \
  --device cuda \
  --matching_checkpoint outputs_repro/checkpoints/dummy_matching/best.pt
```

## WebDataset 构建

```bash
python scripts_repro/07_make_webdataset.py \
  --csv data_repro/examples/audio_text_pairs.csv \
  --output_dir data_repro/webdataset/clotho_like \
  --audio_format flac \
  --sample_rate 48000 \
  --shard_size 1000
```

输出按 `train`、`valid`、`test` 分目录，每个样本包含音频和 json caption。

## 官方训练脚本单机化

首次使用官方 CLAP checkpoint 做 fine-tune 时，先把 `laion_clap` 下载的原始 checkpoint 转成仅包含模型权重的 state dict，避免官方训练脚本把预训练 epoch 和 optimizer 一起恢复：

```bash
python scripts_repro/12_prepare_clap_finetune_checkpoint.py \
  --input path/to/630k-audioset-best.pt \
  --output outputs_repro/checkpoints/clap_pretrained_state_dict.pt
```

单卡：

```bash
PYTHON_BIN=python \
DATASET_PATH=./data_repro/webdataset \
DATASET_NAME=clotho_v2 \
PRETRAINED_CLAP=./outputs_repro/checkpoints/clap_pretrained_state_dict.pt \
bash scripts_repro/08_train_clap_single_gpu.sh
```

多卡：

```bash
PYTHON_BIN=python \
DATASET_PATH=./data_repro/webdataset \
DATASET_NAME=clotho_v2 \
PRETRAINED_CLAP=./outputs_repro/checkpoints/clap_pretrained_state_dict.pt \
bash scripts_repro/09_train_clap_torchrun.sh
```

这些脚本依赖官方 `laion_clap.training.main` 和真实 WebDataset 数据。小数据实验建议优先使用 frozen embedding + matching head。

最小冒烟训练可以使用更小参数：

```bash
PYTHON_BIN=python \
BATCH_SIZE=2 EPOCHS=1 WORKERS=1 LR=1e-6 WARMUP=0 NO_EVAL=true \
RUN_NAME=smoke_gpu \
LOG_DIR=./outputs_repro/logs/clap_finetune_smoke \
bash scripts_repro/08_train_clap_single_gpu.sh
```

## 常见问题

完整 CLAP 训练不是必须项。它成本高、数据准备复杂，快速项目闭环建议使用预训练 CLAP 推理、embedding 提取、轻量 matching head、检索评估和 Demo。

官方完整训练数据不能直接完整下载。需要自行准备音频-文本数据，并整理成 CSV 或 WebDataset。

音频建议统一为 mono、48 kHz。WebDataset fine-tune 时推荐 flac。
