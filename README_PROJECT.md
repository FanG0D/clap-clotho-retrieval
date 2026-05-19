# CLAP 音频-文本检索复现、Clotho v2.1 微调与可视化

本项目基于 LAION-CLAP 进行工程化复现，完成了从环境搭建、预训练 CLAP 推理、Clotho v2.1 数据集下载与整理、WebDataset 构建、官方训练入口微调，到离线检索评估和 Gradio 检索可视化的一套完整流程。

项目核心思想是：CLAP 将音频和文本编码到同一个语义向量空间，检索时分别提取 audio embedding 与 text embedding，再用余弦相似度排序。当前工程同时保留了两条路线：

```text
预训练 CLAP 直接提取 embedding -> 零样本音频-文本检索
Clotho v2.1 上继续微调 CLAP -> 重新提取 embedding -> 与预训练 baseline 公平对比
```

## 项目亮点

- 支持 LAION-CLAP 预训练权重加载、快速音频-文本匹配和零样本分类。
- 支持 Clotho v2.1 数据集下载、MD5 校验、解压、manifest 生成和完整性验证。
- 支持将 Clotho v2.1 转换为官方训练脚本需要的 WebDataset 格式。
- 支持单卡和多卡 `torchrun` 方式调用官方 `laion_clap.training.main` 微调。
- 支持对 pretrained、epoch 4、epoch 5 等 checkpoint 提取同一份 Clotho test embeddings。
- 支持 Text-to-Audio 与 Audio-to-Text 双向检索评估。
- 输出 R@1、R@5、R@10、mean rank、median rank、mAP@10 等指标。
- 提供 Gradio dashboard，可选择一条 caption 或 audio，查看 top-k 检索结果、分数、正确答案和命中高亮。
- 增加了数据验证和检索评估单元测试，方便后续改动时回归检查。

## 当前实验结果

当前已完成 Clotho v2.1 上的 4 GPU 微调实验，并用同一份 Clotho test split、同一个离线 retrieval 脚本，对 pretrained baseline、epoch 4 和 epoch 5 进行了公平对比。

评估规模：

```text
test audio: 1045
test captions: 5225
每条音频对应 5 条 caption
```

| Model | Text->Audio R@1 | Text->Audio R@5 | Text->Audio R@10 | Text->Audio Median Rank | Audio->Text R@1 | Audio->Text R@5 | Audio->Text R@10 | Audio->Text Median Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | 0.1491 | 0.3776 | 0.4982 | 11 | 0.2010 | 0.4478 | 0.5885 | 7 |
| Fine-tuned epoch 4 | 0.1826 | 0.4354 | 0.5682 | 8 | 0.2124 | 0.4842 | 0.6335 | 6 |
| Fine-tuned epoch 5 | 0.1833 | 0.4454 | 0.5811 | 7 | 0.2086 | 0.4813 | 0.6325 | 6 |

epoch 5 相比 pretrained 的主要提升：

| Direction | R@1 delta | R@5 delta | R@10 delta |
|---|---:|---:|---:|
| Text->Audio | +0.0343 | +0.0678 | +0.0829 |
| Audio->Text | +0.0077 | +0.0335 | +0.0440 |

主要产物：

```text
outputs_repro/checkpoints/clap_pretrained_state_dict.pt
outputs_repro/checkpoints/clotho_v2_epoch_4_state_dict_loader.pt
outputs_repro/checkpoints/clotho_v2_epoch_5_state_dict_loader.pt
outputs_repro/embeddings/clotho_pairs_embeddings.npz
outputs_repro/embeddings/clotho_pairs_embeddings_epoch4.npz
outputs_repro/embeddings/clotho_pairs_embeddings_epoch5.npz
outputs_repro/reports/clotho_test_retrieval_comparison.json
outputs_repro/reports/clotho_test_retrieval_comparison.csv
```

## 方法概述

整体架构：

```text
audio waveform
  -> CLAP audio encoder
  -> L2-normalized audio embedding

caption text
  -> CLAP text encoder
  -> L2-normalized text embedding

audio embedding x text embedding
  -> cosine similarity
  -> retrieval ranking
```

CLAP 预训练模型已经在大规模音频-文本数据上学到通用跨模态表征。Clotho v2.1 微调的目的不是从零训练 CLAP，而是让模型更适配 Clotho 的 caption 风格、音频片段长度和检索分布。

### 为什么做离线公平对比

官方训练脚本会在 WebDataset batch 流程内计算 retrieval 指标，适合监控训练过程。但为了清楚比较 pretrained 与 fine-tuned checkpoint，本项目额外使用统一流程：

```text
同一份 Clotho test manifest
同一个 embedding 提取脚本
同一个 retrieval 评估脚本
同一套 audio/caption ground truth
```

这样得到的 pretrained、epoch 4、epoch 5 结果更适合作为 checkpoint 之间的横向对比。

## 数据集：Clotho v2.1

Clotho 是音频 caption 数据集，每条音频通常对应 5 条自然语言描述。本项目使用 Clotho v2.1 的 development、validation、evaluation 三个 split，并映射为训练流程常用的 train、val、test：

| Clotho 原始 split | 本项目 split | Audio 数 | Caption pair 数 |
|---|---|---:|---:|
| development | train | 3837 | 19185 |
| validation | val | 1044 | 5220 |
| evaluation | test | 1045 | 5225 |

当前 manifest 验证结果：

```text
num_pairs: 29630
num_audio: 5926
duplicate_pairs: 0
num_errors: 0
```

数据位置：

```text
data_repro/clotho_v2/raw/
data_repro/clotho_v2/audio/development/
data_repro/clotho_v2/audio/validation/
data_repro/clotho_v2/audio/evaluation/
data_repro/clotho_v2/manifests/
```

主要 manifest：

```text
data_repro/clotho_v2/manifests/clotho_pairs_all.csv
data_repro/clotho_v2/manifests/clotho_pairs_train.csv
data_repro/clotho_v2/manifests/clotho_pairs_val.csv
data_repro/clotho_v2/manifests/clotho_pairs_test.csv
data_repro/clotho_v2/manifests/clotho_audio_level_test.jsonl
```

## 目录结构

```text
CLAP/
├── clap_repro/
│   ├── clap_api.py
│   ├── clotho.py
│   ├── data.py
│   ├── metrics.py
│   ├── models.py
│   ├── retrieval_eval.py
│   ├── train_utils.py
│   └── webdataset_utils.py
├── scripts_repro/
│   ├── 00_check_env.py
│   ├── 01_quick_infer.py
│   ├── 02_extract_embeddings.py
│   ├── 04_train_matching_head.py
│   ├── 05_evaluate_retrieval.py
│   ├── 06_zero_shot_classification.py
│   ├── 07_make_webdataset.py
│   ├── 08_train_clap_single_gpu.sh
│   ├── 09_train_clap_torchrun.sh
│   ├── 10_app_gradio.py
│   ├── 12_download_clotho_v2.py
│   ├── 12_prepare_clap_finetune_checkpoint.py
│   ├── 13_prepare_clotho_manifest.py
│   ├── 14_validate_clotho.py
│   ├── 15_eval_clotho_retrieval.py
│   ├── 16_prepare_clotho_webdataset.sh
│   └── 17_clotho_retrieval_dashboard.py
├── data_repro/
│   ├── clotho_v2/
│   └── webdataset/clotho_v2/
├── outputs_repro/
│   ├── checkpoints/
│   ├── embeddings/
│   ├── logs/
│   ├── predictions/
│   └── reports/
├── tests_repro/
├── README_REPRO.md
└── README_PROJECT.md
```

## 环境配置

推荐使用独立 conda 环境，例如：

```bash
conda create -n clap_repro python=3.10
conda activate clap_repro
```

推荐在项目根目录执行：

```bash
cd CLAP
PYTHON_BIN=python
```

检查环境：

```bash
$PYTHON_BIN scripts_repro/00_check_env.py
```

如果需要安装依赖：

```bash
pip install -r requirements_repro.txt
```

如果需要通过 Hugging Face 镜像下载模型或数据，建议只在对应 tmux 窗口内设置环境变量，不要污染其他进程：

```bash
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
export HF_ENDPOINT=https://hf-mirror.com
```

## Clotho 数据准备

下载并校验 Clotho v2.1：

```bash
$PYTHON_BIN scripts_repro/12_download_clotho_v2.py \
  --root data_repro/clotho_v2 \
  --splits development validation evaluation \
  --check_md5
```

生成 manifest：

```bash
$PYTHON_BIN scripts_repro/13_prepare_clotho_manifest.py \
  --root data_repro/clotho_v2 \
  --output_dir data_repro/clotho_v2/manifests
```

验证 manifest 与音频文件：

```bash
$PYTHON_BIN scripts_repro/14_validate_clotho.py \
  --pairs_csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --audio_level_jsonl data_repro/clotho_v2/manifests/clotho_audio_level_all.jsonl
```

验证报告：

```text
outputs_repro/reports/clotho_validation_report.json
outputs_repro/reports/clotho_validation_errors.csv
```

## WebDataset 构建

官方 LAION-CLAP 训练入口使用 WebDataset。当前工程已将 Clotho v2.1 构建到：

```text
data_repro/webdataset/clotho_v2/
```

重新构建：

```bash
bash scripts_repro/16_prepare_clotho_webdataset.sh
```

构建结果：

```text
train: 19185 samples
valid: 5220 samples
test: 5225 samples
```

每个 split 目录内包含 tar shard 和 `sizes.json`，供官方训练脚本读取。

## 预训练权重准备

LAION-CLAP pip 包下载的 checkpoint 包含模型、优化器和训练状态。为了做 fine-tune，本项目将其转换为纯模型 state dict：

```bash
$PYTHON_BIN scripts_repro/12_prepare_clap_finetune_checkpoint.py \
  --input path/to/630k-audioset-best.pt \
  --output outputs_repro/checkpoints/clap_pretrained_state_dict.pt
```

多卡 DDP 微调需要 DDP key 前缀版本：

```text
outputs_repro/checkpoints/clap_pretrained_state_dict_ddp.pt
```

离线 embedding 提取使用 loader-compatible checkpoint：

```text
outputs_repro/checkpoints/clotho_v2_epoch_4_state_dict_loader.pt
outputs_repro/checkpoints/clotho_v2_epoch_5_state_dict_loader.pt
```

这些 loader-compatible checkpoint 补齐了 LAION loader 期望的 `text_branch.embeddings.position_ids` 字段，便于用同一套推理脚本加载。

## CLAP 微调

单卡训练入口：

```bash
PYTHON_BIN=python \
DATASET_PATH=./data_repro/webdataset \
DATASET_NAME=clotho_v2 \
PRETRAINED_CLAP=./outputs_repro/checkpoints/clap_pretrained_state_dict.pt \
bash scripts_repro/08_train_clap_single_gpu.sh
```

多卡训练入口：

```bash
PYTHON_BIN=python \
DATASET_PATH=./data_repro/webdataset \
DATASET_NAME=clotho_v2 \
PRETRAINED_CLAP=./outputs_repro/checkpoints/clap_pretrained_state_dict.pt \
bash scripts_repro/09_train_clap_torchrun.sh
```

当前正式实验使用 4 张 GPU 完成 5 个 epoch，run 目录为：

```text
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/
```

主要训练产物：

```text
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_1.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_2.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_3.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_4.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_5.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/epoch_latest.pt
outputs_repro/logs/clap_finetune_clotho_v2/clotho_v2_4gpu_20260518_2252/checkpoints/results.jsonl
```

官方训练日志中的 test 指标显示，epoch 4/5 相比 epoch 0 有明显提升：

| Epoch | Official Text->Audio R@10 | Official Audio->Text R@10 | Text->Audio mAP@10 | Audio->Text mAP@10 |
|---:|---:|---:|---:|---:|
| 0 | 0.2285 | 0.2452 | 0.0776 | 0.0904 |
| 4 | 0.2789 | 0.2746 | 0.1013 | 0.1012 |
| 5 | 0.2767 | 0.2760 | 0.0994 | 0.1009 |

## Embedding 提取

预训练 baseline：

```bash
$PYTHON_BIN scripts_repro/02_extract_embeddings.py \
  --csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --output outputs_repro/embeddings/clotho_pairs_embeddings.npz \
  --device cuda \
  --batch_size 32 \
  --enable_fusion false
```

epoch 5：

```bash
$PYTHON_BIN scripts_repro/02_extract_embeddings.py \
  --csv data_repro/clotho_v2/manifests/clotho_pairs_all.csv \
  --output outputs_repro/embeddings/clotho_pairs_embeddings_epoch5.npz \
  --checkpoint outputs_repro/checkpoints/clotho_v2_epoch_5_state_dict_loader.pt \
  --device cuda \
  --batch_size 32 \
  --enable_fusion false
```

当前 embedding 文件：

```text
outputs_repro/embeddings/clotho_pairs_embeddings.npz
outputs_repro/embeddings/clotho_pairs_embeddings_epoch4.npz
outputs_repro/embeddings/clotho_pairs_embeddings_epoch5.npz
```

## 检索评估

评估 epoch 5：

```bash
$PYTHON_BIN scripts_repro/15_eval_clotho_retrieval.py \
  --embeddings outputs_repro/embeddings/clotho_pairs_embeddings_epoch5.npz \
  --audio_level_jsonl data_repro/clotho_v2/manifests/clotho_audio_level_test.jsonl \
  --split test \
  --output_json outputs_repro/reports/clotho_test_retrieval_metrics_epoch5.json \
  --output_csv outputs_repro/predictions/clotho_test_retrieval_examples_epoch5.csv
```

对比结果：

```text
outputs_repro/reports/clotho_test_retrieval_comparison.json
outputs_repro/reports/clotho_test_retrieval_comparison.csv
```

### 指标解释

R@K 表示正确答案是否出现在前 K 个结果中。数值越高越好。

mean rank 表示正确答案平均排在第几名。数值越低越好。

median rank 表示正确答案排名的中位数。它比 mean rank 更不容易受极端失败样本影响。

mAP@10 是官方训练日志中记录的 top-10 平均精度指标。它适合训练过程观察，但本项目的最终横向结论优先看同一离线脚本下的 R@K 和 rank。

## 可视化 Dashboard

当前已实现 Clotho retrieval dashboard：

```text
scripts_repro/17_clotho_retrieval_dashboard.py
```

启动：

```bash
$PYTHON_BIN scripts_repro/17_clotho_retrieval_dashboard.py \
  --server_name 127.0.0.1 \
  --server_port 17861
```

当前服务入口：

```text
http://127.0.0.1:17861
```

功能：

- 加载 pretrained 和 epoch 5 的 Clotho test embeddings。
- 展示 pretrained 与 fine-tuned 的检索指标对比图。
- Text->Audio：选择一条 caption，查看 top-k 音频检索结果、分数、正确答案和命中高亮。
- Audio->Text：选择一条 audio，查看 top-k caption 检索结果、分数、正确答案和命中高亮。
- 支持播放 query audio、ground-truth audio 和 rank-1 检索音频。

如果想在 tmux 中后台运行：

```bash
tmux new-session -d -s clotho_dashboard -c "$PWD" \
  'python scripts_repro/17_clotho_retrieval_dashboard.py --server_name 127.0.0.1 --server_port 17861 > outputs_repro/logs/clotho_dashboard.log 2>&1'
```

## Gradio 快速 Demo

除了 Clotho retrieval dashboard，项目还保留了通用 CLAP demo：

```bash
$PYTHON_BIN scripts_repro/10_app_gradio.py --device cuda
```

该 demo 更适合手动上传音频、输入候选文本并观察 CLAP 匹配分数；Clotho dashboard 更适合展示固定测试集上的检索案例和模型对比。

## 测试

运行复现测试：

```bash
$PYTHON_BIN -m pytest tests_repro
```

当前测试覆盖重点：

- Clotho manifest 生成与字段完整性。
- Clotho audio-level ground truth 构造。
- Retrieval 指标计算逻辑。
- WebDataset shard sizes 写入逻辑。

## 结果分析

从离线公平评估看，Clotho v2.1 微调确实提升了检索能力，尤其是 Text-to-Audio：

- Text->Audio R@10 从 0.4982 提升到 0.5811。
- Text->Audio median rank 从 11 降到 7。
- Audio->Text R@10 从 0.5885 提升到 0.6325。
- Audio->Text median rank 从 7 降到 6。

epoch 4 和 epoch 5 的差距不大。epoch 5 在 Text-to-Audio 的 R@5/R@10 和 median rank 上更好，epoch 4 在 Audio-to-Text R@1 上略高。若只选一个默认展示 checkpoint，当前推荐 epoch 5；若后续做论文式报告，可以同时报告 epoch 4/5 并说明选择标准。

## 常见问题

### 为什么官方训练日志里的 retrieval 数值和离线评估数值不完全一致

两者的数据流和聚合方式不同。官方日志来自 WebDataset 训练/验证流程，适合观察训练过程；离线评估来自统一 manifest 和统一 embedding 文件，更适合 pretrained 与 fine-tuned checkpoint 的公平对比。

### 为什么需要 WebDataset

LAION-CLAP 官方训练入口默认读取 WebDataset shard。为了最大程度复用官方训练代码，本项目将 Clotho v2.1 转成 tar shard，并写入 `sizes.json`，使官方 dataloader 能够正常计算 epoch size。

### 为什么还保留 CSV manifest

CSV manifest 更适合离线 embedding 提取、调试、评估和可视化。WebDataset 更适合训练。两者服务于不同阶段。

### 当前应该用哪个 checkpoint

用于展示和后续推理时，建议优先使用：

```text
outputs_repro/checkpoints/clotho_v2_epoch_5_state_dict_loader.pt
```

用于继续官方训练时，使用 run 目录下的 epoch checkpoint 或 latest checkpoint，并注意 DDP key 格式。

### 还能继续提升吗

可以。比较直接的方向包括：

- 在 Clotho 上继续训练更多 epoch，并用 val/test 双指标观察是否过拟合。
- 系统调参：学习率、batch size、warmup、weight decay、冻结策略。
- 引入更多音频 caption 数据集做联合微调。
- 做 hard negative mining 或更细粒度的 caption 去重。
- 对 dashboard 增加失败案例分析，定位模型容易混淆的声音类别。

## 许可与数据使用

本项目是 LAION-CLAP 的复现与实验工作区。代码、模型权重和数据集的使用应分别遵守对应上游项目的许可。Clotho 音频来自 Freesound 等来源，使用时需要保留原始数据集的引用和许可说明。

如果需要对外发布结果，建议同时引用：

- LAION-CLAP 官方项目与论文。
- Clotho 数据集论文与数据集页面。
- 本项目实际使用的 checkpoint、数据 split、评估脚本和指标文件路径。
