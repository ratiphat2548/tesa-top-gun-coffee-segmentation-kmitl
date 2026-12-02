# Coffee Bean Instance Segmentation on Raspberry Pi 5

**Seven-class coffee bean inspection: annotation review, class-focused fine-tuning, compression experiments, and CPU deployment.**

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](requirements-train.txt)
[![Target](https://img.shields.io/badge/Target-Raspberry_Pi_5-C51A4A)](docs/deployment.md)

Developed for **TESA Top Gun AIoT**, as part of a team that won the championship and two Top Score awards. This repository presents the computer vision and model deployment work; the complete competition system also included teammates' integration work.

Maintainer: [Rathiphat Buakaew](https://github.com/ratiphat2548), PhysIoT dual-degree student at KMITL.

> **Source snapshot:** trained weights, original dataset, example photos, measured Pi 5 latency logs, and the team's HTTP/MQTT client are not included yet. Results below are recorded development validation results, not a new reproduction run or hidden competition-test scores.

## Task and engineering work

Identify each visible bean, segment its outline, and classify it as:

`black` · `broken` · `good` · `husk` · `immature` · `parchment` · `shell`

The inference script produces an instance-label PNG and per-bean polygons/classes in JSON, with matching instance IDs.

- Reviewed annotations and retained the original train/validation split.
- Mined difficult **training** examples without replacing human labels with predictions.
- Added focused copy-paste scenes and augmentation while retaining the existing training set.
- Focused on `broken–shell`, `good–immature`, `parchment–immature`, and `black–husk` confusion.
- Compared best/last checkpoints on both validation scopes with regression guards.
- Compared FP32, FP16, INT8, and structural pruning before selecting an NCNN FP16 candidate.

**ClassBoost names this project's data/training workflow**, not a different architecture. The architecture remains **YOLO26s-seg**. This source covers ClassBoost **before regularization and final refit**; training starts from an existing S fine-tuned `.pt`, not from NCNN.

## Recorded validation results

Both models below use **NCNN FP16**. Scores are percentages.

| Model | Scope | Mask precision | Mask recall | Mask mAP50 | Mask mAP50–95 | Package class F1@IoU0.95 |
|---|---|---:|---:|---:|---:|---:|
| S fine-tuned before ClassBoost | New | 68.82 | 82.40 | 86.00 | 77.81 | 58.06 |
| **S ClassBoost** | **New** | **78.89** | **82.53** | **89.91** | **80.95** | **75.00** |
| S fine-tuned before ClassBoost | Old | 84.78 | 89.60 | 93.21 | 86.47 | 76.61 |
| **S ClassBoost** | **Old** | **86.73** | **88.65** | **94.87** | **88.10** | **76.44** |

NCNN FP16 size: approximately **19.94 MiB**. Recorded PT selection: **`trial_a_last`**. Match the actual PT and NCNN hashes to saved provenance before publishing a model release.

New-set Mask mAP50–95 increased by **3.14 percentage points** and class F1@0.95 by **16.94 points**. Old-set mAP50–95 increased by **1.63 points**, while old-set class F1@0.95 decreased by **0.17 points**. Improvement depends on the metric and scope.

The new validation set contains only **4 images / 31 beans**. Old validation contains **127 images / 3,410 instances**, including **120 synthetic and 7 real images**. Both sets were reused for development selection; physical-bean independence was not fully established. Native mAP and package F1 use different evaluation protocols. See [evaluation](docs/evaluation.md), the [CSV](results/classboost_fp16_validation.csv), and [compression comparisons](results/compression_native_map.csv).

## Quick start

Use Python 3.10+ and a compatible CPU PyTorch/torchvision environment on 64-bit Raspberry Pi 5 OS. Versions are preserved from the development Colab.

```bash
python -m pip install -r requirements.txt
```

**Supply weights locally:** no downloadable model release exists in this source snapshot. Place a verified NCNN export in `weights/best_ncnn_model/` and retain `weights/inference_config.json`; see [weights](weights/README.md).

```bash
python infer.py --input /path/to/images --weights weights --out outputs/run_001
```

Use a fresh output folder each run. Inference runs on CPU, prefers NCNN when both NCNN and PT are present, and uses `imgsz=640`, `conf=0.35`, automatic paper ROI, and no TTA. For other backgrounds, test `--roi full`.

| Output | Contents |
|---|---|
| `seg_mask/<image>.png` | 16-bit instance IDs; background is 0 |
| `predictions.json` | Image name and per-instance id, class, polygon |
| `vis/<image>.jpg` | Overlay visualization |

The root `infer.py` normalizes all classes to lowercase, including `parchment`. Historical helper sources are retained unchanged for verification. This adjusts serialization/documentation without retraining a model.

## Training and export

Keep `train.py` with its helper folders and source manifests. Importing it does not start training.

```bash
# Standard-library source and recipe verification:
python train.py inspect

# CUDA-capable training machine / Colab GPU:
python -m pip install -r requirements-train.txt
python train.py all \
  --root ./work/classboost_s_reproduction \
  --drive ./saved/classboost_s_reproduction \
  --source-zip /path/to/full_day3_finetune_session.zip \
  --output ./submission_exports
```

Training requires the original fine-tune **full-session dataset backup**, including human-reviewed annotations, split metadata, source tools, and the S fine-tuned PT recorded in `focus_state.json`. A Pi ZIP cannot replace it. Dataset and checkpoint files are not redistributed here.

Recipe: AdamW, lr0=0.00003, batch=2, imgsz=640, at most 20 epochs/trial, patience=7. Trial A uses cls=0.50; trial B uses cls=0.75. Both start from the same fine-tuned checkpoint. See the [Thai training workflow](docs/training_workflow_th.md) and [Colab](notebooks/S_ClassBoost_Train_Submission.ipynb).

## Benchmarking

```bash
python benchmark_pi.py --input /path/to/images --weights weights \
  --out benchmark/run_001 --warmup 5
```

The warmed diagnostic includes image read, ROI, prediction, mask cleanup, and PNG write. It excludes final JSON, overlays, and network transmission. **Verified Pi 5 latency logs are not included yet**, so smaller file size is not presented as measured speedup.

## Repository guide

| Path | Purpose |
|---|---|
| `train.py`, `coffee_classboost/` | Training, evaluation, selection, export |
| `infer.py`, `benchmark_pi.py` | CPU inference and timing diagnostic |
| `configs/`, `notebooks/` | Recipe and Colab workflow |
| `results/` | Recorded validation and experiment tables |
| `docs/` | Model card, evaluation details, deployment |
| `tests/` | Source/CLI/package smoke tests |
| `weights/`, `examples/` | Instructions for verified assets and permitted examples |

## Tests

```bash
python -m unittest discover -s tests -v
```

Standard-library tests check source hashes, CLI behavior, package integrity, tampered weights, and path guards with **dummy byte fixtures**. They do not reproduce training accuracy, run NCNN, or benchmark hardware. CI runs the same checks without downloading models.

## Credits and license

The competition achievement belongs to the team. This source snapshot focuses on the vision workflow and does not include every teammate's implementation. Built with [Ultralytics](https://github.com/ultralytics/ultralytics), [NCNN](https://github.com/Tencent/ncnn), PyTorch, OpenCV, NumPy, SciPy, and Pillow.

Source: **AGPL-3.0**; see [LICENSE](LICENSE) and [NOTICE](NOTICE.md). Dependencies retain their licenses. Data/image redistribution and future model assets must follow their applicable source permissions.
