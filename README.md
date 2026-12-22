<div align="center">

# TAM-U-Net: Liver and Liver-Tumour Segmentation on CT

**A tumour-focused U-Net variant with a multi-scale dilated bottleneck and auxiliary tumour supervision, benchmarked against a standard U-Net on the LiTS dataset.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-LiTS-blueviolet)
![Task](https://img.shields.io/badge/Task-Medical%20Image%20Segmentation-0aa)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Pipeline](#pipeline)
- [Training Details](#training-details)
- [Evaluation Metrics](#evaluation-metrics)
- [Roadmap](#roadmap)
- [Author](#author)
- [Acknowledgements](#acknowledgements)

## Overview

Accurately outlining liver tumours on CT scans helps radiologists with diagnosis, treatment planning and follow-up, but tumours are small, low-contrast and vary widely in shape. A plain U-Net tends to favour the large, easy liver region and under-segment the tumour.

This project segments every CT slice into **three classes (background, liver and tumour)** and compares:

- **U-Net (baseline)**: the standard encoder–decoder with skip connections.
- **TAM-U-Net (proposed)**: a U-Net that adds a multi-scale dilated bottleneck and an auxiliary tumour-supervision head, so the network pays more attention to tumour regions.

## Highlights

- 🧠 Two architectures with identical encoders and decoders, so the comparison isolates the effect of the tumour-focused modules
- 🎯 Tumour-weighted **cross-entropy + soft Dice** loss to tackle severe class imbalance
- 🩻 Full CT preprocessing: HU windowing, normalisation, 256×256 resizing and removal of empty slices
- 📊 Evaluation pipeline with precision, recall, F1, IoU and Dice, plus ROC, PR and confusion-matrix plots
- 🍎 Runs on **Apple Silicon (MPS)**, CUDA or CPU
- 🔁 Reproducible: fixed seeds and a deterministic train/validation split

## Architecture

```mermaid
flowchart LR
    X[CT slice<br/>1×256×256] --> E[Encoder<br/>64 → 128 → 256 → 512]
    E --> B[Multi-scale bottleneck<br/>3×3 conv ‖ dilated 3×3 conv<br/>→ 1×1 fuse, 1024 ch]
    B --> D1[Decoder stages<br/>512 → 256]
    D1 --> D2[Decoder stages<br/>128 → 64]
    D2 --> Y[Main head<br/>3-class mask]
    D1 --> A[Auxiliary tumour head<br/>1×1 conv, ×4 upsample<br/>binary tumour map]
    E -. skip connections .-> D1
    E -. skip connections .-> D2
```

TAM-U-Net keeps the U-Net encoder and decoder and changes two things:

| Component | What it does | Why it helps |
|---|---|---|
| **Multi-scale bottleneck** | A standard 3×3 convolution and a dilated 3×3 convolution (dilation 2) run in parallel. Their outputs are concatenated, batch-normalised and fused with a 1×1 convolution. | A wider receptive field captures both small lesions and their surrounding liver context. |
| **Auxiliary tumour head** | A 1×1 convolution on the 1/4-resolution decoder features predicts a binary tumour map, which is upsampled ×4 and trained with BCE against the tumour mask. | This deep supervision pushes the decoder's intermediate features to encode tumour location explicitly. |

The total TAM-U-Net loss is `CombinedLoss(main) + 0.3 × BCE(aux)`.

## Results

These are pixel-level metrics for the **tumour class**, computed by `src/evaluation/run_full_evaluation.py` over the full preprocessed slice set.

That set includes the 80% of slices used for training, so expect lower scores on unseen patients. A held-out patient-level test is on the [roadmap](#roadmap).

| Model | Precision | Recall | F1 | IoU | Dice |
|---|:---:|:---:|:---:|:---:|:---:|
| U-Net (baseline) | **0.9249** | 0.9411 | 0.9329 | 0.8742 | 0.9329 |
| TAM-U-Net | 0.9170 | **0.9574** | **0.9368** | **0.8811** | **0.9368** |

TAM-U-Net improves **tumour recall by +1.6 points** and IoU by +0.7 points over the baseline, at a small cost in precision. In other words, it misses fewer tumour pixels, which matters most in a clinical screening setting.

## Project Structure

```
Liver-Tumor-Segmentation-TAM-UNet/
├── preprocess.py                    # 3D NIfTI volumes -> normalised 2D .npy slices
├── train.py                         # Train U-Net or TAM-U-Net (--model unet|tam)
├── inference.py                     # Visualise predictions vs ground truth for a trained model
├── requirements.txt
│
├── src/
│   ├── dataset.py                   # LiverDataset: loads paired image/mask .npy slices
│   ├── losses.py                    # DiceLoss and CombinedLoss (weighted CE + Dice)
│   ├── models/
│   │   ├── unet_baseline.py         # Standard U-Net
│   │   └── tam_unet.py              # TAM-U-Net (multi-scale bottleneck + aux tumour head)
│   ├── evaluation/
│   │   ├── run_full_evaluation.py   # Baseline vs TAM comparison: metrics CSV + plots
│   │   └── evaluate_tam_multiclass.py  # Per-class ROC/PR, sensitivity and specificity for TAM-U-Net
│   └── preprocessing/
│       ├── patient_split.py         # Patient-level 70/20/10 split -> experiments/*_ids.txt
│       └── convert_3d_to_2d.py      # Tumour-only slice export per patient split -> data/interim/
│
├── scripts/
│   ├── verify_pairs.py              # Checks every volume has a matching segmentation (shape + affine)
│   └── view_nii.py                  # Quick viewer for the middle slice of a .nii file
│
├── experiments/                     # Patient IDs for the train / val / test split
│   ├── train_ids.txt
│   ├── val_ids.txt
│   └── test_ids.txt
│
├── data/                            # (git-ignored) raw, interim and processed data
└── outputs/                         # (git-ignored) metrics CSVs and plots
```

## Getting Started

### Prerequisites

- Python 3.10+
- About 30 GB of free disk space for the raw LiTS volumes
- A GPU (CUDA) or Apple Silicon Mac (MPS) is recommended for training

### Installation

```bash
git clone https://github.com/ArjunKhimta/Liver-Tumor-Segmentation-TAM-UNet.git
cd Liver-Tumor-Segmentation-TAM-UNet

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Dataset

This project uses the **LiTS (Liver Tumor Segmentation Challenge)** dataset: 131 contrast-enhanced abdominal CT volumes with expert liver and tumour annotations. Mask labels are `0 = background`, `1 = liver` and `2 = tumour`.

Download it from [Kaggle](https://www.kaggle.com/datasets/andrewmvd/liver-tumor-segmentation) and arrange it as:

```
data/raw/
├── volume_pt1/            # volume-0.nii, volume-1.nii, ...
├── volume_pt2/
├── volume_pt3/
├── volume_pt4/
├── volume_pt5/
└── segmentations/         # segmentation-0.nii, segmentation-1.nii, ...
```

## Pipeline

Run every command from the repository root.

### 1. (Optional) Verify the raw data

```bash
python scripts/verify_pairs.py
```

This checks that each volume has a segmentation with the same shape and affine.

### 2. Preprocess

```bash
python preprocess.py
```

For every volume, the script:

- keeps only slices that contain liver or tumour
- clips intensities to the HU window **[-200, 250]** and scales them to [0, 1]
- resizes slices to **256×256** (bilinear for images, nearest-neighbour for masks)

It writes `data/processed/images/image_XXXXX.npy` and `data/processed/masks/mask_XXXXX.npy`.

### 3. Train

```bash
python train.py --model unet          # baseline  -> baseline_best_model.pth
python train.py --model tam           # TAM-U-Net -> tam_best_model.pth
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `unet` | `unet` or `tam` |
| `--epochs` | `40` | Maximum epochs |
| `--batch_size` | `6` | Batch size |
| `--lr` | `1e-4` | Adam learning rate |
| `--patience` | `12` | Early-stopping patience, measured on validation tumour Dice |

### 4. Evaluate

```bash
python -m src.evaluation.run_full_evaluation        # needs both .pth files
python -m src.evaluation.evaluate_tam_multiclass    # TAM-U-Net per-class analysis
```

`run_full_evaluation` writes `outputs/metrics/model_comparison.csv` and these plots to `outputs/plots/`:

- `dice_comparison.png`
- `baseline_confusion.png` and `tam_confusion.png`
- `roc_curve.png`
- `pr_curve.png`

### 5. Visualise predictions

```bash
python inference.py --model tam --weights tam_best_model.pth --num_images 5
```

This shows the CT slice, the ground-truth overlay and the predicted overlay side by side.

### Patient-level split (experimental)

`src/preprocessing/patient_split.py` splits the 131 patients 70/20/10 (seed 42) into `experiments/*_ids.txt`. `src/preprocessing/convert_3d_to_2d.py` then exports tumour-containing slices for each split into `data/interim/{train,val,test}/`. A patient-level split keeps slices from the same patient out of both training and test data.

## Training Details

| Setting | Value |
|---|---|
| Input | Single-channel 256×256 CT slice |
| Classes | 3 (background, liver, tumour) |
| Loss | Weighted cross-entropy (weights 0.2 / 0.3 / 1.5) + soft Dice |
| Auxiliary loss (TAM-U-Net) | BCE on the binary tumour mask, weight 0.3 |
| Optimiser | Adam, lr = 1e-4 |
| Split | 80 / 20 train/validation, seeded (42) |
| Model selection | Best validation tumour Dice, with early stopping |
| Hardware | MPS (Apple Silicon), CUDA or CPU, picked automatically |

## Evaluation Metrics

- **Precision, Recall, F1, Accuracy**: pixel-level scores for the tumour class
- **IoU (Jaccard)**: overlap between the predicted and true tumour region
- **Dice coefficient**: the standard overlap metric for medical segmentation
- **ROC-AUC and PR curves**: threshold-independent comparison of tumour probability maps
- **Sensitivity and specificity**: from `evaluate_tam_multiclass.py`

## Roadmap

- [ ] Train and report on the held-out **patient-level** test split
- [ ] Add 3D-aware evaluation: per-volume Dice, Hausdorff distance and surface Dice
- [ ] Grad-CAM explainability for tumour predictions
- [ ] Tumour volume quantification from the predicted masks
- [ ] Explore explicit spatial/channel attention blocks in the decoder

## Author

**Arjun Singh Khimta**
[GitHub](https://github.com/ArjunKhimta) · [LinkedIn](https://www.linkedin.com/in/arjunsinghkhimta)

## Acknowledgements

- The LiTS Challenge organisers for the dataset (Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis, 2023)
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015
