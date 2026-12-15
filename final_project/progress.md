# CSC173 Deep Computer Vision Project Progress Report
**Student:** Pareja, Allan Gregory D., 2023-0493
**Date:** December 13, 2026
**Project:** Predicting Image Memorability with Deep Learning: What Makes a Picture Stick?

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | 58,741 LaMem images cached at 256x256 |
| Frozen-feature Baseline | ✅ Completed | ResNet50 + Ridge, test Spearman 0.663 |
| ResNet50 Fine-tuning | ✅ Completed | 6/12 epochs, best val Spearman 0.678 |
| Test Evaluation | ✅ Completed | test Spearman 0.673 (target 0.60: reached) |
| Per-category / MemCat Analysis | ⏳ Pending | MemCat not yet obtained/configured |
| Grad-CAM Analysis | ✅ Initial results | See section 3 |

## 1. Dataset Progress
- **Dataset:** LaMem (MIT), human memorability scores in [0, 1]
- **Total images:** 58,741
- **Train/Val/Test split:** official split 1 → 45,000 / 3,741 / 10,000 (verified train/test disjoint)
- **Task:** regression (no classes); image category used for analysis only
- **Preprocessing:** resize to 256x256, random crop 224 + horizontal flip (train), center crop 224 (eval), ImageNet normalization. **No color jitter**, since color/brightness can change true memorability.

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress
**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![Spearman Curve](images/spearman_curve.png)

**Setup:** ResNet50 (ImageNet V2 weights) + dropout + linear + sigmoid head, MSE loss, AdamW (backbone lr 0.0001, head lr 0.001), OneCycle schedule, batch size 64, mixed precision, early stopping (patience 4) on val Spearman.

**Current Metrics:**
| Metric | Train | Val | Test |
|--------|-------|-----|------|
| MSE loss | 0.0036 | 0.0090 | 0.0082 |
| Spearman (main) | n/a | 0.678 (best) | 0.673 |
| Pearson | n/a | n/a | 0.685 |

**Baseline vs fine-tuned (test set):**
| Model | Spearman | Pearson |
|-------|----------|---------|
| Frozen ResNet50 + Ridge | 0.663 | 0.673 |
| Fine-tuned ResNet50 | 0.673 | 0.685 |
| Gain from fine-tuning | +0.010 | +0.012 |
| *Project target / human consistency* | *0.60 / ~0.68* | |

![Predicted vs True](images/pred_vs_true.png)

## 3. Analysis So Far
![Grad-CAM](images/gradcam.png)

- Grad-CAM shows where the model attends for images it predicts as most vs least memorable. These are **correlations, not causes**; findings should be compared with published memory research (e.g., people, faces and distinctive objects tend to be memorable; empty landscapes tend not to be).
- MemCat per-category analysis still pending (dataset to be requested from Goetschalckx & Wagemans).

## 4. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Noisy human labels cap performance | ✅ Handled | Spearman used as main metric; compared against human consistency (~0.68) |
| Colab disconnects / limited free GPU time | ✅ Handled | Cached resized images locally, mixed precision, checkpoint every epoch with resume |
| Heavy augmentation could corrupt labels | ✅ Handled | Flip + small crop only, no color jitter |
| Model may just learn scene category | ⏳ Ongoing | Per-category analysis on MemCat |
