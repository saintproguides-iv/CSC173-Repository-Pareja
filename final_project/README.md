# Predicting Image Memorability with Deep Learning: What Makes a Picture Stick?
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Allan Gregory D. Pareja, 2023-0493  
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)](https://pytorch.org)

## Abstract
Some images are remembered far better than others, and people tend to agree on which ones, even though they often guess wrongly about what makes a picture memorable. This project trains a deep computer vision model to predict the human memorability score of an image directly from its pixels. Memorability is measured in psychology with a memory game in which participants spot repeated images in a stream, and the score is the share of correct detections. We use LaMem (58,741 images with scores between 0 and 1) with its official splits of 45,000 train, 3,741 validation and 10,000 test images. A fine-tuned ImageNet-pretrained ResNet50 with a single-output regression head is compared against frozen-feature baselines (ResNet50 and ViT-B/16 features with Ridge regression), using Spearman rank correlation as the main metric because human labels are noisy and human consistency on LaMem is only about 0.68. Beyond accuracy, we analyse what the model relies on: image-feature clusters serve as proxy scene categories, a category-only predictor tests whether the model merely learns scene type, and Grad-CAM heatmaps show which regions drive predictions (interpreted as correlation, not cause). The frozen ResNet50 + Ridge baseline already reaches a test Spearman of 0.663 (95% CI 0.651-0.675), and a frozen ViT-B/16 reaches 0.631. Fine-tuning ResNet50 raises this to 0.682 (95% CI 0.671-0.693), a small but statistically reliable gain of +0.019 (paired bootstrap CI +0.012 to +0.026), which is on par with the roughly 0.68 human consistency. A category-only predictor reaches only 0.455, and the model still ranks images well within scene clusters (Spearman about 0.55), so it uses more than scene type. Grad-CAM shows highly memorable predictions concentrate attention on a central subject, while the least memorable ones do not. The results could help students, teachers, small businesses and student organizations design posters, slides and social media content that people actually remember.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
People forget most of the images they see, yet some pictures reliably stick in memory, and different people tend to agree on which ones. Designers of posters, slides, and social media content usually rely on intuition about what is memorable, and that intuition is often wrong. A model that predicts memorability from pixels can give quick, data-driven feedback to people without access to user studies, such as students, teachers, small businesses and student organizations in our community. It also lets us ask what the model uses (scene type, objects, image regions) and compare those patterns with published memory research.

### Objectives
- Train a deep computer vision model reaching a Spearman rank correlation of at least 0.60 with human memorability scores on the LaMem test set (human consistency is about 0.68).
- Implement a complete pipeline: preprocessing, training, validation, and evaluation with confidence intervals.
- Compare a fine-tuned CNN against a simpler baseline (frozen features with a regression head) to show what fine-tuning adds.
- Analyse predictions by image category and with Grad-CAM heatmaps, and relate the findings to memory research.

![Problem Demo](images/dataset_sample.png)
*Least memorable (top) vs most memorable (bottom) training images in LaMem.*

## Related Work
- Isola et al. showed that image memorability is a consistent, measurable property across observers [1].
- Khosla et al. introduced LaMem and MemNet, a CNN that predicts memorability at large scale; they report a rank correlation near 0.64 against human consistency of about 0.68 [2].
- MemCat provides about 10,000 images in five categories (animal, food, vehicle, landscape, sports) with memorability scores, which allows category-level analysis [3].
- Transfer learning from ImageNet-pretrained backbones such as ResNet [4] and Vision Transformers [5] is a standard starting point for regression tasks with limited labels, and Grad-CAM [6] is a common way to inspect what such models attend to.
- **Gap:** We compare fine-tuning against strong frozen-feature baselines with bootstrap confidence intervals (rather than a single number), test directly whether the model learns more than scene category, and frame the results for practical content design.

## Methodology
### Dataset
- Source: LaMem (MIT), 58,741 images with human memorability scores between 0 and 1. Supplementary (optional): MemCat for cross-dataset and per-category testing.
- Split: official LaMem split 1, **45,000 train / 3,741 validation / 10,000 test** (checked to be disjoint). Mean score is about 0.757 in every split.
- Preprocessing: images resized to 256x256 and cached; training uses a random 224x224 crop plus horizontal flip; evaluation uses the whole image at 224 (or 256, chosen on validation). ImageNet mean/std normalization.
- Augmentation is deliberately light: **no color jitter**, because color and brightness changes can alter true memorability and would corrupt the labels.

### Architecture
![Model Diagram](images/architecture.png)

- Backbone: ResNet50 with ImageNet (V2) weights, classifier removed (2048-d features).
- Head: Dropout(0.2) → Linear(2048, 1) → sigmoid, so the output is a score in (0, 1). The head bias is initialised to the mean training score.
- Baselines: frozen ResNet50 and frozen ViT-B/16 features with RidgeCV (no fine-tuning).
- Loss and optimiser: MSE with AdamW, one-cycle learning-rate schedule, mixed precision, early stopping on validation Spearman.

| Parameter | Value |
|-----------|-------|
| Batch Size | 64 |
| Peak LR (backbone / head) | 5e-5 / 1e-3 |
| Weight decay | 1e-2 |
| Epochs | 50-epoch one-cycle schedule, early stopped after epoch 9 (patience 3) |
| Optimizer | AdamW + OneCycleLR |
| Input size | 224 (train crop from 256) |
| Hardware | Google Colab, Tesla T4 |

### Training Code Snippet
`CSC173_Pareja_v2.ipynb`, section 3 (excerpt)
```python
class MemNet(nn.Module):
    def __init__(self, init_mean=0.5):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))
    def forward(self, x): return torch.sigmoid(self.head(self.backbone(x))).squeeze(1)

opt = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
                         {'params': model.head.parameters(), 'lr': LR_HEAD}], weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD],
                                            total_steps=EPOCHS * len(train_dl), pct_start=0.15)
```

## Experiments & Results
### Metrics
Main metric: Spearman rank correlation on the 10,000 LaMem test images, with 95% bootstrap confidence intervals. Target: ≥ 0.60. Human consistency: about 0.68.

| Model | Test Spearman | 95% CI | Test Pearson |
|-------|---------------|--------|--------------|
| Baseline: ResNet50 frozen + Ridge | 0.663 | [0.651, 0.675] | 0.672 |
| Baseline: ViT-B/16 frozen + Ridge | 0.631 | [0.619, 0.644] | 0.643 |
| Ours: ResNet50 fine-tuned (224 input) | 0.676 | [0.665, 0.687] | n/a |
| **Ours: ResNet50 fine-tuned (256 input + flip averaging)** | **0.682** | **[0.671, 0.693]** | **0.689** |

- Test MSE of the fine-tuned model: 0.0081. The 256+flip recipe was chosen on the validation set (val Spearman 0.682 vs 0.674 at 224), not on test.
- Gain over the frozen ResNet50 baseline (paired bootstrap, 1,000 resamples): **+0.019** (95% CI +0.012 to +0.026) with 256+flip, and +0.013 (95% CI +0.006 to +0.020) with the plain 224 recipe. Both intervals exclude 0, so fine-tuning helps, but only by a small margin.
- The target of ≥ 0.60 was reached by all four rows. The best model sits at the level of human consistency (about 0.68).

Training observation: validation Spearman peaked at 0.674 at epoch 6 and then fell to 0.649 by epoch 9 while training loss kept dropping, so early stopping ended training at epoch 9 (overfitting to noisy labels). The run used a 50-epoch one-cycle schedule, so the learning rate was still near its warm-up peak when this happened.

![Training Curve](images/training_curves.png)
![Models Compared](images/model_comparison.png)
![Predicted vs Human](images/pred_vs_true.png)

### Category and Error Analysis
- LaMem has no category labels, so frozen-feature clusters (PCA + KMeans, k = 10) act as proxy scene types.
- Cluster mean memorability ranges from 0.636 to 0.843, so scene type clearly matters.
- A category-only predictor (each image gets its cluster's mean training score) reaches Spearman **0.455**, versus 0.682 for the fine-tuned model overall.
- Within clusters the fine-tuned model still reaches a size-weighted Spearman of about **0.55** (per-cluster range 0.47-0.67), and it beats the frozen baseline in every cluster. So the model uses more than scene type.

![Cluster Analysis](images/cluster_analysis.png)
![Cluster Montage](images/cluster_montage.png)
![Predicted Extremes and Errors](images/pred_extremes.png)

### Grad-CAM
- Share of Grad-CAM mass in the central 25% of the image: **0.625** for the 200 most memorable predictions vs **0.033** for the 200 least memorable (uniform attention would be 0.25). Highly memorable predictions concentrate on a central subject; the least memorable ones put attention on the image borders. This is a correlation with the model's output, not proof of what causes memory.

![Grad-CAM Examples](images/gradcam.png)
![Mean Grad-CAM](images/gradcam_mean.png)

### Demo
- Notebook: `CSC173_Pareja_v2.ipynb` (end-to-end on Colab).
- **TODO:** [Video: CSC173_Pareja_Final.mp4](demo/CSC173_Pareja_Final.mp4)

## Discussion
- **Strengths:** The fine-tuned model reaches human-level rank correlation (0.682 vs about 0.68), the evaluation recipe is chosen on validation only, every comparison has bootstrap confidence intervals, and a category-only control shows the model learns more than scene type.
- **Limitations:** Human labels are noisy, which caps achievable performance near the 0.68 human consistency; results come from a single official split; feature clusters are only a proxy for real categories (MemCat gives true ones); Grad-CAM shows correlation with the prediction, not what causes people to remember an image.
- **Insights:** A frozen ResNet50 + Ridge is already within 0.02 of the fine-tuned model, and fine-tuning overfits after about 6 epochs, so most of the signal is already in ImageNet features. Frozen ViT-B/16 features were worse than ResNet50 here (0.631 vs 0.663). Scene type explains a good part of memorability (0.455 from category alone), yet the model still ranks images within each scene type. Highly memorable predictions focus on a central subject (Grad-CAM, central mass 0.625 vs 0.033).

## Ethical Considerations
- **Bias:** Scores reflect the online participants who played the memory game and the web-sourced photos in LaMem, so what counts as "memorable" may not generalise across cultures, ages, or local Mindanao content.
- **Privacy:** LaMem contains photographs of everyday scenes that may include people; we use the public dataset as released and do not collect new personal images.
- **Misuse:** A memorability predictor could be used to optimise content for attention and engagement, including manipulative advertising or misinformation. Predictions are population-level estimates, not statements about any individual's memory.

## Conclusion
We built a deep learning pipeline that predicts human image memorability from pixels, compared fine-tuning with frozen-feature baselines using bootstrap confidence intervals, and analysed the model with proxy categories and Grad-CAM. The fine-tuned ResNet50 reached a test Spearman of 0.682 (95% CI 0.671-0.693), above the 0.60 target and on par with human consistency, with a small but reliable +0.019 gain over the frozen baseline.

Future directions:
- Re-train with a short 10-epoch one-cycle schedule (the run reported here used a 50-epoch schedule that overfit after epoch 6).
- Fine-tune ViT-B/16 and compare with the CNN.
- Evaluate zero-shot on MemCat for true per-category results.
- Repeat over the other LaMem splits to report variance across splits.

## Installation
1. Clone repo: `git clone https://github.com/saintproguides-iv/CSC173-Repository-Pareja.git`, then `cd CSC173-Repository-Pareja/final_project`
2. Install deps: `pip install -r requirements.txt`
3. Get the data: download LaMem from its official release (Khosla et al., MIT), zip the `images/` and `splits/` folders as `lamem.zip`, and upload it to `MyDrive/`.
4. Open `CSC173_Pareja_v2.ipynb` in Google Colab with a T4 GPU and run all cells. Pretrained ImageNet weights are downloaded automatically by torchvision; the trained checkpoint is saved to `MyDrive/lamem_runs/resnet50_v2/best.pt`.

**requirements.txt:**
```
torch>=2.0
torchvision
numpy
pandas
scipy
scikit-learn
matplotlib
pillow
tqdm
```

## References
[1] Isola, P., Xiao, J., Torralba, A., and Oliva, A. "What makes an image memorable?" CVPR, 2011.  
[2] Khosla, A., Raji, A. S., Torralba, A., and Oliva, A. "Understanding and predicting image memorability at a large scale," ICCV, 2015.  
[3] Goetschalckx, L., and Wagemans, J. "MemCat: a new category-based image set quantified on memorability," PeerJ, 2019.  
[4] He, K., Zhang, X., Ren, S., and Sun, J. "Deep residual learning for image recognition," CVPR, 2016.  
[5] Dosovitskiy, A., et al. "An image is worth 16x16 words: Transformers for image recognition at scale," ICLR, 2021.  
[6] Selvaraju, R. R., et al. "Grad-CAM: Visual explanations from deep networks via gradient-based localization," ICCV, 2017.  
[7] Deng, J., et al. "ImageNet: A large-scale hierarchical image database," CVPR, 2009.

## GitHub Pages
View this project site: [https://saintproguides-iv.github.io/CSC173-Repository-Pareja/final_project/](https://saintproguides-iv.github.io/CSC173-Repository-Pareja/final_project/)
