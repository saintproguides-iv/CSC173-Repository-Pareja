# CSC173 Deep Computer Vision Project Proposal
**Student:** Pareja, Allan Gregory D. , 2023-0493  
**Date:** 10:00 PM, 12/4/2026

## 1. Project Title 
Predicting Image Memorability with Deep Learning: What Makes a Picture Stick?

## 2. Problem Statement
Some images are remembered far better than others, and people tend to agree on which ones, even though they often guess wrongly about what makes a picture memorable. In psychology, memorability is measured with a memory game in which participants spot repeated images in a stream, and the score is the share of correct detections. This project trains a deep learning model to predict that human memorability score directly from pixels, then analyzes what the model relies on, such as scene type, objects, and image regions. The results could help students, teachers, small businesses, and student organizations design posters, slides, and social media content that people actually remember.

## 3. Objectives
- Develop and train a deep computer vision model achieving a Spearman rank correlation of at least 0.60 with human memorability scores on the LaMem test set (human consistency on this dataset is about 0.68).
- Implement complete training pipeline including data preprocessing, model training, validation, and evaluation.
- Compare a fine-tuned CNN against a simpler baseline (frozen features with a regression head) to show what fine-tuning adds.
- Analyze predictions by image category and with Grad-CAM heatmaps to see which content and regions the model treats as memorable, and relate the findings to memory research.

## 4. Dataset Plan
- Source: LaMem (Large-scale Image Memorability) from MIT, 58,741 images with human memorability scores between 0 and 1, using its standard splits (45,000 train, 3,741 validation, 10,000 test). Supplementary: MemCat, 10,000 images in five categories (animal, food, vehicle, landscape, sports), for category analysis and cross-dataset testing
- Classes: None (regression); the target is a continuous memorability score, with image category used only for analysis
- Acquisition: Download LaMem from its public release and request MemCat from its authors if needed (Goetschalckx and Wagemans), use the provided splits to keep train and test images disjoint, and resize all images to 224x224

## 5. Technical Approach
- Architecture sketch: Image → resize and normalize → pretrained CNN backbone → regression head (single output, 0 to 1) → predicted memorability score → Grad-CAM heatmap and per-category analysis
- Model: ResNet50 fine-tuned, compared against a frozen-feature baseline (and optionally a ViT-B/16 if time allows)
- Framework: PyTorch
- Hardware: Google Colab (free GPU), with mixed precision and cached resized images to keep training fast

## 6. Expected Challenges & Mitigations
- Challenge: Human labels are noisy, which caps achievable performance
- Solution: Use rank correlation (Spearman) as the main metric, compare against the human consistency of about 0.68, and avoid chasing scores beyond that ceiling
- Challenge: Scene and object type may drive scores, so the model could simply learn categories
- Solution: Report performance per category and test on MemCat, where images are already grouped by category
- Challenge: Color and brightness changes could alter true memorability, so heavy augmentation could corrupt labels
- Solution: Use only light augmentation (flips, small crops) and no color jitter
- Challenge: Training on about 58,000 images within two weeks on free Colab
- Solution: Use 224x224 inputs, mixed precision, a lighter backbone, or a subset for early experiments
- Challenge: Grad-CAM shows what the model attends to, not what causes memory
- Solution: Phrase findings as correlations and compare patterns with published memory research rather than claiming causes
