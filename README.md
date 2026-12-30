# Automated Plant Disease Detection Using Deep Learning

## Overview
A lightweight deep learning web application that detects plant diseases from leaf images in real time, explains predictions with **Grad-CAM** heatmaps, and provides actionable treatment recommendations.

## Dataset
- **Source:** PlantVillage Dataset (Kaggle)
- **Preprocessing:** Resized to `224×224`, normalized via MobileNetV2 preprocessing, 80/20 train-validation split.
- **Augmentation:** Random horizontal/vertical flips, rotation, zoom, and contrast adjustments.

## Model Architecture & Training
- **Backbone:** MobileNetV2 (ImageNet pretrained, transfer learning)
- **Phase 1:** Frozen backbone + GlobalAveragePooling2D + Dropout(0.3) + Softmax head (`lr=1e-3`).
- **Phase 2:** Fine-tuned top 30 layers (`lr=1e-4`) with EarlyStopping and ReduceLROnPlateau.

## Evaluation
- Evaluated using **Accuracy, Precision, Recall, F1-score**, and a **Confusion Matrix** (`assets/confusion_matrix.png`).
- Training curves saved in `assets/training_curves.png`.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py