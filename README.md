# Pneumonia Detection with CNN and Transfer Learning

This project was developed as part of the **Computational Intelligence** course at the Faculty of Engineering, Universidad Nacional de Mar del Plata (UNMDP), Argentina, in June 2026.  
Binary classification of chest X-rays: Normal vs Pneumonia.

---

## Objective

Build an automatic medical image classifier capable of detecting pneumonia from chest X-rays of pediatric patients, using a Convolutional Neural Network with Transfer Learning (VGG16).

---

## Dataset

**Chest X-Ray Images (Pneumonia)** — [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Split      | Normal | Pneumonia | Total |
|------------|--------|-----------|-------|
| Train      | 1341   | 3875      | 5216  |
| Validation | 8      | 8         | 16    |
| Test       | 234    | 390       | 624   |

- Format: JPEG, grayscale, variable size (resized to 224×224)
- Class imbalance: ~74% pneumonia vs ~26% normal → handled with `class_weight`

---

## Methodology

### Stage 1 — Feature Extractor
- VGG16 pretrained on ImageNet, all convolutional layers frozen
- New classifier added on top: GlobalAveragePooling → Dense(256) → Dropout(0.5) → Dense(1, sigmoid)
- Only 131,585 trainable parameters out of 14.8M total
- Learning rate: 1e-3, batch size: 32, epochs: 10
- Early stopping on val_loss (patience=5)

### Stage 2 — Fine-tuning
- Last 4 convolutional layers of VGG16 unfrozen
- Much smaller learning rate: 1e-5 to avoid destroying pretrained weights
- Epochs: 10

### Regularization techniques
- Data augmentation: rotations, horizontal flips, zoom, shifts (train only)
- Dropout: 0.5
- Early stopping
- Class weights to handle class imbalance

---

## Results

| Metric                | Value  |
|-----------------------|--------|
| Accuracy              | 92%    |
| Precision (Pneumonia) | 92%    |
| Recall (Pneumonia)    | 94%    |
| F1-score (Pneumonia)  | 93%    |
| AUC-ROC               | 0.966  |

**Confusion matrix (test set, 624 images):**
- True Normal: 204 / False Positive: 30
- True Pneumonia: 368 / False Negative: 22

The model misses 22 real pneumonia cases out of 390 — false negatives are the most critical errors in a medical context.

---

## Project Structure

```
chest-xray-pneumonia/
├── notebooks/
│   └── pneumonia_classification.ipynb   # Full pipeline
├── src/
│   └── utils.py                         # Helper functions
├── requirements.txt
└── README.md
```

---

## How to Run

1. Open `pneumonia_classification.ipynb` in Google Colab
2. Enable GPU: Runtime > Change runtime type > GPU T4
3. Add your Kaggle token in the first cell
4. Run all cells in order

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

## Tech Stack

- Python 3.10
- TensorFlow / Keras
- NumPy, Pandas, Matplotlib, Scikit-learn, Seaborn

---

## AI Disclaimer

Parts of the code and structure were generated with assistance from Claude (Anthropic).  
All prompts used, design decisions, and result verification were performed by the authors.
