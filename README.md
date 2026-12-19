# A Graph Co-Reasoning Network with ResNet50 Backbone for Accurate Tuberculosis Detection from Chest X-rays

This repository contains a **Tuberculosis Detection** system developed by **Umesh Kashyap (2023UCS1693)** and **Yash Aggarwal (2023UCS1698)**. The system classifies chest X-ray images into three categories—**Healthy**, **Sick (Non-TB)**, and **Tuberculosis (TB)**—using a **Graph Co-Reasoning Network (GCoN)** with a **ResNet50** backbone.

Unlike conventional CNN-based classification approaches, the proposed model incorporates **graph-based reasoning** to capture long-range relationships among different spatial regions of chest X-ray images, enabling more informed feature representation and classification.

---

## Overview

The proposed method combines:

- ImageNet-pretrained ResNet50 backbone
- Spatial feature extraction (`7 × 7` feature grid)
- `1 × 1` convolutional feature projection into 49 graph nodes
- Query–Key similarity-based dynamic adjacency matrix generation (`49 × 49`)
- 2-layer graph message passing (`ReLU(Linear(A · X))`)
- Global mean-pool feature aggregation and MLP classification
- 3-class chest X-ray classification (`Healthy`, `Sick (Non-TB)`, `TB`)

---

## Pipeline Overview

```text
Chest X-ray Image (Grayscale, replicated to 3 channels)
  → Resize (224 × 224) & ImageNet Normalization
  → ResNet50 Feature Extraction (2048 × 7 × 7)
  → 1×1 Conv Projection & Flatten (49 × 256 Graph Nodes)
  → Dynamic Adjacency Matrix Generation (49 × 49)
  → 2-Layer Graph Co-Reasoning Message Passing
  → Global Mean Pooling (256)
  → MLP Classifier Head (256 → 128 → 3)
  → Healthy / Sick (Non-TB) / TB
```

---

## Model Architecture

The figure below illustrates the end-to-end architecture of the proposed **GCoN-ResNet50** framework (`24.33M` total parameters, of which the Graph Co-Reasoning block adds only `263K` parameters, or `~1.08%`).

![GCoN-ResNet50 Model Architecture](images/architecture.png)

*Figure 1: End-to-end architecture of the proposed ResNet50 + Graph Co-Reasoning Network for tuberculosis classification.*

---

## Dataset

The model is trained and evaluated on the **TBX11K Chest X-ray Dataset** (`8,400` images stratified 70% / 15% / 15% into `5,880` train, `1,260` validation, and `1,260` held-out test scans across `3,800` Healthy, `3,800` Sick (Non-TB), and `800` TB images).

- **Dataset:** [TBX11K – Kaggle](https://www.kaggle.com/datasets/usmanshams/tbx-11)

![Sample Chest X-rays from TBX11K](images/dataset_samples.png)

*Figure 2: Representative chest X-ray samples from the TBX11K dataset across the three target classes: (a) Healthy, (b) Sick (Non-TB), and (c) TB.*

---

## Results

Evaluated once on the held-out test set (`n = 1,260`, using the best validation checkpoint from Epoch 56), the proposed model achieves **99.21% accuracy** (`1,250 / 1,260`, 95% Wilson CI: `[98.55%, 99.57%]`), demonstrating strong performance for automated chest X-ray screening.

| Class | Support | Precision | Recall (Sensitivity) | F1-Score |
|---|---:|---:|---:|---:|
| Healthy | 570 | 99.65% | 99.65% | 99.65% |
| Sick (Non-TB) | 570 | 98.95% | 99.47% | 99.21% |
| TB | 120 | 98.29% | 95.83% | 97.05% |
| **Macro Avg** | **1,260** | **98.96%** | **98.32%** | **98.64%** |

---

## Training Configuration

| Parameter | Value |
|---|---|
| Backbone | ResNet50 (ImageNet pretrained) |
| Input Image Size | 224 × 224 |
| Graph Nodes | 49 |
| Node Feature Dimension | 256 |
| Graph Message-Passing Layers | 2 |
| Optimizer | Adam |
| Initial Learning Rate | 0.0001 |
| Batch Size | 16 |
| Loss Function | Weighted Cross-Entropy |
| Learning Rate Scheduler | ReduceLROnPlateau |
| Maximum Epochs | 100 |
| Dropout | 0.3 |

---

## Repository Structure

```text
.
├── images/
│   ├── architecture.png      # Model architecture diagram
│   └── dataset_samples.png   # Healthy, Sick (Non-TB), and TB X-ray samples
├── dataset.py
├── gcon_model.py
├── splits.py
├── train.py
└── README.md
```

---

## How to Run

### On Kaggle

1. Create a new notebook and add the dataset **TBX11K** ([usmanshams/tbx-11](https://www.kaggle.com/datasets/usmanshams/tbx-11)) via *Add Input*.
2. In the notebook settings, set **Accelerator = GPU** and **Internet = ON** (required once to download the ImageNet-pretrained ResNet50 weights).
3. Clone the repository and move into it:

```python
!git clone <repository-url>
%cd <repository-folder>
```

4. Train and evaluate the model:

```python
!python train.py --epochs 100 --out-dir /kaggle/working
```

### Running Locally

Install the dependencies, download TBX11K, and point `--base-dir` to its `imgs` folder:

```bash
pip install torch torchvision numpy scikit-learn pillow
python train.py --epochs 100 --base-dir /path/to/TBX11K/imgs --out-dir ./output
```
