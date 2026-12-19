# A Graph Co-Reasoning Network with ResNet50 Backbone for Accurate Tuberculosis Detection from Chest X-rays

This repository contains a **Tuberculosis Detection** system developed by **Umesh Kashyap(2023UCS1693) and Yash Aggarwal(2023UCS1698)**. The system classifies chest X-ray images into three categories: **Healthy, Sick (Non-TB), and Tuberculosis (TB)** using a **Graph Co-Reasoning Network with a ResNet50 backbone**.

Unlike conventional CNN-based classification approaches, the proposed model incorporates **graph-based reasoning** to capture relationships among different spatial regions of chest X-ray images, enabling more informed feature representation and classification.

---

## Overview

The proposed method combines:

- ImageNet-pretrained ResNet50 backbone
- Spatial feature extraction
- Feature projection into graph nodes
- Dynamic adjacency matrix generation
- Query-key similarity-based graph construction
- Graph message passing
- Feature aggregation and classification
- Multi-class chest X-ray classification

---

## Pipeline Overview

Chest X-ray Image → Image Preprocessing → ResNet50 Feature Extraction  
→ Spatial Feature Projection → Graph Node Construction  
→ Dynamic Adjacency Matrix Generation → Graph Message Passing  
→ Global Feature Aggregation → Fully Connected Classifier  
→ Healthy / Sick (Non-TB) / TB

---

## Model Architecture

The following figure describes the architecture of the proposed GCoN-ResNet50 methodology.

---

## Dataset

The model is trained and evaluated using the **TBX11K Chest X-ray Dataset**.

Dataset: [TBX11K – Kaggle](https://www.kaggle.com/datasets/usmanshams/tbx-11)

---

## Results

The proposed model achieves 99.21% test accuracy, making it a promising approach for automated chest X-ray screening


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

## How to Run

Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Install the required dependencies:

```bash
pip install torch torchvision numpy scikit-learn matplotlib
```

Run the training or evaluation script according to the repository structure:

```bash
python train.py
```

