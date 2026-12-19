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

### On Kaggle

1. Create a new notebook and add the dataset **TBX11K** ([usmanshams/tbx-11](https://www.kaggle.com/datasets/usmanshams/tbx-11)) via *Add Input*.
2. In the notebook settings, set **Accelerator = GPU** and **Internet = ON**. Internet is needed once to download the ImageNet-pretrained ResNet50 weights.
3. Clone the repository and move into it:

```python
!git clone <repository-url>
%cd <repository-folder>
```

4. Train and evaluate the model:

```python
!python train.py --epochs 100 --out-dir /kaggle/working
```

The default dataset path is `/kaggle/input/datasets/usmanshams/tbx-11/TBX11K/imgs`. If your notebook mounts the dataset elsewhere, check it with `!ls /kaggle/input` and pass the correct folder (the one containing `health`, `sick` and `tb`):

```python
!python train.py --epochs 100 --out-dir /kaggle/working --base-dir <path-to>/TBX11K/imgs
```


### Running locally

Install the dependencies, download TBX11K, and point `--base-dir` to its `imgs` folder:

```bash
pip install torch torchvision numpy scikit-learn pillow
python train.py --epochs 100 --base-dir /path/to/TBX11K/imgs --out-dir ./output
```
