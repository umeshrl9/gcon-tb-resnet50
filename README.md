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


![Sample Chest X-rays from TBX11K](images/dataset_samples.png)

*Figure 1: Representative chest X-ray samples from the TBX11K dataset across the three target classes: (a) Healthy, (b) Sick (Non-TB), and (c) TB.*

---



## Model Architecture



The following figure describes the architecture of the proposed GCoN-ResNet50 methodology.

![GCoN-ResNet50 Model Architecture](images/architecture.png)

*Figure 2: End-to-end architecture of the proposed ResNet50 + Graph Co-Reasoning Network for tuberculosis classification.*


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

4. Train and evaluate the model (100 epochs, as in the paper):

```python
!python train.py --epochs 100 --out-dir /kaggle/working
```

### Running locally

Install the dependencies, download TBX11K, and point `--base-dir` to its `imgs` folder:

```bash
pip install torch torchvision numpy scikit-learn pillow
python train.py --epochs 100 --base-dir /path/to/TBX11K/imgs --out-dir ./output
```
