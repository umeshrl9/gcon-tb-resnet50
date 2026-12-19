import os
from collections import Counter

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from splits import stratified_split  

CLASSES = ['health', 'sick', 'tb']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 224
IMG_EXTS = ('.png', '.jpg', '.jpeg')


class TBXDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples  # list of (filepath, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def build_samples(base_dir):
    """
    base_dir is the TBX11K 'imgs' folder, e.g.
    /kaggle/input/datasets/usmanshams/tbx-11/TBX11K/imgs
    Returns a deterministic (sorted) list of (filepath, label).
    """
    samples = []
    for cls in CLASSES:
        folder = os.path.join(base_dir, cls)
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(IMG_EXTS):
                samples.append((os.path.join(folder, fname), CLASS_TO_IDX[cls]))
    return samples


def get_transforms(img_size=IMG_SIZE):
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        norm,
    ])
    
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def class_counts(samples):
    c = Counter(label for _, label in samples)
    return {CLASSES[i]: c.get(i, 0) for i in range(NUM_CLASSES)}


def get_class_weights(train_samples, device):
    import torch
    label_counts = Counter(l for _, l in train_samples)
    weights = torch.tensor(
        [1.0 / label_counts[i] for i in range(NUM_CLASSES)], dtype=torch.float
    ).to(device)
    return weights / weights.sum() * NUM_CLASSES
