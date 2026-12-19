import math
import random


def stratified_split(samples, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42):
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    by_label = {}
    for path, label in samples:
        by_label.setdefault(label, []).append((path, label))

    rng = random.Random(seed)
    train, val, test = [], [], []
    for label in sorted(by_label):
        items = sorted(by_label[label])
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def wilson_interval(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / denom, (centre + half) / denom
