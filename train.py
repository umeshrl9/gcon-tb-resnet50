import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from dataset import (
    TBXDataset, build_samples, get_transforms, get_class_weights, class_counts,
    CLASSES, NUM_CLASSES,
)
from splits import stratified_split, wilson_interval
from gcon_model import GCoN, BACKBONES

DEFAULT_BASE_DIR = '/kaggle/input/datasets/usmanshams/tbx-11/TBX11K/imgs'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train GCoN on TBX11K (3-class) with a 70/15/15 split.')
    p.add_argument('--base-dir', default=DEFAULT_BASE_DIR,
                   help="TBX11K 'imgs' folder (contains health/, sick/, tb/)")
    p.add_argument('--out-dir', default='.', help='where to write gcon_best.pt and results.json')
    p.add_argument('--epochs', type=int, default=50, help='number of epochs (all are run)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--backbone', default='resnet50', choices=list(BACKBONES))
    p.add_argument('--node-dim', type=int, default=256)
    p.add_argument('--gcn-layers', type=int, default=2)
    p.add_argument('--train-frac', type=float, default=0.70)
    p.add_argument('--val-frac', type=float, default=0.15)
    p.add_argument('--test-frac', type=float, default=0.15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=2)
    return p.parse_args(argv)


def get_config(**overrides):
    cfg = vars(parse_args([]))
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"Unknown option(s): {sorted(unknown)}. Valid: {sorted(cfg)}")
    cfg.update(overrides)
    return argparse.Namespace(**cfg)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, criterion):
    model.eval()
    loss_sum, n = 0.0, 0
    preds, labels_all = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        out = model(imgs)
        loss_sum += criterion(out, labels).item() * imgs.size(0)
        n += imgs.size(0)
        preds.append(out.argmax(1).cpu())
        labels_all.append(labels.cpu())
    return loss_sum / n, torch.cat(preds).numpy(), torch.cat(labels_all).numpy()


def report(title, loss, y_true, y_pred):
    labels = list(range(NUM_CLASSES))
    n = len(y_true)
    k = int((y_true == y_pred).sum())
    acc = k / n
    lo, hi = wilson_interval(k, n)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print(f"Loss: {loss:.4f} | Accuracy: {acc:.4f} ({k}/{n}) | 95% Wilson CI: [{lo:.4f}, {hi:.4f}]")
    print(classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted; order: " + ", ".join(CLASSES) + ")")
    print(cm)

    per_class = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                      digits=4, zero_division=0, output_dict=True)
    return {'loss': float(loss), 'accuracy': acc, 'correct': k, 'n': n,
            'wilson95': [lo, hi], 'confusion_matrix': cm.tolist(), 'per_class': per_class}


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def main(**overrides):
    args = get_config(**overrides)
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, 'gcon_best.pt')
    results_path = os.path.join(args.out_dir, 'results.json')

    samples = build_samples(args.base_dir)
    train_s, val_s, test_s = stratified_split(
        samples, args.train_frac, args.val_frac, args.test_frac, seed=args.seed)

    sets = [set(p for p, _ in s) for s in (train_s, val_s, test_s)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "splits overlap!"
    assert sum(len(s) for s in sets) == len(samples), "splits do not cover all images"

    print(f"Device: {DEVICE} | Backbone: {args.backbone} | Epochs: {args.epochs} (no early stopping)")
    print(f"Total: {len(samples)} | Train: {len(train_s)} | Val: {len(val_s)} | Test: {len(test_s)} "
          f"(test is held out until training is finished)")
    for name, s in (('train', train_s), ('val', val_s), ('test', test_s)):
        print(f"  {name:5s} class counts: {class_counts(s)}")

    train_tf, eval_tf = get_transforms()
    pin = DEVICE.type == 'cuda'
    train_loader = DataLoader(TBXDataset(train_s, train_tf), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(TBXDataset(val_s, eval_tf), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(TBXDataset(test_s, eval_tf), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = GCoN(num_classes=NUM_CLASSES, backbone=args.backbone,
                 node_dim=args.node_dim, gcn_layers=args.gcn_layers).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(weight=get_class_weights(train_s, DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=2, factor=0.5)

    #training
    history = []
    best_val_acc, best_epoch = -1.0, 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += labels.size(0)
        train_loss, train_acc = loss_sum / total, correct / total

        val_loss, vp, vl = predict(model, val_loader, criterion)
        val_acc = float((vp == vl).mean())
        scheduler.step(val_acc)
        lr = optimizer.param_groups[0]['lr']

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)

        history.append({'epoch': epoch, 'train_loss': train_loss, 'train_acc': train_acc,
                        'val_loss': val_loss, 'val_acc': val_acc, 'lr': lr,
                        'seconds': time.time() - t0})
        print(f"Epoch {epoch}/{args.epochs} | Train loss: {train_loss:.4f} acc: {train_acc:.4f} | "
              f"Val loss: {val_loss:.4f} acc: {val_acc:.4f} | LR: {lr:.1e} | "
              f"{time.time() - t0:.0f}s" + ("  <- best, checkpoint saved" if improved else ""))

    train_seconds = time.time() - t_start
    print(f"\nTraining finished ({args.epochs} epochs) in {train_seconds / 60:.1f} min. "
          f"Best val accuracy: {best_val_acc:.4f} (epoch {best_epoch})")

    #evaluation
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))

    v_loss, vp, vl = predict(model, val_loader, criterion)
    val_res = report(f"VALIDATION (best checkpoint, epoch {best_epoch}) - used for model selection",
                     v_loss, vl, vp)

    t_loss, tp, tl = predict(model, test_loader, criterion)
    test_res = report("TEST (held out, evaluated once) - report this number", t_loss, tl, tp)

    lo, hi = test_res['wilson95']
    print(f"\nSUMMARY | {args.backbone} | best epoch {best_epoch} | val acc {val_res['accuracy']:.4f} | "
          f"TEST acc {test_res['accuracy']:.4f} (95% CI {lo:.4f}-{hi:.4f}, n={test_res['n']})")

    results = {
        'config': vars(args),
        'device': str(DEVICE),
        'parameters': n_params,
        'split_sizes': {'train': len(train_s), 'val': len(val_s), 'test': len(test_s)},
        'class_counts': {'train': class_counts(train_s), 'val': class_counts(val_s),
                         'test': class_counts(test_s)},
        'best_epoch': best_epoch,
        'epochs_run': len(history),
        'train_seconds': train_seconds,
        'history': history,
        'val': val_res,
        'test': test_res,
    }
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=_json_default)
    print(f"Saved: {ckpt_path} and {results_path}")


if __name__ == '__main__':
    main(**vars(parse_args()))
