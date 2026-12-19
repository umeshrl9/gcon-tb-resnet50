# A Graph Co-Reasoning Network with ResNet50 Backbone for Accurate Tuberculosis Detection from Chest X-rays

GCoN-style (graph co-reasoning) classifier for chest X-ray TB detection on TBX11K,
3 classes: `health` / `sick` / `tb`.

## Files

- `gcon_model.py` - CNN backbone (ResNet50) -> spatial nodes ->
  graph co-reasoning block -> classifier
- `dataset.py`    - dataset, transforms, class weights
- `splits.py`     - stratified 70/15/15 split and Wilson confidence interval (pure Python)
- `train.py`      - training (all epochs, no early stopping), validation, one-time test evaluation

## Protocol

Stratified **70 / 15 / 15** train / val / test split (same class proportions in each).

- **train** fits the model
- **val** is monitored every epoch and used only to pick the best checkpoint
- **test** is never used until all epochs are done, then evaluated **once** on the best
  checkpoint. Report this number, not the validation accuracy.

Defaults: ResNet50 (ImageNet-pretrained), **50 epochs, no early stopping**, batch 16,
Adam lr 1e-4, ReduceLROnPlateau (halves the lr after 3 consecutive epochs without val improvement),
class-weighted cross-entropy, seed 42. Late epochs run at a very small learning rate;
the best checkpoint by validation accuracy is kept regardless.

## Run on Kaggle

Notebook settings: **Accelerator = GPU**, **Internet = ON** (needed once to download the
ImageNet weights), and the TBX11K dataset attached.

```python
# 1) check the files are there (restart the session first if you updated the dataset)
!ls /kaggle/input/datasets/<user>/gcon-code

# 2) train + evaluate (ResNet50, 50 epochs)
!python /kaggle/input/datasets/<user>/gcon-code/train.py
```

Options (all optional): `--epochs 50 --batch-size 16 --lr 1e-4 --seed 42
--base-dir ... --out-dir ...`

Example, 100 epochs: `!python /kaggle/input/datasets/<user>/gcon-code/train.py --epochs 100`

From a Python cell instead:

```python
import sys
sys.path.insert(0, '/kaggle/input/datasets/<user>/gcon-code')
from train import main
main()                      # or main(epochs=30, seed=1)
```

## Outputs (in /kaggle/working)

- `gcon_best.pt` - best checkpoint by validation accuracy
- `results.json` - config, parameter count, split sizes and class counts, per-epoch history,
  validation and test metrics (accuracy with 95% CI, per-class precision/recall/F1,
  confusion matrix)

## Notes

- For mean +- std over seeds, run several times with different `--seed` values
  (the seed also changes the split) and use a different `--out-dir` for each.
- Use a separate `--out-dir` for each run so results do not overwrite each other.
- The unlabeled `test/` and `extra/` folders of TBX11K are not used.
