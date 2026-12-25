# Leaffliction

Image classification of leaf diseases (Apple, Grape) — 42 project.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Programs

- `Distribution.py <dir>` — class distribution charts (Part 1)
- `Augmentation.py <image>` — 6 augmentations (Part 2)
- `Transformation.py <image | -src DIR -dst DIR>` — image transformations (Part 3)
- `train.py <dir>` — train classifier (Part 4)
- `predict.py <image | dir> [-val]` — predict disease for an image, or print
  accuracy over a directory; `predict.py images/ -val` scores the validation
  images held out by `train.py`, listed in `validation_set.txt` (Part 4)

## Dataset

Not committed. SHA1 of `dataset.zip` lives in `signature.txt`. Extract the zip
at the root of the repository: it holds `images/`, `augmented_directory/`,
`train_directory/`, `model.pt` and `validation_set.txt`.
