import json

def new_notebook():
    cells = []

    def md(src):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})

    def code(src):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": src.strip("\n").splitlines(keepends=True)})

    return cells, md, code


def save(cells, path, gpu=True):
    meta = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"}}
    if gpu:
        meta["colab"]["gpuType"] = "T4"
        meta["accelerator"] = "GPU"
    json.dump({"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}, open(path, "w"), indent=1)


SETUP = """
from google.colab import drive
drive.mount('/content/drive')

import os, copy, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

PROJECT_DIR = Path('/content/drive/MyDrive/brain-tumor-mri')  # change if you move the folder
DRIVE_DATA_DIR = PROJECT_DIR / 'MRI-data'
ZIP_PATH = PROJECT_DIR / 'MRI-data.zip'  # built on the first run - one big file copies far more reliably than 7,200 small ones
DATA_DIR = Path('/content/data')  # local copy on the Colab VM
RESULTS_DIR = PROJECT_DIR / 'results'
MODELS_DIR = PROJECT_DIR / 'models'

assert (PROJECT_DIR / 'splits.csv').exists(), 'Run notebook 01 first'
MODELS_DIR.mkdir(exist_ok=True)
SEED = 42
"""

DATA = """
all_images = pd.read_csv(RESULTS_DIR / '01_all_images.csv')  # row order matches the pair indices in 01_near_pairs.csv

def is_ok(p):
    try:
        with Image.open(DATA_DIR / p) as im:
            im.load()
        return True
    except Exception:
        return False

if not (DATA_DIR / 'Training').exists():
    try:
        shutil.copy(ZIP_PATH, '/content/MRI-data.zip')
        shutil.unpack_archive('/content/MRI-data.zip', DATA_DIR)
    except Exception as e:  # no zip yet, or a broken one
        print('zip not usable:', e, '- copying the folder instead')
        shutil.copytree(DRIVE_DATA_DIR, DATA_DIR, dirs_exist_ok=True)

# Drive can list big folders incompletely or hand over truncated files - check every image, re-copy bad ones
bad = [p for p in tqdm(all_images.path, desc='checking images') if not is_ok(p)]
for p in tqdm(bad, desc='re-copying'):
    (DATA_DIR / p).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DRIVE_DATA_DIR / p, DATA_DIR / p)
still_bad = [p for p in bad if not is_ok(p)]
assert not still_bad, f'Could not get valid copies of: {still_bad[:10]}'
print(f'{len(all_images)} images ready ({len(bad)} re-copied)')

if not ZIP_PATH.exists() or bad:
    archive = shutil.make_archive('/content/MRI-data', 'zip', DATA_DIR)
    shutil.copy(archive, ZIP_PATH)
    print(f'saved {ZIP_PATH.name} for faster setup next time')
"""

SPLITS = """
splits = pd.read_csv(PROJECT_DIR / 'splits.csv')
near = pd.read_csv(RESULTS_DIR / '01_near_pairs.csv')

CLASSES = sorted(splits.label.unique())
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

clean_train = splits[splits.split == 'train']
val = splits[splits.split == 'val']
test = splits[splits.split == 'test'].copy()

# Without cleaning: every original Training image except the validation images
leaky_train = all_images[(all_images.orig_split == 'Training') & ~all_images.path.isin(val.path)]

# Test images that have a near-duplicate (same threshold as notebook 01) in the original Training folder
HAMMING_THRESHOLD = 4
leak_pairs = near[(near.dist <= HAMMING_THRESHOLD) & near.cross_split]
leaked_idx = np.where(leak_pairs.split_i == 'Testing', leak_pairs.i, leak_pairs.j)
test['has_train_copy'] = test.path.isin(set(all_images.path.values[leaked_idx]))

print(f'clean train: {len(clean_train)}   leaky train: {len(leaky_train)}   val: {len(val)}   test: {len(test)}')
print(f'test images with a near-copy in original Training: {test.has_train_copy.sum()}')
display(pd.DataFrame({'clean_train': clean_train.label.value_counts(),
                      'leaky_train': leaky_train.label.value_counts(),
                      'val': val.label.value_counts(),
                      'test': test.label.value_counts(),
                      'test_with_train_copy': test[test.has_train_copy].label.value_counts()}))
"""

CROP_FUNCS = """
import cv2

def crop_brain(img, thresh=45, pad=5):
    \"\"\"Crop a grayscale/RGB uint8 image to the bounding box of its largest bright region.\"\"\"
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.dilate(cv2.erode(mask, None, iterations=2), None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    H, W = gray.shape
    return img[max(y - pad, 0):min(y + h + pad, H), max(x - pad, 0):min(x + w + pad, W)]

def load_image(rel_path):
    img = np.array(Image.open(DATA_DIR / rel_path).convert('L'))
    return cv2.resize(crop_brain(img), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
"""

PREPROCESS = CROP_FUNCS + """
needed = pd.concat([leaky_train.path, clean_train.path, val.path, test.path]).unique()
cache = {p: load_image(p) for p in tqdm(needed, desc='loading')}

def to_arrays(frame):
    return np.stack([cache[p] for p in frame.path]), frame.label.map(CLASS_TO_IDX).values

X_tr, y_tr = to_arrays(clean_train)
X_lk, y_lk = to_arrays(leaky_train)
X_val, y_val = to_arrays(val)
X_te, y_te = to_arrays(test)
leaked_mask = test.has_train_copy.values

fig, axes = plt.subplots(1, 8, figsize=(16, 2.4))
for ax, i in zip(axes, np.random.default_rng(SEED).choice(len(X_tr), 8, replace=False)):
    ax.imshow(X_tr[i], cmap='gray'); ax.set_title(CLASSES[y_tr[i]], fontsize=9); ax.axis('off')
plt.suptitle(f'Preprocessed training images ({IMG_SIZE}x{IMG_SIZE})')
plt.tight_layout()
plt.show()
"""
