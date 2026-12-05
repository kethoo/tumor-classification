import json, sys

cells = []

def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})

def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})

md("""
# 01 — Setup, EDA & duplicate check

**Dataset:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — 4 classes: glioma, meningioma, notumor, pituitary.

What this notebook does:
1. Mounts Drive and copies the dataset from `MRI-data/` onto the Colab VM's local disk (reading thousands of small files straight from Drive is slow).
2. Explores the data: class balance, image sizes / color modes, sample images.
3. **Finds duplicate and near-duplicate images** (within and *across* train/test) using MD5 + perceptual hashing.
4. Builds a clean, leakage-free `train / val / test` split and saves it to Drive as `splits.csv` — every later notebook uses this file.
5. Previews the brain-cropping step we'll use in preprocessing.

**Expected Drive layout:** `brain-tumor-mri/MRI-data/{Training,Testing}/{glioma,meningioma,notumor,pituitary}/`.
A CPU runtime is enough for this notebook.
""")

md("## 1. Setup")

code("""
from google.colab import drive
drive.mount('/content/drive')

import os
from pathlib import Path

PROJECT_DIR = Path('/content/drive/MyDrive/brain-tumor-mri')  # change if you move the folder
DRIVE_DATA_DIR = PROJECT_DIR / 'MRI-data'
DATA_DIR = Path('/content/data')  # local copy on the Colab VM
RESULTS_DIR = PROJECT_DIR / 'results'

assert DRIVE_DATA_DIR.exists(), f'{DRIVE_DATA_DIR} not found - fix PROJECT_DIR'
RESULTS_DIR.mkdir(exist_ok=True)
SEED = 42
""")

code("""
import shutil

# Copy once per Colab session; later cells read from the fast local disk
if not (DATA_DIR / 'Training').exists():
    shutil.copytree(DRIVE_DATA_DIR, DATA_DIR)

for split in ['Training', 'Testing']:
    print(split, {c.name: len(list(c.iterdir())) for c in sorted((DATA_DIR / split).iterdir()) if c.is_dir()})
""")

md("## 2. Build an index of all images")

code("""
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

IMG_EXTS = {'.jpg', '.jpeg', '.png'}
CLASSES = sorted(p.name for p in (DATA_DIR / 'Training').iterdir() if p.is_dir())
print('Classes:', CLASSES)

rows = []
for split in ['Training', 'Testing']:
    for cls in CLASSES:
        for f in sorted((DATA_DIR / split / cls).iterdir()):
            if f.suffix.lower() not in IMG_EXTS:
                continue
            with Image.open(f) as im:
                w, h = im.size
                mode = im.mode
            rows.append(dict(path=str(f.relative_to(DATA_DIR)), orig_split=split, label=cls,
                             width=w, height=h, mode=mode))

df = pd.DataFrame(rows)
print(len(df), 'images')
df.head()
""")

md("## 3. Class distribution")

code("""
import matplotlib.pyplot as plt
import seaborn as sns

counts = df.groupby(['orig_split', 'label']).size().unstack(0)
counts['total'] = counts.sum(axis=1)
counts.loc['total'] = counts.sum()
display(counts)

fig, ax = plt.subplots(figsize=(8, 4))
sns.countplot(data=df, x='label', hue='orig_split', ax=ax)
ax.set_title('Images per class')
for c in ax.containers:
    ax.bar_label(c)
plt.tight_layout()
plt.savefig(RESULTS_DIR / '01_class_distribution.png', dpi=120)
plt.show()
""")

md("""
## 4. Image sizes and color modes

The dataset merges three sources, so sizes and channels vary. Everything will be resized to a fixed size (e.g. 224×224) later.
""")

code("""
print('Color modes:')
display(df['mode'].value_counts())
print('\\nWidth / height:')
display(df[['width', 'height']].describe().round(1))

top_sizes = (df['width'].astype(str) + 'x' + df['height'].astype(str)).value_counts().head(10)
print('\\nMost common sizes:')
display(top_sizes)

fig, ax = plt.subplots(figsize=(6, 5))
sns.scatterplot(data=df, x='width', y='height', hue='label', alpha=0.4, s=15, ax=ax)
ax.set_title('Image dimensions')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '01_image_sizes.png', dpi=120)
plt.show()
""")

md("## 5. Sample images per class")

code("""
import numpy as np

N_PER_CLASS = 6
fig, axes = plt.subplots(len(CLASSES), N_PER_CLASS, figsize=(2.2 * N_PER_CLASS, 2.4 * len(CLASSES)))
for r, cls in enumerate(CLASSES):
    sample = df[df.label == cls].sample(N_PER_CLASS, random_state=SEED)
    for c, (_, row) in enumerate(sample.iterrows()):
        ax = axes[r, c]
        ax.imshow(Image.open(DATA_DIR / row.path).convert('L'), cmap='gray')
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0:
            ax.set_ylabel(cls, fontsize=12)
plt.suptitle('Random samples per class')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '01_samples.png', dpi=100)
plt.show()
""")

md("""
## 6. Duplicate check

Because the dataset combines figshare, SARTAJ and Br35H, the same scan can appear more than once — sometimes in **both** Training and Testing (which inflates test accuracy), and occasionally with **different labels**.

- **MD5** finds byte-identical files.
- **Perceptual hash (pHash)** finds images that look the same even if resized / re-encoded. Two images are "near-duplicates" when their 64-bit hashes differ in ≤ `HAMMING_THRESHOLD` bits.
""")

code("""
!pip -q install imagehash
""")

code("""
import hashlib
import imagehash

def compute_hashes(rel_path):
    p = DATA_DIR / rel_path
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    with Image.open(p) as im:
        ph = imagehash.phash(im.convert('L'))
    return md5, int(str(ph), 16)

hashes = [compute_hashes(p) for p in tqdm(df.path, desc='hashing')]
df['md5'] = [h[0] for h in hashes]
df['phash'] = [h[1] for h in hashes]
""")


code("""
HAMMING_THRESHOLD = 4  # pairs at or below this distance count as duplicates - check section 6b before changing
MAX_SWEEP = 8          # pairs up to this distance are also collected, for the threshold sweep

# popcount lookup table for fast Hamming distance between uint64 hashes
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

def hamming(a, b):
    x = a[:, None] ^ b[None, :]
    return POP[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)

ph = np.array(df.phash.tolist(), dtype=np.uint64)
CHUNK = 500
found = []
for i in tqdm(range(0, len(ph), CHUNK), desc='comparing'):
    d = hamming(ph[i:i + CHUNK], ph)
    a, b = np.nonzero(d <= MAX_SWEEP)
    upper = a + i < b
    a, b = a[upper], b[upper]
    found.append(pd.DataFrame({'i': a + i, 'j': b, 'dist': d[a, b]}))

# byte-identical files have identical pHashes, so exact duplicates are included at dist 0
near = pd.concat(found, ignore_index=True).astype({'i': int, 'j': int, 'dist': int})
near['split_i'] = df.orig_split.values[near.i]
near['split_j'] = df.orig_split.values[near.j]
near['label_i'] = df.label.values[near.i]
near['label_j'] = df.label.values[near.j]
near['cross_split'] = near.split_i != near.split_j
near['label_conflict'] = near.label_i != near.label_j

pairs = near[near.dist <= HAMMING_THRESHOLD]

print(f'Exact duplicate files (MD5):      {df.md5.duplicated().sum()}')
print(f'Near-duplicate pairs (≤{HAMMING_THRESHOLD} bits): {len(pairs)}')
print(f'  within Training:                {((pairs.split_i == "Training") & ~pairs.cross_split).sum()}')
print(f'  within Testing:                 {((pairs.split_i == "Testing") & ~pairs.cross_split).sum()}')
print(f'  Training <-> Testing (LEAKAGE): {pairs.cross_split.sum()}')
print(f'  with conflicting labels:        {pairs.label_conflict.sum()}')
""")

md("""
## 6b. Sanity checks on the duplicate detection

The first version of this notebook grouped duplicates transitively (A≈B and B≈C ⇒ one group), which removed a third of the data. Brain slices look alike, so chains can link images that are *not* duplicates of each other. These checks show how much that matters and help pick a threshold:

1. **Threshold sweep** — how many pairs / images are flagged at each distance.
2. **Chained group sizes** — if a few groups are huge, transitive grouping was the problem.
3. **Duplicate rate per class** — which classes are affected.
4. **Random pairs at each distance** — look at these: up to which distance are the two images clearly the *same scan*?
""")

code("""
sweep = pd.DataFrame([
    dict(threshold=t, pairs=len(p), cross_split=int(p.cross_split.sum()),
         label_conflict=int(p.label_conflict.sum()), images_involved=len(set(p.i) | set(p.j)))
    for t in range(MAX_SWEEP + 1) for p in [near[near.dist <= t]]
])
display(sweep)
""")

code("""
# Chained (transitive) groups at the current threshold - diagnostic only, NOT used for cleaning
parent = list(range(len(df)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for a, b in zip(pairs.i, pairs.j):
    parent[find(a)] = find(b)
df['chain_group'] = [find(i) for i in range(len(df))]

sizes = df.groupby('chain_group').size()
multi = sizes[sizes > 1].sort_values(ascending=False)
print(f'Chained groups with >1 image: {len(multi)}, containing {multi.sum()} images')
print(f'Group size: median {multi.median():.0f}, max {multi.max()}')
largest = pd.DataFrame([
    dict(size=n,
         labels=df[df.chain_group == g].label.value_counts().to_dict(),
         splits=df[df.chain_group == g].orig_split.value_counts().to_dict())
    for g, n in multi.head(10).items()
])
display(largest)

involved = set(pairs.i) | set(pairs.j)
dup_rate = df.assign(has_dup=df.index.isin(involved)).groupby(['label', 'orig_split']).has_dup.mean().unstack().round(3)
print('\\nShare of images with at least one near-duplicate:')
display(dup_rate)
""")

code("""
DISTS = [0, 2, 4, 6, 8]
N_PAIRS = 5
fig, axes = plt.subplots(len(DISTS), 2 * N_PAIRS, figsize=(1.7 * 2 * N_PAIRS, 2.1 * len(DISTS)))
for r, dist in enumerate(DISTS):
    p = near[near.dist == dist]
    p = p.sample(min(N_PAIRS, len(p)), random_state=SEED)
    for ax in axes[r]:
        ax.axis('off')
    for c, (_, pr) in enumerate(p.iterrows()):
        for k, idx in enumerate([pr.i, pr.j]):
            info = df.iloc[idx]
            ax = axes[r, 2 * c + k]
            ax.imshow(Image.open(DATA_DIR / info.path).convert('L'), cmap='gray')
            ax.set_title(f'{info.orig_split[:5]}/{info.label}', fontsize=7)
    axes[r, 0].text(-0.15, 0.5, f'd={dist}', transform=axes[r, 0].transAxes,
                    ha='right', va='center', fontsize=12, fontweight='bold')
plt.suptitle('Random pairs at each Hamming distance (pairs side by side)')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '01_pairs_by_distance.png', dpi=90)
plt.show()
""")

code("""
def show_pairs(p, title, n=8):
    p = p.sample(min(n, len(p)), random_state=SEED)
    if p.empty:
        print(f'No pairs for: {title}')
        return
    fig, axes = plt.subplots(2, len(p), figsize=(2.4 * len(p), 5.2), squeeze=False)
    for c, (_, r) in enumerate(p.iterrows()):
        for k, idx in enumerate([r.i, r.j]):
            row = df.iloc[idx]
            axes[k, c].imshow(Image.open(DATA_DIR / row.path).convert('L'), cmap='gray')
            axes[k, c].set_title(f'{row.orig_split[:5]}/{row.label} d={r.dist}', fontsize=8)
            axes[k, c].axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    return fig

fig = show_pairs(pairs[pairs.cross_split], 'Train/Test near-duplicates (top = image A, bottom = image B)')
if fig: fig.savefig(RESULTS_DIR / '01_cross_split_duplicates.png', dpi=100)
plt.show()

fig = show_pairs(pairs[pairs.label_conflict], 'Near-duplicates with DIFFERENT labels')
if fig: fig.savefig(RESULTS_DIR / '01_label_conflicts.png', dpi=100)
plt.show()

display(pairs[pairs.label_conflict].groupby(['label_i', 'label_j']).size().rename('pairs'))
""")

md("""
## 7. Clean split

Cleaning works **pair by pair** (no chaining), so an image is only removed because of a *direct* near-duplicate:
1. **Label conflict** — both images of a pair with different labels are dropped (we can't trust either label).
2. **Test leak** — for a Training↔Testing pair, the training copy is dropped; the test image stays.
3. **Within-split duplicate** — for a pair inside one split where both are still kept, the second image is dropped.

After this, no two kept images in the same split are near-duplicates, and no training image is a near-duplicate of a test image. Finally, 15% of the cleaned training set becomes a **validation set** (stratified by class).
""")

code("""
from sklearn.model_selection import train_test_split

split_of = df.orig_split.values
drop_reason = {}

conf = pairs[pairs.label_conflict]
for a, b in zip(conf.i, conf.j):
    drop_reason.setdefault(int(a), 'label_conflict')
    drop_reason.setdefault(int(b), 'label_conflict')

leak = pairs[pairs.cross_split & ~pairs.label_conflict]
for a, b in zip(leak.i, leak.j):
    drop_reason.setdefault(int(a) if split_of[a] == 'Training' else int(b), 'test_leak')

within = pairs[~pairs.cross_split & ~pairs.label_conflict].sort_values(['i', 'j'])
for a, b in zip(within.i, within.j):
    if int(a) not in drop_reason and int(b) not in drop_reason:
        drop_reason[int(b)] = 'within_split_dup'

df['drop_reason'] = df.index.map(drop_reason)  # NaN = kept
removal = (df[df.drop_reason.notna()]
           .groupby(['drop_reason', 'orig_split', 'label']).size().unstack('label', fill_value=0))
print('Removed images by reason:')
display(removal)

clean = df[df.drop_reason.isna()]
test = clean[clean.orig_split == 'Testing'].assign(split='test')
train_full = clean[clean.orig_split == 'Training']
train, val = train_test_split(train_full, test_size=0.15, stratify=train_full.label, random_state=SEED)
splits = pd.concat([train.assign(split='train'), val.assign(split='val'), test])

splits[['path', 'label', 'split', 'orig_split']].to_csv(PROJECT_DIR / 'splits.csv', index=False)
(df.drop(columns=['phash', 'chain_group'])
   .assign(phash=df.phash.map(lambda h: f'{h:016x}'))
   .to_csv(RESULTS_DIR / '01_all_images.csv', index=False))
near.to_csv(RESULTS_DIR / '01_near_pairs.csv', index=False)

summary_table = splits.groupby(['split', 'label']).size().unstack(0)[['train', 'val', 'test']]
summary_table.loc['total'] = summary_table.sum()
display(summary_table)
print(f'Removed {len(df) - len(splits)} of {len(df)} images')
""")

md("""
## 8. Preview: cropping to the brain

Many scans have large black borders. Cropping to the largest contour makes the brain fill the frame after resizing. We'll reuse this function in the training notebooks.
""")

code("""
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

sample = df.sample(6, random_state=1)
fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for c, (_, row) in enumerate(sample.iterrows()):
    img = np.array(Image.open(DATA_DIR / row.path).convert('RGB'))
    axes[0, c].imshow(img); axes[0, c].set_title(f'{row.label} {img.shape[1]}x{img.shape[0]}', fontsize=8)
    cropped = crop_brain(img)
    axes[1, c].imshow(cropped); axes[1, c].set_title(f'cropped {cropped.shape[1]}x{cropped.shape[0]}', fontsize=8)
    for ax in axes[:, c]: ax.axis('off')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '01_crop_preview.png', dpi=100)
plt.show()
""")

md("## 9. Save a text summary (read by Claude for the next step)")

code("""
lines = [
    '01 EDA SUMMARY',
    f'Total images: {len(df)}',
    'Original counts:', counts.to_string(), '',
    'Color modes:', df['mode'].value_counts().to_string(), '',
    'Size stats:', df[['width', 'height']].describe().round(1).to_string(), '',
    'Top sizes:', top_sizes.to_string(), '',
    f'Exact duplicate files (MD5): {df.md5.duplicated().sum()}',
    f'HAMMING_THRESHOLD: {HAMMING_THRESHOLD}',
    f'Near-duplicate pairs: {len(pairs)}',
    f'  within Training: {((pairs.split_i == "Training") & ~pairs.cross_split).sum()}',
    f'  within Testing: {((pairs.split_i == "Testing") & ~pairs.cross_split).sum()}',
    f'  Training<->Testing: {pairs.cross_split.sum()}',
    f'  label conflicts: {pairs.label_conflict.sum()}',
    'Label conflict types:', pairs[pairs.label_conflict].groupby(['label_i', 'label_j']).size().to_string(), '',
    'Threshold sweep:', sweep.to_string(index=False), '',
    f'Chained groups (diagnostic): {len(multi)} groups, {multi.sum()} images, median size {multi.median():.0f}, max {multi.max()}',
    'Largest chained groups:', largest.to_string(index=False), '',
    'Share of images with a near-duplicate:', dup_rate.to_string(), '',
    'Removed by reason:', removal.to_string(), '',
    f'Images removed in cleaning: {len(df) - len(splits)}',
    'Clean split:', summary_table.to_string(),
]
(RESULTS_DIR / '01_eda_summary.txt').write_text('\\n'.join(lines))
print('\\n'.join(lines))
""")

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": cells,
}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
