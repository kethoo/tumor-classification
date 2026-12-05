import sys
from nb_common import new_notebook, save, SETUP, DATA, SPLITS, CROP_FUNCS

cells, md, code = new_notebook()

md("""
# 05 — Fixing the source shortcut

**What notebook 04 found:** the ConvNeXt-Tiny from notebook 03 classifies 512×512 images (mostly the figshare source) at ~98%, but only **27%** of gliomas from the *other* sources — it calls most of them `notumor`, often with >95% confidence, while Grad-CAM shows it ignoring the visible tumor.

**Why:** in the clean training set, **0** gliomas and only 20 meningiomas come from the other sources, while 318 of the 374 other-source images are `notumor`. The model learned *"this image style ⇒ no tumor"*.

This notebook tests two kinds of fix:

**Part A — training-side fixes, same split as notebook 03** (no new data):
| Run | What changes |
|---|---|
| `baseline (03)` | the notebook 03 model, re-evaluated (no training) |
| `balanced_sampler` | each class sampled equally, and within a class the rarer source is over-sampled |
| `style_aug` | CLAHE contrast normalisation on every image + strong brightness / contrast / blur / equalisation augmentation, so image *style* is a less reliable cue |
| `balanced+style` | both |

**Part B — what if training *did* contain other-source gliomas?** 5-fold cross-validation over all clean images, with folds stratified by class × source, so every fold's training set includes some of them. Each image is predicted exactly once by a model that never saw it.

Main metrics: accuracy per **class × source** (especially `glioma|other`) and the **missed-tumor rate** (tumor scans predicted `notumor` — the clinically worst error).

**Runtime:** T4 GPU, about **45–50 minutes** (3 training runs for Part A + 5 for Part B).
""")

md("## 1. Setup")
code(SETUP)
code(DATA)
code(SPLITS)

md("""
## 2. Load all clean images

`pool` = every image kept after de-duplication (train + val + test from notebook 01). Image size is used as the source proxy, as in notebook 04.
""")

code("IMG_SIZE = 224\n" + CROP_FUNCS + """
pool = splits.reset_index(drop=True)
sizes = all_images.set_index('path')[['width', 'height']]
pool['source'] = np.where((sizes.loc[pool.path, 'width'].values == 512) &
                          (sizes.loc[pool.path, 'height'].values == 512), '512x512', 'other')

X_all = np.stack([load_image(p) for p in tqdm(pool.path, desc='loading')])
y_all = pool.label.map(CLASS_TO_IDX).values
src_all = pool.source.values

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
X_all_clahe = np.stack([clahe.apply(x) for x in X_all])

idx_tr = np.where(pool.split == 'train')[0]
idx_val = np.where(pool.split == 'val')[0]
idx_te = np.where(pool.split == 'test')[0]

display(pd.crosstab([pool.split, pool.label], pool.source))

fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
for c, i in enumerate(np.random.default_rng(SEED).choice(len(pool), 6, replace=False)):
    axes[0, c].imshow(X_all[i], cmap='gray'); axes[0, c].set_title(f'{pool.label[i]} / {pool.source[i]}', fontsize=8)
    axes[1, c].imshow(X_all_clahe[i], cmap='gray'); axes[1, c].set_title('after CLAHE', fontsize=8)
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '05_clahe_examples.png', dpi=90)
plt.show()
""")

md("## 3. Training and evaluation helpers")

code("""
!pip -q install timm
""")

code("""
import time
import timm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms.v2 as T
from sklearn.metrics import accuracy_score, f1_score

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, '(switch to a GPU runtime if this says cpu)')
use_amp = device == 'cuda'

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

basic_tf = T.Compose([  # same augmentation as notebook 03
    T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.ColorJitter(brightness=0.2, contrast=0.2),
])
style_tf = T.Compose([  # stronger intensity changes, so image style is a less reliable cue
    T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
    T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
    T.RandomAutocontrast(p=0.3),
    T.RandomEqualize(p=0.3),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
    T.RandomAdjustSharpness(2, p=0.3),
])

class MRIDataset(Dataset):
    def __init__(self, X, y, tf=None):
        self.X = torch.from_numpy(X).unsqueeze(1)  # N x 1 x H x W, uint8
        self.y = torch.from_numpy(y).long()
        self.tf = tf
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        if self.tf:
            x = self.tf(x)
        x = x.float().div(255).expand(3, -1, -1)
        return (x - MEAN) / STD, self.y[i]

def predict_proba(model, X):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=device, enabled=use_amp):
        for x, _ in DataLoader(MRIDataset(X, np.zeros(len(X), dtype=int)), batch_size=128, num_workers=2):
            out.append(model(x.to(device)).float().softmax(1).cpu())
    return torch.cat(out).numpy()

def balanced_weights(y, src):
    \"\"\"Sampling weights: every class gets the same total weight; within a class,
    each sample is weighted 1/sqrt(size of its class x source cell), so the rarer source is over-sampled.\"\"\"
    cell = pd.Series(y.astype(str)) + '|' + pd.Series(src)
    w = 1 / np.sqrt(cell.map(cell.value_counts()).values)
    for c in np.unique(y):
        w[y == c] /= w[y == c].sum()
    return w
""")

code("""
ARCH = 'convnext_tiny.fb_in22k_ft_in1k'
EPOCHS = 12          # same recipe as notebook 03
BATCH = 32
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3

def train_model(name, X_train, y_train, src_train, tf, balanced, X_val=None, y_val=None):
    torch.manual_seed(SEED)
    ds = MRIDataset(X_train, y_train, tf)
    if balanced:
        # the sampler balances classes, so the loss gets no class weights
        sampler = WeightedRandomSampler(torch.as_tensor(balanced_weights(y_train, src_train)), len(y_train))
        train_dl = DataLoader(ds, batch_size=BATCH, sampler=sampler, num_workers=2, drop_last=True)
        class_weights = None
    else:
        train_dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2, drop_last=True)
        counts = np.bincount(y_train, minlength=len(CLASSES))
        class_weights = torch.tensor(len(y_train) / (len(CLASSES) * counts), dtype=torch.float32, device=device)

    model = timm.create_model(ARCH, pretrained=True, num_classes=len(CLASSES)).to(device)
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{'params': backbone, 'lr': LR_BACKBONE}, {'params': head, 'lr': LR_HEAD}],
                            weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD],
                                                total_steps=EPOCHS * len(train_dl), pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        msg = f'[{name}] epoch {epoch:2d}  loss {loss_sum / n:.4f}'
        if X_val is not None:
            msg += f'  val macro-F1 {f1_score(y_val, predict_proba(model, X_val).argmax(1), average="macro"):.4f}'
        print(msg + f'  ({time.time() - start:.0f}s)')
    return model

NOTUMOR = CLASS_TO_IDX['notumor']
rows = []

def report(name, idx, y_pred):
    \"\"\"Accuracy overall, per class x source, and the missed-tumor rate on the images pool.iloc[idx].\"\"\"
    y_true, src, lab = y_all[idx], src_all[idx], pool.label.values[idx]
    tumor = y_true != NOTUMOR
    row = dict(model=name, n=len(idx),
               accuracy=accuracy_score(y_true, y_pred),
               macro_f1=f1_score(y_true, y_pred, average='macro'),
               missed_tumors=int((tumor & (y_pred == NOTUMOR)).sum()),
               missed_tumor_rate=(tumor & (y_pred == NOTUMOR)).sum() / tumor.sum())
    for c in CLASSES:
        for s in ['512x512', 'other']:
            m = (lab == c) & (src == s)
            if m.sum() >= 5:  # skip cells too small to mean anything
                row[f'{c}|{s}'] = (y_pred[m] == y_true[m]).mean()
    rows.append(row)
    print(pd.Series(row).to_string())
""")

md("""
## 4. Part A — training-side fixes on the notebook 03 split

All runs use the same training images and the same test set as notebook 03, so `glioma|other` etc. are directly comparable.
""")

code("""
baseline = timm.create_model(ARCH, pretrained=False, num_classes=len(CLASSES))
baseline.load_state_dict(torch.load(MODELS_DIR / '03_convnext_tiny.pt', map_location='cpu'))
baseline.to(device)
report('baseline (03)', idx_te, predict_proba(baseline, X_all[idx_te]).argmax(1))
del baseline
""")

code("""
EXPERIMENTS = {
    'balanced_sampler': dict(clahe=False, tf=basic_tf, balanced=True),
    'style_aug': dict(clahe=True, tf=style_tf, balanced=False),
    'balanced+style': dict(clahe=True, tf=style_tf, balanced=True),
}
for name, cfg in EXPERIMENTS.items():
    X = X_all_clahe if cfg['clahe'] else X_all
    model = train_model(name, X[idx_tr], y_all[idx_tr], src_all[idx_tr], cfg['tf'], cfg['balanced'],
                        X_val=X[idx_val], y_val=y_all[idx_val])
    torch.save(model.state_dict(), MODELS_DIR / f'05_{name.replace("+", "_")}.pt')
    report(name, idx_te, predict_proba(model, X[idx_te]).argmax(1))
    del model
    torch.cuda.empty_cache()

display(pd.DataFrame(rows).set_index('model').round(3))
""")

md("""
## 5. Part B — 5-fold cross-validation with sources mixed into training

All clean images are pooled and split into 5 folds stratified by **class × source**, so every training fold contains some other-source gliomas (which, in the original split, exist only in the Testing folder). Same recipe as notebook 03 (basic augmentation, no CLAHE, class-weighted loss), so the only change is *what the model gets to see*.

Caveat: de-duplication removed every pair of images closer than the duplicate threshold, so no near-copies cross folds — but different slices of the same patient may, which can make these numbers slightly optimistic.
""")

code("""
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
strata = pool.label + '|' + pool.source
strata = np.where(strata.map(strata.value_counts()) >= N_FOLDS, strata, pool.label)  # merge tiny cells
oof_pred = np.zeros(len(pool), dtype=int)

skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
for k, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(pool)), strata)):
    model = train_model(f'cv fold {k + 1}/{N_FOLDS}', X_all[tr_i], y_all[tr_i], src_all[tr_i], basic_tf, balanced=False)
    oof_pred[te_i] = predict_proba(model, X_all[te_i]).argmax(1)
    print(f'fold {k + 1}: accuracy {accuracy_score(y_all[te_i], oof_pred[te_i]):.4f}')
    del model
    torch.cuda.empty_cache()

report('cv_mixed (all clean images)', np.arange(len(pool)), oof_pred)
report('cv_mixed (original test images only)', idx_te, oof_pred[idx_te])
""")

md("## 6. Results")

code("""
res = pd.DataFrame(rows).set_index('model').round(3)
display(res)
res.to_csv(RESULTS_DIR / '05_results.csv')

cols = [c for c in ['glioma|other', 'meningioma|other', 'glioma|512x512', 'meningioma|512x512'] if c in res]
ax = res[cols].plot.bar(figsize=(11, 4.5), rot=15)
ax.set_ylabel('accuracy'); ax.set_ylim(0, 1.05); ax.grid(axis='y', alpha=0.3)
ax.set_title('Accuracy on tumor classes by image source')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(RESULTS_DIR / '05_source_accuracy.png', dpi=110)
plt.show()

lines = [
    '05 SOURCE SHORTCUT SUMMARY',
    f'device: {device}   epochs: {EPOCHS}   CV folds: {N_FOLDS}',
    'Clean images by split, class and source:', pd.crosstab([pool.split, pool.label], pool.source).to_string(), '',
    'Results (Part A rows evaluated on the notebook 03 test set; cv rows as labelled):',
    res.to_string(),
]
(RESULTS_DIR / '05_source_shortcut_summary.txt').write_text('\\n'.join(lines))
print('\\n'.join(lines))
""")

save(cells, sys.argv[1])
