import sys
from nb_common import new_notebook, save, SETUP, DATA, SPLITS, PREPROCESS

cells, md, code = new_notebook()

md("""
# 02 — Baselines: HOG + SVM and a simple CNN

Two reference models before transfer learning:
- **A. Classical ML** — HOG (histogram of oriented gradients) features + an RBF **SVM**.
- **B. Simple CNN** — 4 convolutional blocks trained from scratch.

Each model is trained twice:
- **clean** — on the de-duplicated `train` split from notebook 01;
- **leaky** — on the *original* `Training/` folder (minus the validation images), i.e. what you'd get without cleaning. It contains near-copies of ~500 test images.

Both are evaluated on the **same clean test set**. Test accuracy is also split into test images that **have a near-copy in the original Training folder** vs those that **don't** — the gap between leaky and clean models on the first group shows how much leakage inflates results.

**Runtime:** Runtime → Change runtime type → **T4 GPU**. Takes roughly 10–15 minutes (plus a few minutes on the very first run, which builds `MRI-data.zip` for faster setup later).
""")

md("## 1. Setup")
code(SETUP)
code(DATA)
code(SPLITS)

md("""
## 2. Preprocessing

Every image is converted to grayscale, cropped to the brain (function from notebook 01) and resized to `IMG_SIZE`×`IMG_SIZE`. All images fit in memory at this size, so they're loaded once into a cache.
""")

code("IMG_SIZE = 128\n" + PREPROCESS)

md("""
## 3. Evaluation helper

Reports accuracy, macro-F1 (treats all classes equally — important because `notumor` is now the smallest class), per-class recall, and accuracy on test images **with** vs **without** a near-copy in the original Training folder.
""")

code("""
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

results = []

def evaluate(name, y_pred):
    row = dict(model=name,
               accuracy=accuracy_score(y_te, y_pred),
               macro_f1=f1_score(y_te, y_pred, average='macro'),
               acc_test_with_train_copy=accuracy_score(y_te[leaked_mask], y_pred[leaked_mask]),
               acc_test_without_copy=accuracy_score(y_te[~leaked_mask], y_pred[~leaked_mask]))
    recalls = confusion_matrix(y_te, y_pred, labels=range(len(CLASSES)), normalize='true').diagonal()
    row.update({f'recall_{c}': r for c, r in zip(CLASSES, recalls)})
    results.append(row)

    print(f'=== {name} ===')
    print(classification_report(y_te, y_pred, target_names=CLASSES, digits=3))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_te, y_pred, display_labels=CLASSES, ax=ax,
                                            colorbar=False, xticks_rotation=30)
    ax.set_title(name)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'02_cm_{name}.png', dpi=110)
    plt.show()
""")

md("""
## 4. Baseline A — HOG features + SVM

HOG describes local edge directions — a classic hand-crafted image feature. The SVM's `C` is chosen on the validation set; `class_weight='balanced'` compensates for the smaller `notumor` class.
""")

code("""
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def hog_features(X):
    return np.stack([hog(x, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
                     for x in tqdm(X, desc='HOG', leave=False)])

H_tr, H_lk, H_val, H_te = (hog_features(X) for X in [X_tr, X_lk, X_val, X_te])
print('HOG feature size:', H_tr.shape[1])

def make_svm(C):
    return make_pipeline(StandardScaler(), SVC(C=C, kernel='rbf', class_weight='balanced'))

svm_val_scores = {}
for C in [0.3, 1, 3, 10, 30]:
    svm_val_scores[C] = f1_score(y_val, make_svm(C).fit(H_tr, y_tr).predict(H_val), average='macro')
    print(f'C={C:<4}  val macro-F1 {svm_val_scores[C]:.3f}')
best_C = max(svm_val_scores, key=svm_val_scores.get)
print('best C:', best_C)
""")

code("""
svm_clean = make_svm(best_C).fit(H_tr, y_tr)
evaluate('svm_hog_clean', svm_clean.predict(H_te))

svm_leaky = make_svm(best_C).fit(H_lk, y_lk)
evaluate('svm_hog_leaky', svm_leaky.predict(H_te))
""")

md("""
## 5. Baseline B — simple CNN (PyTorch)

- 4 blocks of (conv → BN → ReLU) ×2 + max-pool, channels 32→64→128→256, then global average pooling and a linear layer.
- Augmentation: horizontal flip, small rotation / shift / zoom, brightness & contrast jitter.
- Class-weighted cross-entropy for the class imbalance.
- AdamW + cosine learning-rate schedule down to zero over a **fixed number of epochs**; the **final** model is kept. (No early stopping: validation scores of a from-scratch CNN swing a lot between epochs, and stopping early would train the clean and leaky models for different lengths, making them incomparable.)
""")

code("""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, '(switch to a GPU runtime if this says cpu)')

train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    T.ColorJitter(brightness=0.2, contrast=0.2),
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
        return x.float() / 255.0, self.y[i]

def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))

class SimpleCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))
    def forward(self, x):
        return self.head(self.features(x))

print(f'parameters: {sum(p.numel() for p in SimpleCNN(len(CLASSES)).parameters()):,}')
""")

code("""
EPOCHS = 40
BATCH = 64
LR = 1e-3
use_amp = device == 'cuda'

val_dl = DataLoader(MRIDataset(X_val, y_val), batch_size=256)
test_dl = DataLoader(MRIDataset(X_te, y_te), batch_size=256)

def predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad(), torch.autocast(device_type=device, enabled=use_amp):
        for x, _ in loader:
            preds.append(model(x.to(device)).argmax(1).cpu())
    return torch.cat(preds).numpy()

def train_cnn(name, X_train, y_train):
    torch.manual_seed(SEED)
    train_dl = DataLoader(MRIDataset(X_train, y_train, train_tf), batch_size=BATCH, shuffle=True,
                          num_workers=2, drop_last=True)
    model = SimpleCNN(len(CLASSES)).to(device)
    counts = np.bincount(y_train, minlength=len(CLASSES))
    class_weights = torch.tensor(len(y_train) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history = []
    for epoch in range(1, EPOCHS + 1):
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
            loss_sum += loss.item() * len(y)
            n += len(y)
        sched.step()

        val_f1 = f1_score(y_val, predict(model, val_dl), average='macro')
        history.append(dict(epoch=epoch, train_loss=loss_sum / n, val_macro_f1=val_f1))
        print(f'[{name}] epoch {epoch:2d}  train loss {loss_sum / n:.4f}  val macro-F1 {val_f1:.4f}')

    torch.save(model.state_dict(), MODELS_DIR / f'02_{name}.pt')
    return model, pd.DataFrame(history)
""")

code("""
cnn_clean, hist_clean = train_cnn('cnn_clean', X_tr, y_tr)
evaluate('cnn_clean', predict(cnn_clean, test_dl))
""")

code("""
cnn_leaky, hist_leaky = train_cnn('cnn_leaky', X_lk, y_lk)
evaluate('cnn_leaky', predict(cnn_leaky, test_dl))
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for hist, label in [(hist_clean, 'clean'), (hist_leaky, 'leaky')]:
    axes[0].plot(hist.epoch, hist.train_loss, label=label)
    axes[1].plot(hist.epoch, hist.val_macro_f1, label=label)
axes[0].set_title('Training loss'); axes[1].set_title('Validation macro-F1 (leaky is optimistic: its training set overlaps val)')
for ax in axes:
    ax.set_xlabel('epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / '02_cnn_training_curves.png', dpi=110)
plt.show()
""")

md("""
## 6. Results

`acc_test_with_train_copy` vs `acc_test_without_copy` is the key comparison: if the **leaky** models score much higher on test images that have a copy in Training, they are partly *recognising images they've seen* rather than learning to classify tumors.
""")

code("""
res = pd.DataFrame(results).set_index('model').round(3)
display(res)
res.to_csv(RESULTS_DIR / '02_results.csv')

lines = [
    '02 BASELINES SUMMARY',
    f'IMG_SIZE: {IMG_SIZE}   device: {device}   CNN epochs: {EPOCHS} (no early stopping, final model kept)',
    f'clean train: {len(clean_train)}   leaky train: {len(leaky_train)}   val: {len(val)}   test: {len(test)}',
    f'test images with a near-copy in original Training: {int(leaked_mask.sum())}', '',
    'SVM val macro-F1 by C:', str({k: round(v, 4) for k, v in svm_val_scores.items()}), f'best C: {best_C}', '',
    'CNN clean history:', hist_clean.round(4).to_string(index=False), '',
    'CNN leaky history:', hist_leaky.round(4).to_string(index=False), '',
    'Test results:', res.to_string(),
]
(RESULTS_DIR / '02_baselines_summary.txt').write_text('\\n'.join(lines))
print('\\n'.join(lines[-2:]))
""")

save(cells, sys.argv[1])
