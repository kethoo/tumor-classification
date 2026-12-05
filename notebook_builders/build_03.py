import sys
from nb_common import new_notebook, save, SETUP, DATA, SPLITS, PREPROCESS

cells, md, code = new_notebook()

md("""
# 03 — Transfer learning: ResNet-50, EfficientNet-B0, ConvNeXt-Tiny

Instead of learning from scratch, we start from networks **pre-trained on ImageNet** (1.2M natural images) and fine-tune them on the MRI scans. Their early layers already detect edges, textures and shapes, so they need far less data — exactly our situation after de-duplication.

| Model | Params | Why |
|---|---|---|
| ResNet-50 | 25M | the classic CNN baseline in medical imaging papers |
| EfficientNet-B0 | 5M | small and fast, strong accuracy per parameter |
| ConvNeXt-Tiny | 28M | modern CNN design borrowing ideas from vision transformers |

All three are trained with **identical settings** on the clean split and compared on the clean test set. The best one (chosen on **validation**, never on test) is then also trained on the **leaky** data to measure how much leakage inflates a strong model.

**Runtime:** **T4 GPU**. About 30–40 minutes in total.
""")

md("## 1. Setup")
code(SETUP)
code(DATA)
code(SPLITS)

md("""
## 2. Preprocessing

Same crop-to-brain step as before, at **224×224** (the resolution these models were pre-trained on). Images stay grayscale in memory and are copied into 3 channels when fed to the network, since the pre-trained models expect RGB input.
""")

code("IMG_SIZE = 224\n" + PREPROCESS)

md("## 3. Data pipeline and evaluation helper")

code("""
!pip -q install timm
""")

code("""
import time
import timm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, '(switch to a GPU runtime if this says cpu)')
use_amp = device == 'cuda'

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

train_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(10),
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
        x = x.float().div(255).expand(3, -1, -1)
        return (x - MEAN) / STD, self.y[i]

val_dl = DataLoader(MRIDataset(X_val, y_val), batch_size=128, num_workers=2)
test_dl = DataLoader(MRIDataset(X_te, y_te), batch_size=128, num_workers=2)

def predict_proba(model, loader):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=device, enabled=use_amp):
        for x, _ in loader:
            out.append(model(x.to(device)).float().softmax(1).cpu())
    return torch.cat(out).numpy()

results = []

def evaluate(name, probs):
    y_pred = probs.argmax(1)
    row = dict(model=name,
               accuracy=accuracy_score(y_te, y_pred),
               macro_f1=f1_score(y_te, y_pred, average='macro'),
               roc_auc=roc_auc_score(y_te, probs, multi_class='ovr', average='macro'),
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
    plt.savefig(RESULTS_DIR / f'03_cm_{name}.png', dpi=110)
    plt.show()
""")

md("""
## 4. Fine-tuning

- The whole network is fine-tuned. The pre-trained backbone gets a **10× smaller learning rate** than the new classification head, so the useful ImageNet features aren't destroyed early on.
- One-cycle schedule: short warm-up, then cosine decay to ~0 over a **fixed number of epochs**; the **final** model is kept (no early stopping, so every model gets exactly the same training budget).
- Class-weighted cross-entropy with label smoothing; mixed precision on the GPU.
""")

code("""
MODELS = {
    'resnet50': 'resnet50.a1_in1k',
    'efficientnet_b0': 'efficientnet_b0.ra_in1k',
    'convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k',
}
EPOCHS = 12
BATCH = 32
LR_BACKBONE = 1e-4
LR_HEAD = 1e-3

def train_model(name, arch, X_train, y_train):
    torch.manual_seed(SEED)
    train_dl = DataLoader(MRIDataset(X_train, y_train, train_tf), batch_size=BATCH, shuffle=True,
                          num_workers=2, drop_last=True)
    model = timm.create_model(arch, pretrained=True, num_classes=len(CLASSES)).to(device)

    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{'params': backbone, 'lr': LR_BACKBONE}, {'params': head, 'lr': LR_HEAD}],
                            weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD],
                                                total_steps=EPOCHS * len(train_dl), pct_start=0.1)
    counts = np.bincount(y_train, minlength=len(CLASSES))
    class_weights = torch.tensor(len(y_train) / (len(CLASSES) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history = []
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

        val_pred = predict_proba(model, val_dl).argmax(1)
        history.append(dict(epoch=epoch, train_loss=loss_sum / n,
                            val_acc=accuracy_score(y_val, val_pred),
                            val_macro_f1=f1_score(y_val, val_pred, average='macro'),
                            seconds=time.time() - start))
        h = history[-1]
        print(f'[{name}] epoch {epoch:2d}  loss {h["train_loss"]:.4f}  val acc {h["val_acc"]:.4f}  '
              f'val macro-F1 {h["val_macro_f1"]:.4f}  ({h["seconds"]:.0f}s)')

    torch.save(model.state_dict(), MODELS_DIR / f'03_{name}.pt')
    return model, pd.DataFrame(history)
""")

code("""
histories = {}
for name, arch in MODELS.items():
    model, histories[name] = train_model(name, arch, X_tr, y_tr)
    evaluate(name, predict_proba(model, test_dl))
    del model
    torch.cuda.empty_cache()
""")

md("""
## 5. Leakage check with the best model

The best architecture is picked by **final validation macro-F1** (the test set is never used for choices), then retrained on the leaky (un-deduplicated) Training data and evaluated on the same clean test set.
""")

code("""
best_name = max(histories, key=lambda k: histories[k].val_macro_f1.iloc[-1])
print('best on validation:', best_name)

leaky_model, histories[f'{best_name}_leaky'] = train_model(f'{best_name}_leaky', MODELS[best_name], X_lk, y_lk)
evaluate(f'{best_name}_leaky', predict_proba(leaky_model, test_dl))
del leaky_model
torch.cuda.empty_cache()
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name, hist in histories.items():
    axes[0].plot(hist.epoch, hist.train_loss, label=name)
    axes[1].plot(hist.epoch, hist.val_macro_f1, label=name)
axes[0].set_title('Training loss')
axes[1].set_title('Validation macro-F1 (leaky run is optimistic: its training set overlaps val)')
for ax in axes:
    ax.set_xlabel('epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / '03_training_curves.png', dpi=110)
plt.show()
""")

md("## 6. Results")

code("""
res = pd.DataFrame(results).set_index('model').round(4)
display(res)
res.to_csv(RESULTS_DIR / '03_results.csv')

lines = [
    '03 TRANSFER LEARNING SUMMARY',
    f'IMG_SIZE: {IMG_SIZE}   device: {device}   epochs: {EPOCHS}   batch: {BATCH}   '
    f'lr backbone/head: {LR_BACKBONE}/{LR_HEAD}',
    f'clean train: {len(clean_train)}   leaky train: {len(leaky_train)}   val: {len(val)}   test: {len(test)}',
    f'test images with a near-copy in original Training: {int(leaked_mask.sum())}',
    f'best on validation: {best_name}', '',
]
for name, hist in histories.items():
    lines += [f'{name} history:', hist.round(4).to_string(index=False), '']
lines += ['Test results:', res.to_string()]
(RESULTS_DIR / '03_transfer_summary.txt').write_text('\\n'.join(lines))
print('\\n'.join(lines[-2:]))
""")

save(cells, sys.argv[1])
