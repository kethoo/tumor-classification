import sys
from nb_common import new_notebook, save, SETUP, DATA, SPLITS, CROP_FUNCS

cells, md, code = new_notebook()

md("""
# 04 — Explainability (Grad-CAM) and error analysis

Uses the best model from notebook 03 — **ConvNeXt-Tiny trained on the clean split** — without retraining. It answers two questions:

1. **Where does the model look?** Grad-CAM heatmaps show which regions of a scan drove each prediction. A trustworthy model should focus on the tumor (or, for `notumor`, on brain tissue in general) — not on black borders, text labels or skull edges.
2. **What does it get wrong, and how confidently?** Misclassified test images, which classes get confused, confidence of right vs wrong predictions, and whether accuracy differs between image sources.

**Runtime:** T4 GPU recommended (CPU works but is slower). About 5 minutes.
""")

md("## 1. Setup")
code(SETUP)
code(DATA)
code(SPLITS)

md("## 2. Load the test images and the trained model")

code("IMG_SIZE = 224\n" + CROP_FUNCS + """
X_te = np.stack([load_image(p) for p in tqdm(test.path, desc='loading test images')])
y_te = test.label.map(CLASS_TO_IDX).values
print(X_te.shape)
""")

code("""
!pip -q install timm
""")

code("""
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device)

MODEL_NAME, ARCH = 'convnext_tiny', 'convnext_tiny.fb_in22k_ft_in1k'
model = timm.create_model(ARCH, pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(torch.load(MODELS_DIR / f'03_{MODEL_NAME}.pt', map_location='cpu'))
model.to(device).eval()

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics, as in notebook 03
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def to_input(X):
    \"\"\"uint8 N x H x W grayscale -> normalised float N x 3 x H x W\"\"\"
    x = torch.from_numpy(X).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - MEAN) / STD

probs = []
with torch.no_grad(), torch.autocast(device_type=device, enabled=device == 'cuda'):
    for i in range(0, len(X_te), 64):
        probs.append(model(to_input(X_te[i:i + 64]).to(device)).float().softmax(1).cpu())
probs = torch.cat(probs).numpy()
y_pred = probs.argmax(1)

test['pred'] = [CLASSES[i] for i in y_pred]
test['confidence'] = probs.max(1)
test['correct'] = y_pred == y_te

print(f'test accuracy {accuracy_score(y_te, y_pred):.4f}   macro-F1 {f1_score(y_te, y_pred, average="macro"):.4f}')
print('(notebook 03 reported 0.9377 / 0.9343 - should match up to tiny GPU rounding differences)')
""")

md("""
## 3. Grad-CAM

For an image and a class, Grad-CAM takes the feature maps of the network's **last convolutional stage** (7×7 spatial grid for a 224×224 input), weights each feature channel by how much it increases that class's score (the average gradient), and sums them. The result is upsampled to the image size: **red = regions that pushed the model towards its prediction**.

Because it comes from a 7×7 grid, the heatmap is coarse — it shows *roughly where* the evidence is, not an exact tumor outline. For `notumor`, there is no lesion to point at, so its heatmaps are naturally more spread out.
""")

code("""
class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        if output.requires_grad:  # skipped during plain no-grad prediction
            output.register_hook(lambda grad: setattr(self, 'grads', grad))

    def __call__(self, x):
        \"\"\"Heatmaps (N x H x W, scaled to 0..1) for the predicted class of each image.\"\"\"
        self.model.zero_grad()
        logits = self.model(x)
        logits.gather(1, logits.argmax(1, keepdim=True)).sum().backward()
        with torch.no_grad():
            weights = self.grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self.acts).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False).squeeze(1)
            cam -= cam.amin(dim=(1, 2), keepdim=True)
            cam /= cam.amax(dim=(1, 2), keepdim=True) + 1e-8
        return cam.cpu().numpy()

gradcam = GradCAM(model, model.stages[-1])
cams = np.concatenate([gradcam(to_input(X_te[i:i + 16]).to(device))
                       for i in tqdm(range(0, len(X_te), 16), desc='Grad-CAM')])
print(cams.shape)
""")

code("""
def plot_cams(idx, title, fname, ncols=6):
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.9 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, i in zip(axes.flat, idx):
        r = test.iloc[i]
        ax.imshow(X_te[i], cmap='gray')
        ax.imshow(cams[i], cmap='jet', alpha=0.35)
        ax.set_title(f'true: {r.label}\\npred: {r.pred} ({r.confidence:.0%})', fontsize=8,
                     color='black' if r.correct else 'red')
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / fname, dpi=90)
    plt.show()

rng = np.random.default_rng(SEED)
correct_idx = [i for c in CLASSES
               for i in rng.choice(np.where((test.label.values == c) & test.correct.values)[0], 6, replace=False)]
plot_cams(correct_idx, 'Grad-CAM on correctly classified test images (one class per row)', '04_gradcam_correct.png')
""")

md("""
### Does the model look at the brain?

A quantitative check across **all** test images: the share of each heatmap's total weight that falls **inside the brain** (pixels brighter than the black background). Values near 1 mean the model relies on brain tissue; low values flag images where it focuses on the background, borders or text — a sign of shortcut learning.
""")

code("""
def brain_mask(img):
    return cv2.GaussianBlur(img, (5, 5), 0) > 20

test['cam_in_brain'] = [(c * brain_mask(x)).sum() / (c.sum() + 1e-8) for c, x in zip(cams, X_te)]
cam_by_class = test.groupby('label').cam_in_brain.describe()[['mean', 'min', '25%', '50%']].round(3)
display(cam_by_class)

low_idx = np.argsort(test.cam_in_brain.values)[:12]
plot_cams(low_idx, 'Lowest share of heatmap inside the brain', '04_gradcam_least_in_brain.png')
""")

md("## 4. Error analysis")

code("""
errors = test[~test.correct]
print(f'{len(errors)} of {len(test)} test images misclassified')
error_table = pd.crosstab(errors.label, errors.pred, rownames=['true'], colnames=['predicted'])
display(error_table)

err_idx = np.where(~test.correct.values)[0]
err_idx = err_idx[np.argsort(-test.confidence.values[err_idx])][:24]
plot_cams(err_idx, 'Misclassified test images, most confident mistakes first (red = wrong)', '04_gradcam_errors.png')
""")

code("""
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0.25, 1, 31)
ax.hist(test.confidence[test.correct], bins=bins, alpha=0.6, label='correct', density=True)
ax.hist(test.confidence[~test.correct], bins=bins, alpha=0.6, label='wrong', density=True)
ax.set_xlabel('model confidence (max softmax probability)'); ax.set_ylabel('density')
ax.set_title('Confidence of correct vs wrong predictions')
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / '04_confidence.png', dpi=110)
plt.show()

conf_summary = test.groupby('correct').confidence.describe()[['count', 'mean', '25%', '50%', '75%']].round(3)
display(conf_summary)

# How useful is confidence as a "needs a second look" flag?
conf_thresholds = pd.DataFrame([
    dict(threshold=t, share_flagged=(test.confidence < t).mean(),
         accuracy_unflagged=test.correct[test.confidence >= t].mean(),
         errors_caught=(~test.correct & (test.confidence < t)).sum() / max((~test.correct).sum(), 1))
    for t in [0.6, 0.7, 0.8, 0.9]
]).round(3)
print('If predictions below a confidence threshold were sent to a radiologist:')
display(conf_thresholds)
""")

md("""
### Accuracy by image source

The dataset merges several sources. Image size is a rough proxy for source: most **512×512** images come from the figshare collection (contrast-enhanced T1 scans of glioma / meningioma / pituitary), while other sizes come from the other collections. If accuracy differs a lot between groups, the model may partly rely on *source* characteristics rather than tumor features. Note the class mix also differs between groups, so compare per class where possible.
""")

code("""
sizes = all_images.set_index('path')[['width', 'height']]
test['size_group'] = np.where((sizes.loc[test.path, 'width'].values == 512) &
                              (sizes.loc[test.path, 'height'].values == 512), '512x512', 'other')
source_counts = pd.crosstab(test.label, test.size_group)
source_acc = test.pivot_table(index='label', columns='size_group', values='correct', aggfunc='mean').round(3)
print('Test images per class and size group:')
display(source_counts)
print('Accuracy per class and size group:')
display(source_acc)
""")

md("## 5. Save results")

code("""
errors_out = test.loc[~test.correct, ['path', 'label', 'pred', 'confidence', 'cam_in_brain', 'size_group', 'has_train_copy']]
errors_out.sort_values('confidence', ascending=False).to_csv(RESULTS_DIR / '04_errors.csv', index=False)

lines = [
    '04 EXPLAINABILITY & ERROR ANALYSIS SUMMARY',
    f'model: {MODEL_NAME} (03_{MODEL_NAME}.pt)   device: {device}',
    f'test accuracy: {test.correct.mean():.4f}   misclassified: {len(errors)} of {len(test)}', '',
    'Errors (rows = true, columns = predicted):', error_table.to_string(), '',
    'Share of Grad-CAM weight inside the brain, by class:', cam_by_class.to_string(), '',
    'Confidence, correct vs wrong:', conf_summary.to_string(), '',
    'Confidence threshold as a review flag:', conf_thresholds.to_string(index=False), '',
    'Test images per class and size group:', source_counts.to_string(), '',
    'Accuracy per class and size group:', source_acc.to_string(), '',
    'Most confident mistakes:',
    errors_out.sort_values('confidence', ascending=False).head(15).round(3).to_string(index=False),
]
(RESULTS_DIR / '04_explainability_summary.txt').write_text('\\n'.join(lines))
print('\\n'.join(lines))
""")

save(cells, sys.argv[1])
