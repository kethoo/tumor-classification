import sys
from nb_common import new_notebook, save, SETUP, DATA, CROP_FUNCS

cells, md, code = new_notebook()

md("""
# 06 — Demo app (Gradio)

An interactive web app for the presentation: upload a brain MRI slice (or pick a sample), run the trained model, and see the class probabilities and a Grad-CAM heatmap.

- Uses the **real trained models** saved by notebooks 03 and 05 — nothing is simulated.
- The brightness / contrast sliders change the image **the model sees**, so you can show live how predictions react to image style (the source-shortcut finding from notebook 04).
- The samples include a real **failure case** from notebook 04 (an other-source glioma the model calls `notumor`).

**Runtime:** a normal **CPU** runtime is enough (one prediction takes about a second). Run all cells; the last one prints a public `https://….gradio.live` link that works on any computer for 72 hours, as long as this notebook keeps running. Stop the last cell to shut the app down.
""")

md("## 1. Setup")
code(SETUP)
code(DATA)

code("""
!pip -q install timm "gradio>=5,<6"
""")

md("## 2. Models, preprocessing and Grad-CAM")

code("IMG_SIZE = 224\n" + CROP_FUNCS + """
import time
import timm
import torch
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']  # alphabetical, as in training
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# display name -> (timm architecture, weights file, uses CLAHE preprocessing); only files that exist are offered
REGISTRY = {
    'ConvNeXt-Tiny (notebook 03, 93.8% test acc.)': ('convnext_tiny.fb_in22k_ft_in1k', '03_convnext_tiny.pt', False),
    'ConvNeXt-Tiny, balanced + style aug (notebook 05)': ('convnext_tiny.fb_in22k_ft_in1k', '05_balanced_style.pt', True),
    'ResNet-50 (notebook 03, 85.1%)': ('resnet50.a1_in1k', '03_resnet50.pt', False),
    'EfficientNet-B0 (notebook 03, 83.4%)': ('efficientnet_b0.ra_in1k', '03_efficientnet_b0.pt', False),
}
REGISTRY = {k: v for k, v in REGISTRY.items() if (MODELS_DIR / v[1]).exists()}
print('available models:', list(REGISTRY))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def to_input(X):
    \"\"\"uint8 N x H x W grayscale -> normalised float N x 3 x H x W\"\"\"
    x = torch.from_numpy(X).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - MEAN) / STD

class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, 'grads', grad))

    def __call__(self, x):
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

def cam_layer(model):
    if hasattr(model, 'stages'):   # ConvNeXt
        return model.stages[-1]
    if hasattr(model, 'layer4'):   # ResNet
        return model.layer4
    return model.conv_head         # EfficientNet

_loaded = {}

def get_model(name):
    if name not in _loaded:
        arch, fname, use_clahe = REGISTRY[name]
        model = timm.create_model(arch, pretrained=False, num_classes=len(CLASSES))
        model.load_state_dict(torch.load(MODELS_DIR / fname, map_location='cpu'))
        model.to(device).eval()
        _loaded[name] = (model, GradCAM(model, cam_layer(model)), use_clahe)
    return _loaded[name]

def preprocess(image, brightness, contrast, use_clahe):
    \"\"\"Same pipeline as training: grayscale, crop to brain, 224x224; then the slider adjustments.\"\"\"
    img = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    img = cv2.resize(crop_brain(img), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = (img.astype(np.float32) - 128) * contrast / 100 + 128
    img = np.clip(img * brightness / 100, 0, 255).astype(np.uint8)
    return CLAHE.apply(img) if use_clahe else img

def overlay(img, cam):
    heat = plt.get_cmap('jet')(cam)[..., :3]
    gray = np.repeat(img[..., None] / 255.0, 3, axis=-1)
    return (np.clip(0.62 * gray + 0.38 * heat, 0, 1) * 255).astype(np.uint8)

get_model(next(iter(REGISTRY)))  # load the default model now, so the first click is fast
""")

md("## 3. Sample scans")

code("""
splits = pd.read_csv(PROJECT_DIR / 'splits.csv')
sizes = all_images.set_index('path')[['width', 'height']]
test = splits[splits.split == 'test'].copy()
test['source'] = np.where((sizes.loc[test.path, 'width'].values == 512) &
                          (sizes.loc[test.path, 'height'].values == 512), '512x512', 'other')

rng = np.random.default_rng(SEED)
picks = []
for label, source, title in [('glioma', '512x512', 'Glioma'),
                             ('meningioma', '512x512', 'Meningioma'),
                             ('pituitary', '512x512', 'Pituitary tumor'),
                             ('notumor', 'other', 'No tumor'),
                             ('meningioma', 'other', 'Meningioma (other source)')]:
    cand = test[(test.label == label) & (test.source == source)]
    picks.append((cand.path.iloc[rng.integers(len(cand))], title))

errors_csv = RESULTS_DIR / '04_errors.csv'
if errors_csv.exists():
    missed = pd.read_csv(errors_csv)
    missed = missed[(missed.label == 'glioma') & (missed.pred == 'notumor')]
    if len(missed):
        picks.append((missed.path.iloc[0], 'Glioma - known failure case'))

# Gradio only serves files from the working directory, so copy the samples next to the notebook
EXAMPLE_DIR = Path('demo_examples')
EXAMPLE_DIR.mkdir(exist_ok=True)
example_paths, example_labels = [], []
for i, (path, title) in enumerate(picks):
    dst = EXAMPLE_DIR / f'{i}_{Path(path).name}'
    shutil.copy(DATA_DIR / path, dst)
    example_paths.append(str(dst))
    example_labels.append(title)
print(list(zip(example_labels, example_paths)))
""")

md("## 4. The app")

code('''
import html
import gradio as gr

NICE = {'glioma': 'Glioma', 'meningioma': 'Meningioma', 'notumor': 'No tumor', 'pituitary': 'Pituitary tumor'}
COLORS = {'glioma': '#ef4444', 'meningioma': '#f59e0b', 'notumor': '#10b981', 'pituitary': '#6366f1'}
REVIEW_THRESHOLD = 0.70

HEADER = """
<div id="header">
  <div class="logo">🧠</div>
  <div>
    <h1>Brain MRI Tumor Classifier</h1>
    <div class="sub">4 classes: glioma · meningioma · pituitary tumor · no tumor &nbsp;|&nbsp; WIA final project</div>
  </div>
  <div class="badge">RESEARCH PROTOTYPE</div>
</div>
"""

PLACEHOLDER = """
<div class="placeholder">
  <div class="ph-icon">⌁</div>
  <div class="ph-title">Awaiting scan</div>
  <div>Upload an MRI slice or pick a sample, then press <b>Run AI scan</b>.</div>
</div>
"""

FOOTER = """
<div id="footer">
  Trained on the public <i>Brain Tumor MRI Dataset</i> (Kaggle, masoudnickparvar) after removing duplicate and leaked images.
  Not a medical device &mdash; for teaching and research only. Known limitation: gliomas from image sources that were
  missing from the training data are often classified as <i>no tumor</i> (see notebooks 04&ndash;05).
</div>
"""

def result_html(probs, model_name, ms):
    k = int(probs.argmax())
    top, conf = CLASSES[k], float(probs[k])
    bars = ''.join(
        f'<div class="bar-row"><span>{NICE[c]}</span>'
        f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{COLORS[c]}"></div></div>'
        f'<b>{p * 100:.1f}%</b></div>'
        for c, p in sorted(zip(CLASSES, probs), key=lambda t: -t[1]))
    flag = ('<div class="flag">Low confidence: in a clinical workflow this case would be sent for radiologist review.</div>'
            if conf < REVIEW_THRESHOLD else '')
    return f"""
<div class="result">
  <div class="kicker">Predicted class</div>
  <div class="pred" style="color:{COLORS[top]}">{NICE[top]}</div>
  <div class="meta">confidence {conf * 100:.1f}% &nbsp;·&nbsp; {ms:.0f} ms &nbsp;·&nbsp; {html.escape(model_name)}</div>
  <div class="kicker" style="margin-top:18px">Class probabilities</div>
  {bars}
  {flag}
</div>"""

def preview(image, model_name, brightness, contrast):
    if image is None:
        return None, PLACEHOLDER
    img = preprocess(image, brightness, contrast, REGISTRY[model_name][2])
    return np.repeat(img[..., None], 3, axis=-1), PLACEHOLDER

def analyse(image, model_name, brightness, contrast, show_cam):
    if image is None:
        return None, PLACEHOLDER
    model, gradcam, use_clahe = get_model(model_name)
    img = preprocess(image, brightness, contrast, use_clahe)
    x = to_input(img[None]).to(device)
    start = time.perf_counter()
    with torch.no_grad():
        probs = model(x).float().softmax(1)[0].cpu().numpy()
    ms = (time.perf_counter() - start) * 1000
    view = overlay(img, gradcam(x)[0]) if show_cam else np.repeat(img[..., None], 3, axis=-1)
    return view, result_html(probs, model_name, ms)

CSS = """
.gradio-container {max-width: 1400px !important; background: #f1f5f9 !important;}
#header {background: #0f172a; border-radius: 14px; padding: 18px 24px; display: flex; align-items: center; gap: 16px;}
#header .logo {width: 46px; height: 46px; border-radius: 11px; background: #134e4a; border: 1px solid #2dd4bf55;
               display: flex; align-items: center; justify-content: center; font-size: 24px;}
#header h1 {margin: 0; font-size: 22px; font-weight: 800; color: #f8fafc;}
#header .sub {color: #94a3b8; font-size: 13px; margin-top: 2px;}
#header .badge {margin-left: auto; border: 1px solid #2dd4bf; color: #5eead4; font-family: ui-monospace, monospace;
                font-size: 12px; letter-spacing: .08em; padding: 5px 12px; border-radius: 999px;}
.card {background: #ffffff; border-radius: 14px; padding: 16px !important; box-shadow: 0 1px 3px rgba(15,23,42,.08);}
.step-title p {font-size: 13px !important; font-weight: 700; letter-spacing: .08em; color: #0f766e !important;
               text-transform: uppercase; margin: 0 !important;}
#viewer {background: #020617 !important; border-radius: 12px;}
#run-btn {background: linear-gradient(90deg, #14b8a6, #0ea5e9) !important; color: #fff !important; border: none !important;
          font-weight: 800; letter-spacing: .08em; text-transform: uppercase; font-size: 15px; min-height: 48px;}
.result .kicker {font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #64748b;}
.result .pred {font-size: 34px; font-weight: 800; line-height: 1.15; margin-top: 4px;}
.result .meta {color: #64748b; font-size: 13px; margin-top: 4px;}
.bar-row {display: grid; grid-template-columns: 130px 1fr 58px; align-items: center; gap: 10px; margin: 9px 0; font-size: 14px; color: #0f172a;}
.bar-row b {text-align: right; font-variant-numeric: tabular-nums;}
.bar {height: 10px; background: #e2e8f0; border-radius: 6px; overflow: hidden;}
.bar div {height: 100%; border-radius: 6px;}
.flag {background: #fff7ed; border: 1px solid #fdba74; color: #9a3412; padding: 9px 12px; border-radius: 8px; margin-top: 16px; font-size: 13px;}
.placeholder {text-align: center; color: #64748b; padding: 70px 12px; font-size: 14px;}
.placeholder .ph-icon {font-size: 34px; color: #94a3b8;}
.placeholder .ph-title {font-size: 18px; font-weight: 700; color: #0f172a; margin: 6px 0;}
#footer {color: #64748b; font-size: 12px; text-align: center; padding: 6px 40px 0;}
"""

theme = gr.themes.Soft(primary_hue='teal', neutral_hue='slate', font=gr.themes.GoogleFont('Inter'))
default_model = next(iter(REGISTRY))

with gr.Blocks(theme=theme, css=CSS, title='Brain MRI Tumor Classifier') as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3, elem_classes='card'):
            gr.Markdown('1 · Upload scan', elem_classes='step-title')
            image_in = gr.Image(type='numpy', image_mode='L', label='MRI slice (JPG / PNG)', height=230,
                                sources=['upload', 'clipboard'])
            gr.Examples(examples=[[p] for p in example_paths], inputs=image_in, example_labels=example_labels,
                        label='Sample scans from the test set', examples_per_page=8)
        with gr.Column(scale=5, elem_classes='card'):
            gr.Markdown('2 · Viewer: what the model sees (cropped to the brain, 224×224)', elem_classes='step-title')
            viewer = gr.Image(type='numpy', interactive=False, show_label=False, height=430, elem_id='viewer')
            with gr.Row():
                brightness = gr.Slider(50, 150, value=100, step=5, label='Brightness %')
                contrast = gr.Slider(50, 150, value=100, step=5, label='Contrast %')
            with gr.Row():
                model_name = gr.Dropdown(list(REGISTRY), value=default_model, label='Model', scale=3)
                show_cam = gr.Checkbox(value=True, label='Grad-CAM overlay', scale=1)
            run_btn = gr.Button('Run AI scan', elem_id='run-btn')
        with gr.Column(scale=4, elem_classes='card'):
            gr.Markdown('3 · Classification output', elem_classes='step-title')
            result = gr.HTML(PLACEHOLDER)
    gr.HTML(FOOTER)

    adjust = [image_in, model_name, brightness, contrast]
    for control in (image_in, brightness, contrast, model_name):
        control.change(preview, adjust, [viewer, result])
    run_btn.click(analyse, adjust + [show_cam], [viewer, result])

demo.launch(share=True, debug=True)
''')

save(cells, sys.argv[1], gpu=False)
