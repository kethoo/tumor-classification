# Brain Tumor MRI Classification

Four-class classification of brain MRI slices (**glioma, meningioma, pituitary tumor, no tumor**) on the
[Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset),
with a local demo app, **NeuroScan AI**.

The headline "99% accuracy" often reported on this dataset is inflated by duplicate images shared between the
training and test sets. This project removes that leakage, shows how much it inflates scores, uses Grad-CAM and
per-source error analysis to find a hidden **image-source shortcut**, and partly fixes it.

![NeuroScan AI comparing the baseline and final model on a known failure case](docs/screenshots/lightbox-compare.jpg)

## Key results

| | |
|---|---|
| **Final model** | ConvNeXt-Tiny with source-balanced sampling and style augmentation |
| **Clean test accuracy** | **94.1%** on 1,332 held-out scans (macro-F1 0.941) |
| **Missed tumors** (tumor predicted as "no tumor") | **51 → 27** of 1,103 tumor scans, baseline vs final |
| **Duplicates removed** | 2,274 of 7,200 images (exact and near-duplicates) |
| **Score inflation from leakage** | +2.2 to +7.0 accuracy points, depending on the model |

## What the project found

### 1. The dataset leaks
Perceptual hashing (pHash, Hamming distance ≤ 4, verified visually) finds **2,027 near-duplicate pairs between
the official Training and Testing folders**, plus 47 pairs where the same scan carries two different labels.
"No tumor" images are worst: 85–95% of them have a near-copy somewhere in the dataset.

![Train/test near-duplicates](results/01_cross_split_duplicates.png)

After pairwise cleaning (test copies removed from training, label conflicts dropped), the clean split is
3,054 train / 540 validation / 1,332 test images.

### 2. Leakage inflates every model
Each model was trained twice with an identical recipe, once on the clean split and once with the duplicates
left in ("leaky"), and evaluated on the same clean test set.

| Model | Clean | Leaky | Inflation |
|---|---|---|---|
| HOG + SVM | 82.7% | 89.7% | +7.0 |
| Small CNN (from scratch) | 90.7% | 95.0% | +4.3 |
| ConvNeXt-Tiny (pretrained) | 93.8% | 96.0% | +2.2 |

Leaky models score 98–100% on test scans that have a copy in the training set: they partly memorise.

### 3. Model comparison (clean split)

| Model | Test accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| HOG + SVM | 82.7% | 0.830 | – |
| Small CNN | 90.7% | 0.903 | – |
| EfficientNet-B0 | 83.4% | 0.829 | 0.957 |
| ResNet-50 | 85.1% | 0.845 | 0.964 |
| ConvNeXt-Tiny | 93.8% | 0.934 | 0.978 |
| **ConvNeXt-Tiny + fixes (final)** | **94.1%** | **0.941** | – |

All transfer-learning models used the same recipe (12 epochs, AdamW, OneCycle, label smoothing, class weights,
no early stopping). ResNet-50 and EfficientNet-B0 are probably undertrained with that budget.

### 4. The model takes a shortcut through image source
The dataset merges several public collections. Most tumor scans come from one 512×512 contrast-enhanced
collection, while most "no tumor" scans come from others. Error analysis with Grad-CAM showed:

- Heatmaps stay 93–97% inside the brain, so the model is not reading borders or text.
- But accuracy depends heavily on the source: gliomas **98.4%** on the main source vs **27.4%** on other
  sources; meningiomas 98.1% vs 73.5%.
- The clean training set contains **zero** other-source gliomas, so "looks like the main collection" became
  part of what "tumor" means to the model. Its worst mistakes are visible tumors called "no tumor" with
  96–98% confidence.

![Confident mistakes with Grad-CAM](results/04_gradcam_errors.png)

### 5. Partly fixing it

| Training variant | Accuracy | Missed tumors | Glioma, other source | Meningioma, other source |
|---|---|---|---|---|
| Baseline | 93.8% | 51 | 27.4% | 73.5% |
| Source-balanced sampler | 94.6% | 30 | 33.9% | 86.7% |
| Style augmentation + CLAHE | 94.3% | 34 | 45.2% | 73.5% |
| **Both (final)** | 94.1% | **27** | 43.5% | 80.6% |

![Accuracy by image source](results/05_source_accuracy.png)

Missed tumors nearly halve. Overall accuracy barely moves because the affected groups are small, which is
also why accuracy alone hid the problem. A 5-fold cross-validation that mixes all sources reaches 95.9% on the
original test images, but other-source gliomas stay near 55%. That remains the main open problem.

Each variant was trained once with one seed, so differences of 1–2 points between them are within noise.

## NeuroScan AI (demo app)

A local Flask app for presenting the model. It runs entirely on your machine, and on Apple-silicon Macs it uses
the GPU (about 30 ms per scan).

| Welcome | Project results |
|---|---|
| ![Welcome screen](docs/screenshots/welcome.jpg) | ![Results page](docs/screenshots/results.jpg) |

- **Lightbox**: import a slice or pick one of six held-out test scans. Adjust backlight and contrast, then run
  the scan. You can fade the Grad-CAM heatmap and use Invert, Grid and Zoom.
- **Compare** runs the baseline and the final model side by side. On the "known failure" glioma, the baseline
  says "no tumor" with 98.5% confidence; the final model is also wrong, but only 65.6% confident, so the app
  flags the scan for radiologist review.
- **Copy clinical note** and **Save report** (PNG) export a result.
- **Project results** summarises the numbers above.

### Running it

```bash
cd app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py          # then open http://127.0.0.1:5050
```

The app needs trained weights in `models/`. They are not in this repository (each file is over GitHub's
100 MB limit), so train them with notebooks 03 and 05:

| File | Produced by | Used for |
|---|---|---|
| `models/05_balanced_style.pt` | `05_source_shortcut.ipynb` | Final model (required) |
| `models/03_convnext_tiny.pt` | `03_transfer_learning.ipynb` | Baseline, for Compare |
| `models/03_resnet50.pt`, `models/03_efficientnet_b0.pt` | `03_transfer_learning.ipynb` | Optional extra models |

The app shows a notice until a weights file is present and picks new files up on the next page refresh.

## Repository layout

```
├── app/                  NeuroScan AI (Flask): app.py, inference.py, templates/, static/
├── notebooks/            The six Colab notebooks, with their outputs
├── notebook_builders/    Scripts that generate the notebooks (nb_common.py holds shared code)
├── results/              Summaries (*_summary.txt), tables (*.csv) and figures (*.png) from each notebook
├── data/splits.csv       The clean train/val/test split after duplicate removal
├── models/               Trained weights go here (not tracked)
└── docs/screenshots/     App screenshots
```

| Notebook | What it does |
|---|---|
| `01_eda` | Data overview, exact and perceptual-hash duplicate detection, threshold check, clean split |
| `02_baselines` | HOG + SVM and a small CNN, each trained clean and leaky |
| `03_transfer_learning` | ResNet-50, EfficientNet-B0 and ConvNeXt-Tiny (timm), plus a leaky ConvNeXt |
| `04_explainability` | Grad-CAM, error analysis, confidence thresholds, accuracy by image source |
| `05_source_shortcut` | Balanced sampling, style augmentation, CLAHE, 5-fold CV stratified by class × source |
| `06_demo_app` | An earlier Gradio version of the demo that runs in Colab |

### Reproducing the notebooks

The notebooks were run in Google Colab (T4 GPU) against a Google Drive folder `MyDrive/brain-tumor-mri/`:

1. Download the dataset from Kaggle and upload its `Training/` and `Testing/` folders to
   `MyDrive/brain-tumor-mri/MRI-data/`.
2. Open the notebooks in Colab in order (01 → 05) and run all cells. Notebook 01 writes `splits.csv`, which
   the others read; each notebook writes its outputs to `results/` and `models/` in that Drive folder.

Rough T4 GPU times: 03 and 05 take about 45–50 minutes each; the others take a few minutes. To change a notebook,
edit its builder and regenerate it, for example `cd notebook_builders && python build_04.py ../notebooks/04_explainability.ipynb`.

For local work, put the dataset in `data/MRI-data/Training` and `data/MRI-data/Testing`; all paths in
`data/splits.csv` are relative to `data/MRI-data/`.

## Limitations

- **Not a medical device.** This is a course project on a public dataset of single 2D slices, with no patient
  metadata, and it should not be used for diagnosis.
- Gliomas from image sources missing from the training data are still often classified as "no tumor".
- Image size is used as a proxy for image source; the dataset does not record the source directly.
- Every result comes from a single training run per configuration.

## Acknowledgements

Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
by Masoud Nickparvar (a combination of the figshare, SARTAJ and Br35H collections). Models come from
[timm](https://github.com/huggingface/pytorch-image-models).

## License

Code in this repository is released under the [MIT License](LICENSE). The dataset is not included and keeps
its own terms on Kaggle.
