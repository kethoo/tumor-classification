"""NeuroScan AI - local demo app for the brain tumor MRI classifier.

Run:  .venv/bin/python app.py   then open http://127.0.0.1:5050
"""
import csv
import io
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from inference import (CLASSES, MODELS, Scanner, available_models, crop_and_resize, crop_brain, heatmap_rgba,
                       png_data_url)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get('NEUROSCAN_MODELS', PROJECT_DIR / 'models'))
RESULTS_DIR = PROJECT_DIR / 'results'
SAMPLES_DIR = Path(__file__).resolve().parent / 'static' / 'samples'
REVIEW_THRESHOLD = 0.70  # below this confidence the result is flagged for radiologist review

NICE = {'glioma': 'Glioma', 'meningioma': 'Meningioma', 'notumor': 'No tumor', 'pituitary': 'Pituitary tumor'}

# Test-set scans (never seen in training) offered as the reference cohort
SAMPLES = [
    dict(file='glioma_Te-gl_131.jpg', label='glioma', title='Glioma', id='NS-GL01', study='TE-GL_131', note='main source'),
    dict(file='meningioma_Te-me_269.jpg', label='meningioma', title='Meningioma', id='NS-MN02', study='TE-ME_269', note='main source'),
    dict(file='pituitary_Te-pi_329.jpg', label='pituitary', title='Pituitary', id='NS-PT03', study='TE-PI_329', note='main source'),
    dict(file='notumor_Te-no_100.jpg', label='notumor', title='No Tumor', id='NS-NT04', study='TE-NO_100', note='other source'),
    dict(file='meningioma-other_Te-me_210.jpg', label='meningioma', title='Meningioma', id='NS-MN05', study='TE-ME_210', note='other source'),
    dict(file='glioma-failure_Te-gl_335.jpg', label='glioma', title='Glioma', id='NS-GL06', study='TE-GL_335', note='known failure'),
]
DISPLAY_SIZE = 512  # the lightbox shows a sharper crop than the 224x224 model input
SAMPLES_BY_FILE = {s['file']: s for s in SAMPLES}

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 15 * 1024 * 1024
scanner = Scanner(MODELS_DIR)


class BadRequest(Exception):
    pass


@app.errorhandler(BadRequest)
def bad_request(e):
    return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_large(e):
    return jsonify(error='File is too large (limit 15 MB).'), 413


def read_gray():
    """The uploaded file or the chosen sample -> (grayscale uint8 image, sample info or None)."""
    sample = SAMPLES_BY_FILE.get(request.form.get('sample', ''))
    if sample:
        source = SAMPLES_DIR / sample['file']
    elif 'image' in request.files:
        source = io.BytesIO(request.files['image'].read())
    else:
        raise BadRequest('No image received.')
    try:
        return np.array(Image.open(source).convert('L')), sample
    except (UnidentifiedImageError, OSError):
        raise BadRequest('That file is not an image the app can read. Use a JPG or PNG.')


def describe(key, probs, cam, ms):
    order = np.argsort(-probs)
    top = CLASSES[order[0]]
    return dict(
        key=key, name=MODELS[key]['name'], short=MODELS[key]['short'],
        top=top, top_nice=NICE[top], confidence=float(probs[order[0]]), ms=round(ms),
        review=bool(probs[order[0]] < REVIEW_THRESHOLD),
        probs=[dict(cls=CLASSES[i], nice=NICE[CLASSES[i]], p=float(probs[i])) for i in order],
        heatmap=png_data_url(heatmap_rgba(cam)),
    )


def model_list():
    # re-checked on every page load, so weights copied in while the app runs show up after a refresh
    return [dict(key=k, **MODELS[k]) for k in available_models(MODELS_DIR)]


@app.get('/')
def welcome():
    return render_template('welcome.html', models=model_list())


@app.get('/scanner')
def scanner_page():
    return render_template('scanner.html', page='scanner', models=model_list(), samples=SAMPLES,
                           models_dir=MODELS_DIR, threshold=int(REVIEW_THRESHOLD * 100))


@app.post('/api/preview')
def preview():
    gray, _ = read_gray()
    crop = crop_brain(gray)
    display = cv2.resize(crop, (DISPLAY_SIZE, DISPLAY_SIZE),
                         interpolation=cv2.INTER_AREA if min(crop.shape) >= DISPLAY_SIZE else cv2.INTER_CUBIC)
    return jsonify(image=png_data_url(display), original=f'{gray.shape[1]}×{gray.shape[0]}')


@app.post('/api/scan')
def scan():
    gray, sample = read_gray()
    cropped = crop_and_resize(gray)
    key = request.form.get('model', '')
    keys_available = available_models(MODELS_DIR)
    if key not in keys_available:
        raise BadRequest('Unknown model.')
    brightness = float(np.clip(float(request.form.get('brightness', 100)), 50, 150))
    contrast = float(np.clip(float(request.form.get('contrast', 100)), 50, 150))
    keys = [key]
    partner = 'final' if key == 'baseline' else 'baseline'
    if request.form.get('compare') == '1' and partner in keys_available and partner != key:
        keys.append(partner)

    results = []
    for k in keys:
        _, probs, cam, ms = scanner.scan(k, cropped, brightness, contrast)
        results.append(describe(k, probs, cam, ms))
    truth = dict(cls=sample['label'], nice=NICE[sample['label']]) if sample else None
    return jsonify(clahe=MODELS[key]['clahe'], results=results, truth=truth)


# ---------- project results page ----------

def read_csv(path):
    path = Path(path)
    return list(csv.DictReader(path.open())) if path.exists() else []


def project_results():
    r02 = {r['model']: r for r in read_csv(RESULTS_DIR / '02_results.csv')}
    r03 = {r['model']: r for r in read_csv(RESULTS_DIR / '03_results.csv')}
    r05 = {r['model']: r for r in read_csv(RESULTS_DIR / '05_results.csv')}
    splits = read_csv(PROJECT_DIR / 'data' / 'splits.csv')

    def pct(row, col):
        return float(row[col]) * 100 if row and row.get(col) not in (None, '') else None

    final, base = r05.get('balanced+style'), r05.get('baseline (03)')
    stats = dict(
        final_acc=pct(final, 'accuracy'),
        missed_before=int(base['missed_tumors']) if base else None,
        missed_after=int(final['missed_tumors']) if final else None,
        removed=7200 - len(splits) if splits else None,
        leaky_cnn=pct(r02.get('cnn_leaky'), 'accuracy'), clean_cnn=pct(r02.get('cnn_clean'), 'accuracy'),
    )
    ladder = [(label, pct(row, 'accuracy')) for label, row in [
        ('HOG + SVM', r02.get('svm_hog_clean')), ('Small CNN', r02.get('cnn_clean')),
        ('EfficientNet-B0', r03.get('efficientnet_b0')), ('ResNet-50', r03.get('resnet50')),
        ('ConvNeXt-Tiny', r03.get('convnext_tiny')), ('ConvNeXt-Tiny + fixes (final)', final),
    ] if row]
    leakage = [(label, pct(r02.get(c) or r03.get(c), 'accuracy'), pct(r02.get(l) or r03.get(l), 'accuracy'))
               for label, c, l in [('HOG + SVM', 'svm_hog_clean', 'svm_hog_leaky'),
                                   ('Small CNN', 'cnn_clean', 'cnn_leaky'),
                                   ('ConvNeXt-Tiny', 'convnext_tiny', 'convnext_tiny_leaky')]
               if (r02.get(c) or r03.get(c)) and (r02.get(l) or r03.get(l))]
    source_cols = [('glioma|512x512', 'Glioma · main'), ('glioma|other', 'Glioma · other'),
                   ('meningioma|512x512', 'Meningioma · main'), ('meningioma|other', 'Meningioma · other'),
                   ('notumor|other', 'No tumor · other')]
    fixes = [dict(label=label, missed=int(row['missed_tumors']), acc=pct(row, 'accuracy'),
                  cells=[pct(row, c) for c, _ in source_cols])
             for label, key in [('Baseline (03)', 'baseline (03)'), ('Balanced sampler', 'balanced_sampler'),
                                ('Style augmentation', 'style_aug'), ('Balanced + style (final)', 'balanced+style')]
             if (row := r05.get(key))]
    return dict(stats=stats, ladder=ladder, leakage=leakage, fixes=fixes,
                source_headers=[h for _, h in source_cols])


FIGURES = [
    ('01_cross_split_duplicates.png', 'Leakage', 'The same scans appear in both Training and Testing (d = perceptual-hash distance).'),
    ('03_cm_convnext_tiny.png', 'Confusion matrix', 'ConvNeXt-Tiny on the clean test set: most errors are tumors predicted as “no tumor”.'),
    ('04_gradcam_correct.png', 'Grad-CAM', 'Where the model looks on correctly classified scans (one class per row).'),
    ('04_gradcam_errors.png', 'Confident mistakes', 'Visible tumors the model misses with 90%+ confidence, mostly from under-represented sources.'),
    ('05_source_accuracy.png', 'Source shortcut', 'Accuracy by image source before and after the fixes.'),
    ('05_clahe_examples.png', 'CLAHE', 'Contrast normalisation used by the final model.'),
]


@app.get('/results')
def results():
    figures = [f for f in FIGURES if (RESULTS_DIR / f[0]).exists()]
    return render_template('results.html', page='results', figures=figures, **project_results())


@app.get('/figures/<path:name>')
def figure(name):
    if name not in {f[0] for f in FIGURES}:
        abort(404)
    return send_from_directory(RESULTS_DIR, name)


if __name__ == '__main__':
    startup_keys = available_models(MODELS_DIR)
    if not startup_keys:
        print(f'WARNING: no model files found in {MODELS_DIR} - see README.md')
    for key in startup_keys:
        print(f'Loading {MODELS[key]["name"]} ({scanner.device}) ...')
        scanner.warm_up(key)
    print('NeuroScan AI running at http://127.0.0.1:5050')
    app.run(host='127.0.0.1', port=5050, debug=False)
