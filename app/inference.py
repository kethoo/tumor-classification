"""Model loading, preprocessing and Grad-CAM - the same pipeline as the training notebooks."""
import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

IMG_SIZE = 224
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']  # alphabetical, as in training
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# key -> model description; only models whose weights file exists are offered
MODELS = {
    'final': dict(name='ConvNeXt-Tiny, balanced + style aug', short='Final model (05)',
                  arch='convnext_tiny.fb_in22k_ft_in1k', file='05_balanced_style.pt', clahe=True,
                  summary='94.1% test accuracy · 27 missed tumors'),
    'baseline': dict(name='ConvNeXt-Tiny, baseline', short='Baseline (03)',
                     arch='convnext_tiny.fb_in22k_ft_in1k', file='03_convnext_tiny.pt', clahe=False,
                     summary='93.8% test accuracy · 51 missed tumors'),
    'resnet50': dict(name='ResNet-50', short='ResNet-50 (03)',
                     arch='resnet50.a1_in1k', file='03_resnet50.pt', clahe=False,
                     summary='85.1% test accuracy'),
    'efficientnet_b0': dict(name='EfficientNet-B0', short='EfficientNet-B0 (03)',
                            arch='efficientnet_b0.ra_in1k', file='03_efficientnet_b0.pt', clahe=False,
                            summary='83.4% test accuracy'),
}


def available_models(models_dir):
    return [key for key, m in MODELS.items() if (Path(models_dir) / m['file']).exists()]


def crop_brain(img, thresh=45, pad=5):
    """Crop a grayscale uint8 image to the bounding box of its largest bright region."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    mask = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.dilate(cv2.erode(mask, None, iterations=2), None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    H, W = img.shape
    return img[max(y - pad, 0):min(y + h + pad, H), max(x - pad, 0):min(x + w + pad, W)]


def crop_and_resize(gray):
    """Grayscale image -> brain crop at 224x224, exactly as in training."""
    return cv2.resize(crop_brain(gray), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def adjust(img, brightness=100, contrast=100):
    """Viewer sliders (percent). Same formula as CSS `contrast(c) brightness(b)`, so the preview matches."""
    img = (img.astype(np.float32) - 128) * contrast / 100 + 128
    return np.clip(img * brightness / 100, 0, 255).astype(np.uint8)


def png_data_url(img):
    """RGB / RGBA / grayscale uint8 array -> data:image/png;base64 URL."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.png', img)
    return 'data:image/png;base64,' + base64.b64encode(buf.tobytes()).decode()


def heatmap_rgba(cam):
    """Grad-CAM (0..1) -> jet-coloured RGBA image; transparency grows where the model paid less attention."""
    rgb = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (np.clip(cam * 1.4, 0, 1) * 255).astype(np.uint8)
    return np.dstack([rgb, alpha])


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, 'grads', grad))

    def __call__(self, x):
        """Returns (softmax probabilities, heatmap 0..1) for the predicted class of one image."""
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, logits[0].argmax()].backward()
        with torch.no_grad():
            weights = self.grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * self.acts).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
            cam -= cam.min()
            cam /= cam.max() + 1e-8
        return logits.detach().softmax(1)[0].cpu().numpy(), cam.cpu().numpy()


def cam_layer(model):
    if hasattr(model, 'stages'):   # ConvNeXt
        return model.stages[-1]
    if hasattr(model, 'layer4'):   # ResNet
        return model.layer4
    return model.conv_head         # EfficientNet


class Scanner:
    """Loads each model once and keeps it in memory; inference is serialised because Grad-CAM keeps state."""

    def __init__(self, models_dir):
        self.models_dir = Path(models_dir)
        # Apple-silicon GPU is ~25x faster than the CPU for Grad-CAM (forward + backward pass)
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self._loaded = {}
        self._lock = threading.Lock()

    def _get(self, key):
        if key not in self._loaded:
            m = MODELS[key]
            model = timm.create_model(m['arch'], pretrained=False, num_classes=len(CLASSES))
            model.load_state_dict(torch.load(self.models_dir / m['file'], map_location='cpu'))
            model.requires_grad_(False)  # Grad-CAM only needs gradients of the activations, not the weights
            model.to(self.device).eval()
            self._loaded[key] = GradCAM(model, cam_layer(model))
        return self._loaded[key]

    def warm_up(self, key):
        """Load a model and run one dummy scan, so the first real click is fast."""
        self.scan(key, np.zeros((IMG_SIZE, IMG_SIZE), np.uint8))

    def scan(self, key, cropped, brightness=100, contrast=100):
        """cropped: 224x224 uint8 brain crop. Returns the exact model input and the prediction."""
        img = adjust(cropped, brightness, contrast)
        if MODELS[key]['clahe']:
            img = CLAHE.apply(img)
        x = torch.from_numpy(img).float().div(255)[None, None].expand(-1, 3, -1, -1)
        x = ((x - MEAN) / STD).to(self.device).requires_grad_(True)
        with self._lock:
            gradcam = self._get(key)
            start = time.perf_counter()
            probs, cam = gradcam(x)
            ms = (time.perf_counter() - start) * 1000
        return img, probs, cam, ms
