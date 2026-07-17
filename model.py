"""
model.py
--------
Loads the trained EfficientNet-B0, runs inference, and generates
Grad-CAM heatmaps showing which leaf regions drove the prediction.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

# torch / timm / torchvision are imported lazily inside the functions that need
# them, so lightweight helpers (is_ready, config checks) import without the ML stack.

WEIGHTS_DIR    = "weights"
MODEL_PATH     = f"{WEIGHTS_DIR}/best_model.pth"
CLASS_MAP_PATH = f"{WEIGHTS_DIR}/class_to_idx.json"
IMG_SIZE       = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_model     = None
_device    = None
_idx2cls   = None


def _preprocess():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def is_ready() -> bool:
    return Path(MODEL_PATH).exists() and Path(CLASS_MAP_PATH).exists()


def load_model():
    global _model, _device, _idx2cls

    if _model is not None:
        return _model, _device, _idx2cls

    if not is_ready():
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}.\n"
            "Run train.py on Google Colab first, then place\n"
            "best_model.pth and class_to_idx.json in the weights/ folder."
        )

    import timm
    import torch

    with open(CLASS_MAP_PATH) as f:
        class_to_idx = json.load(f)
    _idx2cls = {v: k for k, v in class_to_idx.items()}

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _model  = timm.create_model(
        "efficientnet_b0", pretrained=False, num_classes=len(class_to_idx)
    )
    _model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
    _model = _model.to(_device).eval()

    return _model, _device, _idx2cls


def predict(pil_image: Image.Image) -> dict:
    """
    Returns:
        class_name   : str   (e.g. 'Tomato___Late_blight')
        confidence   : float (0–1)
        top5         : list of (class_name, prob)
    """
    import torch

    model, device, idx2cls = load_model()
    tf    = _preprocess()
    tensor = tf(pil_image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    top5_idx  = np.argsort(probs)[::-1][:5]
    top5      = [(idx2cls[i], float(probs[i])) for i in top5_idx]

    return {
        "class_name": top5[0][0],
        "confidence": top5[0][1],
        "top5":       top5,
    }


def gradcam(pil_image: Image.Image) -> np.ndarray:
    """
    Generates a Grad-CAM heatmap for the predicted class.
    Returns an RGB numpy array (same size as input) with the heatmap overlaid.
    """
    import torch

    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as e:
        raise ImportError("Install grad-cam:  pip install grad-cam") from e

    model, device, idx2cls = load_model()
    tf     = _preprocess()
    tensor = tf(pil_image.convert("RGB")).unsqueeze(0).to(device)

    # EfficientNet-B0 in timm: last conv block is model.blocks[-1]
    target_layers = [model.blocks[-1]]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        with torch.no_grad():
            logits = model(tensor)
        pred_class = int(logits.argmax(1).item())
        targets    = [ClassifierOutputTarget(pred_class)]
        grayscale  = cam(input_tensor=tensor, targets=targets)[0]

    # Prepare RGB base image (un-normalised, 0–1 float)
    rgb = np.array(pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255.0
    rgb = np.clip(rgb, 0, 1)

    overlay = show_cam_on_image(rgb, grayscale, use_rgb=True)
    return overlay   # uint8 numpy array, shape (224, 224, 3)
