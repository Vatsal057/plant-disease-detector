# 🌿 Plant Disease Detector

> Upload a leaf photo. Get an instant disease diagnosis — with a Grad-CAM heatmap showing exactly which part of the leaf triggered the prediction.

[![CI](https://github.com/your-username/plant-disease-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/plant-disease-detector/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

I built this around a specific frustration: most plant disease classification demos show you a prediction and a confidence score, and that's it. You have no idea whether the model is actually looking at the leaf lesion or at the soil in the background. The Grad-CAM overlay answers that directly — it highlights the image regions that had the highest influence on the prediction. On healthy leaves, the activation spreads uniformly. On diseased ones, it concentrates on the lesion.

**Live demo:** [huggingface.co/spaces/your-username/plant-disease](https://huggingface.co/spaces)

---

## What it does

- Classifies leaf images across 15 classes: 5 crops × (healthy + common diseases)
- Shows a **Grad-CAM heatmap** — red regions = where the model focused
- Displays disease severity (none / low / medium / high) and plain-English description
- Top-5 probability breakdown chart

---

## Supported crops and diseases

| Crop | Classes |
|---|---|
| 🍅 Tomato | Healthy, Late Blight, Early Blight, Leaf Mold |
| 🥔 Potato | Healthy, Late Blight, Early Blight |
| 🫑 Bell Pepper | Healthy, Bacterial Spot |
| 🌽 Maize | Healthy, Common Rust, Northern Leaf Blight |
| 🌾 Rice | Healthy, Brown Spot, Leaf Smut |

---

## How it works

**Training:** EfficientNet-B0 pretrained on ImageNet, fine-tuned on PlantVillage in two phases:
1. Freeze backbone, train only the classifier head (5 epochs, lr=1e-3)
2. Unfreeze all layers, fine-tune with low learning rate (8 epochs, lr=2e-5)

**Explainability:** Grad-CAM hooks into the last convolutional block of EfficientNet and computes gradients of the predicted class score with respect to the feature map activations. This produces a per-pixel importance map that gets overlaid on the original image.

---

## Setup

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model (Google Colab, ~25-30 min)

You need to run `train.py` once on Colab to generate the weights file.

1. Open [colab.research.google.com](https://colab.research.google.com)
2. Runtime → Change runtime type → **T4 GPU**
3. Run these cells:

```python
# Cell 1 — install
!pip install timm scikit-learn tqdm kaggle

# Cell 2 — Kaggle key
import os
os.makedirs("/root/.kaggle", exist_ok=True)
# Upload kaggle.json when prompted
from google.colab import files
uploaded = files.upload()
!cp kaggle.json /root/.kaggle/ && chmod 600 /root/.kaggle/kaggle.json

# Cell 3 — upload and run train.py
from google.colab import files
files.upload()   # upload train.py and config.py
!python train.py

# Cell 4 — download weights
files.download("weights/best_model.pth")
files.download("weights/class_to_idx.json")
```

4. Move both downloaded files into the `weights/` folder of this project.

### Step 3 — Run the app
```bash
streamlit run app.py
```

---

## Deploy to Hugging Face Spaces

The `weights/` folder (two files, ~20MB total) must be committed to the repo.

```bash
git lfs install
git lfs track "*.pth"

git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE
cp -r . YOUR_SPACE/
cd YOUR_SPACE
git add .
git commit -m "initial deploy"
git push
```

---

## Model performance

Expected test accuracy after training: **~91-93%** on the 15-class subset.

The most common confusion is between Early Blight and Late Blight on the same crop — the lesion patterns are visually similar. The Grad-CAM overlays on misclassified images show the model fixating on the lesion boundary, which makes sense given how similar those boundaries look across the two diseases.

---

## Stack

| Component | Tool |
|---|---|
| Model | EfficientNet-B0 via `timm` |
| Explainability | Grad-CAM via `pytorch-grad-cam` |
| Training | PyTorch, 2-phase fine-tuning |
| Dataset | PlantVillage (Kaggle: `emmarex/plantdisease`) |
| UI | Streamlit |
| Deployment | Hugging Face Spaces |
