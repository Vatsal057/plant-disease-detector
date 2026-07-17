"""
train.py
--------
Fine-tunes EfficientNet-B0 on a PlantVillage subset for plant disease detection.

Designed to run on Google Colab (free T4 GPU, ~25-30 min).
After training, downloads best_model.pth — put it in the weights/ folder.

─── Google Colab quickstart ───────────────────────────────────────────────────
1. Open colab.research.google.com
2. Runtime → Change runtime type → T4 GPU
3. Upload this file and run:

   !pip install timm scikit-learn tqdm kaggle
   !mkdir -p ~/.kaggle
   # Upload kaggle.json when prompted
   from google.colab import files; files.upload()
   !cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   !python train.py

4. Download the saved weights/best_model.pth
5. Put it in the weights/ folder of this project
───────────────────────────────────────────────────────────────────────────────
"""

import os
import shutil
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import timm
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
KAGGLE_DATASET   = "emmarex/plantdisease"
DATA_RAW         = "plantvillage_raw"
DATA_DIR         = "plantvillage_subset"
WEIGHTS_DIR      = "weights"
BEST_MODEL_PATH  = f"{WEIGHTS_DIR}/best_model.pth"

# Classes to train on (must match config.py CLASS_NAMES)
TARGET_CLASSES = [
    "Tomato___healthy", "Tomato___Late_blight", "Tomato___Early_blight",
    "Tomato___Leaf_Mold", "Potato___healthy", "Potato___Late_blight",
    "Potato___Early_blight", "Pepper,_bell___healthy",
    "Pepper,_bell___Bacterial_spot", "Corn_(maize)___healthy",
    "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
    "Rice___healthy", "Rice___Leaf_smut", "Rice___Brown_spot",
]

IMAGES_PER_CLASS = 300     # keep training fast and balanced
IMG_SIZE         = 224
BATCH_SIZE       = 32
EPOCHS_FROZEN    = 5       # train only classifier head
EPOCHS_FINETUNE  = 8       # unfreeze all and finetune
LR_FROZEN        = 1e-3
LR_FINETUNE      = 2e-5
SEED             = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ── Data download ─────────────────────────────────────────────────────────────
def download_data():
    print("Downloading PlantVillage dataset from Kaggle…")
    os.makedirs(DATA_RAW, exist_ok=True)
    ret = os.system(f"kaggle datasets download -d {KAGGLE_DATASET} -p {DATA_RAW} --unzip")
    if ret != 0:
        raise RuntimeError("Kaggle download failed. Check ~/.kaggle/kaggle.json")
    print("  ✓ Download complete")


def find_image_root(base: Path) -> Path:
    for root, dirs, files in os.walk(base):
        p = Path(root)
        subdirs = [d for d in p.iterdir() if d.is_dir()]
        for sub in subdirs:
            imgs = list(sub.glob("*.jpg")) + list(sub.glob("*.JPG")) + list(sub.glob("*.png"))
            if imgs:
                return p
    return base


def prepare_subset():
    if Path(DATA_DIR).exists():
        shutil.rmtree(DATA_DIR)

    root = find_image_root(Path(DATA_RAW))
    print(f"  Dataset root: {root}")

    available = {d.name: d for d in root.iterdir() if d.is_dir()}
    missing   = [c for c in TARGET_CLASSES if c not in available]
    if missing:
        print(f"  ⚠ Classes not found in dataset: {missing}")
        # Remove missing from target list so training continues
        for m in missing:
            TARGET_CLASSES.remove(m)

    for cls in TARGET_CLASSES:
        src    = available[cls]
        imgs   = sorted(src.glob("*.[jJpP][pPnN][gG]"))
        chosen = random.sample(imgs, min(IMAGES_PER_CLASS, len(imgs)))
        dst    = Path(DATA_DIR) / "all" / cls
        dst.mkdir(parents=True, exist_ok=True)
        for img in chosen:
            shutil.copy(img, dst / img.name)

    print(f"  ✓ Prepared {len(TARGET_CLASSES)} classes, {IMAGES_PER_CLASS} images each")


# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def make_loaders():
    full = datasets.ImageFolder(f"{DATA_DIR}/all", transform=train_tf)

    # Stratified split
    from collections import defaultdict
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(full.samples):
        class_indices[label].append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for label, indices in class_indices.items():
        random.shuffle(indices)
        n = len(indices)
        t = int(n * 0.7)
        v = int(n * 0.15)
        train_idx.extend(indices[:t])
        val_idx.extend(indices[t:t+v])
        test_idx.extend(indices[t+v:])

    train_ds = Subset(full, train_idx)
    val_ds   = Subset(datasets.ImageFolder(f"{DATA_DIR}/all", transform=val_tf), val_idx)
    test_ds  = Subset(datasets.ImageFolder(f"{DATA_DIR}/all", transform=val_tf), test_idx)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_dl, val_dl, test_dl, full.class_to_idx


# ── Model ─────────────────────────────────────────────────────────────────────
def build_model(num_classes: int):
    model = timm.create_model("efficientnet_b0", pretrained=True, num_classes=num_classes)
    # Freeze all but the classifier
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False
    return model.to(DEVICE)


# ── Training loop ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in tqdm(loader, leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            if train:
                optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total


def train_model(train_dl, val_dl, num_classes):
    model    = build_model(num_classes)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    # Phase 1: frozen backbone
    print("\n── Phase 1: Training classifier head ──")
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FROZEN)
    for epoch in range(1, EPOCHS_FROZEN + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, opt, train=True)
        vl_loss, vl_acc = run_epoch(model, val_dl,   criterion, opt, train=False)
        print(f"  Epoch {epoch:2d}  train {tr_acc:.3f}  val {vl_acc:.3f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    # Phase 2: full fine-tuning
    print("\n── Phase 2: Full fine-tuning ──")
    for param in model.parameters():
        param.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FINETUNE)
    for epoch in range(1, EPOCHS_FINETUNE + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, opt, train=True)
        vl_loss, vl_acc = run_epoch(model, val_dl,   criterion, opt, train=False)
        scheduler.step()
        print(f"  Epoch {epoch:2d}  train {tr_acc:.3f}  val {vl_acc:.3f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), BEST_MODEL_PATH)

    print(f"\n  Best val accuracy: {best_val_acc:.4f}")
    print(f"  Model saved → {BEST_MODEL_PATH}")
    return model


def evaluate(model, test_dl, class_to_idx):
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in test_dl:
            imgs = imgs.to(DEVICE)
            preds = model(imgs).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    names = [idx_to_class[i] for i in sorted(idx_to_class)]
    print("\n── Test set evaluation ──")
    print(classification_report(all_labels, all_preds, target_names=names, digits=3))


if __name__ == "__main__":
    download_data()
    prepare_subset()
    train_dl, val_dl, test_dl, class_to_idx = make_loaders()
    num_classes = len(class_to_idx)
    print(f"\nTraining on {num_classes} classes on {DEVICE}")
    model = train_model(train_dl, val_dl, num_classes)

    # Load best weights for evaluation
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    evaluate(model, test_dl, class_to_idx)

    # Save class mapping alongside weights
    import json
    with open(f"{WEIGHTS_DIR}/class_to_idx.json", "w") as f:
        json.dump(class_to_idx, f, indent=2)
    print(f"\n✓ Done. Download {BEST_MODEL_PATH} and class_to_idx.json, put them in weights/")
