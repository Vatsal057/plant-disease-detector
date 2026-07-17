"""
config.py
---------
Class labels and human-readable disease information.
The PlantVillage dataset uses folder names like 'Tomato___Late_blight'.
We map these to display names and plain-English descriptions.
"""

# These are the 15 classes we train on (a balanced subset of PlantVillage).
# Format: folder_name -> (display_name, short_description, severity)
CLASS_INFO = {
    "Tomato___healthy": (
        "Tomato — Healthy",
        "The leaf appears healthy with no visible signs of disease.",
        "none",
    ),
    "Tomato___Late_blight": (
        "Tomato — Late Blight",
        "Caused by Phytophthora infestans. Dark brown patches with water-soaked borders. "
        "Spreads rapidly in cool, wet conditions. Treat with copper-based fungicides.",
        "high",
    ),
    "Tomato___Early_blight": (
        "Tomato — Early Blight",
        "Caused by Alternaria solani. Concentric ring patterns on older leaves. "
        "Remove affected leaves and apply mancozeb-based spray.",
        "medium",
    ),
    "Tomato___Leaf_Mold": (
        "Tomato — Leaf Mold",
        "Caused by Passalora fulva. Yellow patches on the upper leaf surface with "
        "olive-green mold below. Improve ventilation and reduce humidity.",
        "medium",
    ),
    "Potato___healthy": (
        "Potato — Healthy",
        "The leaf appears healthy with no visible signs of disease.",
        "none",
    ),
    "Potato___Late_blight": (
        "Potato — Late Blight",
        "Same pathogen as tomato late blight. Dark lesions with white mold on leaf underside. "
        "Destroy infected plants; apply preventive copper fungicides.",
        "high",
    ),
    "Potato___Early_blight": (
        "Potato — Early Blight",
        "Caused by Alternaria solani. Dark brown spots with yellow halos on older leaves. "
        "Rotate crops and apply fungicide at first sign.",
        "medium",
    ),
    "Pepper,_bell___healthy": (
        "Bell Pepper — Healthy",
        "The leaf appears healthy with no visible signs of disease.",
        "none",
    ),
    "Pepper,_bell___Bacterial_spot": (
        "Bell Pepper — Bacterial Spot",
        "Caused by Xanthomonas species. Small water-soaked spots that turn brown "
        "with yellow halos. Use disease-free seeds and copper-based bactericides.",
        "medium",
    ),
    "Corn_(maize)___healthy": (
        "Maize — Healthy",
        "The leaf appears healthy with no visible signs of disease.",
        "none",
    ),
    "Corn_(maize)___Common_rust_": (
        "Maize — Common Rust",
        "Caused by Puccinia sorghi. Oval to elongated pustules on both leaf surfaces. "
        "Plant resistant varieties; apply fungicide at early infection stage.",
        "medium",
    ),
    "Corn_(maize)___Northern_Leaf_Blight": (
        "Maize — Northern Leaf Blight",
        "Caused by Exserohilum turcicum. Long, cigar-shaped grey-green lesions. "
        "Rotate with non-host crops and use resistant hybrids.",
        "high",
    ),
    "Rice___healthy": (
        "Rice — Healthy",
        "The leaf appears healthy with no visible signs of disease.",
        "none",
    ),
    "Rice___Leaf_smut": (
        "Rice — Leaf Smut",
        "Caused by Tilletia barclayana. Small, angular black spots on leaf surface. "
        "Use certified disease-free seeds and seed treatment with fungicides.",
        "low",
    ),
    "Rice___Brown_spot": (
        "Rice — Brown Spot",
        "Caused by Helminthosporium oryzae. Oval brown spots with yellow halos. "
        "Apply potassium fertiliser and mancozeb fungicide spray.",
        "medium",
    ),
}

CLASS_NAMES   = list(CLASS_INFO.keys())
NUM_CLASSES   = len(CLASS_NAMES)

SEVERITY_COLOR = {
    "none":   "#22c55e",
    "low":    "#84cc16",
    "medium": "#f59e0b",
    "high":   "#ef4444",
}
