"""
app.py  —  Plant Disease Detector
-----------------------------------
Upload a leaf photo. Get a disease prediction, confidence score,
and a Grad-CAM heatmap showing which part of the leaf the model
focused on when making the decision.

Run:  streamlit run app.py

Note: weights/best_model.pth must exist.
      Run train.py on Google Colab first if it doesn't.
"""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model as M
from config import CLASS_INFO, NUM_CLASSES, SEVERITY_COLOR

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background: #f0fdf4;
    color: #14532d;
}
.hero {
    font-size: 2.5rem; font-weight: 800; color: #14532d; line-height: 1.1;
}
.sub { color: #6b7280; font-size: .9rem; margin-top: 2px; margin-bottom: 1rem; }
.card {
    background: white; border: 1px solid #d1fae5; border-radius: 12px;
    padding: 1.4rem; margin-bottom: 1rem;
}
.class-name {
    font-size: 1.3rem; font-weight: 700; color: #14532d; margin-bottom: 4px;
}
.confidence-bar-bg {
    background: #d1fae5; border-radius: 20px; height: 10px; margin: 8px 0;
}
.severity-badge {
    display: inline-block; border-radius: 20px; padding: 2px 12px;
    font-size: .75rem; font-weight: 700; letter-spacing: .04em;
    text-transform: uppercase;
}
.label { font-size: .7rem; font-weight: 700; letter-spacing: .1em;
         text-transform: uppercase; color: #9ca3af; margin-bottom: 4px; }
.mono { font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: #374151; }
div[data-testid="stButton"]>button {
    background: #16a34a; color: white; border: none; border-radius: 8px;
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700;
    font-size: .88rem; padding: .55rem 1.5rem; transition: background .15s;
}
div[data-testid="stButton"]>button:hover { background: #15803d; }
section[data-testid="stSidebar"] { background: #f0fdf4; border-right: 1px solid #d1fae5; }
hr { border-color: #d1fae5; }
</style>
""", unsafe_allow_html=True)


# ── Bootstrap ─────────────────────────────────────────────────────────────────
model_ready = M.is_ready()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🌿 About")
    st.markdown(
        "This tool detects diseases in plant leaves using a fine-tuned "
        "**EfficientNet-B0** model trained on PlantVillage data.\n\n"
        "The **Grad-CAM heatmap** shows exactly which region of the leaf "
        "the model focused on — red means high activation."
    )
    st.divider()
    st.markdown("### 🌱 Supported crops")
    crops = {"🍅 Tomato": 4, "🥔 Potato": 3, "🫑 Bell Pepper": 2,
             "🌽 Maize": 3, "🌾 Rice": 3}
    for crop, n in crops.items():
        st.markdown(f"**{crop}** — {n} classes (healthy + diseases)")
    st.divider()
    st.markdown(
        "<small style='color:#6b7280'>Model: EfficientNet-B0 · PlantVillage dataset<br>"
        "Training: 2-phase fine-tuning on Google Colab T4</small>",
        unsafe_allow_html=True,
    )


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero">🌿 Plant Disease Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub">Upload a leaf photo — get an instant disease diagnosis '
    'with an explainability heatmap</div>',
    unsafe_allow_html=True,
)
st.divider()

if not model_ready:
    st.error(
        "**Model weights not found.**\n\n"
        "Run `train.py` on Google Colab to generate `weights/best_model.pth`, "
        "then restart this app.\n\n"
        "See [README.md](./README.md) for step-by-step Colab instructions."
    )
    st.stop()


# ── Main ──────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load():
    M.load_model()
    return True

load()

col_up, col_res = st.columns([1, 2], gap="large")

with col_up:
    st.markdown('<div class="label">Upload a leaf image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "leaf", type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    if uploaded:
        pil = Image.open(uploaded).convert("RGB")
        st.image(pil, caption="Your image", use_container_width=True)
        run_btn = st.button("Analyse Leaf 🔍", use_container_width=True)
    else:
        st.markdown(
            '<div style="border:2px dashed #d1fae5;border-radius:10px;'
            'padding:2rem;text-align:center;color:#9ca3af">'
            'Drag and drop a leaf photo here</div>',
            unsafe_allow_html=True,
        )
        run_btn = False

with col_res:
    if uploaded and run_btn:
        with st.spinner("Analysing…"):
            result = M.predict(pil)
            heatmap = M.gradcam(pil)

        cls_key  = result["class_name"]
        conf     = result["confidence"]
        display, description, severity = CLASS_INFO.get(
            cls_key, (cls_key, "No description available.", "medium")
        )
        sev_color = SEVERITY_COLOR[severity]

        # ── Prediction card ───────────────────────────────────────────────
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f'<div class="class-name">{display}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<span class="severity-badge" style="background:{sev_color}22;'
            f'color:{sev_color};border:1px solid {sev_color}44">'
            f'{"⚠ " if severity != "none" else "✓ "}{severity.upper()} SEVERITY'
            f'</span>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div style="margin-top:10px"><span class="label">Confidence</span>'
            f'<div class="confidence-bar-bg">'
            f'<div style="width:{conf*100:.0f}%;background:{sev_color};'
            f'height:10px;border-radius:20px"></div></div>'
            f'<span class="mono">{conf*100:.1f}%</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Description ───────────────────────────────────────────────────
        st.markdown('<div class="label">What this means</div>', unsafe_allow_html=True)
        st.info(description)

        # ── Grad-CAM ──────────────────────────────────────────────────────
        st.markdown('<div class="label" style="margin-top:1rem">Grad-CAM — where the model looked</div>',
                    unsafe_allow_html=True)
        cam_col1, cam_col2 = st.columns(2)
        with cam_col1:
            st.image(pil.resize((224, 224)), caption="Original", use_container_width=True)
        with cam_col2:
            st.image(heatmap, caption="Grad-CAM heatmap (red = high activation)",
                     use_container_width=True)

        # ── Top-5 probabilities ───────────────────────────────────────────
        with st.expander("📊 Full probability breakdown"):
            fig, ax = plt.subplots(figsize=(6, 3))
            fig.patch.set_facecolor("#f0fdf4")
            ax.set_facecolor("#f0fdf4")
            labels = [CLASS_INFO.get(c, (c,))[0] for c, _ in result["top5"]]
            probs  = [p * 100 for _, p in result["top5"]]
            colors = ["#16a34a" if i == 0 else "#d1fae5" for i in range(5)]
            ax.barh(labels[::-1], probs[::-1], color=colors[::-1], height=0.6)
            ax.set_xlabel("Probability (%)", color="#6b7280", fontsize=9)
            ax.tick_params(colors="#374151", labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#d1fae5")
            plt.tight_layout(pad=0.4)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    elif not uploaded:
        st.markdown(
            '<div style="color:#9ca3af;padding:4rem 0;text-align:center">'
            'Upload a leaf image on the left to get started.'
            '</div>',
            unsafe_allow_html=True,
        )

st.divider()
st.markdown(
    "<small style='color:#9ca3af'>EfficientNet-B0 · PlantVillage · Grad-CAM · "
    "Portfolio project — MTech Data Science 2024</small>",
    unsafe_allow_html=True,
)
