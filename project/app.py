"""
Astronomical Object Classification — Streamlit Prediction Interface

A clean, professional web UI for classifying celestial objects
(Star / Galaxy / Quasar) using the trained ML pipeline.

Run:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import joblib
import os

# ─── Page Configuration ─────────────────────────────────────────────
st.set_page_config(
    page_title="Stellar Classifier",
    page_icon="🔭",
    layout="centered",
)

ARTEFACT_DIR = "artefacts"

CLASS_INFO = {
    "STAR": {
        "emoji": "⭐",
        "colour": "#ff7f0e",
        "desc": "A self-luminous sphere of plasma undergoing nuclear fusion.",
    },
    "GALAXY": {
        "emoji": "🌌",
        "colour": "#1f77b4",
        "desc": "A gravitationally bound system of stars, gas, dust, and dark matter.",
    },
    "QSO": {
        "emoji": "💫",
        "colour": "#2ca02c",
        "desc": "An extremely luminous Active Galactic Nucleus powered by a supermassive black hole.",
    },
}

# ─── Load Model Artefacts ────────────────────────────────────────────

@st.cache_resource
def load_model():
    """Load saved model artefacts once and cache."""
    if not os.path.isdir(ARTEFACT_DIR):
        return None
    try:
        model = joblib.load(os.path.join(ARTEFACT_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(ARTEFACT_DIR, "scaler.pkl"))
        le = joblib.load(os.path.join(ARTEFACT_DIR, "label_encoder.pkl"))
        feat_names = joblib.load(os.path.join(ARTEFACT_DIR, "feature_names.pkl"))
        return {"model": model, "scaler": scaler, "le": le, "features": feat_names}
    except Exception:
        return None


# ─── UI ──────────────────────────────────────────────────────────────
st.title("🔭 Astronomical Object Classifier")
st.markdown(
    "Predict whether a celestial object is a **Star**, **Galaxy**, or **Quasar** "
    "based on photometric measurements from the Sloan Digital Sky Survey."
)
st.divider()

artefacts = load_model()

if artefacts is None:
    st.warning(
        "**Model artefacts not found.**  \n"
        f"Run `python -m src.train` first to train and save the model to `{ARTEFACT_DIR}/`."
    )
    st.stop()

# ─── Input Form ──────────────────────────────────────────────────────
st.subheader("Enter Observation Features")

col1, col2 = st.columns(2)

with col1:
    ra = st.number_input("Right Ascension (ra)", value=183.531, format="%.4f",
                         help="Angular coordinate on the sky (degrees)")
    dec = st.number_input("Declination (dec)", value=0.0736, format="%.4f",
                          help="Angular coordinate on the sky (degrees)")
    redshift = st.number_input("Redshift", value=0.634, format="%.6f",
                               help="Spectroscopic redshift z")

with col2:
    u_g = st.number_input("u − g (colour index)", value=0.92, format="%.4f",
                          help="Ultraviolet minus green magnitude")
    g_r = st.number_input("g − r (colour index)", value=0.30, format="%.4f",
                          help="Green minus red magnitude")
    r_i = st.number_input("r − i (colour index)", value=0.16, format="%.4f",
                          help="Red minus near-infrared magnitude")
    i_z = st.number_input("i − z (colour index)", value=0.10, format="%.4f",
                          help="Near-infrared slope")

st.divider()

# ─── Prediction ──────────────────────────────────────────────────────
if st.button("🔬 Classify Object", type="primary", use_container_width=True):
    features = {
        "ra": ra, "dec": dec, "redshift": redshift,
        "u_g": u_g, "g_r": g_r, "r_i": r_i, "i_z": i_z,
    }

    # Ensure feature order matches training
    import pandas as pd
    X = pd.DataFrame([features])[artefacts["features"]]
    X_scaled = artefacts["scaler"].transform(X.values)
    pred_label = artefacts["model"].predict(X_scaled)[0]
    pred_class = artefacts["le"].inverse_transform([pred_label])[0]

    info = CLASS_INFO.get(pred_class, {})
    emoji = info.get("emoji", "")
    desc = info.get("desc", "")

    st.success(f"### {emoji}  Prediction: **{pred_class}**")
    st.caption(desc)

    # Confidence display (if model supports predict_proba)
    if hasattr(artefacts["model"], "predict_proba"):
        proba = artefacts["model"].predict_proba(X_scaled)[0]
        st.markdown("**Class Probabilities:**")
        for cls_name, prob in zip(artefacts["le"].classes_, proba):
            ci = CLASS_INFO.get(cls_name, {})
            st.progress(float(prob), text=f"{ci.get('emoji','')} {cls_name}: {prob:.1%}")

st.divider()
st.caption(
    "Built with scikit-learn & Streamlit · "
    "Data: SDSS DR14 · "
    "[Source on GitHub](#)"
)
