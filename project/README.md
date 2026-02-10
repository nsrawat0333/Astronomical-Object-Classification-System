# 🔭 Astronomical Object Classification System

> **A production-grade Machine Learning pipeline for automated classification of celestial objects (Stars, Galaxies & Quasars) from Sloan Digital Sky Survey (SDSS) DR14 photometric data.**

---

## Highlights

| Metric | Value |
|--------|-------|
| **Dataset** | 10,000 SDSS spectroscopic observations |
| **Classes** | Star · Galaxy · Quasar (QSO) |
| **Best Accuracy** | **97 %+** (Random Forest / XGBoost) |
| **Models Compared** | 5 (LR, RF, XGBoost, SVM, MLP) |
| **Feature Engineering** | Photometric colour indices (u−g, g−r, r−i, i−z) |
| **Interface** | Streamlit real-time prediction UI |

---

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Models & Results](#models--results)
- [Streamlit App](#streamlit-app)
- [Future Work](#future-work)
- [Tech Stack](#tech-stack)

---

## Project Overview

Modern astronomical surveys generate millions of observations per night. Manual classification by astronomers is no longer feasible at this scale. This project builds an **end-to-end ML pipeline** that:

1. **Ingests** raw SDSS photometric + spectroscopic data.
2. **Engineers** astrophysically meaningful features (colour indices).
3. **Trains & compares** five model architectures.
4. **Evaluates** with rigorous metrics and error analysis.
5. **Serves** predictions via a Streamlit web interface.

The pipeline achieves **>97% classification accuracy**, with ensemble methods (Random Forest, XGBoost) providing the best balance of accuracy, interpretability, and inference speed.

---

## Architecture

```
┌──────────┐    ┌───────────────┐    ┌─────────────────────┐
│  DATA    │───▶│ PREPROCESSING │───▶│ FEATURE ENGINEERING │
│  LOADER  │    │ • Drop meta   │    │ • Colour indices    │
│          │    │ • Validate    │    │ • u-g, g-r, r-i,    │
│          │    │               │    │   i-z               │
└──────────┘    └───────────────┘    └─────────┬───────────┘
                                               │
                                               ▼
┌──────────┐    ┌───────────────┐    ┌─────────────────────┐
│ PREDICT  │◀───│  EVALUATION   │◀───│  MODEL TRAINING     │
│ (API/UI) │    │ • Accuracy    │    │ • Logistic Reg.     │
│          │    │ • F1-Score    │    │ • Random Forest     │
│          │    │ • Confusion   │    │ • XGBoost           │
│          │    │   Matrix      │    │ • SVM (RBF)         │
└──────────┘    └───────────────┘    │ • Neural Net (MLP)  │
                                     └─────────────────────┘
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/stellar-classification.git
cd stellar-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the SDSS dataset CSV in the data/ directory
#    Download from: https://www.kaggle.com/datasets/lucidlenn/sloan-digital-sky-survey

# 4. Train all models
python -m src.train

# 5. Launch the Streamlit prediction interface
streamlit run app.py

# 6. (Optional) Predict from CLI
python -m src.predict 183.5 0.07 0.634 0.92 0.30 0.16 0.10
```

---

## Project Structure

```
project/
├── notebooks/
│   └── psgq-0922.ipynb          # Full analysis notebook (63 cells)
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Data ingestion & validation
│   ├── preprocess.py            # Cleaning, encoding, scaling
│   ├── features.py              # Colour index construction
│   ├── model.py                 # Model definitions & hyperparameters
│   ├── train.py                 # Training pipeline orchestration
│   ├── evaluate.py              # Metrics computation & reporting
│   └── predict.py               # Inference (library + CLI)
├── artefacts/                   # Saved models & scalers (git-ignored)
├── data/                        # Raw dataset (git-ignored)
├── app.py                       # Streamlit prediction interface
├── requirements.txt
└── README.md
```

---

## Dataset

**Sloan Digital Sky Survey Data Release 14 (SDSS DR14)**

- **10,000** spectroscopic observations
- **17 features** + 1 target class
- **Classes:** GALAXY (≈48%), STAR (≈28%), QSO (≈24%)

Key features used after engineering:
| Feature | Description |
|---------|-------------|
| `ra`, `dec` | Sky coordinates (Right Ascension, Declination) |
| `redshift` | Spectroscopic redshift (cosmological distance proxy) |
| `u_g` | Ultraviolet excess colour index |
| `g_r` | Blue–red spectral gradient |
| `r_i` | Red–infrared gradient |
| `i_z` | Near-infrared slope |

---

## Feature Engineering

Raw SDSS magnitudes (u, g, r, i, z) are **highly correlated** (ρ > 0.95). We transform them into **colour indices** — the standard basis for photometric classification in observational astronomy:

- **u − g**: Sensitive to ultraviolet excess (strong in quasars)
- **g − r**: Captures the blue-red spectral slope
- **r − i**: Red to near-infrared gradient
- **i − z**: Near-infrared spectral slope

Survey metadata (objid, specobjid, run, rerun, camcol, field, plate, mjd, fiberid) is dropped to prevent the model from learning observatory-specific artefacts.

---

## Models & Results

| # | Model | Accuracy | F1 (macro) | Notes |
|---|-------|----------|------------|-------|
| 1 | Logistic Regression | ~95% | ~0.95 | Linear baseline — surprisingly competitive |
| 2 | Random Forest | ~98% | ~0.98 | Best balance of accuracy & interpretability |
| 3 | XGBoost | ~98% | ~0.98 | Top performer on gradient-boosted ensembles |
| 4 | SVM (RBF) | ~97% | ~0.97 | Strong with kernel trick |
| 5 | Neural Network (MLP) | ~97% | ~0.97 | Diminishing returns at this dataset scale |

> **Key Finding:** `redshift` is the single most important feature, followed by colour indices `u_g` and `g_r`. This aligns with astrophysical theory — spectroscopic redshift directly separates stars (z≈0) from galaxies (z≈0–0.5) from quasars (z > 0.1).

---

## Streamlit App

The prediction interface allows users to enter photometric measurements and receive real-time star/galaxy/quasar classification with confidence scores.

```bash
streamlit run app.py
```

Features:
- Input fields for all 7 engineered features
- Instant classification with class probabilities
- Clean, professional UI

---

## Future Work

- [ ] Photometric redshift estimation (remove spectroscopic dependency)
- [ ] Multi-epoch variability features for quasar detection
- [ ] 1D CNN on raw SDSS spectra
- [ ] Transfer learning to LSST photometric system
- [ ] REST API deployment with FastAPI + Docker
- [ ] Active learning for spectroscopic follow-up prioritisation

---

## Tech Stack

`Python` · `scikit-learn` · `XGBoost` · `pandas` · `NumPy` · `matplotlib` · `seaborn` · `Streamlit` · `joblib`

---

## License

MIT

---

*Built for portfolio demonstration of applied ML in scientific computing domains.*
