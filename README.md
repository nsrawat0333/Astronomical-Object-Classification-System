<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-3.2-006400" />
  <img src="https://img.shields.io/badge/Streamlit-1.54-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Accuracy-99.2%25-brightgreen" />
</p>

# 🔭 Stellar Classification — Stars, Galaxies & Quasars

> **An end-to-end Machine Learning pipeline that classifies celestial objects from the Sloan Digital Sky Survey (SDSS DR14) with 99.2% accuracy.**

Modern astronomical surveys like SDSS observe millions of objects per night. This project automates the classification of **Stars**, **Galaxies**, and **Quasars (QSOs)** using photometric and spectroscopic data — replacing what once required manual analysis by astronomers.

---

## 📊 Results at a Glance

| Model | Accuracy | F1 (macro) |
|-------|----------|------------|
| **XGBoost** | **99.17%** | **0.987** |
| Random Forest | 99.17% | 0.985 |
| Neural Network (MLP) | 98.63% | 0.984 |
| SVM (RBF) | 98.17% | 0.980 |
| Logistic Regression | 96.87% | 0.968 |

<p align="center">
  <i>XGBoost achieves the best F1-score. Redshift is the single most important feature.</i>
</p>

---

## 🧠 What This Project Does

```
Raw SDSS Data ➜ Feature Engineering ➜ 5 Model Training ➜ Evaluation ➜ Prediction API
     │                   │                    │                │              │
  10,000 obs      Colour indices       LR, RF, XGB,     Confusion      Streamlit
  18 features     (u-g, g-r,           SVM, MLP         Matrices,       Web UI
                   r-i, i-z)                            Error Analysis
```

1. **Ingests** 10,000 SDSS spectroscopic observations (18 raw features)
2. **Engineers** astrophysically meaningful colour indices (u−g, g−r, r−i, i−z)
3. **Trains & compares** 5 ML architectures with stratified splits
4. **Evaluates** with accuracy, precision, recall, F1, confusion matrices & error analysis
5. **Serves** real-time predictions via a Streamlit web interface

---

## 📈 Key Visualizations

The [main notebook](psgq-0922.ipynb) contains 11 professional visualizations:

| Visualization | Insight |
|--------------|---------|
| Class Distribution | GALAXY 50%, STAR 41.5%, QSO 8.5% — moderate imbalance |
| Correlation Heatmap | Raw magnitudes (u,g,r,i,z) are 88-98% correlated → need colour indices |
| Redshift Box Plot | Stars ≈ 0, Galaxies ≈ 0.08, Quasars ≈ 1.2 — strongest separator |
| Colour-Colour Diagrams | u−g vs g−r clearly separates QSOs from stars/galaxies |
| PCA Projection | 2 components capture 69.9% variance; 3 clusters visible |
| Feature Importance | Redshift (48%), r−i (18%), i−z (13%) dominate |
| MLP Loss Curve | Converges in ~40 iterations with early stopping |
| Model Comparison Chart | Grouped bar chart of all 4 metrics across 5 models |
| Confusion Matrices | Side-by-side for all 5 models |
| PCA Prediction Map | Correct (green) vs misclassified (red) in PCA space |
| Error Analysis | Most errors at Galaxy↔QSO boundary (low redshift overlap) |

---

## 🗂️ Project Structure

```
star-and-galaxy/
│
├── psgq-0922.ipynb              # 📓 Main analysis notebook (63 cells)
├── README.md                    # 📝 This file
├── .gitignore
│
└── project/
    ├── app.py                   # 🌐 Streamlit prediction interface
    ├── requirements.txt         # 📦 Dependencies
    ├── README.md                # 📝 Detailed project README
    │
    ├── src/
    │   ├── __init__.py
    │   ├── data_loader.py       # Data ingestion & validation
    │   ├── preprocess.py        # Encoding, scaling, splitting
    │   ├── features.py          # Colour index engineering
    │   ├── model.py             # 5-model registry & hyperparameters
    │   ├── train.py             # Full training pipeline
    │   ├── evaluate.py          # Metrics & comparison tables
    │   └── predict.py           # Inference module + CLI
    │
    ├── artefacts/               # Saved models (git-ignored)
    └── data/                    # Dataset CSV (git-ignored)
```

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/nsrawat0333/star-and-galaxy.git
cd star-and-galaxy

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r project/requirements.txt

# 4. Download dataset
#    → https://www.kaggle.com/datasets/lucidlenn/sloan-digital-sky-survey
#    Place CSV in project/data/

# 5. Train all models
cd project
python -m src.train

# 6. Launch prediction UI
streamlit run app.py

# 7. (Optional) CLI prediction
python -m src.predict 183.5 0.07 0.634 0.92 0.30 0.16 0.10
```

---

## 🔬 Dataset

**Sloan Digital Sky Survey — Data Release 14 (SDSS DR14)**

| Property | Value |
|----------|-------|
| Observations | 10,000 |
| Raw Features | 17 + 1 target |
| Classes | GALAXY (50%) · STAR (41.5%) · QSO (8.5%) |
| Source | [Kaggle](https://www.kaggle.com/datasets/lucidlenn/sloan-digital-sky-survey) |

### Feature Engineering

Raw SDSS magnitudes (u, g, r, i, z) are **highly correlated** (ρ > 0.88). We transform them into **colour indices** — the standard approach in observational astronomy:

| Feature | Formula | Astrophysical Meaning |
|---------|---------|----------------------|
| `u_g` | u − g | Ultraviolet excess (strong in quasars) |
| `g_r` | g − r | Blue-red spectral slope |
| `r_i` | r − i | Red to near-infrared gradient |
| `i_z` | i − z | Near-infrared spectral slope |

Final model input: `ra`, `dec`, `redshift`, `u_g`, `g_r`, `r_i`, `i_z` (7 features)

---

## 🏗️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| ML | scikit-learn, XGBoost |
| Data | pandas, NumPy |
| Visualization | matplotlib, seaborn |
| Web App | Streamlit |
| Persistence | joblib |

---

## 🎯 Key Findings

- **Redshift** is the single most important feature (48% Gini importance), which aligns with astrophysics — stars have z ≈ 0, galaxies z ≈ 0.08, quasars z > 0.5
- **Colour indices** reduce multicollinearity from 5 raw magnitudes to 4 independent features
- **Ensemble methods** (XGBoost, Random Forest) outperform linear models and neural networks at this data scale
- **Misclassifications** occur primarily at the Galaxy↔QSO boundary where low-redshift quasars overlap with high-redshift galaxies
- Even **Logistic Regression** achieves 96.87% — the feature engineering makes the problem nearly linearly separable

---

## 🔮 Future Work

- [ ] Photometric redshift estimation (remove spectroscopic dependency)
- [ ] 1D CNN on raw SDSS spectra
- [ ] Transfer learning to LSST photometric system
- [ ] REST API with FastAPI + Docker deployment
- [ ] Active learning for spectroscopic follow-up prioritisation

---

## 📄 License

MIT

---

<p align="center">
  <b>Built by <a href="https://github.com/nsrawat0333">nsrawat0333</a></b><br>
  <i>Applied ML in Scientific Computing · Portfolio Project</i>
</p>
