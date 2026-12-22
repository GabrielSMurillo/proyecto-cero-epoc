# PROJECT ZERO: Respiratory Sound Classifier for COPD

[![CI](https://github.com/GabrielSMurillo/proyecto-cero-epoc/actions/workflows/ci.yml/badge.svg)](https://github.com/GabrielSMurillo/proyecto-cero-epoc/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-green.svg)
![Docker](https://img.shields.io/badge/Docker-Containerized-blueviolet.svg)

An end-to-end machine learning system and containerized REST microservice for classifying respiratory conditions from lung audio recordings, designed to support early detection of biomarkers associated with COPD exacerbations.

---

## 1. Problem & Mission

Chronic Obstructive Pulmonary Disease (COPD) is one of the leading causes of global morbidity and mortality. Acute exacerbations often require hospitalization and are frequently preceded by subtle acoustic changes such as wheezes and crackles.

> **Mission:** Build an automated audio analysis pipeline that processes respiratory recordings and serves predictions through a production-ready API.

---

## 2. Solution Architecture

The classifier is served via a containerized **FastAPI** and **PyTorch** microservice:

**Client** → `audio.wav` → `FastAPI (/predict)` → `Mel-Spectrogram Preprocessing (librosa)` → `2D-CNN EfficientNet-B0` → `JSON Prediction`

---

## 3. Model Comparison & Results

Three modeling approaches were trained and evaluated on the respiratory sound dataset:

- **Random Forest** using MFCC features (tabular baseline)
- **1D-CNN** directly on raw audio waveforms
- **2D-CNN (Transfer Learning — EfficientNet-B0)** on Mel-spectrogram representations (winning model)

### Comparison Table

| Model | Weighted F1-Score | Accuracy | Recall (Healthy) | Recall (Pneumonia) |
| --- | --- | --- | --- | --- |
| Random Forest (Baseline) | 0.89 | 0.91 | 0.36 | 0.44 |
| 1D-CNN (Regularized) | 0.84 | 0.86 | 0.41 | 0.14 |
| **2D-CNN (Transfer Learning)** | **0.91** | **0.91** | **0.66** | **0.66** |

### Winning Model Visualizations

#### Confusion Matrix (2D-CNN)
![Winning Model Confusion Matrix](assets/cnn_confusion_matrix.png)

#### ROC-AUC Curves (2D-CNN)
![Winning Model ROC-AUC Curves](assets/roc_auc_curve.png)

---

## 4. Deploy with Docker

### Requirements

- Python 3.9+
- Docker
- Git

### Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/GabrielSMurillo/proyecto-cero-epoc.git
cd proyecto-cero-epoc

# 2. Build the Docker image
docker build -t respiratory-classifier .

# 3. Run the container
docker run -p 8000:8000 respiratory-classifier
```

### API Usage

- Interactive Swagger UI: `http://localhost:8000/docs`
- Prediction request:

```bash
curl -X POST -F "audio_file=@path/to/file.wav" http://localhost:8000/predict
```

---

## 5. Repository Structure

```text
proyecto-cero-epoc/
├── assets/                  # Confusion matrix & ROC-AUC figures
├── models/                  # Trained checkpoints (.pth) and label encoder (.joblib)
├── notebooks/               # Jupyter notebooks (EDA, baseline, 1D-CNN, 2D-CNN, comparison)
├── report/                  # Project report (proyect_zero_copd.pdf)
├── src/                     # Data loading, feature extraction, training, inference modules
├── api.py                   # FastAPI application entrypoint
├── test_api.py              # API smoke-test client script
├── Dockerfile               # Multi-stage container build
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Local Development & Reproducibility

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run API locally
uvicorn api:app --reload
```

See `notebooks/` (`01_EDA_and_Feature_Engineering.ipynb` through `05_Model_Comparison_and_Conclusion.ipynb`) for the complete experimentation workflow.

---

## Contact

**Gabriel Santiago Murillo Barragán** · AI & Data Engineer  
- Portfolio: [portfolio-gabriel-murillo.vercel.app](https://portfolio-gabriel-murillo.vercel.app)
- LinkedIn: [linkedin.com/in/gabriel-santiago-murillo01](https://www.linkedin.com/in/gabriel-santiago-murillo01/)
- GitHub: [github.com/GabrielSMurillo](https://github.com/GabrielSMurillo)
- Email: [santiagomurillob@gmail.com](mailto:santiagomurillob@gmail.com)
