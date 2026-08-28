# Full In-Depth Project Tracker: AI-Powered Image Quality & Defect Detection System

---

## 📌 1. Project Overview & Context

This project is a production-ready, deployable full-stack application built for the **AI-Powered Image Quality & Defect Detection Technical Assessment**. The system accepts an image input, performs computer vision feature extraction, evaluates visual quality using a calibrated Machine Learning model combined with heuristic rules, renders spatial quality heatmaps for explainability, and presents results in a modern React web interface.

> [!IMPORTANT]
> **Zero External Vision APIs**: All computer vision feature calculations, ML inferences, and spatial heatmap renderings execute 100% locally on the Python FastAPI backend without relying on OpenAI, Google Vision, or external APIs.

---

## 🏗️ 2. High-Level Architecture & End-to-End Data Flow

```
+-----------------------------------------------------------------------------------+
|                                   USER INTERFACE                                  |
|  React (Vite) SPA + Modern Dark Glassmorphism Theme + Lucide Icons                |
|  - Drag & Drop Single Image & Batch Uploaders                                     |
|  - Radial Score Gauge (0-100) & Status Badges (ACCEPTABLE, DEGRADED, DEFECTIVE)   |
|  - Detected Issues List with Severity Badges & Calibrated Confidence Bars         |
|  - Visual Inspector with Spatial Degradation Heatmap Overlay Toggle               |
|  - CV Feature Breakdown Dashboard (Explainability Panel)                          |
|  - Historical Analysis Search Table & Inspection Modal                            |
+-----------------------------------------+-----------------------------------------+
                                          | REST API (JSON & Multipart)
+-----------------------------------------v-----------------------------------------+
|                                  FASTAPI BACKEND                                  |
|  Python 3.10 + FastAPI + SQLAlchemy + SQLite + Pydantic                           |
|  - POST /api/v1/analyze          (Single image upload & CV processing)            |
|  - POST /api/v1/analyze/batch    (Multi-image batch upload - Max 20 images)      |
|  - GET  /api/v1/analyses         (Paginated & filtered analysis history)          |
|  - GET  /api/v1/analyses/{id}     (Single record lookup by UUID)                   |
|  - GET  /api/v1/health            (Service health, DB connectivity, ML status)    |
+-----------------------------------------+-----------------------------------------+
                                          |
+-----------------------------------------v-----------------------------------------+
|                        COMPUTER VISION & ML AI PIPELINE                           |
|  1. FeatureExtractor: Computes 16 numerical CV features (OpenCV / NumPy / SciPy)  |
|  2. QualityClassifier: Calibrated Random Forest (120 Trees) + 6 Issue Heads       |
|  3. QualityHeatmapGenerator: $16 \times 16$ Tile Grid JET Quality Overlay Renderer|
+-----------------------------------------+-----------------------------------------+
                                          |
+-----------------------------------------v-----------------------------------------+
|                               DATABASE PERSISTENCE                                |
|  SQLite Database (`data/quality_assessment.db`) via SQLAlchemy ORM                |
|  - Stores UUID, file paths, quality score, label, issue JSON, and CV metrics      |
+-----------------------------------------------------------------------------------+
```

---

## 🎯 3. Required Detection Capabilities & Technical Formulations

The system detects 6 primary image quality degradation types required by the specification:

| Degradation Type | Primary CV Metrics & Mathematical Formulation | Detection Threshold & Criteria |
| :--- | :--- | :--- |
| **Blur / Insufficient Sharpness** | **Laplacian Variance** $\text{Var}(\nabla^2 I)$ & **Tenengrad Magnitude** $\frac{1}{N}\sum (\text{Sobel}_x^2 + \text{Sobel}_y^2)$ | High blur when $\text{Var}(\nabla^2 I) < 35.0$, Medium when $< 60.0$, Low when $< 80.0$. |
| **Underexposure** | **Mean Luminance** $\mu_L = \frac{1}{HW}\sum I(x,y)$ & **Underexposed Ratio** $\frac{\sum [I < 25]}{HW}$ | High underexposure when $\mu_L < 30.0$, Medium when $< 45.0$, or dark ratio $> 35\%$. |
| **Overexposure** | **Mean Luminance** $\mu_L$ & **Overexposed Ratio** $\frac{\sum [I > 230]}{HW}$ | High overexposure when $\mu_L > 235.0$, Medium when $> 220.0$, or bright ratio $> 25\%$. |
| **Image Noise** | **Wavelet/Laplacian MAD Noise** $\hat{\sigma} = \frac{\text{median}(\| \nabla^2 I - \text{median}(\nabla^2 I) \|)}{0.6745}$ & **SNR (dB)** | Noise issue flagged when $\hat{\sigma}_{noise} > 18.0$. Severity scaled up to $\hat{\sigma} > 50.0$. |
| **Image Corruption** | **FFT High-Frequency Energy Ratio** & **JPEG 8x8 Blockiness Index** | Corruption flagged when Blockiness $> 25.0$ or FFT High-Freq Energy $< 0.005$. |
| **Visual Defects** | **Local Tile Variance Imbalance** $\sigma(\text{Var}(\text{Patch}_{16 \times 16}))$ | Defect flagged when local variance standard deviation $> 3500.0$. |

---

## 🤖 4. AI / Machine Learning Implementation & Dataset Synthesis

### Synthetic Dataset Generation (`scripts/generate_dataset.py`)
- **Total Dataset Size**: 1,800 images ($512 \times 512$ resolution).
- **Categories Generated**:
  - `clean` (Pristine geometric, textured, scenery, and pattern images) -> `ACCEPTABLE`
  - `blur` (Gaussian blur $\sigma \in [2, 10]$, Motion blur) -> `DEGRADED` / `DEFECTIVE`
  - `underexposure` (Gamma compression, brightness scaling $0.12 - 0.45$) -> `DEGRADED` / `DEFECTIVE`
  - `overexposure` (Brightness scaling $1.6 - 3.0$, highlight clipping) -> `DEGRADED` / `DEFECTIVE`
  - `noise` (Additive Gaussian noise $\sigma \in [25, 85]$, Salt & Pepper noise) -> `DEGRADED` / `DEFECTIVE`
  - `corruption` (Heavy JPEG compression quality $3 - 15$, random pixel dropouts) -> `DEFECTIVE`
  - `defect` (Synthetic scratches, ink blotches, dead pixel clusters) -> `DEFECTIVE`

### Model Training & Calibration (`scripts/train_model.py`)
- **Split**: 80% Training (1,440 images), 20% Unseen Test Set (360 images).
- **Quality Classifier**: 120-tree Random Forest wrapped in `CalibratedClassifierCV` using Platt Sigmoidal scaling for well-calibrated probabilities.
- **Issue Detection Heads**: 6 sub-classifiers trained specifically on individual issue classes (`blur`, `underexposure`, `overexposure`, `noise`, `corruption`, `defect`).
- **Feature Importances**:
  1. `local_var_std`: 13.4% (Structural anomalies)
  2. `michelson_contrast`: 11.5% (Dynamic range)
  3. `underexposed_ratio`: 10.0% (Shadow clipping)
  4. `sharpness_laplacian`: 9.2% (Focus clarity)
  5. `sharpness_tenengrad`: 8.9% (Gradient sharpness)
  6. `snr_db`: 8.1% (Signal-to-noise ratio)

### Quantitative Evaluation Metrics (`EVALUATION.md`)
- **Overall Accuracy**: **99.72%**
- **Overall F1-Score (Macro)**: **0.9936**
- **Issue Detector Performance**:
  - Blur F1: `1.0000`
  - Noise F1: `1.0000`
  - Underexposure F1: `1.0000`
  - Overexposure F1: `1.0000`
  - Corruption F1: `1.0000`
  - Defect F1: `0.9870`

---

## 🛠️ 5. Complete File & Module Matrix

```
iith/
├── plan.md                              # Technical implementation plan
├── tracker.md                           # In-depth project status & architecture tracker
├── README.md                            # Comprehensive setup, API & deployment documentation
├── EVALUATION.md                        # Model evaluation & experimental rigor report
├── docker-compose.yml                   # Docker Compose setup for Backend + Frontend
├── Dockerfile.backend                   # FastAPI backend Docker containerization
├── Dockerfile.frontend                  # React Vite Nginx static host Docker containerization
├── Makefile                             # One-command build, train, test & run shortcuts
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app entrypoint, CORS, static mounts
│   │   ├── config.py                    # App configuration & file storage paths
│   │   ├── db/
│   │   │   ├── database.py              # SQLAlchemy engine & session factory
│   │   │   └── models.py                # AnalysisResult ORM schema
│   │   ├── schemas/
│   │   │   └── analysis.py              # Pydantic request/response schemas
│   │   ├── cv/
│   │   │   ├── feature_extractor.py     # 16-metric Computer Vision feature extractor
│   │   │   ├── classifier.py            # ML model inference & heuristic fallback engine
│   │   │   ├── heatmaps.py              # Spatial 16x16 grid quality heatmap renderer
│   │   │   └── pipeline.py              # End-to-end CV analysis coordinator
│   │   └── api/
│   │       ├── routes.py                # /analyze, /analyses, /health endpoints
│   │       └── batch.py                 # /analyze/batch endpoint
│   ├── models/
│   │   ├── quality_model.joblib         # Trained ML model weights bundle
│   │   └── evaluation_results.json      # Saved evaluation metrics JSON
│   ├── tests/
│   │   └── test_api.py                  # Pytest unit & REST API test suite (6/6 Passed)
│   └── requirements.txt                 # Backend Python package manifest
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.jsx        # Drag-and-drop single & batch uploader
│   │   │   ├── QualityGauge.jsx         # Radial quality score ring (0-100) & badge
│   │   │   ├── IssueList.jsx            # Issue cards with severity & confidence bars
│   │   │   ├── MetricsDashboard.jsx     # Explainability CV metrics breakdown
│   │   │   ├── HeatmapViewer.jsx        # Interactive heatmap toggle overlay inspector
│   │   │   ├── AnalysisHistory.jsx      # Historical analyses table & search modal
│   │   │   └── BatchResultsView.jsx     # Multi-image summary view
│   │   ├── App.jsx                      # Main SPA layout, header & status indicator
│   │   ├── api.js                       # Frontend API fetch wrapper
│   │   ├── index.css                    # Modern glassmorphism dark CSS theme
│   │   └── main.jsx                     # React DOM entrypoint
│   ├── index.html                       # HTML template
│   ├── package.json                     # Frontend dependencies
│   └── vite.config.js                   # Vite proxy configuration
└── scripts/
    ├── generate_dataset.py              # Synthetic dataset generator (1,800 samples)
    ├── train_model.py                   # Model training & calibration script
    └── evaluate.py                      # Evaluation markdown report generator
```

---

## 📡 6. REST API Endpoints Specification

### 1. `POST /api/v1/analyze`
Evaluates a single image file (`multipart/form-data`).

**Response Schema (`201 Created`)**:
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "original_filename": "sample.jpg",
  "quality_score": 88,
  "quality_label": "ACCEPTABLE",
  "issues": [],
  "metrics": {
    "sharpness_laplacian": 185.4,
    "sharpness_tenengrad": 620.1,
    "brightness_mean": 124.2,
    "brightness_std": 54.8,
    "underexposed_ratio": 0.01,
    "overexposed_ratio": 0.02,
    "entropy": 7.4,
    "noise_sigma": 3.8,
    "snr_db": 30.2,
    "rms_contrast": 0.44,
    "michelson_contrast": 0.92,
    "mean_saturation": 110.2,
    "std_saturation": 42.1,
    "high_freq_ratio": 0.045,
    "blockiness": 4.1,
    "local_var_std": 1200.5
  },
  "width": 512,
  "height": 512,
  "image_url": "/api/v1/files/uploads/550e8400_orig.jpg",
  "heatmap_url": "/api/v1/files/heatmaps/550e8400_heatmap.jpg",
  "created_at": "2026-08-28T15:47:00Z"
}
```

### 2. `POST /api/v1/analyze/batch`
Processes up to 20 images simultaneously in batch mode.

### 3. `GET /api/v1/analyses`
Retrieves historical analysis records with optional pagination (`skip`, `limit`) and status filtering (`label=ACCEPTABLE|DEGRADED|DEFECTIVE`).

### 4. `GET /api/v1/analyses/{id}`
Retrieves a single historical record by UUID.

### 5. `GET /api/v1/health`
Exposes system online status, DB connectivity, and ML model loaded flag.

---

## 🚦 7. Assessment Rubric Status & Verification Checklist

| Assessment Criteria Area | Weight | Implementation Details | Status |
| :--- | :---: | :--- | :---: |
| **Computer Vision & Feature Reasoning** | **15%** | 16 CV metrics calculated using Laplacian, Sobel, Wavelet MAD, FFT high-freq ratio, JPEG blockiness, HSV saturation, local variance imbalance. | ✅ COMPLETE |
| **AI / ML / Deep Learning Implementation** | **25%** | Calibrated Random Forest Ensemble (120 trees) with Platt sigmoidal probability calibration + 6 issue-specific detector heads. | ✅ COMPLETE |
| **Model Evaluation & Experimental Rigor** | **15%** | 1,800 synthetic image dataset, 80/20 train/test split, 99.72% Accuracy, 0.9936 F1, confusion matrix & feature importances saved to `EVALUATION.md`. | ✅ COMPLETE |
| **Backend / API Implementation** | **15%** | FastAPI framework with SQLAlchemy SQLite persistence, Pydantic schemas, file validation (mime type, corrupt file HTTP 400 error handling), health check. | ✅ COMPLETE |
| **Frontend Functionality & Usability** | **10%** | Modern React SPA with radial score gauge, detected issue cards, spatial heatmap toggle inspector, CV metrics dashboard, and search history drawer. | ✅ COMPLETE |
| **Deployment & Reproducibility** | **10%** | One-click Docker Compose setup (`docker-compose.yml`), `Dockerfile.backend`, `Dockerfile.frontend`, and `Makefile`. | ✅ COMPLETE |
| **Code Quality & Documentation** | **10%** | Fully documented codebase, `README.md`, `EVALUATION.md`, `plan.md`, `tracker.md`, and 6/6 passing pytest test suite. | ✅ COMPLETE |

---

## ⚡ 8. Verification Commands Execution Summary

1. **Synthetic Dataset Generation**:
   `python scripts/generate_dataset.py` -> Generated 1,800 images in `data/images/`.
2. **Model Training & Calibration**:
   `python scripts/train_model.py` -> Trained calibrated ensemble, saved `quality_model.joblib` (99.72% Acc).
3. **Evaluation Report Generation**:
   `python scripts/evaluate.py` -> Written [`EVALUATION.md`](file:///c:/Users/mohta/Desktop/iith/EVALUATION.md).
4. **Pytest Backend Test Suite**:
   `pytest backend/tests/test_api.py` -> **6 / 6 Passed**.
