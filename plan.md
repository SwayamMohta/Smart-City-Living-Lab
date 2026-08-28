# Implementation Plan - AI-Powered Image Quality & Defect Detection System

Build a full-stack, deployable web application that accepts an image and automatically evaluates visual quality, detecting blur, underexposure, overexposure, noise, image corruption, and visual defects using a hybrid Computer Vision + Machine Learning pipeline.

---

## Technical Architecture Overview

```
+-----------------------------------------------------------------------+
|                              FRONTEND                                 |
|  React (Vite) + Tailwind / Custom Vanilla CSS + Lucide Icons + Recharts|
|  - Drag-and-drop Image Upload & Drag-and-drop Batch Upload           |
|  - Real-time Visual Quality Score Gauge (0-100) & Status Badge        |
|  - Issue List (Severity, Type, Calibrated Confidence)                 |
|  - Explainability Dashboard (CV Metric Breakdown + Quality Heatmaps)  |
|  - Analysis History Drawer & Detail Inspection                        |
+-----------------------------------+-----------------------------------+
                                    | REST API (JSON / Multipart)
+-----------------------------------v-----------------------------------+
|                              BACKEND                                  |
|  FastAPI (Python 3.11) + SQLAlchemy + SQLite + Pydantic               |
|  - POST /api/v1/analyze          (Single image analysis)              |
|  - POST /api/v1/analyze/batch    (Batch image analysis - Bonus)       |
|  - GET  /api/v1/analyses         (Retrieve past history)              |
|  - GET  /api/v1/analyses/{id}     (Retrieve single result)             |
|  - GET  /api/v1/health            (Service health & model status)      |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                     AI & CV ENGINE (Python Engine)                    |
|  1. CV Feature Extractor (OpenCV / NumPy / SciPy)                     |
|     - Sharpness (Laplacian variance, Tenengrad gradient)              |
|     - Exposure (Luminance mean/std, dark/bright clipping ratios)       |
|     - Noise (Wavelet/MAD noise variance estimation)                   |
|     - Contrast & Saturation (Michelson contrast, HSV saturation std)   |
|     - Corruption/Defect (FFT high-freq anomaly, structural variance)  |
|  2. ML Classification & Calibration Model (Scikit-Learn / Joblib)     |
|     - Random Forest / Calibrated Classifier CV for quality labels     |
|     - Issue Detection Heads (Blur, Under/Over exposure, Noise, etc.)  |
|  3. Explainability & Spatial Heatmaps                                 |
|     - Spatial Local Quality Grid & Degradation Overlay Maps           |
+-----------------------------------------------------------------------+
```

---

## User Review Required

> [!IMPORTANT]
> **No External APIs**: As specified in the document, all AI/CV inference is executed 100% locally on the backend using Python (OpenCV + Scikit-Learn/PyTorch). No OpenAI/Vision API keys are used.

> [!NOTE]
> **Approach Selected**: A **Hybrid Approach** combining domain-specific Computer Vision feature extraction (sharpness, exposure histogram, noise variance, contrast, structural anomalies) with a calibrated Machine Learning ensemble (Random Forest / CalibratedClassifierCV) and spatial quality heatmaps. This guarantees 100% explainability, high speed, lightweight memory footprint, and high accuracy.

---

## Proposed Changes

We will create a multi-module repository structure inside `c:\Users\mohta\Desktop\iith`:

```
iith/
├── plan.md                              # Implementation plan in project root
├── README.md                            # Comprehensive setup, API docs, training & evaluation guide
├── docker-compose.yml                   # One-click Docker setup for Frontend + Backend
├── Dockerfile.backend                   # Docker build file for FastAPI backend & ML dependencies
├── Dockerfile.frontend                  # Docker build file for Vite React frontend
├── Makefile                             # Conveniences for setup, dataset generation, training, running
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI app entry point, CORS, routers
│   │   ├── config.py                    # Environment variables & paths
│   │   ├── db/
│   │   │   ├── database.py              # SQLite SQLAlchemy setup
│   │   │   └── models.py                # Analysis DB Schema
│   │   ├── schemas/
│   │   │   └── analysis.py              # Pydantic request/response validation
│   │   ├── cv/
│   │   │   ├── feature_extractor.py     # Domain-specific image quality metric calculation
│   │   │   ├── classifier.py            # ML model inference & confidence calibration
│   │   │   ├── heatmaps.py              # Spatial quality map generator (Explainability)
│   │   │   └── pipeline.py              # Complete end-to-end analysis engine
│   │   └── api/
│   │       ├── routes.py                # /analyze, /analyses, /health endpoints
│   │       └── batch.py                 # /analyze/batch endpoint
│   ├── models/                          # Trained model artifacts (.joblib, metadata.json)
│   ├── tests/                           # Backend unit & API tests (pytest)
│   └── requirements.txt                 # Backend Python dependencies
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.jsx        # Drag-and-drop single & batch uploader
│   │   │   ├── QualityGauge.jsx         # Animated radial score & status badge
│   │   │   ├── IssueList.jsx            # Detected issues with severity & confidence badges
│   │   │   ├── MetricsDashboard.jsx     # Feature breakdown (Sharpness, Exposure, Noise, Contrast)
│   │   │   ├── HeatmapViewer.jsx        # Interactive degradation heatmap toggle overlay
│   │   │   ├── AnalysisHistory.jsx      # Historical analyses table & filter
│   │   │   └── BatchResultsView.jsx     # Multi-image summary view
│   │   ├── App.jsx                      # Main UI layout with header, navigation, and tabs
│   │   ├── index.css                    # Styling (modern dark mode, glassmorphism, responsive)
│   │   └── api.js                       # Axios/Fetch API wrapper
│   ├── package.json
│   └── vite.config.js
└── scripts/
    ├── generate_dataset.py              # Synthetic degradation generator (clean -> synthetic issues)
    ├── train_model.py                   # Model training, calibration, and validation
    └── evaluate.py                      # Full evaluation suite (Confusion matrix, ROC-AUC, metrics)
```

---

### Component 1: Data Generation, ML Model & CV Engine (`scripts/` & `backend/app/cv/`)

#### [NEW] [`feature_extractor.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/cv/feature_extractor.py)
Extracts 16 numerical CV features from input image `numpy.ndarray`:
- **Sharpness**: Variance of Laplacian $\text{Var}(\nabla^2 I)$, Tenengrad gradient magnitude (Sobel).
- **Exposure / Brightness**: Mean luminance $\mu_L$, standard deviation $\sigma_L$, undershoot ratio ($L < 15$), overshoot ratio ($L > 240$), histogram entropy.
- **Noise Estimation**: Median Absolute Deviation (MAD) of high-frequency wavelet/Laplacian coefficients.
- **Contrast & Saturation**: Michelson contrast, RMS contrast, HSV channel saturation mean and variance.
- **Structural Integrity & Corruption**: Frequency-domain high-frequency energy ratio (via FFT), blockiness/JPEG compression artifacts metric, edge continuity index.

#### [NEW] [`generate_dataset.py`](file:///c:/Users/mohta/Desktop/iith/scripts/generate_dataset.py)
- Synthesizes 1,200+ controlled image quality samples with known ground-truth labels and severity ratings:
  - `clean` / `ACCEPTABLE`
  - `blur` (Gaussian blur $\sigma \in [2, 10]$, Motion blur)
  - `underexposure` (Gamma compression, scale factor $0.1 - 0.4$)
  - `overexposure` (Scale factor $1.6 - 3.0$, highlight clipping)
  - `noise` (Additive Gaussian noise $\sigma \in [15, 60]$, Salt & Pepper noise)
  - `corruption` (High JPEG compression, salt-pepper striping, random cutouts)
  - `defect` (Localized blotches, scratch lines, structural anomalies)
- Generates 80/20 train/test split stored in `data/dataset.csv` and `data/images/`.

#### [NEW] [`train_model.py`](file:///c:/Users/mohta/Desktop/iith/scripts/train_model.py) & [`evaluate.py`](file:///c:/Users/mohta/Desktop/iith/scripts/evaluate.py)
- Trains Random Forest Classifier + CalibratedClassifierCV on extracted feature vectors.
- Trains sub-classifiers for specific issue types with severity thresholds (LOW, MEDIUM, HIGH).
- Outputs model weights to `backend/models/quality_model.joblib`.
- Evaluates model on unseen test set: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and generates `evaluation_results.json` and confusion matrix visualization.

#### [NEW] [`heatmaps.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/cv/heatmaps.py)
- Divides image into $N \times M$ grid tiles.
- Computes local sharpness, local exposure variance, and local noise score per tile.
- Blurs and color-maps spatial quality map to generate an overlay image heatmap (Red = Degraded/Defective, Green = Clean).

---

### Component 2: Backend REST API & DB Persistence (`backend/`)

#### [NEW] [`models.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/db/models.py) & [`database.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/db/database.py)
SQLite schema via SQLAlchemy:
- `id` (UUID string)
- `filename` (Original file name)
- `storage_path` (Path to saved image)
- `heatmap_path` (Path to generated heatmap image)
- `quality_score` (Integer 0-100)
- `quality_label` (`ACCEPTABLE`, `DEGRADED`, `DEFECTIVE`)
- `issues_json` (JSON list of issues `[{type, severity, confidence}]`)
- `metrics_json` (JSON object of extracted CV stats)
- `created_at` (Timestamp)

#### [NEW] [`routes.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/api/routes.py) & [`batch.py`](file:///c:/Users/mohta/Desktop/iith/backend/app/api/batch.py)
FastAPI routes:
- `POST /api/v1/analyze`: Upload file, validate mime type/dimensions, execute CV pipeline, save to SQLite, return JSON response matching spec:
  ```json
  {
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "quality_score": 82,
    "quality_label": "ACCEPTABLE",
    "issues": [
      {"type": "noise", "severity": "low", "confidence": 0.71}
    ],
    "metrics": {
      "sharpness_score": 142.5,
      "mean_brightness": 128.4,
      "noise_level": 4.2,
      "contrast_score": 64.1
    },
    "heatmap_url": "/api/v1/images/heatmap_550e8400.png",
    "created_at": "2026-08-28T15:47:00Z"
  }
  ```
- `POST /api/v1/analyze/batch`: Multi-file upload processing with aggregate summary stats.
- `GET /api/v1/analyses`: Retrieve paginated/filtered list of past analyses.
- `GET /api/v1/analyses/{id}`: Detailed inspection by ID.
- `GET /api/v1/health`: System health check (Model status, DB connectivity, uptime).

---

### Component 3: Frontend Web Interface (`frontend/`)

#### [NEW] Frontend UI Components
- **Dashboard Layout**: Sleek header with logo, system status badge, and mode tabs ("Single Upload", "Batch Upload", "History & Analytics").
- **Drag & Drop Upload Zone**: Validates image types, drag states, image preview before analysis.
- **Quality Score Gauge**: Animated score ring (0-100) color-coded:
  - Green (80-100) -> ACCEPTABLE
  - Yellow/Orange (50-79) -> DEGRADED
  - Red (0-49) -> DEFECTIVE
- **Detected Issues Cards**: Clear pill tags for issue type (`blur`, `underexposure`, `overexposure`, `noise`, `corruption`, `defect`), severity badge (`low`, `medium`, `high`), and confidence percentage bar.
- **Explainability & Metrics Panel**: Interactive breakdown of raw CV metrics with target threshold indicators (e.g. Laplacian variance vs threshold).
- **Quality Heatmap Overlay**: Toggle button to view spatial quality map directly over the uploaded image.
- **Analysis History Table**: Sortable table with search, quality filter, thumbnail preview, and detail modal.

---

### Component 4: Dockerization & Deployment (`docker-compose.yml`, `Dockerfile.*`)

#### [NEW] [`docker-compose.yml`](file:///c:/Users/mohta/Desktop/iith/docker-compose.yml)
- **Backend Service**: FastAPI server running on port 8000, mounting storage volume for SQLite DB and images.
- **Frontend Service**: NGINX / Vite static host serving React SPA on port 3000 with reverse proxy for `/api/v1/`.

---

## Detailed Execution Steps

### Phase 1: Synthetic Dataset & Model Training Pipeline
1. Build `scripts/generate_dataset.py` to create benchmark clean & synthetically degraded images.
2. Build `backend/app/cv/feature_extractor.py` to extract domain-specific features.
3. Build `scripts/train_model.py` & `scripts/evaluate.py` to train & evaluate the machine learning classifier. Produce evaluation metrics (Accuracy, F1, Confusion Matrix, ROC-AUC).

### Phase 2: FastAPI Backend Engine & Database Persistence
1. Initialize FastAPI application structure with SQLAlchemy SQLite setup.
2. Implement file upload validation, CV model inference integration, and DB persistence.
3. Add `/api/v1/analyze`, `/api/v1/analyze/batch`, `/api/v1/analyses`, `/api/v1/analyses/{id}`, and `/api/v1/health`.
4. Write pytest test suite for API endpoints and edge cases (corrupt files, invalid formats, non-image files).

### Phase 3: React Frontend Application
1. Initialize Vite React app.
2. Implement custom styling system with dark mode theme, responsive containers, glassmorphism, and smooth animations.
3. Implement `ImageUploader`, `QualityGauge`, `IssueList`, `MetricsDashboard`, `HeatmapViewer`, `BatchResultsView`, and `AnalysisHistory`.
4. Connect frontend to FastAPI endpoints with error boundary handling and loading spinners.

### Phase 4: Docker Containerization, Documentation & Final Polish
1. Create `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `Makefile`.
2. Generate test evaluation report (`EVALUATION.md`) and sample images in `sample_images/`.
3. Create root [`README.md`](file:///c:/Users/mohta/Desktop/iith/README.md) with comprehensive instructions:
   - System Overview & Architecture
   - Feature Engineering & CV Reasoning
   - Model Training & Evaluation Metrics
   - Quick Start (Docker Compose & Manual setup)
   - API Specification & Usage Examples

---

## Verification Plan

### Automated Tests
- **Backend Unit & Integration Tests**:
  `pytest backend/tests/` (verifying CV metrics calculation, model inference, SQLite CRUD operations, invalid file rejection, API status codes).
- **Model Evaluation Script**:
  `python scripts/evaluate.py` (verifying performance metrics >85% F1 score across quality classes).

### Manual Verification
- Test image upload with:
  1. High quality clean image -> Expect `ACCEPTABLE`, score ~85-98.
  2. Blurry image -> Expect `DEGRADED`/`DEFECTIVE`, issue: `blur`.
  3. Dark/underexposed image -> Expect issue: `underexposure`.
  4. Bright/overexposed image -> Expect issue: `overexposure`.
  5. Noisy image -> Expect issue: `noise`.
  6. Corrupted file (.txt renamed to .jpg) -> Expect clean HTTP 400 validation error message.
- Verify batch processing, history retrieval, and Docker Compose deployment.

---

## Phase 5: Fix Image Misclassification & False Corruption Errors

### 1. Misclassification Analysis & Root Causes
- **Image Type**: Clear portrait photo of a woman holding a camera outdoors (sharp subject, soft background bokeh).
- **Issue**: System assigned score `26` (`DEFECTIVE`) and flagged `Corruption HIGH (85% Conf)`, marking background as defective red on heatmap overlay.
- **Root Causes Cross-Checked**:
  1. `high_freq_ratio < 0.005` in `classifier.py` triggering `corruption` on smooth background images.
  2. Missing sharpness guardrail (`laplacian_var > 300`) in corruption heuristics.
  3. Rigid spatial heatmap `lap_var < 150` penalty in `heatmaps.py` evaluating out-of-focus background tiles as defective.

### 2. Implementation & Fix Strategy
1. **[MODIFY] `backend/app/cv/classifier.py`**: Refine corruption heuristic to require actual blockiness (`blockiness > 25.0`) OR structural anomaly with low sharpness (`laplacian_var < 150.0`). Suppress false corruption/blur flags when `sharpness_laplacian > 300.0`.
2. **[MODIFY] `backend/app/cv/heatmaps.py`**: Make heatmap tile degradation adaptive relative to image peak sharpness so background bokeh isn't marked defective red.
3. **[NEW] `backend/tests/test_bokeh_portrait.py`**: Add automated test verifying portrait photos with bokeh achieve `ACCEPTABLE` status (score >= 80) and zero false corruption flags.

