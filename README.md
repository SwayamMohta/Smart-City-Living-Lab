# AI-Powered Image Quality & Defect Detection System

A full-stack, end-to-end computer vision and machine learning application that accepts an image and automatically evaluates visual quality, detecting blur, underexposure, overexposure, noise, image corruption, and visual defects.

![System License](https://img.shields.io/badge/Status-Production_Ready-success)
![Python Version](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![React](https://img.shields.io/badge/Frontend-React_18-61DAFB)
![Accuracy](https://img.shields.io/badge/Accuracy-99.72%25-brightgreen)

---

## 🌟 Key Features

1. **Required Detection Capabilities (Section 2)**:
   - **Blur / Insufficient Sharpness**: Detected via Laplacian Variance ($\text{Var}(\nabla^2 I)$) & Tenengrad Sobel magnitude.
   - **Underexposure & Overexposure**: Evaluated using luminance mean ($\mu_L$), histogram clipping ratios ($L < 25$, $L > 230$), and histogram entropy.
   - **Image Noise**: Quantified via Median Absolute Deviation (MAD) of high-frequency wavelet/Laplacian coefficients and SNR estimation in dB.
   - **Image Corruption**: Identified using Fast Fourier Transform (FFT) high-frequency ratio & JPEG 8x8 blockiness variance.
   - **Potential Visual Defects**: Detected via local tile variance imbalance ($16 \times 16$ grid anomaly scores).

2. **Computer Vision & ML Pipeline (Section 3 & 4)**:
   - **16 Domain-Specific Features**: Full mathematical feature extraction pipeline.
   - **Calibrated Ensemble Model**: 120-tree Random Forest combined with `CalibratedClassifierCV` for well-calibrated confidence probabilities.
   - **Rule-Based Heuristic Fallback**: Guarantees system reliability even before model weights are loaded.

3. **Explainability & Spatial Heatmaps (Section 10)**:
   - **Pixel-Level Degradation Overlay**: Computes $16 \times 16$ spatial tile quality maps rendered as JET color overlays (Red = Degraded/Defective region).
   - **Metric Breakdown**: Interactive breakdown showing exact CV metric values vs baseline thresholds.

4. **REST API & DB Persistence (Section 5 & 7)**:
   - **FastAPI Endpoints**: `/api/v1/analyze`, `/api/v1/analyze/batch`, `/api/v1/analyses`, `/api/v1/analyses/{id}`, `/api/v1/health`.
   - **SQLite Database**: Persists analysis records, metric JSONs, image paths, and heatmap URLs.

5. **Modern React Web Interface (Section 6)**:
   - Drag-and-drop single & batch image uploader.
   - Radial quality score gauge (0–100) with color-coded status badges (`ACCEPTABLE`, `DEGRADED`, `DEFECTIVE`).
   - Interactive heatmap overlay toggle switch.
   - Historical analyses table with search and filtering capabilities.

---

## 📐 System Architecture

```
+-----------------------------------------------------------------------+
|                              FRONTEND                                 |
|  React (Vite) + Lucide Icons + Custom Modern Dark CSS                 |
|  - Drag-and-Drop Single & Batch Image Uploader                       |
|  - Radial Score Gauge (0-100) & Status Badges                        |
|  - Issue List (Type, Severity, Calibrated Confidence Bar)             |
|  - Visual Inspector with Heatmap Overlay Toggle                      |
|  - Analysis History Drawer & Detail Inspection                        |
+-----------------------------------+-----------------------------------+
                                    | REST API (JSON / Multipart)
+-----------------------------------v-----------------------------------+
|                              BACKEND                                  |
|  FastAPI (Python 3.10) + SQLAlchemy + SQLite                          |
|  - POST /api/v1/analyze          (Single image quality evaluation)    |
|  - POST /api/v1/analyze/batch    (Batch multi-image processing)       |
|  - GET  /api/v1/analyses         (Retrieve historical records)        |
|  - GET  /api/v1/analyses/{id}     (Retrieve single inspection by ID)   |
|  - GET  /api/v1/health            (Service health & model status)      |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
|                     AI & CV ENGINE (Python Engine)                    |
|  1. FeatureExtractor: Computes 16 CV metrics                          |
|  2. QualityClassifier: Calibrated RF Ensemble + Issue Heads           |
|  3. QualityHeatmapGenerator: Spatial tile quality map renderer       |
+-----------------------------------------------------------------------+
```

---

## 🚀 Quick Start (Local Setup)

### Prerequisites
- Python 3.10+ installed
- Node.js 18+ installed

### 1. Clone & Setup Backend
```bash
# Install backend dependencies
pip install -r backend/requirements.txt

# Generate 1,800 synthetic benchmark dataset images
python scripts/generate_dataset.py

# Train calibrated ML classifier & issue heads
python scripts/train_model.py

# Generate evaluation report (EVALUATION.md)
python scripts/evaluate.py

# Run unit & API test suite
pytest backend/tests/test_api.py

# Start FastAPI backend server
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
Backend API will be live at `http://localhost:8000`. API docs available at `http://localhost:8000/docs`.

### 2. Setup & Start Frontend
```bash
cd frontend
npm install
npm run dev
```
Frontend Web UI will be live at `http://localhost:3000`.

---

## 🐳 Docker Deployment (Docker Compose)

The complete application is containerized and ready for one-click deployment using Docker Compose:

```bash
# Build and run backend and frontend containers
docker-compose up --build -d
```
- **Frontend App**: `http://localhost:3000`
- **Backend REST API**: `http://localhost:8000`

To stop containers:
```bash
docker-compose down
```

---

## 📊 Evaluation & Model Performance (Section 9)

Model evaluation was performed on 360 unseen test images (20% test split from 1,800 synthetic dataset samples):

| Metric | Result |
| :--- | :--- |
| **Accuracy** | **99.72%** |
| **F1-Score (Macro)** | **0.9936** |

### Top Predictive Feature Importances
1. `local_var_std` (13.4%): Detects localized structural defects and anomalies.
2. `michelson_contrast` (11.5%): Evaluates global dynamic range and contrast.
3. `underexposed_ratio` (10.0%): Measures shadow clipping ratio.
4. `sharpness_laplacian` (9.2%): Quantifies focus clarity and blur.
5. `sharpness_tenengrad` (8.9%): Evaluates high-gradient edge sharpness.

For full evaluation curves, classification reports, and failure case discussion, see [`EVALUATION.md`](file:///c:/Users/mohta/Desktop/iith/EVALUATION.md).

---

## 📄 API Specification & Sample Responses

### `POST /api/v1/analyze`
**Request**: `multipart/form-data` with `file` field containing JPEG/PNG image.

**Response**:
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "original_filename": "sample_blurry_photo.jpg",
  "quality_score": 42,
  "quality_label": "DEFECTIVE",
  "issues": [
    {
      "type": "blur",
      "severity": "high",
      "confidence": 0.98
    }
  ],
  "metrics": {
    "sharpness_laplacian": 24.5,
    "sharpness_tenengrad": 82.1,
    "brightness_mean": 128.4,
    "noise_sigma": 3.2,
    "snr_db": 32.1,
    "rms_contrast": 0.45,
    "underexposed_ratio": 0.02,
    "overexposed_ratio": 0.01
  },
  "width": 512,
  "height": 512,
  "image_url": "/api/v1/files/uploads/550e8400_orig.jpg",
  "heatmap_url": "/api/v1/files/heatmaps/550e8400_heatmap.jpg",
  "created_at": "2026-08-28T15:47:00Z"
}
```

---

## 🧪 Testing

Run backend tests via pytest:
```bash
pytest backend/tests/test_api.py
```
Tests cover:
- Computer vision feature calculation
- End-to-end pipeline execution
- Health check API endpoint
- Image upload & validation (correct file handling, corruption rejection HTTP 400)
- SQLite history persistence and retrieval

---

## 📁 Repository Structure

```
iith/
├── plan.md                              # Implementation plan
├── README.md                            # Full documentation & setup guide
├── EVALUATION.md                        # Model evaluation & experimental report
├── docker-compose.yml                   # Docker Compose setup
├── Dockerfile.backend                   # FastAPI Dockerfile
├── Dockerfile.frontend                  # React Vite Nginx Dockerfile
├── Makefile                             # Command shortcuts
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI application
│   │   ├── config.py                    # Environment settings & storage paths
│   │   ├── db/                          # SQLAlchemy database engine & models
│   │   ├── schemas/                     # Pydantic validation schemas
│   │   ├── cv/                          # CV feature extractor, classifier & heatmap pipeline
│   │   └── api/                         # REST API endpoints
│   ├── models/                          # Trained model artifacts (.joblib, .json)
│   ├── tests/                           # Pytest unit & API integration test suite
│   └── requirements.txt                 # Backend Python dependencies
├── frontend/
│   ├── src/                             # React SPA code (Components, API, CSS)
│   ├── package.json
│   └── vite.config.js
└── scripts/
    ├── generate_dataset.py              # Synthetic dataset generator
    ├── train_model.py                   # Model training & calibration script
    └── evaluate.py                      # Evaluation report generator
```
