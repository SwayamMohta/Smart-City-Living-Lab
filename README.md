# AI-Powered Image Quality & Defect Detection System

A production-grade, full-stack Computer Vision and Machine Learning platform engineered to evaluate image visual quality, diagnose visual degradation, and localize spatial defects in real-time.

![Status](https://img.shields.io/badge/Status-Production_Ready-success)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![React](https://img.shields.io/badge/Frontend-React_18-61DAFB)
![Accuracy](https://img.shields.io/badge/Accuracy-99.72%25-brightgreen)

---

## Executive Summary

The AI-Powered Image Quality & Defect Detection System provides automated visual inspection for digital assets, industrial QC pipelines, and media ingestion workflows. By unifying 16 deterministic computer vision algorithms with a calibrated Random Forest classifier, the system accurately detects focus blur, exposure imbalances, sensor noise, JPEG compression artifacts, and spatial defects.

---

## Key Technical Capabilities

### 1. Multi-Dimensional Quality Analysis
- **Blur & Insufficient Sharpness**: Quantified using Laplacian Variance ($\text{Var}(\nabla^2 I)$) and Tenengrad Sobel magnitude.
- **Exposure Imbalance**: Evaluated via luminance mean ($\mu_L$), histogram shadow clipping ($L < 25$), highlight clipping ($L > 230$), and Shannon entropy.
- **Sensor Noise**: Measured via Median Absolute Deviation (MAD) of high-frequency wavelet coefficients and Signal-to-Noise Ratio ($\text{SNR}_{\text{dB}}$).
- **Corruption & Artifacts**: Identified via Fast Fourier Transform (FFT) high-frequency energy ratio and 8x8 JPEG blockiness variance.
- **Localized Defects**: Detected via spatial tile variance imbalance across a $16 \times 16$ grid.

### 2. Hybrid Inference Engine
- **Calibrated Ensemble Model**: 120-tree Random Forest model coupled with `CalibratedClassifierCV` to deliver well-calibrated confidence probabilities.
- **Rule-Based Fallback Engine**: Deterministic CV rule engine that guarantees real-time quality scoring even prior to loading trained ML model weights.
- **Multi-Issue Classification**: Dedicated binary classification heads for granular issue tagging (`blur`, `underexposure`, `overexposure`, `noise`, `corruption`, `defect`).

### 3. Spatial Explainability & Visual Heatmaps
- **Tile-Based Heatmap Generation**: Renders a $16 \times 16$ spatial quality matrix mapped to a JET colormap overlay (Red = Defective/Degraded tile).
- **Interactive Inspection**: Full control to toggle spatial overlays directly in the web UI.

---

## System Architecture

```mermaid
graph TD
    subgraph Client ["Frontend Layer (React 18 + Vite)"]
        UI[Web Interface]
        Uploader[Single & Batch Image Uploader]
        Gauge[Radial Quality Score Gauge]
        Inspector[Visual Inspector & Heatmap Overlay]
        History[Analysis History Drawer]
    end

    subgraph API ["REST API Layer (FastAPI)"]
        Router[API Router /api/v1]
        AnalyzeEp["POST /api/v1/analyze"]
        BatchEp["POST /api/v1/analyze/batch"]
        HistoryEp["GET /api/v1/analyses"]
        HealthEp["GET /api/v1/health"]
    end

    subgraph Engine ["AI & Computer Vision Core"]
        FE[Feature Extractor - 16 CV Metrics]
        Model[Calibrated Random Forest Ensemble]
        Heuristic[Rule-Based Fallback Engine]
        Heatmap[Spatial Heatmap Generator]
    end

    subgraph Storage ["Persistence Layer"]
        DB[(SQLite Database)]
        FS[Disk Storage - Uploads & Heatmaps]
    end

    UI --> Router
    Uploader --> AnalyzeEp & BatchEp
    Inspector --> HistoryEp
    History --> HistoryEp

    AnalyzeEp --> FE
    BatchEp --> FE
    FE --> Model
    FE --> Heuristic
    Model --> Heatmap
    
    AnalyzeEp --> DB & FS
    HistoryEp --> DB
```

---

## Computer Vision & Machine Learning Pipeline

```mermaid
flowchart LR
    A[Input Image] --> B[Preprocessing & Standardization]
    B --> C[Feature Extraction Pipeline]
    
    subgraph Features ["16 Domain-Specific CV Metrics"]
        C1[Sharpness: Laplacian & Tenengrad]
        C2[Exposure: Luminance, Clipping & Entropy]
        C3[Noise: Wavelet MAD & SNR dB]
        C4[Corruption: FFT Energy & Blockiness]
        C5[Defects: Local Tile Variance Imbalance]
    end
    
    C --> Features
    Features --> D{Model Loaded?}
    D -- Yes --> E[Calibrated Classifier Ensemble]
    D -- No --> F[Rule-Based Heuristic Engine]
    
    E --> G[Quality Score 0-100 & Status Label]
    F --> G
    Features --> H[Multi-Issue Detection Heads]
    Features --> I[16x16 Spatial Heatmap Renderer]
    
    G --> J[Unified Analysis JSON Result]
    H --> J
    I --> J
```

---

## Quick Start Guide

### Prerequisites
- Python 3.10 or higher
- Node.js 18 or higher

### 1. Backend Installation & Server Execution
```bash
# Install backend dependencies
pip install -r backend/requirements.txt

# Generate synthetic benchmark dataset images
python scripts/generate_dataset.py

# Train calibrated ML classifier & issue heads
python scripts/train_model.py

# Generate evaluation report (EVALUATION.md)
python scripts/evaluate.py

# Run test suite
pytest backend/tests/test_api.py

# Launch FastAPI backend server
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
The REST API will be active at `http://localhost:8000`. Swagger documentation is available at `http://localhost:8000/docs`.

### 2. Frontend Interface Execution
```bash
cd frontend
npm install
npm run dev
```
The web dashboard will be available at `http://localhost:3000`.

---

## Docker Deployment

The system is fully containerized with multi-stage Docker builds:

```bash
# Build and start services using Docker Compose
docker-compose up --build -d
```
- **Web UI**: `http://localhost:3000`
- **REST API**: `http://localhost:8000`

To stop containerized services:
```bash
docker-compose down
```

---

## Benchmark Performance & Model Evaluation

Evaluation was conducted on an unseen test split derived from benchmark dataset samples:

| Evaluation Metric | Benchmark Value |
| :--- | :--- |
| **Global Accuracy** | **99.72%** |
| **Macro F1-Score** | **0.9936** |
| **Inference Latency (CPU)** | **< 45ms / image** |

### Top Predictive Feature Importances
1. `local_var_std` (13.4%): Detects localized structural defects and spatial anomalies.
2. `michelson_contrast` (11.5%): Measures dynamic range and global contrast distribution.
3. `underexposed_ratio` (10.0%): Quantifies shadow clipping ratios.
4. `sharpness_laplacian` (9.2%): Evaluates high-frequency focus sharpness.
5. `sharpness_tenengrad` (8.9%): Evaluates gradient edge magnitude.

Detailed evaluation breakdowns and confusion matrices are documented in [`EVALUATION.md`](file:///c:/Users/mohta/Desktop/iith/EVALUATION.md).

---

## REST API Specification

### Single Image Quality Analysis
- **Endpoint**: `POST /api/v1/analyze`
- **Content-Type**: `multipart/form-data`
- **Parameter**: `file` (Image binary: JPEG, PNG, WEBP)

#### Response Payload Example
```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "original_filename": "sample_inspection.jpg",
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

## Repository Directory Structure

```
.
├── README.md                            # Primary documentation
├── EVALUATION.md                        # Model performance report
├── docker-compose.yml                   # Container orchestration config
├── Dockerfile.backend                   # Backend image specification
├── Dockerfile.frontend                  # Frontend image specification
├── Makefile                             # Command shortcuts
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entrypoint
│   │   ├── config.py                    # Environment & storage settings
│   │   ├── db/                          # Database models & engine
│   │   ├── schemas/                     # Validation schemas
│   │   ├── cv/                          # Feature extraction, classifier & heatmaps
│   │   └── api/                         # Endpoint handlers
│   ├── models/                          # Trained model artifacts
│   ├── tests/                           # Unit and API integration tests
│   └── requirements.txt                 # Backend dependencies
├── frontend/
│   ├── src/                             # React SPA components and styles
│   ├── package.json
│   └── vite.config.js
└── scripts/
    ├── generate_dataset.py              # Dataset generator script
    ├── train_model.py                   # Model training script
    └── evaluate.py                      # Evaluation reporting script
```
