"""
Backend Unit & Integration Test Suite
"""

import io
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from backend.app.main import app
from backend.app.db.database import init_db
from backend.app.cv.feature_extractor import FeatureExtractor
from backend.app.cv.classifier import QualityClassifier
from backend.app.cv.heatmaps import QualityHeatmapGenerator
from backend.app.cv.pipeline import ImageQualityPipeline

init_db()
client = TestClient(app)


def create_dummy_image_bytes(blur=False, corrupt=False):
    """Helper to create dummy PNG image bytes for API testing."""
    if corrupt:
        return b"not an image file content text string"

    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (180, 180), (255, 255, 255), -1)
    cv2.putText(img, "TEST", (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    if blur:
        img = cv2.GaussianBlur(img, (25, 25), 0)

    _, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()


def test_feature_extractor():
    """Verify FeatureExtractor returns expected 16 CV metrics."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    feats = FeatureExtractor.extract_features(img)
    assert "sharpness_laplacian" in feats
    assert "sharpness_tenengrad" in feats
    assert "brightness_mean" in feats
    assert "brightness_std" in feats
    assert "underexposed_ratio" in feats
    assert "overexposed_ratio" in feats
    assert "entropy" in feats
    assert "noise_sigma" in feats
    assert "snr_db" in feats
    assert "rms_contrast" in feats
    assert "michelson_contrast" in feats
    assert "mean_saturation" in feats
    assert "std_saturation" in feats
    assert "high_freq_ratio" in feats
    assert "blockiness" in feats
    assert "local_var_std" in feats
    assert feats["brightness_mean"] == 0.0


def test_pipeline_execution():
    """Verify ImageQualityPipeline produces score, label, issues, and valid heatmap array."""
    pipeline = ImageQualityPipeline()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    result, heatmap = pipeline.process_image(img)
    assert "quality_score" in result
    assert "quality_label" in result
    assert result["quality_label"] in ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
    assert heatmap.shape == img.shape


def test_heatmap_generator():
    """Verify QualityHeatmapGenerator output dimensions and blend."""
    img = np.full((128, 128, 3), 120, dtype=np.uint8)
    heatmap = QualityHeatmapGenerator.generate_heatmap(img, grid_size=16)
    assert heatmap.shape == (128, 128, 3)
    assert heatmap.dtype == np.uint8


def test_classifier_heuristic_fallback():
    """Verify QualityClassifier heuristic fallback logic when model is unattached."""
    classifier = QualityClassifier()
    # Force model_bundle to None to test pure heuristic path
    temp_bundle = classifier.model_bundle
    classifier.model_bundle = None
    
    feats = {
        "sharpness_laplacian": 15.0, # Very blurry
        "sharpness_tenengrad": 40.0,
        "brightness_mean": 128.0,
        "underexposed_ratio": 0.0,
        "overexposed_ratio": 0.0,
        "noise_sigma": 5.0,
        "blockiness": 2.0,
        "high_freq_ratio": 0.05,
        "local_var_std": 1000.0
    }
    
    score, label, issues = classifier.predict(feats)
    assert score < 80
    assert any(i["type"] == "blur" for i in issues)
    
    # Restore model bundle
    classifier.model_bundle = temp_bundle


def test_health_check_endpoint():
    """Verify GET /api/v1/health endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["online", "degraded"]
    assert "database" in data
    assert "ml_model_loaded" in data


def test_analyze_valid_image():
    """Verify POST /api/v1/analyze with a valid PNG upload."""
    img_bytes = create_dummy_image_bytes(blur=False)
    response = client.post(
        "/api/v1/analyze",
        files={"file": ("test.png", img_bytes, "image/png")}
    )
    assert response.status_code == 201
    data = response.json()
    assert "id" in data
    assert "quality_score" in data
    assert "quality_label" in data
    assert "issues" in data
    assert "metrics" in data
    assert 0 <= data["quality_score"] <= 100


def test_analyze_corrupt_file():
    """Verify POST /api/v1/analyze returns 400 Bad Request for corrupted image bytes."""
    corrupt_bytes = create_dummy_image_bytes(corrupt=True)
    response = client.post(
        "/api/v1/analyze",
        files={"file": ("corrupt.png", corrupt_bytes, "image/png")}
    )
    assert response.status_code == 400
    assert "corrupted or unreadable" in response.json()["detail"].lower()


def test_analyze_unsupported_mime_type():
    """Verify POST /api/v1/analyze returns 400 Bad Request for invalid file type."""
    response = client.post(
        "/api/v1/analyze",
        files={"file": ("document.pdf", b"%PDF-1.4 dummy pdf bytes", "application/pdf")}
    )
    assert response.status_code == 400
    assert "unsupported file format" in response.json()["detail"].lower()


def test_batch_analyze_valid():
    """Verify POST /api/v1/analyze/batch processes multiple images simultaneously."""
    img1 = create_dummy_image_bytes(blur=False)
    img2 = create_dummy_image_bytes(blur=True)
    
    response = client.post(
        "/api/v1/analyze/batch",
        files=[
            ("files", ("img1.png", img1, "image/png")),
            ("files", ("img2.png", img2, "image/png"))
        ]
    )
    assert response.status_code == 201
    data = response.json()
    assert data["total_processed"] == 2
    assert "summary" in data
    assert len(data["results"]) == 2


def test_batch_analyze_empty():
    """Verify POST /api/v1/analyze/batch returns 400 when no files sent."""
    response = client.post("/api/v1/analyze/batch", files=[])
    assert response.status_code == 400 or response.status_code == 422


def test_batch_analyze_exceeds_limit():
    """Verify POST /api/v1/analyze/batch returns 400 when exceeding max 20 images."""
    img = create_dummy_image_bytes(blur=False)
    files = [("files", (f"img_{i}.png", img, "image/png")) for i in range(21)]
    response = client.post("/api/v1/analyze/batch", files=files)
    assert response.status_code == 400
    assert "limit exceeded" in response.json()["detail"].lower()


def test_list_analyses_endpoint():
    """Verify GET /api/v1/analyses lists analysis history with pagination."""
    response = client.get("/api/v1/analyses?skip=0&limit=10")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_list_analyses_with_label_filter():
    """Verify GET /api/v1/analyses filtering by label."""
    response = client.get("/api/v1/analyses?label=ACCEPTABLE")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    for record in data:
        assert record["quality_label"] == "ACCEPTABLE"


def test_get_single_analysis_by_id():
    """Verify GET /api/v1/analyses/{analysis_id} fetches single record."""
    # First upload an image
    img_bytes = create_dummy_image_bytes()
    upload_res = client.post(
        "/api/v1/analyze",
        files={"file": ("test_lookup.png", img_bytes, "image/png")}
    )
    record_id = upload_res.json()["id"]

    # Now fetch by ID
    get_res = client.get(f"/api/v1/analyses/{record_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == record_id


def test_get_single_analysis_not_found():
    """Verify GET /api/v1/analyses/{analysis_id} returns 404 for unknown ID."""
    fake_id = "00000000-0000-0000-0000-000000000000"
    response = client.get(f"/api/v1/analyses/{fake_id}")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()

