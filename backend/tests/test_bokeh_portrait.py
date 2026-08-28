"""
Unit test for Portrait Photos with Bokeh / Shallow Depth-of-Field
Verifies that high-sharpness subjects with smooth out-of-focus background
are correctly classified as ACCEPTABLE without false Corruption flags.
"""

import cv2
import numpy as np
import pytest
from backend.app.cv.pipeline import ImageQualityPipeline


def create_simulated_portrait_image() -> np.ndarray:
    """
    Generate a 300x300 BGR image simulating portrait photography:
    - Center region: High-clarity detailed texture (sharp subject focus)
    - Surroundings: Smooth gradient (background bokeh)
    """
    img = np.full((300, 300, 3), 120, dtype=np.uint8)
    
    # Smooth background with low high-frequency content (bokeh)
    for y in range(300):
        img[y, :, 0] = int(100 + y * 0.1)
        img[y, :, 1] = int(110 - y * 0.05)
        img[y, :, 2] = int(105 + y * 0.08)

    # Sharp subject in center (100x100 region with detailed high-frequency checker/texturing)
    np.random.seed(42)
    subject_noise = np.random.randint(-40, 40, (100, 100, 3), dtype=np.int16)
    center_patch = img[100:200, 100:200].astype(np.int16) + subject_noise
    img[100:200, 100:200] = np.clip(center_patch, 0, 255).astype(np.uint8)

    return img



def test_portrait_bokeh_classification():
    pipeline = ImageQualityPipeline()
    portrait_img = create_simulated_portrait_image()

    result, heatmap = pipeline.process_image(portrait_img)

    metrics = result["metrics"]
    quality_score = result["quality_score"]
    quality_label = result["quality_label"]
    issues = result["issues"]

    # Assert focus sharpness is high
    assert metrics["sharpness_laplacian"] > 300.0, f"Expected high Laplacian variance, got {metrics['sharpness_laplacian']}"

    # Assert no false corruption or blur flags
    issue_types = [i["type"] for i in issues]
    assert "corruption" not in issue_types, f"False corruption issue triggered: {issues}"
    assert "blur" not in issue_types, f"False blur issue triggered: {issues}"

    # Assert overall quality is ACCEPTABLE with high score
    assert quality_label == "ACCEPTABLE", f"Expected ACCEPTABLE label, got {quality_label}"
    assert quality_score >= 80, f"Expected quality score >= 80, got {quality_score}"

    # Assert heatmap output shape matches input
    assert heatmap.shape == portrait_img.shape
