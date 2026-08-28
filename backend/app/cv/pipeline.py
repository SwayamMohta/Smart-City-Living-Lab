"""
End-to-End Image Quality & Defect Detection Pipeline
Coordinates feature extraction, classification inference, and heatmap rendering.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple
from backend.app.cv.feature_extractor import FeatureExtractor
from backend.app.cv.classifier import QualityClassifier
from backend.app.cv.heatmaps import QualityHeatmapGenerator


class ImageQualityPipeline:
    """Master pipeline orchestrating full-stack CV analysis."""

    def __init__(self):
        self.classifier = QualityClassifier()

    def process_image(self, img_bgr: np.ndarray) -> Tuple[Dict[str, Any], np.ndarray]:
        """
        Execute full pipeline:
        1. Extract 16+ CV Features
        2. Run ML/Heuristic Quality Classifier
        3. Render Heatmap Overlay
        
        Returns result dict and heatmap BGR image array.
        """
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Input image array is invalid or empty.")

        # 1. Feature Extraction
        metrics = FeatureExtractor.extract_features(img_bgr)

        # 2. ML Classification & Issue Detection
        quality_score, quality_label, issues = self.classifier.predict(metrics)

        # 3. Spatial Heatmap Rendering
        heatmap_overlay = QualityHeatmapGenerator.generate_heatmap(img_bgr)

        result = {
            "quality_score": quality_score,
            "quality_label": quality_label,
            "issues": issues,
            "metrics": metrics
        }

        return result, heatmap_overlay
