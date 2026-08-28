"""
Quality Classifier & Rule-based Hybrid Engine
Performs ML model inference and heuristic fallback for quality scoring and issue detection.
"""

import os
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "quality_model.joblib"


class QualityClassifier:
    """Hybrid Classifier combining Calibrated ML Models with Rule-Based Visual Heuristics."""

    def __init__(self):
        self.model_bundle = None
        self.load_model()

    def load_model(self):
        """Try loading trained ML model from joblib file."""
        if MODEL_PATH.exists():
            try:
                self.model_bundle = joblib.load(MODEL_PATH)
                print(f"Loaded trained ML model from {MODEL_PATH}")
            except Exception as e:
                print(f"Warning: Failed to load model from {MODEL_PATH}: {e}")
                self.model_bundle = None

    def predict(self, features: Dict[str, float]) -> Tuple[int, str, List[Dict[str, Any]]]:
        """
        Predict overall quality score (0-100), quality label, and detailed issue list.
        """
        # If ML model is loaded, use calibrated ML prediction
        if self.model_bundle is not None:
            return self._predict_ml(features)
        else:
            return self._predict_heuristic(features)

    def _predict_ml(self, features: Dict[str, float]) -> Tuple[int, str, List[Dict[str, Any]]]:
        feature_names = self.model_bundle["feature_names"]
        vector = np.array([[features[k] for k in feature_names]])

        # Quality Label Prediction
        quality_model = self.model_bundle["quality_model"]
        label = quality_model.predict(vector)[0]
        probas = quality_model.predict_proba(vector)[0]
        classes = self.model_bundle["classes"]

        # Calculate numeric quality score based on class probabilities
        prob_dict = dict(zip(classes, probas))
        score_raw = (
            prob_dict.get("ACCEPTABLE", 0.0) * 92.0 +
            prob_dict.get("DEGRADED", 0.0) * 62.0 +
            prob_dict.get("DEFECTIVE", 0.0) * 25.0
        )
        quality_score = int(np.clip(score_raw, 5, 99))

        # Detect specific issues using trained issue heads
        issues = []
        issue_models = self.model_bundle.get("issue_models", {})

        for issue_name, head in issue_models.items():
            prob = float(head.predict_proba(vector)[0][1])
            if prob >= 0.40:
                severity = "low" if prob < 0.65 else ("medium" if prob < 0.85 else "high")
                issues.append({
                    "type": issue_name,
                    "severity": severity,
                    "confidence": round(prob, 2)
                })

        # High-sharpness guardrail to filter false corruption/blur issues and calculate dynamic score
        lap_var = features.get("sharpness_laplacian", 0.0)
        tenengrad = features.get("sharpness_tenengrad", 0.0)
        snr_db = features.get("snr_db", 20.0)
        under_ratio = features.get("underexposed_ratio", 0.0)
        over_ratio = features.get("overexposed_ratio", 0.0)

        if lap_var > 300.0 or tenengrad > 400.0:
            issues = [i for i in issues if i["type"] not in ("corruption", "blur")]
            if label == "DEFECTIVE" and not issues:
                label = "ACCEPTABLE"
            if not issues:
                # Dynamic score based on actual focus clarity, SNR, and exposure balance (range 85 - 97)
                sharp_bonus = min(5.0, max(0.0, (lap_var - 300.0) / 250.0))
                snr_bonus = min(3.0, max(0.0, (snr_db - 15.0) / 10.0))
                exp_penalty = min(8.0, (under_ratio + over_ratio) * 12.0)
                dynamic_score = int(np.clip(88.0 + sharp_bonus + snr_bonus - exp_penalty, 82, 97))
                quality_score = max(quality_score, dynamic_score)

        return quality_score, label, issues

    def _predict_heuristic(self, features: Dict[str, float]) -> Tuple[int, str, List[Dict[str, Any]]]:
        """Robust Heuristic Fallback Engine."""
        issues = self._detect_heuristic_issues(features)

        # Deduce overall quality score
        penalty = 0
        for issue in issues:
            sev = issue["severity"]
            weight = 15 if sev == "low" else (28 if sev == "medium" else 45)
            penalty += weight

        quality_score = int(np.clip(95 - penalty, 5, 98))

        # High-sharpness portrait/bokeh guardrail
        lap_var = features.get("sharpness_laplacian", 0.0)
        tenengrad = features.get("sharpness_tenengrad", 0.0)
        snr_db = features.get("snr_db", 20.0)
        under_ratio = features.get("underexposed_ratio", 0.0)
        over_ratio = features.get("overexposed_ratio", 0.0)

        if lap_var > 300.0 or tenengrad > 400.0:
            issues = [i for i in issues if i["type"] not in ("corruption", "blur")]
            if not issues:
                sharp_bonus = min(5.0, max(0.0, (lap_var - 300.0) / 250.0))
                snr_bonus = min(3.0, max(0.0, (snr_db - 15.0) / 10.0))
                exp_penalty = min(8.0, (under_ratio + over_ratio) * 12.0)
                quality_score = int(np.clip(88.0 + sharp_bonus + snr_bonus - exp_penalty, 82, 97))

        if quality_score >= 78:
            label = "ACCEPTABLE"
        elif quality_score >= 50:
            label = "DEGRADED"
        else:
            label = "DEFECTIVE"

        return quality_score, label, issues



    def _detect_heuristic_issues(self, f: Dict[str, float]) -> List[Dict[str, Any]]:
        issues = []
        lap_var = f.get("sharpness_laplacian", 200)
        tenengrad = f.get("sharpness_tenengrad", 500)
        high_sharpness = lap_var > 300.0 or tenengrad > 400.0

        # 1. Blur Detection
        if not high_sharpness and (lap_var < 80.0 or tenengrad < 120.0):
            sev = "high" if lap_var < 35.0 else ("medium" if lap_var < 60.0 else "low")
            conf = min(0.98, max(0.60, round(1.0 - (lap_var / 120.0), 2)))
            issues.append({"type": "blur", "severity": sev, "confidence": conf})

        # 2. Underexposure
        under_ratio = f.get("underexposed_ratio", 0.0)
        mean_bright = f.get("brightness_mean", 128)
        if under_ratio > 0.35 or mean_bright < 50:
            sev = "high" if mean_bright < 30 else ("medium" if mean_bright < 45 else "low")
            conf = min(0.95, max(0.65, round(0.5 + under_ratio, 2)))
            issues.append({"type": "underexposure", "severity": sev, "confidence": conf})

        # 3. Overexposure
        over_ratio = f.get("overexposed_ratio", 0.0)
        if over_ratio > 0.25 or mean_bright > 210:
            sev = "high" if mean_bright > 235 else ("medium" if mean_bright > 220 else "low")
            conf = min(0.95, max(0.65, round(0.5 + over_ratio, 2)))
            issues.append({"type": "overexposure", "severity": sev, "confidence": conf})

        # 4. Noise
        noise_sig = f.get("noise_sigma", 0.0)
        if noise_sig > 18.0:
            sev = "high" if noise_sig > 50.0 else ("medium" if noise_sig > 30.0 else "low")
            conf = min(0.95, max(0.60, round(noise_sig / 60.0, 2)))
            issues.append({"type": "noise", "severity": sev, "confidence": conf})

        # 5. Corruption
        blockiness = f.get("blockiness", 0.0)
        high_freq = f.get("high_freq_ratio", 0.0)
        if not high_sharpness and (blockiness > 25.0 or (high_freq < 0.005 and lap_var < 150.0)):
            sev = "high" if blockiness > 45.0 else "medium"
            issues.append({"type": "corruption", "severity": sev, "confidence": 0.85})

        # 6. Defect
        local_var_std = f.get("local_var_std", 0.0)
        if local_var_std > 3500.0:
            issues.append({"type": "defect", "severity": "medium", "confidence": 0.78})

        return issues

