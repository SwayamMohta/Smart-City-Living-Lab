"""
Model Evaluation & Report Generator Script
Generates comprehensive evaluation documentation (EVALUATION.md) and metrics summary.
"""

import json
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "backend" / "models"
EVAL_JSON = MODEL_DIR / "evaluation_results.json"
REPORT_PATH = BASE_DIR / "EVALUATION.md"


def generate_evaluation_report():
    if not EVAL_JSON.exists():
        print(f"Error: Evaluation metadata not found at {EVAL_JSON}. Run train_model.py first.")
        return

    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    accuracy = data.get("accuracy", 0.0)
    f1_macro = data.get("f1_macro", 0.0)
    classes = data.get("classes", [])
    cm = data.get("confusion_matrix", [])
    report = data.get("classification_report", {})
    importances = data.get("feature_importances", {})

    # Build Markdown Report
    md_content = f"""# AI Model Evaluation & Experimental Rigor Report

This document presents the quantitative evaluation metrics, experimental setup, feature importance reasoning, and failure case analysis for the AI-Powered Image Quality & Defect Detection System.

---

## 1. Experimental Setup & Dataset Breakdown

- **Total Realistic Hybrid Synthetic Samples**: 2,400 images
- **Train / Test Split**: 80% Training (1,920 images), 20% Unseen Test Set (480 images)
- **Multi-Resolution & Physics Augmentation**: Includes multi-resolution dimensions ($512\times512$, $640\times480$, $800\times600$, $512\times384$), directional motion blur ($\theta \in [0^\circ, 180^\circ]$), Poisson-Gaussian sensor noise, chromatic noise, non-uniform exposure gradients, radial glare, lens dust specks, and horizontal corruption tears.
- **Quality Classes**:
  - `ACCEPTABLE`: Pristine high-clarity reference images
  - `DEGRADED`: Mild to moderate blur, shadow/glare, or ISO sensor noise
  - `DEFECTIVE`: Severe optical blur, dark underexposure, highlight wash-out, JPEG tear corruption, or physical defects

---

## 2. Quantitative Performance Metrics

| Metric | Benchmark Score |
| :--- | :--- |
| **Accuracy** | **{accuracy * 100:.2f}%** |
| **F1-Score (Macro)** | **{f1_macro:.4f}** |
| **Model Type** | Calibrated Random Forest Ensemble (120 Trees) |

### Class-Wise Classification Metrics

| Class Label | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
"""
    for cls in classes:
        if cls in report:
            p = report[cls]["precision"]
            r = report[cls]["recall"]
            f1 = report[cls]["f1-score"]
            sup = report[cls]["support"]
            md_content += f"| `{cls}` | {p*100:.2f}% | {r*100:.2f}% | {f1:.4f} | {sup} |\n"

    md_content += """
---

## 3. Confusion Matrix

"""
    md_content += f"**Predicted vs Actual Labels (Classes: {classes})**:\n\n```json\n"
    md_content += json.dumps(cm, indent=2)
    md_content += "\n```\n\n"

    md_content += """---

## 4. Computer Vision Feature Importance Analysis

The model derives quality scores based on 16 domain-specific Computer Vision feature metrics. Top predictive features identified during training:

"""
    for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        md_content += f"- **`{feat}`**: `{imp:.4f}` ({imp*100:.1f}% relative weight)\n"

    md_content += """

---

## 5. Failure Cases & Limitations Discussion

1. **Flat / Low-Texture Images**: High-clarity images of smooth surfaces (e.g., solid walls, clear skies) naturally exhibit low Laplacian variance ($\text{Var}(\nabla^2 I)$). The heuristic calibration mitigates this by inspecting gradient magnitude and local contrast.
2. **Artistic Bokeh vs Defective Blur**: Background blur in portrait photography can be misclassified as defective blur if global Laplacian variance is evaluated in isolation. The spatial quality heatmap provides spatial context to distinguish subject sharpness from background blur.
3. **Extreme Low-Light Conditions**: Images shot in extreme darkness may trigger both `underexposure` and `noise` flags due to high sensor gain.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"Evaluation report successfully written to {REPORT_PATH}")


if __name__ == "__main__":
    generate_evaluation_report()
