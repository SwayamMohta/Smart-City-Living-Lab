# AI Model Evaluation & Experimental Rigor Report

This document presents the quantitative evaluation metrics, experimental setup, feature importance reasoning, and failure case analysis for the AI-Powered Image Quality & Defect Detection System.

---

## 1. Experimental Setup & Dataset Breakdown

- **Total Realistic Hybrid Synthetic Samples**: 2,400 images
- **Train / Test Split**: 80% Training (1,920 images), 20% Unseen Test Set (480 images)
- **Multi-Resolution & Physics Augmentation**: Includes multi-resolution dimensions ($512\times 512$, $640\times 480$, $800\times 600$, $512\times 384$), directional motion blur ($\theta \in [0^\circ, 180^\circ]$), Poisson-Gaussian sensor noise, chromatic noise, non-uniform exposure gradients, radial glare, lens dust specks, and horizontal corruption tears.
- **Quality Classes**:
  - `ACCEPTABLE`: Pristine high-clarity reference images
  - `DEGRADED`: Mild to moderate blur, shadow/glare, or ISO sensor noise
  - `DEFECTIVE`: Severe optical blur, dark underexposure, highlight wash-out, JPEG tear corruption, or physical defects

---

## 2. Quantitative Performance Metrics

| Metric | Benchmark Score |
| :--- | :--- |
| **Accuracy** | **97.71%** |
| **F1-Score (Macro)** | **0.9765** |
| **Model Type** | Calibrated Random Forest Ensemble (120 Trees) |

### Class-Wise Classification Metrics

| Class Label | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| `ACCEPTABLE` | 97.50% | 97.50% | 0.9750 | 40.0 |
| `DEFECTIVE` | 97.51% | 97.92% | 0.9771 | 240.0 |
| `DEGRADED` | 97.99% | 97.50% | 0.9774 | 200.0 |

---

## 3. Confusion Matrix

**Predicted vs Actual Labels (Classes: ['ACCEPTABLE', 'DEFECTIVE', 'DEGRADED'])**:

```json
[
  [
    39,
    1,
    0
  ],
  [
    1,
    235,
    4
  ],
  [
    0,
    5,
    195
  ]
]
```

---

## 4. Computer Vision Feature Importance Analysis

The model derives quality scores based on 16 domain-specific Computer Vision feature metrics. Top predictive features identified during training:

- **`michelson_contrast`**: `0.1210` (12.1% relative weight)
- **`entropy`**: `0.1145` (11.5% relative weight)
- **`underexposed_ratio`**: `0.0891` (8.9% relative weight)
- **`sharpness_laplacian`**: `0.0877` (8.8% relative weight)
- **`rms_contrast`**: `0.0695` (6.9% relative weight)
- **`brightness_std`**: `0.0691` (6.9% relative weight)
- **`sharpness_tenengrad`**: `0.0686` (6.9% relative weight)
- **`local_var_std`**: `0.0664` (6.6% relative weight)
- **`brightness_mean`**: `0.0567` (5.7% relative weight)
- **`overexposed_ratio`**: `0.0545` (5.5% relative weight)
- **`snr_db`**: `0.0511` (5.1% relative weight)
- **`blockiness`**: `0.0477` (4.8% relative weight)
- **`std_saturation`**: `0.0464` (4.6% relative weight)
- **`mean_saturation`**: `0.0395` (4.0% relative weight)
- **`noise_sigma`**: `0.0181` (1.8% relative weight)
- **`high_freq_ratio`**: `0.0000` (0.0% relative weight)


---

## 5. Failure Cases & Limitations Discussion

1. **Flat / Low-Texture Images**: High-clarity images of smooth surfaces (e.g., solid walls, clear skies) naturally exhibit low Laplacian variance ($\text{Var}(\nabla^2 I)$). The heuristic calibration mitigates this by inspecting gradient magnitude and local contrast.
2. **Artistic Bokeh vs Defective Blur**: Background blur in portrait photography can be misclassified as defective blur if global Laplacian variance is evaluated in isolation. The spatial quality heatmap provides spatial context to distinguish subject sharpness from background blur.
3. **Extreme Low-Light Conditions**: Images shot in extreme darkness may trigger both `underexposure` and `noise` flags due to high sensor gain.
