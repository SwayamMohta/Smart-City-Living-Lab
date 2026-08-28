"""
Spatial Quality Heatmap Generator (Explainability Component)
Generates pixel-level quality and degradation localization heatmaps.
"""

import cv2
import numpy as np
from pathlib import Path


class QualityHeatmapGenerator:
    """Generates spatial quality heatmaps highlighting degraded or defective regions."""

    @staticmethod
    def generate_heatmap(img_bgr: np.ndarray, grid_size: int = 16) -> np.ndarray:
        """
        Generate spatial quality degradation map overlaid on the original image.
        
        Red (High intensity): Degraded, blurry, noisy, or defective region.
        Green/Blue (Low intensity): High clarity, acceptable quality region.
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        grid_h = max(1, h // grid_size)
        grid_w = max(1, w // grid_size)
        
        quality_grid = np.zeros((grid_h, grid_w), dtype=np.float32)

        # First pass: find maximum local sharpness to detect selective focus / subject presence
        max_lap_var = 0.0
        for gh in range(grid_h):
            for gw in range(grid_w):
                y1, y2 = gh * grid_size, min(h, (gh + 1) * grid_size)
                x1, x2 = gw * grid_size, min(w, (gw + 1) * grid_size)
                patch = gray[y1:y2, x1:x2]
                if patch.size > 0:
                    l_var = cv2.Laplacian(patch, cv2.CV_64F).var()
                    if l_var > max_lap_var:
                        max_lap_var = l_var

        # If image has sharp subject focus (max_lap_var > 250), soft background is artistic bokeh, not defect
        is_selective_focus = max_lap_var > 250.0

        for gh in range(grid_h):
            for gw in range(grid_w):
                y1, y2 = gh * grid_size, min(h, (gh + 1) * grid_size)
                x1, x2 = gw * grid_size, min(w, (gw + 1) * grid_size)
                patch = gray[y1:y2, x1:x2]

                if patch.size == 0:
                    continue

                # Local Metrics
                lap_var = cv2.Laplacian(patch, cv2.CV_64F).var()
                mean_lum = np.mean(patch)
                std_lum = np.std(patch)

                # Degradation penalties:
                # 1. Low sharpness penalty (adapted for portrait bokeh)
                if is_selective_focus:
                    sharpness_penalty = 0.0
                else:
                    sharpness_penalty = max(0.0, (150.0 - lap_var) / 150.0)

                # 2. Extreme exposure penalty (very dark or very bright)
                exposure_penalty = abs(mean_lum - 128.0) / 128.0 if (mean_lum < 40 or mean_lum > 215) else 0.0
                # 3. High noise / low contrast penalty
                contrast_penalty = 1.0 - (std_lum / 64.0) if std_lum < 15 else 0.0

                tile_degradation = min(1.0, 0.5 * sharpness_penalty + 0.3 * exposure_penalty + 0.2 * contrast_penalty)
                quality_grid[gh, gw] = tile_degradation


        # Smooth grid up to original image resolution
        heatmap_raw = cv2.resize(quality_grid, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_raw = np.clip(heatmap_raw * 255.0, 0, 255).astype(np.uint8)

        # Apply JET Colormap
        heatmap_color = cv2.applyColorMap(heatmap_raw, cv2.COLORMAP_JET)

        # Alpha blend with original image
        blended = cv2.addWeighted(img_bgr, 0.65, heatmap_color, 0.35, 0)
        return blended
