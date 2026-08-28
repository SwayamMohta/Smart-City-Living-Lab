"""
Feature Extractor Module
Extracts domain-specific computer vision metrics for image quality evaluation.
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple


class FeatureExtractor:
    """Computes interpretable Computer Vision metrics from an image."""

    @staticmethod
    def extract_features(img_bgr: np.ndarray) -> Dict[str, float]:
        """
        Extract complete feature dictionary from BGR image array.
        
        Returns dictionary of normalized & raw feature metrics.
        """
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Invalid or empty image array provided.")

        # Convert to grayscale and HSV
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, w = gray.shape[:2]

        # 1. Sharpness metrics
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_var = float(np.var(laplacian))
        
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = float(np.mean(sobelx**2 + sobely**2))

        # 2. Exposure & Brightness metrics
        mean_luminance = float(np.mean(gray))
        std_luminance = float(np.std(gray))
        total_pixels = float(h * w)
        underexposed_ratio = float(np.sum(gray < 25) / total_pixels)
        overexposed_ratio = float(np.sum(gray > 230) / total_pixels)

        # Histogram Entropy
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        hist_prob = hist / (total_pixels + 1e-7)
        hist_prob = hist_prob[hist_prob > 0]
        entropy = float(-np.sum(hist_prob * np.log2(hist_prob)))

        # 3. Noise Estimation (using MAD of high-frequency Laplacian)
        mad = np.median(np.abs(laplacian - np.median(laplacian)))
        noise_sigma = float(mad / 0.6745) if mad > 0 else 0.0
        snr_db = float(20 * np.log10(mean_luminance / (noise_sigma + 1e-5))) if mean_luminance > 0 else 0.0

        # 4. Contrast & Saturation
        rms_contrast = float(std_luminance / (mean_luminance + 1e-5))
        min_val, max_val = float(np.min(gray)), float(np.max(gray))
        michelson_contrast = float((max_val - min_val) / (max_val + min_val + 1e-5))

        sat_channel = hsv[:, :, 1]
        mean_saturation = float(np.mean(sat_channel))
        std_saturation = float(np.std(sat_channel))

        # 5. Structural & Frequency Anomalies / Corruption
        # FFT High Frequency Ratio
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        cy, cx = h // 2, w // 2
        r = min(h, w) // 8
        center_mask = np.zeros((h, w), dtype=bool)
        cv2.circle(center_mask.astype(np.uint8), (cx, cy), r, 1, -1)
        center_mask = center_mask.astype(bool)

        total_energy = np.sum(magnitude_spectrum) + 1e-7
        high_freq_energy = np.sum(magnitude_spectrum[~center_mask])
        high_freq_ratio = float(high_freq_energy / total_energy)

        # JPEG Blockiness Metric (variance along 8x8 grid boundaries)
        if h > 16 and w > 16:
            g1, g2 = gray[7::8, :], gray[8::8, :]
            min_h = min(g1.shape[0], g2.shape[0])
            h_diff = np.abs(g1[:min_h, :] - g2[:min_h, :])

            g3, g4 = gray[:, 7::8], gray[:, 8::8]
            min_w = min(g3.shape[1], g4.shape[1])
            v_diff = np.abs(g3[:, :min_w] - g4[:, :min_w])

            blockiness = float((np.mean(h_diff) + np.mean(v_diff)) / 2.0)
        else:
            blockiness = 0.0

        # Local Anomaly / Defect Score (std of patch variance across 16x16 grid)
        patch_size = 16
        patch_vars = []
        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                patch = gray[y:y+patch_size, x:x+patch_size]
                patch_vars.append(np.var(patch))
        local_var_std = float(np.std(patch_vars)) if patch_vars else 0.0

        return {
            "sharpness_laplacian": round(laplacian_var, 3),
            "sharpness_tenengrad": round(tenengrad, 3),
            "brightness_mean": round(mean_luminance, 3),
            "brightness_std": round(std_luminance, 3),
            "underexposed_ratio": round(underexposed_ratio, 4),
            "overexposed_ratio": round(overexposed_ratio, 4),
            "entropy": round(entropy, 3),
            "noise_sigma": round(noise_sigma, 3),
            "snr_db": round(snr_db, 3),
            "rms_contrast": round(rms_contrast, 3),
            "michelson_contrast": round(michelson_contrast, 3),
            "mean_saturation": round(mean_saturation, 3),
            "std_saturation": round(std_saturation, 3),
            "high_freq_ratio": round(high_freq_ratio, 4),
            "blockiness": round(blockiness, 3),
            "local_var_std": round(local_var_std, 3)
        }
