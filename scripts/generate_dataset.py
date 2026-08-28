"""
Synthetic Dataset Generator - Physics & Photorealistic Hybrid Engine
Generates clean reference images and realistic camera/optical degradations for robust ML training & evaluation.
"""

import os
import cv2
import csv
import random
import math
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "dataset.csv"

# Ensure output directories exist
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def create_base_clean_image(width: int = 512, height: int = 512, style_idx: int = 0) -> np.ndarray:
    """Generate highly diverse base clean synthetic images (organic textures, documents, scenery, geometric objects)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    style = style_idx % 6
    
    if style == 0:
        # Geometric shapes with multi-color radial gradient
        cx, cy = width // 2, height // 2
        Y, X = np.ogrid[:height, :width]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        max_dist = np.sqrt(cx**2 + cy**2)
        norm_dist = dist / max_dist
        
        img[:, :, 0] = np.clip(255 * (1 - norm_dist), 0, 255).astype(np.uint8)
        img[:, :, 1] = np.clip(255 * norm_dist, 0, 255).astype(np.uint8)
        img[:, :, 2] = 160
        
        cv2.circle(img, (cx, cy), int(min(width, height) * 0.25), (255, 255, 255), -1)
        cv2.rectangle(img, (int(width * 0.1), int(height * 0.1)), (int(width * 0.35), int(height * 0.35)), (0, 255, 255), -1)
        cv2.putText(img, "AI Quality Test", (int(width * 0.1), int(height * 0.9)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    elif style == 1:
        # High-texture checkerboard, grid lines, and text
        grid_size = max(16, min(width, height) // 16)
        for y in range(0, height, grid_size):
            for x in range(0, width, grid_size):
                color = (230, 230, 230) if (x // grid_size + y // grid_size) % 2 == 0 else (45, 45, 45)
                cv2.rectangle(img, (x, y), (x + grid_size, y + grid_size), color, -1)
        cv2.putText(img, "TEXTURE GRID 4K", (int(width * 0.15), int(height * 0.55)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    elif style == 2:
        # Realistic Document / OCR Page mockup
        img.fill(248) # Off-white paper background
        cv2.rectangle(img, (20, 20), (width - 20, 60), (40, 80, 160), -1)
        cv2.putText(img, "INSPECTION REPORT", (35, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        # Draw fake text lines
        for line_y in range(90, height - 30, 25):
            line_len = random.randint(int(width * 0.4), int(width * 0.85))
            cv2.line(img, (30, line_y), (30 + line_len, line_y), (60, 60, 60), random.randint(2, 4))
        # Draw barcode/box
        cv2.rectangle(img, (width - 140, height - 90), (width - 30, height - 30), (0, 0, 0), 2)

    elif style == 3:
        # Organic wave / cloud landscape synth
        np.random.seed(style_idx)
        scale = 0.02
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        noise1 = np.sin(x_coords * scale) * np.cos(y_coords * scale)
        noise2 = np.cos(x_coords * scale * 2) * np.sin(y_coords * scale * 2)
        combined = ((noise1 + noise2 + 2) / 4 * 255).astype(np.uint8)
        img[:, :, 0] = combined
        img[:, :, 1] = 255 - combined
        img[:, :, 2] = np.roll(combined, 50, axis=0)
        cv2.putText(img, "Natural Surface", (int(width * 0.05), int(height * 0.92)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    elif style == 4:
        # PCB / Industrial Object Circuit Board Simulation
        img.fill(20) # Dark green / dark background
        img[:, :, 1] = 90
        # Draw circuit traces
        for t in range(12):
            y_pos = random.randint(20, height - 20)
            cv2.line(img, (0, y_pos), (width, y_pos), (0, 215, 255), 2)
            cv2.circle(img, (random.randint(50, width-50), y_pos), 6, (0, 255, 255), -1)
        # Metallic IC chip center
        cv2.rectangle(img, (width//4, height//4), (3*width//4, 3*height//4), (80, 80, 80), -1)
        cv2.rectangle(img, (width//4, height//4), (3*width//4, 3*height//4), (200, 200, 200), 2)
        cv2.putText(img, "CHIP-V2", (width//4 + 15, height//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    else:
        # Multi-color scenery (Sky, Ground, Sun, Mountains)
        cv2.rectangle(img, (0, 0), (width, int(height * 0.55)), (235, 206, 135), -1) # Sky
        cv2.rectangle(img, (0, int(height * 0.55)), (width, height), (34, 139, 34), -1) # Ground
        cv2.circle(img, (int(width * 0.75), int(height * 0.2)), int(min(width, height) * 0.12), (0, 215, 255), -1) # Sun
        # Triangular mountain
        pts = np.array([[int(width * 0.1), int(height * 0.55)], [int(width * 0.4), int(height * 0.25)], [int(width * 0.7), int(height * 0.55)]], np.int32)
        cv2.fillPoly(img, [pts], (100, 100, 100))
        cv2.putText(img, "4K Landscape", (30, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return img


def apply_blur(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply Gaussian blur OR directional linear motion blur to simulate camera shake."""
    if random.choice([True, False]):
        # Directional motion blur
        length = 15 if severity == "low" else (29 if severity == "medium" else 45)
        angle = random.uniform(0, 180)
        kernel = np.zeros((length, length), dtype=np.float32)
        cx, cy = length // 2, length // 2
        rad = math.radians(angle)
        dx, dy = math.cos(rad), math.sin(rad)
        for i in range(-cx, cx + 1):
            x = int(round(cx + i * dx))
            y = int(round(cy + i * dy))
            if 0 <= x < length and 0 <= y < length:
                kernel[y, x] = 1.0
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel)
    else:
        # Isotropic Gaussian blur
        ksize = 11 if severity == "low" else (23 if severity == "medium" else 37)
        return cv2.GaussianBlur(img, (ksize, ksize), 0)


def apply_underexposure(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply low brightness factor + directional gradient shadow / vignetting."""
    factor = 0.45 if severity == "low" else (0.25 if severity == "medium" else 0.12)
    darkened = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    
    # Apply non-uniform directional shadow gradient
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    grad = (X / w) * 0.5 + 0.5 # 0.5 to 1.0 multiplier
    grad = np.dstack([grad]*3)
    return np.clip(darkened.astype(np.float32) * grad, 0, 255).astype(np.uint8)


def apply_overexposure(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply high brightness multiplier + radial glare / highlight clipping."""
    factor = 1.6 if severity == "low" else (2.3 if severity == "medium" else 3.1)
    brightened = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    
    # Add radial glare spot in center/corner
    h, w = img.shape[:2]
    cy, cx = random.randint(int(h*0.2), int(h*0.8)), random.randint(int(w*0.2), int(w*0.8))
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    max_r = min(h, w) * 0.4
    glare = np.clip(1.0 - (dist / max_r), 0, 1.0) * 120
    glare_3d = np.dstack([glare]*3)
    
    return np.clip(brightened.astype(np.float32) + glare_3d, 0, 255).astype(np.uint8)


def apply_noise(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply realistic Poisson-Gaussian sensor noise + chromatic color noise."""
    sigma = 22 if severity == "low" else (48 if severity == "medium" else 80)
    
    # Additive Gaussian thermal noise
    gauss = np.random.normal(0, sigma, img.shape).astype(np.float32)
    
    # Independent per-channel chromatic noise
    chroma = np.random.normal(0, sigma * 0.3, img.shape).astype(np.float32)
    
    noisy = np.clip(img.astype(np.float32) + gauss + chroma, 0, 255).astype(np.uint8)
    return noisy


def apply_corruption(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply severe JPEG compression artifacts + block shifting & pixel dropouts."""
    quality = 14 if severity == "low" else (7 if severity == "medium" else 3)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode('.jpg', img, encode_param)
    dec = cv2.imdecode(enc, 1)
    
    # Add random block dropouts and horizontal tear artifacts
    h, w = dec.shape[:2]
    if severity in ("medium", "high"):
        # Tear lines
        num_tears = random.randint(1, 4)
        for _ in range(num_tears):
            y_start = random.randint(0, h - 20)
            height_tear = random.randint(4, 16)
            shift = random.randint(-30, 30)
            dec[y_start:y_start+height_tear, :] = np.roll(dec[y_start:y_start+height_tear, :], shift, axis=1)
            
        # Random corrupt pixels
        num_drops = int(h * w * 0.04)
        for _ in range(num_drops):
            rx, ry = random.randint(0, w-1), random.randint(0, h-1)
            dec[ry, rx] = random.choice([0, 255])
            
    return dec


def apply_defect(img: np.ndarray, severity: str) -> np.ndarray:
    """Apply realistic physical flaws: dust specks, water droplets, anti-aliased scratches, dead pixels."""
    out = img.copy()
    h, w = out.shape[:2]
    num_defects = 2 if severity == "low" else (4 if severity == "medium" else 8)
    
    for _ in range(num_defects):
        defect_type = random.choice(["scratch", "dust_spot", "blotch", "dead_pixels"])
        
        if defect_type == "scratch":
            pt1 = (random.randint(10, w-10), random.randint(10, h-10))
            pt2 = (random.randint(10, w-10), random.randint(10, h-10))
            color = random.choice([(0, 0, 0), (255, 255, 255), (10, 10, 10)])
            cv2.line(out, pt1, pt2, color, random.randint(2, 6), cv2.LINE_AA)
            
        elif defect_type == "dust_spot":
            # Translucent dust spot (dark soft circle)
            cx, cy = random.randint(30, w-30), random.randint(30, h-30)
            r = random.randint(8, 25)
            overlay = out.copy()
            cv2.circle(overlay, (cx, cy), r, (30, 30, 30), -1)
            cv2.addWeighted(overlay, 0.4, out, 0.6, 0, out)
            
        elif defect_type == "blotch":
            cx, cy = random.randint(40, w-40), random.randint(40, h-40)
            r = random.randint(15, 40)
            cv2.circle(out, (cx, cy), r, (15, 15, 15), -1)
            
        else: # dead pixels / cluster
            rx, ry = random.randint(0, w-35), random.randint(0, h-35)
            cv2.rectangle(out, (rx, ry), (rx+20, ry+20), (255, 0, 255), -1)
            
    return out


def generate_dataset(num_samples_per_category: int = 200):
    print(f"Generating enhanced realistic hybrid dataset: {num_samples_per_category} samples per category...")
    
    categories = [
        ("clean", "none", "ACCEPTABLE"),
        ("blur", "low", "DEGRADED"),
        ("blur", "medium", "DEGRADED"),
        ("blur", "high", "DEFECTIVE"),
        ("underexposure", "low", "DEGRADED"),
        ("underexposure", "high", "DEFECTIVE"),
        ("overexposure", "low", "DEGRADED"),
        ("overexposure", "high", "DEFECTIVE"),
        ("noise", "low", "DEGRADED"),
        ("noise", "high", "DEFECTIVE"),
        ("corruption", "medium", "DEFECTIVE"),
        ("defect", "medium", "DEFECTIVE")
    ]

    # Diverse multi-resolution dimensions
    resolutions = [(512, 512), (640, 480), (800, 600), (512, 384)]

    records = []
    sample_id = 0

    for cat_idx, (issue_type, severity, quality_label) in enumerate(categories):
        for i in range(num_samples_per_category):
            sample_id += 1
            w, h = resolutions[i % len(resolutions)]
            base_img = create_base_clean_image(width=w, height=h, style_idx=i)
            
            if issue_type == "clean":
                processed = base_img.copy()
            elif issue_type == "blur":
                processed = apply_blur(base_img, severity)
            elif issue_type == "underexposure":
                processed = apply_underexposure(base_img, severity)
            elif issue_type == "overexposure":
                processed = apply_overexposure(base_img, severity)
            elif issue_type == "noise":
                processed = apply_noise(base_img, severity)
            elif issue_type == "corruption":
                processed = apply_corruption(base_img, severity)
            elif issue_type == "defect":
                processed = apply_defect(base_img, severity)
            else:
                processed = base_img.copy()

            filename = f"img_{sample_id:04d}_{issue_type}_{severity}.jpg"
            filepath = IMAGES_DIR / filename
            cv2.imwrite(str(filepath), processed)

            records.append({
                "filename": filename,
                "filepath": str(filepath),
                "issue_type": issue_type,
                "severity": severity,
                "quality_label": quality_label
            })

    # Write metadata CSV
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "filepath", "issue_type", "severity", "quality_label"])
        writer.writeheader()
        writer.writerows(records)

    print(f"Dataset successfully created! Total images: {len(records)} saved to {IMAGES_DIR}")
    return len(records)


if __name__ == "__main__":
    generate_dataset()
