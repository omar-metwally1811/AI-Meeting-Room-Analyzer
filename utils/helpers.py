"""
helpers.py — Shared utility functions used across modules.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime


def load_image(path: str) -> Tuple[Optional[np.ndarray], str]:
    """
    Load an image from disk. Returns (image_bgr, error_msg).
    error_msg is empty string on success.
    """
    p = Path(path)
    if not p.exists():
        return None, f"File not found: {path}"
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}:
        return None, f"Unsupported file format: {p.suffix}"

    img = cv2.imread(str(p))
    if img is None:
        return None, f"cv2.imread failed to decode: {path}"
    return img, ""


def save_image(image: np.ndarray, path: str, quality: int = 92) -> str:
    """Save BGR numpy array to disk. Returns the written path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        cv2.imwrite(str(p), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(p), image)
    return str(p)


def timestamp_filename(base: str, ext: str) -> str:
    """Generate a filename with timestamp, e.g. 'report_20250101_120000.pdf'."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base}_{ts}.{ext.lstrip('.')}"


def resize_for_display(image: np.ndarray, max_dim: int = 900) -> np.ndarray:
    """Proportional resize for display (never upscales)."""
    h, w = image.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image


def draw_legend(image: np.ndarray, entries: dict) -> np.ndarray:
    """
    Overlay a colour legend box.
    entries: {label: (B, G, R)} colour dict.
    """
    overlay = image.copy()
    x0, y0 = 10, image.shape[0] - len(entries) * 22 - 16
    box_h   = len(entries) * 22 + 10
    cv2.rectangle(overlay, (x0, y0), (x0 + 180, y0 + box_h), (20, 20, 20), -1)
    cv2.rectangle(overlay, (x0, y0), (x0 + 180, y0 + box_h), (100, 100, 100), 1)

    for i, (label, color) in enumerate(entries.items()):
        ly = y0 + 10 + i * 22
        cv2.rectangle(overlay, (x0 + 6, ly), (x0 + 18, ly + 12), color, -1)
        cv2.putText(overlay, label, (x0 + 24, ly + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
    return overlay


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"
