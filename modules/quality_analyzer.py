"""
quality_analyzer.py — Image quality analysis.

Evaluates:
  • Sharpness / blur (Laplacian variance)
  • Brightness (mean luminance)
  • Contrast (std-dev of luminance)
  • Shadows (fraction of dark pixels)
  • Window glare (fraction of over-saturated pixels)
  • Colour balance
  • Symmetry (horizontal mirror SSIM)
  • Noise level (estimated from high-frequency residuals)
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple
from skimage.metrics import structural_similarity as ssim

from config import QUALITY


@dataclass
class QualityMetrics:
    # Raw scores (0–100 scale unless noted)
    sharpness_score:   float   # higher = sharper
    brightness_score:  float   # 0=very dark, 100=very bright
    contrast_score:    float
    shadow_score:      float   # 0=heavy shadows, 100=well-lit
    glare_score:       float   # 0=heavy glare, 100=no glare
    symmetry_score:    float   # 0–100
    noise_score:       float   # higher = less noisy
    colour_balance:    float   # 0–100 (deviation from neutral white)

    # Derived boolean flags
    is_blurry:         bool
    is_dark:           bool
    is_overexposed:    bool
    has_heavy_shadows: bool
    has_glare:         bool

    # Human-readable issue list
    issues:            list = field(default_factory=list)
    strengths:         list = field(default_factory=list)

    # Overall quality composite (0–100)
    overall:           float = 0.0

    def __post_init__(self):
        self.overall = self._compute_overall()
        self._collect_labels()

    def _compute_overall(self) -> float:
        weights = {
            "sharpness_score":  0.30,
            "brightness_score": 0.20,
            "contrast_score":   0.15,
            "shadow_score":     0.10,
            "glare_score":      0.10,
            "symmetry_score":   0.05,
            "noise_score":      0.10,
        }
        total = sum(getattr(self, k) * w for k, w in weights.items())
        return round(min(max(total, 0), 100), 1)

    def _collect_labels(self):
        if self.sharpness_score >= 70:
            self.strengths.append("Image is sharp and in focus.")
        if self.is_blurry:
            self.issues.append("Image appears blurry — sharpness is low.")
        if self.brightness_score >= 60 and not self.is_dark and not self.is_overexposed:
            self.strengths.append("Lighting level is good.")
        if self.is_dark:
            self.issues.append("Image is underexposed / poorly lit.")
        if self.is_overexposed:
            self.issues.append("Image is overexposed — details may be washed out.")
        if self.has_heavy_shadows:
            self.issues.append("Heavy shadows detected in the room.")
        if self.has_glare:
            self.issues.append("Window glare / bright spots detected.")
        if self.contrast_score >= 60:
            self.strengths.append("Good contrast — objects are clearly distinguishable.")
        if self.contrast_score < 30:
            self.issues.append("Low contrast — objects may be hard to distinguish.")
        if self.noise_score < 40:
            self.issues.append("Significant image noise detected.")


class ImageQualityAnalyzer:

    def __init__(self, cfg: dict = QUALITY):
        self.cfg = cfg

    def analyze(self, image: np.ndarray) -> QualityMetrics:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        sharpness  = self._sharpness(gray)
        brightness = self._brightness(gray)
        contrast   = self._contrast(gray)
        shadow     = self._shadow(gray)
        glare      = self._glare(hsv)
        symmetry   = self._symmetry(gray)
        noise      = self._noise(gray)
        colour_bal = self._colour_balance(image)

        return QualityMetrics(
            sharpness_score   = sharpness,
            brightness_score  = brightness,
            contrast_score    = contrast,
            shadow_score      = shadow,
            glare_score       = glare,
            symmetry_score    = symmetry,
            noise_score       = noise,
            colour_balance    = colour_bal,
            is_blurry         = sharpness < 40,
            is_dark           = brightness < 30,
            is_overexposed    = brightness > 85,
            has_heavy_shadows = shadow < 40,
            has_glare         = glare < 50,
        )

    # ── Metrics ───────────────────────────────────────────────────────────────

    def _sharpness(self, gray: np.ndarray) -> float:
        """Laplacian variance → 0-100 score."""
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        # Empirically, values >500 are very sharp; clamp to 0–100
        score = min(lap_var / 5.0, 100.0)
        return round(score, 1)

    def _brightness(self, gray: np.ndarray) -> float:
        """Mean pixel intensity → 0-100 score."""
        mean = float(gray.mean())
        return round((mean / 255.0) * 100, 1)

    def _contrast(self, gray: np.ndarray) -> float:
        """Standard deviation of luminance → 0-100 score."""
        std = float(gray.std())
        return round(min(std / 80.0 * 100, 100), 1)

    def _shadow(self, gray: np.ndarray) -> float:
        """
        Fraction of 'dark' pixels (< 50/255).
        High fraction → low score.
        """
        dark_frac = float((gray < 50).sum()) / gray.size
        # If >25 % dark → heavy shadows → score < 40
        score = max(0, 100 - dark_frac * 400)
        return round(score, 1)

    def _glare(self, hsv: np.ndarray) -> float:
        """
        Fraction of pixels with very high value (V > 245).
        High fraction → glare → low score.
        """
        v = hsv[:, :, 2]
        bright_frac = float((v > 245).sum()) / v.size
        score = max(0, 100 - bright_frac * 2000)
        return round(score, 1)

    def _symmetry(self, gray: np.ndarray) -> float:
        """SSIM between image and its horizontal mirror."""
        flipped = cv2.flip(gray, 1)
        score_val, _ = ssim(gray, flipped, full=True)
        # Map [-1, 1] → [0, 100]
        return round((score_val + 1) / 2 * 100, 1)

    def _noise(self, gray: np.ndarray) -> float:
        """
        Estimate noise by comparing the image against a Gaussian-blurred version.
        High residual → high noise → low score.
        """
        blurred  = cv2.GaussianBlur(gray, (5, 5), 0)
        residual = cv2.absdiff(gray, blurred)
        noise_mean = float(residual.mean())
        score    = max(0, 100 - noise_mean * 10)
        return round(score, 1)

    def _colour_balance(self, image: np.ndarray) -> float:
        """
        Measure deviation from perfect grey-world assumption.
        All channels equal → 100.  Large deviation → lower score.
        """
        means = [float(image[:, :, c].mean()) for c in range(3)]
        overall_mean = sum(means) / 3
        if overall_mean == 0:
            return 0.0
        deviations = [abs(m - overall_mean) / overall_mean for m in means]
        avg_dev = sum(deviations) / 3
        score   = max(0, 100 - avg_dev * 200)
        return round(score, 1)

    # ── Visualisation ─────────────────────────────────────────────────────────

    def quality_overlay(self, image: np.ndarray, metrics: QualityMetrics) -> np.ndarray:
        """Draw a quality metrics panel on the top-right of the image."""
        overlay = image.copy()
        h, w    = overlay.shape[:2]
        panel_w = 260
        panel_h = 220
        x0 = w - panel_w - 10
        y0 = 10

        # Semi-transparent background
        sub    = overlay[y0:y0 + panel_h, x0:x0 + panel_w]
        black  = np.zeros_like(sub)
        cv2.addWeighted(black, 0.55, sub, 0.45, 0, sub)
        overlay[y0:y0 + panel_h, x0:x0 + panel_w] = sub

        entries = [
            ("Sharpness",   metrics.sharpness_score),
            ("Brightness",  metrics.brightness_score),
            ("Contrast",    metrics.contrast_score),
            ("Shadow",      metrics.shadow_score),
            ("Glare",       metrics.glare_score),
            ("Symmetry",    metrics.symmetry_score),
            ("Noise",       metrics.noise_score),
            ("Overall",     metrics.overall),
        ]
        cv2.putText(overlay, "Image Quality", (x0 + 8, y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

        for i, (name, val) in enumerate(entries):
            y = y0 + 36 + i * 22
            color = (0, 220, 80) if val >= 70 else (0, 200, 255) if val >= 40 else (0, 80, 220)
            cv2.putText(overlay, f"{name:<12} {val:5.1f}", (x0 + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        return overlay
