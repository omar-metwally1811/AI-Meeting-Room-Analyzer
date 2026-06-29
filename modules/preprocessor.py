"""
preprocessor.py — Traditional image processing pipeline.

Pipeline order:
  1. Resize to standard resolution
  2. Noise reduction (Non-local Means)
  3. Brightness normalisation
  4. Contrast enhancement (CLAHE)
  5. Edge detection (Canny)
  6. Perspective correction (optional, if strong skew detected)

All methods return both the processed image AND a dict of metadata / metrics
so downstream modules can query what was done.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, Optional
from config import PREPROCESS


@dataclass
class PreprocessResult:
    original:        np.ndarray
    resized:         np.ndarray
    denoised:        np.ndarray
    normalized:      np.ndarray
    enhanced:        np.ndarray          # CLAHE output — main analysis image
    edges:           np.ndarray          # Canny edge map
    corrected:       Optional[np.ndarray]  # perspective-corrected, or None
    final:           np.ndarray          # the image every other module uses
    scale_factor:    float               # original_width / resized_width
    metadata:        Dict[str, Any] = field(default_factory=dict)


class ImagePreprocessor:
    """Applies the full preprocessing pipeline to a single room image."""

    def __init__(self, cfg: dict = PREPROCESS):
        self.cfg = cfg

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self, image: np.ndarray) -> PreprocessResult:
        """
        Execute the complete pipeline and return a PreprocessResult.

        Parameters
        ----------
        image : np.ndarray
            BGR image as loaded by cv2.imread.
        """
        original  = image.copy()
        meta: Dict[str, Any] = {}

        resized, scale = self._resize(original)
        meta["scale_factor"]     = scale
        meta["original_shape"]   = original.shape
        meta["resized_shape"]    = resized.shape

        denoised    = self._denoise(resized)
        normalized  = self._normalize_brightness(denoised)
        enhanced    = self._enhance_contrast(normalized)
        meta["mean_brightness_before"] = float(cv2.mean(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))[0])
        meta["mean_brightness_after"]  = float(cv2.mean(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))[0])

        edges       = self._detect_edges(enhanced)
        corrected, skew_angle = self._perspective_correct(enhanced, edges)
        meta["perspective_skew_deg"] = skew_angle

        final = corrected if corrected is not None else enhanced

        return PreprocessResult(
            original=original,
            resized=resized,
            denoised=denoised,
            normalized=normalized,
            enhanced=enhanced,
            edges=edges,
            corrected=corrected,
            final=final,
            scale_factor=scale,
            metadata=meta,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _resize(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        """Downscale only — never upscale small images."""
        h, w = img.shape[:2]
        max_w = self.cfg["target_width"]
        max_h = self.cfg["target_height"]
        scale = min(max_w / w, max_h / h, 1.0)   # 1.0 → never upscale
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return img, scale

    def _denoise(self, img: np.ndarray) -> np.ndarray:
        """Non-local means denoising (colour-preserving)."""
        h = self.cfg["denoise_h"]
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)

    def _normalize_brightness(self, img: np.ndarray) -> np.ndarray:
        """
        Stretch the histogram so the mean luminance lands around 128.
        Uses YCrCb colour space to touch only the luminance channel.
        """
        ycrcb  = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_eq   = cv2.equalizeHist(y)
        # Blend: 60% equalised + 40% original to avoid over-processing
        y_norm = cv2.addWeighted(y_eq, 0.5, y, 0.5, 0)
        merged = cv2.merge([y_norm, cr, cb])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        """CLAHE applied per-channel in LAB colour space."""
        clip  = self.cfg["clahe_clip"]
        grid  = self.cfg["clahe_grid"]
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
        lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = clahe.apply(l)
        merged  = cv2.merge([l_clahe, a, b])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def _detect_edges(self, img: np.ndarray) -> np.ndarray:
        """Canny edge detection on the luminance channel."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.Canny(blur, self.cfg["canny_low"], self.cfg["canny_high"])

    def _perspective_correct(
        self, img: np.ndarray, edges: np.ndarray
    ) -> Tuple[Optional[np.ndarray], float]:
        """
        Detect dominant line angle via Hough transform.
        If the image appears significantly rotated (> 5°), apply a
        deskewing affine warp and return the corrected image.
        Returns (corrected_or_None, skew_angle_degrees).
        """
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=80,
            minLineLength=100, maxLineGap=10
        )
        if lines is None:
            return None, 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 != 0:
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                angles.append(angle)

        if not angles:
            return None, 0.0

        median_angle = float(np.median(angles))
        # Only correct if skew is noticeable but not extreme
        if abs(median_angle) < 5.0 or abs(median_angle) > 45.0:
            return None, median_angle

        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
        corrected = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return corrected, median_angle
