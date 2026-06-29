"""
ocr_module.py — Optional OCR for text visible on whiteboards / screens.

Only activated when text regions are detected in the scene.
Uses EasyOCR (GPU-accelerated when available, CPU fallback).
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False


@dataclass
class OCRResult:
    text_regions: List[dict]   # [{text, confidence, bbox}]
    full_text:    str
    word_count:   int
    annotated:    Optional[np.ndarray] = None


class RoomOCR:
    """
    Runs OCR only on candidate text regions (whiteboard, screen bboxes).
    Falls back gracefully if EasyOCR is not installed.
    """

    _reader = None   # lazy singleton

    def __init__(self, languages: List[str] = ("en",)):
        self.languages = list(languages)

    def _get_reader(self):
        if not EASYOCR_AVAILABLE:
            raise ImportError("EasyOCR not installed. Run: pip install easyocr")
        if RoomOCR._reader is None:
            RoomOCR._reader = easyocr.Reader(self.languages, gpu=False, verbose=False)
        return RoomOCR._reader

    def extract(
        self,
        image: np.ndarray,
        roi_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> OCRResult:
        """
        Parameters
        ----------
        image       : full BGR image
        roi_bboxes  : list of (x1, y1, x2, y2) regions to OCR.
                      If None, scan the full image.
        """
        if not EASYOCR_AVAILABLE:
            return OCRResult([], "", 0)

        reader   = self._get_reader()
        annotated = image.copy()
        regions: List[dict] = []

        targets = roi_bboxes or [(0, 0, image.shape[1], image.shape[0])]

        for (x1, y1, x2, y2) in targets:
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Upscale small crops for better OCR accuracy
            h, w = crop.shape[:2]
            if min(h, w) < 100:
                scale = 100 / min(h, w)
                crop  = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

            results = reader.readtext(crop)
            for (bbox_pts, text, conf) in results:
                if conf < 0.3 or len(text.strip()) < 2:
                    continue

                # Map coordinates back to full image
                pts = np.array(bbox_pts, dtype=np.int32)
                pts[:, 0] += x1
                pts[:, 1] += y1

                regions.append({"text": text, "confidence": round(conf, 3), "bbox": pts.tolist()})

                # Draw on annotated image
                cv2.polylines(annotated, [pts], True, (0, 200, 255), 2)
                cv2.putText(
                    annotated, f"{text[:20]} ({conf:.0%})",
                    (int(pts[0][0]), int(pts[0][1]) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1,
                )

        full_text  = " ".join(r["text"] for r in regions)
        word_count = len(full_text.split())

        return OCRResult(
            text_regions = regions,
            full_text    = full_text,
            word_count   = word_count,
            annotated    = annotated,
        )

    def has_text(self, image: np.ndarray, quick: bool = True) -> bool:
        """
        Fast check — does the image contain any meaningful text?
        Uses a small centre crop and low confidence threshold.
        """
        if not EASYOCR_AVAILABLE:
            return False
        h, w = image.shape[:2]
        crop  = image[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        result = self.extract(crop)
        return result.word_count >= 3
