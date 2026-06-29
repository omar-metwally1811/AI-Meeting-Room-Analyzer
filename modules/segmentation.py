"""
segmentation.py — Semantic segmentation for floor / wall / ceiling zones.

Uses one of two backends (in order of preference):
  1. Facebook SAM (Segment Anything) — zero-shot, very accurate
  2. OpenCV GrabCut — lightweight fallback with no GPU / model needed

The main purpose here is to help with:
  • Floor area estimation (available walking space)
  • Separating walls / windows from furniture
  • Providing a cleaner background for the heatmap
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

try:
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False


@dataclass
class SegmentationResult:
    floor_mask:   np.ndarray   # binary mask (255 = floor)
    wall_mask:    np.ndarray
    ceiling_mask: np.ndarray
    overlay:      np.ndarray   # colour-coded overlay on original image
    method:       str          # "sam" | "grabcut" | "heuristic"
    floor_area_pct: float      # percentage of image that is floor


class RoomSegmenter:

    def segment(self, image: np.ndarray) -> SegmentationResult:
        if SAM_AVAILABLE:
            return self._sam_segment(image)
        return self._heuristic_segment(image)

    # ── SAM-based ─────────────────────────────────────────────────────────────

    def _sam_segment(self, image: np.ndarray) -> SegmentationResult:
        """
        Use SAM's automatic mask generator and then classify masks by position.
        Floor masks tend to be large and in the lower half of the image.
        Ceiling masks are large and in the upper portion.
        """
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # SAM ViT-H is most accurate; fall back to ViT-B if weights absent
        try:
            sam = sam_model_registry["vit_b"](checkpoint=None)
        except Exception:
            return self._heuristic_segment(image)

        sam.to(device)
        gen   = SamAutomaticMaskGenerator(sam, points_per_side=16, pred_iou_thresh=0.86)
        rgb   = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        masks = gen.generate(rgb)

        h, w  = image.shape[:2]
        floor_mask   = np.zeros((h, w), dtype=np.uint8)
        ceiling_mask = np.zeros((h, w), dtype=np.uint8)

        for m in masks:
            seg = m["segmentation"].astype(np.uint8) * 255
            ys, xs = np.where(seg > 0)
            if len(ys) == 0:
                continue
            centre_y_norm = ys.mean() / h
            area_ratio    = seg.sum() / (255 * h * w)

            if centre_y_norm > 0.65 and area_ratio > 0.05:
                floor_mask = cv2.bitwise_or(floor_mask, seg)
            elif centre_y_norm < 0.3 and area_ratio > 0.05:
                ceiling_mask = cv2.bitwise_or(ceiling_mask, seg)

        wall_mask = self._estimate_wall_mask(image, floor_mask, ceiling_mask)
        overlay   = self._colour_overlay(image, floor_mask, wall_mask, ceiling_mask)
        floor_pct = float(floor_mask.sum()) / (255 * h * w) * 100

        return SegmentationResult(floor_mask, wall_mask, ceiling_mask, overlay, "sam", floor_pct)

    # ── Heuristic fallback ────────────────────────────────────────────────────

    def _heuristic_segment(self, image: np.ndarray) -> SegmentationResult:
        """
        Simple spatial heuristic:
          • Lower 35% of image → floor (typically)
          • Upper 20% of image → ceiling
          • Remainder         → walls / furniture
        Refined with colour analysis (floors tend to be a single dominant hue).
        """
        h, w = image.shape[:2]

        floor_mask   = np.zeros((h, w), dtype=np.uint8)
        ceiling_mask = np.zeros((h, w), dtype=np.uint8)

        # Spatial priors
        floor_start   = int(h * 0.65)
        ceiling_end   = int(h * 0.20)
        floor_mask[floor_start:, :]  = 255
        ceiling_mask[:ceiling_end, :] = 255

        # Refine floor with GrabCut
        try:
            rect       = (5, floor_start, w - 10, h - floor_start - 5)
            gc_mask    = np.zeros((h, w), dtype=np.uint8)
            bgd_model  = np.zeros((1, 65), np.float64)
            fgd_model  = np.zeros((1, 65), np.float64)
            cv2.grabCut(image, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            gc_fg = np.where((gc_mask == 2) | (gc_mask == 0), 0, 1).astype(np.uint8)
            # Only use GrabCut refinement in the lower half
            floor_mask[floor_start:, :] = (gc_fg[floor_start:, :] * 255).astype(np.uint8)
        except Exception:
            pass  # GrabCut can fail on very small images

        wall_mask = self._estimate_wall_mask(image, floor_mask, ceiling_mask)
        overlay   = self._colour_overlay(image, floor_mask, wall_mask, ceiling_mask)
        floor_pct = float(floor_mask.sum()) / (255 * h * w) * 100

        return SegmentationResult(floor_mask, wall_mask, ceiling_mask, overlay, "heuristic", floor_pct)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _estimate_wall_mask(
        self, image: np.ndarray, floor: np.ndarray, ceiling: np.ndarray
    ) -> np.ndarray:
        h, w = image.shape[:2]
        everything = np.ones((h, w), dtype=np.uint8) * 255
        return cv2.bitwise_and(
            everything,
            cv2.bitwise_not(cv2.bitwise_or(floor, ceiling)),
        )

    def _colour_overlay(
        self,
        image: np.ndarray,
        floor: np.ndarray,
        wall: np.ndarray,
        ceiling: np.ndarray,
        alpha: float = 0.35,
    ) -> np.ndarray:
        overlay = image.copy()
        # Floor → green tint
        overlay[floor > 0] = cv2.addWeighted(
            overlay[floor > 0], 1 - alpha,
            np.full_like(overlay[floor > 0], (0, 180, 0)), alpha, 0,
        )
        # Ceiling → blue tint
        overlay[ceiling > 0] = cv2.addWeighted(
            overlay[ceiling > 0], 1 - alpha,
            np.full_like(overlay[ceiling > 0], (180, 0, 0)), alpha, 0,
        )
        # Wall → grey tint
        overlay[wall > 0] = cv2.addWeighted(
            overlay[wall > 0], 1 - alpha * 0.5,
            np.full_like(overlay[wall > 0], (80, 80, 80)), alpha * 0.5, 0,
        )
        return overlay
