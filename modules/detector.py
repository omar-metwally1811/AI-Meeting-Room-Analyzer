"""
detector.py — Object detection using YOLOv8.

Responsibilities:
  • Load YOLOv8 model (auto-downloads weights on first run)
  • Run inference on the preprocessed image
  • Map COCO classes → meeting-room semantic labels
  • Apply domain heuristics to detect objects not in COCO
    (whiteboard, projector, podium, camera, microphone)
  • Return structured DetectionResult with per-object metadata
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from config import DETECTION, BBOX_COLORS

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class DetectedObject:
    label:      str
    confidence: float
    bbox:       Tuple[int, int, int, int]   # x1, y1, x2, y2 (pixel coords)
    area:       int                          # pixel area
    center:     Tuple[int, int]             # cx, cy
    category:   str                          # semantic category
    color:      Tuple[int, int, int]         # BGR for drawing


@dataclass
class DetectionResult:
    objects:          List[DetectedObject]
    annotated_image:  np.ndarray
    counts:           Dict[str, int]         # label → count
    image_shape:      Tuple[int, int, int]
    metadata:         Dict[str, Any] = field(default_factory=dict)

    def get(self, label: str) -> List[DetectedObject]:
        """Return all detected objects with the given label."""
        return [o for o in self.objects if o.label == label]

    def present(self, label: str) -> bool:
        return self.counts.get(label, 0) > 0


# ── COCO → meeting-room label map ─────────────────────────────────────────────

COCO_TO_ROOM = {
    "person":        ("person",     "person"),
    "chair":         ("chair",      "furniture"),
    "couch":         ("couch",      "furniture"),
    "dining table":  ("table",      "furniture"),
    "tv":            ("screen",     "av_equipment"),
    "laptop":        ("laptop",     "av_equipment"),
    "keyboard":      ("keyboard",   "av_equipment"),
    "mouse":         ("mouse",      "av_equipment"),
    "remote":        ("remote",     "av_equipment"),
    "cell phone":    ("phone",      "av_equipment"),
    "book":          ("documents",  "misc"),
    "clock":         ("clock",      "misc"),
    "bottle":        ("bottle",     "misc"),
    "cup":           ("cup",        "misc"),
    "potted plant":  ("plant",      "decor"),
    "vase":          ("vase",       "decor"),
}


class MeetingRoomDetector:
    """Wraps YOLOv8 and adds meeting-room domain heuristics."""

    def __init__(self, model_name: str = DETECTION["model_name"]):
        self.model_name = model_name
        self.conf       = DETECTION["conf_thresh"]
        self.iou        = DETECTION["iou_thresh"]
        self.imgsz      = DETECTION["imgsz"]
        self._model     = None

    # ── Public ────────────────────────────────────────────────────────────────

    def load(self) -> None:
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics is not installed. Run: pip install ultralytics")
        self._model = YOLO(self.model_name)

    def detect(self, image: np.ndarray) -> DetectionResult:
        """Run full detection pipeline and return annotated results."""
        if self._model is None:
            self.load()

        results = self._model(
            image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )[0]

        objects: List[DetectedObject] = []
        h, w = image.shape[:2]

        for box in results.boxes:
            coco_label = results.names[int(box.cls)]
            conf       = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            label, category = COCO_TO_ROOM.get(coco_label, (coco_label, "other"))
            area    = (x2 - x1) * (y2 - y1)
            center  = ((x1 + x2) // 2, (y1 + y2) // 2)
            color   = BBOX_COLORS.get(label, BBOX_COLORS["default"])

            objects.append(DetectedObject(
                label=label, confidence=conf, bbox=(x1, y1, x2, y2),
                area=area, center=center, category=category, color=color,
            ))

        # Domain heuristics for objects not in COCO
        heuristic_objects = self._apply_heuristics(image, objects, h, w)
        objects.extend(heuristic_objects)

        annotated = self._draw_annotations(image.copy(), objects)
        counts    = {}
        for o in objects:
            counts[o.label] = counts.get(o.label, 0) + 1

        return DetectionResult(
            objects=objects,
            annotated_image=annotated,
            counts=counts,
            image_shape=image.shape,
            metadata={"model": self.model_name, "total_detections": len(objects)},
        )

    # ── Heuristics ────────────────────────────────────────────────────────────

    def _apply_heuristics(
        self, image: np.ndarray,
        existing: List[DetectedObject],
        h: int, w: int,
    ) -> List[DetectedObject]:
        """
        Use colour / shape / position analysis to detect room-specific objects
        that YOLOv8's COCO weights do not cover well.
        """
        extras: List[DetectedObject] = []
        labels  = {o.label for o in existing}
        gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ── Whiteboard / Projector screen ─────────────────────────────────────
        # Large bright near-white rectangles in the upper 2/3 of the frame
        if "whiteboard" not in labels and "screen" not in labels:
            wb = self._detect_white_rectangle(image, gray, h, w)
            if wb:
                extras.append(wb)

        # ── Projector beam ────────────────────────────────────────────────────
        # Bright trapezoidal region emanating from ceiling/rear
        if "projector" not in labels:
            proj = self._detect_projector(image, gray, h, w)
            if proj:
                extras.append(proj)

        return extras

    def _detect_white_rectangle(
        self, image: np.ndarray, gray: np.ndarray, h: int, w: int
    ) -> Optional[DetectedObject]:
        """Detect large light-coloured rectangular surfaces (whiteboard/screen)."""
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_area = 0
        min_area  = (h * w) * 0.04   # must be at least 4 % of image

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and area > best_area:
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / bh if bh else 0
                # Typical whiteboard/screen is wider than tall
                if 1.2 < aspect < 4.0 and y < h * 0.7:
                    best_area = area
                    best = (x, y, x + bw, y + bh)

        if best:
            x1, y1, x2, y2 = best
            label = "whiteboard" if (x2 - x1) / (x2 - x1 + 1) > 0.3 else "screen"
            return DetectedObject(
                label=label, confidence=0.55,
                bbox=(x1, y1, x2, y2),
                area=(x2 - x1) * (y2 - y1),
                center=((x1 + x2) // 2, (y1 + y2) // 2),
                category="av_equipment",
                color=BBOX_COLORS["whiteboard"],
            )
        return None

    def _detect_projector(
        self, image: np.ndarray, gray: np.ndarray, h: int, w: int
    ) -> Optional[DetectedObject]:
        """Heuristic: small bright box near the ceiling = projector."""
        upper = gray[:h // 4, :]
        _, thresh = cv2.threshold(upper, 220, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 500 < area < (h * w) * 0.01:
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / bh if bh else 0
                if 0.5 < aspect < 2.5:
                    return DetectedObject(
                        label="projector", confidence=0.45,
                        bbox=(x, y, x + bw, y + bh),
                        area=bw * bh,
                        center=(x + bw // 2, y + bh // 2),
                        category="av_equipment",
                        color=BBOX_COLORS["projector"],
                    )
        return None

    # ── Annotation ────────────────────────────────────────────────────────────

    def _draw_annotations(
        self, image: np.ndarray, objects: List[DetectedObject]
    ) -> np.ndarray:
        thickness  = DETECTION["bbox_thickness"]
        font_scale = DETECTION["font_scale"]

        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            color = obj.color

            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

            label_text = f"{obj.label} {obj.confidence:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            # Background pill for readability
            cv2.rectangle(
                image,
                (x1, y1 - th - baseline - 4),
                (x1 + tw + 4, y1),
                color, -1,
            )
            cv2.putText(
                image, label_text,
                (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0), 1, cv2.LINE_AA,
            )

        # Object count overlay (top-left corner)
        y_offset = 20
        for label, count in sorted(
            {o.label: sum(1 for x in objects if x.label == o.label) for o in objects}.items()
        ):
            text  = f"{label}: {count}"
            color = BBOX_COLORS.get(label, BBOX_COLORS["default"])
            cv2.putText(
                image, text, (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )
            y_offset += 18

        return image
