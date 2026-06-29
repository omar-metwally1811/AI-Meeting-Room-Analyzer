"""
scene_analyzer.py — High-level spatial and layout understanding.

Given detection results, this module estimates:
  • Seating arrangement  (theatre, classroom, U-shape, boardroom, scattered)
  • Audience orientation (front-facing, circular, mixed)
  • Walking / aisle space
  • Speaker / presenter position
  • Screen visibility coverage
  • Estimated room capacity
  • Dominant room type (business meeting, lecture, workshop, …)
"""

import math
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any

from modules.detector import DetectionResult, DetectedObject
from config import SCENE


# ── Seating arrangements ──────────────────────────────────────────────────────
ARRANGEMENTS = [
    "theatre",       # rows, all facing same direction
    "classroom",     # rows + tables, facing front
    "boardroom",     # rectangular table, chairs around perimeter
    "u-shape",       # chairs form a U around open space
    "circular",      # chairs in circle / oval
    "scattered",     # no clear pattern
    "lecture_hall",  # tiered rows
    "unknown",
]

ROOM_TYPES = [
    "Business Meeting",
    "Medical Conference",
    "Classroom / Lecture",
    "Workshop / Training",
    "Interview Room",
    "Presentation Room",
    "Seminar Room",
    "Unknown",
]


@dataclass
class SceneAnalysis:
    seating_arrangement:  str
    audience_orientation: str
    walking_space:        str     # "ample", "moderate", "limited"
    speaker_position:     str     # "front-centre", "side", "rear", "absent"
    screen_visibility:    str     # "excellent", "good", "limited", "absent"
    estimated_capacity:   int
    people_count:         int
    chair_count:          int
    table_count:          int
    occupancy_pct:        float   # 0–100
    room_type_scores:     Dict[str, float] = field(default_factory=dict)
    best_room_type:       str = "Unknown"
    spatial_zones:        Dict[str, Any] = field(default_factory=dict)
    notes:                List[str] = field(default_factory=list)


class SceneAnalyzer:

    def __init__(self, cfg: dict = SCENE):
        self.cfg = cfg

    def analyze(self, det: DetectionResult) -> SceneAnalysis:
        h, w = det.image_shape[:2]
        img_area = h * w

        chairs   = det.get("chair")
        tables   = det.get("table")
        people   = det.get("person")
        screens  = det.get("screen") + det.get("whiteboard") + det.get("tv")
        podiums  = det.get("podium")
        doors    = det.get("door")
        windows  = det.get("window")

        chair_count  = len(chairs)
        table_count  = len(tables)
        people_count = len(people)

        arrangement  = self._classify_arrangement(chairs, tables, h, w)
        orientation  = self._classify_orientation(chairs, screens, h, w)
        walking      = self._estimate_walking_space(chairs, tables, img_area)
        speaker_pos  = self._locate_speaker(people, screens, h, w)
        visibility   = self._assess_visibility(chairs, screens, h, w)
        capacity     = self._estimate_capacity(chairs, img_area, arrangement)
        occ_pct      = (people_count / max(capacity, 1)) * 100

        zones = self._compute_zones(chairs, tables, screens, people, h, w)

        room_scores = self._score_room_types(
            det, arrangement, chair_count, table_count, screens, podiums
        )
        best_type = max(room_scores, key=room_scores.get)

        notes = self._generate_notes(
            arrangement, orientation, walking, visibility, occ_pct, screens, doors
        )

        return SceneAnalysis(
            seating_arrangement  = arrangement,
            audience_orientation = orientation,
            walking_space        = walking,
            speaker_position     = speaker_pos,
            screen_visibility    = visibility,
            estimated_capacity   = capacity,
            people_count         = people_count,
            chair_count          = chair_count,
            table_count          = table_count,
            occupancy_pct        = round(occ_pct, 1),
            room_type_scores     = room_scores,
            best_room_type       = best_type,
            spatial_zones        = zones,
            notes                = notes,
        )

    # ── Arrangement ───────────────────────────────────────────────────────────

    def _classify_arrangement(
        self,
        chairs: List[DetectedObject],
        tables: List[DetectedObject],
        h: int, w: int,
    ) -> str:
        if len(chairs) < 2:
            return "unknown"

        centers = np.array([c.center for c in chairs], dtype=float)
        # Normalise to [0,1]
        centers[:, 0] /= w
        centers[:, 1] /= h

        xs = centers[:, 0]
        ys = centers[:, 1]

        x_std = float(xs.std())
        y_std = float(ys.std())
        n_rows = self._count_rows(ys)

        # Boardroom: chairs arranged around perimeter (high x-spread AND y-spread)
        if x_std > 0.25 and y_std > 0.25 and len(tables) >= 1:
            return "boardroom"

        # Theatre / Classroom: multiple clear rows
        if n_rows >= 3:
            return "theatre" if len(tables) == 0 else "classroom"

        # U-shape: chairs on 3 sides, open centre
        if self._is_u_shape(centers):
            return "u-shape"

        # Circular
        if self._is_circular(centers):
            return "circular"

        return "scattered"

    def _count_rows(self, ys: np.ndarray, tolerance: float = 0.08) -> int:
        """Cluster y-coordinates to count horizontal rows."""
        if len(ys) == 0:
            return 0
        ys_sorted = np.sort(ys)
        rows = 1
        for i in range(1, len(ys_sorted)):
            if ys_sorted[i] - ys_sorted[i - 1] > tolerance:
                rows += 1
        return rows

    def _is_u_shape(self, centers: np.ndarray) -> bool:
        """Check if chairs form a U by testing that the centre area is sparse."""
        if len(centers) < 4:
            return False
        mx, my = centers[:, 0].mean(), centers[:, 1].mean()
        # Count chairs near centre
        dists = np.sqrt((centers[:, 0] - mx) ** 2 + (centers[:, 1] - my) ** 2)
        near_centre = (dists < 0.15).sum()
        return near_centre < len(centers) * 0.2

    def _is_circular(self, centers: np.ndarray) -> bool:
        if len(centers) < 4:
            return False
        cx, cy = centers[:, 0].mean(), centers[:, 1].mean()
        dists   = np.sqrt((centers[:, 0] - cx) ** 2 + (centers[:, 1] - cy) ** 2)
        cv_dist = float(dists.std() / (dists.mean() + 1e-6))
        return cv_dist < 0.25

    # ── Orientation ───────────────────────────────────────────────────────────

    def _classify_orientation(
        self, chairs: List[DetectedObject], screens: List[DetectedObject], h: int, w: int
    ) -> str:
        if not screens:
            return "undetermined"
        # Assume chairs all face the nearest screen
        screen_center_y = np.mean([s.center[1] for s in screens]) / h
        if screen_center_y < 0.4:
            return "front-facing"
        elif screen_center_y > 0.7:
            return "rear-facing"
        return "mixed"

    # ── Walking space ─────────────────────────────────────────────────────────

    def _estimate_walking_space(
        self, chairs: List[DetectedObject], tables: List[DetectedObject], img_area: int
    ) -> str:
        occupied_area = sum(o.area for o in chairs + tables)
        ratio = occupied_area / img_area
        if ratio < 0.25:
            return "ample"
        if ratio < 0.45:
            return "moderate"
        return "limited"

    # ── Speaker position ──────────────────────────────────────────────────────

    def _locate_speaker(
        self, people: List[DetectedObject], screens: List[DetectedObject], h: int, w: int
    ) -> str:
        if not people:
            return "absent"
        if not screens:
            # Guess: tallest person
            front_people = [p for p in people if p.center[1] / h < 0.5]
            return "front-centre" if front_people else "rear"
        screen_cx = np.mean([s.center[0] for s in screens]) / w
        for person in people:
            px = person.center[0] / w
            if abs(px - screen_cx) < 0.2:
                return "front-centre"
        return "side"

    # ── Screen visibility ─────────────────────────────────────────────────────

    def _assess_visibility(
        self, chairs: List[DetectedObject], screens: List[DetectedObject], h: int, w: int
    ) -> str:
        if not screens:
            return "absent"
        screen = max(screens, key=lambda s: s.area)
        screen_area_ratio = screen.area / (h * w)
        if screen_area_ratio > 0.08:
            return "excellent"
        if screen_area_ratio > 0.03:
            return "good"
        return "limited"

    # ── Capacity ──────────────────────────────────────────────────────────────

    def _estimate_capacity(self, chairs: List[DetectedObject], img_area: int, arrangement: str) -> int:
        # Detected chairs + ~20 % not visible / partially out of frame
        detected = len(chairs)
        if detected == 0:
            return 0
        # Extrapolate based on arrangement type
        multipliers = {
            "theatre":    1.4,
            "classroom":  1.3,
            "boardroom":  1.1,
            "u-shape":    1.2,
            "circular":   1.1,
            "lecture_hall": 2.0,
            "scattered":  1.2,
            "unknown":    1.1,
        }
        mult = multipliers.get(arrangement, 1.2)
        return max(1, round(detected * mult))

    # ── Spatial zones ─────────────────────────────────────────────────────────

    def _compute_zones(self, chairs, tables, screens, people, h, w) -> Dict[str, Any]:
        """Divide image into 3×3 grid and report object density per zone."""
        zones: Dict[str, int] = {}
        all_objects = chairs + tables + screens + people
        for obj in all_objects:
            cx, cy = obj.center
            row = int(cy / h * 3)
            col = int(cx / w * 3)
            row = min(row, 2)
            col = min(col, 2)
            key = f"zone_{row}_{col}"
            zones[key] = zones.get(key, 0) + 1
        return zones

    # ── Room type scoring ─────────────────────────────────────────────────────

    def _score_room_types(
        self, det: DetectionResult, arrangement: str,
        chairs: int, tables: int,
        screens: List, podiums: List,
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {rt: 0.0 for rt in ROOM_TYPES}

        has_screen  = len(screens) > 0
        has_podium  = len(podiums) > 0
        has_many_chairs = chairs > 8

        if arrangement in ("boardroom", "u-shape") and tables > 0:
            scores["Business Meeting"] += 40
        if arrangement in ("theatre", "classroom") or has_many_chairs:
            scores["Classroom / Lecture"] += 35
        if has_podium:
            scores["Classroom / Lecture"] += 20
            scores["Presentation Room"]   += 25
        if has_screen:
            scores["Presentation Room"] += 20
            scores["Business Meeting"]  += 10
        if chairs <= 4 and tables <= 1:
            scores["Interview Room"] += 30
        if det.present("whiteboard"):
            scores["Workshop / Training"] += 25
            scores["Classroom / Lecture"] += 15
        if det.present("laptop") and chairs < 8:
            scores["Workshop / Training"] += 20

        # Normalise to 0–100
        total = sum(scores.values()) or 1
        for k in scores:
            scores[k] = round(scores[k] / total * 100, 1)
        return scores

    # ── Notes ─────────────────────────────────────────────────────────────────

    def _generate_notes(
        self, arrangement, orientation, walking, visibility, occ_pct, screens, doors
    ) -> List[str]:
        notes = []
        notes.append(f"Seating arrangement detected as '{arrangement}'.")
        notes.append(f"Audience appears to be '{orientation}'.")
        notes.append(f"Walking space is '{walking}'.")
        if visibility == "absent":
            notes.append("No presentation screen or whiteboard detected.")
        else:
            notes.append(f"Screen / board visibility is '{visibility}'.")
        if occ_pct > 80:
            notes.append("Room appears near or at capacity.")
        elif occ_pct < 10:
            notes.append("Room appears largely unoccupied.")
        if not doors:
            notes.append("No door detected — may be out of frame.")
        return notes
