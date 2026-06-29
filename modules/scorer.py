"""
scorer.py — Professional meeting room assessment scoring.

Each dimension produces a 0–100 score, 0–5 star rating, letter grade,
and a data-driven explanation that references actual detected objects,
measured values, and specific findings from the image.
"""

from dataclasses import dataclass, field
from typing import Dict, List
import math

from modules.detector import DetectionResult
from modules.quality_analyzer import QualityMetrics
from modules.scene_analyzer import SceneAnalysis
from modules.vlm_analyzer import VLMAnalysis


@dataclass
class DimensionScore:
    name:        str
    score:       float
    stars:       int
    grade:       str
    explanation: str
    sub_factors: Dict[str, float] = field(default_factory=dict)

    def star_str(self) -> str:
        return "⭐" * self.stars + "☆" * (5 - self.stars)


@dataclass
class AssessmentReport:
    scores:        Dict[str, DimensionScore]
    overall_score: float
    overall_stars: int
    overall_grade: str
    strengths:     List[str]
    weaknesses:    List[str]
    best_use_case: str


def _stars(s): return min(5, max(0, math.ceil(s / 20)))
def _grade(s):
    if s >= 90: return "A+"
    if s >= 80: return "A"
    if s >= 70: return "B"
    if s >= 60: return "C"
    if s >= 50: return "D"
    return "F"


class MeetingRoomScorer:

    def score(
        self,
        det:     DetectionResult,
        quality: QualityMetrics,
        scene:   SceneAnalysis,
        vlm:     "VLMAnalysis | None" = None,
    ) -> AssessmentReport:

        dims: Dict[str, DimensionScore] = {}
        dims["comfort"]                 = self._comfort(det, scene, quality, vlm)
        dims["presentation_quality"]    = self._presentation_quality(det, scene, quality)
        dims["visibility"]              = self._visibility(det, scene, quality)
        dims["organization"]            = self._organization(det, scene)
        dims["accessibility"]           = self._accessibility(det, scene)
        dims["cleanliness"]             = self._cleanliness(det, scene)
        dims["professional_appearance"] = self._professional_appearance(det, quality)
        dims["meeting_readiness"]       = self._meeting_readiness(det, scene, quality)

        weights = {
            "comfort": 0.15, "presentation_quality": 0.20,
            "visibility": 0.15, "organization": 0.15,
            "accessibility": 0.10, "cleanliness": 0.10,
            "professional_appearance": 0.10, "meeting_readiness": 0.05,
        }
        overall = round(sum(dims[k].score * w for k, w in weights.items()), 1)

        return AssessmentReport(
            scores        = dims,
            overall_score = overall,
            overall_stars = _stars(overall),
            overall_grade = _grade(overall),
            strengths     = [d.explanation for d in dims.values() if d.score >= 70],
            weaknesses    = [d.explanation for d in dims.values() if d.score < 50],
            best_use_case = scene.best_room_type,
        )

    # ── 1. Comfort ────────────────────────────────────────────────────────────

    def _comfort(self, det, scene, quality, vlm=None) -> DimensionScore:
        ws_score  = {"ample": 90, "moderate": 65, "limited": 30}.get(scene.walking_space, 50)
        occ_score = 90 if scene.occupancy_pct < 70 else 60 if scene.occupancy_pct < 90 else 30
        light_score = quality.brightness_score if not quality.is_dark else 20
        shadow_score = quality.shadow_score
        cv_score = round((ws_score + occ_score + light_score + shadow_score) / 4, 1)
        if vlm and vlm.available:
            score = round(cv_score * 0.6 + vlm.ergonomic_comfort_score * 0.4, 1)
        else:
            score = cv_score

        parts = []
        parts.append(
            f"{scene.chair_count} chair{'s' if scene.chair_count != 1 else ''} detected "
            f"with {scene.walking_space} walking space."
        )
        if scene.occupancy_pct > 0:
            parts.append(
                f"Room is at approximately {scene.occupancy_pct:.0f}% occupancy "
                f"({scene.people_count} people / {scene.estimated_capacity} capacity)."
            )
        if quality.is_dark:
            parts.append(
                f"Lighting is poor (brightness score: {quality.brightness_score:.0f}/100), "
                f"which reduces comfort for occupants."
            )
        elif quality.is_overexposed:
            parts.append(
                f"Lighting is overly bright (brightness score: {quality.brightness_score:.0f}/100), "
                f"which may cause glare and eye strain."
            )
        else:
            parts.append(
                f"Ambient lighting is adequate (brightness score: {quality.brightness_score:.0f}/100)."
            )
        if quality.has_heavy_shadows:
            parts.append(
                f"Heavy shadows are present (shadow score: {quality.shadow_score:.0f}/100), "
                f"which can create uneven and uncomfortable conditions."
            )
        if scene.walking_space == "limited":
            parts.append(
                "Limited aisle space between seats may make it difficult for attendees "
                "to move around comfortably."
            )
        if vlm and vlm.available:
            chair_labels = {
                "ergonomic": "Ergonomic chairs with lumbar support were identified — suitable for extended meetings.",
                "standard":  "Standard conference chairs were identified — adequate for medium-length meetings.",
                "folding":   "Folding chairs were identified — these lack lumbar support and are best for short sessions only.",
                "stool":     "Stools were identified — no back support, suitable only for brief stand-up style meetings.",
                "bar":       "Bar-height chairs were identified — limit seating to short sessions.",
                "mixed":     "A mix of chair types was identified — comfort will vary across seats.",
            }
            chair_note = chair_labels.get(vlm.chair_type, "")
            if chair_note:
                parts.append(chair_note)
            acoustic_labels = {
                "good":    "Acoustic environment appears good — sound absorption is likely adequate.",
                "fair":    "Acoustic environment is fair — some echo may be present in longer meetings.",
                "poor":    "Hard reflective surfaces suggest a potentially echo-prone acoustic environment.",
            }
            acoustic_note = acoustic_labels.get(vlm.acoustic_environment, "")
            if acoustic_note:
                parts.append(acoustic_note)
            if vlm.meeting_duration != "unknown":
                parts.append(
                    f"Based on the seating and setup, this room is best suited for "
                    f"{'short (<1 hour)' if vlm.meeting_duration == 'short' else 'medium (1–3 hour)' if vlm.meeting_duration == 'medium' else 'extended (3+ hour)'} meetings."
                )

        return DimensionScore(
            "Comfort", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 2. Presentation Quality ───────────────────────────────────────────────

    def _presentation_quality(self, det, scene, quality) -> DimensionScore:
        has_screen = det.present("screen") or det.present("tv") or det.present("whiteboard")
        vis_score  = {"excellent": 90, "good": 70, "limited": 40, "absent": 0}.get(
            scene.screen_visibility, 30)
        av_score   = 60 if (det.present("projector") or det.present("laptop")) else 20
        score = round(
            ((80 if has_screen else 0) + vis_score + av_score +
             quality.sharpness_score + quality.brightness_score) / 5, 1
        )

        parts = []
        if det.present("screen"):
            parts.append("A presentation screen was detected in the room.")
        if det.present("tv"):
            parts.append("A TV/monitor is present and can serve as a display surface.")
        if det.present("whiteboard"):
            parts.append("A whiteboard is available for visual communication.")
        if not has_screen:
            parts.append(
                "No presentation screen, monitor, or whiteboard was detected. "
                "This significantly limits the ability to present information visually."
            )
        if det.present("projector"):
            parts.append("A projector was detected, enabling large-format projection.")
        if det.present("laptop"):
            parts.append(
                f"A laptop is present ({det.counts.get('laptop', 1)} detected), "
                f"which can be used to drive presentations."
            )
        parts.append(
            f"Screen visibility is rated '{scene.screen_visibility}' "
            f"based on the relative size and position of the display."
        )
        parts.append(
            f"Image sharpness score is {quality.sharpness_score:.0f}/100 and "
            f"brightness is {quality.brightness_score:.0f}/100, which "
            + ("support clear viewing conditions." if quality.sharpness_score >= 60 else
               "may reduce the clarity of on-screen content.")
        )

        return DimensionScore(
            "Presentation Quality", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 3. Visibility ─────────────────────────────────────────────────────────

    def _visibility(self, det, scene, quality) -> DimensionScore:
        vis_score = {"excellent": 95, "good": 75, "limited": 40, "absent": 10}.get(
            scene.screen_visibility, 30)
        or_score  = 80 if scene.audience_orientation == "front-facing" else 50
        score = round(
            (vis_score + quality.glare_score + quality.sharpness_score +
             quality.contrast_score + or_score) / 5, 1
        )

        parts = []
        parts.append(
            f"Screen visibility from the seating area is rated '{scene.screen_visibility}'."
        )
        parts.append(
            f"Audience orientation is '{scene.audience_orientation}', meaning "
            + ("most attendees have a direct line of sight to the front."
               if scene.audience_orientation == "front-facing"
               else "some attendees may need to turn or reposition to see the presenter.")
        )
        if quality.has_glare:
            parts.append(
                f"Window glare is detected (glare score: {quality.glare_score:.0f}/100). "
                f"Bright spots in the image can wash out screen content and strain eyes."
            )
        else:
            parts.append(
                f"No significant glare detected (glare score: {quality.glare_score:.0f}/100)."
            )
        parts.append(
            f"Image contrast is {quality.contrast_score:.0f}/100 — "
            + ("objects and text are clearly distinguishable."
               if quality.contrast_score >= 60
               else "low contrast may make it harder to distinguish objects across the room.")
        )

        return DimensionScore(
            "Visibility", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 4. Organization ───────────────────────────────────────────────────────

    def _organization(self, det, scene) -> DimensionScore:
        arr_score = {
            "boardroom": 90, "classroom": 85, "theatre": 80,
            "u-shape": 85, "circular": 75, "scattered": 30, "unknown": 40,
        }.get(scene.seating_arrangement, 50)
        tc_score  = 80 if (scene.table_count > 0 and scene.chair_count > 0) else 40
        ws_score  = {"ample": 80, "moderate": 60, "limited": 30}.get(scene.walking_space, 50)
        clutter   = det.counts.get("bottle", 0) + det.counts.get("cup", 0) + det.counts.get("documents", 0)
        clutter_score = max(0, 80 - clutter * 10)
        score = round((arr_score + tc_score + ws_score + clutter_score) / 4, 1)

        parts = []
        parts.append(
            f"The seating arrangement is classified as '{scene.seating_arrangement}' "
            f"based on the spatial distribution of {scene.chair_count} detected chairs."
        )
        if scene.table_count > 0:
            parts.append(
                f"{scene.table_count} table{'s' if scene.table_count > 1 else ''} detected, "
                f"providing surfaces for attendees."
            )
        else:
            parts.append(
                "No tables detected — attendees may lack surfaces for writing or placing devices."
            )
        if clutter > 0:
            objects_found = []
            if det.counts.get("bottle"): objects_found.append(f"{det.counts['bottle']} bottle(s)")
            if det.counts.get("cup"):    objects_found.append(f"{det.counts['cup']} cup(s)")
            if det.counts.get("documents"): objects_found.append(f"{det.counts['documents']} document pile(s)")
            parts.append(
                f"Clutter items detected on surfaces: {', '.join(objects_found)}. "
                f"These reduce the sense of organisation."
            )
        else:
            parts.append("No visible clutter detected on tables or surfaces.")
        if scene.seating_arrangement == "scattered":
            parts.append(
                "Scattered seating lacks a clear structure, which can reduce focus "
                "and make the room feel unprepared."
            )

        return DimensionScore(
            "Organization", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 5. Accessibility ──────────────────────────────────────────────────────

    def _accessibility(self, det, scene) -> DimensionScore:
        ws_score   = {"ample": 90, "moderate": 65, "limited": 30}.get(scene.walking_space, 50)
        door_score = 70 if det.present("door") else 40
        cap_score  = 80 if scene.occupancy_pct < 80 else 40
        score = round((ws_score + door_score + cap_score) / 3, 1)

        parts = []
        parts.append(
            f"Aisle and walkway space is '{scene.walking_space}' "
            f"based on the proportion of the floor area occupied by furniture."
        )
        if det.present("door"):
            parts.append("A door or exit point is visible in the image.")
        else:
            parts.append(
                "No door was detected in the frame. Entry and exit points should be "
                "clearly visible and unobstructed for safety compliance."
            )
        if scene.occupancy_pct > 80:
            parts.append(
                f"The room is at {scene.occupancy_pct:.0f}% of estimated capacity "
                f"({scene.people_count} people / {scene.estimated_capacity} seats), "
                f"which may restrict free movement."
            )
        else:
            parts.append(
                f"At {scene.occupancy_pct:.0f}% occupancy, there is sufficient room "
                f"for attendees to move around freely."
            )
        if scene.walking_space == "limited":
            parts.append(
                "Limited walkway space could pose an accessibility issue, particularly "
                "for attendees with mobility requirements."
            )

        return DimensionScore(
            "Accessibility", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 6. Cleanliness ────────────────────────────────────────────────────────

    def _cleanliness(self, det, scene) -> DimensionScore:
        clutter_items = (
            det.counts.get("bottle", 0) + det.counts.get("cup", 0) +
            det.counts.get("vase", 0) + det.counts.get("phone", 0)
        )
        clutter_score = max(0, 100 - clutter_items * 8)
        table_score   = 80 if scene.table_count > 0 else 50
        score = round(clutter_score * 0.7 + table_score * 0.3, 1)

        parts = []
        if clutter_items == 0:
            parts.append(
                "No loose objects such as bottles, cups, or personal items were detected "
                "on visible surfaces, suggesting the room is tidy."
            )
        else:
            details = []
            if det.counts.get("bottle"): details.append(f"{det.counts['bottle']} bottle(s)")
            if det.counts.get("cup"):    details.append(f"{det.counts['cup']} cup(s)")
            if det.counts.get("phone"):  details.append(f"{det.counts['phone']} phone(s)")
            parts.append(
                f"The following items were detected on surfaces: {', '.join(details)}. "
                f"Removing these before a meeting would improve the room's appearance."
            )
        if scene.table_count > 0:
            parts.append(
                f"{scene.table_count} table surface{'s' if scene.table_count > 1 else ''} "
                f"detected — these should be cleared before the meeting begins."
            )
        parts.append(
            f"Overall cleanliness score is {score:.0f}/100 based on visible surface clutter."
        )

        return DimensionScore(
            "Cleanliness", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 7. Professional Appearance ────────────────────────────────────────────

    def _professional_appearance(self, det, quality) -> DimensionScore:
        has_av = det.present("screen") or det.present("tv") or det.present("projector")
        score = round(
            (quality.overall + quality.brightness_score + quality.colour_balance +
             (70 if has_av else 30) + quality.symmetry_score) / 5, 1
        )

        parts = []
        parts.append(
            f"Overall image quality score is {quality.overall:.0f}/100, "
            f"reflecting the general visual standard of the room as captured."
        )
        parts.append(
            f"Colour balance is {quality.colour_balance:.0f}/100 — "
            + ("neutral and natural-looking, which conveys professionalism."
               if quality.colour_balance >= 70
               else "slightly off-neutral, which may affect how the room is perceived in photos or video calls.")
        )
        parts.append(
            f"Room symmetry score is {quality.symmetry_score:.0f}/100 — "
            + ("the layout appears balanced and well-structured."
               if quality.symmetry_score >= 60
               else "the layout appears asymmetric, which can give an unorganised impression.")
        )
        if has_av:
            av_items = []
            if det.present("screen"):   av_items.append("screen")
            if det.present("tv"):       av_items.append("TV/monitor")
            if det.present("projector"): av_items.append("projector")
            parts.append(
                f"Professional AV equipment is present ({', '.join(av_items)}), "
                f"which enhances the room's business-ready appearance."
            )
        else:
            parts.append(
                "No AV equipment (screen, monitor, or projector) was detected. "
                "The absence of presentation technology reduces the room's professional image."
            )

        return DimensionScore(
            "Professional Appearance", score, _stars(score), _grade(score), " ".join(parts)
        )

    # ── 8. Meeting Readiness ──────────────────────────────────────────────────

    def _meeting_readiness(self, det, scene, quality) -> DimensionScore:
        has_screen = det.present("screen") or det.present("whiteboard") or det.present("tv")
        checklist = {
            "seating available":   scene.chair_count > 0,
            "table present":       scene.table_count > 0,
            "screen or whiteboard":has_screen,
            "adequate lighting":   not quality.is_dark,
            "room not overcrowded":scene.occupancy_pct < 90,
        }
        passed = sum(checklist.values())
        score  = round((passed / len(checklist)) * 100, 1)

        passed_items = [k for k, v in checklist.items() if v]
        failed_items = [k for k, v in checklist.items() if not v]

        parts = []
        parts.append(
            f"Meeting readiness checklist: {passed}/{len(checklist)} criteria met."
        )
        if passed_items:
            parts.append(
                f"Confirmed present: {', '.join(passed_items)}."
            )
        if failed_items:
            parts.append(
                f"Missing or insufficient: {', '.join(failed_items)}. "
                f"These should be addressed before hosting a meeting."
            )
        if score == 100:
            parts.append(
                "All essential meeting requirements are satisfied — "
                "the room is fully ready to host a professional meeting."
            )
        elif score >= 60:
            parts.append(
                "The room is mostly ready but has one or more gaps that "
                "should be resolved for a professional meeting experience."
            )
        else:
            parts.append(
                "Several key meeting requirements are unmet. "
                "Significant preparation is needed before this room can host a meeting."
            )

        return DimensionScore(
            "Meeting Readiness", score, _stars(score), _grade(score), " ".join(parts),
            {k: 100 if v else 0 for k, v in checklist.items()}
        )
