"""
recommender.py — Evidence-based recommendations derived from all analysis outputs.

Each recommendation has:
  • priority   : "high" / "medium" / "low"
  • category   : e.g. "lighting", "layout", "av", "cleanliness", …
  • text        : the recommendation sentence
  • impact      : brief note on expected improvement
"""

from dataclasses import dataclass
from typing import List

from modules.detector import DetectionResult
from modules.quality_analyzer import QualityMetrics
from modules.scene_analyzer import SceneAnalysis
from modules.scorer import AssessmentReport
from modules.vlm_analyzer import VLMAnalysis


@dataclass
class Recommendation:
    priority: str      # "high" | "medium" | "low"
    category: str
    text:     str
    impact:   str


class RecommendationEngine:

    def generate(
        self,
        det:      DetectionResult,
        quality:  QualityMetrics,
        scene:    SceneAnalysis,
        report:   AssessmentReport,
        vlm:      "VLMAnalysis | None" = None,
    ) -> List[Recommendation]:
        recs: List[Recommendation] = []

        # ── Lighting ──────────────────────────────────────────────────────────
        if quality.is_dark:
            recs.append(Recommendation(
                priority="high", category="lighting",
                text="Increase ambient lighting — the room is underexposed.",
                impact="Improves visibility and reduces eye strain for all attendees.",
            ))
        if quality.has_glare:
            recs.append(Recommendation(
                priority="high", category="lighting",
                text="Add window blinds or anti-glare film to reduce window glare.",
                impact="Eliminates harsh bright spots that obscure the screen and cause discomfort.",
            ))
        if quality.has_heavy_shadows:
            recs.append(Recommendation(
                priority="medium", category="lighting",
                text="Install supplementary lighting near the presenter area to eliminate shadows.",
                impact="Ensures the speaker is clearly visible to all attendees.",
            ))
        if quality.is_overexposed:
            recs.append(Recommendation(
                priority="medium", category="lighting",
                text="Reduce direct overhead lighting or use diffusers to soften illumination.",
                impact="Balances brightness and prevents washed-out areas.",
            ))

        # ── Screen / AV ───────────────────────────────────────────────────────
        if not (det.present("screen") or det.present("tv") or det.present("whiteboard")):
            recs.append(Recommendation(
                priority="high", category="av",
                text="Install a presentation screen, large monitor, or whiteboard.",
                impact="Enables professional presentations and collaborative work.",
            ))
        elif scene.screen_visibility == "limited":
            recs.append(Recommendation(
                priority="high", category="av",
                text="Upgrade to a larger screen or reposition the existing one for better sightlines.",
                impact="Ensures every seat has a clear view of presentations.",
            ))
        if not det.present("projector") and scene.chair_count > 10:
            recs.append(Recommendation(
                priority="medium", category="av",
                text="Consider adding a projector for large-group presentations.",
                impact="Improves visibility in larger rooms without a large display.",
            ))
        if not det.present("laptop") and det.present("screen"):
            recs.append(Recommendation(
                priority="low", category="av",
                text="Ensure a connected laptop or presentation device is available.",
                impact="Prevents last-minute scramble for equipment during meetings.",
            ))

        # ── Layout ────────────────────────────────────────────────────────────
        if scene.seating_arrangement == "scattered":
            recs.append(Recommendation(
                priority="high", category="layout",
                text="Reorganise chairs into a structured arrangement (boardroom, U-shape, or classroom rows).",
                impact="Creates a professional, focused meeting environment.",
            ))
        if scene.walking_space == "limited":
            recs.append(Recommendation(
                priority="medium", category="layout",
                text="Remove excess furniture or rearrange seating to create wider aisles.",
                impact="Improves accessibility and reduces crowding.",
            ))
        if scene.seating_arrangement == "theatre" and scene.table_count == 0:
            recs.append(Recommendation(
                priority="low", category="layout",
                text="Add writing surfaces (tables or folding desks) for attendees in theatre-style seating.",
                impact="Allows note-taking and use of devices during presentations.",
            ))
        if scene.audience_orientation != "front-facing" and det.present("screen"):
            recs.append(Recommendation(
                priority="medium", category="layout",
                text="Reorient seating so all chairs face the presentation screen.",
                impact="Maximises engagement and reduces neck strain.",
            ))

        # ── Cleanliness / Organisation ────────────────────────────────────────
        clutter = (det.counts.get("bottle", 0) + det.counts.get("cup", 0) +
                   det.counts.get("documents", 0))
        if clutter > 4:
            recs.append(Recommendation(
                priority="medium", category="cleanliness",
                text="Clear clutter from tables — remove unused items before meetings.",
                impact="Creates a professional first impression and reduces distractions.",
            ))

        # ── Occupancy ─────────────────────────────────────────────────────────
        if scene.occupancy_pct > 90:
            recs.append(Recommendation(
                priority="high", category="occupancy",
                text="Room is near full capacity — consider booking a larger space.",
                impact="Prevents overcrowding and maintains fire-safety standards.",
            ))

        # ── Image quality ─────────────────────────────────────────────────────
        if quality.is_blurry:
            recs.append(Recommendation(
                priority="low", category="documentation",
                text="Re-capture the room image with better focus for documentation purposes.",
                impact="Improves the quality of room records and virtual tours.",
            ))

        # ── Missing essentials ────────────────────────────────────────────────
        if not det.present("door"):
            recs.append(Recommendation(
                priority="low", category="layout",
                text="Ensure entry and exit points are unobstructed and clearly visible.",
                impact="Supports safety compliance and ease of access.",
            ))

        # ── VLM ergonomic recommendations ─────────────────────────────────────
        if vlm and vlm.available:
            if vlm.chair_type in ("folding", "stool", "bar"):
                recs.append(Recommendation(
                    priority="high", category="ergonomics",
                    text=(
                        f"Replace {vlm.chair_type} seating with ergonomic chairs that provide "
                        "lumbar support and adjustable height."
                    ),
                    impact="Significantly improves comfort for meetings over 30 minutes and reduces fatigue.",
                ))
            elif vlm.chair_type == "standard":
                recs.append(Recommendation(
                    priority="medium", category="ergonomics",
                    text="Consider upgrading standard chairs to ergonomic models with adjustable lumbar support.",
                    impact="Improves comfort and reduces fatigue for meetings lasting over 1 hour.",
                ))

            if vlm.acoustic_environment == "poor":
                recs.append(Recommendation(
                    priority="medium", category="acoustics",
                    text=(
                        "Add acoustic treatment — soft furnishings, wall panels, or carpet — "
                        "to reduce echo and improve speech intelligibility."
                    ),
                    impact="Reduces listener fatigue and makes remote participants easier to hear.",
                ))
            elif vlm.acoustic_environment == "fair":
                recs.append(Recommendation(
                    priority="low", category="acoustics",
                    text="Add soft furnishings or acoustic panels to further improve sound quality.",
                    impact="Enhances clarity for both in-person and hybrid meetings.",
                ))

            if vlm.natural_lighting in ("limited", "none"):
                recs.append(Recommendation(
                    priority="medium", category="lighting",
                    text="Supplement with tunable LED lighting to compensate for limited natural light.",
                    impact="Improves alertness and reduces eye strain during long meetings.",
                ))

            if vlm.table_surface_quality == "cluttered":
                recs.append(Recommendation(
                    priority="medium", category="cleanliness",
                    text="Clear table surfaces before meetings — clutter was identified by visual inspection.",
                    impact="Improves focus, professionalism, and available working space.",
                ))

            if vlm.meeting_duration == "short" and vlm.chair_type not in ("ergonomic",):
                recs.append(Recommendation(
                    priority="low", category="ergonomics",
                    text=(
                        "Current seating is only suitable for short meetings (<1 hour). "
                        "Book this room for brief stand-ups or consider adding ergonomic seating."
                    ),
                    impact="Sets appropriate expectations and prevents discomfort in longer sessions.",
                ))

        # Sort: high → medium → low
        priority_order = {"high": 0, "medium": 1, "low": 2}
        recs.sort(key=lambda r: priority_order[r.priority])
        return recs
