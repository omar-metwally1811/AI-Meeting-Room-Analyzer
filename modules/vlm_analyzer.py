"""
vlm_analyzer.py — Claude Vision (VLM) analysis of meeting room images.

Sends the room image to Claude claude-opus-4-8 with vision to get ergonomic and
qualitative assessments that pure CV / heuristics cannot reliably produce:
  • Chair type classification (ergonomic / standard / folding / stool / bar)
  • Estimated meeting duration suitability
  • Table surface quality (cluttered / clear / presentable)
  • Acoustic environment cues (hard surfaces / soft furnishings / acoustic panels)
  • Natural lighting quality
  • Estimated room size category
  • Overall ergonomic comfort rating
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import json

try:
    import anthropic
except ImportError:  # optional: VLM analysis is skipped without it
    anthropic = None


@dataclass
class VLMAnalysis:
    chair_type:              str   = "unknown"   # ergonomic / standard / folding / stool / bar / mixed
    meeting_duration:        str   = "unknown"   # short (<1h) / medium (1-3h) / extended (3h+)
    table_surface_quality:   str   = "unknown"   # presentable / cluttered / no_table
    acoustic_environment:    str   = "unknown"   # good / fair / poor / unknown
    natural_lighting:        str   = "unknown"   # excellent / good / limited / none
    room_size_category:      str   = "unknown"   # small (<6) / medium (6-12) / large (12-30) / auditorium
    ergonomic_comfort_score: float = 50.0        # 0-100
    vlm_summary:             str   = ""
    vlm_strengths:           list  = field(default_factory=list)
    vlm_concerns:            list  = field(default_factory=list)
    available:               bool  = False       # False when API key missing or call failed
    error:                   str   = ""


_SYSTEM_PROMPT = """You are an expert meeting room ergonomics and facilities assessor.
You will be shown an image of a meeting room. Analyse it carefully and return ONLY a JSON
object with exactly these keys (no extra keys, no markdown fences):

{
  "chair_type": "<one of: ergonomic, standard, folding, stool, bar, mixed, unknown>",
  "meeting_duration": "<one of: short, medium, extended, unknown>",
  "table_surface_quality": "<one of: presentable, cluttered, no_table, unknown>",
  "acoustic_environment": "<one of: good, fair, poor, unknown>",
  "natural_lighting": "<one of: excellent, good, limited, none, unknown>",
  "room_size_category": "<one of: small, medium, large, auditorium, unknown>",
  "ergonomic_comfort_score": <integer 0-100>,
  "vlm_summary": "<2-4 sentence narrative summary of the room>",
  "vlm_strengths": ["<short string>", ...],
  "vlm_concerns": ["<short string>", ...]
}

Definitions:
- chair_type: What type of chairs are visible?
  • ergonomic = adjustable office chairs with lumbar support
  • standard = plain office / conference chairs
  • folding = metal or plastic folding chairs
  • stool = bar-height stools without back support
  • bar = tall bar chairs
  • mixed = multiple types present
- meeting_duration: What duration of meeting does the seating/furniture comfortably support?
  • short = under 1 hour (stools, folding chairs, no tables, standing)
  • medium = 1-3 hours (standard conference setup)
  • extended = 3+ hours (ergonomic chairs, space, good lighting)
- table_surface_quality: How are the table surfaces?
  • presentable = clean and clear
  • cluttered = items reducing usable space
  • no_table = no table visible
- acoustic_environment: Estimated acoustic quality based on visible surfaces?
  • good = soft furnishings, carpet, acoustic panels, or small room
  • fair = mixed hard/soft surfaces
  • poor = hard floors, walls, glass, no soft furnishings
- natural_lighting: Natural light quality?
  • excellent = large windows, well-lit, no glare
  • good = some natural light
  • limited = small/no windows but adequate artificial light
  • none = no natural light visible
- room_size_category: Approximate capacity group?
  • small = under 6 people
  • medium = 6-12 people
  • large = 12-30 people
  • auditorium = 30+ people
- ergonomic_comfort_score: Overall ergonomic score 0-100 considering chair type, space, lighting, and acoustics.
- vlm_strengths: Up to 4 short bullet-point strings highlighting positives.
- vlm_concerns: Up to 4 short bullet-point strings highlighting issues.

Return ONLY the JSON object. No preamble, no markdown.
"""


class VLMAnalyzer:

    def __init__(self) -> None:
        self._api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    def analyze(self, image_path: str) -> VLMAnalysis:
        if anthropic is None:
            return VLMAnalysis(
                available=False,
                error="anthropic package not installed — VLM analysis skipped.",
            )
        if not self._api_key:
            return VLMAnalysis(
                available=False,
                error="ANTHROPIC_API_KEY not set — VLM analysis skipped.",
            )

        try:
            image_data = Path(image_path).read_bytes()
            b64_data   = base64.standard_b64encode(image_data).decode("utf-8")
            media_type = _media_type(image_path)

            client = anthropic.Anthropic(api_key=self._api_key)
            response = client.messages.create(
                model="claude-opus-4-8",
                max_tokens=1024,
                system=_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": b64_data,
                                },
                            },
                            {
                                "type": "text",
                                "text": "Please analyse this meeting room image and return the JSON assessment.",
                            },
                        ],
                    }
                ],
            )

            raw_text = next(b.text for b in response.content if b.type == "text").strip()
            # Strip markdown code fences if the model includes them despite instructions
            if raw_text.startswith("```"):
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
            raw_text = raw_text.strip()

            data = json.loads(raw_text)
            return VLMAnalysis(
                chair_type              = str(data.get("chair_type", "unknown")),
                meeting_duration        = str(data.get("meeting_duration", "unknown")),
                table_surface_quality   = str(data.get("table_surface_quality", "unknown")),
                acoustic_environment    = str(data.get("acoustic_environment", "unknown")),
                natural_lighting        = str(data.get("natural_lighting", "unknown")),
                room_size_category      = str(data.get("room_size_category", "unknown")),
                ergonomic_comfort_score = float(data.get("ergonomic_comfort_score", 50)),
                vlm_summary             = str(data.get("vlm_summary", "")),
                vlm_strengths           = list(data.get("vlm_strengths", [])),
                vlm_concerns            = list(data.get("vlm_concerns", [])),
                available               = True,
            )

        except Exception as exc:  # noqa: BLE001
            return VLMAnalysis(available=False, error=str(exc))


def _media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "image/jpeg")
