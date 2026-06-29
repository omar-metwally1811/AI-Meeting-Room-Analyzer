"""
comparison.py — Multi-image / Before-vs-After room comparison.

Compares two room images and generates a side-by-side difference report
highlighting improvements or regressions in scores across all dimensions.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modules.scorer import AssessmentReport


@dataclass
class ComparisonResult:
    before_score:  float
    after_score:   float
    delta:         float               # positive = improvement
    dim_deltas:    Dict[str, float]    # per-dimension delta
    improved:      List[str]
    regressed:     List[str]
    chart_path:    str


class RoomComparator:

    def compare(
        self,
        before: AssessmentReport,
        after:  AssessmentReport,
        chart_path: str = "outputs/comparison.png",
    ) -> ComparisonResult:
        dim_deltas: Dict[str, float] = {}
        for key in before.scores:
            b = before.scores[key].score
            a = after.scores[key].score if key in after.scores else b
            dim_deltas[key] = round(a - b, 1)

        improved  = [k for k, d in dim_deltas.items() if d > 0]
        regressed = [k for k, d in dim_deltas.items() if d < 0]
        delta     = round(after.overall_score - before.overall_score, 1)

        self._draw_comparison_chart(before, after, dim_deltas, chart_path)

        return ComparisonResult(
            before_score = before.overall_score,
            after_score  = after.overall_score,
            delta        = delta,
            dim_deltas   = dim_deltas,
            improved     = improved,
            regressed    = regressed,
            chart_path   = chart_path,
        )

    def side_by_side(
        self,
        img_before: np.ndarray,
        img_after:  np.ndarray,
        before_rep: AssessmentReport,
        after_rep:  AssessmentReport,
    ) -> np.ndarray:
        """Create a visual side-by-side comparison image with score overlays."""
        h = max(img_before.shape[0], img_after.shape[0])
        w = img_before.shape[1] + img_after.shape[1] + 4

        canvas = np.zeros((h + 60, w, 3), dtype=np.uint8)
        canvas[:img_before.shape[0], :img_before.shape[1]] = img_before
        canvas[:img_after.shape[0], img_before.shape[1] + 4:] = img_after

        # Divider
        canvas[:, img_before.shape[1]:img_before.shape[1] + 4] = (80, 80, 80)

        # Labels
        def score_color(s):
            return (0, 180, 60) if s >= 70 else (0, 180, 220) if s >= 40 else (0, 60, 220)

        for img_w, label, score, x_off in [
            (img_before.shape[1], "BEFORE", before_rep.overall_score, 0),
            (img_after.shape[1],  "AFTER",  after_rep.overall_score,  img_before.shape[1] + 4),
        ]:
            cv2.rectangle(canvas, (x_off, h), (x_off + img_w, h + 60), (30, 30, 30), -1)
            cv2.putText(canvas, f"{label}  Score: {score:.0f}/100",
                        (x_off + 10, h + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, score_color(score), 2)

        return canvas

    def _draw_comparison_chart(
        self,
        before: AssessmentReport,
        after:  AssessmentReport,
        deltas: Dict[str, float],
        path:   str,
    ) -> None:
        keys   = list(deltas.keys())
        b_vals = [before.scores[k].score for k in keys]
        a_vals = [after.scores[k].score  if k in after.scores else before.scores[k].score
                  for k in keys]
        labels = [k.replace("_", " ").title() for k in keys]

        x      = np.arange(len(labels))
        width  = 0.35

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        bars_b = ax.bar(x - width / 2, b_vals, width, label="Before", color="#4466cc")
        bars_a = ax.bar(x + width / 2, a_vals, width, label="After",  color="#00d4aa")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", color="white", size=8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Score (0–100)", color="white")
        ax.set_title("Before vs After Score Comparison", color="white", size=13)
        ax.legend(facecolor="#222244", labelcolor="white")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444466")

        # Delta annotations
        for b, a, bv, av in zip(bars_b, bars_a, b_vals, a_vals):
            diff = av - bv
            color = "#00ff88" if diff > 0 else "#ff4444" if diff < 0 else "#aaaaaa"
            ax.text(
                a.get_x() + a.get_width() / 2, av + 2,
                f"{diff:+.0f}", ha="center", color=color, size=7,
            )

        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
