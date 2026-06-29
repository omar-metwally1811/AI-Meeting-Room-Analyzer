"""
visualizer.py — All visual output generation.

Outputs:
  • Annotated image (bounding boxes already drawn by detector)
  • Attention / density heatmap
  • Score radar chart
  • Quality bar chart
  • Zone density map
  • Explainability overlay (GradCAM-style via OpenCV saliency)
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server / headless use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from modules.detector import DetectionResult
from modules.quality_analyzer import QualityMetrics
from modules.scene_analyzer import SceneAnalysis
from modules.scorer import AssessmentReport


class Visualizer:

    # ── Heatmap ───────────────────────────────────────────────────────────────

    def attention_heatmap(
        self, image: np.ndarray, det: DetectionResult
    ) -> np.ndarray:
        """
        Gaussian-blended heatmap showing density of detected objects.
        Brighter areas = more detected objects / higher activity.
        """
        h, w = image.shape[:2]
        heat  = np.zeros((h, w), dtype=np.float32)

        for obj in det.objects:
            cx, cy = obj.center
            x1, y1, x2, y2 = obj.bbox
            bw = max(x2 - x1, 1)
            bh = max(y2 - y1, 1)
            sigma = max(bw, bh) // 3

            # Gaussian blob centred on object centre
            xs = np.arange(w)
            ys = np.arange(h)
            gx = np.exp(-((xs - cx) ** 2) / (2 * sigma ** 2))
            gy = np.exp(-((ys - cy) ** 2) / (2 * sigma ** 2))
            heat += np.outer(gy, gx) * obj.confidence

        # Normalise and colourise
        heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        blended    = cv2.addWeighted(image, 0.55, heat_color, 0.45, 0)
        return blended

    # ── Radar / Spider chart ──────────────────────────────────────────────────

    def score_radar(self, report: AssessmentReport, save_path: Optional[str] = None) -> str:
        """Draw a radar chart of the 8 assessment dimensions. Returns file path."""
        labels = list(report.scores.keys())
        values = [report.scores[k].score for k in labels]

        # Pretty-print labels
        pretty = [k.replace("_", " ").title() for k in labels]
        N      = len(labels)

        angles = [n / N * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        values_plot = values + values[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")

        ax.plot(angles, values_plot, "o-", linewidth=2, color="#00d4aa")
        ax.fill(angles, values_plot, alpha=0.25, color="#00d4aa")

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(pretty, size=8, color="white")
        ax.set_ylim(0, 100)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_yticklabels(["20", "40", "60", "80", "100"], size=6, color="#aaaaaa")
        ax.grid(color="#444466", linestyle="--", linewidth=0.5)
        ax.set_title("Assessment Score Radar", color="white", size=12, pad=18)

        path = save_path or "/tmp/radar.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return path

    # ── Quality bar chart ─────────────────────────────────────────────────────

    def quality_bars(self, quality: QualityMetrics, save_path: Optional[str] = None) -> str:
        metrics = {
            "Sharpness":    quality.sharpness_score,
            "Brightness":   quality.brightness_score,
            "Contrast":     quality.contrast_score,
            "Shadow":       quality.shadow_score,
            "Glare":        quality.glare_score,
            "Symmetry":     quality.symmetry_score,
            "Noise":        quality.noise_score,
            "Colour Bal.":  quality.colour_balance,
        }
        names  = list(metrics.keys())
        values = list(metrics.values())
        colors = ["#00d4aa" if v >= 70 else "#ffcc00" if v >= 40 else "#ff4444"
                  for v in values]

        fig, ax = plt.subplots(figsize=(7, 4))
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#1a1a2e")

        bars = ax.barh(names, values, color=colors, height=0.55, edgecolor="#333355")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score (0–100)", color="white")
        ax.tick_params(colors="white")
        ax.spines[:].set_color("#444466")
        ax.set_title("Image Quality Metrics", color="white", size=12)

        for bar, val in zip(bars, values):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", color="white", size=8)

        # Legend
        patches = [
            mpatches.Patch(color="#00d4aa", label="Good (≥70)"),
            mpatches.Patch(color="#ffcc00", label="Fair (40–69)"),
            mpatches.Patch(color="#ff4444", label="Poor (<40)"),
        ]
        ax.legend(handles=patches, loc="lower right", facecolor="#222244", labelcolor="white", fontsize=7)

        path = save_path or "/tmp/quality_bars.png"
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return path

    # ── Zone density map ──────────────────────────────────────────────────────

    def zone_map(
        self, image: np.ndarray, scene: SceneAnalysis,
        save_path: Optional[str] = None,
    ) -> str:
        """3×3 grid overlay showing object density per zone."""
        h, w = image.shape[:2]
        overlay = image.copy()

        for row in range(3):
            for col in range(3):
                key   = f"zone_{row}_{col}"
                count = scene.spatial_zones.get(key, 0)
                x0    = col * (w // 3)
                y0    = row * (h // 3)
                x1    = x0 + w // 3
                y1    = y0 + h // 3

                # Colour intensity proportional to count
                alpha = min(count / 8.0, 0.6)
                sub   = overlay[y0:y1, x0:x1]
                tint  = np.full_like(sub, (0, 60, 200))
                cv2.addWeighted(tint, alpha, sub, 1 - alpha, 0, sub)
                overlay[y0:y1, x0:x1] = sub

                cv2.rectangle(overlay, (x0, y0), (x1, y1), (100, 100, 255), 1)
                cv2.putText(
                    overlay, str(count),
                    (x0 + 5, y0 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                )

        path = save_path or "/tmp/zone_map.jpg"
        cv2.imwrite(path, overlay)
        return path

    # ── Summary panel ─────────────────────────────────────────────────────────

    def summary_panel(
        self, image: np.ndarray, report: AssessmentReport
    ) -> np.ndarray:
        """Attach a summary panel to the right of the annotated image."""
        h, w = image.shape[:2]
        panel_w = 280
        panel = np.full((h, panel_w, 3), 25, dtype=np.uint8)   # dark background

        # Title
        cv2.putText(panel, "Assessment Summary", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)
        cv2.line(panel, (10, 34), (panel_w - 10, 34), (80, 80, 80), 1)

        y = 55
        for key, dim in report.scores.items():
            pretty = key.replace("_", " ").title()
            # ASCII-safe star representation (OpenCV font has no Unicode glyphs)
            stars  = "*" * dim.stars + "-" * (5 - dim.stars)
            color  = (0, 220, 80) if dim.score >= 70 else (0, 200, 255) if dim.score >= 40 else (0, 80, 220)
            cv2.putText(panel, f"{pretty[:18]}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
            cv2.putText(panel, f"{stars}  {dim.score:.0f}", (10, y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            y += 34

        cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
        y += 16
        overall_color = (0, 220, 80) if report.overall_score >= 70 else \
                        (0, 200, 255) if report.overall_score >= 40 else (0, 80, 220)
        cv2.putText(panel, f"Overall: {report.overall_score:.0f}/100  [{report.overall_grade}]",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, overall_color, 1)
        y += 18
        cv2.putText(panel, f"Use: {report.best_use_case[:26]}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 255), 1)

        return np.hstack([image, panel])
