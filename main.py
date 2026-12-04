"""
main.py — Command-line entry point for AI Meeting Room Analyzer.

Usage:
    python main.py --image path/to/room.jpg
    python main.py --image path/to/room.jpg --output reports/my_report.pdf --no-verbose
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from utils.helpers import load_image, save_image, timestamp_filename
from modules.preprocessor import ImagePreprocessor
from modules.detector import MeetingRoomDetector
from modules.quality_analyzer import ImageQualityAnalyzer
from modules.scene_analyzer import SceneAnalyzer
from modules.scorer import MeetingRoomScorer
from modules.recommender import RecommendationEngine
from modules.visualizer import Visualizer
from modules.report_generator import PDFReportGenerator
from modules.vlm_analyzer import VLMAnalyzer
from config import OUTPUT_DIR

console = Console()


def run_analysis(image_path: str, output_pdf: Optional[str] = None, verbose: bool = True) -> dict:
    """
    Full analysis pipeline.

    Parameters
    ----------
    image_path : str
        Path to the input room image.
    output_pdf : str | None
        Override path for the PDF output.
    verbose : bool
        Print rich progress to the terminal.

    Returns
    -------
    dict with keys: pdf_path, annotated_path, heatmap_path, report
    """
    console.rule("[bold blue]AI Meeting Room Analyzer[/bold blue]")

    # ── 1. Load ───────────────────────────────────────────────────────────────
    with _step("Loading image", verbose):
        image, err = load_image(image_path)
        if err:
            console.print(f"[red]Error:[/red] {err}")
            sys.exit(1)

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    with _step("Preprocessing (resize · denoise · CLAHE · Canny · perspective)", verbose):
        preprocessor = ImagePreprocessor()
        prep = preprocessor.run(image)

    # ── 3. Detect objects ─────────────────────────────────────────────────────
    with _step("Running YOLOv8 object detection", verbose):
        detector = MeetingRoomDetector()
        detector.load()
        det = detector.detect(prep.final)

    # ── 4. Image quality ──────────────────────────────────────────────────────
    with _step("Analysing image quality", verbose):
        quality_analyzer = ImageQualityAnalyzer()
        quality = quality_analyzer.analyze(prep.final)
        quality_overlay  = quality_analyzer.quality_overlay(det.annotated_image, quality)

    # ── 5. Scene analysis ─────────────────────────────────────────────────────
    with _step("Analysing room layout and scene", verbose):
        scene_analyzer = SceneAnalyzer()
        scene = scene_analyzer.analyze(det)

    # ── 6. VLM analysis (Claude vision) ──────────────────────────────────────
    with _step("Running Claude VLM ergonomic analysis", verbose):
        vlm_analyzer = VLMAnalyzer()
        vlm = vlm_analyzer.analyze(image_path)
        if verbose and not vlm.available:
            console.print(f"  [yellow]⚠[/yellow]  VLM skipped: {vlm.error}")

    # ── 7. Score ──────────────────────────────────────────────────────────────
    with _step("Scoring assessment dimensions", verbose):
        scorer = MeetingRoomScorer()
        report = scorer.score(det, quality, scene, vlm)

    # ── 8. Recommendations ────────────────────────────────────────────────────
    with _step("Generating recommendations", verbose):
        recommender = RecommendationEngine()
        recs = recommender.generate(det, quality, scene, report, vlm)

    # ── 9. Visualisations ─────────────────────────────────────────────────────
    with _step("Rendering visualisations", verbose):
        viz = Visualizer()
        heatmap     = viz.attention_heatmap(prep.final, det)
        summary_img = viz.summary_panel(det.annotated_image.copy(), report)

        radar_path   = str(OUTPUT_DIR / "radar.png")
        quality_path = str(OUTPUT_DIR / "quality_bars.png")
        viz.score_radar(report, radar_path)
        viz.quality_bars(quality, quality_path)

    # ── 10. Save annotated images ─────────────────────────────────────────────
    with _step("Saving output images", verbose):
        ann_name  = timestamp_filename("annotated", "jpg")
        heat_name = timestamp_filename("heatmap", "jpg")
        summ_name = timestamp_filename("summary", "jpg")

        annotated_path = save_image(summary_img, str(OUTPUT_DIR / ann_name))
        heatmap_path   = save_image(heatmap,     str(OUTPUT_DIR / heat_name))

    # ── 11. PDF report ────────────────────────────────────────────────────────
    with _step("Generating PDF report", verbose):
        pdf_gen  = PDFReportGenerator()
        pdf_path = pdf_gen.generate(
            image_path       = image_path,
            annotated_image  = summary_img,
            heatmap_image    = heatmap,
            det              = det,
            quality          = quality,
            scene            = scene,
            report           = report,
            recommendations  = recs,
            radar_path       = radar_path,
            quality_chart_path = quality_path,
            output_path      = output_pdf,
        )

    # ── Console summary ───────────────────────────────────────────────────────
    if verbose:
        _print_summary(report, scene, recs, pdf_path, annotated_path)

    return {
        "pdf_path":      pdf_path,
        "annotated_path": annotated_path,
        "heatmap_path":  heatmap_path,
        "report":        report,
        "scene":         scene,
        "quality":       quality,
        "det":           det,
        "recs":          recs,
        "vlm":           vlm,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

class _step:
    """Context manager that prints a spinner while the block runs."""
    def __init__(self, label: str, verbose: bool):
        self.label   = label
        self.verbose = verbose
        self._start  = 0.0

    def __enter__(self):
        self._start = time.time()
        if self.verbose:
            console.print(f"  [cyan]▶[/cyan] {self.label} …", end="")
        return self

    def __exit__(self, *_):
        elapsed = time.time() - self._start
        if self.verbose:
            console.print(f"  [green]✓[/green]  ({elapsed:.1f}s)")


def _print_summary(report, scene, recs, pdf_path, img_path):
    console.rule()
    console.print(Panel(
        f"[bold]Overall Score:[/bold]  [yellow]{report.overall_score:.0f}[/yellow]/100  "
        f"Grade: [bold]{report.overall_grade}[/bold]  "
        f"{'★' * report.overall_stars}{'☆' * (5 - report.overall_stars)}\n"
        f"[bold]Best Use Case:[/bold]  {report.best_use_case}\n"
        f"[bold]Layout:[/bold]  {scene.seating_arrangement}  •  "
        f"Capacity: {scene.estimated_capacity}  •  "
        f"Occupancy: {scene.occupancy_pct:.0f}%",
        title="[bold blue]Assessment Result[/bold blue]",
        border_style="blue",
    ))

    tbl = Table(title="Dimension Scores", header_style="bold blue")
    tbl.add_column("Dimension", style="cyan")
    tbl.add_column("Score", justify="right")
    tbl.add_column("Stars")
    tbl.add_column("Grade", justify="center")
    for key, dim in report.scores.items():
        color = "green" if dim.score >= 70 else "yellow" if dim.score >= 40 else "red"
        tbl.add_row(
            dim.name,
            f"[{color}]{dim.score:.0f}[/{color}]",
            "★" * dim.stars + "☆" * (5 - dim.stars),
            dim.grade,
        )
    console.print(tbl)

    if recs:
        console.print("\n[bold]Top Recommendations:[/bold]")
        for i, rec in enumerate(recs[:5], 1):
            color = "red" if rec.priority == "high" else "yellow" if rec.priority == "medium" else "green"
            console.print(f"  {i}. [{color}][{rec.priority.upper()}][/{color}] {rec.text}")

    console.print(f"\n[bold green]PDF Report:[/bold green] {pdf_path}")
    console.print(f"[bold green]Annotated Image:[/bold green] {img_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI Meeting Room Analyzer — automated CV assessment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --image room.jpg
  python main.py --image room.jpg --output outputs/my_report.pdf
  python main.py --image room.jpg --no-verbose
        """,
    )
    parser.add_argument("--image",      required=True, help="Path to input room image")
    parser.add_argument("--output",     default=None,  help="Output PDF path (optional)")
    parser.add_argument("--no-verbose", action="store_true", help="Suppress terminal output")
    args = parser.parse_args()

    run_analysis(
        image_path  = args.image,
        output_pdf  = args.output,
        verbose     = not args.no_verbose,
    )


if __name__ == "__main__":
    main()
