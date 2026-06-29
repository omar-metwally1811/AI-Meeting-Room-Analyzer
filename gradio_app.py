"""
gradio_app.py — Gradio alternative UI (single-file, shareable public link).

Run with:
    python gradio_app.py
"""

import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

from main import run_analysis


def analyze(image: np.ndarray, conf_thresh: float) -> tuple:
    """Gradio handler. image is RGB numpy array from gr.Image."""
    if image is None:
        return None, None, "No image provided.", None

    # Convert RGB → BGR for OpenCV
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        cv2.imwrite(tmp.name, bgr)
        tmp_path = tmp.name

    try:
        from config import DETECTION
        DETECTION["conf_thresh"] = conf_thresh
        results = run_analysis(tmp_path, verbose=False)
    finally:
        os.unlink(tmp_path)

    report  = results["report"]
    scene   = results["scene"]
    quality = results["quality"]
    det     = results["det"]
    recs    = results["recs"]

    # Annotated image
    ann_bgr = cv2.imread(results["annotated_path"])
    ann_rgb = cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB) if ann_bgr is not None else image

    # Heatmap
    heat_bgr = cv2.imread(results["heatmap_path"])
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB) if heat_bgr is not None else None

    # Summary text
    lines = [
        f"## Overall Score: {report.overall_score:.0f}/100  (Grade: {report.overall_grade})",
        f"**Best Use Case:** {report.best_use_case}",
        f"**Seating:** {scene.seating_arrangement}  •  "
        f"**Capacity:** {scene.estimated_capacity}  •  "
        f"**Occupancy:** {scene.occupancy_pct:.0f}%",
        "",
        "### Dimension Scores",
    ]
    for key, dim in report.scores.items():
        stars = "★" * dim.stars + "☆" * (5 - dim.stars)
        lines.append(f"- **{dim.name}** {stars} ({dim.score:.0f}/100)  — {dim.explanation[:60]}…")

    lines += ["", "### Top Recommendations"]
    for rec in recs[:6]:
        lines.append(f"- **[{rec.priority.upper()}]** {rec.text}")

    summary = "\n".join(lines)
    return ann_rgb, heat_rgb, summary, results["pdf_path"]


with gr.Blocks(title="AI Meeting Room Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏢 AI Meeting Room Analyzer")
    gr.Markdown("Upload a room image and get an automated professional assessment.")

    with gr.Row():
        with gr.Column(scale=1):
            inp_image = gr.Image(label="Input Image", type="numpy")
            conf      = gr.Slider(0.10, 0.80, value=0.25, step=0.05, label="Detection Confidence")
            run_btn   = gr.Button("🔍 Analyse Room", variant="primary")
        with gr.Column(scale=2):
            out_ann   = gr.Image(label="Annotated Image")
            out_heat  = gr.Image(label="Attention Heatmap")

    out_summary = gr.Markdown(label="Assessment Summary")
    out_pdf     = gr.File(label="Download PDF Report")

    run_btn.click(
        fn      = analyze,
        inputs  = [inp_image, conf],
        outputs = [out_ann, out_heat, out_summary, out_pdf],
    )

    gr.Examples(
        examples=[],
        inputs=[inp_image],
    )


if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
