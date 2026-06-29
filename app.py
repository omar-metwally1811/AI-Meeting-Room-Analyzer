"""
app.py — Streamlit web dashboard for AI Meeting Room Analyzer.

Run with:
    streamlit run app.py
"""

import io
import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Meeting Room Analyzer",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title   { font-size:2.2rem; font-weight:800; color:#1e50a0; margin-bottom:0; }
    .subtitle     { color:#666677; font-size:1rem; margin-top:0; }
    .score-card   { background:#f0f4ff; border-radius:12px; padding:16px;
                    border-left:4px solid #1e50a0; margin:6px 0; color:#111 !important; }
    .score-num    { font-size:2rem; font-weight:700; color:#1e50a0; }
    .rec-high     { background:#fff0f0; border-left:4px solid #cc4400;
                    padding:10px; border-radius:8px; margin:4px 0; color:#111 !important; }
    .rec-medium   { background:#fffbe6; border-left:4px solid #aa7700;
                    padding:10px; border-radius:8px; margin:4px 0; color:#111 !important; }
    .rec-low      { background:#f0fff4; border-left:4px solid #007744;
                    padding:10px; border-radius:8px; margin:4px 0; color:#111 !important; }
    .metric-good  { color:#007744; font-weight:600; }
    .metric-fair  { color:#aa7700; font-weight:600; }
    .metric-poor  { color:#cc4400; font-weight:600; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    conf_thresh  = st.slider("Detection Confidence", 0.10, 0.80, 0.25, 0.05)
    show_heatmap = st.checkbox("Show Attention Heatmap", value=True)
    show_zones   = st.checkbox("Show Zone Density Map",  value=True)
    show_quality = st.checkbox("Show Quality Charts",    value=True)
    show_radar   = st.checkbox("Show Score Radar",       value=True)
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "Analyses a room image using **YOLOv8** detection + "
        "traditional **OpenCV** processing, then generates a PDF report."
    )

# ── Main header ───────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🏢 AI Meeting Room Analyzer</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a room image — get a full professional assessment + PDF report</p>',
            unsafe_allow_html=True)
st.markdown("---")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a meeting room / classroom / conference room image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if not uploaded:
    st.info("👆 Upload an image above to begin the analysis.")
    st.stop()

# Keep the raw bytes for displaying the original image
raw_bytes = uploaded.getvalue()

# ── Run analysis ──────────────────────────────────────────────────────────────
with st.spinner("🔍 Running AI analysis pipeline …"):
    suffix = Path(uploaded.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        from config import DETECTION
        DETECTION["conf_thresh"] = conf_thresh

        from main import run_analysis
        results = run_analysis(tmp_path, verbose=False)
    finally:
        os.unlink(tmp_path)

report   = results["report"]
scene    = results["scene"]
quality  = results["quality"]
det      = results["det"]
recs     = results["recs"]
pdf_path = results["pdf_path"]
vlm      = results.get("vlm")

# ── Overview row ──────────────────────────────────────────────────────────────
st.subheader("📊 Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Overall Score",  f"{report.overall_score:.0f}/100")
c2.metric("Grade",           report.overall_grade)
c3.metric("Stars",           "★" * report.overall_stars + "☆" * (5 - report.overall_stars))
c4.metric("Best Use Case",   report.best_use_case)
c5.metric("Est. Capacity",   str(scene.estimated_capacity))
st.markdown("---")

# ── Images ────────────────────────────────────────────────────────────────────
st.subheader("🖼️ Processed Images")
col_orig, col_ann = st.columns(2)

with col_orig:
    st.markdown("**Original Image**")
    orig_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    st.image(orig_pil, use_container_width=True)

with col_ann:
    st.markdown("**Annotated (YOLOv8 detections)**")
    ann_bgr = cv2.imread(results["annotated_path"])
    if ann_bgr is not None:
        st.image(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

if show_heatmap:
    col_heat, col_edge = st.columns(2)
    with col_heat:
        st.markdown("**Attention Heatmap**")
        heat_bgr = cv2.imread(results["heatmap_path"])
        if heat_bgr is not None:
            st.image(cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_edge:
        st.markdown("**Edge Detection (Canny)**")
        from modules.preprocessor import ImagePreprocessor
        raw_arr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        prep    = ImagePreprocessor().run(raw_arr)
        st.image(prep.edges, use_container_width=True, clamp=True)

st.markdown("---")

# ── Scores ────────────────────────────────────────────────────────────────────
st.subheader("⭐ Assessment Scores")
score_cols = st.columns(4)
for i, (key, dim) in enumerate(report.scores.items()):
    color = "#007744" if dim.score >= 70 else "#aa7700" if dim.score >= 40 else "#cc4400"
    stars = "★" * dim.stars + "☆" * (5 - dim.stars)
    with score_cols[i % 4]:
        st.markdown(
            f'<div class="score-card">'
            f'<div style="font-size:0.85rem;color:#666;">{dim.name}</div>'
            f'<div class="score-num" style="color:{color};">{dim.score:.0f}</div>'
            f'<div style="color:{color};font-size:1.1rem;">{stars}</div>'
            f'<div style="font-size:0.75rem;color:#555;margin-top:4px;">{dim.explanation}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

if show_radar:
    from modules.visualizer import Visualizer
    import matplotlib
    matplotlib.use("Agg")
    viz        = Visualizer()
    radar_path = str(Path("outputs") / "radar_live.png")
    viz.score_radar(report, radar_path)
    col_r, _ = st.columns([1, 1])
    with col_r:
        st.image(radar_path, width=480)

st.markdown("---")

# ── Scene analysis ────────────────────────────────────────────────────────────
st.subheader("🗺️ Scene Analysis")
sc1, sc2 = st.columns(2)
with sc1:
    st.markdown(f"**Seating Arrangement:** {scene.seating_arrangement.title()}")
    st.markdown(f"**Audience Orientation:** {scene.audience_orientation.title()}")
    st.markdown(f"**Walking Space:** {scene.walking_space.title()}")
    st.markdown(f"**Speaker Position:** {scene.speaker_position.title()}")
    st.markdown(f"**Screen Visibility:** {scene.screen_visibility.title()}")
with sc2:
    st.markdown(f"**Estimated Capacity:** {scene.estimated_capacity}")
    st.markdown(f"**People Detected:** {scene.people_count}")
    st.markdown(f"**Chairs Detected:** {scene.chair_count}")
    st.markdown(f"**Tables Detected:** {scene.table_count}")
    st.markdown(f"**Occupancy:** {scene.occupancy_pct:.0f}%")

st.markdown("**Room Type Suitability:**")
for rt, sc in sorted(scene.room_type_scores.items(), key=lambda x: x[1], reverse=True)[:5]:
    st.progress(int(sc), text=f"{rt}  ({sc:.0f}%)")

st.markdown("---")

# ── VLM Ergonomic Analysis ────────────────────────────────────────────────────
st.subheader("🤖 Claude VLM Ergonomic Analysis")
if vlm and vlm.available:
    v1, v2 = st.columns(2)
    with v1:
        chair_labels = {
            "ergonomic": "Ergonomic ✅", "standard": "Standard ⚠️",
            "folding": "Folding ❌", "stool": "Stool ❌",
            "bar": "Bar ❌", "mixed": "Mixed ⚠️", "unknown": "Unknown",
        }
        duration_labels = {
            "short": "Short (<1h) ⚠️", "medium": "Medium (1–3h) ✅",
            "extended": "Extended (3h+) ✅", "unknown": "Unknown",
        }
        acoustic_labels = {
            "good": "Good ✅", "fair": "Fair ⚠️", "poor": "Poor ❌", "unknown": "Unknown",
        }
        st.markdown(f"**Chair Type:** {chair_labels.get(vlm.chair_type, vlm.chair_type)}")
        st.markdown(f"**Meeting Duration Suitability:** {duration_labels.get(vlm.meeting_duration, vlm.meeting_duration)}")
        st.markdown(f"**Table Surface Quality:** {vlm.table_surface_quality.replace('_', ' ').title()}")
        st.markdown(f"**Acoustic Environment:** {acoustic_labels.get(vlm.acoustic_environment, vlm.acoustic_environment)}")
    with v2:
        light_labels = {
            "excellent": "Excellent ✅", "good": "Good ✅",
            "limited": "Limited ⚠️", "none": "None ❌", "unknown": "Unknown",
        }
        st.markdown(f"**Natural Lighting:** {light_labels.get(vlm.natural_lighting, vlm.natural_lighting)}")
        st.markdown(f"**Room Size:** {vlm.room_size_category.title()}")
        score_color = "#007744" if vlm.ergonomic_comfort_score >= 70 else "#aa7700" if vlm.ergonomic_comfort_score >= 40 else "#cc4400"
        st.markdown(
            f'**Ergonomic Comfort Score:** '
            f'<span style="color:{score_color};font-weight:700;">{vlm.ergonomic_comfort_score:.0f}/100</span>',
            unsafe_allow_html=True,
        )
        st.progress(int(vlm.ergonomic_comfort_score))
    if vlm.vlm_summary:
        st.info(vlm.vlm_summary)
    cs, cw = st.columns(2)
    with cs:
        if vlm.vlm_strengths:
            st.markdown("**Strengths:**")
            for s in vlm.vlm_strengths:
                st.markdown(f"✅ {s}")
    with cw:
        if vlm.vlm_concerns:
            st.markdown("**Concerns:**")
            for c in vlm.vlm_concerns:
                st.markdown(f"⚠️ {c}")
elif vlm and not vlm.available:
    st.info(f"ℹ️ VLM analysis not available: {vlm.error}")
else:
    st.info("ℹ️ VLM analysis data not found.")

st.markdown("---")

# ── Image quality ─────────────────────────────────────────────────────────────
st.subheader("🔬 Image Quality Metrics")
if show_quality:
    q_cols = st.columns(4)
    quality_items = [
        ("Sharpness",   quality.sharpness_score),
        ("Brightness",  quality.brightness_score),
        ("Contrast",    quality.contrast_score),
        ("Shadow",      quality.shadow_score),
        ("Glare",       quality.glare_score),
        ("Symmetry",    quality.symmetry_score),
        ("Noise",       quality.noise_score),
        ("Colour Bal.", quality.colour_balance),
    ]
    for i, (name, val) in enumerate(quality_items):
        col        = q_cols[i % 4]
        label_cls  = "good" if val >= 70 else "fair" if val >= 40 else "poor"
        col.markdown(f'<span class="metric-{label_cls}">{name}: {val:.0f}</span>',
                     unsafe_allow_html=True)
        col.progress(int(val))

    if quality.issues:
        st.warning("⚠️ " + "  •  ".join(quality.issues))
    if quality.strengths:
        st.success("✅ " + "  •  ".join(quality.strengths))

st.markdown("---")

# ── Detected objects ──────────────────────────────────────────────────────────
st.subheader("🔍 Detected Objects")
if det.counts:
    obj_cols = st.columns(min(len(det.counts), 6))
    for i, (label, count) in enumerate(sorted(det.counts.items(), key=lambda x: -x[1])):
        obj_cols[i % len(obj_cols)].metric(label.title(), count)
else:
    st.info("No objects detected.")

st.markdown("---")

# ── Recommendations ───────────────────────────────────────────────────────────
st.subheader("💡 Recommendations")
if recs:
    for rec in recs:
        css_class = f"rec-{rec.priority}"
        emoji     = "🔴" if rec.priority == "high" else "🟡" if rec.priority == "medium" else "🟢"
        st.markdown(
            f'<div class="{css_class}">'
            f'{emoji} <b>[{rec.priority.upper()}]</b> — <b>{rec.category.upper()}</b><br>'
            f'{rec.text}<br>'
            f'<i style="font-size:0.85rem;color:#666;">Impact: {rec.impact}</i>'
            f'</div>',
            unsafe_allow_html=True,
        )
else:
    st.success("✅ No critical recommendations — the room is well configured.")

st.markdown("---")

# ── Download PDF ──────────────────────────────────────────────────────────────
st.subheader("📄 Download Report")
if Path(pdf_path).exists():
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    st.download_button(
        label     = "⬇️  Download PDF Assessment Report",
        data      = pdf_bytes,
        file_name = Path(pdf_path).name,
        mime      = "application/pdf",
    )
else:
    st.error("PDF generation failed — check logs.")
