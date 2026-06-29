# AI Meeting Room Analyzer

**Final-year Computer Vision course project** — automated analysis of meeting rooms, classrooms, conference rooms, and presentation spaces using traditional Image Processing (OpenCV) and Deep Learning (YOLOv8).

---

## Features

| Capability | Technology |
|---|---|
| Image preprocessing | OpenCV (CLAHE, NLM denoising, Canny, perspective warp) |
| Object detection | YOLOv8x (Ultralytics) + domain heuristics |
| Scene / layout analysis | Spatial clustering, geometry, custom rules |
| Image quality metrics | Laplacian sharpness, SSIM symmetry, histogram analysis |
| Professional scoring | 8-dimension weighted rubric (0–100 + star rating) |
| Recommendations | Priority-ranked evidence-based suggestions |
| PDF report | 7-page ReportLab document |
| Attention heatmap | Gaussian kernel over detection centres |
| Semantic segmentation | SAM (Facebook) or GrabCut fallback |
| OCR | EasyOCR on whiteboards / screens (optional) |
| Multi-image comparison | Before/After score diff chart |
| Web UI | Streamlit dashboard |
| Alternative UI | Gradio (shareable link) |

---

## Quick Start

### 1 — Install dependencies

```bash
# Recommended: create a virtual environment first
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> **GPU note:** PyTorch and YOLOv8 will use CUDA automatically if available.
> CPU-only works fine but is slower (expect ~10–30 s per image on CPU).

### 2 — Command-line analysis

```bash
python main.py --image path/to/room.jpg
```

Outputs appear in the `outputs/` directory:
- `annotated_<timestamp>.jpg` — bounding boxes + summary panel
- `heatmap_<timestamp>.jpg`   — attention heatmap
- `meeting_room_report_<timestamp>.pdf` — full PDF report

### 3 — Streamlit web dashboard

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.  Upload an image, adjust the confidence slider, view all results, download the PDF.

### 4 — Gradio alternative

```bash
python gradio_app.py
```

Opens at `http://localhost:7860`.  Add `share=True` in `gradio_app.py` for a public link.

---

## Project Structure

```
AI Meeting Room Analyzer/
├── main.py                  # CLI entry point + pipeline orchestrator
├── app.py                   # Streamlit dashboard
├── gradio_app.py            # Gradio alternative UI
├── config.py                # All tunable constants
├── requirements.txt
│
├── modules/
│   ├── preprocessor.py      # Resize · denoise · CLAHE · Canny · perspective
│   ├── detector.py          # YOLOv8 + domain heuristics + annotation
│   ├── quality_analyzer.py  # Sharpness · brightness · contrast · glare · symmetry
│   ├── scene_analyzer.py    # Layout · capacity · orientation · room-type scores
│   ├── scorer.py            # 8-dimension professional rubric
│   ├── recommender.py       # Priority-ranked improvement suggestions
│   ├── visualizer.py        # Heatmap · radar chart · quality bars · zone map
│   ├── report_generator.py  # 7-page PDF (ReportLab)
│   ├── ocr_module.py        # EasyOCR on whiteboards / screens (optional)
│   ├── segmentation.py      # Floor/wall/ceiling segmentation (SAM or GrabCut)
│   └── comparison.py        # Before vs After multi-image comparison
│
├── utils/
│   └── helpers.py           # load_image · save_image · draw_legend · …
│
└── outputs/                 # All generated files land here
```

---

## Assessment Dimensions

| # | Dimension | Weight | What it measures |
|---|---|---|---|
| 1 | Comfort | 15% | Space, occupancy, lighting comfort |
| 2 | Presentation Quality | 20% | Screen presence, AV equipment, clarity |
| 3 | Visibility | 15% | Sightlines, glare, contrast, orientation |
| 4 | Organization | 15% | Arrangement, clutter, walking space |
| 5 | Accessibility | 10% | Aisles, doorways, capacity |
| 6 | Cleanliness | 10% | Object clutter proxy |
| 7 | Professional Appearance | 10% | Lighting, symmetry, AV presence |
| 8 | Meeting Readiness | 5% | Checklist: seating + table + screen + lighting |

Each dimension yields a **0–100 score**, **0–5 star rating**, and **A+–F grade** with a written explanation.

---

## Detected Object Classes

YOLOv8 (COCO 80 classes) + domain heuristics detect:

`person` · `chair` · `table` · `screen` · `tv` · `laptop` · `whiteboard` · `projector` · `door` · `window` · `podium` · `microphone` · `camera` · `phone` · `keyboard` · `documents` · `bottle` · `cup` · `plant` · `clock`

---

## PDF Report Structure

| Page | Content |
|---|---|
| 1 | Cover — overall score + annotated image |
| 2 | Executive summary — key stats, strengths, weaknesses |
| 3 | Detailed scores — all 8 dimensions with explanations |
| 4 | Image quality — 9 metrics table + bar chart |
| 5 | Scene analysis — layout table + room-type scores + heatmap |
| 6 | Recommendations — priority-ranked, with impact notes |
| 7 | Appendix — full object list + processing metadata |

---

## Configuration

All knobs are in `config.py`:

```python
DETECTION["conf_thresh"] = 0.25   # lower → more detections, more false positives
PREPROCESS["clahe_clip"] = 2.0    # contrast enhancement strength
QUALITY["blur_laplacian_thresh"] = 100  # sharpness threshold
```

---

## Bonus Features Implemented

- [x] Attention heatmap (object-density Gaussian blend)
- [x] Room occupancy estimation
- [x] Automatic room type classification (7 types with suitability scores)
- [x] Streamlit dashboard
- [x] Gradio dashboard (with shareable link option)
- [x] Multi-image comparison / Before vs After
- [x] Semantic segmentation (SAM or GrabCut)
- [x] OCR on whiteboards / screens (EasyOCR)
- [x] Zone density map (3×3 grid overlay)
- [x] Score radar chart

---

## Dependencies Summary

```
opencv-python        image processing
ultralytics          YOLOv8 detection
torch / torchvision  deep learning backend
reportlab            PDF generation
streamlit            web dashboard
gradio               alternative UI
scikit-image         SSIM for symmetry
matplotlib           charts
easyocr              OCR (optional)
segment-anything     SAM segmentation (optional)
rich                 terminal output
```

---

## Academic Context

This project demonstrates:
- **Traditional CV:** histogram equalisation, CLAHE, Gaussian blur, Canny edge detection, Hough line transform, GrabCut segmentation, Laplacian variance
- **Deep Learning:** YOLOv8 (anchor-free real-time detection), optional SAM (foundation model)
- **Software engineering:** modular design, separation of concerns, configuration management, multiple UI layers
- **Assessment methodology:** weighted multi-dimensional rubric with quantitative and qualitative outputs
