"""
config.py — Central configuration for AI Meeting Room Analyzer.
All tunable constants live here so no magic numbers appear in modules.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent
OUTPUT_DIR  = ROOT_DIR / "outputs"
ASSETS_DIR  = ROOT_DIR / "assets"
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Image preprocessing ───────────────────────────────────────────────────────
PREPROCESS = {
    "target_width":  1280,       # max width before any analysis
    "target_height": 960,        # max height
    "denoise_h":     10,         # OpenCV fastNlMeansDenoisingColored h
    "clahe_clip":    2.0,        # CLAHE clip limit
    "clahe_grid":    (8, 8),     # CLAHE tile grid size
    "canny_low":     50,
    "canny_high":    150,
    "perspective_corner_margin": 0.05,  # fraction of image size for corner detection
}

# ── Object Detection ──────────────────────────────────────────────────────────
DETECTION = {
    "model_name":   "yolov8x.pt",   # largest YOLOv8 for best accuracy
    "conf_thresh":  0.25,
    "iou_thresh":   0.45,
    "imgsz":        1280,
    # COCO class ids relevant to meeting rooms
    "relevant_classes": {
        0:  "person",
        13: "bench",
        56: "chair",
        57: "couch",
        59: "bed",          # occasionally mis-detected
        60: "dining table",
        62: "tv",
        63: "laptop",
        64: "mouse",
        65: "remote",
        66: "keyboard",
        67: "cell phone",
        72: "refrigerator",
        73: "book",
        74: "clock",
        75: "vase",
        76: "scissors",
        77: "teddy bear",
        79: "toothbrush",
    },
    # Custom labels we remap / add via domain heuristics
    "meeting_room_objects": [
        "table", "chair", "screen", "tv", "projector", "whiteboard",
        "podium", "window", "door", "person", "laptop", "microphone",
        "camera", "monitor", "board",
    ],
    "bbox_thickness": 2,
    "font_scale":     0.55,
}

# ── Scene Analysis ────────────────────────────────────────────────────────────
SCENE = {
    "min_chair_area_ratio": 0.005,  # chair bbox must be > 0.5 % of image
    "screen_aspect_ratio":  (1.2, 2.5),
    "table_aspect_ratio":   (1.0, 5.0),
    "seating_cluster_eps":  0.15,   # fraction of image width for DBSCAN
}

# ── Image Quality ─────────────────────────────────────────────────────────────
QUALITY = {
    "blur_laplacian_thresh":    100.0,  # below → blurry
    "brightness_low":            60,    # 0-255
    "brightness_high":          200,
    "contrast_low":              30,    # std-dev of grayscale
    "shadow_dark_frac_thresh":   0.25,  # >25 % dark pixels → heavy shadows
    "glare_bright_frac_thresh":  0.05,  # >5 % saturated pixels → glare
    "symmetry_ssim_thresh":      0.55,
}

# ── Scoring weights ───────────────────────────────────────────────────────────
SCORE_WEIGHTS = {
    "comfort":             0.15,
    "presentation_quality":0.20,
    "visibility":          0.15,
    "organization":        0.15,
    "accessibility":       0.10,
    "cleanliness":         0.10,
    "professional_appearance": 0.10,
    "overall_meeting_readiness": 0.05,
}

# ── Colour palette for bounding boxes (per category) ─────────────────────────
BBOX_COLORS = {
    "person":     (0,   165, 255),   # orange
    "chair":      (0,   255,   0),   # green
    "table":      (255,   0, 255),   # magenta
    "screen":     (255, 255,   0),   # cyan-ish
    "tv":         (255, 255,   0),
    "laptop":     (0,   255, 255),
    "whiteboard": (200, 200,   0),
    "projector":  (100, 100, 255),
    "door":       (180,  80,   0),
    "window":     (0,   100, 255),
    "default":    (200, 200, 200),
}

# ── Report ────────────────────────────────────────────────────────────────────
REPORT = {
    "title":     "AI Meeting Room Assessment Report",
    "logo_path": str(ASSETS_DIR / "logo.png"),   # optional
    "font_size_title":   18,
    "font_size_heading": 13,
    "font_size_body":    10,
    "primary_color":     (30, 80, 160),    # RGB for ReportLab
    "accent_color":      (0, 140, 100),
    "page_margin":       50,
}
