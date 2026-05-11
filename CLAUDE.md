# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Application

```bash
python app.py
```

Starts the Flask dev server at `http://localhost:5000`. `use_reloader=False` is intentional — the reloader would spawn a second camera thread and break streaming.

There are no tests, no build step, and no lint configuration.

**Required dependencies** (no requirements.txt exists):
- `flask`, `opencv-python`, `numpy`, `ultralytics`
- `cvlib`, `matplotlib` (only for `object_counter.py`)

## Architecture

The app is a single-page Flask application for real-time webcam object detection. The browser displays an MJPEG stream and polls `/counts` every 500 ms to update the detection table.

### Detection Modes

Two orthogonal detection algorithms are switched at runtime via `_state["mode"]`:

1. **General** — YOLOv8 (`yolov8n.pt`) run against the COCO 80-class set. Results filtered by an allowlist stored in `_state["filters"]`.
2. **Tablet & Bead** — Pure OpenCV pipeline (`detect_tablets_beads()` in `app.py`): grayscale → adaptive threshold → morphological ops → contour filtering by area and circularity. The area split threshold (`size_threshold`, default 600 px²) separates beads from tablets.

### Thread and State Model

All mutable state lives in a single `_state` dict, protected by a `threading.Lock()`. The streaming loop runs in a daemon thread spawned by `POST /start`; it reads `_state["stop_event"]` to know when to exit. Only one camera feed can be active at a time (`_state["active"]` flag).

`generate_frames()` is the core loop: capture frame → run detection → annotate → JPEG-encode → yield as MJPEG boundary.

### Detection Parameters (`DEFAULT_PARAMS`)

All parameters for the custom tablet/bead detector are tunable live from the UI via sliders (debounced 120 ms on the JS side). Server-side defaults:

```python
DEFAULT_PARAMS = {
    "thresh_block": 21,   # adaptive threshold block size (must be odd)
    "thresh_c": 5,        # adaptive threshold constant
    "min_area": 80,       # minimum contour area (px²)
    "max_area": 60000,    # maximum contour area (px²)
    "size_threshold": 600,# area boundary separating beads from tablets
    "min_circularity": 0.55,
    "morph_iter": 2,
}
```

### Camera Enumeration

`enumerate_cameras()` probes indices 0–9 with `cv2.VideoCapture`. On Windows it retrieves friendly names via a PowerShell `Get-PnpDevice` call; on Linux it falls back to `/dev/video*` paths.

### `object_counter.py`

Standalone script (not connected to the web app). Loads a static `sample.jpg`, runs YOLOv4 via `cvlib`, and displays results with matplotlib. Used for ad-hoc image analysis only.
