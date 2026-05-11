import base64
import math
import subprocess
import sys
import threading
import time
from collections import Counter

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

app   = Flask(__name__)
model = YOLO("yolov8n.pt")

BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

# ── ORB feature detector (used for sample-based matching) ─────────────────
_orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
_bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

COCO_GROUPS = {
    "People":      ["person"],
    "Vehicles":    ["bicycle","car","motorcycle","airplane","bus","train","truck","boat"],
    "Traffic":     ["traffic light","fire hydrant","stop sign","parking meter"],
    "Animals":     ["bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe"],
    "Food":        ["banana","apple","sandwich","orange","broccoli","carrot",
                    "hot dog","pizza","donut","cake"],
    "Kitchen":     ["bottle","wine glass","cup","fork","knife","spoon","bowl"],
    "Electronics": ["tv","laptop","mouse","remote","keyboard","cell phone",
                    "microwave","oven","toaster","sink","refrigerator"],
    "Furniture":   ["bench","chair","couch","potted plant","bed","dining table","toilet"],
    "Sports":      ["frisbee","skis","snowboard","sports ball","kite",
                    "baseball bat","baseball glove","skateboard","surfboard","tennis racket"],
    "Accessories": ["backpack","umbrella","handbag","tie","suitcase"],
    "Other":       ["book","clock","vase","scissors","teddy bear","hair drier","toothbrush"],
}

DEFAULT_PARAMS = {
    "thresh_block":    21,
    "thresh_c":         5,
    "min_area":        80,
    "max_area":     60000,
    "size_threshold":  600,
    "min_circularity": 0.55,
    "morph_iter":       2,
    "clahe_clip":       2.0,
    "min_solidity":     0.70,
    "min_aspect":       0.45,
}

_lock = threading.Lock()
_state = {
    "counts":            [],
    "total":             0,
    "fps":               0.0,
    "active":            False,
    "stop_event":        None,
    "filter":            set(),
    "mode":              "general",
    "params":            dict(DEFAULT_PARAMS),
    "latest_frame":      None,   # most recent raw frame from the live feed
    # Sample-based matching
    "sample_contours":   [],     # contours for Hu-moment shape comparison
    "sample_hists":      [],     # LAB histograms for colour matching
    "sample_orb_descs":  [],     # ORB descriptors for feature matching (primary)
    "sample_thumbs":     [],     # base64 JPEG thumbnails shown in the UI
    "use_samples":       False,
    "shape_threshold":   0.30,   # max Hu-moment score (fallback; lower = stricter)
    "match_threshold":   0.35,   # min LAB-histogram correlation (higher = stricter)
}


# ── Camera enumeration ─────────────────────────────────────────────────────

def _friendly_names_windows() -> list:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -Class Camera | Where-Object Status -eq 'OK' "
             "| Sort-Object InstanceId | Select-Object -ExpandProperty FriendlyName"],
            capture_output=True, text=True, timeout=8,
        )
        return [n.strip() for n in out.stdout.splitlines() if n.strip()]
    except Exception:
        return []


def enumerate_cameras(max_index: int = 8) -> list:
    friendly = _friendly_names_windows() if sys.platform == "win32" else []
    cameras, name_ptr = [], 0
    for i in range(max_index):
        cap = cv2.VideoCapture(i, BACKEND)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            label = friendly[name_ptr] if name_ptr < len(friendly) else f"Camera {i}"
            cameras.append({"index": i, "label": label, "resolution": f"{w}×{h}"})
            name_ptr += 1
    return cameras


# ── LAB colour histogram (perceptually uniform; more lighting-robust than HSV) ──

def _compute_lab_hist(bgr_frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalised 2-D L*A* histogram of a masked region."""
    lab  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [0, 1], mask, [16, 16], [0, 256, 0, 256])
    cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
    return hist


def _hist_match(hist: np.ndarray, sample_hists: list, threshold: float) -> bool:
    for sh in sample_hists:
        if cv2.compareHist(hist, sh, cv2.HISTCMP_CORREL) >= threshold:
            return True
    return False


# ── ORB feature helpers ────────────────────────────────────────────────────

def _orb_descriptors(bgr_frame: np.ndarray, cnt: np.ndarray):
    """
    Extract ORB descriptors from the padded bounding-box ROI of a contour.
    Histogram-equalises the ROI first for lighting robustness.
    Returns a descriptor array or None when the ROI is too small.
    """
    x, y, w, h = cv2.boundingRect(cnt)
    pad = max(8, min(w, h) // 4)
    x1  = max(0, x - pad);               y1 = max(0, y - pad)
    x2  = min(bgr_frame.shape[1], x+w+pad); y2 = min(bgr_frame.shape[0], y+h+pad)
    roi = bgr_frame[y1:y2, x1:x2]
    if roi.shape[0] < 20 or roi.shape[1] < 20:
        return None
    gray = cv2.equalizeHist(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
    _, desc = _orb.detectAndCompute(gray, None)
    return desc if (desc is not None and len(desc) >= 4) else None


def _orb_best_score(desc, sample_descs: list):
    """
    Best Lowe-ratio-test similarity (0–1) against all stored sample descriptors.
    Returns None when inconclusive (too few keypoints on either side).
    """
    if desc is None or not sample_descs:
        return None
    best = None
    for sd in sample_descs:
        if sd is None or len(sd) < 2 or len(desc) < 2:
            continue
        try:
            matches = _bf.knnMatch(desc, sd, k=2)
            good    = sum(1 for m, n in matches if m.distance < 0.75 * n.distance)
            score   = good / max(len(desc), len(sd))
            best    = score if best is None else max(best, score)
        except Exception:
            continue
    return best


# ── Bounding-box IoU / NMS ─────────────────────────────────────────────────

def _box_iou(b1, b2) -> float:
    ix1 = max(b1[0], b2[0]);              iy1 = max(b1[1], b2[1])
    ix2 = min(b1[0]+b1[2], b2[0]+b2[2]); iy2 = min(b1[1]+b1[3], b2[1]+b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / union if union > 0 else 0.0


def _nms_contours(contours: list, iou_thresh: float = 0.45) -> list:
    """Bounding-box IoU NMS; larger area wins when contours overlap."""
    if len(contours) < 2:
        return list(contours)
    boxes = [cv2.boundingRect(c) for c in contours]
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][2]*boxes[i][3], reverse=True)
    keep  = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if _box_iou(boxes[i], boxes[j]) < iou_thresh]
    return [contours[i] for i in keep]


# ── Core detection pipeline ────────────────────────────────────────────────

def _run_detection_pipeline(frame: np.ndarray, params: dict) -> list:
    """
    Dual-path object detector:

    Path A — CLAHE → bilateral filter → adaptive threshold → morphological
             cleanup → distance-transform-guided contour separation.
             Handles well-lit, varied-background scenes without watershed.

    Path B — SimpleBlobDetector tuned for circular/elliptical blobs.
             Catches objects that threshold-based methods fragment or miss.

    Both paths are merged and deduplicated via bounding-box NMS.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clip = float(params.get("clahe_clip", 2.0))
    if clip > 0:
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    # ── Path A ────────────────────────────────────────────────────────────
    block = params["thresh_block"]
    block = block if block % 2 == 1 else block + 1
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block, params["thresh_c"],
    )
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    iters   = max(1, params["morph_iter"])
    cleaned = cv2.morphologyEx(thresh,  cv2.MORPH_CLOSE, kernel, iterations=iters)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN,  kernel, iterations=iters)

    # Distance transform: separate touching objects without full watershed
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    if dist.max() > 0:
        _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 255, 0)
        sure_fg    = np.uint8(sure_fg)
        # Dilate foreground seeds back toward original blob boundary
        expanded   = cv2.dilate(sure_fg, kernel, iterations=iters)
        expanded   = cv2.bitwise_and(expanded, cleaned)
        thresh_cnts, _ = cv2.findContours(
            expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        thresh_cnts, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ── Path B ────────────────────────────────────────────────────────────
    bp = cv2.SimpleBlobDetector_Params()
    bp.filterByArea        = True
    bp.minArea             = max(10.0, float(params["min_area"]) * 0.4)
    bp.maxArea             = float(params["max_area"])
    bp.filterByCircularity = True
    bp.minCircularity      = max(0.25, float(params["min_circularity"]) * 0.6)
    bp.filterByConvexity   = True
    bp.minConvexity        = 0.70
    bp.filterByInertia     = True
    bp.minInertiaRatio     = max(0.15, float(params.get("min_aspect", 0.45)) * 0.5)
    bp.minDistBetweenBlobs = 5.0
    detector = cv2.SimpleBlobDetector_create(bp)

    blob_cnts = []
    for kp in detector.detect(cv2.bitwise_not(blurred)) + detector.detect(blurred):
        cx_, cy_ = int(kp.pt[0]), int(kp.pt[1])
        r = max(5, int(kp.size / 2))
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        pts    = np.array(
            [[cx_ + int(r * np.cos(a)), cy_ + int(r * np.sin(a))] for a in angles],
            dtype=np.int32,
        ).reshape(-1, 1, 2)
        blob_cnts.append(pts)

    return _nms_contours(list(thresh_cnts) + blob_cnts)


# ── Contour filter & tablet/bead classifier ───────────────────────────────

def _filter_contours(frame: np.ndarray, contours: list, params: dict,
                     sample_hists: list = None,     match_threshold: float = 0.35,
                     sample_contours: list = None,  shape_threshold: float = 0.30,
                     sample_orb_descs: list = None):
    """
    Geometric filter (area, circularity, solidity, aspect ratio), then —
    when a sample is loaded — a three-tier matching gate:

      1. ORB feature matching   — discriminative local features (primary).
         Uses Lowe's ratio test; accepts if any sample yields ≥ 12 % good matches.
      2. Hu-moment comparison   — scale/rotation-invariant geometry (fallback when
         ORB is inconclusive, e.g. smooth textureless objects).
      3. LAB histogram          — perceptually-uniform colour (secondary gate,
         confirms colour similarity after shape is accepted).

    Returns (tablets, beads).
    """
    min_sol = float(params.get("min_solidity", 0.70))
    min_asp = float(params.get("min_aspect",   0.45))
    tablets, beads = [], []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < params["min_area"] or area > params["max_area"]:
            continue
        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue

        circularity = 4 * math.pi * area / perimeter ** 2
        if circularity < params["min_circularity"]:
            continue

        hull      = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0 and (area / hull_area) < min_sol:
            continue

        if len(cnt) >= 5:
            (_, _), (ma, Mi), _ = cv2.fitEllipse(cnt)
            long_ax  = max(ma, Mi); short_ax = min(ma, Mi)
            aspect   = short_ax / long_ax if long_ax > 0 else 0.0
        else:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = min(w, h) / max(w, h) if max(w, h) > 0 else 0.0
        if aspect < min_asp:
            continue

        # ── Sample matching ────────────────────────────────────────────
        if sample_contours or sample_orb_descs or sample_hists:
            shape_ok = False

            # Tier 1: ORB (best for objects with texture/edges)
            if sample_orb_descs:
                desc      = _orb_descriptors(frame, cnt)
                orb_score = _orb_best_score(desc, sample_orb_descs)
                if orb_score is not None:
                    shape_ok = orb_score >= 0.12

            # Tier 2: Hu moments (fallback for smooth/flat objects)
            if not shape_ok and sample_contours:
                valid = [sc for sc in sample_contours if len(sc) >= 5]
                if valid:
                    best_hu = min(
                        cv2.matchShapes(cnt, sc, cv2.CONTOURS_MATCH_I2, 0)
                        for sc in valid
                    )
                    shape_ok = best_hu <= shape_threshold

            if not shape_ok:
                continue

            # Tier 3: LAB colour confirmation
            if sample_hists:
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask, [cnt], -1, 255, -1)
                hist = _compute_lab_hist(frame, mask)
                if not _hist_match(hist, sample_hists, match_threshold):
                    continue

        if area <= params["size_threshold"]:
            beads.append(cnt)
        else:
            tablets.append(cnt)

    return tablets, beads


# ── Public detector ────────────────────────────────────────────────────────

def detect_tablets_beads(frame: np.ndarray, params: dict,
                         sample_hists: list = None,    match_threshold: float = 0.35,
                         sample_contours: list = None, shape_threshold: float = 0.30,
                         sample_orb_descs: list = None):
    """Run full detection pipeline with optional sample-based matching."""
    raw = _run_detection_pipeline(frame, params)
    tablets, beads = _filter_contours(
        frame, raw, params,
        sample_hists,    match_threshold,
        sample_contours, shape_threshold,
        sample_orb_descs,
    )
    annotated = frame.copy()

    for cnt in tablets:
        if len(cnt) >= 5:
            ellipse = cv2.fitEllipse(cnt)
            cv2.ellipse(annotated, ellipse, (0, 230, 80), 2)
            cx, cy = int(ellipse[0][0]), int(ellipse[0][1])
        else:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 230, 80), 2)
            cx, cy = x + w // 2, y + h // 2
        cv2.putText(annotated, "T", (cx - 6, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 80), 1)

    for cnt in beads:
        (bx, by), br = cv2.minEnclosingCircle(cnt)
        cv2.circle(annotated, (int(bx), int(by)), int(br), (0, 180, 255), 2)
        cv2.putText(annotated, "B", (int(bx) - 5, int(by) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1)

    n_t, n_b = len(tablets), len(beads)
    cv2.rectangle(annotated, (4, 4), (240, 100), (15, 15, 15), -1)
    cv2.putText(annotated, f"Tablets : {n_t}", (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 80), 2)
    cv2.putText(annotated, f"Beads   : {n_b}", (12, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 180, 255), 2)

    return annotated, {"tablet": n_t, "bead": n_b}


# ── MJPEG generator ────────────────────────────────────────────────────────

def generate_frames(stop_event: threading.Event, cam_index: int):
    cap = cv2.VideoCapture(cam_index, BACKEND)
    if not cap.isOpened():
        with _lock:
            _state["active"] = False
        return

    prev_time = time.time()
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            with _lock:
                _state["latest_frame"] = frame.copy()
                mode             = _state["mode"]
                params           = dict(_state["params"])
                allowed          = frozenset(_state["filter"])
                use_samples      = _state["use_samples"]
                sample_hists     = list(_state["sample_hists"])     if use_samples else []
                sample_contours  = list(_state["sample_contours"])  if use_samples else []
                sample_orb_descs = list(_state["sample_orb_descs"]) if use_samples else []
                match_threshold  = _state["match_threshold"]
                shape_threshold  = _state["shape_threshold"]

            if mode == "custom":
                annotated, counts = detect_tablets_beads(
                    frame, params,
                    sample_hists,    match_threshold,
                    sample_contours, shape_threshold,
                    sample_orb_descs,
                )
                counts_list = [{"label": k, "count": v} for k, v in counts.items()]
                total = sum(counts.values())
            else:
                results = model.predict(frame, conf=0.4, verbose=False)
                result  = results[0]
                if allowed:
                    keep = [i for i, cls in enumerate(result.boxes.cls)
                            if result.names[int(cls)] in allowed]
                    result.boxes = result.boxes[keep]
                labels      = [result.names[int(cls)] for cls in result.boxes.cls]
                counts_list = [{"label": l, "count": c}
                               for l, c in sorted(Counter(labels).items())]
                total     = len(labels)
                annotated = result.plot()

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

            with _lock:
                _state["counts"] = counts_list
                _state["total"]  = total
                _state["fps"]    = round(fps, 1)

            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
    finally:
        cap.release()
        with _lock:
            _state.update({"active": False, "counts": [], "total": 0, "fps": 0.0,
                           "latest_frame": None})


# ── Standard routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/cameras")
def cameras():
    return jsonify(enumerate_cameras())


@app.route("/classes")
def classes():
    return jsonify(COCO_GROUPS)


@app.route("/default_params")
def default_params():
    return jsonify(DEFAULT_PARAMS)


@app.route("/mode", methods=["POST"])
def set_mode():
    data = request.get_json(force=True) or {}
    mode = data.get("mode", "general")
    with _lock:
        _state["mode"] = mode
    return jsonify({"ok": True, "mode": mode})


@app.route("/params", methods=["POST"])
def set_params():
    data = request.get_json(force=True) or {}
    with _lock:
        _state["params"].update(
            {k: v for k, v in data.items() if k in DEFAULT_PARAMS}
        )
    return jsonify({"ok": True})


@app.route("/params/reset", methods=["POST"])
def reset_params():
    with _lock:
        _state["params"] = dict(DEFAULT_PARAMS)
    return jsonify(DEFAULT_PARAMS)


@app.route("/camera/filter", methods=["POST"])
def camera_filter():
    data = request.get_json(force=True) or {}
    with _lock:
        _state["filter"] = set(data.get("classes", []))
    return jsonify({"ok": True})


@app.route("/video_feed")
def video_feed():
    cam_index = request.args.get("cam", 0, type=int)
    with _lock:
        if _state["active"]:
            return jsonify({"error": "Camera already in use"}), 409
        stop_event = threading.Event()
        _state["active"]     = True
        _state["stop_event"] = stop_event
    return Response(
        generate_frames(stop_event, cam_index),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/camera/stop", methods=["POST"])
def camera_stop():
    with _lock:
        ev = _state.get("stop_event")
        if ev:
            ev.set()
        _state["filter"] = set()
    return jsonify({"ok": True})


@app.route("/counts")
def counts():
    with _lock:
        return jsonify({
            "counts": _state["counts"],
            "total":  _state["total"],
            "fps":    _state["fps"],
            "active": _state["active"],
            "mode":   _state["mode"],
        })


# ── Sample management ──────────────────────────────────────────────────────

def _find_sample_contours(frame: np.ndarray, params: dict) -> list:
    """
    Multi-strategy detector for uploaded photos (plain/contrasting backgrounds).
    Strategy 1: Otsu global threshold — ideal for high-contrast clean backgrounds.
    Strategy 2: CLAHE + adaptive threshold — fallback for complex backgrounds.
    Shape filters are progressively relaxed until objects are found.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    iters  = max(1, params["morph_iter"])

    def _clean(t):
        c = cv2.morphologyEx(t, cv2.MORPH_CLOSE, kernel, iterations=iters)
        return cv2.morphologyEx(c, cv2.MORPH_OPEN, kernel, iterations=iters)

    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    _, otsu_bin   = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts_otsu, _  = cv2.findContours(_clean(otsu_bin), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    clip = float(params.get("clahe_clip", 2.0))
    if clip > 0:
        gray    = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    block = params["thresh_block"]
    block = block if block % 2 == 1 else block + 1
    adapt_bin     = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, block, params["thresh_c"])
    cnts_adapt, _ = cv2.findContours(_clean(adapt_bin), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw = list(cnts_otsu if len(cnts_otsu) >= len(cnts_adapt) else cnts_adapt)

    for circ_floor in (params["min_circularity"], 0.35, 0.20):
        tweaked = dict(params)
        tweaked["min_circularity"] = circ_floor
        tweaked["min_solidity"]    = max(0.45, float(params.get("min_solidity", 0.70)) - 0.15)
        tweaked["min_aspect"]      = max(0.20, float(params.get("min_aspect",   0.45)) - 0.15)
        detected = sum(_filter_contours(frame, raw, tweaked), [])
        if detected:
            return detected
    return []


def _contour_to_silhouette_b64(cnt: np.ndarray, frame: np.ndarray) -> str:
    """Grey silhouette + green outline thumbnail; returns base64 JPEG."""
    x, y, w, h = cv2.boundingRect(cnt)
    pad = 12
    x1 = max(0, x - pad);              y1 = max(0, y - pad)
    x2 = min(frame.shape[1], x+w+pad); y2 = min(frame.shape[0], y+h+pad)

    crop = frame[y1:y2, x1:x2].copy()
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    mask_crop  = mask[y1:y2, x1:x2]
    silhouette = np.zeros_like(crop)
    silhouette[mask_crop == 255] = (220, 220, 220)

    thumb   = cv2.addWeighted(crop, 0.40, silhouette, 0.60, 0)
    shifted = (cnt - np.array([[[x1, y1]]])).astype(np.int32)
    cv2.drawContours(thumb, [shifted], -1, (0, 230, 80), 2)

    _, tbuf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(tbuf).decode()


def _extract_sample_features(frame: np.ndarray, cnt: np.ndarray):
    """Compute LAB histogram, ORB descriptors, and silhouette thumbnail for a contour."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, -1)
    lab_hist = _compute_lab_hist(frame, mask)
    orb_desc = _orb_descriptors(frame, cnt)
    thumb    = _contour_to_silhouette_b64(cnt, frame)
    return lab_hist, orb_desc, thumb


@app.route("/samples", methods=["GET"])
def samples_get():
    with _lock:
        return jsonify({
            "count":           len(_state["sample_contours"]),
            "thumbs":          _state["sample_thumbs"],
            "use_samples":     _state["use_samples"],
            "shape_threshold": _state["shape_threshold"],
            "match_threshold": _state["match_threshold"],
        })


@app.route("/samples/capture", methods=["POST"])
def samples_capture():
    """
    Learn target object from the current live-feed frame.

    Runs the same dual-path detection pipeline used for counting, then selects
    the largest object(s) whose centroid falls within the central 60 % of the
    frame (where the user holds the object).  Falls back to the photo-oriented
    Otsu/adaptive detector if the pipeline finds nothing in the center zone.
    """
    with _lock:
        frame = _state.get("latest_frame")
        if frame is None:
            return jsonify({"error": "Camera not active — start the live feed first"}), 400
        frame  = frame.copy()
        params = dict(_state["params"])

    h, w = frame.shape[:2]
    cx_min, cx_max = int(w * 0.20), int(w * 0.80)
    cy_min, cy_max = int(h * 0.20), int(h * 0.80)

    raw = _run_detection_pipeline(frame, params)

    center_cnts = []
    for cnt in raw:
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx_c = int(M["m10"] / M["m00"])
        cy_c = int(M["m01"] / M["m00"])
        area = cv2.contourArea(cnt)
        if (cx_min <= cx_c <= cx_max and cy_min <= cy_c <= cy_max
                and area >= params["min_area"] * 0.3):
            center_cnts.append((area, cnt))

    if center_cnts:
        center_cnts.sort(key=lambda t: t[0], reverse=True)
        detected = [c for _, c in center_cnts[:3]]
    else:
        detected = _find_sample_contours(frame, params)
        if not detected:
            return jsonify({
                "error": "No object detected — centre the object in the frame, "
                         "ensure good lighting, and try again."
            }), 400
        detected = sorted(detected, key=cv2.contourArea, reverse=True)[:3]

    new_contours, new_hists, new_orb_descs, new_thumbs = [], [], [], []
    for cnt in detected:
        hist, desc, thumb = _extract_sample_features(frame, cnt)
        new_contours.append(cnt)
        new_hists.append(hist)
        new_orb_descs.append(desc)
        new_thumbs.append(thumb)

    with _lock:
        _state["sample_contours"].extend(new_contours)
        _state["sample_hists"].extend(new_hists)
        _state["sample_orb_descs"].extend(new_orb_descs)
        _state["sample_thumbs"].extend(new_thumbs)
        _state["use_samples"] = True
        total = len(_state["sample_contours"])

    return jsonify({"added": len(new_contours), "total": total, "thumbs": new_thumbs})


@app.route("/samples/add", methods=["POST"])
def samples_add():
    """
    Upload a photo → detect objects → store as matching templates.
    Images are downscaled to ≤ 1024 px so params calibrated for webcam frames work correctly.
    """
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image provided"}), 400

    buf       = np.frombuffer(file.read(), dtype=np.uint8)
    frame_raw = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame_raw is None:
        return jsonify({"error": "Cannot decode image"}), 400

    h, w  = frame_raw.shape[:2]
    scale = min(1024 / max(h, w), 1.0)
    frame = (cv2.resize(frame_raw, (int(w * scale), int(h * scale)),
                        interpolation=cv2.INTER_AREA)
             if scale < 1.0 else frame_raw)

    with _lock:
        params = dict(_state["params"])

    detected = _find_sample_contours(frame, params)
    if not detected:
        return jsonify({
            "added": 0, "total": 0, "thumbs": [],
            "message": "No objects detected. Photograph on a plain background "
                       "or loosen Min Circularity in parameters.",
        })

    new_contours, new_hists, new_orb_descs, new_thumbs = [], [], [], []
    for cnt in detected:
        hist, desc, thumb = _extract_sample_features(frame, cnt)
        new_contours.append(cnt)
        new_hists.append(hist)
        new_orb_descs.append(desc)
        new_thumbs.append(thumb)

    with _lock:
        _state["sample_contours"].extend(new_contours)
        _state["sample_hists"].extend(new_hists)
        _state["sample_orb_descs"].extend(new_orb_descs)
        _state["sample_thumbs"].extend(new_thumbs)
        _state["use_samples"] = True
        total = len(_state["sample_contours"])

    return jsonify({"added": len(new_contours), "total": total, "thumbs": new_thumbs})


@app.route("/samples/clear", methods=["POST"])
def samples_clear():
    with _lock:
        _state["sample_contours"]  = []
        _state["sample_hists"]     = []
        _state["sample_orb_descs"] = []
        _state["sample_thumbs"]    = []
        _state["use_samples"]      = False
    return jsonify({"ok": True})


@app.route("/samples/config", methods=["POST"])
def samples_config():
    data = request.get_json(force=True) or {}
    with _lock:
        if "use_samples"     in data:
            _state["use_samples"]     = bool(data["use_samples"])
        if "shape_threshold" in data:
            _state["shape_threshold"] = float(data["shape_threshold"])
        if "match_threshold" in data:
            _state["match_threshold"] = float(data["match_threshold"])
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True, use_reloader=False)
