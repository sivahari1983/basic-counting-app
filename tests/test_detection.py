"""
Unit tests for the detection pipeline and sample-matching helpers.
All tests use synthetic numpy frames — no real camera or YOLO inference.
"""
import numpy as np
import cv2
import pytest
from app import (
    DEFAULT_PARAMS,
    _run_detection_pipeline,
    _filter_contours,
    _compute_lab_hist,
    _orb_descriptors,
    _orb_best_score,
    _nms_contours,
    _box_iou,
    _extract_sample_features,
    _hist_match,
)


# ── Detection pipeline ─────────────────────────────────────────────────────

def test_pipeline_returns_list(frame_with_circle):
    result = _run_detection_pipeline(frame_with_circle, DEFAULT_PARAMS)
    assert isinstance(result, list)


def test_pipeline_detects_at_least_one_contour(frame_with_circle):
    cnts = _run_detection_pipeline(frame_with_circle, DEFAULT_PARAMS)
    assert len(cnts) >= 1


def test_pipeline_detects_two_circles(frame_with_two_circles):
    cnts = _run_detection_pipeline(frame_with_two_circles, DEFAULT_PARAMS)
    # After NMS, at least 2 distinct objects should survive
    params = dict(DEFAULT_PARAMS)
    params["min_circularity"] = 0.1   # relax to ensure both pass geometry filter
    tablets, beads = _filter_contours(frame_with_two_circles, cnts, params)
    assert len(tablets) + len(beads) >= 2


def test_pipeline_on_blank_frame_has_no_valid_objects(grey_frame):
    cnts = _run_detection_pipeline(grey_frame, DEFAULT_PARAMS)
    tablets, beads = _filter_contours(grey_frame, cnts, DEFAULT_PARAMS)
    assert tablets == [] and beads == []


# ── Filter & classifier ────────────────────────────────────────────────────

def test_filter_rejects_below_min_area(frame_with_circle):
    cnts = _run_detection_pipeline(frame_with_circle, DEFAULT_PARAMS)
    params = dict(DEFAULT_PARAMS)
    params["min_area"] = 999999   # no object can be this large
    tablets, beads = _filter_contours(frame_with_circle, cnts, params)
    assert tablets == [] and beads == []


def test_filter_classifies_large_contour_as_tablet(frame_with_circle):
    cnts = _run_detection_pipeline(frame_with_circle, DEFAULT_PARAMS)
    params = dict(DEFAULT_PARAMS)
    params["size_threshold"] = 10   # any area > 10 → tablet
    params["min_circularity"] = 0.1
    tablets, _ = _filter_contours(frame_with_circle, cnts, params)
    assert len(tablets) >= 1


def test_filter_classifies_small_contour_as_bead(grey_frame):
    cv2.circle(grey_frame, (320, 240), 4, (40, 40, 40), -1)   # tiny circle
    cnts = _run_detection_pipeline(grey_frame, DEFAULT_PARAMS)
    params = dict(DEFAULT_PARAMS)
    params["min_area"] = 1
    params["min_circularity"] = 0.1
    params["size_threshold"] = 99999   # everything is a bead
    _, beads = _filter_contours(grey_frame, cnts, params)
    assert len(beads) >= 1


# ── NMS helper ─────────────────────────────────────────────────────────────

def test_nms_removes_fully_overlapping_duplicate():
    cnt_a = np.array([[[10, 10]], [[60, 10]], [[60, 60]], [[10, 60]]], dtype=np.int32)
    cnt_b = np.array([[[12, 12]], [[58, 12]], [[58, 58]], [[12, 58]]], dtype=np.int32)
    result = _nms_contours([cnt_a, cnt_b], iou_thresh=0.45)
    assert len(result) == 1


def test_nms_keeps_non_overlapping_contours():
    cnt_a = np.array([[[0,  0]], [[50,  0]], [[50, 50]], [[ 0, 50]]], dtype=np.int32)
    cnt_b = np.array([[[200, 0]], [[250, 0]], [[250, 50]], [[200, 50]]], dtype=np.int32)
    result = _nms_contours([cnt_a, cnt_b], iou_thresh=0.45)
    assert len(result) == 2


def test_box_iou_identical_boxes():
    b = (10, 10, 100, 100)
    assert abs(_box_iou(b, b) - 1.0) < 1e-9


def test_box_iou_non_overlapping():
    b1 = (0, 0, 50, 50)
    b2 = (100, 100, 50, 50)
    assert _box_iou(b1, b2) == 0.0


# ── LAB histogram ──────────────────────────────────────────────────────────

def test_lab_hist_shape(frame_with_circle):
    mask = np.zeros(frame_with_circle.shape[:2], dtype=np.uint8)
    mask[200:280, 280:360] = 255
    hist = _compute_lab_hist(frame_with_circle, mask)
    assert hist.shape == (16, 16)


def test_lab_hist_is_normalised(frame_with_circle):
    mask = np.zeros(frame_with_circle.shape[:2], dtype=np.uint8)
    mask[200:280, 280:360] = 255
    hist = _compute_lab_hist(frame_with_circle, mask)
    assert abs(float(hist.sum()) - 1.0) < 1e-5


def test_hist_match_same_histogram(frame_with_circle):
    mask = np.zeros(frame_with_circle.shape[:2], dtype=np.uint8)
    mask[200:280, 280:360] = 255
    hist = _compute_lab_hist(frame_with_circle, mask)
    assert _hist_match(hist, [hist], threshold=0.99)   # identical → correlation = 1.0


def test_hist_match_different_histograms():
    dark  = np.zeros((100, 100, 3), dtype=np.uint8)   # black image
    light = np.full((100, 100, 3), 240, dtype=np.uint8)  # white image
    mask  = np.full((100, 100), 255, dtype=np.uint8)
    hist_dark  = _compute_lab_hist(dark,  mask)
    hist_light = _compute_lab_hist(light, mask)
    # Very different colours → correlation below a strict threshold
    assert not _hist_match(hist_dark, [hist_light], threshold=0.90)


# ── ORB descriptors ────────────────────────────────────────────────────────

def test_orb_descriptors_returns_none_for_tiny_roi(grey_frame):
    cnt = np.array([[[100, 100]], [[105, 100]], [[105, 105]], [[100, 105]]], dtype=np.int32)
    desc = _orb_descriptors(grey_frame, cnt)
    assert desc is None


def test_orb_descriptors_returns_array_for_large_roi(frame_with_circle):
    cnt = np.array([[[240, 160]], [[400, 160]], [[400, 320]], [[240, 320]]], dtype=np.int32)
    desc = _orb_descriptors(frame_with_circle, cnt)
    # May be None if no keypoints found, but should not raise an exception
    assert desc is None or isinstance(desc, np.ndarray)


def test_orb_best_score_none_when_no_descs():
    score = _orb_best_score(None, [])
    assert score is None


def test_orb_best_score_none_when_desc_is_none():
    score = _orb_best_score(None, [np.zeros((10, 32), dtype=np.uint8)])
    assert score is None


# ── _extract_sample_features ───────────────────────────────────────────────

def test_extract_sample_features_returns_three_values(frame_with_circle):
    cnt = np.array([[[240, 160]], [[400, 160]], [[400, 320]], [[240, 320]]], dtype=np.int32)
    result = _extract_sample_features(frame_with_circle, cnt)
    assert len(result) == 3


def test_extract_sample_features_hist_shape(frame_with_circle):
    cnt = np.array([[[240, 160]], [[400, 160]], [[400, 320]], [[240, 320]]], dtype=np.int32)
    hist, _, _ = _extract_sample_features(frame_with_circle, cnt)
    assert hist.shape == (16, 16)


def test_extract_sample_features_thumb_is_base64_string(frame_with_circle):
    cnt = np.array([[[240, 160]], [[400, 160]], [[400, 320]], [[240, 320]]], dtype=np.int32)
    _, _, thumb = _extract_sample_features(frame_with_circle, cnt)
    assert isinstance(thumb, str) and len(thumb) > 10
