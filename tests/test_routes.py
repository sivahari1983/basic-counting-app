"""
Route-level tests using Flask test client.
One behaviour per test; no real camera or YOLO inference involved.
"""
import pytest
from app import _state, _lock, DEFAULT_PARAMS


# ── GET routes ─────────────────────────────────────────────────────────────

def test_index_returns_200(client):
    assert client.get("/").status_code == 200


def test_cameras_returns_list(client):
    rv = client.get("/cameras")
    assert rv.status_code == 200
    assert isinstance(rv.get_json(), list)


def test_classes_returns_dict(client):
    rv = client.get("/classes")
    assert rv.status_code == 200
    data = rv.get_json()
    assert isinstance(data, dict)
    assert len(data) > 0


def test_default_params_contains_all_keys(client):
    rv = client.get("/default_params")
    assert rv.status_code == 200
    data = rv.get_json()
    for key in DEFAULT_PARAMS:
        assert key in data


def test_counts_returns_required_fields(client):
    rv = client.get("/counts")
    assert rv.status_code == 200
    data = rv.get_json()
    for key in ("counts", "total", "fps", "active", "mode"):
        assert key in data


def test_samples_get_returns_required_fields(client):
    rv = client.get("/samples")
    assert rv.status_code == 200
    data = rv.get_json()
    for key in ("count", "thumbs", "use_samples", "shape_threshold", "match_threshold"):
        assert key in data


# ── Mode ───────────────────────────────────────────────────────────────────

def test_set_mode_general(client):
    client.post("/mode", json={"mode": "custom"})
    rv = client.post("/mode", json={"mode": "general"})
    assert rv.status_code == 200
    with _lock:
        assert _state["mode"] == "general"


def test_set_mode_custom(client):
    rv = client.post("/mode", json={"mode": "custom"})
    assert rv.status_code == 200
    with _lock:
        assert _state["mode"] == "custom"


# ── Params ─────────────────────────────────────────────────────────────────

def test_set_params_updates_state(client):
    rv = client.post("/params", json={"min_area": 150})
    assert rv.status_code == 200
    with _lock:
        assert _state["params"]["min_area"] == 150


def test_set_params_ignores_unknown_keys(client):
    rv = client.post("/params", json={"unknown_key": 999})
    assert rv.status_code == 200
    with _lock:
        assert "unknown_key" not in _state["params"]


def test_reset_params_restores_defaults(client):
    client.post("/params", json={"min_area": 999, "max_area": 1})
    rv = client.post("/params/reset")
    assert rv.status_code == 200
    with _lock:
        assert _state["params"]["min_area"] == DEFAULT_PARAMS["min_area"]
        assert _state["params"]["max_area"] == DEFAULT_PARAMS["max_area"]


# ── Class filter ───────────────────────────────────────────────────────────

def test_camera_filter_updates_state(client):
    rv = client.post("/camera/filter", json={"classes": ["cat", "dog"]})
    assert rv.status_code == 200
    with _lock:
        assert "cat" in _state["filter"]
        assert "dog" in _state["filter"]


def test_camera_filter_empty_clears_filter(client):
    client.post("/camera/filter", json={"classes": ["cat"]})
    rv = client.post("/camera/filter", json={"classes": []})
    assert rv.status_code == 200
    with _lock:
        assert len(_state["filter"]) == 0


# ── Samples ────────────────────────────────────────────────────────────────

def test_samples_clear_resets_state(client):
    with _lock:
        _state["sample_contours"] = [None]
        _state["sample_hists"]    = [None]
        _state["use_samples"]     = True
    rv = client.post("/samples/clear")
    assert rv.status_code == 200
    with _lock:
        assert _state["sample_contours"] == []
        assert _state["sample_hists"]    == []
        assert _state["use_samples"]     is False


def test_samples_config_use_samples(client):
    rv = client.post("/samples/config", json={"use_samples": True})
    assert rv.status_code == 200
    with _lock:
        assert _state["use_samples"] is True


def test_samples_config_shape_threshold(client):
    rv = client.post("/samples/config", json={"shape_threshold": 0.20})
    assert rv.status_code == 200
    with _lock:
        assert abs(_state["shape_threshold"] - 0.20) < 1e-9


def test_samples_config_match_threshold(client):
    rv = client.post("/samples/config", json={"match_threshold": 0.60})
    assert rv.status_code == 200
    with _lock:
        assert abs(_state["match_threshold"] - 0.60) < 1e-9


def test_capture_without_active_frame_returns_400(client):
    rv = client.post("/samples/capture")
    assert rv.status_code == 400
    assert "error" in rv.get_json()


def test_video_feed_rejects_second_start(client):
    with _lock:
        _state["active"] = True
    rv = client.get("/video_feed?cam=0")
    assert rv.status_code == 409
    with _lock:
        _state["active"] = False
