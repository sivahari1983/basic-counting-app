import pytest
import numpy as np
import cv2
from app import app as flask_app, _state, _lock, DEFAULT_PARAMS


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


@pytest.fixture(autouse=True)
def reset_state():
    """Reset _state to a clean baseline before every test."""
    with _lock:
        _state.update({
            "counts": [], "total": 0, "fps": 0.0,
            "active": False, "stop_event": None,
            "filter": set(), "mode": "general",
            "params": dict(DEFAULT_PARAMS),
            "latest_frame": None,
            "sample_contours": [], "sample_hists": [],
            "sample_orb_descs": [], "sample_thumbs": [],
            "use_samples": False,
            "shape_threshold": 0.30, "match_threshold": 0.35,
        })
    yield


@pytest.fixture
def grey_frame():
    """640×480 plain grey frame — neutral background for detection tests."""
    return np.full((480, 640, 3), 200, dtype=np.uint8)


@pytest.fixture
def frame_with_circle(grey_frame):
    """Grey frame with one dark filled circle (~radius 40) simulating a tablet/bead."""
    cv2.circle(grey_frame, (320, 240), 40, (40, 40, 40), -1)
    return grey_frame


@pytest.fixture
def frame_with_two_circles(grey_frame):
    """Grey frame with two separated dark circles."""
    cv2.circle(grey_frame, (200, 240), 35, (40, 40, 40), -1)
    cv2.circle(grey_frame, (440, 240), 35, (40, 40, 40), -1)
    return grey_frame
