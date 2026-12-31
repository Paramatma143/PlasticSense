"""Regression tests for the live-camera repair.

Covers real-frame validation on open, an open-but-silent V4L2 node, automatic
recovery after failed reads, resource release on close, and multiple browser
clients sharing the single capture owner's latest frame.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from itertools import islice

import numpy as np

from plasticsense.services.camera import (
    STREAM_CAMERA_UNAVAILABLE,
    CameraStreamService,
)


class _FakeCapture:
    """Minimal VideoCapture stand-in for open/read validation tests."""

    def __init__(self, opened=True, frames=None):
        self._opened = opened
        self._frames = list(frames or [])
        self.released = False
        self.read_count = 0

    def isOpened(self):
        return self._opened

    def set(self, *_args):
        return True

    def get(self, prop):
        return 30.0 if prop == 5 else 0  # CAP_PROP_FPS, everything else

    def read(self):
        self.read_count += 1
        if self._frames:
            return True, np.copy(self._frames.pop(0))
        return False, None

    def release(self):
        self.released = True


class _OpenedCap:
    """Capture handle that always returns a fresh frame."""

    def __init__(self, frame):
        self._frame = frame
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        return True, np.copy(self._frame)

    def release(self):
        self.released = True


class _SilentCap(_OpenedCap):
    """Opened handle whose read() never succeeds."""

    def __init__(self, frame):
        super().__init__(frame)
        self.read_count = 0

    def read(self):
        self.read_count += 1
        return False, None


class _InvalidDetector:
    def predict_frame(self, **kwargs):
        from ml.decision import RecyclingDecision, RecyclingStatus

        return RecyclingDecision(
            status=RecyclingStatus.NO_DETECTION.value,
            is_valid=False,
            primary_material=None,
            primary_confidence=0.0,
            primary_detection=None,
            detections=[],
            confidence_threshold=0.35,
            fps=30.0,
            inference_time_ms=1.0,
            frame_id=kwargs["frame_id"],
        )

    def annotate_frame(self, frame, **kwargs):
        return np.copy(frame)


def _bare_service(source="/dev/fake-camera"):
    svc = object.__new__(CameraStreamService)
    svc.source = source
    svc.roi = None
    return svc


def _service(cap):
    svc = object.__new__(CameraStreamService)
    attrs = dict(
        cap=cap,
        is_sample_mode=False,
        active_sample_image=None,
        demo_images=[],
        _running=True,
        _thread=None,
        fps=0.0,
        frame_count=0,
        detector=_InvalidDetector(),
        conf_threshold=0.35,
        roi=None,
        min_box_area=0.0,
        max_box_area=1.0,
        min_roi_overlap=0.0,
        confirm_frames=1,
        debug=False,
        camera_available=False,
        camera_error=None,
        stream_state=STREAM_CAMERA_UNAVAILABLE,
        _confirm_materials=[],
        _last_reconnect_attempt=0.0,
        latest_raw_frame=None,
        latest_annotated_frame=None,
        latest_decision=None,
        latest_intake_raw_frame=None,
        latest_intake_annotated_frame=None,
        latest_intake_decision=None,
        latest_intake_frame_id=-1,
        _inference_paused=False,
        platform_guard=False,
        foreground_guard=False,
        detect_candidates=False,
        candidate_conf=0.15,
    )
    attrs["_intake_history"] = OrderedDict()
    for key, value in attrs.items():
        setattr(svc, key, value)
    svc._lock = threading.RLock()
    return svc


def _run_until(svc, predicate, timeout=2.0):
    thread = threading.Thread(target=svc._capture_loop, daemon=True)
    thread.start()
    deadline = time.time() + timeout
    while time.time() < deadline and not predicate():
        time.sleep(0.01)
    svc._running = False
    thread.join(timeout=2.0)
    assert not thread.is_alive(), "capture loop did not stop"


# ---------------------------------------------------------------------------
# Opening / first-frame validation
# ---------------------------------------------------------------------------
def test_open_camera_rejects_busy_device(monkeypatch):
    cap = _FakeCapture(opened=False)
    monkeypatch.setattr(
        "plasticsense.services.camera.cv2.VideoCapture", lambda *a, **k: cap
    )

    assert _bare_service()._open_camera() is None
    assert cap.released is True


def test_open_camera_rejects_open_but_no_frames(monkeypatch):
    cap = _FakeCapture(opened=True, frames=[])
    monkeypatch.setattr(
        "plasticsense.services.camera.cv2.VideoCapture", lambda *a, **k: cap
    )
    monkeypatch.setattr("plasticsense.services.camera.time.sleep", lambda _s: None)

    assert _bare_service()._open_camera() is None
    assert cap.read_count == 5
    assert cap.released is True


def test_open_camera_accepts_a_real_first_frame(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cap = _FakeCapture(opened=True, frames=[frame])
    monkeypatch.setattr(
        "plasticsense.services.camera.cv2.VideoCapture", lambda *a, **k: cap
    )

    opened = _bare_service()._open_camera()

    assert opened is cap
    assert cap.read_count == 1
    assert cap.released is False


# ---------------------------------------------------------------------------
# Failed reads / recovery
# ---------------------------------------------------------------------------
def test_failed_reads_recover_without_restarting_the_app():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    dead = _SilentCap(frame)
    svc = _service(dead)
    good = _OpenedCap(frame)
    reconnect_calls = []

    def reconnect():
        reconnect_calls.append(True)
        svc.cap = good
        return True

    svc._attempt_reconnect = reconnect  # type: ignore[method-assign]

    _run_until(svc, lambda: svc.camera_available and svc.frame_count >= 2)

    assert reconnect_calls == [True]
    assert svc.camera_available is True
    assert svc.camera_error is None


def test_failed_reads_without_recovery_report_camera_unavailable():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    svc = _service(_SilentCap(frame))
    svc._attempt_reconnect = lambda: False  # type: ignore[method-assign]

    _run_until(svc, lambda: svc.frame_count >= 2)

    assert svc.camera_available is False
    assert svc.stream_state == STREAM_CAMERA_UNAVAILABLE
    assert "read failed" in (svc.camera_error or "").lower()


def test_close_releases_the_single_capture_handle():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    cap = _OpenedCap(frame)
    svc = _service(cap)

    svc.close()

    assert svc._running is False
    assert cap.released is True
    assert svc.cap is None


# ---------------------------------------------------------------------------
# Concurrent browser clients share the capture owner's frames
# ---------------------------------------------------------------------------
def test_concurrent_mjpeg_clients_each_receive_valid_frames():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    svc = _service(_OpenedCap(frame))
    svc.latest_annotated_frame = frame
    results = {1: [], 2: []}

    def consume(client_id):
        results[client_id] = list(islice(svc.generate_mjpeg_stream(), 5))

    clients = [
        threading.Thread(target=consume, args=(1,)),
        threading.Thread(target=consume, args=(2,)),
    ]
    for client in clients:
        client.start()
    for client in clients:
        client.join(timeout=2.0)
    svc._running = False

    for chunks in results.values():
        assert len(chunks) == 5
        for chunk in chunks:
            assert chunk.startswith(b"--frame\r\n")
            assert b"Content-Type: image/jpeg" in chunk
            assert b"\xff\xd8" in chunk and b"\xff\xd9" in chunk
