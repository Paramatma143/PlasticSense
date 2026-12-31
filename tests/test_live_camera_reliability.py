"""Phase E: live-camera reliability behaviour.

Covers ROI/min-box filtering (live mode only), explicit CAMERA_UNAVAILABLE /
NO_DETECTION states, temporal confirmation, and stale-snapshot invalidation.
"""

import threading
import time
from collections import OrderedDict

import numpy as np
import pytest

from ml.decision import BoundingBox, Detection, RecyclingDecision, RecyclingStatus
from ml.detector import box_passes_filters
from plasticsense.services.camera import (
    STREAM_CAMERA_UNAVAILABLE,
    STREAM_CONFIRMING,
    STREAM_DETECTING,
    STREAM_NO_DETECTION,
    STREAM_UNKNOWN,
    STREAM_UNSUPPORTED_ITEM,
    CameraStreamService,
)

_BGR = (100, 100, 100)


def _detection(class_id=1, name="HDPE", conf=0.9, cx=0.7, cy=0.6, w=0.3, h=0.4):
    return Detection(
        class_id=class_id,
        class_name=name,
        confidence=conf,
        bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100,
                         x_center_norm=cx, y_center_norm=cy,
                         width_norm=w, height_norm=h),
    )


def _valid_decision(det=None, frame_id=0, **det_kwargs):
    det = det or _detection(**det_kwargs)
    return RecyclingDecision(
        status=RecyclingStatus.VALID.value,
        is_valid=True,
        primary_material=det.class_name,
        primary_confidence=det.confidence,
        primary_detection=det,
        detections=[det],
        confidence_threshold=0.60,
        fps=30.0,
        inference_time_ms=5.0,
        frame_id=frame_id,
    )


def _invalid_decision(frame_id=0):
    return RecyclingDecision(
        status=RecyclingStatus.INVALID_UNKNOWN.value,
        is_valid=False,
        primary_material=None,
        primary_confidence=0.0,
        primary_detection=None,
        detections=[],
        confidence_threshold=0.60,
        fps=30.0,
        inference_time_ms=5.0,
        frame_id=frame_id,
    )


class FakeDetector:
    def __init__(self, valid=True, material="HDPE"):
        self.valid = valid
        self.material = material
        self.last_kwargs = {}

    def predict_frame(self, **kwargs):
        self.last_kwargs = kwargs
        if self.valid:
            return _valid_decision(frame_id=kwargs["frame_id"])
        return _invalid_decision(frame_id=kwargs["frame_id"])

    def annotate_frame(self, frame, **kwargs):
        return np.copy(frame)


def _service(**overrides):
    svc = object.__new__(CameraStreamService)
    attrs = dict(
        cap=None,
        is_sample_mode=False,
        active_sample_image=None,
        demo_images=[],
        _running=True,
        fps=0.0,
        frame_count=0,
        detector=FakeDetector(),
        conf_threshold=0.60,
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
        latest_raw_frame=None,
        latest_annotated_frame=None,
        latest_decision=None,
        latest_intake_raw_frame=None,
        latest_intake_annotated_frame=None,
        latest_intake_decision=None,
        latest_intake_frame_id=0,
    )
    # Fresh (non-shared) snapshot history per fake service instance.
    attrs["_intake_history"] = OrderedDict()
    attrs.update(overrides)
    for k, v in attrs.items():
        setattr(svc, k, v)
    svc._lock = threading.RLock()
    return svc


class _OpenedCap:
    """Fake camera returning a fixed frame."""

    def __init__(self, frame):
        self._frame = frame

    def isOpened(self):
        return True

    def read(self):
        return True, np.copy(self._frame)


def _run_loop(svc, duration=0.12):
    thr = threading.Thread(target=svc._capture_loop, daemon=True)
    thr.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if svc.frame_count >= 5:
            break
        time.sleep(0.01)
    svc._running = False
    thr.join(timeout=2.0)
    assert not thr.is_alive(), "capture loop did not stop"


class TestRoiFilter:
    def test_center_inside_roi_accepted(self):
        assert box_passes_filters(0.5, 0.5, 0.2, 0.2, roi=(0.0, 0.0, 1.0, 1.0))
        assert box_passes_filters(0.5, 0.5, 0.2, 0.2, roi=(0.25, 0.25, 0.75, 0.75))

    def test_center_outside_roi_rejected(self):
        assert not box_passes_filters(0.9, 0.9, 0.2, 0.2, roi=(0.0, 0.0, 0.5, 0.5))
        assert not box_passes_filters(0.1, 0.5, 0.2, 0.2, roi=(0.5, 0.5, 1.0, 1.0))

    def test_min_box_area_rejects_small_boxes(self):
        assert not box_passes_filters(0.5, 0.5, 0.05, 0.05, min_box_area=0.01)
        assert box_passes_filters(0.5, 0.5, 0.5, 0.5, min_box_area=0.01)

    def test_min_box_area_zero_is_noop(self):
        assert box_passes_filters(0.5, 0.5, 0.001, 0.001)

    def test_no_filters_is_always_accepted(self):
        assert box_passes_filters(0.5, 0.5, 0.1, 0.1)

    def test_max_box_area_rejects_full_frame_platform_detection(self):
        """The empty platform false positive is a near-full-frame box."""
        # Observed live evidence: inset x=0.6, y=-0.015, w=0.979, h=0.9995.
        assert not box_passes_filters(
            0.4997, 0.4998, 0.9789, 0.9995,
            max_box_area=0.50,
        )
        assert not box_passes_filters(0.5, 0.5, 1.0, 1.0, max_box_area=0.50)
        # A realistically sized item is still accepted.
        assert box_passes_filters(0.5, 0.5, 0.25, 0.25, max_box_area=0.50)

    def test_roi_overlap_rejects_box_mostly_outside_roi(self):
        roi = (0.30, 0.15, 0.88, 0.68)
        # Full-frame box: center is inside the ROI but only ~31% overlaps it.
        assert not box_passes_filters(
            0.5, 0.5, 0.979, 0.9995, roi=roi, min_roi_overlap=0.60,
        )
        # An item fully inside the placement area passes.
        assert box_passes_filters(
            0.55, 0.42, 0.20, 0.20, roi=roi, min_roi_overlap=0.60,
        )
        # An item centred in the ROI but mostly below it is rejected.
        assert not box_passes_filters(
            0.55, 0.66, 0.20, 0.40, roi=roi, min_roi_overlap=0.60,
        )


class TestLiveCameraStates:
    def test_live_camera_failure_never_falls_back_to_demo_images(self):
        svc = _service(cap=None, is_sample_mode=False, demo_images=["/fake/demo.jpg"])
        _run_loop(svc)
        assert svc.stream_state == STREAM_CAMERA_UNAVAILABLE
        assert svc.latest_decision.status == RecyclingStatus.CAMERA_UNAVAILABLE.value
        assert svc.latest_decision.is_valid is False
        assert not isinstance(svc.latest_decision.detections, list) or \
            svc.latest_decision.detections == []
        # Stale intake snapshot must be cleared, never reused.
        assert svc.latest_intake_frame_id == -1
        assert svc.latest_intake_decision is None

    def test_live_camera_read_failure_sets_unavailable_state(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        cap = _OpenedCap(frame)
        cap.read_count = 0

        def failing_read():
            cap.read_count += 1
            if cap.read_count <= 2:
                return True, np.copy(frame)
            return False, None

        cap.read = failing_read
        svc = _service(cap=cap, is_sample_mode=False)
        _run_loop(svc)
        assert svc.stream_state == STREAM_CAMERA_UNAVAILABLE
        assert svc.latest_decision.status == RecyclingStatus.CAMERA_UNAVAILABLE.value

    def test_no_detection_sets_explicit_empty_state_and_clears_snapshot(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        fake = FakeDetector(valid=False)
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, detector=fake)
        _run_loop(svc)
        assert svc.stream_state == STREAM_NO_DETECTION
        assert svc.latest_decision.is_valid is False
        assert svc.latest_intake_decision is None
        assert svc.latest_intake_frame_id == -1

    def test_valid_live_detection_sets_detecting_state(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False)
        _run_loop(svc)
        assert svc.stream_state == STREAM_DETECTING
        assert svc.latest_decision.is_valid is True
        assert svc.latest_intake_decision is not None
        assert svc.latest_intake_frame_id >= 1


class TestExplicitRuntimeStates:
    """UNKNOWN and UNSUPPORTED ITEM must never be reported as NO_DETECTION."""

    def test_unknown_decision_surfaces_unknown_stream_state(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        class UnknownDetector(FakeDetector):
            def predict_frame(self, **kwargs):
                self.last_kwargs = kwargs
                return RecyclingDecision(
                    status=RecyclingStatus.UNKNOWN.value,
                    is_valid=False,
                    primary_material=None,
                    primary_confidence=0.0,
                    primary_detection=None,
                    detections=[],
                    confidence_threshold=0.35,
                    fps=30.0,
                    inference_time_ms=5.0,
                    frame_id=kwargs["frame_id"],
                )

        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False,
                       detector=UnknownDetector())
        _run_loop(svc)
        assert svc.stream_state == STREAM_UNKNOWN
        assert svc.latest_decision.status == RecyclingStatus.UNKNOWN.value
        assert svc.latest_decision.is_valid is False
        assert svc.latest_intake_decision is None

    def test_unsupported_item_decision_surfaces_its_own_stream_state(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        class UnsupportedDetector(FakeDetector):
            def predict_frame(self, **kwargs):
                self.last_kwargs = kwargs
                return RecyclingDecision(
                    status=RecyclingStatus.UNSUPPORTED_ITEM.value,
                    is_valid=False,
                    primary_material=None,
                    primary_confidence=0.0,
                    primary_detection=None,
                    detections=[],
                    confidence_threshold=0.35,
                    fps=30.0,
                    inference_time_ms=5.0,
                    frame_id=kwargs["frame_id"],
                )

        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False,
                       detector=UnsupportedDetector())
        _run_loop(svc)
        assert svc.stream_state == STREAM_UNSUPPORTED_ITEM
        assert svc.latest_decision.status == RecyclingStatus.UNSUPPORTED_ITEM.value

    def test_live_loop_passes_the_platform_region_to_the_detector(self):
        frame = np.full((64, 64, 3), 60, dtype=np.uint8)
        frame[32:60, 8:56] = (238, 238, 235)
        fake = FakeDetector()
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, detector=fake,
                       platform_guard=True, platform_min_box_coverage=0.35,
                       detect_candidates=True, candidate_conf=0.15)
        _run_loop(svc)
        assert fake.last_kwargs["platform_region"] is not None
        assert fake.last_kwargs["platform_min_box_coverage"] == 0.35
        assert fake.last_kwargs["detect_candidates"] is True
        assert fake.last_kwargs["candidate_conf"] == 0.15

    def test_platform_guard_can_be_disabled(self):
        frame = np.full((64, 64, 3), 60, dtype=np.uint8)
        frame[32:60, 8:56] = (238, 238, 235)
        fake = FakeDetector()
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, detector=fake,
                       platform_guard=False)
        _run_loop(svc)
        assert fake.last_kwargs["platform_region"] is None


class TestRoiLiveOnly:
    def test_live_mode_passes_all_geometry_filters_to_detector(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        fake = FakeDetector()
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, detector=fake,
                       roi=(0.0, 0.0, 0.8, 0.8), min_box_area=0.01,
                       max_box_area=0.40, min_roi_overlap=0.75)
        _run_loop(svc)
        assert fake.last_kwargs["roi"] == (0.0, 0.0, 0.8, 0.8)
        assert fake.last_kwargs["min_box_area"] == 0.01
        assert fake.last_kwargs["max_box_area"] == 0.40
        assert fake.last_kwargs["min_roi_overlap"] == 0.75

    def test_sample_mode_does_not_apply_live_geometry_filters(self):
        fake = FakeDetector()
        svc = _service(is_sample_mode=True, active_sample_image=np.zeros((64, 64, 3), dtype=np.uint8),
                       detector=fake, roi=(0.0, 0.0, 0.5, 0.5), min_box_area=0.5,
                       max_box_area=0.4, min_roi_overlap=0.75)
        _run_loop(svc)
        assert fake.last_kwargs["roi"] is None
        assert fake.last_kwargs["min_box_area"] == 0.0
        assert fake.last_kwargs["max_box_area"] == 1.0
        assert fake.last_kwargs["min_roi_overlap"] == 0.0
        assert svc.latest_decision.is_valid is True


class TestTemporalConfirmation:
    def test_single_frame_not_confirmed(self):
        svc = _service(confirm_frames=2)
        d = _valid_decision()
        out = svc._apply_temporal_confirmation(d)
        assert out.is_valid is False
        assert out.status == RecyclingStatus.CONFIRMING.value

    def test_consecutive_same_material_confirmed(self):
        svc = _service(confirm_frames=2)
        svc._apply_temporal_confirmation(_valid_decision())
        out = svc._apply_temporal_confirmation(_valid_decision())
        assert out.is_valid is True
        assert out.status == RecyclingStatus.VALID.value
        assert out.primary_material == "HDPE"

    def test_material_switch_restarts_confirmation(self):
        svc = _service(confirm_frames=3)
        svc._apply_temporal_confirmation(_valid_decision())
        svc._apply_temporal_confirmation(_valid_decision(class_id=0, name="PET"))
        out = svc._apply_temporal_confirmation(_valid_decision(class_id=0, name="PET"))
        assert out.is_valid is False
        assert out.status == RecyclingStatus.CONFIRMING.value

    def test_no_detection_resets_confirmation_window(self):
        svc = _service(confirm_frames=2)
        svc._apply_temporal_confirmation(_valid_decision())
        svc._apply_temporal_confirmation(_invalid_decision())
        out = svc._apply_temporal_confirmation(_valid_decision())
        assert out.is_valid is False
        assert out.status == RecyclingStatus.CONFIRMING.value

    def test_confirm_frames_one_is_noop(self):
        svc = _service(confirm_frames=1)
        out = svc._apply_temporal_confirmation(_valid_decision())
        assert out.is_valid is True
        assert out.status == RecyclingStatus.VALID.value

    def test_confirming_status_surfaces_stream_state(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, confirm_frames=10)
        _run_loop(svc)
        assert svc.stream_state == STREAM_CONFIRMING
        assert svc.latest_intake_decision is None
        assert svc.latest_intake_frame_id == -1

    def test_confirmed_detection_sets_detecting_and_snapshot(self):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        svc = _service(cap=_OpenedCap(frame), is_sample_mode=False, confirm_frames=3)
        _run_loop(svc)
        assert svc.stream_state == STREAM_DETECTING
        assert svc.latest_decision.is_valid is True
        assert svc.latest_intake_decision is not None
        assert svc.latest_intake_frame_id >= 1


@pytest.mark.parametrize("camera_state", [
    STREAM_CAMERA_UNAVAILABLE,
    STREAM_NO_DETECTION,
    STREAM_CONFIRMING,
    STREAM_DETECTING,
])
def test_get_stream_state_roundtrip(camera_state):
    svc = _service(stream_state=camera_state)
    assert svc.get_stream_state() == camera_state


def test_live_payload_includes_camera_state():
    svc = _service(stream_state=STREAM_NO_DETECTION)
    payload = svc.latest_decision.to_dict() if svc.latest_decision else {}
    payload["camera_state"] = svc.get_stream_state()
    assert payload["camera_state"] == STREAM_NO_DETECTION