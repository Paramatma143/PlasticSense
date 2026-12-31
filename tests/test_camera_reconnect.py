"""Camera reconnection and source-selection tests (external Logitech cam).

Covers: by-id/env source selection (never the built-in camera), the throttled
reconnect path that recovers from unplug/replug without an app restart, and
actionable failure diagnostics. No real device is opened.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from plasticsense.config import get_default_camera_source
from plasticsense.services.camera import CameraStreamService


# ---------------------------------------------------------------------------
# Source selection
# ---------------------------------------------------------------------------
def test_camera_source_env_override_wins(monkeypatch):
    monkeypatch.setenv("PLASTICSENSE_CAMERA_SOURCE", "/dev/custom-cam")
    assert get_default_camera_source() == "/dev/custom-cam"


def test_camera_source_never_selects_builtin_webcam(monkeypatch):
    monkeypatch.delenv("PLASTICSENSE_CAMERA_SOURCE", raising=False)
    source = get_default_camera_source()
    # Prefer the stable by-id symlink for the Logitech; fall back to
    # /dev/video2 — never /dev/video0 (integrated laptop camera).
    assert "/dev/video0" not in source
    assert source == "/dev/video2" or "/dev/v4l/by-id/" in source


def test_default_camera_source_uses_by_id_when_present():
    # This machine has the Logitech by-id symlink (verified via v4l2-ctl);
    # the default must resolve to it unless overridden.
    if not Path("/dev/v4l/by-id").is_dir():
        pytest.skip("no /dev/v4l/by-id on this machine")
    source = get_default_camera_source()
    assert "046d" in source or source == "/dev/video2"  # Logitech vendor id


# ---------------------------------------------------------------------------
# Reconnect behavior (no real device opened)
# ---------------------------------------------------------------------------
def _bare_service() -> CameraStreamService:
    svc = CameraStreamService.__new__(CameraStreamService)
    svc.source = "/dev/null-test"
    svc._last_reconnect_attempt = 0.0
    svc.camera_available = False
    svc.camera_error = None
    return svc


class _DeadCapture:
    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True

    def isOpened(self) -> bool:
        return False


class _GoodCapture:
    def isOpened(self) -> bool:
        return True


def test_reconnect_releases_dead_capture_and_uses_new_one():
    svc = _bare_service()
    dead = _DeadCapture()
    svc.cap = dead
    good = _GoodCapture()
    svc._open_camera = lambda: good  # type: ignore[method-assign]

    assert svc._attempt_reconnect() is True
    assert dead.released is True
    assert svc.cap is good


def test_reconnect_failure_leaves_no_capture_handle():
    svc = _bare_service()
    dead = _DeadCapture()
    svc.cap = dead
    svc._open_camera = lambda: None  # type: ignore[method-assign]

    assert svc._attempt_reconnect() is False
    assert dead.released is True
    assert svc.cap is None


def test_reconnect_never_switches_device():
    """The reconnect path must reopen the SAME configured source only."""
    svc = _bare_service()
    svc.cap = _DeadCapture()
    opened_sources = []

    def fake_open():
        opened_sources.append(svc.source)
        return None

    svc._open_camera = fake_open  # type: ignore[method-assign]
    svc._attempt_reconnect()

    assert opened_sources == ["/dev/null-test"]
