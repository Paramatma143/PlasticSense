"""Startup preflight: a duplicate instance must fail fast with diagnostics.

Verifies run_plasticsense.preflight_port refuses to start when the target
port is already bound, identifies the holding process, and never opens the
camera/serial port before the check.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from run_plasticsense import _find_listener, preflight_port  # noqa: E402


def _bound_socket(host: str = "127.0.0.1") -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((host, 0))
    sock.listen(1)
    return sock, sock.getsockname()[1]


def test_find_listener_identifies_this_process():
    sock, port = _bound_socket()
    try:
        holder = _find_listener(port)
    finally:
        sock.close()

    assert holder is not None
    pid, cmdline = holder
    assert pid == os.getpid()
    assert cmdline


def test_preflight_refuses_duplicate_instance_with_diagnostics(capsys):
    sock, port = _bound_socket()
    try:
        with pytest.raises(SystemExit) as excinfo:
            preflight_port("127.0.0.1", port)
    finally:
        sock.close()

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    err = captured.err
    assert f"port {port} is already in use" in err
    assert str(os.getpid()) in err          # offending PID identified
    assert "kill" in err                    # actionable stop command
    assert "camera" in err and "serial" in err  # why duplicates are refused


def test_preflight_passes_when_port_is_free():
    sock, port = _bound_socket()
    sock.close()
    # After close the port is free: preflight must probe-bind successfully
    # and return without raising.
    preflight_port("127.0.0.1", port)
