"""Shared pytest configuration for PlasticSense tests.

Forces the ESP32 actuator into explicitly simulated MOCK mode for the whole
test session so automated tests can never open the real serial port or move
the physical servo.
"""

import os

os.environ.setdefault("PLASTICSENSE_ESP32_MODE", "mock")
# Existing tests describe the legacy staged/manual API. Automatic-intake tests
# opt in explicitly (worker callback or create_app(auto_intake=True)).
os.environ.setdefault("PLASTICSENSE_AUTO_INTAKE", "0")
