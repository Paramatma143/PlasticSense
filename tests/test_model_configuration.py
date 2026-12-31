"""Tests for reversible PlasticSense model selection."""

from pathlib import Path

from plasticsense.config import (
    PRODUCTION_WEIGHTS_PATH,
    TESTING_WEIGHTS_PATH,
    get_weights_path,
)
from plasticsense.hardware.manager import HardwareManager


def test_v2_checkpoint_is_the_default_testing_model(monkeypatch):
    monkeypatch.delenv("PLASTICSENSE_WEIGHTS_PATH", raising=False)

    assert get_weights_path() == TESTING_WEIGHTS_PATH
    assert TESTING_WEIGHTS_PATH.name == "plasticsense_yolo11s_v2_best.pt"


def test_environment_override_supports_switching_to_production_model(monkeypatch):
    monkeypatch.setenv("PLASTICSENSE_WEIGHTS_PATH", str(PRODUCTION_WEIGHTS_PATH))

    assert get_weights_path() == PRODUCTION_WEIGHTS_PATH


def test_hardware_status_reports_the_model_given_to_the_application():
    manager = HardwareManager(weights_path=TESTING_WEIGHTS_PATH)

    assert manager.check_model_status()["weights_path"] == str(TESTING_WEIGHTS_PATH)



def test_conf_threshold_defaults_to_frozen_operating_point(monkeypatch):
    from plasticsense.config import DEFAULT_OPERATING_CONF, get_conf_threshold

    monkeypatch.delenv("PLASTICSENSE_CONF_THRESHOLD", raising=False)
    assert DEFAULT_OPERATING_CONF == 0.35
    assert get_conf_threshold() == 0.35


def test_conf_threshold_is_configurable_without_code_changes(monkeypatch):
    from plasticsense.config import get_conf_threshold

    monkeypatch.setenv("PLASTICSENSE_CONF_THRESHOLD", "0.25")
    assert get_conf_threshold() == 0.25


def test_conf_threshold_env_value_is_clamped_and_validated(monkeypatch):
    from plasticsense.config import get_conf_threshold

    monkeypatch.setenv("PLASTICSENSE_CONF_THRESHOLD", "0.99")
    assert get_conf_threshold() == 0.95
    monkeypatch.setenv("PLASTICSENSE_CONF_THRESHOLD", "0.01")
    assert get_conf_threshold() == 0.05
    monkeypatch.setenv("PLASTICSENSE_CONF_THRESHOLD", "not-a-number")
    assert get_conf_threshold() == 0.35
