"""
Unit tests for PlasticSense Routing Engine, Reward Calculator, and Policy Interfaces.
"""

from __future__ import annotations

import pytest
from plasticsense.services.multi_object import SingleObjectPolicy
from plasticsense.services.reward import RewardCalculator, RewardResult
from plasticsense.services.routing import RoutingEngine, RoutingResult


def test_routing_engine_categories():
    """Verifies mechanical vs chemical classification across all 6 polymer classes.

    The machine has exactly three physical bins:
      1 = chemical, 2 = mechanical, 3 = rejected.
    """
    engine = RoutingEngine()

    # Mechanical: PET, HDPE, PP -> bin 2
    res_pet = engine.determine_route("PET")
    assert res_pet.category == "Mechanical"
    assert res_pet.bin_id == "2"
    assert res_pet.bin_label == "Mechanical Recycling"
    assert res_pet.recyclable is True
    assert res_pet.is_rejected is False

    res_hdpe = engine.determine_route("HDPE")
    assert res_hdpe.category == "Mechanical"
    assert res_hdpe.bin_id == "2"

    res_pp = engine.determine_route("PP")
    assert res_pp.category == "Mechanical"
    assert res_pp.bin_id == "2"

    # Chemical: PVC, LDPE, PS -> bin 1
    res_pvc = engine.determine_route("PVC")
    assert res_pvc.category == "Chemical"
    assert res_pvc.bin_id == "1"

    res_ldpe = engine.determine_route("LDPE")
    assert res_ldpe.category == "Chemical"
    assert res_ldpe.bin_id == "1"

    res_ps = engine.determine_route("PS")
    assert res_ps.category == "Chemical"
    assert res_ps.bin_id == "1"


def test_routing_engine_unknown():
    """Verifies fallback for unknown/unclassified input (rejected bin 3)."""
    engine = RoutingEngine()
    res = engine.determine_route("UNKNOWN_MATERIAL")
    assert res.category == "Rejected"
    assert res.bin_id == "3"
    assert res.is_rejected is True
    assert res.recyclable is False


def test_routing_uses_only_the_three_physical_bins():
    """No polymer may ever resolve to a material-specific bin id."""
    engine = RoutingEngine()
    allowed = {"1", "2", "3"}
    for code in ("PET", "HDPE", "PVC", "LDPE", "PP", "PS", "NOPE"):
        assert engine.determine_route(code).bin_id in allowed


def test_reward_calculator():
    """Verifies reward calculation math, currency formatting, and point scaling."""
    calc = RewardCalculator(currency_symbol="₹")

    # 40g PET item -> (0.50 base + 0.040 * 25.0) = 0.50 + 1.00 = 1.50
    reward = calc.calculate_reward("PET", 40.0)
    assert isinstance(reward, RewardResult)
    assert reward.amount == 1.50
    assert reward.formatted == "₹ 1.50"
    # 1 point per rupee of reward
    assert reward.points == 1.50
    assert reward.rate_per_kg == 25.00

    # HDPE with 50g -> (0.60 base + 0.050 * 28.0) = 0.60 + 1.40 = 2.00
    reward_hdpe = calc.calculate_reward("HDPE", 50.0)
    assert reward_hdpe.amount == 2.00
    assert reward_hdpe.formatted == "₹ 2.00"
    assert reward_hdpe.points == 2.00


def test_single_object_policy_contract():
    """Verifies that SingleObjectPolicy enforces single-item mode in V1."""
    policy = SingleObjectPolicy()
    assert not policy.is_multi_object_enabled()
