"""
Reward & Incentive Calculation Engine for PlasticSense.

Calculates recycling credits/currency based on polymer market value, weight, and recyclability.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from plasticsense.config import POINTS_PER_RUPEE, POLYMER_MARKET_RATES

logger = logging.getLogger("plasticsense.reward")


@dataclass
class RewardResult:
    """Calculated incentive payout for a recycled item."""
    amount: float          # In currency units (₹)
    formatted: str         # Formatted display string e.g. "₹ 1.25"
    points: float          # Gamification points (1 point per ₹1 of reward)
    rate_per_kg: float     # Market rate applied (₹/kg)
    base_reward: float     # Fixed item incentive
    weight_reward: float   # Proportional weight incentive
    currency_symbol: str = "₹"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "amount": self.amount,
            "formatted": self.formatted,
            "points": self.points,
            "rate_per_kg": self.rate_per_kg,
            "base_reward": self.base_reward,
            "weight_reward": self.weight_reward,
            "currency_symbol": self.currency_symbol,
        }


class RewardCalculator:
    """
    Computes rewards for plastic waste intake items.
    """

    def __init__(
        self,
        multiplier: float = 1.0,
        currency_symbol: str = "₹",
        points_per_rupee: float = POINTS_PER_RUPEE,
    ) -> None:
        self.multiplier = multiplier
        self.currency_symbol = currency_symbol
        self.points_per_rupee = points_per_rupee

    def calculate_reward(self, polymer_code: str, weight_grams: float) -> RewardResult:
        """
        Computes item incentive = (Base Item Bonus + Weight in kg * Polymer Rate/kg) * Multiplier.

        Points are awarded at 1 point per rupee of reward (₹1.00 => 1 point).
        """
        code = polymer_code.upper().strip()
        weight_kg = max(0.0, weight_grams / 1000.0)

        if code in POLYMER_MARKET_RATES:
            meta = POLYMER_MARKET_RATES[code]
            base_reward = meta["base_reward"]
            rate_per_kg = meta["rate_per_kg"]
        else:
            base_reward = 0.10
            rate_per_kg = 5.00

        weight_incentive = weight_kg * rate_per_kg
        raw_total = (base_reward + weight_incentive) * self.multiplier
        amount = round(max(0.10, raw_total), 2)
        points = round(amount * self.points_per_rupee, 2)

        return RewardResult(
            amount=amount,
            formatted=f"{self.currency_symbol} {amount:.2f}",
            points=points,
            rate_per_kg=rate_per_kg,
            base_reward=round(base_reward, 2),
            weight_reward=round(weight_incentive, 2),
            currency_symbol=self.currency_symbol,
        )
