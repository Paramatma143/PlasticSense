"""
Polymer Recycling & Processing Routing Engine for PlasticSense.

Classifies detected plastics into:
- Mechanical Recycling: PET, HDPE, PP (flaking, extrusion, direct circular remolding)
- Chemical / Advanced Feedstock: PVC, LDPE, PS (pyrolysis, solvolysis, depolymerization)

The machine has exactly three physical bins, addressed by number:
    1 -> Chemical, 2 -> Mechanical, 3 -> Rejected (manual sort).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from plasticsense.config import (
    BIN_CATEGORIES,
    BIN_DEFINITIONS,
    BIN_REJECTED,
    POLYMER_MARKET_RATES,
)

logger = logging.getLogger("plasticsense.routing")


@dataclass
class RoutingResult:
    """Structured routing outcome for an identified plastic item."""
    polymer_code: str
    polymer_name: str
    resin_id: int
    category: str              # "Mechanical", "Chemical" or "Rejected"
    bin_id: str                # physical bin number: "1", "2" or "3"
    bin_label: str             # human readable bin name
    bin_color: str             # hex color code
    process_description: str   # Engineering explanation of the processing line
    recyclable: bool
    carbon_reduction_factor: float  # kg CO2 saved per kg recycled
    is_rejected: bool = False  # True for the rejected / manual-sort bin


class RoutingEngine:
    """
    Evaluates polymer classification and determines optimal industrial recycling route.
    """

    def __init__(self) -> None:
        self.rules = POLYMER_MARKET_RATES

    def determine_route(self, polymer_code: str) -> RoutingResult:
        """
        Maps a 3-4 letter polymer code (PET, HDPE, PVC, LDPE, PP, PS) to its designated
        processing stream and sorting bin. Unknown codes fall back to the rejected bin.
        """
        code = polymer_code.upper().strip()
        if code not in self.rules:
            # Fallback for unrecognized/general items -> rejected bin (3).
            return self.rejected_result(
                polymer_code="UNKNOWN",
                polymer_name="Unidentified Polymer",
                process_description="Manual Quarantine & Spectroscopic Analysis",
            )

        meta = self.rules[code]
        category = meta["category"]
        bin_id = meta["bin_id"]

        # Carbon offset coefficients based on standard LCA literature
        carbon_factors = {
            "PET": 1.50,   # ~1.5 kg CO2e saved / kg rPET vs virgin
            "HDPE": 1.45,  # ~1.45 kg CO2e saved / kg
            "PP": 1.40,    # ~1.40 kg CO2e saved / kg
            "LDPE": 1.10,  # ~1.10 kg CO2e saved / kg
            "PVC": 0.85,   # ~0.85 kg CO2e saved / kg
            "PS": 0.90,    # ~0.90 kg CO2e saved / kg
        }

        return RoutingResult(
            polymer_code=code,
            polymer_name=meta["name"],
            resin_id=meta["resin_id"],
            category=category,
            bin_id=bin_id,
            bin_label=BIN_DEFINITIONS[bin_id]["label"],
            bin_color=meta["hex_color"],
            process_description=meta["process"],
            recyclable=meta["recyclable"],
            carbon_reduction_factor=carbon_factors.get(code, 1.0),
        )

    def rejected_result(
        self,
        polymer_code: str = "UNKNOWN",
        polymer_name: str = "Unidentified Waste",
        process_description: str = "Manual Quarantine & Spectroscopic Analysis",
    ) -> RoutingResult:
        """Routing for items that must not enter a recycling stream."""
        return RoutingResult(
            polymer_code=polymer_code,
            polymer_name=polymer_name,
            resin_id=7,
            category=BIN_CATEGORIES[BIN_REJECTED],
            bin_id=BIN_REJECTED,
            bin_label=BIN_DEFINITIONS[BIN_REJECTED]["label"],
            bin_color=BIN_DEFINITIONS[BIN_REJECTED]["color"],
            process_description=process_description,
            recyclable=False,
            carbon_reduction_factor=0.0,
            is_rejected=True,
        )
