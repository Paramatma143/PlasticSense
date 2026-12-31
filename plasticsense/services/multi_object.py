"""
Multi-Object Detection Policy & Architecture Interface for PlasticSense.

Phase 1/50% Milestone Specification:
- First version explicitly processes ONE plastic item at a time (Single Object Policy).
- This module provides the architectural contract and interface abstractions for future
  batch/conveyor multi-object separation and routing without modifying V1 single-item execution.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ml.decision import Detection, RecyclingDecision

logger = logging.getLogger("plasticsense.multi_object")


@dataclass
class MultiObjectBatchPlan:
    """Planned sequence for segregating multiple items in future iterations."""
    batch_id: str
    items_detected: int
    items_planned: List[Dict[str, Any]]
    requires_conveyor_indexing: bool
    status: str = "PENDING_HARDWARE_UPGRADE"


class MultiObjectProcessingInterface(ABC):
    """
    Abstract interface defining future multi-object batching, spatial tracking,
    and mechanical arm / diverter sequencing.
    """

    @abstractmethod
    def plan_batch(self, decision: RecyclingDecision) -> MultiObjectBatchPlan:
        """Calculates multi-actuator routing schedule for all detected items in frame."""
        pass

    @abstractmethod
    def is_multi_object_enabled(self) -> bool:
        """Returns False in V1 single-item intake."""
        pass


class SingleObjectPolicy(MultiObjectProcessingInterface):
    """
    Standard V1 Operating Policy:
    Strictly selects the highest-confidence primary single item for intake.
    """

    def plan_batch(self, decision: RecyclingDecision) -> MultiObjectBatchPlan:
        """
        In single-object mode, selects the primary item only and defers batch sorting.
        """
        primary = decision.primary_detection
        item_list = []
        if primary:
            item_list.append({
                "polymer": primary.class_name,
                "confidence": primary.confidence,
                "is_primary": True,
            })

        return MultiObjectBatchPlan(
            batch_id=f"single_{int(decision.timestamp)}",
            items_detected=decision.total_detections,
            items_planned=item_list,
            requires_conveyor_indexing=False,
            status="SINGLE_OBJECT_ACTIVE",
        )

    def is_multi_object_enabled(self) -> bool:
        return False
