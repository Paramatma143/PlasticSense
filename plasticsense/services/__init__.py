"""
Services package for PlasticSense.
"""

from plasticsense.services.routing import RoutingEngine, RoutingResult
from plasticsense.services.reward import RewardCalculator, RewardResult
from plasticsense.services.multi_object import MultiObjectProcessingInterface, SingleObjectPolicy
from plasticsense.services.camera import CameraStreamService
from plasticsense.services.pipeline import IntakePipelineService, ProcessingResult

__all__ = [
    "RoutingEngine",
    "RoutingResult",
    "RewardCalculator",
    "RewardResult",
    "MultiObjectProcessingInterface",
    "SingleObjectPolicy",
    "CameraStreamService",
    "IntakePipelineService",
    "ProcessingResult",
]
