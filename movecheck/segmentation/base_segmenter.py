"""
movecheck.segmentation.base_segmenter
=====================================
Base interface, subtask phase enumerations, and container dataclasses
for TUG kinematic state machines.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from movecheck.calibration.resting_buffer import CalibrationProfile


class TUGPhase(str, Enum):
    """Clinical subtask phases of the Timed Up and Go test."""
    IDLE_SEATED = "idle_seated"
    SIT_TO_STAND = "sit_to_stand"
    WALK_OUT = "walk_out"
    MID_TURN = "mid_turn"
    WALK_BACK = "walk_back"
    TURN_AND_SIT = "turn_and_sit"
    COMPLETED = "completed"
    ABORTED_OR_ASSISTED = "aborted_or_assisted"


@dataclass(frozen=True)
class PhaseInterval:
    """Temporal boundary for an individual TUG subtask phase."""
    phase: TUGPhase
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


@dataclass(frozen=True)
class SegmentationResult:
    """Final clinical segmentation results and total trial duration."""
    t_start: float
    t_end: float
    total_duration: float
    start_frame: int
    end_frame: int
    phases: Dict[TUGPhase, PhaseInterval]
    sts_attempts: int = 0
    rocking_timestamps: List[float] = None
    aborted_or_assisted: bool = False
    abort_reason: Optional[str] = None
    final_rise_frame: Optional[int] = None
    final_rise_time: Optional[float] = None

    def __post_init__(self) -> None:
        if self.rocking_timestamps is None:
            object.__setattr__(self, "rocking_timestamps", [])


class BaseSegmenter(ABC):
    """Abstract base class for viewpoint-specific TUG state machines."""

    def __init__(self, profile: CalibrationProfile, fps: float, debounce_frames: int = 5) -> None:
        self.profile = profile
        self.fps = max(fps, 1.0)
        self.debounce_frames = debounce_frames

    @abstractmethod
    def segment(
        self,
        landmarks_seq: np.ndarray,
        timestamps: np.ndarray,
    ) -> SegmentationResult:
        """
        Segments a continuous landmark sequence into distinct TUG phases.

        Args:
            landmarks_seq: Array of shape (N, 33, 4).
            timestamps: Monotonic timestamps array of shape (N,).

        Returns:
            SegmentationResult containing subtask boundaries and clinical duration.
        """
        pass