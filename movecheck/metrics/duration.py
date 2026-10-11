"""
movecheck.metrics.duration
==========================
Extraction and clinical validation of total Timed Up and Go (TUG) duration
and phase-specific temporal subtask breakdowns.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional
import numpy as np

from movecheck.segmentation.base_segmenter import (
    PhaseInterval,
    SegmentationResult,
    TUGPhase,
)


@dataclass(frozen=True)
class DurationMetrics:
    """Standardized temporal profile of TUG test and subtasks."""

    # Total test duration in seconds (T_total)
    total_duration_sec: float

    # Phase durations in seconds
    t_sit_to_stand_sec: float
    t_walk_out_sec: float
    t_mid_turn_sec: float
    t_walk_in_sec: float
    t_stand_to_sit_sec: float

    # Percentages of total duration (0.0 - 100.0 %)
    pct_sit_to_stand: float
    pct_walk_out: float
    pct_mid_turn: float
    pct_walk_in: float
    pct_stand_to_sit: float

    # Boundary timestamps and frame indices
    t_start_sec: float
    t_end_sec: float
    start_frame: int
    end_frame: int

    def as_dict(self) -> Dict[str, float]:
        """Returns metrics as a flat dictionary suitable for CSV export."""
        return {
            "total_duration_sec": round(self.total_duration_sec, 3),
            "t_sit_to_stand_sec": round(self.t_sit_to_stand_sec, 3),
            "t_walk_out_sec": round(self.t_walk_out_sec, 3),
            "t_mid_turn_sec": round(self.t_mid_turn_sec, 3),
            "t_walk_in_sec": round(self.t_walk_in_sec, 3),
            "t_stand_to_sit_sec": round(self.t_stand_to_sit_sec, 3),
            "pct_sit_to_stand": round(self.pct_sit_to_stand, 1),
            "pct_walk_out": round(self.pct_walk_out, 1),
            "pct_mid_turn": round(self.pct_mid_turn, 1),
            "pct_walk_in": round(self.pct_walk_in, 1),
            "pct_stand_to_sit": round(self.pct_stand_to_sit, 1),
            "t_start_sec": round(self.t_start_sec, 3),
            "t_end_sec": round(self.t_end_sec, 3),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }

    def summary(self) -> str:
        """Returns human-readable clinical summary of duration measurements."""
        return (
            f"TUG Total Duration: {self.total_duration_sec:.2f} s\n"
            f"  • Sit-to-Stand : {self.t_sit_to_stand_sec:.2f} s ({self.pct_sit_to_stand:.1f}%)\n"
            f"  • Walk-Out     : {self.t_walk_out_sec:.2f} s ({self.pct_walk_out:.1f}%)\n"
            f"  • 180° Turn    : {self.t_mid_turn_sec:.2f} s ({self.pct_mid_turn:.1f}%)\n"
            f"  • Walk-In      : {self.t_walk_in_sec:.2f} s ({self.pct_walk_in:.1f}%)\n"
            f"  • Stand-to-Sit : {self.t_stand_to_sit_sec:.2f} s ({self.pct_stand_to_sit:.1f}%)"
        )


def _get_phase_duration(phases: Dict[TUGPhase, PhaseInterval], phase: TUGPhase) -> float:
    """Helper to safely retrieve the duration of a phase interval."""
    interval = phases.get(phase)
    if interval is None:
        return 0.0
    return float(interval.duration)


def compute_duration_metrics(segmentation_result: SegmentationResult) -> DurationMetrics:
    """
    Computes standardized clinical duration metrics from state-machine segmentation.

    Args:
        segmentation_result: Output from LateralSegmenter or CorridorSegmenter.

    Returns:
        DurationMetrics: Validated total and subtask duration breakdowns.
    """
    phases = segmentation_result.phases

    t_sts = _get_phase_duration(phases, TUGPhase.SIT_TO_STAND)
    t_out = _get_phase_duration(phases, TUGPhase.WALK_OUT)
    t_turn = _get_phase_duration(phases, TUGPhase.MID_TURN)
    t_in = _get_phase_duration(phases, TUGPhase.WALK_BACK)
    t_sit = _get_phase_duration(phases, TUGPhase.TURN_AND_SIT)

    total_dur = max(0.0, float(segmentation_result.total_duration))

    # Calculate percentages relative to total duration
    if total_dur > 0.0:
        pct_sts = (t_sts / total_dur) * 100.0
        pct_out = (t_out / total_dur) * 100.0
        pct_turn = (t_turn / total_dur) * 100.0
        pct_in = (t_in / total_dur) * 100.0
        pct_sit = (t_sit / total_dur) * 100.0
    else:
        pct_sts = pct_out = pct_turn = pct_in = pct_sit = 0.0

    return DurationMetrics(
        total_duration_sec=total_dur,
        t_sit_to_stand_sec=t_sts,
        t_walk_out_sec=t_out,
        t_mid_turn_sec=t_turn,
        t_walk_in_sec=t_in,
        t_stand_to_sit_sec=t_sit,
        pct_sit_to_stand=pct_sts,
        pct_walk_out=pct_out,
        pct_mid_turn=pct_turn,
        pct_walk_in=pct_in,
        pct_stand_to_sit=pct_sit,
        t_start_sec=float(segmentation_result.t_start),
        t_end_sec=float(segmentation_result.t_end),
        start_frame=int(segmentation_result.start_frame),
        end_frame=int(segmentation_result.end_frame),
    )
