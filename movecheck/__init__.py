"""
MoveCheck-TUG
=============
Contactless, monocular computer-vision framework for objective Timed Up and Go (TUG) mobility assessment.
"""

from movecheck.pipeline import (
    TrackingQualityError,
    TrackingQualityReport,
    TUGPipeline,
    TUGTrialResult,
)

__version__ = "0.1.0"

__all__ = [
    "TrackingQualityError",
    "TrackingQualityReport",
    "TUGPipeline",
    "TUGTrialResult",
    "__version__",
]
