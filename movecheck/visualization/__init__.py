"""
movecheck.visualization
=======================
Real-time skeletal overlay, HUD stopwatch rendering, and clinical report writers.
"""

from movecheck.visualization.overlay import (
    PHASE_COLORS,
    SKELETON_CONNECTIONS,
    annotate_frame,
    determine_phase_for_frame,
    draw_hud,
    draw_skeleton,
    render_annotated_video,
)
from movecheck.visualization.report_writer import (
    CLINICAL_DISCLAIMER,
    export_clinical_summary_html,
    export_frame_data_csv,
    export_trial_csv,
    export_trial_json,
    generate_clinical_summary_text,
)

__all__ = [
    "PHASE_COLORS",
    "SKELETON_CONNECTIONS",
    "annotate_frame",
    "determine_phase_for_frame",
    "draw_hud",
    "draw_skeleton",
    "render_annotated_video",
    "CLINICAL_DISCLAIMER",
    "export_clinical_summary_html",
    "export_frame_data_csv",
    "export_trial_csv",
    "export_trial_json",
    "generate_clinical_summary_text",
]
