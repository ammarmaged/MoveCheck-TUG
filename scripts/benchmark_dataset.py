"""
scripts.benchmark_dataset
=========================
Batch processing CLI to execute the MoveCheck-TUG clinical assessment pipeline
across all video trials in a directory.

Generates individual trial exports (annotated videos, HTML cards, CSV telemetry)
and compiles a unified cohort summary table (cohort_summary.csv).

Usage:
    python scripts/benchmark_dataset.py
    python scripts/benchmark_dataset.py --video-dir data/raw_videos --all-exports
    python scripts/benchmark_dataset.py --no-overlay  # Fast run without rendering videos
"""

import argparse
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movecheck.pipeline import TUGPipeline, TUGTrialResult


def natural_sort_key(path: Path):
    """Sorts filenames with numbers in natural human order (e.g., video 1, video 2, video 10)."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", path.name)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MoveCheck-TUG: Batch Processing & Dataset Benchmark Pipeline."
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="data/raw_videos",
        help="Directory containing raw video recordings (default: data/raw_videos).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/outputs",
        help="Root directory for output artifacts (default: data/outputs).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file (default: configs/default_config.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/pose_landmarker_full.task",
        help="Path to BlazePose model bundle.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.mp4",
        help="Glob pattern to match video files (default: *.mp4).",
    )
    parser.add_argument(
        "--all-exports",
        action="store_true",
        default=True,
        help="Generate all exports (annotated video, HTML summary card, CSV/JSON telemetry).",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Skip annotated video rendering to accelerate batch processing.",
    )
    return parser.parse_args()


def print_cohort_table(summary_df: pd.DataFrame) -> None:
    """Prints a clean tabular ASCII summary of cohort metrics to stdout."""
    cols = [
        "video_name",
        "tracking_status",
        "invalid_frame_pct",
        "viewpoint_mode",
        "total_duration_sec",
        "t_sit_to_stand_sec",
        "t_walk_out_sec",
        "t_mid_turn_sec",
        "t_walk_in_sec",
        "t_stand_to_sit_sec",
        "cadence_steps_per_min",
        "sts_rocking_attempts",
    ]
    available_cols = [c for c in cols if c in summary_df.columns]
    display_df = summary_df[available_cols].copy()

    # Rename columns for compact terminal display
    rename_map = {
        "video_name": "Video",
        "tracking_status": "Status",
        "invalid_frame_pct": "Invalid%",
        "viewpoint_mode": "View",
        "total_duration_sec": "Total(s)",
        "t_sit_to_stand_sec": "STS(s)",
        "t_walk_out_sec": "Out(s)",
        "t_mid_turn_sec": "Turn(s)",
        "t_walk_in_sec": "In(s)",
        "t_stand_to_sit_sec": "Sit(s)",
        "cadence_steps_per_min": "Cadence",
        "sts_rocking_attempts": "RockRetries",
    }
    display_df.rename(columns=rename_map, inplace=True)

    print("\n" + "=" * 90)
    print(" MOVECHECK-TUG: COHORT BENCHMARK SUMMARY TABLE")
    print("=" * 90)
    print(display_df.to_string(index=False))
    print("=" * 90 + "\n")


def main() -> None:
    args = parse_args()
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)

    if not video_dir.is_dir():
        print(f"Error: Video directory not found: {video_dir}", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover and sort all video files in human natural order
    video_files = sorted(video_dir.glob(args.pattern), key=natural_sort_key)
    if not video_files:
        print(f"No video files matching '{args.pattern}' found in {video_dir}", file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print(f" MOVECHECK-TUG BATCH RUNNER: Processing {len(video_files)} video trials")
    print(f" Source Directory: {video_dir.resolve()}")
    print(f" Output Directory: {output_dir.resolve()}")
    print("=" * 70)

    save_overlay = args.all_exports and not args.no_overlay
    save_csv = args.all_exports
    save_frame_data = args.all_exports
    save_json = args.all_exports
    save_report = args.all_exports

    # Initialize pipeline once to reuse MediaPipe delegate across the entire cohort
    pipeline = TUGPipeline(
        config_path=args.config if Path(args.config).is_file() else None,
        model_path=args.model,
    )

    cohort_results: List[Dict[str, Any]] = []
    start_time_all = time.time()

    for idx, video_path in enumerate(video_files, start=1):
        print(f"\n[{idx}/{len(video_files)}] Starting: {video_path.name}")
        t0 = time.time()
        try:
            trial_result: TUGTrialResult = pipeline.process_video(
                video_path=video_path,
                save_overlay=save_overlay,
                save_csv=save_csv,
                save_frame_data=save_frame_data,
                save_json=save_json,
                save_report=save_report,
                output_dir=output_dir,
                verbose=True,
            )
            data_dict = trial_result.as_dict()
            cohort_results.append(data_dict)
            elapsed = time.time() - t0
            print(f"[{idx}/{len(video_files)}] Successfully processed {video_path.name} in {elapsed:.1f}s")
        except Exception as e:
            print(f"[{idx}/{len(video_files)}] ERROR processing {video_path.name}: {e}", file=sys.stderr)
            cohort_results.append({
                "video_name": video_path.name,
                "video_path": str(video_path),
                "error": str(e),
                "aborted_or_assisted": True,
            })

    total_batch_sec = time.time() - start_time_all

    # Compile cohort summary DataFrame
    summary_df = pd.DataFrame(cohort_results)
    cohort_csv_path = output_dir / "cohort_summary.csv"
    summary_df.to_csv(cohort_csv_path, index=False)
    print(f"\nCohort summary CSV saved to: {cohort_csv_path}")

    # Print summary table
    print_cohort_table(summary_df)

    successful_runs = sum(
        1 for r in cohort_results if r.get("tracking_valid", True) and not r.get("error")
    )
    invalid_runs = sum(1 for r in cohort_results if not r.get("tracking_valid", True))
    print(
        f"Batch Run Finished in {total_batch_sec:.1f}s: "
        f"{successful_runs}/{len(video_files)} trials valid and completed"
        + (f" ({invalid_runs} marked INVALID tracking)." if invalid_runs else ".")
    )


if __name__ == "__main__":
    main()
