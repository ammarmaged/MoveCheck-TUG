"""
scripts.run_single_trial
========================
Command-line interface to execute the full MoveCheck-TUG clinical assessment pipeline on an individual video trial.

Usage:
    python scripts/run_single_trial.py --video data/raw_videos/026_color.mp4 --all-exports
    python scripts/run_single_trial.py --video "data/raw_videos/TUG Test.mp4" --save-report --save-csv
"""

import argparse
from pathlib import Path
import sys

# Ensure root package is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movecheck.pipeline import TUGPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MoveCheck-TUG: Single Trial Processing and Clinical Kinematics Extraction."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video recording (.mp4).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to configuration YAML file (default: configs/default_config.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/pose_landmarker_full.task",
        help="Path to BlazePose pose_landmarker_full.task model bundle.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/outputs",
        help="Directory to save generated outputs (default: data/outputs).",
    )
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Render and save annotated video with skeletal wireframe and HUD timer.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Export structured Tier 3 metrics as a flat CSV file.",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Export frame-by-frame kinematic diagnostic telemetry as a CSV file.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Export complete Tier 3 metrics dictionary as a JSON file.",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Generate Tier 2 Clinical Mobility Summary Card as an HTML report.",
    )
    parser.add_argument(
        "--all-exports",
        action="store_true",
        help="Convenience flag: Enables --save-overlay, --save-csv, --save-frames, --save-json, and --save-report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress step-by-step progress logging in the terminal.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)

    if not video_path.is_file():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    save_overlay = args.save_overlay or args.all_exports
    save_csv = args.save_csv or args.all_exports
    save_frame_data = args.save_frames or save_csv or args.all_exports
    save_json = args.save_json or args.all_exports
    save_report = args.save_report or args.all_exports

    pipeline = TUGPipeline(
        config_path=args.config if Path(args.config).is_file() else None,
        model_path=args.model,
    )

    try:
        result = pipeline.process_video(
            video_path=video_path,
            save_overlay=save_overlay,
            save_csv=save_csv,
            save_frame_data=save_frame_data,
            save_json=save_json,
            save_report=save_report,
            output_dir=args.output_dir,
            verbose=not args.quiet,
        )
        if not result.tracking_valid and result.tracking_quality is not None:
            print(f"\n[WARNING] {result.tracking_quality.reason}", file=sys.stderr)
    except Exception as exc:
        print(f"\n[ERROR] Trial processing failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
