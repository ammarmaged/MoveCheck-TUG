import sys
import re
import csv
from pathlib import Path
import cv2
import numpy as np

# Automatically resolve project root (movecheck-tug/) regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_FOLDER = PROJECT_ROOT / "data" / "raw_videos"
OUTPUT_CSV = PROJECT_ROOT / "data" / "ground_truth" / "ground_truth_export.csv"
DEFAULT_DISTANCE_M = 3.0

HEADERS = [
    "Video_Filename", "View_Omega", "FPS", "Walkway_Distance_m",
    "F_start", "F_stand_end", "F_turn_start", "F_turn_end", "F_sit_start", "F_end",
    "Mid_Turn_Steps_true", "Incomplete_Chair_Rises_true",
    "T_STS_true (s)", "T_walk1_true (s)", "T_turn_true (s)",
    "T_walk2_true (s)", "T_sit_true (s)", "T_total_true (s)",
    "Outbound_Speed_true (m/s)", "Inbound_Speed_true (m/s)", "Speed_Ratio_true",
    "Total_Steps_true", "Cadence_true (steps/min)"
]

WINDOW_NAME = "MoveCheck-TUG Ground Truth Annotator"


def natural_sort_key(s):
    """Sort strings containing numbers naturally (e.g. video 2 before video 10)."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", str(s))]


def load_all_ground_truth(csv_path: Path) -> dict:
    """Load existing ground truth rows into a dictionary keyed by Video_Filename."""
    records = {}
    if not csv_path.is_file():
        return records

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row and "Video_Filename" in row:
                records[row["Video_Filename"].strip()] = row
    return records


def save_ground_truth_record(csv_path: Path, new_row: list):
    """Save or update a ground truth row in the CSV, preserving natural order."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_records = load_all_ground_truth(csv_path)

    # Convert new_row to dict
    filename = new_row[0]
    row_dict = {h: val for h, val in zip(HEADERS, new_row)}
    existing_records[filename] = row_dict

    # Sort records naturally by filename
    sorted_filenames = sorted(existing_records.keys(), key=natural_sort_key)

    while True:
        try:
            with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=HEADERS)
                writer.writeheader()
                for fn in sorted_filenames:
                    writer.writerow(existing_records[fn])
            break
        except PermissionError:
            print(f"\n[ERROR] Permission denied: '{csv_path.name}' is currently open in Excel or another program.")
            input("Please close Excel or the CSV file, then press Enter to retry saving...")


def annotate_video(video_path: Path, existing_data: dict = None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Unable to open video {video_path}")
        return None, "BACK"

    # Enable automatic container orientation (e.g. smartphone portrait rotation metadata)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    filename = video_path.name

    # Initialize marks and values from existing data if available
    marks = {
        "1_F_start": None,
        "2_F_stand_end": None,
        "3_F_turn_start": None,
        "4_F_turn_end": None,
        "5_F_sit_start": None,
        "6_F_end": None,
    }
    turn_steps = 0
    total_steps = 0
    inc_rises = 0
    view_mode = "CORRIDOR"
    curr_frame = 0

    if existing_data:
        try:
            view_mode = existing_data.get("View_Omega", "CORRIDOR")
            marks["1_F_start"] = int(existing_data["F_start"]) if existing_data.get("F_start") else None
            marks["2_F_stand_end"] = int(existing_data["F_stand_end"]) if existing_data.get("F_stand_end") else None
            marks["3_F_turn_start"] = int(existing_data["F_turn_start"]) if existing_data.get("F_turn_start") else None
            marks["4_F_turn_end"] = int(existing_data["F_turn_end"]) if existing_data.get("F_turn_end") else None
            marks["5_F_sit_start"] = int(existing_data["F_sit_start"]) if existing_data.get("F_sit_start") else None
            marks["6_F_end"] = int(existing_data["F_end"]) if existing_data.get("F_end") else None
            turn_steps = int(float(existing_data.get("Mid_Turn_Steps_true", 0)))
            total_steps = int(float(existing_data.get("Total_Steps_true", 0))) if existing_data.get("Total_Steps_true") else 0
            inc_rises = int(float(existing_data.get("Incomplete_Chair_Rises_true", 0)))

            # Jump directly to turn start if available, otherwise frame 0
            if marks["3_F_turn_start"] is not None:
                curr_frame = min(total_frames - 1, max(0, marks["3_F_turn_start"]))
        except Exception as e:
            print(f"Note: Error parsing existing data for {filename}: {e}. Starting fresh.")

    last_decoded_pos = -1
    last_valid_frame = None
    playing = False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        # Seek only when scrubbing; otherwise read sequentially
        if curr_frame != last_decoded_pos + 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, curr_frame)

        ret, frame = cap.read()

        # Handle unreadable frames gracefully
        if not ret or frame is None:
            playing = False
            if curr_frame > 0:
                total_frames = curr_frame
                curr_frame = max(0, total_frames - 1)
            if last_valid_frame is not None:
                frame = last_valid_frame.copy()
            else:
                print(f"Error: Could not read frames from {filename}")
                cap.release()
                cv2.destroyWindow(WINDOW_NAME)
                return None, "BACK"
        else:
            last_decoded_pos = curr_frame
            last_valid_frame = frame.copy()

        h, w = frame.shape[:2]

        # -------------------------------------------------------------
        # CREATE DEDICATED TOP HEADER BAR (Video is NEVER cropped or covered!)
        # -------------------------------------------------------------
        header_h = 125
        # Ensure header is wide enough for text
        canvas_w = max(w, 920)
        header = np.full((header_h, canvas_w, 3), (25, 25, 30), dtype=np.uint8)

        # Pad video width if header is wider
        if canvas_w > w:
            pad_left = (canvas_w - w) // 2
            pad_right = canvas_w - w - pad_left
            video_padded = cv2.copyMakeBorder(frame, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(15, 15, 15))
        else:
            video_padded = frame

        # Calculate live gait cadence preview
        f_st_preview = marks["2_F_stand_end"]
        f_ss_preview = marks["5_F_sit_start"]
        t_gait_preview = ((f_ss_preview - f_st_preview) / fps) if (f_st_preview is not None and f_ss_preview is not None and f_ss_preview > f_st_preview) else 0.0
        cad_preview = round((total_steps / t_gait_preview) * 60.0, 1) if (t_gait_preview > 0 and total_steps > 0) else 0.0
        cad_preview_str = f"{cad_preview:.1f} SPM" if cad_preview > 0 else "--- SPM"

        # Text Lines for Header
        sec = curr_frame / fps if fps > 0 else 0
        info1 = f"{filename} | Frame: {curr_frame}/{total_frames-1} ({sec:.2f}s) | FPS: {fps} | View [V]: {view_mode}"

        def fmt_mark(label, key):
            val = marks[key]
            return f"[{label}]:{val if val is not None else '---'}"

        info2 = f"{fmt_mark('1 Start', '1_F_start')}  {fmt_mark('2 Stand', '2_F_stand_end')}  {fmt_mark('3 TurnS', '3_F_turn_start')}  {fmt_mark('4 TurnE', '4_F_turn_end')}  {fmt_mark('5 SitS', '5_F_sit_start')}  {fmt_mark('6 End', '6_F_end')}"
        info3 = f"TurnSteps [S/X]: {turn_steps} | TotalSteps [T/B]: {total_steps} (Cadence: {cad_preview_str}) | Rock [R/E]: {inc_rises}"
        info4 = "[A/D]: -/+1f | [J/L]: -/+10f | [K]: Type Counts | [G]: TurnS | [ENTER]: Save | [N]: Next | [Q]: Menu"

        cv2.putText(header, info1, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(header, info2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(header, info3, (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 50), 2, cv2.LINE_AA)
        cv2.putText(header, info4, (12, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)

        # Thin separator line
        cv2.line(header, (0, header_h - 1), (canvas_w, header_h - 1), (60, 60, 70), 1)

        # Combine header and video vertically (Video frame is 100% visible, feet clearly seen!)
        full_display = np.vstack([header, video_padded])

        # Auto-scale if display height exceeds typical screen space
        disp_h, disp_w = full_display.shape[:2]
        max_allowed_h = 800
        if disp_h > max_allowed_h:
            scale = max_allowed_h / disp_h
            show_w = int(disp_w * scale)
            show_h = max_allowed_h
            resized_display = cv2.resize(full_display, (show_w, show_h), interpolation=cv2.INTER_AREA)
        else:
            resized_display = full_display

        cv2.imshow(WINDOW_NAME, resized_display)
        key = cv2.waitKey(25 if playing else 0) & 0xFF

        if key == ord(" "):
            playing = not playing
        elif key == ord("d"):
            playing = False
            curr_frame = min(total_frames - 1, curr_frame + 1)
        elif key == ord("a"):
            playing = False
            curr_frame = max(0, curr_frame - 1)
        elif key == ord("l"):
            playing = False
            curr_frame = min(total_frames - 1, curr_frame + 10)
        elif key == ord("j"):
            playing = False
            curr_frame = max(0, curr_frame - 10)
        elif key == ord("1"):
            marks["1_F_start"] = curr_frame
        elif key == ord("2"):
            marks["2_F_stand_end"] = curr_frame
        elif key == ord("3"):
            marks["3_F_turn_start"] = curr_frame
        elif key == ord("4"):
            marks["4_F_turn_end"] = curr_frame
        elif key == ord("5"):
            marks["5_F_sit_start"] = curr_frame
        elif key == ord("6"):
            marks["6_F_end"] = curr_frame
        elif key == ord("s"):
            turn_steps += 1
        elif key == ord("x"):
            turn_steps = max(0, turn_steps - 1)
        elif key in (ord("t"), ord("T")):
            total_steps += 1
        elif key in (ord("b"), ord("B")):
            total_steps = max(0, total_steps - 1)
        elif key == ord("r"):
            inc_rises += 1
        elif key == ord("e"):
            inc_rises = max(0, inc_rises - 1)
        elif key in (ord("k"), ord("K")):
            print(f"\n>>> Direct Count Input for {filename}")
            print(f"    Current Counts: Total Steps = {total_steps} | Mid-Turn Steps = {turn_steps} | Rocking = {inc_rises}")
            try:
                ans_tot = input(f"    Enter Total Ambulation Steps (press Enter to keep {total_steps}): ").strip()
                if ans_tot:
                    total_steps = max(0, int(ans_tot))
                ans_trn = input(f"    Enter Mid-Turn Steps (press Enter to keep {turn_steps}): ").strip()
                if ans_trn:
                    turn_steps = max(0, int(ans_trn))
                print(f"    [Updated] Total Steps = {total_steps} | Mid-Turn Steps = {turn_steps}\n")
            except ValueError:
                print("    [Error] Invalid integer entered; retaining existing counts.\n")
        elif key == ord("v"):
            view_mode = "LATERAL" if view_mode == "CORRIDOR" else "CORRIDOR"
        elif key in (ord("g"), ord("G")):
            # Quick jump to marked Turn Start
            if marks["3_F_turn_start"] is not None:
                playing = False
                curr_frame = min(total_frames - 1, max(0, marks["3_F_turn_start"]))
        elif key in (ord("n"), ord("N")):
            # User wants to go to next video
            cap.release()
            cv2.destroyWindow(WINDOW_NAME)
            return None, "NEXT"
        elif key in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or ESC
            cap.release()
            cv2.destroyWindow(WINDOW_NAME)
            return None, "BACK"
        elif key in (13, 10):  # ENTER saves row
            if None in marks.values():
                missing = [k for k, v in marks.items() if v is None]
                print(f"Warning: Missing marks {missing}! Please mark all 6 boundaries before saving.")
                continue

            f_s, f_st, f_ts, f_te, f_ss, f_e = [marks[k] for k in sorted(marks.keys())]
            t_sts = round((f_st - f_s) / fps, 2)
            t_w1 = round((f_ts - f_st) / fps, 2)
            t_trn = round((f_te - f_ts) / fps, 2)
            t_w2 = round((f_ss - f_te) / fps, 2)
            t_sit = round((f_e - f_ss) / fps, 2)
            t_tot = round((f_e - f_s) / fps, 2)
            v_out = round(DEFAULT_DISTANCE_M / t_w1, 2) if t_w1 > 0 else 0
            v_in = round(DEFAULT_DISTANCE_M / t_w2, 2) if t_w2 > 0 else 0
            s_rat = round(v_in / v_out, 2) if v_out > 0 else 0

            # Compute true spatiotemporal gait cadence across active ambulation
            t_gait = round((f_ss - f_st) / fps, 2) if (f_ss > f_st) else 0.0
            cad_true = round((total_steps / t_gait) * 60.0, 1) if (t_gait > 0 and total_steps > 0) else 0.0

            cap.release()
            cv2.destroyWindow(WINDOW_NAME)
            return (
                [
                    filename, view_mode, fps, DEFAULT_DISTANCE_M,
                    f_s, f_st, f_ts, f_te, f_ss, f_e,
                    turn_steps, inc_rises,
                    t_sts, t_w1, t_trn, t_w2, t_sit, t_tot,
                    v_out, v_in, s_rat,
                    total_steps, cad_true,
                ],
                "SAVED",
            )

        if playing:
            if curr_frame < total_frames - 1:
                curr_frame += 1
            else:
                playing = False


def print_menu(video_files: list, existing_records: dict):
    """Print an interactive selection menu."""
    print("\n" + "=" * 76)
    print(" MoveCheck-TUG — Ground Truth Annotation & Review Tool")
    print("=" * 76)
    print(f"Target CSV: {OUTPUT_CSV.relative_to(PROJECT_ROOT)}")
    print("-" * 76)

    for idx, vpath in enumerate(video_files, start=1):
        fn = vpath.name
        if fn in existing_records:
            rec = existing_records[fn]
            t_tot = rec.get("T_total_true (s)", "?")
            f_ts = rec.get("F_turn_start", "?")
            f_te = rec.get("F_turn_end", "?")
            steps = rec.get("Mid_Turn_Steps_true", "?")
            tot_st = rec.get("Total_Steps_true", "?")
            cad = rec.get("Cadence_true (steps/min)", "?")
            view = rec.get("View_Omega", "?")
            status = f"[Annotated] T_tot: {t_tot}s | Steps: Turn={steps}, Tot={tot_st} (Cad: {cad} SPM) | {view}"
        else:
            status = "[NOT ANNOTATED]"
        print(f"  [{idx:2d}] {fn:<15} {status}")

    print("-" * 76)
    print("Controls / Options:")
    print("  • Type a video number (e.g. '6' or 'video 6') to open/edit that video.")
    print("  • Type 'n' (or press Enter) to open the NEXT video.")
    print("  • Type 'q' to exit.")
    print("=" * 76)


def main():
    video_files = sorted(VIDEO_FOLDER.glob("*.mp4"), key=natural_sort_key)
    if not video_files:
        print(f"Error: No MP4 videos found in {VIDEO_FOLDER}")
        return

    # Check for CLI argument (e.g. python annotate_ground_truth.py 6)
    cli_target = None
    if len(sys.argv) > 1:
        cli_target = sys.argv[1].strip()

    last_viewed_idx = -1
    pending_next = False

    while True:
        existing_records = load_all_ground_truth(OUTPUT_CSV)

        target_file = None
        target_idx = None

        if cli_target:
            query = cli_target.lower()
            cli_target = None  # Consume CLI target
            # Match number or name
            for idx, vpath in enumerate(video_files):
                num_match = re.search(r"\b(\d+)\b", vpath.name)
                vnum = num_match.group(1) if num_match else ""
                if query == vpath.name.lower() or query == vnum or query == f"video {vnum}":
                    target_file = vpath
                    target_idx = idx
                    break
            if not target_file:
                print(f"Warning: Could not find video matching '{query}'. Showing menu instead.")

        if pending_next:
            pending_next = False
            target_idx = (last_viewed_idx + 1) % len(video_files)
            target_file = video_files[target_idx]

        if not target_file:
            print_menu(video_files, existing_records)
            try:
                choice = input("\nEnter video number, 'n', or 'q': ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting annotator. Goodbye!")
                break

            if choice.lower() in ("q", "quit", "exit"):
                print("Exiting annotator. Goodbye!")
                break
            elif choice.lower() in ("n", "next", ""):
                # 1. Try to find first unannotated video
                unannotated_found = False
                for idx, vpath in enumerate(video_files):
                    if vpath.name not in existing_records:
                        target_file = vpath
                        target_idx = idx
                        unannotated_found = True
                        break

                # 2. If all are annotated, advance to the next video in numerical order!
                if not unannotated_found:
                    target_idx = (last_viewed_idx + 1) % len(video_files)
                    target_file = video_files[target_idx]
                    print(f"Opening video in sequence: {target_file.name}")
            else:
                choice_clean = choice.lower().replace(".mp4", "")
                num_match = re.search(r"\b(\d+)\b", choice_clean)
                target_num = num_match.group(1) if num_match else choice_clean

                # Check by index (1 to N)
                if target_num.isdigit() and 1 <= int(target_num) <= len(video_files):
                    # Check if user typed video 1-15 or list index
                    for idx, vpath in enumerate(video_files):
                        if f"video {target_num}.mp4" == vpath.name.lower() or target_num == vpath.name.lower():
                            target_file = vpath
                            target_idx = idx
                            break
                    if not target_file:
                        target_idx = int(target_num) - 1
                        target_file = video_files[target_idx]
                else:
                    for idx, vpath in enumerate(video_files):
                        if target_num in vpath.name.lower():
                            target_file = vpath
                            target_idx = idx
                            break

                if not target_file:
                    print(f"Invalid selection: '{choice}'. Please enter a valid video number.")
                    continue

        # Open and annotate chosen video
        print(f"\n>>> Opening [{target_idx+1}/{len(video_files)}] {target_file.name} for annotation/editing...")
        existing_data = existing_records.get(target_file.name)
        if existing_data:
            print(f"    Loaded existing annotations for {target_file.name}. Jumped to Turn Start (Press 'G' anytime).")
        print("    Keys: [ENTER] Save | [N] Next Video | [Q/ESC] Menu")

        last_viewed_idx = target_idx
        row, action = annotate_video(target_file, existing_data)

        if action == "SAVED" and row:
            save_ground_truth_record(OUTPUT_CSV, row)
            print(f"\n[SUCCESS] Saved updated ground truth for {row[0]} to {OUTPUT_CSV.name}")
            print(f"          T_total: {row[17]}s | STS: {row[12]}s | Turn: {row[14]}s | TurnSteps: {row[10]} | TotSteps: {row[21]} | Cadence: {row[22]} SPM | Rocking: {row[11]}")
        elif action == "NEXT":
            print(f"\n[INFO] Moving to next video in sequence...")
            pending_next = True
        elif action == "BACK":
            print(f"\n[INFO] Returned to menu without changes for {target_file.name}.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
