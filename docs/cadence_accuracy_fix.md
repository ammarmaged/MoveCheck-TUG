# Why Gait Cadence Accuracy Was Low & How We Fixed It

## 1. Quick Summary

Originally, MoveCheck-TUG measured walking **cadence** (steps per minute, `SPM`) with an error of **`8.72 SPM` (`10.4%` error, correlation `r = 0.749`)** across all 18 videos.

After fixing two bugs in how steps are counted during straight walking (`movecheck/metrics/kinematics.py`), the error dropped by nearly **half**:
* **Cadence Error (MAE):** `8.72 SPM` → **`4.72 SPM`** (`RMSE: 6.04 SPM`)
* **Percentage Error:** `10.4%` → **`5.3%`**
* **Correlation (Pearson *r*):** `0.749` → **`0.921`**
* **Reliability (ICC 2,1):** `0.751` → **`0.912`**

Everything else (`Total Duration MAE = 0.23 s`, `Sit-to-Stand MAE = 0.39 s`, `Macro F1 = 0.900`, `Rocking Accuracy = 100.0%`) stayed just as strong because we did not need to change any phase timing rules.

---

## 2. How MoveCheck-TUG Calculates Cadence

Cadence only measures active walking and turning (it ignores sitting up at the start and sitting down at the end):

$$\text{Cadence (SPM)} = \frac{\text{Walk-Out Steps} + \text{Mid-Turn Steps} + \text{Walk-Back Steps}}{\text{Walking + Turning Time in Minutes}}$$

Both our automated pipeline (`KinematicsExtractor._compute_cadence`) and the manual ground truth use this exact same formula. So whenever cadence was wrong, it came from **counting too many steps**, **missing real steps**, or a small mismatch in **walking time**.

---

## 3. What Was Going Wrong (In Simple English)

Inside `KinematicsExtractor._count_steps_in_window`, the step detector looks for speed spikes ("peaks") in each foot as it swings forward. Before our fix, it had **two opposite problems at the same time**:

### Problem A: Counting 1 step twice (`video 3, 4, 16` → Cadence too high)
* **What happened:** The code checks the **Left foot** and **Right foot** separately. For each foot, it only waited **`0.35 seconds`** (`10` frames at 30 FPS) before allowing another peak on that **same** foot.
* **Why that is a bug:** `0.35 seconds` is the minimum time between **Left foot → Right foot** (two different feet taking quick steps). It is **not** how long one foot takes before stepping again! Even a fast walker moves the *same* foot (`Left → Left` or `Right → Right`) only once every **`0.7 to 1.2 seconds`**.
* **Result:** Whenever loose clothes fluttered (`video 4`) or a foot wobbled slightly mid-step (`video 3, 16`), the detector saw two bumps `10–15` frames apart on the same leg and counted **one step as two**:
  * **`video 4.mp4`:** Counted **`26` steps** instead of **`20`** → Cadence jumped to **`103.7 SPM`** (True: `79.1`).
  * **`video 3.mp4`:** Counted **`26` steps** instead of **`21`** → Cadence jumped to **`93.7 SPM`** (True: `78.3`).
  * **`video 16.mp4`:** Counted **`22` steps** instead of **`19`** → Cadence jumped to **`95.7 SPM`** (True: `80.5`).

### Problem B: Missing real steps when the person is far away (`video 6, 7, 9` → Cadence too low)
* **What happened:** In frontal Corridor videos, the person starts far from the camera, walks toward the camera (`Walk-Back`), or walks away toward the far chair (`Walk-Out`). When they are far away, they look **2.5–3× smaller** on the screen, so their feet move only a couple of pixels per step.
* **Why that broke:** Instead of adjusting for how close or far the person is in each frame, the old code measured the **median torso size across the whole walk** (and forced a minimum floor of `max(0.12, torso_len)`) and used **one fixed speed cutoff** (`0.015 * torso_len`) for the entire walk.
* **Result:** Up close, steps looked huge and easily passed the cutoff. Far away near the chair, slow shuffling steps (`0.0010–0.0019` per frame) fell just below the fixed cutoff (`0.0020–0.0024`), making the detector go blind for **5 to 9 seconds at a time**:
  * **`video 9.mp4`:** Missed **`6` steps** (`29` vs `35` true) → Cadence dropped to **`53.2 SPM`** (True: `70.4`).
  * **`video 7.mp4`:** Missed **`7` steps** (`27` vs `34` true) → Cadence dropped to **`67.0 SPM`** (True: `78.2`).
  * **`video 6.mp4`:** Missed **`5` steps** (`30` vs `35` true) → Cadence dropped to **`70.0 SPM`** (True: `81.3`).

### Note on Two Other Small Effects
1. **Why we skipped visibility interpolation:** We also tested smoothing over frames where foot visibility dipped (`< 0.35`), thinking it would remove cloth glitches. Testing across all 18 videos showed it actually hurt (`5.82 SPM` error instead of `4.72 SPM`) because real fast foot swings also briefly lose visibility and got erased.
2. **Remaining small gap from timer boundaries:** In `video 9`, `Sit-to-Stand` ended early, adding `~2.9 s` of extra time into the walking window (which pulls its cadence down to `60.5` vs `70.4` even with 33/35 steps). We kept the phase boundary rules untouched so total duration (`0.23 s` MAE) and rocking accuracy (`100%`) stayed safe.

---

## 4. Exactly How We Fixed It in Code

We updated **`movecheck/metrics/kinematics.py`** in three clean steps:

### Fix 1: Wait a realistic same-foot stride time (`0.65 s`) during straight walking
In `KinematicsExtractor._compute_cadence`, for `WALK_OUT` and `WALK_BACK`, we increased `min_step_dist_sec` from **`0.35 s`** to **`0.65 s`** (~19 frames at 30 FPS):
* A single foot cannot fire two peaks within `0.65 s` (blocking 10–15 frame jitter/cloth double-counts).
* Meanwhile, we kept the **inter-limb gap (`refractory_sec = 0.25 s`)**, so **Left and Right feet can still alternate quickly** (supporting walking speeds all the way up to `~184 SPM`, well above normal and clinical TUG speeds).
* We kept `MID_TURN` unchanged (`0.35 s`), since people actually take short quick pivot adjustments on the same foot while turning 180°.

### Fix 2: Scale foot speed frame-by-frame by the person's height on screen
We added a helper `_smoothed_torso_scale(win)` and enabled `per_frame_torso_norm=True` for `WALK_OUT` and `WALK_BACK`:
* At every frame `t`, we measure the person's torso height in the image (`shoulder_mid` to `hip_mid`), smooth it with an edge-padded moving average (`up to 11 frames` so edges never dip), and floor it safely at `0.04` (removing the old `0.12` clamp that made thresholds too strict for distant people).
* We then divide the smoothed left and right foot speeds at every frame by that frame's torso height:
  $$\text{Normalized Foot Speed}(t) = \frac{\text{Foot Speed}(t)}{\text{Smoothed Torso Height}(t)}$$
* **Why this works:** When the person is 3 meters away and `2.5×` smaller on camera, both `Foot Speed(t)` and `Torso Height(t)` shrink `2.5×` together — so their ratio stays consistent across the entire room.
* With this scale-free signal, we use `prominence_factor = 0.012` (the same sensitivity already used for turn steps).

### Fix 3: Automated Test Coverage
Added `test_corridor_cadence_per_frame_torso_norm_and_stride_spacing` in `tests/test_metrics.py` to verify both behaviors:
1. A synthetic walking person shrinking from torso `0.24` (near) down to `0.07` (far) still gets their steps detected cleanly at the far end.
2. Two artificial jitter bumps `12` frames (`0.40 s`) apart on the same foot are counted as **1 step**, not 2.

---

## 5. Before vs. After Results (All 18 Videos)

### Overall Cohort Accuracy (`N = 18`)

| Metric | Before Fix | **After Fix** | Improvement |
| :--- | :---: | :---: | :--- |
| **Cadence MAE** | `8.72 SPM` | **`4.72 SPM`** | **`-4.00 SPM` (`46%` lower error)** |
| **Cadence RMSE** | `10.69 SPM` | **`6.04 SPM`** | **`-4.65 SPM`** |
| **Relative Error (%)** | `10.4%` | **`5.3%`** | Well under `< 10%` benchmark |
| **Pearson Correlation (*r*)** | `0.749` | **`0.921`** | Surpasses `>= 0.85` benchmark |
| **Reliability ICC(2,1)** | `0.751` | **`0.912`** | Surpasses `>= 0.85` benchmark |
| **Mean Bias [95% LoA]** | `+0.69 [-20.81, 22.20]` | **`-2.36 [-13.57, 8.85]`** | Much tighter agreement limits |

### Notable Per-Video Improvements

| Video | Ground Truth Cadence | Before Fix | **After Fix** |
| :--- | :---: | :---: | :---: |
| **`video 4.mp4`** (wide clothes) | `79.1 SPM` | `103.7 SPM` (`+24.6`) | **`79.8 SPM`** (`+0.7`!) |
| **`video 6.mp4`** (slow walk) | `81.3 SPM` | `70.0 SPM` (`-11.3`) | **`81.7 SPM`** (`+0.4`!) |
| **`video 14.mp4`** | `112.4 SPM` | `103.3 SPM` (`-9.1`) | **`113.2 SPM`** (`+0.8`!) |
| **`video 18.mp4`** | `78.2 SPM` | `83.6 SPM` (`+5.4`) | **`79.6 SPM`** (`+1.4`!) |
| **`video 7.mp4`** (slow walk) | `78.2 SPM` | `67.0 SPM` (`-11.2`) | **`76.9 SPM`** (`-1.3`!) |
| **`video 3.mp4`** | `78.3 SPM` | `93.7 SPM` (`+15.4`) | **`75.6 SPM`** (`-2.7`) |
| **`video 16.mp4`** (distant) | `80.5 SPM` | `95.7 SPM` (`+15.2`) | **`87.0 SPM`** (`+6.5`) |
| **`video 9.mp4`** (very slow) | `70.4 SPM` | `53.2 SPM` (`-17.2`) | **`60.5 SPM`** (`-9.9`) |

*Unit tests verified via `.venv\Scripts\pytest` (`54 passed`); full 18-trial results verified via `scripts/benchmark_dataset.py --no-overlay` and `scripts/evaluate_dataset.py`.*
