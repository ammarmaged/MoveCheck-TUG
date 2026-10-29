# MoveCheck-TUG: Manual Ground Truth Annotation Protocol & Guide

This document defines the standardized visual annotation protocol for labeling Timed Up and Go (TUG) videos. These visual criteria are mathematically aligned with the biomechanical segmenters (`corridor_segmenter.py` and `lateral_segmenter.py`) and kinematic metrics implemented in MoveCheck-TUG.

---

## Overview of the 6 Transition Frame Boundaries

```
[1] F_start       Seat-Off / Forward Lean Onset
      │
      ▼           (Sit-to-Stand Phase: T_STS)
[2] F_stand_end   Upright Standing Achieved / First Forward Step
      │
      ▼           (Walk-Out Phase: T_walk1)
[3] F_turn_start  180° Mid-Turn Initiation (Deceleration & Steering Step)
      │
      ▼           (Mid-Turn Phase: T_turn)
[4] F_turn_end    180° Mid-Turn Completion (Realigned to Chair)
      │
      ▼           (Walk-Back Phase: T_walk2)
[5] F_sit_start   Chair Arrival & Descent Onset / Turn-to-Sit
      │
      ▼           (Stand-to-Sit Phase: T_sit)
[6] F_end         Full Seat Contact & Motion Halted
```

---

## Detailed Frame-by-Frame Detection Criteria

### 1. `[1] F_start`: Seat-Off / Trunk Flexion Onset
* **System Algorithmic Rule:** Onset of intentional forward trunk pitch flexion (`trunk_angle` increases) or vertical lift velocity of the hip ($V_y < 0$).
* **What to Look for in the Video:**
  * Scrub to when the person is sitting motionless before the test starts.
  * Advance frame-by-frame (`D`).
  * **The Frame:** The exact frame the person **initiates forward leaning of the trunk** to generate momentum, or the instant the thighs/buttocks begin lifting off the seat cushion.
  * *Special Case (Rocking Retries):* If the patient rocks back and forth before standing, mark the very first intentional forward lean that initiates the standing sequence.

---

### 2. `[2] F_stand_end`: Standing Extension Complete / Walk Onset
* **System Algorithmic Rule:** Pelvis reaches maximum vertical lift ($Y_{\text{hip}}$ settles, $V_y \rightarrow 0$) AND trunk angle reaches minimum forward lean (upright posture).
* **What to Look for in the Video:**
  * Watch the hips, knees, and upper body straighten.
  * **The Frame:** The frame where the hips and knees reach **full extension (upright standing)**, the torso un-leans to vertical posture, and the person transitions into the first forward walking step.
  * *Tip:* If the person begins stepping immediately without pausing (fluid transition), mark the frame where the rise upward stops and horizontal forward movement takes over.

---

### 3. `[3] F_turn_start`: 180° Mid-Turn Initiation
* **System Algorithmic Rule:**
  * *Corridor:* Apparent shoulder width narrows by $>12\%$ (body begins yaw rotation $\approx 28^\circ$ away from optical axis).
  * *Lateral:* Forward walking speed drops below $70\%$ of cruising velocity (deceleration into the turnaround cone).
* **What to Look for in the Video:**
  * Watch as the person approaches the 3-meter mark or cone.
  * **The Foot Cue (Steering Step):** The exact frame the lead foot makes contact with the floor (heel-strike/plant) **angled away from the straight walking vector** (diagonal or sideways).
  * **The Torso Cue:** In Corridor view, the exact frame the chest and shoulders start visibly rotating sideways away from facing the camera.
  * **The Speed Cue:** In Lateral view, the frame where forward progression visibly slows down and the plant foot touches down near the cone.

---

### 4. `[4] F_turn_end`: 180° Mid-Turn Completion
* **System Algorithmic Rule:**
  * *Corridor:* Shoulders complete the 180° swap ($\Delta X$ sign flip) and widen back to $\ge 85\%$ facing the return direction.
  * *Lateral:* Translation reverses direction and reaches $\ge 50\%$ of return cruising velocity back toward the chair.
* **What to Look for in the Video:**
  * Watch the person pivot around the cone.
  * **The Frame:** The exact frame the 180° body rotation is **finished**—the trunk and feet are completely squared up facing back toward the chair, and the person takes their first straight return walking step.

---

### 5. `[5] F_sit_start`: Chair Arrival & Descent Onset
* **System Algorithmic Rule:** Participant enters chair proximity envelope AND actively initiates sitting kinematics: pelvis descent ($V_y > 0$), forward trunk flexion, or turn-to-sit rotation.
* **What to Look for in the Video:**
  * Watch as the person walks back and reaches the chair.
  * **The Frame:** The exact moment they stop walking forward and begin the sitting action:
    * *Option A (Turn-to-sit):* The frame they start pivoting their body around to put their back to the chair.
    * *Option B (Direct descent):* If already facing away, the frame the hips/knees begin to bend and the pelvis starts descending toward the seat.

---

### 6. `[6] F_end`: Full Seat Contact & Test Completion
* **System Algorithmic Rule:** Hip $Y$-coordinate returns to seated baseline level ($Y_{\text{base}}$) AND vertical velocity drops to zero ($|V_y| \le 0.030$).
* **What to Look for in the Video:**
  * Watch the descent into the chair.
  * **The Frame:** The exact frame the buttocks make **full contact with the seat cushion**, the body weight is fully supported by the chair, and all downward motion stops.
  * *Note:* If the person slides back or adjusts posture slightly after sitting, mark the initial firm seat contact where downward descent ceased.

---

## Discrete Biomarkers (Counts)

### `Mid_Turn_Steps_true` (Step Count during Mid-Turn)
* **What to Count:** Count every distinct foot movement taken strictly **between `F_turn_start` and `F_turn_end`**.
* **What counts as a step:** Any time a foot lifts off the ground and plants down to redirect the body.
* *Example:* If a patient plants right foot to initiate turn (step 1), pivots left foot around (step 2), and steps right foot forward to realign (step 3) $\rightarrow$ **3 steps**.
* *Clinical Note:* Healthy adults typically take 2–3 steps. Frail or parkinsonian patients take 4–6+ short shuffling steps.

### `Incomplete_Chair_Rises_true` (Rocking Retries)
* **What to Count:** Number of failed, aborted attempts to stand up before succeeding.
* **What counts:** The patient leans forward or lifts partially off the seat, loses momentum or balance, and collapses/falls back onto the chair cushion before trying again.
* *Values:*
  * Normal, fluid rise on first try $\rightarrow$ **0**.
  * Rocks back once and succeeds on second try $\rightarrow$ **1**.
  * Failed twice, succeeded on third try $\rightarrow$ **2** (e.g. video 7, video 14).
  * Failed three times, succeeded on fourth try $\rightarrow$ **3** (e.g. video 13).

---

## Keyboard Reference in `scripts/annotate_ground_truth.py`

| Key | Action |
| :---: | :--- |
| **`A` / `D`** | Step backward / forward by **1 frame** (precise scrutiny) |
| **`J` / `L`** | Step backward / forward by **10 frames** (fast scrub) |
| **`SPACE`** | Play / Pause continuous video playback |
| **`G`** | Jump directly to marked `F_turn_start` |
| **`1` – `6`** | Set transition frames `1_F_start` through `6_F_end` at the current frame |
| **`S` / `X`** | Increase / Decrease `Mid_Turn_Steps_true` (+1 / -1) |
| **`R` / `E`** | Increase / Decrease `Incomplete_Chair_Rises_true` (+1 / -1) |
| **`V`** | Toggle Viewpoint mode (`CORRIDOR` $\leftrightarrow$ `LATERAL`) |
| **`ENTER`** | Save/Update ground truth row in `data/ground_truth/ground_truth_export.csv` |
| **`ESC`** | Close current video and return to video selection menu |
