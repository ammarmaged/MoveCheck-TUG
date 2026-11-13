# MoveCheck-TUG: Loose Clothing & Abaya Pre-Processing Implementation Plan

## 1. Objective & Clinical Motivation

### Problem Statement
Monocular RGB human pose estimation (MediaPipe BlazePose) suffers landmark tracking degradation when participants wear loose, wide, or dark flowing garments (e.g., wide-leg trousers, long skirts, gowns, or **Abayas / عباية**). This degradation stems from two primary visual failure modes:

1. **Photometric Shadow Crushing:** Dark fabrics and shadowed regions crush pixel luminance gradients together. Key anatomical cues—such as lap folds during Sit-to-Stand, knee push against cloth during walking, and shoe boundaries beneath the garment hem—collapse into a uniform low-contrast silhouette.
2. **Reduced Hemline-to-Foot Edge Contrast:** At the bottom of wide garments, the transition between the hemline, ankle/shoe, and floor lacks sharp spatial gradients, causing distal foot landmarks (`ankle`, `heel`, `foot_index`) to drop below tracking confidence thresholds or inject high-frequency coordinate flutter.

### Scope & Constraint
Implement a **lightweight, deterministic computer vision pre-processing filter** that enhances subtle fabric folds and foot-hemline edge gradients **strictly before pose inference**, without altering the core Finite-Time Finite State Machine (FT-FSM) architecture or thesis methodology.

---

## 2. Architectural Placement & Data Flow

In MoveCheck-TUG, decoded video frames from `VideoReader` are consumed in two separate stages:
1. **Pose Extraction ([`movecheck/pose/pose_tracker.py`](../movecheck/pose/pose_tracker.py)):** Converts BGR frames into $(33, 4)$ landmark tensors $[x, y, z, \text{visibility}]$.
2. **Clinical Overlay Rendering ([`movecheck/visualization/overlay.py`](../movecheck/visualization/overlay.py)):** Renders the skeleton wireframe, phase badges, and live stopwatch onto the original video (`*_annotated.mp4`).

```mermaid
flowchart LR
    A["VideoReader<br/>(Raw BGR Frame)"] --> B["preprocess_frame_for_pose()<br/>CIE LAB + CLAHE + Unsharp Mask"]
    B --> C["MediaPipe BlazePose<br/>(PoseTracker)"]
    C --> D["RestingBuffer &<br/>Signal Normalizer"]
    D --> E["FT-FSM Segmenters &<br/>3-Tier Kinematics"]
    A -. "Unmodified natural video" .-> F["Clinical Video Overlay<br/>(*_annotated.mp4)"]
    E --> F
```

### Key Architectural Advantages
* **Zero Downstream Disruption:** The output shape `(33, 4)` (`np.float32`) from `PoseTracker.extract_landmarks()` remains identical. `RestingBuffer`, `ViewpointClassifier`, `CorridorSegmenter`, `LateralSegmenter`, and `compute_kinematics` require zero structural changes.
* **Natural Visual Reporting:** Because the filter operates exclusively inside `PoseTracker`, exported `*_annotated.mp4` videos retain natural room colors and lighting for clinical review while BlazePose inspects the contrast-enhanced representation.
* **Performance Efficiency:** Pre-allocating the OpenCV `CLAHE` object inside `PoseTracker.__init__()` and converting directly from `LAB` to `RGB` avoids per-frame object allocation and redundant `LAB -> BGR -> RGB` conversions (~1.5–2.5 ms overhead per frame).

---

## 3. Mathematical & Algorithmic Specification

Inside `movecheck/pose/pose_tracker.py`, we will implement a dedicated helper function `preprocess_frame_for_pose()` executing the following four stages:

### Stage 1: Color Space Conversion ($\text{BGR} \rightarrow \text{CIE LAB}$)
Convert the incoming raw BGR frame into perceptually uniform CIE LAB space and split channels:
* $L$: Luminance ($[0, 255]$)
* $A$: Green–Red opponent chromaticity
* $B$: Blue–Yellow opponent chromaticity

```python
lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
l_channel, a_channel, b_channel = cv2.split(lab)
```
*Why CIE LAB?* Modifying contrast directly in RGB/BGR distorts skin hues and clothing colors, which can disrupt BlazePose's person/ROI detector. Isolating $L$ boosts structural folds while leaving chromatic channels $A$ and $B$ untouched.

### Stage 2: $L$-Channel Contrast Enhancement (CLAHE)
Apply Contrast-Limited Adaptive Histogram Equalization strictly to the $L$-channel:
* **Parameters:**
  * `clipLimit`: `2.5`
  * `tileGridSize`: `(8, 8)`

```python
# Pre-allocated once in PoseTracker.__init__() (or created on demand if helper called standalone)
l_enhanced = clahe.apply(l_channel)
```
*Effect:* Locally stretches compressed luminance values in shadowed regions within each $8 \times 8$ tile while bounding noise amplification via `clipLimit=2.5`, revealing fabric folds across knees, hips, and shoulders on wide or dark clothing.

### Stage 3: Overflow-Safe $L$-Channel Edge Sharpening (Unsharp Mask)
1. Apply a Gaussian blur to `l_enhanced`:
   * Kernel size: `(5, 5)`
   * $\sigma = 1.0$
   ```python
   l_blurred = cv2.GaussianBlur(l_enhanced, (5, 5), sigmaX=1.0, sigmaY=1.0)
   ```
2. Compute the sharpened luminance channel:
   $$L_{\text{sharp}} = L_{\text{enhanced}} + 0.35 \times (L_{\text{enhanced}} - L_{\text{blurred}})$$
   Algebraically expanded as:
   $$L_{\text{sharp}} = 1.35 \cdot L_{\text{enhanced}} - 0.35 \cdot L_{\text{blurred}}$$

   **Critical Safety Requirement (Avoiding `uint8` Wrap-Around):**
   Performing naive NumPy subtraction `(l_enhanced - l_blurred)` on `uint8` arrays causes modular integer underflow (e.g., `10 - 20 = 246`), producing bright speckle noise artifacts. Instead, we use OpenCV's saturation-safe `cv2.addWeighted`, which computes in higher precision and clips outputs cleanly to $[0, 255]$:
   ```python
   l_sharp = cv2.addWeighted(l_enhanced, 1.35, l_blurred, -0.35, 0)
   ```
*Effect:* Strengthens high-frequency edge transitions at the garment hemline, ankles, and shoes without ringing artifacts.

### Stage 4: Reconstruction & Direct Hand-Off
Merge $L_{\text{sharp}}$ with the original unmodified chromaticity channels $A$ and $B$, and convert back to RGB for `mp.Image`:
```python
lab_sharp = cv2.merge((l_sharp, a_channel, b_channel))
frame_rgb = cv2.cvtColor(lab_sharp, cv2.COLOR_LAB2RGB)
```
*(When `preprocess_frame_for_pose` returns BGR for standalone callers, `cv2.COLOR_LAB2BGR` is used; inside `PoseTracker.extract_landmarks()`, converting directly to RGB avoids an extra pass.)*

---

## 4. Synergy with Existing Pipeline Defenses & Future Considerations

### Integration with Existing Occlusion Handling
* **State 0 Calibration (`resting_buffer.py`):** Sharper hip-lap contrast stabilizes seated `baseline_hip_y` and `baseline_torso_length`.
* **Linear Gap Interpolation (`normalizer.py`):** Brief 1–3 frame dropouts mid-stride are interpolated cleanly via `interpolate_missing_frames()`.
* **3-Tier Quality Architecture (`kinematics.py`):**
  * **Tier 1 (`heel_toe`):** Benefits directly from enhanced shoe-hemline contrast when feet peek beneath wide pants or Abayas.
  * **Tier 2 (`ankle`/`knee` fallback):** If a floor-length Abaya hides the feet completely (`visibility < 0.50`), CLAHE-enhanced knee/shin fabric drape oscillations assist Tier 2 proximal tracking.

### Realistic Physical Limits & Optional Next-Step Notes (Severe Abaya Cases)
Contrast enhancement solves **photometric shadow loss**, not **complete physical occlusion**. If trials involve floor-length opaque Abayas that fully hide both legs with zero contour cues, two optional follow-up enhancements in `PoseTracker` can be evaluated independently after validating this filter:
1. Transitioning `PoseLandmarkerOptions` from `RunningMode.IMAGE` to `RunningMode.VIDEO` (enabling frame-to-frame temporal landmark tracking through brief occlusions).
2. Lowering `min_pose_detection_confidence` / `min_tracking_confidence` (e.g., from `0.5` to `0.35`) when clothing lowers per-frame silhouette confidence.

---

## 5. File-by-File Modification Plan

| Target File | Exact Planned Changes |
|:---|:---|
| [`configs/default_config.yaml`](../configs/default_config.yaml) | Add a `pose:` configuration block:<br/>• `enhance_contrast: true`<br/>• `clahe_clip_limit: 2.5`<br/>• `clahe_tile_grid_size: [8, 8]`<br/>• `sharpen_weight: 0.35`<br/>• `blur_kernel_size: [5, 5]`<br/>• `blur_sigma: 1.0` |
| [`movecheck/pose/pose_tracker.py`](../movecheck/pose/pose_tracker.py) | 1. Implement `preprocess_frame_for_pose(frame_bgr, clip_limit=2.5, tile_grid_size=(8, 8), sharpen_weight=0.35, blur_ksize=(5, 5), blur_sigma=1.0, clahe=None, return_rgb=False) -> np.ndarray`.<br/>2. Extend `PoseTracker.__init__()` with optional parameters (`enhance_contrast: bool = True`, `clahe_clip_limit: float = 2.5`, `clahe_tile_grid_size: Tuple[int, int] = (8, 8)`, `sharpen_weight: float = 0.35`) and pre-allocate `self._clahe = cv2.createCLAHE(...)`.<br/>3. Inside `PoseTracker.extract_landmarks()`, apply preprocessing when `self.enhance_contrast` is `True` before constructing `mp.Image`. |
| [`movecheck/pipeline.py`](../movecheck/pipeline.py) | Read `pose` config settings inside `TUGPipeline._load_config()` and pass `enhance_contrast` / CLAHE parameters when instantiating `PoseTracker`. |
| [`tests/test_pose_tracker.py`](../tests/test_pose_tracker.py) | Add isolated unit tests verifying:<br/>• Output shape `(H, W, 3)` and `dtype == np.uint8`.<br/>• Local gradient/contrast amplification on synthetic dark low-contrast fabric fold images.<br/>• Zero `uint8` underflow/wrap-around artifacts around dark-to-bright step edges.<br/>• Toggle behavior (`enhance_contrast=True` vs `False`) preserves `PoseTracker` output schema `(33, 4)` on blank and synthetic frames. |

---

## 6. Verification & Evaluation Plan

1. **Automated Unit Tests:**
   Run `.venv\Scripts\pytest` to verify all existing 40 tests plus new pre-processing unit tests pass with 0 errors.
2. **Full Cohort Regression & Benchmark:**
   * Re-run batch processing on the dataset:
     ```powershell
     .venv\Scripts\python scripts/benchmark_dataset.py --no-overlay
     ```
   * Re-run quantitative validation against visual ground truth:
     ```powershell
     .venv\Scripts\python scripts/evaluate_dataset.py
     ```
3. **Before/After Comparison Criteria:**
   * Compare **Detection Dropout Rate** (NaN frames), **Tier 1 (`heel_toe`) vs. Tier 2 fallback distribution**, **Macro-Averaged Phase F1-Score**, **Duration MAE**, and **Cadence MAE** before and after enabling the filter.
   * Confirm zero regression on standard fitted-clothing trials in the cohort.

