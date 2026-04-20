"""
Barbell CSRT Validation — Velocity + Rep Metrics
=================================================
Uses the fast CSRT barbell tracker (wrist-based init + CSRT tracking)
and feeds bar positions into the PostprocessorLegacy to compute:
  - Velocity (concentric / eccentric)
  - ROM (range of motion in cm/inches)
  - Rep boundaries and timing

Usage:
    $env:PYTHONPATH = "D:\motivision\SmartPoseEdge_Motivision"
    .\venv\Scripts\python.exe barbell_csrt_validation.py
"""
import os
import sys

# --- MASTER GPU DLL FIX (Production Logic) ---
DLL_PATHS = [
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\12.9\x64",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
]
if not any(os.path.isdir(p) for p in DLL_PATHS):
    base = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if os.path.isdir(base):
        for ver in os.listdir(base):
            DLL_PATHS.append(os.path.join(base, ver, "bin"))

for path in DLL_PATHS:
    if os.path.isdir(path):
        try:
            os.add_dll_directory(path)
            os.environ['PATH'] = path + os.pathsep + os.environ['PATH']
        except: pass

import onnxruntime as ort
ort_capi_path = os.path.join(os.path.dirname(ort.__file__), "capi")
if os.path.isdir(ort_capi_path):
    try: os.add_dll_directory(ort_capi_path)
    except: pass
# ---------------------------------------------

import cv2
import yaml
import logging
import numpy as np
import pandas as pd

project_root = r"D:\motivision\SmartPoseEdge_Motivision"
sys.path.append(project_root)

# Import CSRT tracker components (from our new tracker file)
from barbell_csrt_tracker import YoloPoseONNX, BarbellCSRTTracker
from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("BarbellCSRTValidation")


def run_csrt_barbell_validation(
    video_path: str,
    csv_path: str,
    exercise: str = "squat",
    user_height_cm: float = 185.0,
    redetect_every: int = 30,
):
    logger.info(f"=== Barbell CSRT Validation: {os.path.basename(video_path)} ===")

    # ── 1. Load exercise config and postprocessor ──
    cfg_path = os.path.join(project_root, f"pose_analysis/exercises/{exercise}/cfg.yaml")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    postprocessor = PostprocessorLegacy(
        full_cfg=cfg,
        movement=exercise,
        user_height=int(user_height_cm),
    )
    logger.info(f"Postprocessor loaded for '{exercise}' | user_height={user_height_cm}cm")
    logger.info(f"Pose sequence: {postprocessor.pose_sequence}")
    logger.info(f"Label descriptions: {postprocessor.label_descriptions}")

    # ── 2. Load ground-truth labels from CSV ──
    gt_df = pd.read_csv(csv_path)
    logger.info(f"GT CSV loaded: {len(gt_df)} rows | columns: {list(gt_df.columns)}")

    # Build tag map from label_descriptions (reverse lookup)
    tag_map = {v.lower().replace(" ", "_"): k for k, v in postprocessor.label_descriptions.items()}
    # Also add common aliases
    tag_map.update({
        "unlabelled": 0, "unlabeled": 0,
        "rest_up": tag_map.get("rest_up", 1),
        "going_up": tag_map.get("going_up", 2),
        "rest_down": tag_map.get("rest_down", 3),
        "going_down": tag_map.get("going_down", 4),
    })
    logger.info(f"Tag map: {tag_map}")

    # Detect tag column name
    tag_col = next((c for c in gt_df.columns if c.lower() in ("tag", "label", "phase")), gt_df.columns[-1])
    gt_labels = gt_df[tag_col].str.lower().str.strip().map(tag_map).fillna(0).astype(int).values
    logger.info(f"Using tag column: '{tag_col}' | unique tags: {gt_df[tag_col].unique()}")

    # ── 3. Set up CSRT tracker ──
    pose_model_path = os.path.join(project_root, "checkpoints/yolo11s-pose.onnx")
    logger.info(f"Loading YOLO pose model: {pose_model_path}")
    pose_model = YoloPoseONNX(pose_model_path)

    tracker = BarbellCSRTTracker(
        pose_model=pose_model,
        redetect_every=redetect_every,
    )

    # ── 4. Process video ──
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Video: {total_frames} frames @ {fps:.1f}fps")

    frame_idx = 0
    bar_positions = []    # cy per frame (bar center Y in pixels)
    bar_bboxes = []       # barbell [x1,y1,x2,y2] — NOT used for scaling
    person_bboxes = []    # person [x1,y1,x2,y2] — used for height scaling
    kpts_per_frame = []   # YOLO keypoints [17,3] per frame

    logger.info("Running tracking pass...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        est = tracker.track_frame(frame)

        if est is not None:
            cy = float(est.center[1])
            x, y, bw, bh = est.bbox
            bbox_xyxy = [x, y, x + bw, y + bh]
        else:
            cy = bar_positions[-1] if bar_positions else float(h // 2)
            bbox_xyxy = bar_bboxes[-1] if bar_bboxes else [0, 0, w, h]

        bar_positions.append(cy)
        bar_bboxes.append(bbox_xyxy)

        # Store person bbox and keypoints from last YOLO run
        person_bboxes.append(
            list(tracker.last_person_bbox) if tracker.last_person_bbox is not None
            else bbox_xyxy  # fallback to bar bbox if no person detected yet
        )
        kpts_per_frame.append(
            tracker.last_kpts.copy() if tracker.last_kpts is not None else None
        )

        if frame_idx % 200 == 0:
            logger.info(f"  Tracked {frame_idx}/{total_frames} frames...")

        frame_idx += 1

    cap.release()
    logger.info(f"Tracking done. {frame_idx} frames tracked.")

    # ── 5. Feed into postprocessor ──
    logger.info("Feeding into postprocessor...")

    n = min(frame_idx, len(gt_labels))
    for i in range(n):
        tag = int(gt_labels[i])
        ts = i / float(fps)
        com = bar_positions[i]           # bar center Y (pixels) — this IS our tracking signal
        person_bbox = person_bboxes[i]   # person bbox for correct height scaling

        postprocessor.run(
            tag=tag,
            fid=i,
            com=com,
            ts=ts,
            bbox=person_bbox,            # person bbox for height scaling ✓
            landmarks=None,              # None so postprocessor uses com (bar Y) directly
                                         # instead of trying LShoulder (low confidence in squat)
            img_height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 640,
        )

    # ── 6. Print rep results ──
    logger.info(f"\n{'='*60}")
    logger.info(f"BARBELL CSRT VALIDATION RESULTS — {os.path.basename(video_path)}")
    logger.info(f"{'='*60}")

    if not postprocessor.reps:
        logger.warning("No reps detected! Check tag mapping or phase sequence.")
        logger.warning(f"Pose sequence expected: {postprocessor.pose_sequence}")
        logger.warning(f"Unique GT tags in video: {np.unique(gt_labels)}")
    else:
        logger.info(f"Total reps detected: {len(postprocessor.reps)}")
        logger.info(f"{'Rep':<6}{'Boundaries':<20}{'V_Phase1 (m/s)':<18}{'V_Phase2 (m/s)':<18}{'Frames'}")
        logger.info("-" * 70)
        for i, rep in enumerate(postprocessor.reps, 1):
            v = rep.velocities
            v1 = v.get("Phase 1", 0.0)
            v2 = v.get("Phase 2", 0.0)
            bounds = rep.boundaries
            frames_info = {k: v for k, v in rep.n_frames.items() if v > 0}
            logger.info(f"Rep {i:<4}{str(bounds):<20}{v1:<18.3f}{v2:<18.3f}{frames_info}")

        # Summary
        avg_v1 = np.mean([r.velocities.get("Phase 1", 0) for r in postprocessor.reps])
        avg_v2 = np.mean([r.velocities.get("Phase 2", 0) for r in postprocessor.reps])
        logger.info(f"\nAverage Phase 1 (descent): {avg_v1:.3f} m/s")
        logger.info(f"Average Phase 2 (ascent):  {avg_v2:.3f} m/s")
        logger.info(f"\nExpected VBT range:")
        logger.info(f"  Squat/Deadlift: 0.3 - 0.7 m/s (heavy) | 0.7 - 1.2 m/s (moderate)")
        logger.info(f"  Overhead Press: 0.4 - 0.9 m/s")

    logger.info(f"{'='*60}\n")
    return postprocessor.reps


if __name__ == "__main__":
    video = r"D:\motivision\elpfs2.mp4"
    csv   = r"D:\motivision\Elp_Front_Squat_Set_2_2026_03_11_17_46_45_stream2 (1).csv"

    reps = run_csrt_barbell_validation(
        video_path=video,
        csv_path=csv,
        exercise="squat",
        user_height_cm=185.0,
        redetect_every=30,
    )
