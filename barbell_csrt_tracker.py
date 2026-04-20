"""
Barbell CSRT Tracker
====================
Uses YOLO pose (wrist positions) for initial barbell detection,
then OpenCV CSRT for fast frame-to-frame tracking (~1-2ms/frame).

Usage:
    python barbell_csrt_tracker.py --video path/to/video.mp4 \
                                   --pose-model models/yolo11s-pose.onnx \
                                   --output-dir output/barbell_test

Outputs:
    - Annotated video with barbell box + center
    - CSV with per-frame barbell position + velocity
"""
from __future__ import annotations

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
# Auto-detect CUDA if above paths fail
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

import csv
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort


# ─────────────────────────────────────────────────
#  YOLO Pose (Minimal — just for wrist detection)
# ─────────────────────────────────────────────────

class YoloPoseONNX:
    """Lightweight YOLO pose wrapper — extracts keypoints from a frame."""

    JOINT_NAMES = [
        "Nose", "LEye", "REye", "LEar", "REar",
        "LShoulder", "RShoulder", "LElbow", "RElbow",
        "LWrist", "RWrist", "LHip", "RHip",
        "LKnee", "RKnee", "LAnkle", "RAnkle",
    ]
    JOINT_IDX = {n: i for i, n in enumerate(JOINT_NAMES)}

    def __init__(self, model_path: str, conf: float = 0.25, input_size: int = 640):
        available = ort.get_available_providers()
        providers = []
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.conf = conf
        self.input_size = input_size

    def infer(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Returns keypoints [17, 3] (x, y, conf) or None if no person found."""
        h, w = frame_bgr.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))

        resized = cv2.resize(frame_bgr, (nw, nh))
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        pad_y, pad_x = (self.input_size - nh) // 2, (self.input_size - nw) // 2
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        inp = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        out = self.session.run(self.output_names, {self.input_name: inp})[0]
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T

        scores = out[:, 4]
        mask = scores >= self.conf
        if not np.any(mask):
            return None

        # Pick the largest person (by bbox area)
        boxes = out[mask, :4]
        areas = boxes[:, 2] * boxes[:, 3]
        best = np.argmax(areas)

        kpts = out[mask][best, 5:5 + 17 * 3].reshape(17, 3).astype(np.float32)
        kpts[:, 0] = (kpts[:, 0] - pad_x) / scale
        kpts[:, 1] = (kpts[:, 1] - pad_y) / scale
        return kpts


# ─────────────────────────────────────────────────
#  Barbell Estimator (from wrist keypoints)
# ─────────────────────────────────────────────────

@dataclass
class BarEstimate:
    center: Tuple[float, float]  # (cx, cy)
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    source: str  # "yolo_wrists", "csrt_tracker", "template"


def estimate_bar_from_keypoints(
    kpts: np.ndarray,
    frame_shape: Tuple[int, int],
    bar_height_px: int = 40,
    extend_ratio: float = 1.4,
) -> Optional[BarEstimate]:
    """Estimate barbell bounding box from wrist keypoints."""
    lw_idx = YoloPoseONNX.JOINT_IDX["LWrist"]
    rw_idx = YoloPoseONNX.JOINT_IDX["RWrist"]

    lw = kpts[lw_idx]
    rw = kpts[rw_idx]

    # Need at least one wrist with decent confidence
    if lw[2] < 0.3 and rw[2] < 0.3:
        return None

    # Use the better wrist, or average both
    if lw[2] >= 0.3 and rw[2] >= 0.3:
        cx = (lw[0] + rw[0]) / 2.0
        cy = (lw[1] + rw[1]) / 2.0
        wrist_dist = abs(rw[0] - lw[0])
        conf = (lw[2] + rw[2]) / 2.0
    elif lw[2] >= 0.3:
        cx, cy = float(lw[0]), float(lw[1])
        wrist_dist = 100  # fallback width
        conf = float(lw[2])
    else:
        cx, cy = float(rw[0]), float(rw[1])
        wrist_dist = 100
        conf = float(rw[2])

    # Bar extends beyond wrists
    bar_width = max(int(wrist_dist * extend_ratio), 80)
    h_img, w_img = frame_shape[:2]

    x = int(max(0, cx - bar_width // 2))
    y = int(max(0, cy - bar_height_px // 2))
    bw = int(min(bar_width, w_img - x))
    bh = int(min(bar_height_px, h_img - y))

    if bw < 20 or bh < 10:
        return None

    return BarEstimate(
        center=(cx, cy),
        bbox=(x, y, bw, bh),
        confidence=conf,
        source="yolo_wrists",
    )


# ─────────────────────────────────────────────────
#  CSRT Barbell Tracker
# ─────────────────────────────────────────────────

class BarbellCSRTTracker:
    """
    Fast barbell tracker:
    - YOLO pose detects wrists → estimates barbell ROI
    - CSRT tracks the barbell frame-to-frame (~1-2ms)
    - Periodic re-detection every N frames to prevent drift
    """

    def __init__(
        self,
        pose_model: YoloPoseONNX,
        redetect_every: int = 30,
        drift_threshold: float = 60.0,
        bar_height_px: int = 40,
    ):
        self.pose_model = pose_model
        self.redetect_every = redetect_every
        self.drift_threshold = drift_threshold
        self.bar_height_px = bar_height_px

        self.tracker: Optional[cv2.legacy.TrackerCSRT] = None
        self.last_estimate: Optional[BarEstimate] = None
        self.frame_count = 0
        self.initialized = False

        # Exposed for callers — updated every YOLO run
        self.last_kpts: Optional[np.ndarray] = None          # [17, 3]
        self.last_person_bbox: Optional[List[float]] = None  # [x1, y1, x2, y2]

        # Stats
        self.yolo_time_ms = 0.0
        self.csrt_time_ms = 0.0

    def _create_tracker(self) -> cv2.legacy.TrackerCSRT:
        """Create a new CSRT tracker instance."""
        return cv2.legacy.TrackerCSRT_create()

    def _init_tracker(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        """Initialize/re-initialize CSRT on a new bounding box."""
        self.tracker = self._create_tracker()
        ok = self.tracker.init(frame, bbox)
        self.initialized = ok
        return ok

    def track_frame(self, frame: np.ndarray) -> Optional[BarEstimate]:
        """
        Process one frame. Returns barbell estimate or None.

        Logic:
        1. First frame / every N frames → run YOLO to get wrists → estimate bar
        2. Other frames → use CSRT tracker (fast path)
        3. If CSRT drifts too far from YOLO wrists → re-init
        """
        h, w = frame.shape[:2]
        need_yolo = (
            not self.initialized
            or self.frame_count % self.redetect_every == 0
        )

        yolo_estimate = None

        if need_yolo:
            t0 = time.perf_counter()
            kpts = self.pose_model.infer(frame)
            self.yolo_time_ms = (time.perf_counter() - t0) * 1000

            if kpts is not None:
                self.last_kpts = kpts
                # Compute person bbox from visible keypoints (conf > 0.3)
                visible = kpts[kpts[:, 2] > 0.3]
                if len(visible) >= 2:
                    x1 = float(np.min(visible[:, 0]))
                    y1 = float(np.min(visible[:, 1]))
                    x2 = float(np.max(visible[:, 0]))
                    y2 = float(np.max(visible[:, 1]))
                    self.last_person_bbox = [x1, y1, x2, y2]
                yolo_estimate = estimate_bar_from_keypoints(
                    kpts, frame.shape, bar_height_px=self.bar_height_px
                )

        # ── YOLO succeeded → init or re-init CSRT ──
        if yolo_estimate is not None:
            if not self.initialized:
                # First detection — initialize tracker
                self._init_tracker(frame, yolo_estimate.bbox)
                self.last_estimate = yolo_estimate
                self.frame_count += 1
                return yolo_estimate

            # Check drift between CSRT and YOLO
            if self.last_estimate is not None:
                dx = abs(yolo_estimate.center[0] - self.last_estimate.center[0])
                dy = abs(yolo_estimate.center[1] - self.last_estimate.center[1])
                drift = (dx ** 2 + dy ** 2) ** 0.5

                if drift > self.drift_threshold:
                    # CSRT has drifted — re-init from YOLO
                    self._init_tracker(frame, yolo_estimate.bbox)
                    self.last_estimate = yolo_estimate
                    self.frame_count += 1
                    return yolo_estimate

            # Even if no drift, re-init every redetect_every frames for freshness
            self._init_tracker(frame, yolo_estimate.bbox)
            self.last_estimate = yolo_estimate
            self.frame_count += 1
            return yolo_estimate

        # ── Fast path: CSRT tracking ──
        if self.initialized and self.tracker is not None:
            t0 = time.perf_counter()
            ok, bbox = self.tracker.update(frame)
            self.csrt_time_ms = (time.perf_counter() - t0) * 1000

            if ok:
                x, y, bw, bh = (int(v) for v in bbox)
                cx = x + bw / 2.0
                cy = y + bh / 2.0
                est = BarEstimate(
                    center=(cx, cy),
                    bbox=(x, y, bw, bh),
                    confidence=0.8,
                    source="csrt_tracker",
                )
                self.last_estimate = est
                self.frame_count += 1
                return est

        # ── All failed → return last known position ──
        self.frame_count += 1
        if self.last_estimate is not None:
            return BarEstimate(
                center=self.last_estimate.center,
                bbox=self.last_estimate.bbox,
                confidence=0.3,
                source="fallback",
            )
        return None


# ─────────────────────────────────────────────────
#  Main — Run on a video
# ─────────────────────────────────────────────────

def draw_barbell(frame: np.ndarray, est: BarEstimate) -> np.ndarray:
    """Draw barbell detection on frame."""
    x, y, bw, bh = est.bbox
    cx, cy = int(est.center[0]), int(est.center[1])

    # Color based on source
    colors = {
        "yolo_wrists": (0, 255, 0),    # Green = YOLO detection
        "csrt_tracker": (255, 200, 0),  # Cyan = CSRT tracking
        "fallback": (0, 0, 255),        # Red = fallback
    }
    color = colors.get(est.source, (255, 255, 255))

    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

    # Draw center crosshair
    cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)

    # Label
    label = f"BAR [{est.source}] conf={est.confidence:.2f}"
    cv2.putText(frame, label, (x, max(0, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return frame


def run_barbell_tracking(
    video_path: str,
    pose_model_path: str,
    output_dir: str,
    user_height_cm: float = 185.0,
    redetect_every: int = 30,
    show_preview: bool = True,
):
    """Run barbell tracking on a video and output results."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Init models
    print(f"Loading YOLO pose model: {pose_model_path}")
    pose_model = YoloPoseONNX(pose_model_path)

    tracker = BarbellCSRTTracker(
        pose_model=pose_model,
        redetect_every=redetect_every,
    )

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = Path(video_path).stem

    print(f"Video: {video_name} | {w}x{h} @ {fps:.1f}fps | {total_frames} frames")
    print(f"Re-detect every {redetect_every} frames")

    # Output video
    out_video_path = out_dir / f"{video_name}_barbell_tracked.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))

    # CSV results
    csv_path = out_dir / f"{video_name}_barbell_positions.csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "timestamp", "center_x", "center_y",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "confidence", "source", "velocity_px_per_sec",
    ])

    # Tracking loop
    frame_idx = 0
    prev_cy = None
    prev_ts = None
    total_yolo_ms = 0.0
    total_csrt_ms = 0.0
    yolo_count = 0
    csrt_count = 0

    print("\nTracking...")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        ts = frame_idx / fps
        est = tracker.track_frame(frame)

        # Compute velocity
        velocity = 0.0
        if est is not None and prev_cy is not None and prev_ts is not None:
            dt = ts - prev_ts
            if dt > 0:
                velocity = abs(est.center[1] - prev_cy) / dt  # px/sec

        if est is not None:
            prev_cy = est.center[1]
            prev_ts = ts

            # Write CSV row
            csv_writer.writerow([
                frame_idx, f"{ts:.4f}",
                f"{est.center[0]:.1f}", f"{est.center[1]:.1f}",
                est.bbox[0], est.bbox[1], est.bbox[2], est.bbox[3],
                f"{est.confidence:.3f}", est.source,
                f"{velocity:.1f}",
            ])

            # Draw on frame
            frame = draw_barbell(frame, est)

            # Collect timing stats
            if est.source == "yolo_wrists":
                total_yolo_ms += tracker.yolo_time_ms
                yolo_count += 1
            else:
                total_csrt_ms += tracker.csrt_time_ms
                csrt_count += 1

        # Progress overlay
        cv2.putText(frame, f"Frame {frame_idx}/{total_frames}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if est:
            cv2.putText(frame, f"Vel: {velocity:.0f} px/s", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)

        writer.write(frame)

        # Preview window
        if show_preview:
            preview = cv2.resize(frame, (w // 2, h // 2))
            cv2.imshow("Barbell Tracker", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("User stopped preview.")
                break

        # Progress
        if frame_idx % 100 == 0 and frame_idx > 0:
            print(f"  [{frame_idx}/{total_frames}] "
                  f"YOLO avg: {total_yolo_ms / max(1, yolo_count):.1f}ms | "
                  f"CSRT avg: {total_csrt_ms / max(1, csrt_count):.1f}ms")

        frame_idx += 1

    # Cleanup
    cap.release()
    writer.release()
    csv_file.close()
    if show_preview:
        cv2.destroyAllWindows()

    # Print summary
    avg_yolo = total_yolo_ms / max(1, yolo_count)
    avg_csrt = total_csrt_ms / max(1, csrt_count)
    print(f"\n{'='*60}")
    print(f"DONE — {frame_idx} frames processed")
    print(f"  YOLO detections: {yolo_count} frames (avg {avg_yolo:.1f}ms each)")
    print(f"  CSRT  tracking:  {csrt_count} frames (avg {avg_csrt:.1f}ms each)")
    print(f"  Effective FPS:   ~{1000 / (avg_csrt + 0.01):.0f} fps (CSRT frames)")
    print(f"\nOutputs:")
    print(f"  Video: {out_video_path}")
    print(f"  CSV:   {csv_path}")
    print(f"{'='*60}")


def parse_args():
    ap = argparse.ArgumentParser(description="Fast Barbell Tracker (YOLO + CSRT)")
    ap.add_argument("--video", required=True, help="Path to input video")
    ap.add_argument("--pose-model", required=True, help="Path to YOLO pose ONNX model")
    ap.add_argument("--output-dir", default="output/barbell_tracking", help="Output directory")
    ap.add_argument("--redetect-every", type=int, default=30,
                    help="Run YOLO re-detection every N frames (default: 30)")
    ap.add_argument("--user-height", type=float, default=185.0,
                    help="User height in cm for velocity scaling")
    ap.add_argument("--no-preview", action="store_true",
                    help="Disable live preview window")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_barbell_tracking(
        video_path=args.video,
        pose_model_path=args.pose_model,
        output_dir=args.output_dir,
        user_height_cm=args.user_height,
        redetect_every=args.redetect_every,
        show_preview=not args.no_preview,
    )
