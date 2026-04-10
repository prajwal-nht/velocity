"""
batch_validation.py — Frame-level accuracy validation only.

Usage:
    python batch_validation.py --path /path/to/videos --exercise squat

    Override individual model/config files directly:
    python batch_validation.py --path /path/to/videos --exercise squat \
        --yolo /custom/yolo.onnx \
        --model /custom/best_rep_model.onnx \
        --config /custom/cfg.yaml

    If you don't want to save the predicted values:
    python batch_validation.py --path /path/to/videos --exercise squat --no-save

Default folder layout expected:
    models/
        yolo/yolo11s-pose.onnx
        exercises/<exercise>/best_rep_model.onnx
        exercises/<exercise>/cfg.yaml

Each video in --path must have a matching .csv ground-truth file (same stem).
Ground-truth CSV format:  Frame,Tag
Predicted CSVs are saved to predictions/ by default.
"""

import argparse
import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Feature extraction  (from live_rep_infer.py)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    num_joints: int = 17
    window_size: int = 64
    selected_angle_triplets: Tuple[Tuple[int, int, int], ...] = (
        (11, 13, 15),
        (12, 14, 16),
        (5, 11, 13),
        (6, 12, 14),
        (7, 5, 11),
        (8, 6, 12),
    )


class PoseFeatureBuilder:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.prev_norm_xy = None
        self.prev_angles = None

    def _root_and_scale(self, xy: np.ndarray) -> np.ndarray:
        root = (xy[11] + xy[12]) / 2.0
        shoulder_mid = (xy[5] + xy[6]) / 2.0
        torso_scale = float(np.linalg.norm(shoulder_mid - root)) + 1e-6
        return ((xy - root) / torso_scale).astype(np.float32)

    @staticmethod
    def _angle(a, b, c) -> float:
        ba, bc = a - b, c - b
        denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
        return float(np.arccos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)))

    def _compute_angles(self, norm_xy: np.ndarray) -> np.ndarray:
        return np.array(
            [self._angle(norm_xy[i], norm_xy[j], norm_xy[k])
             for i, j, k in self.cfg.selected_angle_triplets],
            dtype=np.float32,
        )

    def build_frame_feature(self, pose_xyc: np.ndarray) -> np.ndarray:
        xy   = pose_xyc[:, :2].astype(np.float32)
        conf = pose_xyc[:, 2].astype(np.float32)
        norm_xy = self._root_and_scale(xy)

        delta_xy     = np.zeros_like(norm_xy) if self.prev_norm_xy is None else norm_xy - self.prev_norm_xy
        angles       = self._compute_angles(norm_xy)
        delta_angles = np.zeros_like(angles)   if self.prev_angles  is None else angles - self.prev_angles

        self.prev_norm_xy = norm_xy.copy()
        self.prev_angles  = angles.copy()

        return np.concatenate([
            norm_xy.reshape(-1), conf.reshape(-1),
            delta_xy.reshape(-1), angles.reshape(-1), delta_angles.reshape(-1),
        ]).astype(np.float32)

    def reset(self):
        self.prev_norm_xy = None
        self.prev_angles  = None


# ──────────────────────────────────────────────────────────────────────────────
# YOLO pose detector
# ──────────────────────────────────────────────────────────────────────────────

class YoloPoseONNX:
    def __init__(self, model_path: str, conf: float = 0.25, iou: float = 0.45, input_size: int = 640, use_gpu: bool = True):
        self.conf, self.iou, self.input_size = conf, iou, input_size
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.session    = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.out_names  = [o.name for o in self.session.get_outputs()]

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        scale = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(img, (nw, nh))
        canvas  = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top, left = (self.input_size - nh) // 2, (self.input_size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, scale, (left, top)

    @staticmethod
    def _xywh2xyxy(x):
        y = np.zeros_like(x)
        y[..., 0] = x[..., 0] - x[..., 2] / 2
        y[..., 1] = x[..., 1] - x[..., 3] / 2
        y[..., 2] = x[..., 0] + x[..., 2] / 2
        y[..., 3] = x[..., 1] + x[..., 3] / 2
        return y

    def _nms(self, boxes, scores, thr):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        order, keep = scores.argsort()[::-1], []
        while order.size:
            i = order[0]; keep.append(int(i))
            inter = (np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]])).clip(0) * \
                    (np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]])).clip(0)
            iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            order = order[np.where(iou <= thr)[0] + 1]
        return keep

    def infer(self, frame_bgr: np.ndarray):
        oh, ow = frame_bgr.shape[:2]
        inp, scale, (px, py) = self._letterbox(frame_bgr)
        inp_t = np.transpose(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None]
        out = self.session.run(self.out_names, {self.input_name: inp_t})[0]

        if out.ndim == 3 and out.shape[0] == 1:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T
        if out.shape[1] < 56:
            return None

        scores = out[:, 4].astype(np.float32)
        mask   = scores >= self.conf
        if not mask.any():
            return None

        boxes = self._xywh2xyxy(out[mask, :4].astype(np.float32))
        kpts  = out[mask, 5:56].reshape(-1, 17, 3).astype(np.float32)
        keep  = self._nms(boxes, scores[mask], self.iou)
        if not keep:
            return None

        boxes = boxes[keep]; kpts = kpts[keep]; scores = scores[mask][keep]
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - px) / scale, 0, ow - 1)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - py) / scale, 0, oh - 1)
        kpts[..., 0] = np.clip((kpts[..., 0] - px) / scale, 0, ow - 1)
        kpts[..., 1] = np.clip((kpts[..., 1] - py) / scale, 0, oh - 1)

        best = int(np.argmax(
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ))
        return kpts[best]          # shape (17, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Rep / phase classifier (ONNX)
# ──────────────────────────────────────────────────────────────────────────────

class PhaseClassifier:
    def __init__(self, model_path: str, label_descriptions: Dict[int, str], use_gpu: bool = True):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self.session      = ort.InferenceSession(model_path, providers=providers)
        self.input_name   = self.session.get_inputs()[0].name
        self.output_name  = self.session.get_outputs()[0].name
        self.label_map    = label_descriptions          # int → human label

    def predict(self, window: np.ndarray) -> str:
        """window: (T, F) float32 → label string"""
        x      = window[None].astype(np.float32)        # (1, T, F)
        logits = self.session.run([self.output_name], {self.input_name: x})[0]
        if logits.ndim != 3:
            raise RuntimeError(f"Expected [B,T,C] got {logits.shape}")
        idx = int(np.argmax(logits[0, -1]))
        raw = self.label_map.get(idx, str(idx))
        return _normalize_label(raw)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_label(label: str) -> str:
    return str(label).strip().lower().replace(" ", "_").replace("-", "_")


def _load_exercise_cfg(models_root: Path, exercise: str) -> Dict:
    cfg_path = models_root / "exercises" / exercise / "cfg.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cfg.yaml not found at {cfg_path}")
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _parse_gt_csv(csv_path: str) -> Dict[int, str]:
    gt: Dict[int, str] = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                gt[int(row["Frame"])] = row["Tag"].strip()
            except (ValueError, KeyError):
                pass
    return gt


def _discover_pairs(folder: Path) -> List[Tuple[Path, Path]]:
    exts   = {".mp4", ".mov", ".avi", ".mkv"}
    pairs  = []
    for vid in sorted(folder.iterdir()):
        if vid.suffix.lower() not in exts:
            continue
        gt = vid.with_suffix(".csv")
        if gt.exists():
            pairs.append((vid, gt))
        else:
            print(f"  [warn] no CSV for {vid.name}")
    return pairs


def _compute_frame_accuracy(predicted: Dict[int, str], gt: Dict[int, str]) -> Dict:
    gt_frames   = sorted(gt)
    pred_frames = sorted(predicted)
    if not gt_frames or not pred_frames:
        return {}

    offset = 1 if (gt_frames[0] == 0 and pred_frames[0] == 1) else 0

    total = correct = 0
    class_total: Dict[str, int]   = {}
    class_correct: Dict[str, int] = {}
    mismatches: list = []

    for gf, gt_raw in gt.items():
        pred_raw = predicted.get(gf + offset)
        if pred_raw is None:
            continue
        gt_n   = _normalize_label(gt_raw)
        pred_n = _normalize_label(pred_raw)
        total += 1
        class_total[gt_raw]   = class_total.get(gt_raw, 0) + 1
        if gt_n == pred_n:
            correct += 1
            class_correct[gt_raw] = class_correct.get(gt_raw, 0) + 1
        else:
            mismatches.append({"frame": gf, "gt": gt_raw, "pred": pred_raw})

    overall = (correct / total * 100) if total else 0.0
    per_class = {
        lbl: {"correct": class_correct.get(lbl, 0), "total": class_total[lbl],
              "accuracy": (class_correct.get(lbl, 0) / class_total[lbl] * 100)}
        for lbl in class_total
    }
    return {"total_frames": total, "correct_frames": correct,
            "overall_accuracy": overall, "per_class_metrics": per_class,
            "mismatches": mismatches}


# ──────────────────────────────────────────────────────────────────────────────
# Per-video pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_video(
    video_path: Path,
    gt_csv_path: Path,
    yolo: YoloPoseONNX,
    classifier: PhaseClassifier,
    cfg: ModelConfig,
    window_size: int,
    pred_csv_dir: Optional[Path],
) -> Dict:
    """Run one video and return frame-level accuracy metrics."""

    feature_builder = PoseFeatureBuilder(cfg)
    window: deque    = deque(maxlen=window_size)
    last_pose        = None

    gt = _parse_gt_csv(str(gt_csv_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    predictions: List[Tuple[int, str]] = []   # (frame_num, label)
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        pose_xyc = yolo.infer(frame)
        if pose_xyc is not None:
            last_pose = pose_xyc
        else:
            if last_pose is None:
                pose_xyc = np.zeros((cfg.num_joints, 3), dtype=np.float32)
            else:
                pose_xyc = last_pose.copy()
                pose_xyc[:, 2] = 0.0

        feat = feature_builder.build_frame_feature(pose_xyc)
        window.append(feat)

        if len(window) == window_size:
            label = classifier.predict(np.asarray(window, dtype=np.float32))
        else:
            label = "unlabelled"

        predictions.append((frame_idx, label))

    cap.release()

    # Optionally save predicted frames CSV
    if pred_csv_dir is not None:
        pred_csv_dir.mkdir(parents=True, exist_ok=True)
        out_csv = pred_csv_dir / f"{video_path.stem}_predictions.csv"
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Frame", "Tag"])
            w.writerows(predictions)

    predicted_map = {fn: lbl for fn, lbl in predictions}
    metrics = _compute_frame_accuracy(predicted_map, gt)
    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# Main batch loop
# ──────────────────────────────────────────────────────────────────────────────

def run_batch(
    folder: str,
    exercise: str,
    models_root: str = "models",
    save_predictions: bool = True,
    yolo_override: Optional[str] = None,
    model_override: Optional[str] = None,
    config_override: Optional[str] = None,
):
    folder_path = Path(folder)
    models_path = Path(models_root)

    # ── resolve paths (CLI overrides take precedence over folder defaults) ──
    yolo_path  = Path(yolo_override)  if yolo_override  else models_path / "yolo" / "yolo11s-pose.onnx"
    exer_path  = Path(model_override) if model_override else models_path / "exercises" / exercise / "best_rep_model.onnx"

    # ── load configs ──────────────────────────────────────────────────
    if config_override:
        cfg_path = Path(config_override)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found at {cfg_path}")
        with open(cfg_path) as f:
            cfg_data = yaml.safe_load(f)
    else:
        cfg_data = _load_exercise_cfg(models_path, exercise)

    post_cfg    = cfg_data.get("postprocessor", {})
    label_desc  = {int(k): v for k, v in post_cfg.get("label_descriptions", {}).items()}
    window_size = cfg_data.get("memory_window_size", cfg_data.get("window_size", 64))
    use_gpu     = cfg_data.get("use_gpu", False)
    model_cfg   = ModelConfig(window_size=window_size)

    print(f"\n{'='*80}")
    print(f"BATCH FRAME-LEVEL VALIDATION")
    print(f"{'='*80}")
    print(f"Folder:   {folder_path}")
    print(f"Exercise: {exercise}")
    print(f"YOLO:     {yolo_path}")
    print(f"Model:    {exer_path}")
    print(f"Config:   {Path(config_override) if config_override else models_path / 'exercises' / exercise / 'cfg.yaml'}")
    print(f"GPU:      {'enabled' if use_gpu else 'disabled'}")
    print(f"{'='*80}\n")

    # ── initialise models ─────────────────────────────────────────────
    yolo       = YoloPoseONNX(str(yolo_path), use_gpu=use_gpu)
    classifier = PhaseClassifier(str(exer_path), label_desc, use_gpu=use_gpu)

    pred_csv_dir = Path("predictions") if save_predictions else None

    pairs = _discover_pairs(folder_path)
    if not pairs:
        print("No video+CSV pairs found. Exiting.")
        return

    total_videos = len(pairs)
    print(f"Found {total_videos} video+CSV pair(s)\n")

    # ── per-video results ─────────────────────────────────────────────
    video_results: List[Tuple[str, Dict]] = []
    failed: List[Tuple[str, str]] = []

    for i, (vid, gt_csv) in enumerate(pairs, 1):
        print(f"[{i}/{total_videos}] {vid.name}", end=" ... ", flush=True)
        try:
            metrics = run_video(vid, gt_csv, yolo, classifier, model_cfg, window_size, pred_csv_dir)
            acc = metrics.get("overall_accuracy", 0.0)
            print(f"{acc:.1f}%")
            video_results.append((vid.name, metrics))
        except Exception as exc:
            print(f"ERROR: {exc}")
            failed.append((vid.name, str(exc)))

    # ── aggregate ─────────────────────────────────────────────────────
    successful = [(n, m) for n, m in video_results if m]
    processed  = len(successful)

    total_frames   = sum(m["total_frames"]   for _, m in successful)
    correct_frames = sum(m["correct_frames"] for _, m in successful)

    agg_class_total:   Dict[str, int] = {}
    agg_class_correct: Dict[str, int] = {}
    for _, m in successful:
        for lbl, stats in m.get("per_class_metrics", {}).items():
            agg_class_total[lbl]   = agg_class_total.get(lbl, 0)   + stats["total"]
            agg_class_correct[lbl] = agg_class_correct.get(lbl, 0) + stats["correct"]

    # ── print summary ─────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"Total Videos Processed:  {processed}/{total_videos}")

    if total_frames > 0:
        overall_acc = correct_frames / total_frames * 100
        print(f"\nFRAME-LEVEL ACCURACY:")
        print(f"  Overall Accuracy:      {correct_frames}/{total_frames} = {overall_acc:.2f}%")

        print(f"\n{'PER-CLASS FRAME ACCURACY:'}")
        print(f"{'Label':<20} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
        print("-" * 50)
        for lbl in sorted(agg_class_total):
            t = agg_class_total[lbl]
            c = agg_class_correct.get(lbl, 0)
            print(f"{lbl:<20} {c:>8} {t:>8} {c/t*100:>9.1f}%")
    else:
        print("No frames were processed.")

    print(f"\n{'='*80}")
    print(f"{'Video':<50} {'Frame Acc':>10}")
    print("-" * 64)
    for name, m in video_results:
        acc = m.get("overall_accuracy", 0.0)
        print(f"{name[:48]:<50} {acc:>9.1f}%")

    if failed:
        print(f"\n{'='*80}")
        print("FAILED VIDEOS:")
        for name, err in failed:
            print(f"  {name}: {err}")

    print(f"{'='*80}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frame-level batch validation")
    parser.add_argument("--path",     required=True,  help="Folder with videos + GT CSVs")
    parser.add_argument("--exercise", required=False,  help="Exercise name (e.g. squat)")
    parser.add_argument("--models",   default="models", help="Path to models root folder")
    parser.add_argument("--no-save",  action="store_true", help="Skip saving prediction CSVs")
    # Optional overrides — bypass the default folder structure entirely
    parser.add_argument("--yolo",     default=None, help="Override path to YOLO ONNX model")
    parser.add_argument("--model",    default=None, help="Override path to rep classifier ONNX model")
    parser.add_argument("--config",   default=None, help="Override path to exercise cfg.yaml")
    args = parser.parse_args()

    run_batch(
        folder=args.path,
        exercise=args.exercise,
        models_root=args.models,
        save_predictions=not args.no_save,
        yolo_override=args.yolo,
        model_override=args.model,
        config_override=args.config,
    )