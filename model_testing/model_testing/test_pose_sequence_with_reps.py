from __future__ import annotations

import os
import sys

# --- MASTER GPU DLL FIX (Production Logic) ---
DLL_PATHS = [
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\12.9\x64",
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\13.2\x64",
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

import csv
import json
import math
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


PHASES = ["unlabelled", "going_down", "rest_down", "going_up", "rest_up"]
PHASE_TO_ID = {name: i for i, name in enumerate(PHASES)}
ID_TO_PHASE = {i: name for i, name in enumerate(PHASES)}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg"}


@dataclass
class ModelConfig:
    num_joints: int = 17
    window_size: int = 16
    embed_dim: int = 64
    num_heads: int = 4
    num_layers: int = 3
    ffn_dim: int = 128
    num_classes: int = len(PHASES)
    dropout: float = 0.1
    selected_angle_triplets: Tuple[Tuple[int, int, int], ...] = (
        (11, 13, 15),
        (12, 14, 16),
        (5, 11, 13),
        (6, 12, 14),
        (7, 5, 11),
        (8, 6, 12),
    )


def make_ort_session(model_path: str, prefer_tensorrt: bool = True) -> ort.InferenceSession:
    available = ort.get_available_providers()
    providers: List[str] = []

    if prefer_tensorrt and "TensorrtExecutionProvider" in available:
        providers.append("TensorrtExecutionProvider")
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "CoreMLExecutionProvider" in available:
        providers.append("CoreMLExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")

    if not providers:
        raise RuntimeError(f"No ONNX Runtime providers available. Found: {available}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def pick_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class YoloPoseONNX:
    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        iou: float = 0.45,
        input_size: int = 640,
        prefer_tensorrt: bool = True,
    ):
        self.model_path = model_path
        self.conf = conf
        self.iou = iou
        self.input_size = input_size
        self.session = make_ort_session(model_path, prefer_tensorrt=prefer_tensorrt)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _letterbox(self, image: np.ndarray, new_shape: int = 640) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        h, w = image.shape[:2]
        scale = min(new_shape / h, new_shape / w)
        nh, nw = int(round(h * scale)), int(round(w * scale))

        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
        top = (new_shape - nh) // 2
        left = (new_shape - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, scale, (left, top)

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        img, scale, pad = self._letterbox(image_bgr, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None, ...]
        return img, scale, pad

    @staticmethod
    def _xywh_to_xyxy(x: np.ndarray) -> np.ndarray:
        y = np.zeros_like(x, dtype=np.float32)
        y[..., 0] = x[..., 0] - x[..., 2] / 2.0
        y[..., 1] = x[..., 1] - x[..., 3] / 2.0
        y[..., 2] = x[..., 0] + x[..., 2] / 2.0
        y[..., 3] = x[..., 1] + x[..., 3] / 2.0
        return y

    def _nms(self, boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
        if len(boxes_xyxy) == 0:
            return []

        x1 = boxes_xyxy[:, 0]
        y1 = boxes_xyxy[:, 1]
        x2 = boxes_xyxy[:, 2]
        y2 = boxes_xyxy[:, 3]

        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: List[int] = []

        while order.size > 0:
            i = order[0]
            keep.append(int(i))

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            union = areas[i] + areas[order[1:]] - inter + 1e-6
            iou = inter / union

            inds = np.where(iou <= iou_thr)[0]
            order = order[inds + 1]

        return keep

    def _postprocess(
        self,
        outputs: List[np.ndarray],
        orig_shape: Tuple[int, int],
        scale: float,
        pad: Tuple[int, int],
    ) -> Dict[str, object]:
        out = outputs[0]

        if out.ndim == 3 and out.shape[0] == 1:
            out = out[0]
            if out.shape[0] < out.shape[1]:
                out = out.T
        elif out.ndim != 2:
            raise RuntimeError(f"Unexpected YOLO pose output shape: {outputs[0].shape}")

        expected_min_cols = 4 + 1 + (17 * 3)
        if out.shape[1] < expected_min_cols:
            raise RuntimeError(
                f"Unexpected YOLO pose output columns: {out.shape[1]}. "
                f"Expected at least {expected_min_cols}. Adjust parser."
            )

        boxes_xywh = out[:, :4].astype(np.float32)
        scores = out[:, 4].astype(np.float32)
        keep_mask = scores >= self.conf
        if not np.any(keep_mask):
            return {"found": False}

        boxes_xywh = boxes_xywh[keep_mask]
        scores = scores[keep_mask]
        kpts = out[keep_mask, 5:5 + 17 * 3].reshape(-1, 17, 3).astype(np.float32)

        boxes_xyxy = self._xywh_to_xyxy(boxes_xywh)
        keep = self._nms(boxes_xyxy, scores, self.iou)
        if not keep:
            return {"found": False}

        boxes_xyxy = boxes_xyxy[keep]
        scores = scores[keep]
        kpts = kpts[keep]

        pad_x, pad_y = pad
        h0, w0 = orig_shape

        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_x) / scale
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_y) / scale
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, w0 - 1)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, h0 - 1)

        kpts[..., 0] = (kpts[..., 0] - pad_x) / scale
        kpts[..., 1] = (kpts[..., 1] - pad_y) / scale
        kpts[..., 0] = np.clip(kpts[..., 0], 0, w0 - 1)
        kpts[..., 1] = np.clip(kpts[..., 1], 0, h0 - 1)

        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        best_idx = int(np.argmax(areas))

        return {
            "found": True,
            "bbox_xyxy": boxes_xyxy[best_idx],
            "pose_xyc": kpts[best_idx],
            "score": float(scores[best_idx]),
        }

    def infer(self, frame_bgr: np.ndarray) -> Dict[str, object]:
        orig_shape = frame_bgr.shape[:2]
        inp, scale, pad = self._preprocess(frame_bgr)
        outputs = self.session.run(self.output_names, {self.input_name: inp})
        return self._postprocess(outputs, orig_shape, scale, pad)


class PoseFeatureBuilder:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.prev_norm_xy: Optional[np.ndarray] = None
        self.prev_angles: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_norm_xy = None
        self.prev_angles = None

    def _root_and_scale(self, xy: np.ndarray) -> np.ndarray:
        left_shoulder, right_shoulder = 5, 6
        left_hip, right_hip = 11, 12

        root = (xy[left_hip] + xy[right_hip]) / 2.0
        shoulder_mid = (xy[left_shoulder] + xy[right_shoulder]) / 2.0
        torso_scale = np.linalg.norm(shoulder_mid - root) + 1e-6
        return ((xy - root) / torso_scale).astype(np.float32)

    @staticmethod
    def _angle_from_triplet(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
        cosang = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return float(np.arccos(cosang))

    def _compute_angles(self, norm_xy: np.ndarray) -> np.ndarray:
        vals = []
        for i, j, k in self.cfg.selected_angle_triplets:
            vals.append(self._angle_from_triplet(norm_xy[i], norm_xy[j], norm_xy[k]))
        return np.asarray(vals, dtype=np.float32)

    def build_frame_feature(self, pose_xyc: np.ndarray) -> np.ndarray:
        xy = pose_xyc[:, :2].astype(np.float32)
        conf = pose_xyc[:, 2].astype(np.float32)

        norm_xy = self._root_and_scale(xy)

        if self.prev_norm_xy is None:
            delta_xy = np.zeros_like(norm_xy, dtype=np.float32)
        else:
            delta_xy = (norm_xy - self.prev_norm_xy).astype(np.float32)

        angles = self._compute_angles(norm_xy)
        if self.prev_angles is None:
            delta_angles = np.zeros_like(angles, dtype=np.float32)
        else:
            delta_angles = (angles - self.prev_angles).astype(np.float32)

        self.prev_norm_xy = norm_xy.copy()
        self.prev_angles = angles.copy()

        feat = np.concatenate(
            [
                norm_xy.reshape(-1),
                conf.reshape(-1),
                delta_xy.reshape(-1),
                angles.reshape(-1),
                delta_angles.reshape(-1),
            ],
            axis=0,
        ).astype(np.float32)
        return feat

    @property
    def feature_dim(self) -> int:
        j = self.cfg.num_joints
        a = len(self.cfg.selected_angle_triplets)
        return (j * 2) + j + (j * 2) + a + a


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(pos * div[:-1])
        else:
            pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError(
                f"Sequence length {x.shape[1]} exceeds positional encoding limit {self.pe.shape[1]}. "
                f"Use sliding-window inference."
            )
        return x + self.pe[:, :x.shape[1], :]


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.do1 = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
        )
        self.do2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.do1(attn_out)
        h = self.ln2(x)
        x = x + self.do2(self.ffn(h))
        return x


class TemporalConvRefine(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv1d(channels, channels, kernel_size, padding=pad, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.act = nn.GELU()
        self.do = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        y = x.transpose(1, 2)
        y = self.dw(y)
        y = self.pw(y)
        y = self.act(y)
        y = self.do(y)
        y = y.transpose(1, 2)
        y = self.norm(y)
        return res + y


class TinyPoseRepFormer(nn.Module):
    def __init__(self, input_dim: int, cfg: ModelConfig):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, cfg.embed_dim)
        self.pos = SinusoidalPositionalEncoding(cfg.embed_dim, max_len=cfg.window_size + 16)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.embed_dim, cfg.num_heads, cfg.ffn_dim, cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.refine = TemporalConvRefine(cfg.embed_dim, kernel_size=5, dropout=cfg.dropout)
        self.head = nn.Linear(cfg.embed_dim, cfg.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.pos(x)
        x = self.dropout(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.refine(x)
        return self.head(x)


def read_frame_labels(csv_path: str) -> List[int]:
    mapping: Dict[int, int] = {}
    max_frame = -1

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            try:
                frame_idx = int(str(row[0]).strip())
            except ValueError:
                continue
            tag = str(row[1]).strip()
            if tag in PHASE_TO_ID:
                mapping[frame_idx] = PHASE_TO_ID[tag]
            else:
                mapping[frame_idx] = PHASE_TO_ID["unlabelled"]
            max_frame = max(max_frame, frame_idx)

    if max_frame < 0:
        raise ValueError(f"No valid labels found in {csv_path}")

    labels = [PHASE_TO_ID["unlabelled"]] * (max_frame + 1)
    for k, v in mapping.items():
        labels[k] = v
    return labels


def pose_json_path_for_video(video_path: str) -> Path:
    video_file = Path(video_path)
    return video_file.parent / "pose_data" / f"{video_file.stem}.json"


def save_pose_sequence_json(json_path: str | Path, video_path: str, pose_sequence: np.ndarray) -> None:
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "video_file": Path(video_path).name,
        "video_path": str(video_path),
        "num_frames": int(pose_sequence.shape[0]),
        "num_joints": int(pose_sequence.shape[1]),
        "pose_format": "xyc",
        "poses": pose_sequence.astype(np.float32).tolist(),
    }

    tmp_path = json_path.with_suffix(json_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f)

    os.replace(tmp_path, json_path)


def load_pose_sequence_json(json_path: str | Path) -> np.ndarray:
    json_path = Path(json_path)
    with json_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    pose_sequence = np.asarray(payload["poses"], dtype=np.float32)
    if pose_sequence.ndim != 3:
        raise RuntimeError(f"Invalid pose JSON shape in {json_path}: {pose_sequence.shape}")
    return pose_sequence


def extract_pose_sequence_from_video(video_path: str, pose_model: YoloPoseONNX, cfg: ModelConfig) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    poses: List[np.ndarray] = []
    last_pose: Optional[np.ndarray] = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        det = pose_model.infer(frame)
        if det["found"]:
            pose_xyc = det["pose_xyc"].astype(np.float32)
            last_pose = pose_xyc
        else:
            if last_pose is None:
                pose_xyc = np.zeros((cfg.num_joints, 3), dtype=np.float32)
            else:
                pose_xyc = last_pose.copy()
                pose_xyc[:, 2] = 0.0

        poses.append(pose_xyc)

    cap.release()

    if not poses:
        raise RuntimeError(f"No poses extracted from {video_path}")

    return np.stack(poses, axis=0).astype(np.float32)


def ensure_pose_json_for_video(
    video_path: str,
    pose_model: YoloPoseONNX,
    cfg: ModelConfig,
    force: bool = False,
) -> Tuple[Path, bool]:
    json_path = pose_json_path_for_video(video_path)
    if json_path.exists() and not force:
        return json_path, False

    pose_sequence = extract_pose_sequence_from_video(video_path, pose_model, cfg)
    save_pose_sequence_json(json_path, video_path, pose_sequence)
    return json_path, True


def build_features_from_pose_sequence(
    pose_sequence: np.ndarray,
    labels_csv: str,
    cfg: ModelConfig,
    is_4d: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    labels = read_frame_labels(labels_csv)
    max_needed = min(len(labels), len(pose_sequence))

    if is_4d:
        # For 4D models, we use raw pose sequence [T, 17, 3] instead of engineered features
        return pose_sequence[:max_needed].astype(np.float32), np.asarray(labels[:max_needed], dtype=np.int64)

    feature_builder = PoseFeatureBuilder(cfg)
    features: List[np.ndarray] = []
    out_labels: List[int] = []

    for frame_idx in range(max_needed):
        feat = feature_builder.build_frame_feature(pose_sequence[frame_idx])
        features.append(feat)
        out_labels.append(labels[frame_idx])

    if not features:
        raise RuntimeError(f"No features built for labels file: {labels_csv}")

    return np.stack(features, axis=0).astype(np.float32), np.asarray(out_labels, dtype=np.int64)


def collect_video_csv_pairs(data_root: str) -> List[Tuple[str, str]]:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    pairs: Dict[Tuple[str, str], Tuple[str, str]] = {}

    def add_pairs_from_dir(video_dir: Path, csv_dir: Path) -> None:
        if not video_dir.exists() or not video_dir.is_dir() or not csv_dir.exists() or not csv_dir.is_dir():
            return
        videos = {p.stem: p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
        for c in csv_dir.iterdir():
            if c.is_file() and c.suffix.lower() == ".csv" and c.stem in videos:
                key = (str(videos[c.stem].resolve()), str(c.resolve()))
                pairs[key] = key

    add_pairs_from_dir(root, root)  # Check same directory for CSVs
    add_pairs_from_dir(root, root / "csv_files")
    for sub in root.iterdir():
        if sub.is_dir() and sub.name != "csv_files":
            add_pairs_from_dir(sub, sub)
            add_pairs_from_dir(sub, sub / "csv_files")

    out = sorted(pairs.values())
    if not out:
        raise RuntimeError(
            f"No matched video/CSV pairs found under {data_root}. Expected either:\n"
            f"1) {data_root}/video.mp4 + {data_root}/csv_files/video.csv\n"
            f"2) {data_root}/exercise_name/video.mp4 + {data_root}/exercise_name/csv_files/video.csv"
        )
    return out


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.clip(np.sum(e, axis=axis, keepdims=True), 1e-12, None)


@dataclass
class RepCountResult:
    rep_count: int
    decoded_pred: np.ndarray
    rep_events: List[Dict[str, int | str]]


def smooth_labels_majority(pred: np.ndarray, kernel: int = 5) -> np.ndarray:
    if kernel <= 1 or len(pred) == 0:
        return pred.copy()

    kernel = int(kernel)
    if kernel % 2 == 0:
        kernel += 1

    half = kernel // 2
    out = pred.copy()

    for i in range(len(pred)):
        s = max(0, i - half)
        e = min(len(pred), i + half + 1)
        window = pred[s:e]
        vals, counts = np.unique(window, return_counts=True)
        out[i] = vals[np.argmax(counts)]

    return out


def fill_short_artifacts(
    pred: np.ndarray,
    max_gap: int = 2,
    artifact_labels: Optional[set[int]] = None,
) -> np.ndarray:
    if len(pred) == 0:
        return pred.copy()

    if artifact_labels is None:
        artifact_labels = {PHASE_TO_ID["unlabelled"]}

    out = pred.copy()
    n = len(out)
    i = 0

    while i < n:
        if out[i] not in artifact_labels:
            i += 1
            continue

        j = i
        while j < n and out[j] in artifact_labels:
            j += 1

        run_len = j - i
        left_label = out[i - 1] if i - 1 >= 0 else None
        right_label = out[j] if j < n else None

        if (
            run_len <= max_gap
            and left_label is not None
            and right_label is not None
            and left_label == right_label
            and left_label not in artifact_labels
        ):
            out[i:j] = left_label

        i = j

    return out


def squash_short_runs(pred: np.ndarray, min_run_len: int = 2) -> np.ndarray:
    if len(pred) == 0:
        return pred.copy()

    out = pred.copy()
    n = len(out)
    i = 0

    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1

        run_len = j - i
        if run_len < min_run_len:
            left_label = out[i - 1] if i - 1 >= 0 else None
            right_label = out[j] if j < n else None

            if left_label is not None and right_label is not None:
                replacement = left_label if left_label == right_label else left_label
                out[i:j] = replacement
            elif left_label is not None:
                out[i:j] = left_label
            elif right_label is not None:
                out[i:j] = right_label

        i = j

    return out


def decode_squat_reps(
    pred: np.ndarray,
    smooth_kernel: int = 5,
    max_artifact_gap: int = 2,
    min_state_run: int = 2,
) -> RepCountResult:
    if len(pred) == 0:
        return RepCountResult(rep_count=0, decoded_pred=pred.copy(), rep_events=[])

    gd = PHASE_TO_ID["going_down"]
    rd = PHASE_TO_ID["rest_down"]
    gu = PHASE_TO_ID["going_up"]
    ru = PHASE_TO_ID["rest_up"]
    unl = PHASE_TO_ID["unlabelled"]

    decoded = pred.copy()
    decoded = smooth_labels_majority(decoded, kernel=smooth_kernel)
    decoded = fill_short_artifacts(decoded, max_gap=max_artifact_gap, artifact_labels={unl})
    decoded = squash_short_runs(decoded, min_run_len=min_state_run)

    rep_count = 0
    rep_events: List[Dict[str, int | str]] = []

    state = "idle"
    rep_start = None
    bottom_seen = False
    up_start = None

    for i, label in enumerate(decoded):
        if state == "idle":
            if label == gd:
                state = "descending"
                rep_start = i
                bottom_seen = False
                up_start = None

        elif state == "descending":
            if label == gd:
                pass
            elif label == rd:
                bottom_seen = True
                state = "bottom"
            elif label == gu:
                state = "ascending"
                up_start = i
            elif label in (ru,):
                state = "idle"
                rep_start = None
                bottom_seen = False
                up_start = None
            else:
                pass

        elif state == "bottom":
            if label == rd:
                pass
            elif label == gu:
                state = "ascending"
                up_start = i
            elif label == gd:
                state = "descending"
            else:
                pass

        elif state == "ascending":
            if label == gu:
                pass
            elif label in (ru, unl, gd, rd):
                rep_count += 1
                rep_events.append({
                    "rep_index": rep_count,
                    "start_frame": int(rep_start if rep_start is not None else i),
                    "up_start_frame": int(up_start if up_start is not None else i),
                    "end_frame": int(i),
                    "had_rest_down": int(bottom_seen),
                    "end_state": ID_TO_PHASE[int(label)],
                })

                if label == gd:
                    state = "descending"
                    rep_start = i
                    bottom_seen = False
                    up_start = None
                elif label == rd:
                    state = "idle"
                    rep_start = None
                    bottom_seen = False
                    up_start = None
                else:
                    state = "idle"
                    rep_start = None
                    bottom_seen = False
                    up_start = None

    if state == "ascending":
        rep_count += 1
        rep_events.append({
            "rep_index": rep_count,
            "start_frame": int(rep_start if rep_start is not None else len(decoded) - 1),
            "up_start_frame": int(up_start if up_start is not None else len(decoded) - 1),
            "end_frame": int(len(decoded) - 1),
            "had_rest_down": int(bottom_seen),
            "end_state": "video_end",
        })

    return RepCountResult(
        rep_count=rep_count,
        decoded_pred=decoded.astype(np.int64),
        rep_events=rep_events,
    )

@dataclass
class RepOnnxModel:
    session: ort.InferenceSession
    cfg: ModelConfig
    input_name: str
    output_names: List[str]
    is_4d: bool = False


def load_rep_onnx_model(rep_onnx_path: str) -> RepOnnxModel:
    session = make_ort_session(rep_onnx_path, prefer_tensorrt=False)
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]

    # The ONNX export in your training pipeline uses the same sequence model
    # and takes pose_seq shaped [B, T, D]. Since the runtime file does not
    # contain the original training config dict, rebuild config explicitly here.
    cfg = ModelConfig()

    # Optional shape check from ONNX input metadata
    inp = session.get_inputs()[0]
    shape = inp.shape  # handles [batch, window_size, input_dim] or [batch, window_size, joints, 3]
    is_4d = (len(shape) == 4)

    return RepOnnxModel(
        session=session,
        cfg=cfg,
        input_name=input_name,
        output_names=output_names,
        is_4d=is_4d
    )

def load_checkpoint_model(ckpt_path: str, device: torch.device) -> Tuple[TinyPoseRepFormer, ModelConfig, int]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    input_dim = int(ckpt["input_dim"])
    model = TinyPoseRepFormer(input_dim=input_dim, cfg=cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, input_dim


def infer_logits_over_sequence_onnx(
    rep_model: RepOnnxModel,
    features: np.ndarray,
    stride: int,
) -> np.ndarray:
    if features.ndim < 2:
        raise ValueError(f"Expected features shape [T, ...], got {features.shape}")

    cfg = rep_model.cfg
    t = features.shape[0]
    ws = int(cfg.window_size)
    c = int(cfg.num_classes)

    accum = np.zeros((t, c), dtype=np.float32)
    counts = np.zeros((t,), dtype=np.float32)

    def prepare_input(chunk):
        # chunk is [ws, ...]
        inp = chunk[None, ...].astype(np.float32)
        if rep_model.is_4d:
            # If model expects 18 joints but we have 17, pad with a zero joint
            if inp.shape[2] == 17:
                padding = np.zeros((inp.shape[0], inp.shape[1], 1, 3), dtype=np.float32)
                inp = np.concatenate([inp, padding], axis=2)
        return inp

    if t <= ws:
        pad_n = ws - t
        padded = (
            np.concatenate([features, np.repeat(features[-1:], pad_n, axis=0)], axis=0)
            if pad_n > 0 else features
        )
        inp_data = prepare_input(padded)
        logits = rep_model.session.run(
            rep_model.output_names,
            {rep_model.input_name: inp_data},
        )[0]
        return logits[0, :t].astype(np.float32)

    starts = list(range(0, t - ws + 1, stride))
    if not starts or starts[-1] != t - ws:
        starts.append(max(0, t - ws))

    for start in starts:
        chunk = features[start:start + ws]
        inp_data = prepare_input(chunk)
        logits = rep_model.session.run(
            rep_model.output_names,
            {rep_model.input_name: inp_data},
        )[0][0].astype(np.float32)

        accum[start:start + ws] += logits
        counts[start:start + ws] += 1.0

    counts = np.clip(counts, 1.0, None)
    return accum / counts[:, None]

@torch.no_grad()
def infer_logits_over_sequence(
    model: TinyPoseRepFormer,
    features: np.ndarray,
    cfg: ModelConfig,
    device: torch.device,
    stride: int,
) -> np.ndarray:
    if features.ndim != 2:
        raise ValueError(f"Expected features shape [T, D], got {features.shape}")

    t, d = features.shape
    ws = int(cfg.window_size)
    c = int(cfg.num_classes)

    accum = np.zeros((t, c), dtype=np.float32)
    counts = np.zeros((t,), dtype=np.float32)

    if t <= ws:
        pad_n = ws - t
        padded = np.concatenate([features, np.repeat(features[-1:], pad_n, axis=0)], axis=0) if pad_n > 0 else features
        inp = torch.from_numpy(padded[None, ...]).to(device)
        logits = model(inp)[0, :t].detach().cpu().numpy().astype(np.float32)
        return logits

    starts = list(range(0, t - ws + 1, stride))
    if starts[-1] != t - ws:
        starts.append(t - ws)

    for start in starts:
        chunk = features[start:start + ws]
        inp = torch.from_numpy(chunk[None, ...]).to(device)
        logits = model(inp)[0].detach().cpu().numpy().astype(np.float32)
        accum[start:start + ws] += logits
        counts[start:start + ws] += 1.0

    counts = np.clip(counts, 1.0, None)
    return accum / counts[:, None]


def compute_confusion_matrix(gt: np.ndarray, pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for g, p in zip(gt.tolist(), pred.tolist()):
        if 0 <= g < num_classes and 0 <= p < num_classes:
            cm[g, p] += 1
    return cm


def compute_class_metrics(cm: np.ndarray) -> List[Dict[str, float | int | str]]:
    metrics = []
    for i in range(cm.shape[0]):
        correct = int(cm[i, i])
        total = int(cm[i, :].sum())
        accuracy = correct / total if total > 0 else 0.0
        fp = int(cm[:, i].sum() - correct)
        fn = int(cm[i, :].sum() - correct)
        precision = correct / (correct + fp) if (correct + fp) > 0 else 0.0
        recall = correct / (correct + fn) if (correct + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        metrics.append({
            "class_id": i,
            "class_name": ID_TO_PHASE[i],
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
    return metrics


def display_label(name: str) -> str:
    return name.replace("_", " ")


def top_confusions(cm: np.ndarray, top_k: int = 10) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for gt_idx in range(cm.shape[0]):
        for pred_idx in range(cm.shape[1]):
            if gt_idx == pred_idx:
                continue
            count = int(cm[gt_idx, pred_idx])
            if count <= 0:
                continue
            rows.append({
                "gt_class_id": gt_idx,
                "gt_class_name": ID_TO_PHASE[gt_idx],
                "pred_class_id": pred_idx,
                "pred_class_name": ID_TO_PHASE[pred_idx],
                "count": count,
            })
    rows.sort(key=lambda x: (-int(x["count"]), str(x["gt_class_name"]), str(x["pred_class_name"])))
    return rows[:top_k]


def format_console_report(
    total_pairs: int,
    succeeded_pairs: int,
    total_cm: np.ndarray,
    per_video_rows: List[Dict[str, object]],
    failures: List[Dict[str, str]],
    total_gt_reps: int,
    total_pred_reps: int,
    total_rep_error: int,
    mean_abs_rep_error: float,
    exact_rep_match_videos: int,
    top_k_confusions: int = 10,
) -> str:
    total_frames = int(total_cm.sum())
    total_correct = int(np.trace(total_cm))
    overall_acc = (total_correct / total_frames) if total_frames > 0 else 0.0
    class_metrics = compute_class_metrics(total_cm)
    confusion_rows = top_confusions(total_cm, top_k=top_k_confusions)

    lines: List[str] = []
    lines.append(f"Total Videos Processed: {succeeded_pairs}/{total_pairs}")
    lines.append("FRAME-LEVEL ACCURACY:")
    lines.append(f"Overall Accuracy: {total_correct}/{total_frames} = {overall_acc * 100:.2f}%")
    lines.append("")
    lines.append("REP-LEVEL SUMMARY:")
    lines.append(f"Total GT Reps: {total_gt_reps}")
    lines.append(f"Total Pred Reps: {total_pred_reps}")
    lines.append(f"Total Rep Error: {total_rep_error:+d}")
    lines.append(f"Mean Absolute Rep Error per Video: {mean_abs_rep_error:.2f}")
    lines.append(f"Videos with Exact Rep Match: {exact_rep_match_videos}/{succeeded_pairs}")
    lines.append("")
    lines.append("PER-CLASS FRAME ACCURACY:")
    lines.append(f"{'Label':<18}{'Correct':>10}{'Total':>8}{'Accuracy':>11}")
    for row in class_metrics:
        if int(row['total']) <= 0:
            continue
        lines.append(
            f"{str(row['class_name']):<18}{int(row['correct']):>10}{int(row['total']):>8}{(float(row['accuracy']) * 100):>10.1f}%"
        )

    lines.append("")
    lines.append("TOP CONFUSIONS (GT -> Predicted):")
    lines.append(f"{'GT Label':<20}{'Predicted As':<20}{'Count':>8}")
    if confusion_rows:
        for row in confusion_rows:
            lines.append(
                f"{display_label(str(row['gt_class_name'])):<20}{display_label(str(row['pred_class_name'])):<20}{int(row['count']):>8}"
            )
    else:
        lines.append("No confusions found")

    lines.append("")
    lines.append("=" * 120)
    lines.append("DETAILED VIDEO BREAKDOWN")
    lines.append(
        f"{'Video':<30}"
        f"{'Raw Acc':>10}"
        f"{'Dec Acc':>10}"
        f"{'GT Reps':>10}"
        f"{'Pred Reps':>12}"
        f"{'Error':>8}"
    )
    for row in sorted(per_video_rows, key=lambda x: Path(str(x['video_path'])).name.lower()):
        video_name = Path(str(row['video_path'])).name[:30]
        lines.append(
            f"{video_name:<30}"
            f"{(float(row['frame_accuracy_raw']) * 100):>9.1f}%"
            f"{(float(row['frame_accuracy_decoded']) * 100):>9.1f}%"
            f"{int(row['gt_rep_count']):>10}"
            f"{int(row['pred_rep_count']):>12}"
            f"{int(row['rep_error']):>8}"
        )

    if failures:
        lines.append("")
        lines.append("FAILED VIDEOS")
        lines.append(f"{'Video':<36}{'Error'}")
        for row in failures:
            video_name = Path(str(row['video_path'])).name
            lines.append(f"{video_name:<36}{row['error']}")

    return "\n".join(lines)


def save_predictions_csv(
    out_csv: Path,
    gt: np.ndarray,
    pred: np.ndarray,
    decoded_pred: np.ndarray,
    probs: np.ndarray,
    rep_end_frames: Optional[set[int]] = None,
    gt_rep_end_frames: Optional[set[int]] = None,
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rep_end_frames = rep_end_frames or set()
    gt_rep_end_frames = gt_rep_end_frames or set()

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame",
            "ground_truth",
            "predicted_raw",
            "predicted_decoded",
            "correct_raw",
            "correct_decoded",
            "pred_confidence",
            "gt_rep_completed",
            "pred_rep_completed",
        ])
        for idx in range(len(gt)):
            writer.writerow([
                idx,
                ID_TO_PHASE[int(gt[idx])],
                ID_TO_PHASE[int(pred[idx])],
                ID_TO_PHASE[int(decoded_pred[idx])],
                int(gt[idx] == pred[idx]),
                int(gt[idx] == decoded_pred[idx]),
                float(probs[idx, pred[idx]]),
                int(idx in gt_rep_end_frames),
                int(idx in rep_end_frames),
            ])


def save_confusion_csv(out_csv: Path, cm: np.ndarray) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gt\\pred"] + PHASES)
        for i, row in enumerate(cm.tolist()):
            writer.writerow([PHASES[i]] + row)


def relative_prediction_path(video_path: str, data_root: str) -> Path:
    rel = Path(video_path).resolve().relative_to(Path(data_root).resolve())
    parts = list(rel.parts)
    if len(parts) >= 2 and parts[-2] == "csv_files":
        parts = parts[:-2] + [parts[-1]]
    return Path(*parts).with_suffix(".pred.csv")


def test_model(
    test_root: str,
    rep_ckpt_path: str,
    pose_onnx_path: str,
    output_dir: str,
    stride: int,
    yolo_conf: float,
    yolo_iou: float,
    yolo_input_size: int,
    prefer_tensorrt_for_pose: bool,
    force_pose_reextract: bool,
) -> None:
    # device = pick_torch_device()
    # model, cfg, input_dim = load_checkpoint_model(rep_ckpt_path, device)

    # expected_input_dim = PoseFeatureBuilder(cfg).feature_dim
    rep_model = load_rep_onnx_model(rep_ckpt_path)
    cfg = rep_model.cfg

    expected_input_dim = PoseFeatureBuilder(cfg).feature_dim

    # Optional validation against ONNX input shape
    onnx_input_shape = rep_model.session.get_inputs()[0].shape
    # if not rep_model.is_4d:
    #     onnx_input_dim = onnx_input_shape[2]
    #     if isinstance(onnx_input_dim, int) and onnx_input_dim != expected_input_dim:
    #         raise ValueError(
    #             f"ONNX input_dim={onnx_input_dim} does not match feature builder dim={expected_input_dim}."
    #         )
    # if input_dim != expected_input_dim:
    #     raise ValueError(
    #         f"Checkpoint input_dim={input_dim} does not match feature builder dim={expected_input_dim}."
    #     )

    pose_model = YoloPoseONNX(
        model_path=pose_onnx_path,
        conf=yolo_conf,
        iou=yolo_iou,
        input_size=yolo_input_size,
        prefer_tensorrt=prefer_tensorrt_for_pose,
    )

    pairs = collect_video_csv_pairs(test_root)
    out_root = Path(output_dir)
    pred_root = out_root / "predictions"
    out_root.mkdir(parents=True, exist_ok=True)

    total_cm = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    per_video_rows: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []

    print(f"Testing {len(pairs)} video/CSV pairs")
    print(f"Using checkpoint: {rep_ckpt_path}")
    print(f"Using pose model: {pose_onnx_path}")
    # print(f"Device: {device}")
    print(f"Rep model providers: {rep_model.session.get_providers()}")

    for idx, (video_path, csv_path) in enumerate(pairs, start=1):
        print(f"[{idx}/{len(pairs)}] {video_path}")
        try:
            json_path, created = ensure_pose_json_for_video(
                video_path=video_path,
                pose_model=pose_model,
                cfg=cfg,
                force=force_pose_reextract,
            )
            if created:
                print(f"  extracted poses -> {json_path}")
            else:
                print(f"  using cached poses -> {json_path}")

            pose_sequence = load_pose_sequence_json(json_path)
            features, gt = build_features_from_pose_sequence(pose_sequence, csv_path, cfg, is_4d=rep_model.is_4d)
            # logits = infer_logits_over_sequence(model, features, cfg, device, stride=stride)
            logits = infer_logits_over_sequence_onnx(rep_model, features, stride=stride)
            probs = softmax_np(logits, axis=-1)
            pred = np.argmax(logits, axis=-1).astype(np.int64)

            if len(pred) != len(gt):
                raise RuntimeError(f"Prediction length {len(pred)} != GT length {len(gt)}")

            pred_rep_result = decode_squat_reps(
                pred=pred,
                smooth_kernel=5,
                max_artifact_gap=2,
                min_state_run=2,
            )
            decoded_pred = pred_rep_result.decoded_pred

            gt_rep_result = decode_squat_reps(
                pred=gt,
                smooth_kernel=1,
                max_artifact_gap=0,
                min_state_run=1,
            )

            pred_rep_count = int(pred_rep_result.rep_count)
            gt_rep_count = int(gt_rep_result.rep_count)
            rep_error = pred_rep_count - gt_rep_count
            rep_abs_error = abs(rep_error)

            cm = compute_confusion_matrix(gt, decoded_pred, cfg.num_classes)
            total_cm += cm

            acc_raw = float((pred == gt).mean()) if len(gt) else 0.0
            acc_decoded = float((decoded_pred == gt).mean()) if len(gt) else 0.0
            rel_pred_path = relative_prediction_path(video_path, test_root)
            pred_rep_end_frames = {int(x["end_frame"]) for x in pred_rep_result.rep_events}
            gt_rep_end_frames = {int(x["end_frame"]) for x in gt_rep_result.rep_events}
            save_predictions_csv(
                pred_root / rel_pred_path,
                gt,
                pred,
                decoded_pred,
                probs,
                rep_end_frames=pred_rep_end_frames,
                gt_rep_end_frames=gt_rep_end_frames,
            )

            per_video_rows.append({
                "video_path": str(video_path),
                "csv_path": str(csv_path),
                "pose_json_path": str(json_path),
                "num_frames": int(len(gt)),
                "frame_accuracy_raw": acc_raw,
                "frame_accuracy_decoded": acc_decoded,
                "gt_rep_count": gt_rep_count,
                "pred_rep_count": pred_rep_count,
                "rep_error": rep_error,
                "rep_abs_error": rep_abs_error,
                "gt_rep_events": gt_rep_result.rep_events,
                "pred_rep_events": pred_rep_result.rep_events,
                "prediction_csv": str(pred_root / rel_pred_path),
            })
            print(
                f"  frames={len(gt)} "
                f"acc_raw={acc_raw:.4f} "
                f"acc_decoded={acc_decoded:.4f} "
                f"gt_reps={gt_rep_count} "
                f"pred_reps={pred_rep_count} "
                f"rep_error={rep_error:+d}"
            )
        except Exception as e:
            failures.append({"video_path": str(video_path), "csv_path": str(csv_path), "error": str(e)})
            print(f"  FAILED: {e}")

    total_frames = int(total_cm.sum())
    overall_acc = float(np.trace(total_cm) / total_frames) if total_frames > 0 else 0.0
    class_metrics = compute_class_metrics(total_cm)
    macro_precision = float(np.mean([m["precision"] for m in class_metrics])) if class_metrics else 0.0
    macro_recall = float(np.mean([m["recall"] for m in class_metrics])) if class_metrics else 0.0
    macro_f1 = float(np.mean([m["f1"] for m in class_metrics])) if class_metrics else 0.0

    total_gt_reps = int(sum(int(row["gt_rep_count"]) for row in per_video_rows))
    total_pred_reps = int(sum(int(row["pred_rep_count"]) for row in per_video_rows))
    total_rep_error = total_pred_reps - total_gt_reps
    mean_abs_rep_error = (
        float(np.mean([float(row["rep_abs_error"]) for row in per_video_rows]))
        if per_video_rows else 0.0
    )
    exact_rep_match_videos = int(sum(1 for row in per_video_rows if int(row["rep_error"]) == 0))

    report_text = format_console_report(
        total_pairs=len(pairs),
        succeeded_pairs=len(per_video_rows),
        total_cm=total_cm,
        per_video_rows=per_video_rows,
        failures=failures,
        total_gt_reps=total_gt_reps,
        total_pred_reps=total_pred_reps,
        total_rep_error=total_rep_error,
        mean_abs_rep_error=mean_abs_rep_error,
        exact_rep_match_videos=exact_rep_match_videos,
        top_k_confusions=10,
    )

    summary = {
        "test_root": str(Path(test_root).resolve()),
        "rep_ckpt_path": str(Path(rep_ckpt_path).resolve()),
        "pose_onnx_path": str(Path(pose_onnx_path).resolve()),
        "output_dir": str(out_root.resolve()),
        "device": str(rep_model.session.get_providers()),
        "num_pairs_found": len(pairs),
        "num_pairs_succeeded": len(per_video_rows),
        "num_pairs_failed": len(failures),
        "total_frames_evaluated": total_frames,
        "total_correct_frames": int(np.trace(total_cm)),
        "overall_frame_accuracy": overall_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "total_gt_reps": total_gt_reps,
        "total_pred_reps": total_pred_reps,
        "total_rep_error": total_rep_error,
        "mean_abs_rep_error": mean_abs_rep_error,
        "exact_rep_match_videos": exact_rep_match_videos,
        "class_metrics": class_metrics,
        "top_confusions": top_confusions(total_cm, top_k=10),
        "failures": failures,
        "per_video": per_video_rows,
        "report_text": report_text,
    }

    with (out_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_confusion_csv(out_root / "confusion_matrix.csv", total_cm)
    (out_root / "report.txt").write_text(report_text + "\n", encoding="utf-8")
    
    print("\n--- Report Contents ---")
    print(report_text)
    print("-----------------------")

    with (out_root / "per_video_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "video_path",
            "csv_path",
            "pose_json_path",
            "num_frames",
            "frame_accuracy_raw",
            "frame_accuracy_decoded",
            "gt_rep_count",
            "pred_rep_count",
            "rep_error",
            "rep_abs_error",
            "prediction_csv",
        ])
        for row in per_video_rows:
            writer.writerow([
                row["video_path"],
                row["csv_path"],
                row["pose_json_path"],
                row["num_frames"],
                row["frame_accuracy_raw"],
                row["frame_accuracy_decoded"],
                row["gt_rep_count"],
                row["pred_rep_count"],
                row["rep_error"],
                row["rep_abs_error"],
                row["prediction_csv"],
            ])

    print("\nDone")
    print(f"Successful pairs: {len(per_video_rows)} / {len(pairs)}")
    print(f"Overall frame accuracy: {overall_acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Summary: {out_root / 'summary.json'}")
    print(f"Confusion matrix: {out_root / 'confusion_matrix.csv'}")
    print(f"Predictions folder: {pred_root}")    


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Test the pose-sequence model on labeled videos under test_set/")
    ap.add_argument("--test-root", required=True, help="Root containing test videos and csv_files ground truth")
    ap.add_argument("--rep-ckpt", required=True, help="Path to best_rep_model.pt or last_rep_model.pt")
    ap.add_argument("--pose-model", required=True, help="Path to YOLO pose ONNX model")
    ap.add_argument("--output-dir", required=True, help="Directory to write summary and predictions")
    ap.add_argument("--stride", type=int, default=8, help="Sliding-window stride for evaluation")
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-iou", type=float, default=0.45)
    ap.add_argument("--yolo-input-size", type=int, default=640)
    ap.add_argument("--prefer-tensorrt-for-pose", action="store_true")
    ap.add_argument("--force-pose-reextract", action="store_true", help="Ignore existing pose_data/*.json and re-extract")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    test_model(
        test_root=args.test_root,
        rep_ckpt_path=args.rep_ckpt,
        pose_onnx_path=args.pose_model,
        output_dir=args.output_dir,
        stride=args.stride,
        yolo_conf=args.yolo_conf,
        yolo_iou=args.yolo_iou,
        yolo_input_size=args.yolo_input_size,
        prefer_tensorrt_for_pose=args.prefer_tensorrt_for_pose,
        force_pose_reextract=args.force_pose_reextract,
    )


if __name__ == "__main__":
    main()