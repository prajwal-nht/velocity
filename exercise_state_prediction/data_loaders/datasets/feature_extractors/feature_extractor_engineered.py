from logging import Logger
from typing import Dict, List, Any, Optional, Union, Literal

import numpy as np

_EPS = 1e-8


class FeatureExtractorEngineered:
    def __init__(self, beta: float, pose_size: int, features_cfg: List[Dict[str, Any]],
                 norm_type: Literal["local", "local_ema", "image_size"], use_landmarks: bool):
        self._use_landmarks = use_landmarks
        self._norm_type = norm_type
        self._beta = beta
        self._pose_size = pose_size + len(features_cfg)
        self._features_cfg = features_cfg
        if norm_type == "local_ema":
            self._use_ema_norm = True
            self._factor_xy = np.ones(3)
        else:
            self._use_ema_norm = False
            self._factor_xy = None

    def extract(self, lms: np.ndarray, frame_width: Optional[Union[float, int]],
                frame_height: Optional[Union[float, int]], ):
        if self._norm_type == "ema":
            if lms.size == 0:
                return np.zeros(self._pose_size, np.float32)
            centered = lms - lms.mean(0)
            max_vals_per_frame = np.max(np.abs(centered[:, :, :2]), axis=1)
            scale_ema = np.zeros_like(max_vals_per_frame)
            scale_ema[0] = max_vals_per_frame[0]
            for i in range(1, centered.shape[0]):
                scale_ema[i, :2] = self._beta * scale_ema[i - 1] + (1 - self._beta) * max_vals_per_frame[i]
            # self._factor_xy = self._beta * self._factor_xy + (1 - self._beta) * np.max(np.abs(centered), 0)
            # self._factor_xy[self._factor_xy == 0] = 1
            norm = centered.copy()
            norm[:, :, :2] /= np.expand_dims(scale_ema, 1)
            # norm = centered / scale_ema
            # norm[..., -1] = lms[..., -1]
        elif self._norm_type == "local":
            centered = lms.copy()
            centered[..., :2] -= lms[..., :2].mean(1, keepdims=True)
            norm_factor = np.abs(centered[..., :2]).max(axis=1, keepdims=True).mean(axis=0, keepdims=True)
            norm_factor[norm_factor == 0] = 1
            norm = centered
            norm[..., :2] /= norm_factor
        else:
            assert frame_width is not None and frame_height is not None, "Must have frame height and width"
            norm = lms.copy()
            norm[..., :2] /= np.array([frame_width, frame_height])
        features = np.concatenate([norm.reshape(norm.shape[0], -1), self._calculate_features(lms)], axis=1).astype(
            np.float32) if self._use_landmarks else self._calculate_features(lms)
        return features

    def _calculate_features(self, lms: np.ndarray):
        feats = []
        for f in self._features_cfg:
            pts = [lms[:, i, :f["dimension"]] for i in f["points"]]
            t = f["type"]
            if t == "angle":
                feats.append(self._calculate_angle(*pts))
            elif t == "distance":
                feats.append(self._calculate_distance(*pts))
            elif t == "line_distance":
                feats.append(self._distance_between_line_segments(*pts))
            elif t == "point_to_line_distance":
                feats.append(self._point_to_line_segment_distance(*pts))
        return np.stack(feats, axis=1)

    @staticmethod
    def _to_nd(a):
        """Ensure array with last-dim = coords; supports (D,) or (N,D)."""
        a = np.asarray(a)
        if a.ndim == 1:
            return a[None, ...]  # (1, D) for broadcasting when mixing vector & batch
        return a  # (N, D)

    @staticmethod
    def _batch_dot(x, y):
        """Row-wise dot: (N,D)·(N,D) -> (N,)"""
        return np.einsum('ij,ij->i', x, y)

    @staticmethod
    def _row_norm(x):
        """Row-wise L2 norm: (N,D) -> (N,)"""
        return np.linalg.norm(x, axis=-1)

    @classmethod
    def _calculate_angle(cls, a, b, c):
        """
        Angle ABC in degrees, computed per batch row.
        a, b, c: (N,D) or (D,)
        returns: (N,)
        """
        a = cls._to_nd(a)
        b = cls._to_nd(b)
        c = cls._to_nd(c)

        # Broadcast if any input is a single vector
        N = max(a.shape[0], b.shape[0], c.shape[0])
        if a.shape[0] == 1: a = np.broadcast_to(a, (N, a.shape[1]))
        if b.shape[0] == 1: b = np.broadcast_to(b, (N, b.shape[1]))
        if c.shape[0] == 1: c = np.broadcast_to(c, (N, c.shape[1]))

        ba = a - b
        bc = c - b
        num = cls._batch_dot(ba, bc)
        den = cls._row_norm(ba) * cls._row_norm(bc) + _EPS
        cos_theta = np.clip(num / den, -1.0, 1.0)
        return np.degrees(np.arccos(cos_theta))  # (N,)

    @classmethod
    def _calculate_distance(cls, a, b):
        """
        Row-wise distance between a and b.
        a, b: (N,D) or (D,)
        returns: (N,)
        """
        a = cls._to_nd(a)
        b = cls._to_nd(b)

        N = max(a.shape[0], b.shape[0])
        if a.shape[0] == 1: a = np.broadcast_to(a, (N, a.shape[1]))
        if b.shape[0] == 1: b = np.broadcast_to(b, (N, b.shape[1]))

        return cls._row_norm(a - b)  # (N,)

    @classmethod
    def _distance_between_line_segments(cls, a1, a2, b1, b2):
        """
        Per-row distance between segments [a1,a2] and [b1,b2], approximated as
        the minimum of endpoint-to-endpoint distances (matching your original intent).
        Each input: (N,D) or (D,)
        returns: (N,)
        """
        a1 = cls._to_nd(a1)
        a2 = cls._to_nd(a2)
        b1 = cls._to_nd(b1)
        b2 = cls._to_nd(b2)

        N = max(a1.shape[0], a2.shape[0], b1.shape[0], b2.shape[0])
        if a1.shape[0] == 1: a1 = np.broadcast_to(a1, (N, a1.shape[1]))
        if a2.shape[0] == 1: a2 = np.broadcast_to(a2, (N, a2.shape[1]))
        if b1.shape[0] == 1: b1 = np.broadcast_to(b1, (N, b1.shape[1]))
        if b2.shape[0] == 1: b2 = np.broadcast_to(b2, (N, b2.shape[1]))

        d11 = cls._row_norm(a1 - b1)
        d12 = cls._row_norm(a1 - b2)
        d21 = cls._row_norm(a2 - b1)
        d22 = cls._row_norm(a2 - b2)
        dists = np.stack([d11, d12, d21, d22], axis=-1)  # (N,4)
        return dists.min(axis=-1)  # (N,)

    @classmethod
    def _point_to_line_segment_distance(cls, a, b, c):
        """
        Per-row distance from point c to segment [a,b].
        Each input: (N,D) or (D,)
        returns: (N,)
        """
        a = cls._to_nd(a)
        b = cls._to_nd(b)
        c = cls._to_nd(c)

        N = max(a.shape[0], b.shape[0], c.shape[0])
        if a.shape[0] == 1: a = np.broadcast_to(a, (N, a.shape[1]))
        if b.shape[0] == 1: b = np.broadcast_to(b, (N, b.shape[1]))
        if c.shape[0] == 1: c = np.broadcast_to(c, (N, c.shape[1]))

        ab = b - a
        ac = c - a
        ab2 = cls._batch_dot(ab, ab) + _EPS  # (N,)
        t = np.clip(cls._batch_dot(ac, ab) / ab2, 0.0, 1.0)  # (N,)
        proj = a + (t[:, None] * ab)  # (N,D)
        return cls._row_norm(c - proj)  # (N,)

    @staticmethod
    def _to_nd(a):
        """Ensure array with last-dim = coords; supports (D,) or (N,D)."""
        a = np.asarray(a)
        if a.ndim == 1:
            return a[None, ...]  # (1, D) for broadcasting when mixing vector & batch
        return a  # (N, D)

    @staticmethod
    def _batch_dot(x, y):
        """Row-wise dot: (N,D)·(N,D) -> (N,)"""
        return np.einsum('ij,ij->i', x, y)

    @staticmethod
    def _row_norm(x):
        """Row-wise L2 norm: (N,D) -> (N,)"""
        return np.linalg.norm(x, axis=-1)
