from logging import Logger
from typing import Dict, List, Any, Optional, Union

import numpy as np


class FeatureExtractorEngineered:
    def __init__(self, beta: float, pose_size: int, features_cfg: List[Dict[str, Any]], use_ema_norm: bool, logger: Logger):
        self._logger = logger
        self._beta = beta
        self._pose_size = pose_size + len(features_cfg)
        self._features_cfg = features_cfg
        if use_ema_norm:
            self._logger.info("Using ema-norm")
            self._use_ema_norm = True
            self._factor_xy = np.ones(3)
        else:
            self._logger.info("Normalizing using frame size")
            self._use_ema_norm = False
            self._factor_xy = None

    def extract(self, lms: np.ndarray, frame_width: Optional[Union[float, int]], frame_height: Optional[Union[float, int]],):
        if self._use_ema_norm:
            if lms.size == 0:
                return np.zeros(self._pose_size, np.float32)
            centered = lms - lms.mean(0)
            self._factor_xy = self._beta * self._factor_xy + (1 - self._beta) * np.max(np.abs(centered), 0)
            self._factor_xy[self._factor_xy == 0] = 1
            norm = centered / self._factor_xy
            norm[..., -1] = lms[..., -1]
        else:
            assert frame_width is not None and frame_height is not None, "Must have frame height and width"
            norm = lms.copy()
            norm[..., :2] /= np.array([frame_width, frame_height])
        return np.concatenate([norm.flatten(), self._calculate_features(lms)]).astype(np.float32)


    def _calculate_features(self, lms: np.ndarray):
        feats = []
        for f in self._features_cfg:
            pts = [lms[i][:f["dimension"]] for i in f["points"]]
            t = f["type"]
            if t == "angle":
                feats.append(self._calculate_angle(*pts))
            elif t == "distance":
                feats.append(self._calculate_distance(*pts))
            elif t == "line_distance":
                feats.append(self._distance_between_line_segments(*pts))
            elif t == "point_to_line_distance":
                feats.append(self._point_to_line_segment_distance(*pts))
        return np.asarray(feats, np.float32)

    @staticmethod
    def _calculate_angle(a, b, c):
        a, b, c = map(np.array, (a, b, c))
        ba, bc = a - b, c - b
        return np.degrees(
            np.arccos(np.clip(np.dot(ba, bc) / ((np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8), -1, 1)))

    @staticmethod
    def _calculate_distance(a, b):
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    @staticmethod
    def _distance_between_line_segments(a1, a2, b1, b2):
        return float(min(np.linalg.norm(np.array(p) - np.array(q)) for p in (a1, a2) for q in (b1, b2)))

    @staticmethod
    def _point_to_line_segment_distance(a, b, c):
        a, b, c = map(np.array, (a, b, c))
        t = np.clip(np.dot(c - a, b - a) / (np.dot(b - a, b - a) + 1e-8), 0, 1)
        return float(np.linalg.norm(c - (a + t * (b - a))))