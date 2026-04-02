from collections import deque
from typing import Optional, Union, Dict, Any, List, Literal

import numpy as np
import pandas as pd


class FeatureExtractorJoint:

    def __init__(
            self,
            landmarks_names: List[str],
            target_landmarks_names: List[str],
            landmarks_mapping: Dict[str, List[str]],
            center_by: List[str],
            scale_by: List[List[str]],
            norm_mode: Literal["local", "ema", "global"],
            scale_conf_threshold: float,
            local_average: bool,
            window_weights_decay: float,
            ema_decay: Optional[float] = None,
            scale_window: Optional[int] = None,
            min_scale: Optional[float] = None):
        self._window_weights = np.power(window_weights_decay, np.arange(scale_window -1 , -1, -1, dtype=np.float32))
        self._local_average = local_average
        self._scale_window_size = scale_window
        self._min_scale = min_scale
        self._landmarks_transform_mapping = self._create_landmarks_transform_mapping(
            landmarks_mapping, landmarks_names, target_landmarks_names
        )
        self._landmarks_names = target_landmarks_names
        self._center_by = [self._landmarks_names.index(landmark) for landmark in center_by]
        self._scale_by = [
            [self._landmarks_names.index(landmark) for landmark in dist_landmarks]
            for dist_landmarks in scale_by
        ]
        # EMA-related configuration
        self._ema_decay = ema_decay
        self._norm_mode = norm_mode
        self._scale_conf_threshold = scale_conf_threshold
        self._scales_window = deque([0.0] * self._scale_window_size, maxlen=self._scale_window_size)
        self._confs_windows = deque([0.0] * self._scale_window_size, maxlen=self._scale_window_size)

    def extract_online(self, lms: np.ndarray) -> np.ndarray:
        lms = self._rearrange_landmarks_online(lms)
        centered = lms.copy()
        centered[:, :2] = centered[:, :2] - np.mean(
            lms[self._center_by, :2], axis=0, keepdims=True
        )
        frame_scale = np.array(
            [
                np.linalg.norm(
                    centered[scale_by[1], :2] - centered[scale_by[0], :2],
                )
                for scale_by in self._scale_by
            ]).mean(axis=0)
        frame_conf = np.array(
            [
                (centered[scale_by[1], 2] + centered[scale_by[0], 2]) / 2
                for scale_by in self._scale_by
            ]
        ).mean(axis=0)
        
        if self._norm_mode == "local":
            scaled = centered.copy()
            if frame_conf >= self._scale_conf_threshold:
                self._scales_window.append(frame_scale)
                self._confs_windows.append(frame_conf)
            else:
                self._scales_window.append(0.0)
                self._confs_windows.append(0.0)
            if self._local_average:
                confs_arr = np.array(self._confs_windows)
                valid_conf = np.where(confs_arr >= self._scale_conf_threshold)[0]
                if len(valid_conf) > 0:
                    weights = confs_arr[valid_conf] * self._window_weights[valid_conf]
                    weights = weights / np.sum(weights)
                    frame_scale = max(
                        np.average(np.array(self._scales_window)[valid_conf], weights=weights),
                        self._min_scale)
                else:
                    frame_scale = self._min_scale
            else:
                frame_scale = max(self._scales_window[-1], self._min_scale)
            scaled[:, :2] = scaled[:, :2] / frame_scale
        elif self._norm_mode == "ema":
            # EMA mode for online inference
            scaled = centered.copy()
            # Initialize EMA scale on first frame
            if not hasattr(self, '_ema_scale'):
                self._ema_scale = frame_scale if frame_scale > 0.0 else self._min_scale
            # Update EMA only for frames with valid confidence
            elif frame_conf >= self._scale_conf_threshold:
                weight = self._ema_decay * frame_conf
                weight = min(weight, 1.0)
                self._ema_scale = (1.0 - weight) * self._ema_scale + weight * frame_scale
            # Normalize by current EMA scale
            scaled[:, :2] = scaled[:, :2] / max(self._ema_scale, self._min_scale)
        else:
            raise NotImplementedError(f"norm_mode '{self._norm_mode}' not supported in extract_online")

        return scaled

    def extract(
            self,
            lms: np.ndarray,
            frame_width: Optional[Union[float, int]],
            frame_height: Optional[Union[float, int]]
    ):
        lms = self._rearrange_landmarks(lms)
        centered = lms.copy()
        centered[:, :, :2] = centered[:, :, :2] - np.mean(
            lms[:, self._center_by, :2], axis=1, keepdims=True
        )

        # Per-frame scale and confidence
        scales_per_frame = np.array(
            [
                np.linalg.norm(
                    centered[:, scale_by[1], :2] - centered[:, scale_by[0], :2],
                    axis=1,
                )
                for scale_by in self._scale_by
            ]
        ).mean(axis=0)

        scale_confs_per_frame = np.array(
            [
                (centered[:, scale_by[1], 2] + centered[:, scale_by[0], 2]) / 2
                for scale_by in self._scale_by
            ]
        ).mean(axis=0)

        # EMA mode: normalize each frame by the current EMA scale, and update EMA
        # only on frames with sufficient confidence, with a confidence-weighted update.
        if self._norm_mode == "ema":
            scaled = centered.copy()
            ema_scale: Optional[float] = None

            num_frames = centered.shape[0]
            for i in range(num_frames):
                frame_scale = float(scales_per_frame[i])
                frame_conf = float(scale_confs_per_frame[i])

                # Initialize EMA on the first frame we see
                if ema_scale is None:
                    ema_scale = frame_scale if frame_scale > 0.0 else self._min_scale
                # Update EMA only for frames with valid confidence
                elif frame_conf >= self._scale_conf_threshold:
                    # Confidence-weighted EMA update
                    weight = self._ema_decay * frame_conf
                    weight = min(weight, 1.0)
                    ema_scale = (1.0 - weight) * ema_scale + weight * frame_scale

                # Normalize current frame by the *current* EMA
                scaled[i, :, :2] = scaled[i, :, :2] / ema_scale

            return scaled
        elif self._norm_mode == "local":
            scales_window = deque([0.0] * self._scale_window_size, maxlen=self._scale_window_size)
            confs_windows = deque([0.0] * self._scale_window_size, maxlen=self._scale_window_size)
            scaled = centered.copy()
            for i_frame, (frame_scale, frame_conf) in enumerate(zip(scales_per_frame, scale_confs_per_frame)):
                if frame_conf >= self._scale_conf_threshold:
                    scales_window.append(frame_scale)
                    confs_windows.append(frame_conf)
                else:
                    scales_window.append(0.0)
                    confs_windows.append(0.0)
                if self._local_average:
                    confs_arr = np.array(confs_windows)
                    valid_conf = np.where(confs_arr >= self._scale_conf_threshold)[0]
                    if len(valid_conf) > 0:
                        weights = confs_arr[valid_conf] * self._window_weights[valid_conf]
                        weights = weights / np.sum(weights)
                        scale_for_frame = max(
                            np.average(np.array(scales_window)[valid_conf], weights=weights),
                            self._min_scale)
                    else:
                        scale_for_frame = self._min_scale
                else:
                    scale_for_frame = max(scales_window[-1], self._min_scale)
                scaled[i_frame, :, :2] = scaled[i_frame, :, :2] / scale_for_frame
        else:
            # Original behavior: single scale per batch using confidence-weighted average
            scale_valid = np.where(scale_confs_per_frame >= self._scale_conf_threshold)[0]

            if scale_valid.size == 0:
                # Fallback: if no valid scales, return only centered coordinates (no normalization)
                return centered

            scale = np.average(
                scales_per_frame[scale_valid],
                weights=scale_confs_per_frame[scale_valid],
            )

            scaled = centered.copy()
            scaled[:, :, :2] = scaled[:, :, :2] / scale

        return scaled

    @staticmethod
    def _create_landmarks_transform_mapping(landmarks_mapping: Dict[str, List[str]], landmarks_names: List[str],
                                            target_landmarks_names: List[str]) -> Dict[int, List[int]]:
        landmarks_transform_mapping = {}
        for target_landmark_name in target_landmarks_names:
            if target_landmark_name in landmarks_mapping:
                landmarks_transform_mapping[target_landmarks_names.index(target_landmark_name)] = [
                    landmarks_names.index(landmark_name) for landmark_name in landmarks_mapping[target_landmark_name]]
            elif target_landmark_name in landmarks_names:
                landmarks_transform_mapping[target_landmarks_names.index(target_landmark_name)] = [
                    landmarks_names.index(target_landmark_name)]
            else:
                raise ValueError(f"Target landmark {target_landmark_name} not found in landmarks mapping")
        return landmarks_transform_mapping

    def _rearrange_landmarks(self, lms: np.ndarray) -> np.ndarray:
        out_lms = np.zeros((lms.shape[0], len(self._landmarks_transform_mapping), lms.shape[2]), dtype=lms.dtype)
        for landmark_idx, source_landmark_idxs in self._landmarks_transform_mapping.items():
            if len(source_landmark_idxs) == 1:
                out_lms[:, landmark_idx] = lms[:, source_landmark_idxs[0]]
            else:
                out_lms[:, landmark_idx] = np.mean(lms[:, source_landmark_idxs], axis=1)
        return out_lms

    def _rearrange_landmarks_online(self, lms: np.ndarray) -> np.ndarray:
        out_lms = np.zeros((len(self._landmarks_transform_mapping), lms.shape[1]), dtype=lms.dtype)
        for landmark_idx, source_landmark_idxs in self._landmarks_transform_mapping.items():
            if len(source_landmark_idxs) == 1:
                out_lms[landmark_idx] = lms[source_landmark_idxs[0]]
            else:
                out_lms[landmark_idx] = np.mean(lms[source_landmark_idxs], axis=0)
        return out_lms
