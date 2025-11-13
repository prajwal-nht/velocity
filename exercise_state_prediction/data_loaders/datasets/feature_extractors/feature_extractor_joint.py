from typing import Optional, Union, Dict, Any, List

import numpy as np


class FeatureExtractorJoint:

    def __init__(self, landmarks_names: List[str], target_landmarks_names: List[str],
                 landmarks_mapping: Dict[str, List[str]], center_by: List[str], scale_by: List[List[str]]):
        self._landmarks_transform_mapping = self._create_landmarks_transform_mapping(landmarks_mapping, landmarks_names,
                                                                                     target_landmarks_names)
        self._landmarks_names = target_landmarks_names
        self._center_by = [self._landmarks_names.index(landmark) for landmark in center_by]
        self._scale_by = [[self._landmarks_names.index(landmark) for landmark in dist_landmarks] for dist_landmarks in scale_by]

    def extract(self, lms: np.ndarray, frame_width: Optional[Union[float, int]],
                frame_height: Optional[Union[float, int]], ):
        lms = self._rearrange_landmarks(lms)
        centered = lms.copy()
        centered[:, :, :2] = centered[:, :, :2] - np.mean(lms[:, self._center_by, :2], axis=1, keepdims=True)
        scales_per_frame = np.array(
            [np.linalg.norm(centered[:, scale_by[1], :2] - centered[:, scale_by[0], :2], axis=1) for scale_by in self._scale_by]).mean(axis=0)
        scale_confs_per_frame = np.array(
            [(centered[:, scale_by[1], 2] + centered[:, scale_by[0], 2]) / 2 for scale_by in self._scale_by]).mean(axis=0)
        try:
            scale_valid = np.where(scale_confs_per_frame >= 0.5)[0]
            scale = np.average(scales_per_frame[scale_valid], weights=scale_confs_per_frame[scale_valid])

            scaled = centered.copy()
            scaled[:, :, :2] = scaled[:, :, :2] / scale
        except Exception as e:
            a = 5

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
