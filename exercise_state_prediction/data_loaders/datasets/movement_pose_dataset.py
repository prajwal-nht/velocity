import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Literal, Union, Set

import numpy as np
import pandas as pd
import torch
from pandas import DataFrame
from torch.utils.data import Dataset

from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_factory import \
    FeatureExtractorFactory
from utils.logging_utils import get_logger


@dataclass
class VideoData:
    type: str
    features: torch.Tensor
    labels: torch.Tensor
    movement: str
    name: str
    source: str
    start_frames: List[int]
    bboxes: Optional[torch.Tensor]
    coms: Optional[torch.Tensor]
    fps: int


@dataclass
class MovementFrameData:
    features: torch.Tensor
    labels: torch.Tensor
    name: Union[str, List[str]]
    frame_idx: Union[int, List[int]]
    bboxes: torch.Tensor
    coms: Union[torch.Tensor, float]
    fps: int
    movement_id: Union[int, torch.Tensor]


def frame_data_collate_fn(batch: List[MovementFrameData]):
    features = torch.stack([frame_data.features for frame_data in batch])
    labels = torch.stack([frame_data.labels for frame_data in batch])
    names = [frame_data.name for frame_data in batch]
    frame_idxs = torch.stack([frame_data.frame_idx for frame_data in batch]) if isinstance(batch[0].frame_idx,
                                                                                           torch.Tensor) else torch.tensor(
        [frame_data.frame_idx for frame_data in batch])
    bboxes = [frame_data.bboxes for frame_data in batch]
    bboxes = torch.stack(bboxes) if all([bbox is not None for bbox in bboxes]) else None
    coms = [frame_data.coms for frame_data in batch]
    coms = torch.stack(coms) if all([com is not None for com in coms]) else None
    fps = [frame_data.fps for frame_data in batch]
    movement_ids = torch.tensor([frame_data.movement_id for frame_data in batch], dtype=torch.long)
    return MovementFrameData(features=features, labels=labels, name=names, frame_idx=frame_idxs, bboxes=bboxes,
                             coms=coms, fps=fps, movement_id=movement_ids)


class MovementPoseDataset(Dataset):
    def __init__(self, data_path: str, metadata: pd.DataFrame, window_size: int, stride: int,
                 feature_extractor_cfg: Dict[str, Any],
                 label_strategy: Literal["first", "last", "middle", "all"],
                 label_idx_mapping: Optional[Dict[int, int]] = None, start_idx: int = 0,
                 movement_mapping: Optional[Dict[str, int]] = None):
        self._logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)
        self._window_size = window_size
        self._stride = stride
        self._label_strategy = label_strategy

        self._feature_extractor = FeatureExtractorFactory.create(feature_extractor_cfg)

        self._vids_data, self._vid_start_idx, self._n_windows, unique_movements = self._read_data(
            data_path, metadata, stride, window_size, label_idx_mapping=label_idx_mapping, start_idx=start_idx)
        self.movement_mapping = movement_mapping if movement_mapping is not None else {movement: i for i, movement in
                                                                                       enumerate(sorted(
                                                                                            list(unique_movements)))}
        self._vid_names = [vid_data.name for vid_data in self._vids_data]

    def __len__(self):
        return self._n_windows

    def __getitem__(self, idx):
        vid_idx = np.searchsorted(self._vid_start_idx, idx, side='right') - 1
        vid_data = self._vids_data[vid_idx]

        seq_start_frame = vid_data.start_frames[idx - self._vid_start_idx[vid_idx]]
        arrs_start_idx = seq_start_frame - vid_data.start_frames[0]
        features = vid_data.features[arrs_start_idx:arrs_start_idx + self._window_size]
        labels = vid_data.labels[arrs_start_idx:arrs_start_idx + self._window_size]
        bboxes = vid_data.bboxes[
            arrs_start_idx:arrs_start_idx + self._window_size] if vid_data.bboxes is not None else None
        coms = vid_data.coms[arrs_start_idx:arrs_start_idx + self._window_size] if vid_data.coms is not None else None

        frame_idx, labels, coms, bboxes = self._get_vars_by_labeling_strategy(labels, seq_start_frame, coms=coms,
                                                                              bboxes=bboxes)
        return MovementFrameData(features=features, labels=labels, name=vid_data.name, frame_idx=frame_idx,
                                 bboxes=bboxes, coms=coms, fps=vid_data.fps,
                                 movement_id=self.movement_mapping[vid_data.movement])

    def get_vid_metadata(self, vid_name: str) -> Tuple[str, str, str, int]:
        vid_idx = self._vid_names.index(vid_name)
        return self._vids_data[vid_idx].type, self._vids_data[vid_idx].movement, self._vids_data[vid_idx].source, \
            self._vids_data[vid_idx].fps

    def get_vids_metadata(self) -> pd.DataFrame:
        return pd.DataFrame({"vid_name": self._vid_names,
                             "movement": [vid_data.movement for vid_data in self._vids_data],
                             "source": [vid_data.source for vid_data in self._vids_data],
                             "fps": [vid_data.fps for vid_data in self._vids_data]})

    def _get_vars_by_labeling_strategy(self, labels: torch.Tensor, seq_start_frame: int, coms: torch.Tensor,
                                       bboxes: torch.Tensor) -> Tuple[
        Union[int, torch.Tensor], Union[int, torch.Tensor], Union[int, torch.Tensor], Union[int, torch.Tensor]]:
        if self._label_strategy == "first":
            frame_idx = seq_start_frame
            labels = labels[0]
            coms = coms[0]
            bboxes = bboxes[0]
        elif self._label_strategy == "last":
            frame_idx = seq_start_frame + self._window_size
            labels = labels[-1]
            coms = coms[-1]
            bboxes = bboxes[-1]
        elif self._label_strategy == "middle":
            frame_idx = torch.tensor(seq_start_frame + self._window_size // 2)
            labels = labels[self._window_size // 2]
            coms = coms[self._window_size // 2]
            bboxes = bboxes[self._window_size // 2]
        elif self._label_strategy == "all":
            frame_idx = torch.arange(seq_start_frame, seq_start_frame + self._window_size, dtype=torch.long)
        else:
            raise ValueError(f"Unknown label strategy {self._label_strategy}")
        return frame_idx, labels, coms, bboxes

    def _read_data(self, data_path: str, metadata: DataFrame, stride: int, window_size: int,
                   label_idx_mapping: Optional[Dict[int, int]], start_idx: int) -> Tuple[
        List[VideoData], List[int], int, Set[str]]:
        data_path = Path(data_path)
        vid_start_idx = []
        vids_data = []
        n_windows = 0
        unique_movements = set()

        for vid_name, vid_metadata in metadata.iterrows():
            vid_data_path = data_path / vid_metadata["source"] / f"rack{vid_metadata['rack_id']}" / f"{vid_name}.pkl" if \
                vid_metadata["rack_id"] != -1 else data_path / vid_metadata["source"] / f"{vid_name}.pkl"
            if not vid_data_path.exists():
                self._logger.warning(f"Video {vid_name} not found at {vid_data_path}")
                continue
            with vid_data_path.open("rb") as f:
                vid_data = pickle.load(f)
            if label_idx_mapping is not None:
                vid_data["labels"] = [label_idx_mapping[label] for label in vid_data["labels"]]
            vid_type = vid_metadata.get("type", "system") if not pd.isna(vid_metadata.get("type")) else "system"
            vids_data.append(VideoData(type=vid_type, features=torch.tensor(
                self._feature_extractor.extract(np.array(vid_data["skeletons"][start_idx:], dtype=np.float32),
                                                frame_width=vid_data.get("frame_width"),
                                                frame_height=vid_data.get("frame_height")), dtype=torch.float),
                                       labels=torch.tensor(vid_data["labels"][start_idx:], dtype=torch.long),
                                       movement=vid_metadata["movement"],
                                       name=vid_name,
                                       source=vid_metadata["source"],
                                       start_frames=list(
                                           range(start_idx, len(vid_data["skeletons"]) - window_size + 1, stride)),
                                       bboxes=torch.tensor(vid_data["bboxes"][start_idx:],
                                                           dtype=torch.float) if vid_data.get(
                                           "bboxes") is not None else None,
                                       coms=torch.tensor(vid_data["coms"][start_idx:],
                                                         dtype=torch.float) if vid_data.get(
                                           "coms") is not None else None,
                                       fps=vid_data["fps"]) if vid_data.get("fps") is not None else None)
            vid_start_idx.append(n_windows)
            n_windows += len(vids_data[-1].start_frames)
            unique_movements.add(vid_metadata["movement"])
        return vids_data, vid_start_idx, n_windows, unique_movements

    @property
    def movement_ids(self) -> List[int]:
        return sorted(list(self.movement_mapping.values()))
