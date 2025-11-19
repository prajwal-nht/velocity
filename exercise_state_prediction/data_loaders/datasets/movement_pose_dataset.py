import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Literal, Union

import numpy as np
import pandas as pd
import torch
from pandas import DataFrame
from torch.utils.data import Dataset

from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_factory import \
    FeatureExtractorFactory
from utils.logging_utils import get_logger


class MovementPoseDataset(Dataset):
    def __init__(self, data_path: str, metadata: pd.DataFrame, window_size: int, stride: int,
                 feature_extractor_cfg: Dict[str, Any],
                 label_strategy: Literal["first", "last", "middle", "all"],
                 label_idx_mapping: Optional[Dict[int, int]] = None):
        self._logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)
        self._window_size = window_size
        self._stride = stride
        self._label_strategy = label_strategy

        self._feature_extractor = FeatureExtractorFactory.create(feature_extractor_cfg)

        (self._vid_features, self._vid_labels, self._vid_movements, self._vid_names, self._vid_sources,
         self._vid_start_frames, self._vid_start_idx, self._n_windows) = self._read_data(
            data_path, metadata, stride, window_size, label_idx_mapping=label_idx_mapping)

    def __len__(self):
        return self._n_windows

    def __getitem__(self, idx):
        vid_idx = np.searchsorted(self._vid_start_idx, idx, side='right') - 1
        vid_name = self._vid_names[vid_idx]

        seq_start_frame = self._vid_start_frames[vid_idx][idx - self._vid_start_idx[vid_idx]]
        features = self._vid_features[vid_idx][seq_start_frame:seq_start_frame + self._window_size]
        labels = self._vid_labels[vid_idx][seq_start_frame:seq_start_frame + self._window_size]

        frame_idx, labels = self._get_labels_and_idxs(labels, seq_start_frame)

        return features, labels, vid_name, frame_idx

    def get_vid_metadata(self, vid_name: str) -> Tuple[str, str]:
        vid_idx = self._vid_names.index(vid_name)
        return self._vid_movements[vid_idx], self._vid_sources[vid_idx]

    def _get_labels_and_idxs(self, labels: torch.Tensor, seq_start_frame: int) -> Tuple[
        Union[int, torch.Tensor], Union[int, torch.Tensor]]:
        if self._label_strategy == "first":
            frame_idx = seq_start_frame
            labels = labels[0]

        elif self._label_strategy == "last":
            frame_idx = seq_start_frame + self._window_size
            labels = labels[-1]
        elif self._label_strategy == "middle":
            frame_idx = torch.tensor(seq_start_frame + self._window_size // 2)
            labels = labels[self._window_size // 2]
        elif self._label_strategy == "all":
            frame_idx = torch.arange(seq_start_frame, seq_start_frame + self._window_size, dtype=torch.long)
            labels = labels
        else:
            raise ValueError(f"Unknown label strategy {self._label_strategy}")
        return frame_idx, labels

    def _read_data(self, data_path: str, metadata: DataFrame, stride: int, window_size: int,
                   label_idx_mapping: Optional[Dict[int, int]]) -> Tuple[
        List[torch.Tensor], List[torch.Tensor], List[Any], List[Any], List[Any], List[Any], np.ndarray, int]:
        data_path = Path(data_path)
        vid_names = []
        vid_sources = []
        vid_movements = []
        vid_labels = []
        vid_features = []
        vid_start_frames = []
        vid_start_idx = []
        n_windows = 0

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
            vid_labels.append(torch.tensor(vid_data["labels"], dtype=torch.long))
            vid_features.append(torch.tensor(
                self._feature_extractor.extract(np.array(vid_data["skeletons"], dtype=np.float32), frame_width=vid_data["frame_width"],
                                                frame_height=vid_data["frame_height"]), dtype=torch.float))
            vid_names.append(vid_name)
            vid_sources.append(vid_metadata["source"])
            vid_movements.append(vid_metadata["movement"])
            vid_start_frames.append(list(range(0, len(vid_data["skeletons"]) - window_size + 1, stride)))
            vid_start_idx.append(n_windows)
            n_windows += len(vid_start_frames[-1])
        return vid_features, vid_labels, vid_movements, vid_names, vid_sources, vid_start_frames, np.array(
            vid_start_idx), n_windows
