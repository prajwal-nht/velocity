import json
import logging
import random
from functools import partial
from pathlib import Path
from typing import Dict, Any, Union, Literal, Optional, List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from exercise_state_prediction.data_loaders.datasets.exercise_data import ExerciseData, lstm_custom_collate_fn
from exercise_state_prediction.data_loaders.datasets.movement_pose_dataset import MovementPoseDataset
from exercise_state_prediction.data_loaders.datasets.subset_passthrough import SubsetPassthrough
from utils.logging_utils import get_logger


class DataLoaderFactory:
    @classmethod
    def create_train_data_loaders(cls, cfg: Dict[str, Any], debug=True, logger=None,
                                  label_idx_mapping: Optional[Dict[int, int]] = None):
        metadata = pd.read_csv(Path(cfg["data_path"]) / "metadata.csv", index_col="vid_name")

        train_data_loader = cls._create_data_loader(cfg=cfg, metadata=metadata, phase="train", label_idx_mapping=label_idx_mapping)
        val_data_loader = cls._create_data_loader(cfg=cfg, metadata=metadata, phase="val", label_idx_mapping=label_idx_mapping)
        return train_data_loader, val_data_loader

    @classmethod
    def create_test_data_loader(cls, cfg: Dict[str, Any], debug=True, logger=None, ) -> DataLoader:
        with open(cfg["data_cache_path"], 'r') as f:
            data_cache = json.load(f)
        with open(cfg["data_split_path"], 'r') as f:
            data_split = json.load(f)
        data_loader = cls._create_data_loader(cfg, data_cache, data_split, debug, phase="test")

        return data_loader

    @classmethod
    def _create_data_loader(cls, cfg: Dict[str, Any], metadata: pd.DataFrame, phase: Literal["train", "val", "test"],
                            label_idx_mapping: Optional[Dict[int, int]]) -> \
            DataLoader[Any]:
        sources_per_phase = cfg["sources_per_phase"]
        movements_per_phase = cfg["movements_per_phase"]
        metadata_for_phase = metadata.loc[
            (metadata["split"] == phase) & (metadata["source"].isin(sources_per_phase[phase])) & (
                metadata["movement"].isin(movements_per_phase[phase]))]
        dataset = MovementPoseDataset(data_path=cfg["data_path"], metadata=metadata_for_phase,
                                      window_size=cfg["window_size"], stride=cfg["stride"],
                                      label_strategy=cfg["label_strategy"],
                                      feature_extractor_cfg=cfg["feature_extractor"],
                                      label_idx_mapping=label_idx_mapping)
        if cfg.get("subset_size") is not None:
            indices = random.sample(range(len(dataset)), cfg["subset_size"])
            dataset = SubsetPassthrough(dataset, indices)
        data_loader = DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=phase == "train",
            collate_fn=lstm_custom_collate_fn
        )
        return data_loader
