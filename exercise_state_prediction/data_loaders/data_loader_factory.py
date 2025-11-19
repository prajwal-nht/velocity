import json
import logging
import os
import random
from functools import partial
from pathlib import Path
from typing import Dict, Any, Union, Literal, Optional, List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from exercise_state_prediction.data_loaders.datasets.exercise_data import lstm_custom_collate_fn
# from exercise_state_prediction.data_loaders.datasets.exercise_data import ExerciseData, lstm_custom_collate_fn
from exercise_state_prediction.data_loaders.datasets.movement_pose_dataset import MovementPoseDataset
from exercise_state_prediction.data_loaders.datasets.subset_passthrough import SubsetPassthrough
from train_pipeline.ExerciseData import ExerciseData
from utils.logging_utils import get_logger


class DataLoaderFactory:
    @classmethod
    def create_train_data_loaders(cls, cfg: Dict[str, Any], output_path: Path, label_idx_mapping: Optional[Dict[int, int]] = None):
        metadata = pd.read_csv(Path(cfg["data_path"]) / "metadata.csv", index_col="vid_name")

        train_data_loader, train_source_support,train_movement_support, train_videos = cls._create_data_loader(cfg=cfg, metadata=metadata, phase="train", label_idx_mapping=label_idx_mapping)
        val_data_loader, val_source_support, val_movement_support, val_videos = cls._create_data_loader(cfg=cfg, metadata=metadata, phase="val", label_idx_mapping=label_idx_mapping)

        data_split = {"train": train_videos, "val": val_videos}
        source_support = pd.DataFrame.from_dict({"train": train_source_support, "val": val_source_support}, orient="index")
        movement_support = pd.DataFrame.from_dict({"train": train_movement_support, "val": val_movement_support}, orient="index")
        cls._dump_artifacts(movement_support=movement_support, output_path=output_path, source_support=source_support,
                            split=data_split, split_file_name="data_split.json")

        return train_data_loader, val_data_loader

    @classmethod
    def create_test_data_loader(cls, cfg: Dict[str, Any], output_path: Path, label_idx_mapping: Optional[Dict[int, int]] = None) -> DataLoader:
        metadata = pd.read_csv(Path(cfg["data_path"]) / "metadata.csv", index_col="vid_name")
        data_loader, source_support, movement_support, test_videos = cls._create_data_loader(cfg=cfg, metadata=metadata, phase="test", label_idx_mapping=label_idx_mapping)
        cls._dump_artifacts(movement_support=movement_support, output_path=output_path, source_support=source_support, split=test_videos, split_file_name="test_videos.json")
        return data_loader

    @classmethod
    def _dump_artifacts(cls, movement_support: Union[pd.DataFrame, pd.Series], output_path: Path, source_support: Union[pd.DataFrame, pd.Series],
                        split: Union[Dict[str, List[str]], List[str]], split_file_name: str):
        with open(output_path / split_file_name, "w") as f:
            json.dump(split, f)
        source_support.to_csv(output_path / "source_support.csv")
        movement_support.to_csv(output_path / "movement_support.csv")

    @classmethod
    def _create_data_loader(cls, cfg: Dict[str, Any], metadata: pd.DataFrame, phase: Literal["train", "val", "test"],
                            label_idx_mapping: Optional[Dict[int, int]]) -> \
            Tuple[DataLoader, pd.Series, pd.Series, List[str]]:
        sources_per_phase = cfg["sources_per_phase"]
        movements_per_phase = cfg["movements_per_phase"]
        metadata_for_phase = metadata.loc[
            (metadata["split"] == phase) & (metadata["source"].isin(sources_per_phase[phase])) & (
                metadata["movement"].isin(movements_per_phase[phase]))]
        with open("/Users/daniel/experiments/1/data_cache.json", 'r') as f:
            data_cache = json.load(f)
        with open("/Users/daniel/data/splits/squat_split_filtered.json", 'r') as f:
            data_split = json.load(f)
        files_from_split = [Path(f).name for f in data_split[phase]]
        cache_for_files = {k: v for k, v in data_cache.items() if k in files_from_split}
        # dataset = ExerciseData(cache_for_files, window_size=cfg["window_size"], stride=cfg["stride"],
        #                        label_strategy=cfg["label_strategy"],
        #                        feature_extractor_cfg=cfg["feature_extractors"][phase],
        #                        augmentations=None, is_train=False,
        #                        logger=None, debug=True, norm_features=False, )
        # dataset = ExerciseData(dat)
        dataset = MovementPoseDataset(data_path=cfg["data_path"], metadata=metadata_for_phase,
                                      window_size=cfg["window_size"], stride=cfg["stride"],
                                      label_strategy=cfg["label_strategy"],
                                      feature_extractor_cfg=cfg["feature_extractors"][phase],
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
        videos_for_phase = metadata_for_phase.index.tolist()
        source_support_for_phase = metadata_for_phase["source"].value_counts()
        movement_support_for_phase = metadata_for_phase["movement"].value_counts()
        # support_for_phase
        return data_loader, source_support_for_phase, movement_support_for_phase, videos_for_phase
