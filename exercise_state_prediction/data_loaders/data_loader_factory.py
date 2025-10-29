import json
import logging
import random
from functools import partial
from pathlib import Path
from typing import Dict, Any, Union, Literal, Optional

import torch
from torch.utils.data import DataLoader

from exercise_state_prediction.data_loaders.datasets.exercise_data import ExerciseData, lstm_custom_collate_fn
from utils.logging_utils import get_logger


class DataLoaderFactory:
    @classmethod
    def create_train_data_loaders(cls, cfg: Dict[str, Any], debug=True, logger=None, label_idx_mapping: Optional[Dict[int, int]] = None):
        logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)
        with open(cfg["data_cache_path"], 'r') as f:
            data_cache = json.load(f)
        with open(cfg["data_split_path"], 'r') as f:
            data_split = json.load(f)
        if label_idx_mapping is not None:
            for vid, dict_for_vid in data_cache.items():
                dict_for_vid["labels"] = [label_idx_mapping[label] for label in dict_for_vid["labels"]]
        train_data_loader = cls._create_data_loader(cfg, data_cache, data_split, debug, logger, "train")
        val_data_loader = cls._create_data_loader(cfg, data_cache, data_split, debug, logger, "val")
        return train_data_loader, val_data_loader

    @classmethod
    def create_test_data_loader(cls, cfg: Dict[str, Any], debug=True, logger=None,) -> DataLoader:
        logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)
        with open(cfg["data_cache_path"], 'r') as f:
            data_cache = json.load(f)
        with open(cfg["data_split_path"], 'r') as f:
            data_split = json.load(f)
        data_loader = cls._create_data_loader(cfg, data_cache, data_split, debug, logger, phase="test")

        return data_loader

    @classmethod
    def _create_data_loader(cls, cfg: Dict[str, Any], data_cache, data_split, debug: bool,
                            logger: Union[logging.Logger, Any], phase: Literal["train", "val", "test"]) -> \
    DataLoader[Any]:
        is_train = phase == "train"
        files_from_split = [Path(f).name for f in data_split[phase]]
        cache_for_files = {k: v for k, v in data_cache.items() if k in files_from_split}
        assert len(cache_for_files) > 0, f"No files from split {phase} found in cache."
        if len(cache_for_files) < len(files_from_split):
            logger.warning(f"Not all files from split {phase} found in cache. Missing {len(files_from_split) - len(cache_for_files)} files.")
        dataset = ExerciseData(cache_for_files, window_size=cfg["window_size"], stride=cfg["stride"],
                               label_strategy=cfg["label_strategy"],
                               feature_extractor_cfg=cfg["feature_extractor"],
                               augmentations=None, is_train=is_train,
                               logger=logger, debug=debug, norm_features=cfg["norm_features"],)
        if cfg.get("subset_size") is not None:
            indices = random.sample(range(len(dataset)), cfg["subset_size"])
            dataset = torch.utils.data.Subset(dataset, indices)
        data_loader = DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=is_train,
            collate_fn=lstm_custom_collate_fn
        )
        return data_loader