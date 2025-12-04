import json
import random
from pathlib import Path
from typing import Dict, Any, Union, Literal, Optional, List, Tuple

import pandas as pd
import yaml
from torch.utils.data import DataLoader

from exercise_state_prediction.data_loaders.datasets.movement_pose_dataset import MovementPoseDataset, \
    frame_data_collate_fn
from exercise_state_prediction.data_loaders.datasets.subset_passthrough import SubsetPassthrough


class DataLoaderFactory:
    @classmethod
    def create_train_data_loaders(cls, cfg: Dict[str, Any], output_path: Path,
                                  label_idx_mapping: Optional[Dict[int, int]] = None):
        metadata = pd.read_csv(Path(cfg["data_path"]) / "metadata.csv", index_col="vid_name")
        metadata["type"] = metadata["type"].fillna("system")

        train_data_loader, train_source_support, train_movement_support, train_videos = cls._create_data_loader(cfg=cfg,
                                                                                                                metadata=metadata,
                                                                                                                phase="train",
                                                                                                                label_idx_mapping=label_idx_mapping,
                                                                                                                movement_mapping=None)
        movement_mapping = train_data_loader.dataset.movement_mapping
        val_data_loader, val_source_support, val_movement_support, val_videos = cls._create_data_loader(cfg=cfg,
                                                                                                        metadata=metadata,
                                                                                                        phase="val",
                                                                                                        label_idx_mapping=label_idx_mapping,
                                                                                                        movement_mapping=movement_mapping)

        data_split = {"train": train_videos, "val": val_videos}
        source_support = pd.DataFrame.from_dict({"train": train_source_support, "val": val_source_support},
                                                orient="index")
        movement_support = pd.DataFrame.from_dict({"train": train_movement_support, "val": val_movement_support},
                                                  orient="index")
        cls._dump_artifacts(movement_support=movement_support, output_path=output_path, source_support=source_support,
                            split=data_split, split_file_name="data_split.json", movement_mapping=movement_mapping)

        return train_data_loader, val_data_loader, train_data_loader.dataset.movement_ids

    @classmethod
    def create_test_data_loader(cls, cfg: Dict[str, Any], output_path: Path,
                                label_idx_mapping: Optional[Dict[int, int]] = None,
                                movement_mapping_path: Optional[str] = None) -> Tuple[DataLoader, List[int]]:
        metadata = pd.read_csv(Path(cfg["data_path"]) / "metadata.csv", index_col="vid_name")
        metadata["type"] = metadata["type"].fillna("system")
        movement_mapping = yaml.load(Path(movement_mapping_path).open("r"),
                                     Loader=yaml.FullLoader) if movement_mapping_path is not None else None
        data_loader, source_support, movement_support, test_videos = cls._create_data_loader(cfg=cfg, metadata=metadata,
                                                                                             phase="test",
                                                                                             label_idx_mapping=label_idx_mapping,
                                                                                             movement_mapping=movement_mapping)
        cls._dump_artifacts(movement_support=movement_support, output_path=output_path, source_support=source_support,
                            split=test_videos, split_file_name="test_videos.json", movement_mapping=movement_mapping)
        return data_loader, data_loader.dataset.movement_ids

    @classmethod
    def _dump_artifacts(cls, movement_support: Union[pd.DataFrame, pd.Series], output_path: Path,
                        source_support: Union[pd.DataFrame, pd.Series],
                        split: Union[Dict[str, List[str]], List[str]], split_file_name: str,
                        movement_mapping: Optional[Dict[str, int]]):
        with open(output_path / split_file_name, "w") as f:
            json.dump(split, f)
        source_support.to_csv(output_path / "source_support.csv")
        movement_support.to_csv(output_path / "movement_support.csv")
        if movement_mapping is not None:
            yaml.dump(movement_mapping, (output_path / "movement_mapping.yaml").open("w"))

    @classmethod
    def _create_data_loader(cls, cfg: Dict[str, Any], metadata: pd.DataFrame, phase: Literal["train", "val", "test"],
                            label_idx_mapping: Optional[Dict[int, int]], movement_mapping: Optional[Dict[str, int]]) -> \
            Tuple[DataLoader, pd.Series, pd.Series, List[str]]:
        sources_per_phase = cfg["sources_per_phase"]
        movements_per_phase = cfg["movements_per_phase"]
        types_per_phase = cfg["types_per_phase"]
        metadata_for_phase = metadata.loc[
            (metadata["split"] == phase) & (metadata["source"].isin(sources_per_phase[phase])) & (
                metadata["movement"].isin(movements_per_phase[phase])) & (
                metadata["type"].isin(types_per_phase[phase]))]

        dataset = MovementPoseDataset(data_path=cfg["data_path"], metadata=metadata_for_phase,
                                      window_size=cfg["window_size"], stride=cfg["stride"],
                                      label_strategy=cfg["label_strategy"],
                                      feature_extractor_cfg=cfg["feature_extractors"][phase],
                                      label_idx_mapping=label_idx_mapping,
                                      start_idx=cfg.get("start_idx_per_phase", {}).get(phase, 0),
                                      movement_mapping=movement_mapping)
        if cfg.get("subset_size") is not None:
            indices = random.sample(range(len(dataset)), cfg["subset_size"])
            dataset = SubsetPassthrough(dataset, indices)
        data_loader = DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=phase == "train",
            collate_fn=frame_data_collate_fn
        )
        vids_metadata = dataset.get_vids_metadata()
        videos_for_phase = vids_metadata["vid_name"].tolist()
        source_support_for_phase = vids_metadata["source"].value_counts()
        movement_support_for_phase = vids_metadata["movement"].value_counts()
        # support_for_phase
        return data_loader, source_support_for_phase, movement_support_for_phase, videos_for_phase
