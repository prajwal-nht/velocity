from typing import Any, Dict

import torch
from torch import nn

from models.bigru import ImprovedBiGRUModel


class ModelFactory:
    @staticmethod
    def create_model(cfg: Dict[str, Any], device: torch.device) -> nn.Module:
        state_dict_path = cfg.get("state_dict_path", None)
        model = ImprovedBiGRUModel(
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            num_classes=cfg["num_classes"]
        ).to(device)
        if state_dict_path is not None:
            state_dict = torch.load(state_dict_path, map_location=device)
            model.load_state_dict(state_dict)
        return model