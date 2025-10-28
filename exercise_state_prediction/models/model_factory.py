from typing import Any, Dict

import torch
from torch import nn

from models.bigru import ImprovedBiGRUModel

MODEL_MAPPING = {
    "gru": ImprovedBiGRUModel
}

class ModelFactory:
    @staticmethod
    def create_model(cfg: Dict[str, Any], device: torch.device) -> nn.Module:
        model_type = cfg.pop("type")
        if model_type not in MODEL_MAPPING:
            raise ValueError(f"Unknown model type: {model_type}")
        model = MODEL_MAPPING[model_type](**cfg).to(device)
        state_dict_path = cfg.get("state_dict_path", None)
        if state_dict_path is not None:
            state_dict = torch.load(state_dict_path, map_location=device)
            model.load_state_dict(state_dict)
        return model