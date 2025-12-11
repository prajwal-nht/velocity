from typing import Any, Dict, List

import torch
from torch import nn

from exercise_state_prediction.models.gru_pred_all_sequence import GRUPredAllSequence
from exercise_state_prediction.models.model_onnx import ModelOnnx
from exercise_state_prediction.models.model_trt import ModelTRT
from exercise_state_prediction.models.stgcn_mstcn import StgcnMstcn
from models.bigru import ImprovedBiGRUModel

MODEL_MAPPING = {
    "gru": ImprovedBiGRUModel,
    "gru_all_sequence": GRUPredAllSequence,
    "stgcn_mstcn": StgcnMstcn
}

class ModelFactory:
    @staticmethod
    def create_model(cfg: Dict[str, Any], device: torch.device, movements: List[str]) -> nn.Module:
        model_type = cfg.pop("type")
        if model_type == "onnx":
            return ModelOnnx(**cfg, use_gpu=device.type == "cuda")
        elif model_type == "trt":
            return ModelTRT(**cfg, use_gpu=True)
        if model_type not in MODEL_MAPPING:
            raise ValueError(f"Unknown model type: {model_type}")
        state_dict_path = cfg.pop("state_dict_path", None)
        cfg["movements"] = movements
        model = MODEL_MAPPING[model_type](**cfg).to(device)
        if state_dict_path is not None:
            state_dict = torch.load(state_dict_path, map_location=device)
            model.load_state_dict(state_dict)
        return model