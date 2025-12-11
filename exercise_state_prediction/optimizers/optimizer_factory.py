from typing import Any, Dict

from torch import nn, optim

OPTIMIZER_MAPPING = {"adam": optim.Adam, "sgd": optim.SGD}

class OptimizerFactory:
    @staticmethod
    def create_optimizer(cfg: Dict[str, Any], model: nn.Module):
        optimizer_type = cfg.pop("type")
        if optimizer_type not in OPTIMIZER_MAPPING:
            raise ValueError(f"Unknown optimizer type: {optimizer_type}")
        optimizer = OPTIMIZER_MAPPING[optimizer_type](model.parameters(), **cfg)
        return optimizer
