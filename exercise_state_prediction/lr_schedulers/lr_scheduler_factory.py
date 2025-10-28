from functools import partial
from typing import Dict, Any

import torch

LR_SCHEDULER_MAPPING = {"cosine": torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
                        "constant": partial(torch.optim.lr_scheduler.LambdaLR, lr_lambda=lambda x: 1) }

class LRSchedulerFactory:
    @staticmethod
    def create(cfg: Dict[str, Any], optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler._LRScheduler:
        scheduler_type = cfg.pop("type")
        if scheduler_type not in LR_SCHEDULER_MAPPING:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")
        scheduler = LR_SCHEDULER_MAPPING[scheduler_type](optimizer, **cfg)
        return scheduler
