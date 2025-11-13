from typing import Dict, Any

import torch
from torch import nn

from exercise_state_prediction.models.modules.mstcn import MSTCN
from exercise_state_prediction.models.modules.stgcn_backbone import StgcnBackbone


class StgcnMstcn(nn.Module):
    def __init__(self, stgcn_cfg: Dict[str, Any], mstcn_cfg: Dict[str, Any]):
        super(StgcnMstcn, self).__init__()
        self.stgcn = StgcnBackbone(**stgcn_cfg)
        self.mstcn = MSTCN(**mstcn_cfg)

    def forward(self, x):
        x = self.stgcn(x)
        mask = torch.ones_like(x)
        x = self.mstcn(x, mask=mask)
        out = x[-1].permute((0, 2, 1)).contiguous()

        return out