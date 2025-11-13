from typing import Dict, Any

import torch
from torch import nn

from exercise_state_prediction.models.modules.mstcn import MSTCN
from exercise_state_prediction.models.modules.stgcn_backbone import StgcnBackbone


class StgcnMstcn(nn.Module):
    def __init__(self, stgcn_cfg: Dict[str, Any], mstcn_cfg: Dict[str, Any], calc_loss_for_all_stages: bool):
        super(StgcnMstcn, self).__init__()
        self._stgcn = StgcnBackbone(**stgcn_cfg)
        self._mstcn = MSTCN(**mstcn_cfg)
        self._calc_loss_for_all_stages = calc_loss_for_all_stages

    def forward(self, x):
        x = self._stgcn(x)
        mask = torch.ones_like(x)
        x = self._mstcn(x, mask=mask)
        outs_per_stage = x.permute((1, 0, 3, 2)).contiguous()
        # out = x[-1].permute((0, 2, 1)).contiguous()
        outs_last_stage = outs_per_stage[:,-1]
        if self._calc_loss_for_all_stages:
            return outs_last_stage, outs_per_stage
        else:
            return outs_last_stage, outs_last_stage