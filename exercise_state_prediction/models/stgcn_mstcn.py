from typing import Dict, Any, Optional, List

import torch
from torch import nn
from torch.nn import ModuleList

from exercise_state_prediction.models.modules.mstcn import MSTCN
from exercise_state_prediction.models.modules.stgcn_backbone import StgcnBackbone


class StgcnMstcn(nn.Module):
    def __init__(self, stgcn_cfg: Dict[str, Any], mstcn_cfg: Dict[str, Any], calc_loss_for_all_stages: bool,
                 agg_with_conv: bool,
                 middle_layers_sizes: Optional[List[int]] = None, movement_types: Optional[List[str]] = None,
                 agg_per_movement: bool = False, agg_after_mid: bool = False):
        super(StgcnMstcn, self).__init__()
        self._stgcn = StgcnBackbone(**stgcn_cfg)
        self._mstcn = MSTCN(**mstcn_cfg)
        self._calc_loss_for_all_stages = calc_loss_for_all_stages
        self._agg_per_movement = agg_per_movement
        self._agg_after_mid = agg_after_mid
        if agg_with_conv:
            if agg_per_movement:
                self._agg_conv = {}
                for movement in movement_types:
                    self._agg_conv[movement] = nn.Conv1d(in_channels=self._stgcn.A.shape[1], out_channels=1, kernel_size=1, bias=False)
                    self.add_module(f"agg_conv_{movement}", self._agg_conv[movement])
            else:
                self._agg_conv = nn.Conv1d(in_channels=self._stgcn.A.shape[1], out_channels=1, kernel_size=1, bias=False)
        else:
            self._agg_conv = None
        if middle_layers_sizes is not None:
            if agg_per_movement:
                self._middle_layers = {}
                for movement in movement_types:
                    self._middle_layers[movement] = self._create_middle_layers(middle_layers_sizes)
                    self.add_module(f"middle_layers_{movement}", self._middle_layers[movement])
            else:
                self._middle_layers = self._create_middle_layers(middle_layers_sizes)
        else:
            self._middle_layers = None

    @staticmethod
    def _create_middle_layers(middle_layers_sizes: List[int]) -> nn.Sequential:
        middle_layers_for_movement = nn.Sequential()
        for i in range(len(middle_layers_sizes) - 1):
            middle_layers_for_movement.append(
                nn.Linear(in_features=middle_layers_sizes[i], out_features=middle_layers_sizes[i + 1]))
            middle_layers_for_movement.append(nn.ReLU())
        return middle_layers_for_movement

    def forward(self, x, movement: Optional[torch.Tensor] = None):
        x = self._stgcn(x)
        if self._middle_layers is not None and self._agg_after_mid:
            x = self._apply_mid_layers(x)
        if self._agg_conv is not None:
            x = self._agg_conv(x.view(-1, x.size(3), 1)).view(x.size(0), x.size(1), x.size(2))
        else:
            # global pooling
            x = x.mean(dim=3)
        if self._middle_layers is not None and not self._agg_after_mid:
            x = self._apply_mid_layers(x)
        mask = torch.ones_like(x)
        x = self._mstcn(x, mask=mask)
        outs_per_stage = x.permute((1, 0, 3, 2)).contiguous()
        # out = x[-1].permute((0, 2, 1)).contiguous()
        outs_last_stage = outs_per_stage[:, -1]
        if self._calc_loss_for_all_stages:
            return outs_last_stage, outs_per_stage
        else:
            return outs_last_stage, outs_last_stage

    def _apply_mid_layers(self, x) -> Any:
        orig_size = x.size()
        permuted_dims = [i for i in range(len(orig_size)) if i != 1] + [1]
        x = self._middle_layers(x.permute(*permuted_dims).contiguous().view(-1, orig_size[1]).contiguous()).view(*orig_size)
        return x
