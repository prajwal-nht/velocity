from typing import Dict, Any, Optional, List

import torch
from torch import nn
from torch.nn import ModuleList

from exercise_state_prediction.models.modules.mstcn import MSTCN
from exercise_state_prediction.models.modules.stgcn_backbone import StgcnBackbone
from exercise_state_prediction.models.modules.temporal_self_attention import TemporalSelfAttention


class StgcnMstcn(nn.Module):
    def __init__(self, stgcn_cfg: Dict[str, Any], mstcn_cfg: Dict[str, Any], calc_loss_for_all_stages: bool,
                 agg_with_conv: bool,
                 middle_layers_sizes: Optional[List[int]] = None, movements: Optional[List[int]] = None,
                 agg_per_movement: bool = False, agg_after_mid: bool = False, use_movement_embedding: bool = False,
                 temporal_attention_cfg: Optional[Dict[str, Any]] = None):
        super(StgcnMstcn, self).__init__()
        self._stgcn = StgcnBackbone(**stgcn_cfg)
        self._mstcn = MSTCN(**mstcn_cfg)
        self._calc_loss_for_all_stages = calc_loss_for_all_stages
        self.agg_per_movement = agg_per_movement
        self._agg_after_mid = agg_after_mid
        self.use_movement_embedding = use_movement_embedding
        if agg_with_conv:
            if agg_per_movement:
                # self._agg_conv = {}
                self._agg_conv = nn.ModuleList([nn.Conv1d(in_channels=self._stgcn.A.shape[1], out_channels=1, kernel_size=1, bias=False) for _ in movements])
                # for movement in movements:
                #     self._agg_conv[movement] = nn.Conv1d(in_channels=self._stgcn.A.shape[1], out_channels=1, kernel_size=1, bias=False)
                #     self.add_module(f"agg_conv_{movement}", self._agg_conv[movement])
            else:
                self._agg_conv = nn.Conv1d(in_channels=self._stgcn.A.shape[1], out_channels=1, kernel_size=1, bias=False)
        else:
            self._agg_conv = None
        if middle_layers_sizes is not None:
            if agg_per_movement:
                self._middle_layers = ModuleList([self._create_middle_layers(middle_layers_sizes) for _ in movements])
                # self._middle_layers = {}
                # for movement in movements:
                #     self._middle_layers[movement] = self._create_middle_layers(middle_layers_sizes)
                #     self.add_module(f"middle_layers_{movement}", self._middle_layers[movement])
            else:
                self._middle_layers = self._create_middle_layers(middle_layers_sizes)
            self._mid_layers_out_size = middle_layers_sizes[-1]
        else:
            self._middle_layers = None
            self._mid_layers_out_size = None
        if use_movement_embedding:
            self._movement_embedding = nn.Embedding(num_embeddings=len(movements), embedding_dim=self._mid_layers_out_size)
        else:
            self._movement_embedding = None

        if temporal_attention_cfg is not None:
            self._temporal_attention = TemporalSelfAttention(**temporal_attention_cfg)
        else:
            self._temporal_attention = None

    @staticmethod
    def _create_middle_layers(middle_layers_sizes: List[int]) -> nn.Sequential:
        middle_layers_for_movement = nn.Sequential()
        for i in range(len(middle_layers_sizes) - 1):
            middle_layers_for_movement.append(
                nn.Linear(in_features=middle_layers_sizes[i], out_features=middle_layers_sizes[i + 1]))
            middle_layers_for_movement.append(nn.ReLU())
        return middle_layers_for_movement

    def forward(self, x, movements: Optional[torch.Tensor] = None):
        frame_conf = x[:, :, :, 2].mean(dim=2)
        x = self._stgcn(x)
        if self._middle_layers is not None and self._agg_after_mid:
            x = self._apply_mid_layers(movements, x)
        if self._agg_conv is not None:
            x = self._apply_agg_conv(movements, x)
        else:
            # global pooling
            x = x.mean(dim=3)
        if self._middle_layers is not None and not self._agg_after_mid:
            x = self._apply_mid_layers(movements, x)
        if self._movement_embedding is not None:
            movement_embeddings = self._movement_embedding(movements)
            x += movement_embeddings.unsqueeze(2)
        if self._temporal_attention is not None:
            x, attention_weights = self._temporal_attention(x, frame_conf=frame_conf)
        mask = torch.ones_like(x)
        x = self._mstcn(x, mask=mask)
        outs_per_stage = x.permute((1, 0, 3, 2)).contiguous()
        # out = x[-1].permute((0, 2, 1)).contiguous()
        outs_last_stage = outs_per_stage[:, -1]
        if self._calc_loss_for_all_stages:
            return outs_last_stage, outs_per_stage
        else:
            return outs_last_stage, outs_last_stage

    def _apply_agg_conv(self, movements: Optional[torch.Tensor], x) -> Any:
        if self.agg_per_movement:
            agg_conv_out = x.new_zeros(x.size(0), x.size(1), x.size(2))
            for movement_id, agg_conv in enumerate(self._agg_conv):
                mask = movements == movement_id
                movement_idx = torch.nonzero(mask).squeeze(1)
                x_sub = x.index_select(0, movement_idx)
                out_sub = agg_conv(x_sub.view(-1, x_sub.size(3), 1)).view(x_sub.size(0), x_sub.size(1), x_sub.size(2))
                agg_conv_out.index_copy_(0, movement_idx, out_sub)
        else:
            agg_conv_out = self._agg_conv(x.view(-1, x.size(3), 1)).view(x.size(0), x.size(1), x.size(2))
        return agg_conv_out

    def _apply_mid_layers(self, movements: Optional[torch.Tensor], x) -> Any:
        if self.agg_per_movement:
            mid_layers_out_size = [size if i != 1 else self._mid_layers_out_size for i, size in enumerate(x.size())]
            mid_layers_out = x.new_zeros(mid_layers_out_size)
            for movement_id, mid_layers in enumerate(self._middle_layers):
                mask = movements == movement_id
                movement_idx = torch.nonzero(mask).squeeze(1)
                x_sub = x.index_select(0, movement_idx)
                out_sub = self._apply_given_mid_layers(mid_layers, x=x_sub)
                mid_layers_out.index_copy_(0, movement_idx, out_sub)
        else:
            mid_layers_out = self._apply_given_mid_layers(self._middle_layers, x=x)
        return mid_layers_out

    @staticmethod
    def _apply_given_mid_layers(middle_layers: nn.Module, x: torch.Tensor) -> Any:
        orig_size = x.size()
        permuted_dims = [i for i in range(len(orig_size)) if i != 1] + [1]
        x = middle_layers(x.permute(*permuted_dims).contiguous().view(-1, orig_size[1]).contiguous()).view(*orig_size)
        return x
