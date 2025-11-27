from typing import List, Dict, Optional, Any

import torch


class OutputAggregatorIdentity:
    def agg(self, outputs: torch.Tensor, vid_names: List[str], frame_idxs: torch.Tensor,
            additional_vars: Optional[Dict[str, torch.Tensor]] = None):
        outputs_per_vid: Dict[str, Dict[int, torch.Tensor]] = {}
        additional_vars = additional_vars or {}
        additional_var_per_vid: Dict[str, Dict[str, Dict[int, Any]]] = {}

        for i, (vid_name, frame_idx_for_seq, outputs_for_seq) in enumerate(zip(vid_names, frame_idxs.tolist(), outputs,
                                                                               )):
            outputs_per_vid.setdefault(vid_name, {})[frame_idx_for_seq] = outputs_for_seq
            for var_name, var in additional_vars.items():
                additional_var_per_vid.setdefault(var_name, {}).setdefault(vid_name, {})[frame_idx_for_seq] = var[i]

        vid_names = []
        outputs_agg = []
        frame_idxs_agg = []
        vars_agg = {}
        for vid_name, outputs_per_frame in outputs_per_vid.items():
            vid_names.append(vid_name)
            frame_idxs_for_vid = torch.tensor(list(outputs_per_frame.keys()))
            outputs_for_vid = torch.stack(list(outputs_per_frame.values()))
            vars_for_vid = {
                var_name: torch.stack(list(additional_var_per_vid[var_name][vid_name].values())) if isinstance(
                    list(additional_var_per_vid[var_name][vid_name].values())[0], torch.Tensor) else torch.tensor(
                    list(additional_var_per_vid[var_name][vid_name].values())) for var_name in additional_vars}
            argsort = torch.argsort(frame_idxs_for_vid)
            frame_idxs_agg.append(frame_idxs_for_vid[argsort])
            outputs_agg.append(outputs_for_vid[argsort])
            for var_name, var in vars_for_vid.items():
                vars_agg.setdefault(var_name, []).append(var[argsort])

        return vid_names, outputs_agg, frame_idxs_agg, vars_agg
