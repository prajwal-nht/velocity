from typing import List, Dict, Optional, Any

import torch


class OutputAggregatorMean:
    def __init__(self, idxs_to_use: Optional[List[int]] = None):
        self._idxs_to_use = idxs_to_use

    def agg(self, outputs: torch.Tensor, vid_names: List[str], frame_idxs: torch.Tensor,
            additional_vars: Optional[Dict[str, torch.Tensor]] = None):
        outputs_sum: Dict[str, Dict[int, float]] = {}
        n_outputs: Dict[str, Dict[int, int]] = {}
        additional_var_per_vid: Dict[str, Dict[str, Dict[int, Any]]] = {}


        for i_vid, (vid_name, frame_idxs_for_seq, outputs_for_seq) in enumerate(zip(vid_names, frame_idxs.tolist(),
                                                                                 outputs)) :
            for i_seq, (frame_idx, outputs_for_frame) in enumerate(zip(frame_idxs_for_seq, outputs_for_seq)):
                if self._idxs_to_use is not None and i_seq not in self._idxs_to_use:
                    continue
                outputs_sum[vid_name][frame_idx] = outputs_sum.setdefault(vid_name, {}).get(frame_idx,
                                                                                            torch.zeros_like(
                                                                                                outputs_for_frame)) + outputs_for_frame
                n_outputs[vid_name][frame_idx] = n_outputs.setdefault(vid_name, {}).get(frame_idx, 0) + 1
                for var_name, var in additional_vars.items():
                    if frame_idx in additional_var_per_vid.setdefault(var_name, {}).setdefault(vid_name, {}):
                        assert torch.equal(additional_var_per_vid[var_name][vid_name][frame_idx], var[i_vid][i_seq])
                    else:
                        additional_var_per_vid[var_name][vid_name][frame_idx] = var[i_vid][i_seq]


        vid_names = []
        outputs_agg = []
        frame_idxs_agg = []
        vars_agg = {}
        for vid_name, n_outputs_per_frame in n_outputs.items():
            vid_names.append(vid_name)
            frame_idxs_for_vid = torch.tensor(list(n_outputs_per_frame.keys()))
            outputs_for_vid = torch.stack(list(outputs_sum[vid_name].values())) / torch.tensor(
                list(n_outputs_per_frame.values())).view(-1, 1)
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
