from typing import List, Tuple, Dict

import numpy as np
import torch


class OutputAggregatorMean:
    def agg(self, outputs: torch.Tensor, vid_names: List[str], frame_idxs: torch.Tensor, labels: torch.Tensor):
        outputs_sum: Dict[str, Dict[int, float]] = {}
        n_outputs: Dict[str, Dict[int, int]] = {}
        labels_per_vid: Dict[str, Dict[int, int]] = {}

        for vid_name, frame_idxs_for_seq, outputs_for_seq, labels_for_seq in zip(vid_names, frame_idxs.tolist(),
                                                                                 outputs, labels.tolist()):
            for frame_idx, outputs_for_frame, label_for_frame in zip(frame_idxs_for_seq, outputs_for_seq,
                                                                     labels_for_seq):
                outputs_sum[vid_name][frame_idx] = outputs_sum.setdefault(vid_name, {}).get(frame_idx,
                                                                                            torch.zeros_like(
                                                                                                outputs_for_frame)) + outputs_for_frame
                n_outputs[vid_name][frame_idx] = n_outputs.setdefault(vid_name, {}).get(frame_idx, 0) + 1
                if frame_idx in labels_per_vid.setdefault(vid_name, {}):
                    assert labels_per_vid[vid_name][frame_idx] == label_for_frame
                else:
                    labels_per_vid[vid_name][frame_idx] = label_for_frame

        vid_names = []
        outputs_agg = []
        frame_idxs_agg = []
        labels_agg = []
        for vid_name, n_outputs_per_frame in n_outputs.items():
            vid_names.append(vid_name)
            frame_idxs_for_vid = torch.tensor(list(n_outputs_per_frame.keys()))
            outputs_for_vid = torch.stack(list(outputs_sum[vid_name].values())) / torch.tensor(
                list(n_outputs_per_frame.values())).view(-1, 1)
            labels_for_vid = torch.tensor(list(labels_per_vid[vid_name].values()))
            argsort = torch.argsort(frame_idxs_for_vid)
            frame_idxs_agg.append(frame_idxs_for_vid[argsort])
            outputs_agg.append(outputs_for_vid[argsort])
            labels_agg.append(labels_for_vid[argsort])

        return vid_names, outputs_agg, frame_idxs_agg, labels_agg
