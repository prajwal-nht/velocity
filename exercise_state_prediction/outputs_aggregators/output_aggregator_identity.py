from typing import List, Tuple, Dict

import numpy as np
import torch


class OutputAggregatorIdentity:
    def agg(self, outputs: torch.Tensor, vid_names: List[str], frame_idxs: torch.Tensor, labels: torch.Tensor):
        outputs_per_vid: Dict[str, Dict[int, torch.Tensor]] = {}
        labels_per_vid: Dict[str, Dict[int, int]] = {}

        for vid_name, frame_idx_for_seq, outputs_for_seq, label_for_seq in zip(vid_names, frame_idxs.tolist(),
                                                                                 outputs, labels.tolist()):
            outputs_per_vid.setdefault(vid_name, {})[frame_idx_for_seq] = outputs_for_seq
            labels_per_vid.setdefault(vid_name, {})[frame_idx_for_seq] = label_for_seq

        vid_names = []
        outputs_agg = []
        frame_idxs_agg = []
        labels_agg = []
        for vid_name, outputs_per_frame in outputs_per_vid.items():
            vid_names.append(vid_name)
            frame_idxs_for_vid = torch.tensor(list(outputs_per_frame.keys()))
            outputs_for_vid = torch.stack(list(outputs_per_frame.values()))
            labels_for_vid = torch.tensor(list(labels_per_vid[vid_name].values()))
            argsort = torch.argsort(frame_idxs_for_vid)
            frame_idxs_agg.append(frame_idxs_for_vid[argsort])
            outputs_agg.append(outputs_for_vid[argsort])
            labels_agg.append(labels_for_vid[argsort])

        return vid_names, outputs_agg, frame_idxs_agg, labels_agg
