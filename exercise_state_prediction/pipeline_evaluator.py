from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import hydra
import pandas as pd
from omegaconf import OmegaConf
from sympy.physics.quantum import rep_expectation

from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy, Rep
from exercise_state_prediction.utils.hydra_utils import apply_overrides


class PipelineEvaluator:
    def __init__(self, cfg: Dict[str, Any]):
        self._postprocessor_cfg = cfg["postprocessor"]
        self._rep_sequence = cfg["rep_sequence"]
        self._test_results_path = Path(cfg["test_results_path"])
        self._movement = cfg["movement"]
        self._output_path = Path(cfg["output_path"])
        self._output_path.mkdir(parents=True, exist_ok=True)

    def run(self):
        n_videos = 0
        n_correct_rep_count = 0
        n_unmatched_target_reps_total = 0
        n_unmatched_pred_reps_total = 0
        length_diffs_all = []
        iou_all = []
        report_delay_all = []
        length_consistent_all = []
        metrics_per_vid = {}
        for postprocessor_input_file in self._test_results_path.rglob("postprocessor_input.csv"):
            preds_file = postprocessor_input_file.parent / "preds.csv"
            targets = pd.read_csv(preds_file, index_col=0)["target"]
            vid_name = postprocessor_input_file.parent.name
            postprocessor_input_df = pd.read_csv(postprocessor_input_file, index_col=0)
            fps = postprocessor_input_df["fps"].iloc[0]

            postprocessor = PostprocessorLegacy(self._postprocessor_cfg, self._movement)

            # Calculate time delta between frames based on FPS
            frame_duration = timedelta(seconds=1.0 / fps)
            target_reps = self._calc_target_reps(targets, frame_duration)

            rep_report_frames = []
            pred_reps = []
            for i_frame, row in postprocessor_input_df.iterrows():
                bbox = row[["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]].to_list()

                pred_reps = postprocessor.run(
                    tag=row["pred"],
                    fid=i_frame,
                    com=row["com_y"],
                    ts=(i_frame * frame_duration).total_seconds(),
                    bbox=bbox
                )
                for i_rep in range(len(rep_report_frames), len(pred_reps)):
                    rep_report_frames.append(i_frame)

            n_unmatched_pred_reps, n_unmatched_target_reps, reps_matches = self._match_reps(pred_reps,
                                                                                            rep_report_frames,
                                                                                            target_reps)

            vid_output_path = self._output_path / vid_name
            vid_output_path.mkdir(parents=True, exist_ok=True)
            reps_df = pd.DataFrame(reps_matches)
            reps_df.to_csv(vid_output_path / "reps.csv", index=False, float_format="%.2f")

            reps_matched = reps_df.loc[reps_df["iou"] > 0]
            length_diffs = reps_matched[[col for col in reps_df.columns if col.startswith("length_diff_")]]
            length_diffs_all.append(length_diffs)
            length_consistent = reps_matched[[col for col in reps_df.columns if col.startswith("length_consistent_")]]
            length_consistent_all.append(length_consistent)
            iou_all.append(reps_matched["iou"])
            reps_reported = reps_df.loc[reps_df["report_delay"].notnull()]
            report_delay_all.append(reps_reported["report_delay"])

            metrics = pd.Series({
                "n_target_reps": len(target_reps),
                "n_pred_reps": len(pred_reps),
                "n_unmatched_target_reps": n_unmatched_target_reps,
                "n_unmatched_pred_reps": n_unmatched_pred_reps,
                "iou": reps_matched["iou"].mean(),
                "report_delay": reps_reported["report_delay"].astype(float).abs().mean()
            })
            metrics = pd.concat([metrics, length_diffs.abs().mean(), length_consistent.astype(float).mean()])
            metrics_per_vid[vid_name] = metrics.copy()
            metrics.to_csv(vid_output_path / "metrics.csv", float_format="%.2f")

            n_videos += 1
            if len(target_reps) == len(pred_reps):
                n_correct_rep_count += 1
            n_unmatched_target_reps_total += n_unmatched_target_reps
            n_unmatched_pred_reps_total += n_unmatched_pred_reps

        metrics = pd.Series({"%correct_rep_count": n_correct_rep_count / n_videos,
                             "unmatched_target_reps": n_unmatched_target_reps_total / n_videos,
                             "unmatched_pred_reps": n_unmatched_pred_reps_total / n_videos,
                             "iou": pd.concat(iou_all).mean(),
                             "report_delay": pd.concat(report_delay_all).astype(float).abs().mean()})
        metrics = pd.concat(
            [metrics, pd.concat(length_diffs_all).abs().mean(), pd.concat(length_consistent_all).astype(float).mean()])
        metrics.to_csv(self._output_path / "metrics.csv", float_format="%.2f")

        metrics_per_vid = pd.DataFrame.from_dict(metrics_per_vid, orient="index")
        metrics_per_vid.to_csv(self._output_path / "metrics_per_vid.csv", float_format="%.2f")

    def _match_reps(self, pred_reps: List[Rep], rep_report_frames: List[Any], target_reps: List[Rep]) -> Tuple[
        List[Any], int, int]:
        i_next_pred_rep = 0
        n_unmatched_target_reps = 0
        i_rep_report = 0
        reps_matches = []
        target_rep_prev = None
        pred_rep_prev = None
        for i_target_rep, target_rep in enumerate(target_reps):
            if i_rep_report < len(rep_report_frames):
                rep_report_frame = rep_report_frames[i_rep_report]
                i_rep_report += 1
            else:
                rep_report_frame = None
            if i_next_pred_rep < len(pred_reps):
                pred_rep = pred_reps[i_next_pred_rep]
                rep_intersection = min(target_rep.boundaries[1], pred_rep.boundaries[1]) - max(
                    target_rep.boundaries[0], pred_rep.boundaries[0]) + 1
                if rep_intersection > 0:
                    self._add_matched_rep(pred_rep, rep_intersection, rep_report_frame, reps_matches, target_rep,
                                          target_rep_prev=target_rep_prev, pred_rep_prev=pred_rep_prev)

                    i_next_pred_rep += 1
                    target_rep_prev = target_rep
                    pred_rep_prev = pred_rep
                else:
                    self._add_unmatched_target_rep(reps_matches, target_rep, rep_report_frame=rep_report_frame)
                    n_unmatched_target_reps += 1
                    target_rep_prev = None
                    pred_rep_prev = None
            else:
                self._add_unmatched_target_rep(reps_matches, target_rep, rep_report_frame=rep_report_frame)
                n_unmatched_target_reps += 1
                target_rep_prev = None
                pred_rep_prev = None

        n_unmatched_pred_reps = 0
        if i_next_pred_rep < len(pred_reps):
            for i_pred_rep in range(i_next_pred_rep, len(pred_reps)):
                self._add_unmatched_pred_rep(i_pred_rep, reps_matches, pred_reps)
                n_unmatched_pred_reps += 1
        return n_unmatched_pred_reps, n_unmatched_target_reps, reps_matches

    def _add_matched_rep(self, pred_rep: Rep, rep_intersection: int, rep_report_frame, reps_matches: List[Any],
                         target_rep: Rep, pred_rep_prev: Optional[Rep], target_rep_prev: Optional[Rep]):
        rep_union = max(target_rep.boundaries[1], pred_rep.boundaries[1]) - min(
            target_rep.boundaries[0], pred_rep.boundaries[0]) + 1
        iou = rep_intersection / rep_union
        match_dict = {"target_start": target_rep.boundaries[0], "target_end": target_rep.boundaries[1],
                      "pred_start": pred_rep.boundaries[0], "pred_end": pred_rep.boundaries[1],
                      "iou": iou,
                      "report_delay": rep_report_frame - target_rep.boundaries[
                          1] if rep_report_frame is not None else None}
        for label in self._rep_sequence:
            match_dict[f"target_length_{label}"] = pred_rep.n_frames[label]
            match_dict[f"pred_length_{label}"] = pred_rep.n_frames[label]
            match_dict[f"length_diff_{label}"] = pred_rep.n_frames[label] - target_rep.n_frames[label]
            if pred_rep_prev is not None and target_rep_prev is not None:
                target_rep_quicker = target_rep.n_frames[label] < target_rep_prev.n_frames[label]
                pred_rep_quicker = pred_rep.n_frames[label] < pred_rep_prev.n_frames[label]
                match_dict[f"length_consistent_{label}"] = target_rep_quicker == pred_rep_quicker
            else:
                match_dict[f"length_consistent_{label}"] = None
        reps_matches.append(match_dict)

    @staticmethod
    def _add_unmatched_pred_rep(i_pred_rep: int, matching_reps: List[Any], pred_reps: List[Rep]):
        match_dict = {"target_start": None, "target_end": None,
                      "pred_start": pred_reps[i_pred_rep].boundaries[0],
                      "pred_end": pred_reps[i_pred_rep].boundaries[1], "iou": 0}
        for label, n_frames in pred_reps[i_pred_rep].n_frames.items():
            match_dict[f"length_diff_{label}"] = 0
            match_dict[f"length_consistent_{label}"] = None
        matching_reps.append(match_dict)

    @staticmethod
    def _add_unmatched_target_rep(matching_reps: List[Any], target_rep: Rep, rep_report_frame: Optional[int]):
        match_dict = {"target_start": target_rep.boundaries[0], "target_end": target_rep.boundaries[1],
                      "pred_start": None, "pred_end": None, "iou": 0,
                      "report_delay": rep_report_frame - target_rep.boundaries[
                          1] if rep_report_frame is not None else None}
        for label, n_frames in target_rep.n_frames.items():
            match_dict[f"target_length_{label}"] = n_frames
            match_dict[f"pred_length_{label}"] = 0
            match_dict[f"length_diff_{label}"] = 0
        matching_reps.append(match_dict)

    def _calc_target_reps(self, targets: pd.Series, frame_duration: timedelta) -> List[Rep]:
        label_cur = None
        # label_next = self._rep_sequence[0]
        i_label_next = 0
        reps = []
        seq_start_idx = None
        n_frames_per_label = {}
        rep_start_frame = None
        for i_frame, target in targets.items():
            if target != label_cur:
                if label_cur is not None:
                    n_frames_per_label[label_cur] = i_frame - seq_start_idx
                    if i_label_next == 0:
                        rep = Rep(boundaries=(rep_start_frame, i_frame - 1), n_frames=n_frames_per_label,
                                  times={label: (frame_duration * n_frames).total_seconds() for label, n_frames in
                                         n_frames_per_label.items()},
                                  velocities={})
                        reps.append(rep)
                        n_frames_per_label = {}
                if target == self._rep_sequence[i_label_next]:
                    seq_start_idx = i_frame
                    label_cur = target
                    if i_label_next == 0:
                        rep_start_frame = seq_start_idx
                    if i_label_next < len(self._rep_sequence) - 1:
                        i_label_next += 1
                    else:
                        i_label_next = 0
                else:
                    seq_start_idx = None
                    label_cur = None

        return reps


@hydra.main(config_path="cfg", config_name="pipeline_evaluator")
def main(cfg):
    evaluator = PipelineEvaluator(OmegaConf.to_container(cfg, resolve=True))
    evaluator.run()


if __name__ == "__main__":
    apply_overrides()
    main()
