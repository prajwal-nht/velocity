from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import hydra
import pandas as pd
from omegaconf import OmegaConf
from sympy.physics.quantum import rep_expectation

from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy, Rep
from exercise_state_prediction.utils.hydra_utils import apply_overrides


class PipelineEvaluator:
    def __init__(self, cfg: Dict[str, Any]):
        self._videos_to_ignore = cfg.get("videos_to_ignore", None)
        self._videos = cfg.get("videos", None)
        self._postprocessor_cfg = cfg["postprocessor"]
        self._rep_sequence = cfg["rep_sequence"]
        self._test_results_path = Path(cfg["test_results_path"])
        self._movement = cfg["movement"]
        self._output_path = Path(cfg["output_path"])
        self._output_path.mkdir(parents=True, exist_ok=True)

    def run(self):
        (acceleration_diffs_collected, iou_collected, length_consistent_collected, length_diffs_collected,
         n_correct_rep_count, n_pred_reps_total, n_target_reps_total, n_unmatched_pred_reps_total,
         n_unmatched_target_reps_total, n_videos, report_delay_collected) = self._init_collections()

        metrics_per_vid = {}
        for postprocessor_input_file in self._test_results_path.rglob("postprocessor_input.csv"):
            if self._videos is not None and postprocessor_input_file.parent.name not in self._videos:
                continue
            if self._videos_to_ignore is not None and postprocessor_input_file.parent.name in self._videos_to_ignore:
                continue
            preds_file = postprocessor_input_file.parent / "preds.csv"
            targets = pd.read_csv(preds_file, index_col=0)["target"]
            vid_name = postprocessor_input_file.parent.name
            postprocessor_input_df = pd.read_csv(postprocessor_input_file, index_col=0)
            vid_metadata = pd.read_csv(postprocessor_input_file.parent / "metadata.csv", index_col=0).squeeze()
            fps = int(vid_metadata["fps"])

            postprocessor = PostprocessorLegacy(self._postprocessor_cfg, self._movement)

            # Calculate time delta between frames based on FPS
            frame_duration = timedelta(seconds=1.0 / fps)
            target_reps = self._calc_target_reps(targets, frame_duration)
            pred_reps, rep_report_frames = self._collect_pred_reps(frame_duration, postprocessor,
                                                                   postprocessor_input_df)

            n_unmatched_pred_reps, n_unmatched_target_reps, reps_matches = self._match_reps(pred_reps,
                                                                                            rep_report_frames,
                                                                                            target_reps)

            vid_output_path = self._output_path / vid_name
            vid_output_path.mkdir(parents=True, exist_ok=True)
            reps_df = pd.DataFrame(reps_matches)
            reps_df.to_csv(vid_output_path / "reps.csv", index=False, float_format="%.2f")

            acceleration_diffs, length_consistent, length_diffs, n_pred_reps, n_target_reps, reps_matched, reps_reported = self._extract_vals_from_reps(
                pred_reps, reps_df, target_reps)

            self._update_collections(acceleration_diffs, acceleration_diffs_collected, iou_collected, length_consistent,
                                     length_consistent_collected, length_diffs, length_diffs_collected,
                                     n_correct_rep_count, n_pred_reps, n_pred_reps_total, n_target_reps,
                                     n_target_reps_total, n_unmatched_pred_reps, n_unmatched_pred_reps_total,
                                     n_unmatched_target_reps, n_unmatched_target_reps_total, n_videos, pred_reps,
                                     report_delay_collected, reps_matched, reps_reported, target_reps, vid_metadata)

            self._create_and_save_video_metrcis(acceleration_diffs, length_consistent, length_diffs, metrics_per_vid,
                                                n_pred_reps, n_target_reps, n_unmatched_pred_reps,
                                                n_unmatched_target_reps, reps_matched, reps_reported, vid_name,
                                                vid_output_path)

        self._create_and_save_global_metrics(iou_collected, length_consistent_collected, length_diffs_collected,
                                             metrics_per_vid, n_correct_rep_count, n_unmatched_pred_reps_total,
                                             n_unmatched_target_reps_total, n_videos, report_delay_collected,
                                             acceleration_diffs_collected, n_pred_reps_total, n_target_reps_total)

    @staticmethod
    def _extract_vals_from_reps(pred_reps: List[Rep], reps_df: pd.DataFrame, target_reps: List[Rep]) -> Tuple[
        Any, Any, Any, int, int, Any, Any]:
        n_target_reps = len(target_reps)
        n_pred_reps = len(pred_reps)
        reps_matched = reps_df.loc[reps_df["iou"] > 0]
        length_diffs = reps_matched[[col for col in reps_df.columns if col.startswith("length_diff_")]]
        acceleration_diffs = reps_matched[[col for col in reps_df.columns if col.startswith("acceleration_diff_")]]
        length_consistent = reps_matched[[col for col in reps_df.columns if col.startswith("length_consistent_")]]
        reps_reported = reps_df.loc[reps_df["report_delay"].notnull()]
        return acceleration_diffs, length_consistent, length_diffs, n_pred_reps, n_target_reps, reps_matched, reps_reported

    @staticmethod
    def _collect_pred_reps(frame_duration: timedelta, postprocessor: PostprocessorLegacy,
                           postprocessor_input_df: pd.DataFrame) -> Tuple[List[Rep], List[Any]]:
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
        return pred_reps, rep_report_frames

    @staticmethod
    def _init_collections() -> Tuple[
        Dict[str, Union[List[Any], Dict[Any, Any]]], Dict[str, Union[List[Any], Dict[Any, Any]]], Dict[
            str, Union[List[Any], Dict[Any, Any]]], Dict[str, Union[List[Any], Dict[Any, Any]]], Dict[
            str, Union[int, Dict[Any, Any]]], Dict[str, Union[int, Dict[Any, Any]]], Dict[
            str, Union[int, Dict[Any, Any]]], Dict[str, Union[int, Dict[Any, Any]]], Dict[
            str, Union[int, Dict[Any, Any]]], Dict[str, Union[int, Dict[Any, Any]]], Dict[
            str, Union[List[Any], Dict[Any, Any]]]]:
        n_videos = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}
        n_correct_rep_count = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}
        n_unmatched_target_reps_total = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}
        n_unmatched_pred_reps_total = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}
        n_target_reps_total = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}
        n_pred_reps_total = {"all": 0, "per_source": {}, "per_movement": {}, "per_type": {}}

        length_diffs_collected = {"all": [], "per_source": {}, "per_movement": {}, "per_type": {}}
        acceleration_diffs_collected = {"all": [], "per_source": {}, "per_movement": {}, "per_type": {}}
        iou_collected = {"all": [], "per_source": {}, "per_movement": {}, "per_type": {}}
        report_delay_collected = {"all": [], "per_source": {}, "per_movement": {}, "per_type": {}}
        length_consistent_collected = {"all": [], "per_source": {}, "per_movement": {}, "per_type": {}}
        return acceleration_diffs_collected, iou_collected, length_consistent_collected, length_diffs_collected, n_correct_rep_count, n_pred_reps_total, n_target_reps_total, n_unmatched_pred_reps_total, n_unmatched_target_reps_total, n_videos, report_delay_collected

    def _create_and_save_global_metrics(self, iou_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                                        length_consistent_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                                        length_diffs_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                                        metrics_per_vid: Dict[Any, Any],
                                        n_correct_rep_count: Dict[str, Union[int, Dict[Any, Any]]],
                                        n_unmatched_pred_reps_total: Dict[str, Union[int, Dict[Any, Any]]],
                                        n_unmatched_target_reps_total: Dict[str, Union[int, Dict[Any, Any]]],
                                        n_videos: Dict[str, Union[int, Dict[Any, Any]]],
                                        report_delay_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                                        acceleration_diffs_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                                        n_pred_reps_total: Dict[str, Union[int, Dict[Any, Any]]],
                                        n_target_reps_total: Dict[str, Union[int, Dict[Any, Any]]]):
        metrics_per_source = self._create_metrics_divided(n_videos=n_videos["per_source"],
                                                          n_correct_rep_count=n_correct_rep_count["per_source"],
                                                          n_unmatched_target_reps=n_unmatched_target_reps_total[
                                                              "per_source"],
                                                          n_unmatched_pred_reps=n_unmatched_pred_reps_total[
                                                              "per_source"],
                                                          iou_collected=iou_collected["per_source"],
                                                          report_delay_collected=report_delay_collected["per_source"],
                                                          length_diffs=length_diffs_collected["per_source"],
                                                          length_consistent=length_consistent_collected["per_source"],
                                                          acceleration_diffs=acceleration_diffs_collected["per_source"],
                                                          n_pred_reps=n_pred_reps_total["per_source"],
                                                          n_target_reps=n_target_reps_total["per_source"])
        metrics_per_source.to_csv(self._output_path / "metrics_per_source.csv", float_format="%.2f")
        metrics_per_movement = self._create_metrics_divided(n_videos=n_videos["per_movement"],
                                                            n_correct_rep_count=n_correct_rep_count["per_movement"],
                                                            n_unmatched_target_reps=n_unmatched_target_reps_total[
                                                                "per_movement"],
                                                            n_unmatched_pred_reps=n_unmatched_pred_reps_total[
                                                                "per_movement"],
                                                            iou_collected=iou_collected["per_movement"],
                                                            report_delay_collected=report_delay_collected[
                                                                "per_movement"],
                                                            length_diffs=length_diffs_collected["per_movement"],
                                                            length_consistent=length_consistent_collected[
                                                                "per_movement"],
                                                            acceleration_diffs=acceleration_diffs_collected[
                                                                "per_movement"],
                                                            n_pred_reps=n_pred_reps_total["per_movement"],
                                                            n_target_reps=n_target_reps_total["per_movement"])
        metrics_per_movement.to_csv(self._output_path / "metrics_per_movement.csv", float_format="%.2f")
        metrics_per_type = self._create_metrics_divided(n_videos=n_videos["per_type"],
                                                        n_correct_rep_count=n_correct_rep_count["per_type"],
                                                        n_unmatched_target_reps=n_unmatched_target_reps_total[
                                                            "per_type"],
                                                        n_unmatched_pred_reps=n_unmatched_pred_reps_total["per_type"],
                                                        iou_collected=iou_collected["per_type"],
                                                        report_delay_collected=report_delay_collected["per_type"],
                                                        length_diffs=length_diffs_collected["per_type"],
                                                        length_consistent=length_consistent_collected["per_type"],
                                                        acceleration_diffs=acceleration_diffs_collected["per_type"],
                                                        n_pred_reps=n_pred_reps_total["per_type"],
                                                        n_target_reps=n_target_reps_total["per_type"])
        metrics_per_type.to_csv(self._output_path / "metrics_per_type.csv", float_format="%.2f")
        metrics_total = self._create_metrics_from_vals(n_videos=n_videos["all"],
                                                       n_correct_rep_count=n_correct_rep_count["all"],
                                                       n_unmatched_target_reps=n_unmatched_target_reps_total["all"],
                                                       n_unmatched_pred_reps=n_unmatched_pred_reps_total["all"],
                                                       iou_collected=iou_collected["all"],
                                                       report_delay_collected=report_delay_collected["all"],
                                                       length_diffs=length_diffs_collected["all"],
                                                       length_consistent=length_consistent_collected["all"],
                                                       acceleration_diffs=acceleration_diffs_collected["all"],
                                                       n_pred_reps=n_pred_reps_total["all"],
                                                       n_target_reps=n_target_reps_total["all"])
        metrics_total.to_csv(self._output_path / "metrics_total.csv", float_format="%.2f")
        metrics_per_vid = pd.DataFrame.from_dict(metrics_per_vid, orient="index")
        metrics_per_vid.to_csv(self._output_path / "metrics_per_vid.csv", float_format="%.2f")

    @staticmethod
    def _create_and_save_video_metrcis(acceleration_diffs, length_consistent, length_diffs,
                                       metrics_per_vid: Dict[Any, Any], n_pred_reps: int, n_target_reps: int,
                                       n_unmatched_pred_reps: int, n_unmatched_target_reps: int, reps_matched,
                                       reps_reported, vid_name: str, vid_output_path: Path):
        metrics = pd.Series({
            "n_target_reps": n_target_reps,
            "n_pred_reps": n_pred_reps,
            "n_unmatched_target_reps": n_unmatched_target_reps,
            "n_unmatched_pred_reps": n_unmatched_pred_reps,
            "rep_recall": (n_target_reps - n_unmatched_target_reps) / n_target_reps,
            "rep_precision": (n_pred_reps - n_unmatched_pred_reps) / n_pred_reps if n_pred_reps > 0 else 0,
            "iou": reps_matched["iou"].mean(),
            "report_delay": reps_reported["report_delay"].astype(float).abs().mean()
        })
        metrics = pd.concat([metrics, length_diffs.abs().mean(), acceleration_diffs.abs().mean(),
                             length_consistent.astype(float).mean()])
        metrics_per_vid[vid_name] = metrics.copy()
        metrics.to_csv(vid_output_path / "metrics.csv", float_format="%.2f")

    def _update_collections(self, acceleration_diffs,
                            acceleration_diffs_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                            iou_collected: Dict[str, Union[List[Any], Dict[Any, Any]]], length_consistent,
                            length_consistent_collected: Dict[str, Union[List[Any], Dict[Any, Any]]], length_diffs,
                            length_diffs_collected: Dict[str, Union[List[Any], Dict[Any, Any]]],
                            n_correct_rep_count: Dict[str, Union[int, Dict[Any, Any]]], n_pred_reps: int,
                            n_pred_reps_total: Dict[str, Union[int, Dict[Any, Any]]], n_target_reps: int,
                            n_target_reps_total: Dict[str, Union[int, Dict[Any, Any]]], n_unmatched_pred_reps: int,
                            n_unmatched_pred_reps_total: Dict[str, Union[int, Dict[Any, Any]]],
                            n_unmatched_target_reps: int,
                            n_unmatched_target_reps_total: Dict[str, Union[int, Dict[Any, Any]]],
                            n_videos: Dict[str, Union[int, Dict[Any, Any]]], pred_reps: Union[List[Rep], List[Any]],
                            report_delay_collected: Dict[str, Union[List[Any], Dict[Any, Any]]], reps_matched,
                            reps_reported, target_reps: List[Rep], vid_metadata):
        self._collect_val(val=length_diffs, collected_dict=length_diffs_collected, vid_metadata=vid_metadata)
        self._collect_val(val=acceleration_diffs, collected_dict=acceleration_diffs_collected,
                          vid_metadata=vid_metadata)
        self._collect_val(val=length_consistent, collected_dict=length_consistent_collected,
                          vid_metadata=vid_metadata)
        self._collect_val(val=reps_matched["iou"], collected_dict=iou_collected, vid_metadata=vid_metadata)
        self._collect_val(val=reps_reported["report_delay"], collected_dict=report_delay_collected,
                          vid_metadata=vid_metadata)

        self._update_val_sum(val=1, sum_dict=n_videos, vid_metadata=vid_metadata)
        if len(target_reps) == len(pred_reps):
            self._update_val_sum(val=1, sum_dict=n_correct_rep_count, vid_metadata=vid_metadata)
        self._update_val_sum(val=n_unmatched_target_reps, sum_dict=n_unmatched_target_reps_total,
                             vid_metadata=vid_metadata)
        self._update_val_sum(val=n_unmatched_pred_reps, sum_dict=n_unmatched_pred_reps_total,
                             vid_metadata=vid_metadata)
        self._update_val_sum(val=n_target_reps, sum_dict=n_target_reps_total, vid_metadata=vid_metadata)
        self._update_val_sum(val=n_pred_reps, sum_dict=n_pred_reps_total, vid_metadata=vid_metadata)

    @classmethod
    def _create_metrics_divided(cls, n_videos, n_correct_rep_count, n_unmatched_target_reps, n_unmatched_pred_reps,
                                iou_collected, report_delay_collected, length_diffs, length_consistent,
                                acceleration_diffs, n_pred_reps, n_target_reps):
        metrics_divided = {}
        for key in n_videos.keys():
            metrics_divided[key] = cls._create_metrics_from_vals(n_videos[key], n_correct_rep_count[key],
                                                                 n_unmatched_target_reps[key],
                                                                 n_unmatched_pred_reps[key], iou_collected[key],
                                                                 report_delay_collected[key], length_diffs[key],
                                                                 length_consistent[key],
                                                                 acceleration_diffs=acceleration_diffs[key],
                                                                 n_pred_reps=n_pred_reps[key],
                                                                 n_target_reps=n_target_reps[key])
        return pd.DataFrame.from_dict(metrics_divided, orient="index")

    @staticmethod
    def _create_metrics_from_vals(n_videos, n_correct_rep_count, n_unmatched_target_reps, n_unmatched_pred_reps,
                                  iou_collected, report_delay_collected, length_diffs, length_consistent,
                                  acceleration_diffs, n_pred_reps, n_target_reps) -> pd.Series:
        metrics = pd.Series({"%correct_rep_count": n_correct_rep_count / n_videos,
                             "rep_recall": (n_target_reps - n_unmatched_target_reps) / n_target_reps,
                             "rep_precision": (n_pred_reps - n_unmatched_pred_reps) / n_pred_reps,
                             "iou": pd.concat(iou_collected).mean(),
                             "report_delay": pd.concat(report_delay_collected).astype(float).abs().mean()})
        metrics = pd.concat(
            [metrics, pd.concat(length_diffs).abs().mean(), pd.concat(acceleration_diffs).abs().mean(),
             pd.concat(length_consistent).astype(float).mean()])
        return metrics

    @staticmethod
    def _collect_val(val, collected_dict: Dict[str, Union[List[Any], Dict[Any, Any]]],
                     vid_metadata: pd.Series):
        collected_dict["per_source"].setdefault(vid_metadata.source, []).append(val)
        collected_dict["per_movement"].setdefault(vid_metadata.movement, []).append(val)
        collected_dict["per_type"].setdefault(vid_metadata.type, []).append(val)
        collected_dict["all"].append(val)

    @staticmethod
    def _update_val_sum(val, sum_dict: Dict[str, Union[int, Dict[Any, Any]]],
                        vid_metadata: pd.Series):
        sum_dict["per_source"][vid_metadata.source] = sum_dict["per_source"].get(vid_metadata.source, 0) + val
        sum_dict["per_movement"][vid_metadata.movement] = sum_dict["per_movement"].get(vid_metadata.movement, 0) + val
        sum_dict["per_type"][vid_metadata.type] = sum_dict["per_type"].get(vid_metadata.type, 0) + val
        sum_dict["all"] += val

    def _match_reps(self, pred_reps: List[Rep], rep_report_frames: List[Any], target_reps: List[Rep]) -> Tuple[
        int, int, List[Dict[str, Any]]]:
        i_next_pred_rep = 0
        n_unmatched_target_reps = 0
        n_unmatched_pred_reps = 0
        # i_rep_report = 0
        reps_matches = []
        target_rep_prev = None
        pred_rep_prev = None
        for i_target_rep, target_rep in enumerate(target_reps):
            updated_target_rep = False
            for i_pred_rep in range(i_next_pred_rep, len(pred_reps)):
                pred_rep = pred_reps[i_pred_rep]
                rep_intersection = min(target_rep.boundaries[1], pred_rep.boundaries[1]) - max(
                    target_rep.boundaries[0], pred_rep.boundaries[0]) + 1
                if rep_intersection > 0:
                    self._add_matched_rep(pred_rep, rep_intersection, rep_report_frames[i_pred_rep], reps_matches,
                                          target_rep,
                                          target_rep_prev=target_rep_prev, pred_rep_prev=pred_rep_prev)
                    updated_target_rep = True
                    i_next_pred_rep = i_pred_rep + 1
                    target_rep_prev = target_rep
                    pred_rep_prev = pred_rep
                    break
                elif pred_rep.boundaries[0] > target_rep.boundaries[1]:
                    self._add_unmatched_target_rep(reps_matches, target_rep)
                    updated_target_rep = True
                    n_unmatched_target_reps += 1
                    target_rep_prev = None
                    pred_rep_prev = None
                    i_next_pred_rep = i_pred_rep
                    break
                else:
                    self._add_unmatched_pred_rep(i_pred_rep, reps_matches, pred_reps)
                    n_unmatched_pred_reps += 1
                    i_next_pred_rep = i_pred_rep + 1
            if not updated_target_rep:
                self._add_unmatched_target_rep(reps_matches, target_rep)
                n_unmatched_target_reps += 1
                target_rep_prev = None
                pred_rep_prev = None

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
            match_dict[f"target_length_{label}"] = target_rep.n_frames[label]
            match_dict[f"pred_length_{label}"] = pred_rep.n_frames[label]
            match_dict[f"length_diff_{label}"] = pred_rep.n_frames[label] - target_rep.n_frames[label]
            if pred_rep_prev is not None and target_rep_prev is not None:
                match_dict[f"acceleration_diff_{label}"] = pred_rep.n_frames[label] - pred_rep_prev.n_frames[label] - (
                        target_rep.n_frames[label] - target_rep_prev.n_frames[label])
                if target_rep_prev.n_frames[label] - target_rep.n_frames[label] > 0.1 * target_rep_prev.n_frames[label]:
                    # rep significantly quicker
                    match_dict[f"length_consistent_{label}"] = pred_rep.n_frames[label] < pred_rep_prev.n_frames[label]
                elif target_rep.n_frames[label] - target_rep_prev.n_frames[label] > 0.1 * target_rep_prev.n_frames[
                    label]:
                    # rep significantly slower
                    match_dict[f"length_consistent_{label}"] = pred_rep.n_frames[label] > pred_rep_prev.n_frames[label]
                else:
                    # not interesting
                    match_dict[f"length_consistent_{label}"] = None

        reps_matches.append(match_dict)

    @staticmethod
    def _add_unmatched_pred_rep(i_pred_rep: int, matching_reps: List[Any], pred_reps: List[Rep]):
        match_dict = {"target_start": None, "target_end": None,
                      "pred_start": pred_reps[i_pred_rep].boundaries[0],
                      "pred_end": pred_reps[i_pred_rep].boundaries[1], "iou": 0}
        for label, n_frames in pred_reps[i_pred_rep].n_frames.items():
            match_dict[f"pred_length_{label}"] = pred_reps[i_pred_rep].n_frames[label]
            # match_dict[f"length_diff_{label}"] = 0
            # match_dict[f"length_consistent_{label}"] = None
        matching_reps.append(match_dict)

    @staticmethod
    def _add_unmatched_target_rep(matching_reps: List[Any], target_rep: Rep):
        match_dict = {"target_start": target_rep.boundaries[0], "target_end": target_rep.boundaries[1],
                      "pred_start": None, "pred_end": None, "iou": 0,
                      "report_delay": None}
        for label, n_frames in target_rep.n_frames.items():
            match_dict[f"target_length_{label}"] = target_rep.n_frames[label]
            # match_dict[f"pred_length_{label}"] = 0
            # match_dict[f"length_diff_{label}"] = 0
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
