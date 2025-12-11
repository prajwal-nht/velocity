import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import hydra
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from torch import nn
from tqdm import tqdm

from exercise_state_prediction.data_loaders.data_loader_factory import DataLoaderFactory
from exercise_state_prediction.data_loaders.datasets.movement_pose_dataset import MovementFrameData
from exercise_state_prediction.models.model_factory import ModelFactory
from exercise_state_prediction.models.model_onnx import ModelOnnx
from exercise_state_prediction.models.model_trt import ModelTRT
from exercise_state_prediction.outputs_aggregators.output_aggregator_factory import OutputAggregatorFactory
from exercise_state_prediction.utils.hydra_utils import apply_overrides
from exercise_state_prediction.utils.timer import create_timer
from utils.logging_utils import get_logger


class ModelTester:
    def __init__(self, cfg: Dict[str, Any]):
        self._debug = cfg.get("debug", True)
        self._output_path = Path(cfg["output_path"])
        self._output_path.mkdir(parents=True, exist_ok=True)
        if cfg["device"] == "cuda":
            assert torch.cuda.is_available(), "Cuda unavailable"
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")
        self._logger = get_logger("model_tester", log_dir="logs",
                                  level=logging.DEBUG if self._debug else logging.INFO)
        self._data_loader, movement_ids = DataLoaderFactory.create_test_data_loader(cfg=cfg["data_loader"],
                                                                      output_path=self._output_path, movement_mapping_path=cfg.get("movement_mapping_path"))
        self._model = ModelFactory.create_model(cfg["model"], device=self._device, movements=movement_ids)
        if not isinstance(self._model, ModelOnnx) and not isinstance(self._model, ModelTRT):
            self._model.eval()
        self._label_mapping = cfg["label_mapping"]
        self._output_aggregator = OutputAggregatorFactory.create(cfg["output_aggregator"])
        self._inference_timer = create_timer(self._device)

    def test(self):

        all_bboxes, all_coms, all_frame_idxs, all_outputs, all_targets, all_vid_names = self._run_inference_loop()
        time_stats = self._inference_timer.get_statistics()
        self._logger.info(f"Inference time stats: {time_stats}")
        time_stats.to_csv(self._output_path / "inference_timing.csv", float_format="%.2f")

        frame_idxs_agg, outputs_agg, vars_agg, vid_names = self._agg_results(all_bboxes, all_coms, all_frame_idxs,
                                                                             all_outputs, all_targets, all_vid_names)

        all_preds, all_targets, delay_end_per_vid, delay_end_total_per_label, delay_start_per_vid, delay_start_total_per_label, fscore_per_vid, iou_per_vid, iou_total_per_label, n_seqs_per_vid, n_seqs_total_per_label, precision_per_vid, preds, recall_per_vid, targets = self._iterate_over_videos(
            frame_idxs_agg, outputs_agg, vars_agg, vid_names)

        self._create_and_save_total_metrics(all_preds, all_targets, delay_end_per_vid, delay_end_total_per_label,
                                            delay_start_per_vid, delay_start_total_per_label, fscore_per_vid,
                                            iou_per_vid, iou_total_per_label, n_seqs_per_vid, n_seqs_total_per_label,
                                            precision_per_vid, preds, recall_per_vid, targets)

    def _create_and_save_total_metrics(self, all_preds: Dict[Any, Any], all_targets: Dict[Any, Any],
                                       delay_end_per_vid: Dict[Any, Any], delay_end_total_per_label: Dict[Any, Any],
                                       delay_start_per_vid: List[Any], delay_start_total_per_label: List[Any],
                                       fscore_per_vid, iou_per_vid, iou_total_per_label: Dict[Any, Any],
                                       n_seqs_per_vid: Dict[Any, Any], n_seqs_total_per_label: Dict[Any, Any],
                                       precision_per_vid: Dict[Any, Any], preds: Dict[Any, Any],
                                       recall_per_vid: Dict[Any, Any], targets: Dict[Any, Any]):
        for label, n_seqs_for_label in n_seqs_total_per_label.items():
            delay_start_total_per_label[label] /= n_seqs_for_label
            delay_end_total_per_label[label] /= n_seqs_for_label
            iou_total_per_label[label] /= n_seqs_for_label

        all_targets = np.array(all_targets)
        all_preds = np.array(all_preds)
        recalls, precisions, fscores, _ = precision_recall_fscore_support(all_targets,
                                                                          all_preds, average=None)
        unique_labels = sorted(list(set(all_targets) | set(all_preds)))
        recalls_dict = dict(zip(unique_labels, recalls))
        precisions_dict = dict(zip(unique_labels, precisions))
        fscores_dict = dict(zip(unique_labels, fscores))

        per_label_metrics_dict = {"recall": recalls_dict,
                                  "precision": precisions_dict,
                                  "fscore": fscores_dict,
                                  "n_seqs": n_seqs_total_per_label,
                                  "delay_start": delay_start_total_per_label,
                                  "delay_end": delay_end_total_per_label,
                                  "iou": iou_total_per_label}
        metrics_df = pd.DataFrame.from_dict(per_label_metrics_dict, orient="index")
        metrics_df = metrics_df.rename(columns=lambda label: self._label_mapping[label])
        metrics_df["total"] = metrics_df.mean(axis=1)
        accuracy = np.mean(preds == targets)
        metrics_df.loc["accuracy", "total"] = accuracy

        for metric_name, metric_dict in zip(
                ["recall", "precision", "fscore", "n_seqs", "delay_start", "delay_end", "iou"],
                [recall_per_vid, precision_per_vid, fscore_per_vid, n_seqs_per_vid, delay_start_per_vid,
                 delay_end_per_vid, iou_per_vid]):
            metric_df = pd.DataFrame.from_dict(metric_dict, orient="index")
            metric_df.to_csv(self._output_path / f"{metric_name}.csv", float_format="%.2f")

        metrics_df.to_csv(self._output_path / "metrics.csv", float_format="%.2f")
        self._create_and_plot_confusion_matrix(all_targets, all_preds, self._output_path)

    def _iterate_over_videos(self, frame_idxs_agg: List[Any], outputs_agg: List[Any],
                             vars_agg: List[Any], vid_names: Dict[Any, Any]) -> Tuple[
        Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], List[Any], List[Any], Any, Any, Dict[Any, Any],
        Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any]]:
        delay_start_total_per_label = {}
        delay_end_total_per_label = {}
        iou_total_per_label = {}
        n_seqs_total_per_label = {}
        recall_per_vid = {}
        precision_per_vid = {}
        fscore_per_vid = {}
        n_seqs_per_vid = {}
        delay_start_per_vid = {}
        delay_end_per_vid = {}
        iou_per_vid = {}
        all_targets, all_preds = [], []
        for i_vid, (vid_name, frame_idxs, outputs) in enumerate(zip(vid_names, frame_idxs_agg, outputs_agg)):
            outputs = outputs.numpy()
            targets = vars_agg["targets"][i_vid].numpy()
            frame_idxs = frame_idxs.numpy()
            preds = outputs.argmax(axis=1)
            all_targets.extend(targets.tolist())
            all_preds.extend(preds.tolist())
            vid_type, vid_movement, vid_source, vid_fps = self._data_loader.dataset.get_vid_metadata(vid_name)
            metadata = pd.Series({"source": vid_source, "movement": vid_movement, "type": vid_type, "fps": vid_fps})

            delay_end_sum_per_label, delay_start_sum_per_label, iou_sum_per_label, n_seqs_per_label, seqs_for_vid = self._iterate_over_sequences(
                preds, targets)

            metrics_df = self._calc_video_metrics(delay_end_sum_per_label=delay_end_sum_per_label,
                                                  delay_end_total_per_label=delay_end_total_per_label,
                                                  delay_start_sum_per_label=delay_start_sum_per_label,
                                                  delay_start_total_per_label=delay_start_total_per_label,
                                                  frame_idxs=frame_idxs, iou_sum_per_label=iou_sum_per_label,
                                                  iou_total_per_label=iou_total_per_label,
                                                  n_seqs_per_label=n_seqs_per_label,
                                                  n_seqs_total_per_label=n_seqs_total_per_label, preds=preds,
                                                  targets=targets)

            self._update_per_video_metrics(delay_end_per_vid, delay_start_per_vid, fscore_per_vid, iou_per_vid,
                                           metrics_df, n_seqs_per_vid, precision_per_vid, recall_per_vid, vid_name)

            self._save_video_artifacts(frame_idxs, i_vid, metrics_df, outputs, preds, seqs_for_vid, targets, vars_agg,
                                       vid_name, vid_metadata=metadata)
        return (all_preds, all_targets, delay_end_per_vid, delay_end_total_per_label, delay_start_per_vid,
                delay_start_total_per_label, fscore_per_vid, iou_per_vid, iou_total_per_label, n_seqs_per_vid,
                n_seqs_total_per_label, precision_per_vid, preds, recall_per_vid, targets)

    def _save_video_artifacts(self, frame_idxs, i_vid: int, metrics_df, outputs, preds, seqs_for_vid: List[Any],
                              targets, vars_agg: List[Any], vid_name, vid_metadata: pd.Series):
        vid_output_path = self._output_path / f"{Path(vid_name).stem}"
        vid_output_path.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(vid_output_path / "metrics.csv", float_format="%.2f")
        outputs_df = pd.DataFrame(outputs, columns=[self._label_mapping[i] for i in
                                                    range(outputs.shape[1])],
                                  index=frame_idxs)
        outputs_df["target"] = targets
        outputs_df["target"] = outputs_df["target"].map(self._label_mapping)
        targets_series = outputs_df["target"]
        preds_idx_series = pd.Series(preds, index=frame_idxs, name="pred")
        preds_series = preds_idx_series.map(self._label_mapping)
        outputs_df.to_csv(vid_output_path / "outputs.csv", float_format="%.3f")
        preds_df = pd.DataFrame.from_dict({"pred": preds_series, "target": targets_series})
        preds_df.to_csv(vid_output_path / "preds.csv")
        com_df = pd.DataFrame(vars_agg["coms"][i_vid], index=frame_idxs, columns=["com_x", "com_y"])
        bbox_df = pd.DataFrame(vars_agg["bboxes"][i_vid], index=frame_idxs,
                               columns=["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"])
        postprocessor_input_df = pd.concat([com_df, bbox_df, preds_idx_series], axis=1)
        postprocessor_input_df["fps"] = vid_metadata["fps"]
        postprocessor_input_df.to_csv(vid_output_path / "postprocessor_input.csv")
        seqs_df = pd.DataFrame(seqs_for_vid)
        seqs_df["target_label"] = seqs_df["target_label"].map(self._label_mapping)
        seqs_df.to_csv(vid_output_path / "seqs.csv", float_format="%.2f")
        self._create_and_plot_confusion_matrix(targets, preds, vid_output_path)

        vid_metadata.to_csv(vid_output_path / "metadata.csv")

    def _iterate_over_sequences(self, preds, targets) -> Tuple[
        Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], Dict[Any, Any], List[Any]]:
        i_label = 0
        n_seqs_per_label = {}
        delay_start_sum_per_label = {}
        delay_end_sum_per_label = {}
        iou_sum_per_label = {}
        seqs_for_vid = []
        while (i_label < len(targets)):
            cur_label = targets[i_label]
            i_next_label = self._find_next_different(targets, i_label)
            i_end = i_next_label if i_next_label is not None else len(targets)

            best_intersection, best_pred_end, best_pred_start = self._find_best_pred_sequence_match(cur_label,
                                                                                                    i_end, i_label,
                                                                                                    preds)

            iou, n_delay_end, n_delay_start = self._calc_and_update_sequence_metrics(best_intersection,
                                                                                     best_pred_end, best_pred_start,
                                                                                     cur_label, i_end, i_label,
                                                                                     seqs_for_vid)

            self._update_total_metrics(cur_label, delay_end_sum_per_label, delay_start_sum_per_label, iou,
                                       iou_sum_per_label, n_delay_end, n_delay_start, n_seqs_per_label)
            if i_next_label is not None:
                i_label = i_next_label
            else:
                break
        return delay_end_sum_per_label, delay_start_sum_per_label, iou_sum_per_label, n_seqs_per_label, seqs_for_vid

    @staticmethod
    def _update_per_video_metrics(delay_end_per_vid: Dict[Any, Any], delay_start_per_vid: Dict[Any, Any],
                                  fscore_per_vid: Dict[Any, Any], iou_per_vid: Dict[Any, Any], metrics_df,
                                  n_seqs_per_vid: Dict[Any, Any], precision_per_vid: Dict[Any, Any],
                                  recall_per_vid: Dict[Any, Any], vid_name):
        recall_per_vid[vid_name] = metrics_df.loc["recall"]
        precision_per_vid[vid_name] = metrics_df.loc["precision"]
        fscore_per_vid[vid_name] = metrics_df.loc["fscore"]
        n_seqs_per_vid[vid_name] = metrics_df.loc["n_seqs"]
        delay_start_per_vid[vid_name] = metrics_df.loc["delay_start"]
        delay_end_per_vid[vid_name] = metrics_df.loc["delay_end"]
        iou_per_vid[vid_name] = metrics_df.loc["iou"]

    def _calc_video_metrics(self, delay_end_sum_per_label: Dict[Any, Any],
                            delay_end_total_per_label: Dict[Any, Any], delay_start_sum_per_label: Dict[Any, Any],
                            delay_start_total_per_label: Dict[Any, Any], frame_idxs,
                            iou_sum_per_label: Dict[Any, Any], iou_total_per_label: Dict[Any, Any],
                            n_seqs_per_label: Dict[Any, Any], n_seqs_total_per_label: Dict[Any, Any], preds,
                            targets) -> pd.DataFrame:
        accuracy = np.mean(preds == targets)
        precisions, recalls, fscores, _ = precision_recall_fscore_support(targets,
                                                                          preds, average=None)
        unique_labels = sorted(list(set(targets) | set(preds)))
        per_label_metrics_dict = {"recall": dict(zip(unique_labels, recalls)),
                                  "precision": dict(zip(unique_labels, precisions)),
                                  "fscore": dict(zip(unique_labels, fscores)),
                                  "n_seqs": n_seqs_per_label,
                                  "delay_start": {},
                                  "delay_end": {},
                                  "iou": {}}
        for label, n_seqs_for_label in n_seqs_per_label.items():
            if n_seqs_for_label > 0:
                per_label_metrics_dict["delay_start"][label] = delay_start_sum_per_label[label] / n_seqs_for_label
                per_label_metrics_dict["delay_end"][label] = delay_end_sum_per_label[label] / n_seqs_for_label
                per_label_metrics_dict["iou"][label] = iou_sum_per_label[label] / n_seqs_for_label

                n_seqs_total_per_label[label] = n_seqs_total_per_label.get(label, 0) + n_seqs_for_label
                delay_start_total_per_label[label] = delay_start_total_per_label.get(label, 0) + \
                                                     delay_start_sum_per_label[label]
                delay_end_total_per_label[label] = delay_end_total_per_label.get(label, 0) + \
                                                   delay_end_sum_per_label[label]
                iou_total_per_label[label] = iou_total_per_label.get(label, 0) + iou_sum_per_label[label]
        metrics_df = pd.DataFrame.from_dict(per_label_metrics_dict, orient="index")
        metrics_df = metrics_df.rename(columns=lambda label: self._label_mapping[label])
        metrics_df["total"] = metrics_df.mean(axis=1)
        metrics_df.loc["accuracy", "total"] = accuracy
        metrics_df.loc["vid_length", "total"] = len(frame_idxs)
        return metrics_df

    @staticmethod
    def _update_total_metrics(cur_label, delay_end_sum_per_label: Dict[Any, Any],
                              delay_start_sum_per_label: Dict[Any, Any], iou: int, iou_sum_per_label: Dict[Any, Any],
                              n_delay_end: int, n_delay_start: float, n_seqs_per_label: Dict[Any, Any]):
        n_seqs_per_label[cur_label] = n_seqs_per_label.get(cur_label, 0) + 1
        delay_start_sum_per_label[cur_label] = delay_start_sum_per_label.get(cur_label, 0) + np.abs(
            n_delay_start)
        delay_end_sum_per_label[cur_label] = delay_end_sum_per_label.get(cur_label, 0) + np.abs(n_delay_end)
        iou_sum_per_label[cur_label] = iou_sum_per_label.get(cur_label, 0) + iou

    @staticmethod
    def _calc_and_update_sequence_metrics(best_intersection: int, best_pred_end: int, best_pred_start: int,
                                          cur_label, i_end: int, i_label: int,
                                          seqs_for_vid: List[Any]) -> Tuple[int, int, float]:
        if best_intersection > 0:
            union = max(i_end, best_pred_end) - min(i_label, best_pred_start)
            iou = best_intersection / union
            n_delay_start = best_pred_start - i_label
            n_delay_end = best_pred_end - i_end
        else:
            iou = 0
            n_delay_start = i_end - i_label
            n_delay_end = -n_delay_start

        seqs_for_vid.append({
            'target_start': i_label,
            'target_end': i_end,
            'target_label': cur_label,
            'pred_start': best_pred_start,
            'pred_end': best_pred_end,
            'intersection': best_intersection,
            'iou': iou,
            'delay_start': n_delay_start,
            'delay_end': n_delay_end,
        })
        return iou, n_delay_end, n_delay_start

    def _find_best_pred_sequence_match(self, cur_label, i_end: int, i_label: int, preds) -> Tuple[int, int, int]:
        # Find all consecutive sequences in predictions where pred == cur_label
        best_intersection = 0
        best_pred_start = None
        best_pred_end = None

        i_search = i_label
        while i_search < i_end:
            if preds[i_search] == cur_label:
                # Found start of a consecutive prediction sequence
                prev_different_pred = self._find_prev_different(preds, i_search)
                pred_start = prev_different_pred + 1 if prev_different_pred is not None else 0
                pred_end = self._find_next_different(preds, i_search)
                if pred_end is None:
                    pred_end = len(preds)

                # Calculate intersection
                intersection_start = max(i_label, pred_start)
                intersection_end = min(i_end, pred_end)
                intersection_size = intersection_end - intersection_start

                if intersection_size > best_intersection:
                    best_intersection = intersection_size
                    best_pred_start = pred_start
                    best_pred_end = pred_end

                i_search = pred_end
            else:
                i_search += 1
        return best_intersection, best_pred_end, best_pred_start

    def _agg_results(self, all_bboxes, all_coms, all_frame_idxs, all_outputs, all_targets, all_vid_names) -> Tuple[
        List[Any], List[Any], List[Any], Dict[Any, Any]]:
        all_targets = torch.cat(all_targets, dim=0).detach().cpu()
        all_frame_idxs = torch.cat(all_frame_idxs, dim=0)
        all_outputs = torch.cat(all_outputs, dim=0).detach().cpu()
        all_bboxes = torch.cat(all_bboxes, dim=0)
        all_coms = torch.cat(all_coms, dim=0)
        vid_names, outputs_agg, frame_idxs_agg, vars_agg = self._output_aggregator.agg(all_outputs, all_vid_names,
                                                                                       all_frame_idxs,
                                                                                       additional_vars={
                                                                                           "targets": all_targets,
                                                                                           "bboxes": all_bboxes,
                                                                                           "coms": all_coms})
        return frame_idxs_agg, outputs_agg, vars_agg, vid_names

    def _run_inference_loop(self) -> Tuple[List[Any], List[Any], List[Any], List[Any], List[Any], List[Any]]:
        all_outputs, all_targets, all_vid_names, all_frame_idxs, all_bboxes, all_coms = [], [], [], [], [], []
        for data in tqdm(self._data_loader, total=len(self._data_loader),
                         desc="Testing Model"):
            # windows_old, labels_old = next(it)
            data: MovementFrameData
            if not isinstance(self._model, ModelOnnx) and not isinstance(self._model, ModelTRT):
                windows = data.features.to(self._device)
                labels = data.labels.to(self._device)
                movement_ids = data.movement_id.to(self._device)
            else:
                windows = data.features
                labels = data.labels
                movement_ids = data.movement_id
            with torch.no_grad():
                self._inference_timer.start()

                if getattr(self._model, "agg_per_movement", False) or getattr(self._model, "use_movement_embedding", False):
                    outputs = self._model(windows, movements=movement_ids)
                else:
                    outputs = self._model(windows)
                self._inference_timer.stop()
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            all_outputs.append(nn.functional.softmax(outputs, dim=-1))
            all_targets.append(labels)
            all_vid_names.extend(data.name)
            all_frame_idxs.append(data.frame_idx)
            all_bboxes.append(data.bboxes)
            all_coms.append(data.coms)
        return all_bboxes, all_coms, all_frame_idxs, all_outputs, all_targets, all_vid_names

    @staticmethod
    def _find_next_different(arr: np.ndarray, i: int) -> Optional[int]:
        mask = arr[i + 1:] != arr[i]
        if np.any(mask):
            return i + 1 + np.argmax(mask)
        return None

    @staticmethod
    def _find_next_equal(arr: np.ndarray, i: int, val: int, i_end: Optional[int] = None) -> Optional[int]:
        i_end = i_end if i_end is not None else len(arr)
        mask = arr[i + 1:i_end] == val
        if np.any(mask):
            return i + 1 + np.argmax(mask)
        return None

    @staticmethod
    def _find_prev_different(arr: np.ndarray, i: int) -> Optional[int]:
        mask = arr[:i] != arr[i]
        if np.any(mask):
            return i - 1 - np.argmax(mask)
        return None

    def _create_and_plot_confusion_matrix(self, all_targets, all_predictions, output_dir: Path):
        # Get label names from the mapping
        labels = [self._label_mapping[i] for i in sorted(list(set(all_targets) | set(all_predictions)))]

        cm = confusion_matrix(all_targets, all_predictions)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels,
                    yticklabels=labels)
        plt.title("Confusion Matrix")
        plt.ylabel("True Labels")
        plt.xlabel("Predicted Labels")
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()


@hydra.main(config_name="model_tester", config_path="cfg")
def main(cfg):
    os.chdir(Path(__file__).parent.parent)
    model_tester = ModelTester(OmegaConf.to_container(cfg, resolve=True))
    model_tester.test()


if __name__ == "__main__":
    apply_overrides()
    # _apply_overrides()
    main()
