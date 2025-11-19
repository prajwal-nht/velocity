import json
import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

import hydra
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import seaborn as sns

from exercise_state_prediction.data_loaders.data_loader_factory import DataLoaderFactory
from exercise_state_prediction.models.model_factory import ModelFactory
from exercise_state_prediction.outputs_aggregators.output_aggregator_factory import OutputAggregatorFactory
from train_pipeline.ExerciseData import ExerciseData, lstm_custom_collate_fn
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
        self._data_loader = DataLoaderFactory.create_test_data_loader(cfg=cfg["data_loader"], output_path=self._output_path)
        self._model = ModelFactory.create_model(cfg["model"], device=self._device)
        self._model.eval()
        self._label_mapping = cfg["label_mapping"]
        self._output_aggregator = OutputAggregatorFactory.create(cfg["output_aggregator"])


    def test(self):
        # os.chdir(Path(__file__).parent.parent)
        # with open("/Users/daniel/experiments/1/data_cache.json", 'r') as f:
        #     data_cache = json.load(f)
        # with open("/Users/daniel/data/splits/squat_split_filtered.json", 'r') as f:
        #     data_split = json.load(f)
        # files_from_split = [Path(f).name for f in data_split["test"]]
        # cache_for_files = {k: v for k, v in data_cache.items() if k in files_from_split}
        # dataset = ExerciseData(cache_for_files, window_size=16, stride=1,
        #                        augmentations=None, is_train=False,
        #                        logger=None, debug=True)
        # data_loader = DataLoader(
        #     dataset,
        #     batch_size=32,
        #     shuffle=False,
        #     collate_fn=lstm_custom_collate_fn
        # )
        # it = iter(data_loader)
        all_outputs, all_targets, all_vid_names, all_frame_idxs = [], [], [], []
        for windows, labels, vid_names, frame_idxs in tqdm(self._data_loader, total=len(self._data_loader),
                                                           desc="Testing Model"):
            # windows_old, labels_old = next(it)
            windows = windows.to(self._device)
            labels = labels.to(self._device)
            with torch.no_grad():
                outputs = self._model(windows)
            all_outputs.append(nn.functional.softmax(outputs, dim=-1))
            all_targets.append(labels)
            all_vid_names.extend(vid_names)
            all_frame_idxs.append(frame_idxs)

            outputs = nn.functional.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            # all_targets.extend(labels.cpu().tolist())
            # all_outputs.extend(outputs.detach().cpu().tolist())
            # all_preds.extend(preds.detach().cpu().tolist())
            # all_vid_names.extend(vid_names)
            # all_frame_idxs.extend(frame_idxs)
        all_targets = torch.cat(all_targets, dim=0).detach().cpu()
        all_frame_idxs = torch.cat(all_frame_idxs, dim=0)
        all_outputs = torch.cat(all_outputs, dim=0).detach().cpu()
        vid_names, outputs_agg, frame_idxs_agg, targets_agg = self._output_aggregator.agg(all_outputs, all_vid_names,
                                                                                         all_frame_idxs, all_targets)
        
        # outputs_per_vid, preds_per_vid, targets_per_vid, frame_idxs_per_vid = {}, {}, {}, {}
        # for vid_name, frame_idx, output, pred, target in zip(all_vid_names, all_frame_idxs, all_outputs, all_preds,
        #                                                      all_targets):
        #     outputs_per_vid.setdefault(vid_name, []).append(output)
        #     preds_per_vid.setdefault(vid_name, []).append(pred)
        #     targets_per_vid.setdefault(vid_name, []).append(target)
        #     frame_idxs_per_vid.setdefault(vid_name, []).append(frame_idx)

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
        # for vid_name, frame_idxs in frame_idxs_per_vid.items():
        all_targets, all_preds = [], []
        for vid_name, frame_idxs, outputs, targets in zip(vid_names, frame_idxs_agg, outputs_agg, targets_agg):
            # frame_idxs = np.array(frame_idxs)
            # argsort = np.argsort(frame_idxs)
            # outputs = np.array(outputs)[argsort]
            # preds = np.array(preds)[argsort]
            # targets = np.array(targets)[argsort]
            # frame_idxs = np.array(frame_idxs)[argsort]
            outputs = outputs.numpy()
            targets = targets.numpy()
            frame_idxs = frame_idxs.numpy()
            preds = outputs.argmax(axis=1)
            all_targets.extend(targets.tolist())
            all_preds.extend(preds.tolist())

            accuracy = np.mean(preds == targets)
            recalls, precisions, fscores, _ = precision_recall_fscore_support(targets,
                                                                              preds, average=None)
            unique_labels = sorted(list(set(targets) | set(preds)))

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

                # Find all consecutive sequences in predictions where pred == cur_label
                best_intersection = 0
                best_pred_start = None
                best_pred_end = None

                i_search = i_label
                while i_search < i_end:
                    if preds[i_search] == cur_label:
                        # Found start of a consecutive prediction sequence
                        pred_start = i_search
                        pred_end = self._find_next_different(preds, i_search)
                        if pred_end is None:
                            pred_end = len(preds)
                        pred_end = min(pred_end, i_end)  # Clip to target sequence range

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

                if best_intersection > 0:
                    union = max(i_end, best_pred_end) - min(i_label, best_pred_start)
                    iou = best_intersection / union
                    n_delay_start = best_pred_start - i_label
                    n_delay_end = best_pred_end - i_end
                else:
                    iou = 0
                    n_delay_start = i_end - i_label
                    n_delay_end = -n_delay_start

                # # Calculate delay based on best matching prediction sequence
                # if best_pred_start is not None and best_pred_start == i_label:
                #     n_frames_delay = 0
                # elif best_pred_start is not None:
                #     n_frames_delay = best_pred_start - i_label
                # else:
                #     n_frames_delay = i_end - i_label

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

                n_seqs_per_label[cur_label] = n_seqs_per_label.get(cur_label, 0) + 1
                delay_start_sum_per_label[cur_label] = delay_start_sum_per_label.get(cur_label, 0) + np.abs(
                    n_delay_start)
                delay_end_sum_per_label[cur_label] = delay_end_sum_per_label.get(cur_label, 0) + np.abs(n_delay_end)
                iou_sum_per_label[cur_label] = iou_sum_per_label.get(cur_label, 0) + iou
                if i_next_label is not None:
                    i_label = i_next_label
                else:
                    break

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

                    n_seqs_total_per_label[label] = n_seqs_total_per_label.get(label, 0) + n_seqs_per_label[label]
                    delay_start_total_per_label[label] = delay_start_total_per_label.get(label, 0) + \
                                                         delay_start_sum_per_label[0]
                    delay_end_total_per_label[label] = delay_end_total_per_label.get(label, 0) + \
                                                       delay_end_sum_per_label[0]
                    iou_total_per_label[label] = iou_total_per_label.get(label, 0) + iou_sum_per_label[0]
            metrics_df = pd.DataFrame.from_dict(per_label_metrics_dict, orient="index")
            metrics_df = metrics_df.rename(columns=lambda label: self._label_mapping[label])
            metrics_df["total"] = metrics_df.mean(axis=1)
            metrics_df.loc["accuracy", "total"] = accuracy
            metrics_df.loc["vid_length", "total"] = len(frame_idxs)

            recall_per_vid[vid_name] = metrics_df.loc["recall"]
            precision_per_vid[vid_name] = metrics_df.loc["precision"]
            fscore_per_vid[vid_name] = metrics_df.loc["fscore"]
            n_seqs_per_vid[vid_name] = metrics_df.loc["n_seqs"]
            delay_start_per_vid[vid_name] = metrics_df.loc["delay_start"]
            delay_end_per_vid[vid_name] = metrics_df.loc["delay_end"]
            iou_per_vid[vid_name] = metrics_df.loc["iou"]

            vid_output_path = self._output_path / f"{Path(vid_name).stem}"
            vid_output_path.mkdir(parents=True, exist_ok=True)
            metrics_df.to_csv(vid_output_path / "metrics.csv", float_format="%.2f")
            outputs_df = pd.DataFrame(outputs, columns=[self._label_mapping[i] for i in
                                                                          range(outputs.shape[1])],
                                      index=frame_idxs)
            outputs_df["target"] = targets
            outputs_df["target"] = outputs_df["target"].map(self._label_mapping)
            targets_series = outputs_df["target"]
            preds_series = pd.Series(preds, index=frame_idxs)
            preds_series = preds_series.map(self._label_mapping)
            outputs_df.to_csv(vid_output_path / "outputs.csv", float_format="%.3f")
            preds_df = pd.DataFrame.from_dict({"pred": preds_series, "target": targets_series})
            preds_df.to_csv(vid_output_path / "preds.csv")

            seqs_df = pd.DataFrame(seqs_for_vid)
            seqs_df["target_label"] = seqs_df["target_label"].map(self._label_mapping)
            seqs_df.to_csv(vid_output_path / "seqs.csv", float_format="%.2f")
            self._create_and_plot_confusion_matrix(targets, preds, vid_output_path)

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
                [recall_per_vid, precision_per_vid, fscore_per_vid, n_seqs_per_vid, delay_start_per_vid, delay_end_per_vid, iou_per_vid]):
            metric_df = pd.DataFrame.from_dict(metric_dict, orient="index")
            metric_df.to_csv(self._output_path / f"{metric_name}.csv", float_format="%.2f")

        metrics_df.to_csv(self._output_path / "metrics.csv", float_format="%.2f")
        self._create_and_plot_confusion_matrix(all_targets, all_preds, self._output_path)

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
    model_tester = ModelTester(OmegaConf.to_container(cfg, resolve=True))
    model_tester.test()


if __name__ == "__main__":
    main()
