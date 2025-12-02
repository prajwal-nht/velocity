import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

import hydra
import torch
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from exercise_state_prediction.best_metrics_tracker import BestMetricsTracker
from exercise_state_prediction.data_loaders.data_loader_factory import DataLoaderFactory
from exercise_state_prediction.data_loaders.datasets.movement_pose_dataset import MovementFrameData
from exercise_state_prediction.lr_schedulers.lr_scheduler_factory import LRSchedulerFactory
from exercise_state_prediction.models.model_factory import ModelFactory
from exercise_state_prediction.optimizers.optimizer_factory import OptimizerFactory
from exercise_state_prediction.outputs_aggregators.output_aggregator_factory import OutputAggregatorFactory
from exercise_state_prediction.utils.hydra_utils import apply_overrides
from exercise_state_prediction.utils.timer import create_timer
from utils.logging_utils import get_logger
from utils.profiler import Profiler


class ModelTrainer:
    def __init__(self, cfg: Dict[str, Any]):
        self._debug = cfg.get("debug", True)
        self._output_path = Path(cfg["output_path"])
        self._output_path.mkdir(parents=True, exist_ok=True)
        self._logger = get_logger("model_trainer", log_dir=self._output_path / "logs",
                                  level=logging.DEBUG if self._debug else logging.INFO)
        with open(self._output_path / "config.yaml", "w") as f:
            yaml.dump(cfg, f)
        if cfg["device"] == "cuda":
            assert torch.cuda.is_available(), "Cuda unavailable"
            self._logger.info("Running on GPU")
            self._device = torch.device("cuda")
        else:
            self._logger.info("Running on CPU")
            self._device = torch.device("cpu")
        self._label_mapping = cfg["label_mapping"]
        label_reduction = cfg.get("label_reduction")
        if label_reduction is not None:
            new_labels = []
            label_idx_mapping = {}
            new_label_mapping = {}
            for label_idx, label in sorted(self._label_mapping.items(), key=lambda tup: tup[0]):
                if label_idx < 0:
                    new_label_idx = label_idx
                    new_label_mapping[label_idx] = label
                else:
                    new_label = label_reduction.get(label, label)
                    if new_label not in new_labels:
                        new_labels.append(new_label)
                        new_label_idx = len(new_labels) - 1
                        new_label_mapping[new_label_idx] = new_label
                    else:
                        new_label_idx = new_labels.index(new_label)
                label_idx_mapping[label_idx] = new_label_idx
            self._label_mapping = new_label_mapping
        else:
            label_idx_mapping = None
        self._data_loader_train, self._data_loader_val, movement_ids = DataLoaderFactory.create_train_data_loaders(
            cfg=cfg["data_loaders"], label_idx_mapping=label_idx_mapping, output_path=self._output_path,)
        self._model = ModelFactory.create_model(cfg["model"], device=self._device, movements=movement_ids)

        self._tensorboard_log_dir = Path(cfg["tensorboard_path"])
        self._tensorboard_log_dir.mkdir(parents=True, exist_ok=True)
        self._summary_writer = SummaryWriter(log_dir=self._tensorboard_log_dir.as_posix())

        self._loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
        self._optimizer = OptimizerFactory.create_optimizer(cfg["optimizer"], self._model)
        self._lr_scheduler = LRSchedulerFactory.create(cfg["lr_scheduler"], self._optimizer)
        self._epochs = cfg["epochs"]
        self._output_aggregator = OutputAggregatorFactory.create(cfg["output_aggregator"])
        self._best_metrics_tracker = BestMetricsTracker()
        self._inference_timer = create_timer(self._device)

    def train(self):
        for epoch in tqdm(range(self._epochs)):
            with Profiler(f"Epoch_Train"):
                self._run_train_epoch(epoch)

            with Profiler(f"Epoch_Val"):
                metrics_to_track = self._run_val_epoch(epoch)
            best_metrics_this_epoch = self._best_metrics_tracker.update(metrics_to_track, epoch=epoch)

            if len(best_metrics_this_epoch) > 0:
                self._logger.info(f"New best metrics in epoch {epoch}:")
            for metric, val in best_metrics_this_epoch.items():
                self._logger.info(
                    f"{metric}: {best_metrics_this_epoch[metric]:.3f}")
                best_model_path = self._output_path / f"best_{metric}.pth"
                torch.save(self._model.state_dict(), best_model_path)

            self._summary_writer.add_scalar("lr", self._optimizer.param_groups[0]["lr"], epoch)
            self._lr_scheduler.step()

        self._logger.info("Finished Training")
        timing_stats = self._inference_timer.get_statistics()
        if timing_stats is not None:
            self._logger.info(f"Validation Inference Time (ms): "
                               f"mean={timing_stats['mean']:.6f}, median={timing_stats['median']:.6f}, "
                               f"min={timing_stats['min']:.6f}, max={timing_stats['max']:.6f}, "
                               f"5th={timing_stats['p5']:.6f}, 95th={timing_stats['p95']:.6f}")
            timing_stats.to_csv(self._output_path / "inference_timing.csv", float_format="%.2f")
        Profiler.print()
        for metric, metric_dict in self._best_metrics_tracker.best_metrics.items():
            self._logger.info(f"Best {metric}: {metric_dict['val']:.3f}, epoch: {metric_dict['epoch']}")
        self._summary_writer.close()

    def _run_train_epoch(self, epoch: int):
        self._model.train()
        n_correct = 0
        n_total = 0
        loss_sum = 0
        for data in tqdm(self._data_loader_train, total=len(self._data_loader_train),
                                                           desc="Train Epoch"):
            data: MovementFrameData
            self._optimizer.zero_grad()
            windows = data.features.to(self._device)
            labels = data.labels.to(self._device)
            movement_ids = data.movement_id.to(self._device)

            if self._model.agg_per_movement or self._model.use_movement_embedding:
                outputs = self._model(windows, movements=movement_ids)
            else:
                outputs = self._model(windows)
            if isinstance(outputs, tuple):
                outputs, outputs_for_loss = outputs
            else:
                outputs_for_loss = outputs
            _, preds = outputs.max(-1)
            if outputs_for_loss.ndim == 4:
                labels_for_loss = labels.unsqueeze(1).expand(*outputs_for_loss.shape[:-1]).contiguous()
            else:
                labels_for_loss = labels
            loss = self._loss_fn(outputs_for_loss.flatten(end_dim=-2), labels_for_loss.flatten())
            loss.backward()
            self._optimizer.step()
            loss_sum += loss.item() * labels.numel()
            n_correct += (preds == labels).sum().item()
            n_total += labels.numel()

        epoch_loss = loss_sum / n_total
        epoch_accuracy = n_correct / n_total
        self._summary_writer.add_scalar("loss/train", epoch_loss, epoch)
        self._summary_writer.add_scalar("accuracy/train", epoch_accuracy, epoch)

    def _run_val_epoch(self, epoch: int):
        self._model.eval()
        n_total = 0
        all_labels = []
        all_outputs = []
        all_vid_names = []
        all_frame_idxs = []
        for data in tqdm(self._data_loader_val, total=len(self._data_loader_val),
                                                           desc="Val Epoch"):
            data: MovementFrameData
            windows = data.features.to(self._device)
            labels = data.labels.to(self._device)
            movement_ids = data.movement_id.to(self._device)

            with torch.no_grad():
                # Measure forward pass time
                self._inference_timer.start()
                if self._model.agg_per_movement or self._model.use_movement_embedding:
                    outputs = self._model(windows, movements=movement_ids)
                else:
                    outputs = self._model(windows)
                self._inference_timer.stop()
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            n_total += labels.size(0)
            all_outputs.append(nn.functional.softmax(outputs, dim=-1))
            all_labels.append(labels)
            all_vid_names.extend(data.name)
            all_frame_idxs.append(data.frame_idx)

        all_labels = torch.cat(all_labels, dim=0).detach().cpu()
        all_frame_idxs = torch.cat(all_frame_idxs, dim=0)
        all_outputs = torch.cat(all_outputs, dim=0).detach().cpu()
        vid_names, outputs_agg, frame_idxs_agg, vars_agg = self._output_aggregator.agg(all_outputs, all_vid_names,
                                                                                         all_frame_idxs, additional_vars={
                                                                                           "labels": all_labels})
        labels_agg = vars_agg["labels"]

        idxs_per_movement = {}
        idxs_per_source = {}
        idxs_per_type = {}
        for i_vid, vid_name in enumerate(vid_names):
            vid_type, movement, source, fps = self._data_loader_val.dataset.get_vid_metadata(vid_name)
            idxs_per_movement.setdefault(movement, []).append(i_vid)
            idxs_per_source.setdefault(source, []).append(i_vid)
            idxs_per_type.setdefault(vid_type, []).append(i_vid)

        for movement, movement_idxs in idxs_per_movement.items():
            _ = self._calc_and_report_val_metrics(epoch=epoch, labels_agg=labels_agg, suffix=f"_{movement}",
                                                  idxs=movement_idxs, outputs_agg=outputs_agg)
        for source, source_idxs in idxs_per_source.items():
            _ = self._calc_and_report_val_metrics(epoch=epoch, labels_agg=labels_agg, suffix=f"_{source}",
                                                  idxs=source_idxs, outputs_agg=outputs_agg)
        for vid_type, vid_type_idxs in idxs_per_type.items():
            _ = self._calc_and_report_val_metrics(epoch=epoch, labels_agg=labels_agg, suffix=f"_{vid_type}",
                                                  idxs=vid_type_idxs, outputs_agg=outputs_agg)
        fscores_dict, epoch_loss, epoch_accuracy = self._calc_and_report_val_metrics(epoch=epoch, labels_agg=labels_agg,
                                                                                     suffix="",
                                                                                     idxs=list(range(len(labels_agg))),
                                                                                     outputs_agg=outputs_agg)
        timing_stats = self._inference_timer.get_statistics()
        self._summary_writer.add_scalar("inference_time", timing_stats["median"], epoch)
        fscore_mean = (fscores_dict["Going Up"] + fscores_dict[
            "Going Down"]) / 2 if "Going Up" in fscores_dict and "Going Down" in fscores_dict else 0.0

        metrics_to_track = {"loss": epoch_loss, "accuracy": epoch_accuracy, "fscore_mean": fscore_mean}
        return metrics_to_track

    def _calc_and_report_val_metrics(self, epoch: int, labels_agg: List[Any], suffix: str, idxs: List[int],
                                     outputs_agg: List[Any]) -> Tuple[Dict[Any, Any], float, float]:
        all_labels = torch.cat([labels_agg[idx] for idx in idxs], dim=0)
        all_outputs = torch.cat([outputs_agg[idx] for idx in idxs], dim=0)
        all_preds = all_outputs.numpy().argmax(-1)
        with torch.no_grad():
            log_probs = (all_outputs.clamp_min(1e-12)).log()
            epoch_loss = F.nll_loss(log_probs, all_labels)
        all_labels = all_labels.numpy()
        epoch_accuracy = (all_preds == all_labels).mean()
        precision, recall, fscore, _ = precision_recall_fscore_support(y_true=all_labels, y_pred=all_preds,
                                                                       average=None)
        unique_labels = [self._label_mapping[i_label] for i_label in sorted(list(set(all_labels) | set(all_preds)))]
        self._summary_writer.add_scalar(f"loss/val{suffix}", epoch_loss, epoch)
        self._summary_writer.add_scalar(f"accuracy/val{suffix}", epoch_accuracy, epoch)
        fscores_dict = {}
        for label, precision, recall, fscore in zip(unique_labels, precision, recall, fscore):
            self._summary_writer.add_scalar(f"precision/{label}{suffix}", precision, epoch)
            self._summary_writer.add_scalar(f"recall/{label}{suffix}", recall, epoch)
            self._summary_writer.add_scalar(f"fscore/{label}{suffix}", fscore, epoch)
            fscores_dict[label] = fscore
        return fscores_dict, epoch_loss, epoch_accuracy


@hydra.main(config_name="model_trainer", config_path="cfg")
def main(cfg):
    # with open("model_trainer.yaml", 'r') as f:
    #     config = yaml.safe_load(f)
    model_trainer = ModelTrainer(OmegaConf.to_container(cfg, resolve=True))
    model_trainer.train()


if __name__ == "__main__":
    apply_overrides()
    main()
