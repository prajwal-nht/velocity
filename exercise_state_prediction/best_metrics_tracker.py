from typing import Dict, List

BIGGER_IS_BETTER_METRICS = ["accuracy", "precision", "recall", "fscore_mean"]


class BestMetricsTracker:
    def __init__(self):
        self._best_metrics = {}

    def update(self, metrics: Dict[str, float], epoch: int) -> Dict[str, float]:
        best_metrics_this_epoch = {}
        for metric, value in metrics.items():
            if metric not in self._best_metrics or self._is_metric_better(metric, value,
                                                                          self._best_metrics[metric]["val"]):
                self._best_metrics[metric] = {"epoch": epoch, "val": value}
                best_metrics_this_epoch[metric] = value
        return best_metrics_this_epoch

    @staticmethod
    def _is_metric_better(metric: str, new_val: float, old_val: float):
        if metric in BIGGER_IS_BETTER_METRICS:
            return new_val > old_val
        else:
            return new_val < old_val

    @property
    def best_metrics(self):
        return self._best_metrics
