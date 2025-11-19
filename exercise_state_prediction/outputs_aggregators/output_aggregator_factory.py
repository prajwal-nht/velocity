from typing import Dict, Any

from exercise_state_prediction.outputs_aggregators.output_aggregator_identity import OutputAggregatorIdentity
from exercise_state_prediction.outputs_aggregators.output_aggregator_mean import OutputAggregatorMean

AGGREGATOR_MAPPING = {
    "mean": OutputAggregatorMean,
    "identity": OutputAggregatorIdentity
}

class OutputAggregatorFactory:
    @staticmethod
    def create(cfg: Dict[str, Any]):
        if cfg["type"] not in AGGREGATOR_MAPPING:
            raise ValueError(f"Unknown output aggregator type: {cfg['type']}")
        return AGGREGATOR_MAPPING[cfg["type"]]()
