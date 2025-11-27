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
        aggregator_type = cfg.pop("type")
        if aggregator_type not in AGGREGATOR_MAPPING:
            raise ValueError(f"Unknown output aggregator type: {aggregator_type}")
        return AGGREGATOR_MAPPING[aggregator_type](**cfg)
