from typing import Dict, Any

from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_engineered import \
    FeatureExtractorEngineered
from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_joint import \
    FeatureExtractorJoint

FEATURE_EXTRACTOR_MAPPING = {
    "joint": FeatureExtractorJoint,
    "engineered": FeatureExtractorEngineered
}

class FeatureExtractorFactory:
    @staticmethod
    def create(cfg: Dict[str, Any]):
        cfg = cfg.copy()
        feature_extractor_type = cfg.pop("type")
        if feature_extractor_type not in FEATURE_EXTRACTOR_MAPPING:
            raise ValueError(f"Unknown feature extractor type: {feature_extractor_type}")
        return FEATURE_EXTRACTOR_MAPPING[feature_extractor_type](**cfg)