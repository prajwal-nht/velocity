import logging
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import onnxruntime as ort
import yaml

from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_factory import \
    FeatureExtractorFactory
from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy
from utils.logging_utils import get_logger
from utils.profiler import Profiler


class PoseAnalysisModel:
    """
    Pose analysis + repetition counter (refactored April‑28‑2025).

    Highlights
    ----------
    * **Robust rep detection** – ignores Rest / Unknown tags between the
      required Down→Up (or Up→Down) labels.
    * **Velocity per rep** (ms⁻¹) and **min‑bbox‑change filter**.
    * Fully backwards‑compatible `tag_memory` attribute.
    """

    # ------------------------------------------------------------------
    # INIT
    # ------------------------------------------------------------------

    def __init__(self, model_type: str = "squat", exercise: str = "squat", user_height: int = 0,
                 debug: bool = False, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger("PoseAnalysisModel", log_dir="logs",
                                           level=logging.DEBUG if debug else logging.INFO)
        exercise_dir_path = Path(__file__).parent / "exercises" / model_type
        config_path = exercise_dir_path / "cfg.yaml"
        model_path = exercise_dir_path / "model.onnx"
        if not os.path.isfile(config_path):
            raise FileNotFoundError(config_path)
        with open(config_path, "r") as f:
            self.pose_cfg: Dict[str, Any] = yaml.safe_load(f)

        self.debug = debug
        self.user_height_cm = user_height or 0

        # --- hyper‑params --------------------------------------------
        g = self.pose_cfg.get
        self.memory_window_size = g("memory_window_size", 16)

        # --- ONNX model ---------------------------------------------
        self.model_type = model_type
        # self._pose_sequence = self.pose_cfg["pose_sequence"]
        providers = ["CUDAExecutionProvider"] if g("use_gpu", False) else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_names = [inpt.name for inpt in self.session.get_inputs()]
        if len(self.input_names) > 1:
            exercise_id_mapping = self.pose_cfg["exercise_id_mapping"]
            self._exercise_id = exercise_id_mapping.get(exercise, self.pose_cfg["default_exercise_id"])
        else:
            self._exercise_id = None
        self._seen_first_label = False

        self._feature_extractor = FeatureExtractorFactory.create(self.pose_cfg["feature_extractor"])
        self._model_output_idx = self.pose_cfg.get("model_output_idx", None)
        self._postprocessor = PostprocessorLegacy(self.pose_cfg, movement=self.model_type,
                                                  user_height=self.user_height_cm, logger=self.logger)

        self._initialize_state()

    # ------------------------------------------------------------------
    # STATE INITIALISATION
    # ------------------------------------------------------------------
    def _initialize_state(self) -> None:
        """Clear all rolling buffers and FSM counters."""
        self.memory: List[np.ndarray] = []
        self.center_memory: List[float] = []

        self.debug_memory: List[List[float]] = []

    # ------------------------------------------------------------------
    # PROCESS ONE FRAME
    # ------------------------------------------------------------------
    def process_frame(
            self,
            landmarks: np.ndarray,
            bbox_feature: float,
            frame_id: int,
            timestamp: float,
            bbox: List[float],
            img_height: int = 1
    ):
        """
        Ingest a pose frame → update FSM → return (rep_count, tag).
        """
        with Profiler("PoseAnalysisProcess"):
            fv = self.preprocess(landmarks)

            # maintain rolling window
            self.memory.append(fv)
            self.center_memory.append(bbox_feature)
            if len(self.memory) > self.memory_window_size:
                self.memory.pop(0)
                self.center_memory.pop(0)
            while len(self.memory) < self.memory_window_size:
                self.memory.append(fv)
                self.center_memory.append(bbox_feature)

            tag = self._infer_tag(np.expand_dims(np.asarray(self.memory, np.float32), 0))
            # TODO: This assumes label_strategy == middle, need to adjust
            com_y = self.center_memory[len(self.center_memory) // 2]
            self._postprocess(tag, frame_id, com_y, timestamp, bbox, landmarks, img_height)
        return self._postprocessor.rep_count, tag

    # ------------------------------------------------------------------
    # PREPROCESS & INFER
    # ------------------------------------------------------------------

    def preprocess(self, lms: np.ndarray):
        with Profiler("PoseAnalysisPreprocess"):
            features = self._feature_extractor.extract_online(lms)
        return features

    def _infer_tag(self, window: np.ndarray):
        with Profiler("PoseAnalysisInfer"):
            inputs_dict = {self.input_names[0]: window}
            if len(self.input_names) > 1:
                inputs_dict[self.input_names[1]] = np.array([self._exercise_id])
            model_result = self.session.run(None, input_feed=inputs_dict)[0]
            if self._model_output_idx is not None:
                model_result = model_result[:, self._model_output_idx, :]
            # handle varying output shapes: (B, C), (B, T, C), or (C,)
            model_result = np.squeeze(model_result)
            if model_result.ndim == 1:
                return int(np.argmax(model_result))
            return int(np.argmax(model_result, axis=-1).flat[0])

    # ------------------------------------------------------------------
    # FSM / POST-PROCESS
    # ------------------------------------------------------------------
    def _postprocess(self, tag: int, fid: int, com: float, ts: float, bbox: List[float], landmarks: np.ndarray, img_height: int = 1) -> None:
        """
        Finite-state-machine update for one frame.
        A “noise gate” keeps everything Unknown/Unlabeled until the first
        required label `pose_sequence[0]` appears.
        """
        with Profiler("PoseAnalysisPostprocess"):
            self._postprocessor.run(tag=tag, fid=fid, com=com, ts=ts, bbox=bbox, landmarks=landmarks, img_height=img_height)
            if self.seen_first_label:
                self.debug_memory.append([tag, com])
            else:
                self.debug_memory.append(
                            [-1, com]  # Unknown
                        )

    @property
    def rep_velocities(self):
        return self._postprocessor.rep_velocities

    @property
    def rep_paces_time(self):
        return self._postprocessor.rep_paces_time

    @property
    def rep_paces(self):
        return self._postprocessor.rep_paces

    @property
    def rep_count(self):
        return self._postprocessor.rep_count

    @property
    def tag_memory(self):
        return self._postprocessor.tag_memory

    @property
    def label_descriptions(self):
        return self._postprocessor.label_descriptions

    @property
    def seen_first_label(self):
        return self._postprocessor.seen_first_label