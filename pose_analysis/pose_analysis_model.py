import os
import yaml
import numpy as np
import onnxruntime as ort
import logging
from typing import Dict, Any, List, Optional
from utils.profiler import Profiler
from utils.logging_utils import get_logger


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

    def __init__(self, config_path: str = "pose_analysis/pose_analysis_config.yaml",
                 model_type: str = "squat", user_height: int = 0,
                 debug: bool = False, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger("PoseAnalysisModel", log_dir="logs",
                                           level=logging.DEBUG if debug else logging.INFO)
        if not os.path.isfile(config_path):
            raise FileNotFoundError(config_path)
        with open(config_path, "r") as f:
            self.pose_cfg: Dict[str, Any] = yaml.safe_load(f)

        self.debug = debug
        self.user_height_cm = user_height or 0

        # --- hyper‑params --------------------------------------------
        g = self.pose_cfg.get
        self.alpha = g("alpha", 0.9)
        self.beta = g("beta", 0.1)
        self.memory_window_size = g("memory_window_size", 16)
        self.flat_thresh = g("flat_thresh", 5e-4)
        self.min_history = g("min_history", 3)
        self.max_invalid_transitions = g("max_invalid_transitions", 5)
        self.post_rep_process = g("post_rep_process", False)
        raw_min_bbox = g("min_bbox_change", 0.0)
        self.min_bbox_change = raw_min_bbox / 100 if raw_min_bbox > 1 else raw_min_bbox
        self.min_duration_up = g("min_duration_up", 1)
        self.min_duration_down = g("min_duration_down", 1)
        self.pose_size = self.pose_cfg["pose_size"] + len(self.pose_cfg["features"])

        # --- label maps ---------------------------------------------
        self.label_descriptions: Dict[int, str] = {
                                                      int(k): v for k, v in
                                                      self.pose_cfg.get("label_descriptions", {}).items()
                                                  } or {-1: "Unknown", 0: "Unlabeled", 1: "Rest up", 2: "Going Up",
                                                        3: "Rest down", 4: "Going Down", 5: "Special"}
        self.revert_label_descriptions = {v: k for k, v in self.label_descriptions.items()}
        self.rest_ids = {
            self.revert_label_descriptions["Rest up"],
            self.revert_label_descriptions["Rest down"],
            self.revert_label_descriptions["Unlabeled"],
            self.revert_label_descriptions["Unknown"],
        }

        # --- ONNX model ---------------------------------------------
        self.model_type = model_type
        model_path, self.pose_sequence = self._select_model(model_type)
        providers = ["CUDAExecutionProvider"] if g("use_gpu", False) else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._seen_first_label = False

        self._initialize_state()

    # ------------------------------------------------------------------
    # STATE INITIALISATION
    # ------------------------------------------------------------------
    def _initialize_state(self) -> None:
        """Clear all rolling buffers and FSM counters."""
        self.memory: List[np.ndarray] = []
        self.center_memory: List[float] = []

        self.tag_memory_history: List[int] = []
        self.tag_memory = self.tag_memory_history  # compat alias
        self.center_mass_memory: List[float] = []
        self.bbox_memory: List[float] = []
        self.timestamp_memory: List[float] = []
        self.frame_id_memory: List[int] = []

        # FSM counters
        self.sequence_index = 0
        self.rep_count = 0
        self.previous_tag = -1
        self.buffer_offset = 0
        self.waiting_for_exit = False  # NEW flag
        self.invalid_transition_counter = 0  # NEW counter
        self.state_threshold = self.pose_cfg.get("state_threshold", 1)
        self._seen_first_label = False

        # Per-state durations / metrics
        self.durations = {i: 0 for i in range(6)}
        self.durations_time = {i: 0.0 for i in range(6)}
        self.rep_paces: Dict[int, Dict[str, int]] = {}
        self.rep_boundaries: Dict[int, Dict[str, int]] = {}
        self.rep_paces_time: Dict[int, Dict[str, float]] = {}
        self.rep_velocities: Dict[int, Dict[str, float]] = {}

        self.factor_xy = np.ones(3)
        self.debug_memory: List[List[float]] = []

    # ------------------------------------------------------------------
    # MODEL SELECTION
    # ------------------------------------------------------------------

    def _select_model(self, model_type: str):
        m = {
            "squat": (self.pose_cfg["squat_model_path"], self.pose_cfg["pose_sequence_squat"]),
            "deadlift": (self.pose_cfg["deadlift_model_path"], self.pose_cfg["pose_sequence_deadlift"]),
            "shoulder": (self.pose_cfg["shoulder_model_path"], self.pose_cfg["pose_sequence_shoulder"]),
            "clean": (self.pose_cfg["clean_model_path"], self.pose_cfg["pose_sequence_clean"]),
        }
        if model_type not in m:
            raise ValueError(model_type)
        mp, seq = m[model_type]
        if not os.path.isfile(mp):
            raise FileNotFoundError(mp)
        return mp, seq

    # ------------------------------------------------------------------
    # PUBLIC: RESET
    # ------------------------------------------------------------------
    def reset(
            self,
            model_type: Optional[str] = None,
            user_height: Optional[int] = None,
    ) -> None:
        """
        Clear all internal buffers and (optionally) switch to a different
        exercise model.

        Parameters
        ----------
        model_type : str, optional
            New exercise type: "squat", "deadlift", "shoulder", or "clean".
            If None, keep the currently-loaded model.
        user_height : int, optional
            Athlete height in centimetres (used for velocity scaling).
            If None, keep the previous value.
        """
        # 1) Update user height if provided
        if user_height is not None:
            self.user_height_cm = user_height

        # 2) Reload ONNX if a different model is requested
        if model_type and model_type != self.model_type:
            self.model_type = model_type
            model_path, self.pose_sequence = self._select_model(model_type)
            providers = ["CUDAExecutionProvider"] if self.pose_cfg.get("use_gpu", False) \
                else ["CPUExecutionProvider"]
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Model file does not exist: {model_path}")
            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.logger.info(f"Switched pose model to '{model_type}' → {model_path}")

        # 3) Clear FSM / rolling buffers
        self._initialize_state()

    # ------------------------------------------------------------------
    # FEATURE ENGINEERING HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_angle(a, b, c):
        a, b, c = map(np.array, (a, b, c))
        ba, bc = a - b, c - b
        return np.degrees(
            np.arccos(np.clip(np.dot(ba, bc) / ((np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8), -1, 1)))

    @staticmethod
    def _calculate_distance(a, b):
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    @staticmethod
    def _distance_between_line_segments(a1, a2, b1, b2):
        return float(min(np.linalg.norm(np.array(p) - np.array(q)) for p in (a1, a2) for q in (b1, b2)))

    @staticmethod
    def _point_to_line_segment_distance(a, b, c):
        a, b, c = map(np.array, (a, b, c))
        t = np.clip(np.dot(c - a, b - a) / (np.dot(b - a, b - a) + 1e-8), 0, 1)
        return float(np.linalg.norm(c - (a + t * (b - a))))

    def _calculate_features(self, lms: np.ndarray):
        feats = []
        for f in self.pose_cfg["features"]:
            pts = [lms[i][:f["dimension"]] for i in f["points"]]
            t = f["type"]
            if t == "angle":
                feats.append(self._calculate_angle(*pts))
            elif t == "distance":
                feats.append(self._calculate_distance(*pts))
            elif t == "line_distance":
                feats.append(self._distance_between_line_segments(*pts))
            elif t == "point_to_line_distance":
                feats.append(self._point_to_line_segment_distance(*pts))
        return np.asarray(feats, np.float32)

    # ------------------------------------------------------------------
    # PROCESS ONE FRAME
    # ------------------------------------------------------------------
    def process_frame(
            self,
            landmarks: np.ndarray,
            bbox_feature: float,
            frame_id: int,
            timestamp: float,
            bbox: List[float]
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
            com_y = self.center_memory[len(self.center_memory) // 2]
            self._postprocess(tag, frame_id, com_y, timestamp, bbox)
        return self.rep_count, tag

    # ------------------------------------------------------------------
    # PREPROCESS & INFER
    # ------------------------------------------------------------------

    def preprocess(self, lms: np.ndarray):
        with Profiler("PoseAnalysisPreprocess"):
            if lms.size == 0:
                return np.zeros(self.pose_size, np.float32)
            centered = lms - lms.mean(0)
            self.factor_xy = self.beta * self.factor_xy + (1 - self.beta) * np.max(np.abs(centered), 0)
            self.factor_xy[self.factor_xy == 0] = 1
            norm = centered / self.factor_xy
            norm[..., -1] = lms[..., -1]
        return np.concatenate([norm.flatten(), self._calculate_features(lms)]).astype(np.float32)

    def _infer_tag(self, window: np.ndarray):
        with Profiler("PoseAnalysisInfer"):
            return int(np.argmax(self.session.run(None, {self.input_name: window})[0], 1)[0])

    # ------------------------------------------------------------------
    # FSM / POST-PROCESS
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # FSM / POST-PROCESS
    # ------------------------------------------------------------------
    def _postprocess(self, tag: int, fid: int, com: float, ts: float, bbox: List[float]) -> None:
        """
        Finite-state-machine update for one frame.
        A “noise gate” keeps everything Unknown/Unlabeled until the first
        required label `pose_sequence[0]` appears.
        """
        with Profiler("PoseAnalysisPostprocess"):
            # ─── 0. Noise gate ──────────────────────────────────────────
            if not getattr(self, "_seen_first_label", False):
                if tag != self.pose_sequence[0]:
                    # record *consistent* dummy rows so tag & COM stay aligned
                    self.tag_memory_history.append(self.revert_label_descriptions["Unknown"])
                    self.center_mass_memory.append(com)
                    self.timestamp_memory.append(ts)
                    self.frame_id_memory.append(fid)
                    self.bbox_memory.append(bbox)
                    self.debug_memory.append(
                        [self.revert_label_descriptions["Unknown"], com]
                    )
                    return
                # first real label observed: open the gate
                self._seen_first_label = True

            # ─── 1. Roll traces ─────────────────────────────────────────
            self.tag_memory_history.append(tag)
            self.center_mass_memory.append(com)
            self.timestamp_memory.append(ts)
            self.frame_id_memory.append(fid)
            self.debug_memory.append([tag, com])
            self.bbox_memory.append(bbox)

            if len(self.tag_memory_history) < self.state_threshold:
                return

            cur = max(set(self.tag_memory_history[-self.state_threshold:]),
                      key=self.tag_memory_history[-self.state_threshold:].count)

            if cur == self.previous_tag:
                return
            self.previous_tag = cur

            rest_ids = self.rest_ids
            expected = self.pose_sequence[self.sequence_index]

            # --- collecting sequence -------------------------------------
            if not self.waiting_for_exit:
                if cur == expected:
                    self.sequence_index += 1
                    if self.sequence_index == len(self.pose_sequence):
                        # entered last phase – now wait to leave it
                        self.sequence_index = len(self.pose_sequence) - 1
                        self.waiting_for_exit = True
                        self.invalid_transition_counter = 0
                elif cur == self.pose_sequence[0]:
                    self.sequence_index = 1
                elif cur in rest_ids:
                    pass
                else:
                    self.sequence_index = 0

            # --- waiting to exit last phase ------------------------------
            else:
                if cur == self.pose_sequence[-1]:
                    # still in the last active phase
                    self.invalid_transition_counter += 1
                    if self.invalid_transition_counter >= self.max_invalid_transitions:
                        self._reset_cycle_buffers()  # abort
                elif cur in rest_ids:
                    # ► we left the last phase into Rest ⇒ complete rep
                    self._handle_finished_cycle()
                    self.waiting_for_exit = False
                    self.sequence_index = 0 if cur in rest_ids else 1
                else:
                    # left last phase into some other valid label
                    self._handle_finished_cycle()
                    self.waiting_for_exit = False
                    self.sequence_index = 1 if cur == self.pose_sequence[0] else 0

    # ------------------------------------------------------------------
    # REP EXTRACTION / METRICS
    # ------------------------------------------------------------------
    def _handle_finished_cycle(self) -> None:
        fixed = self._fix_labels()
        reps = self._find_valid_reps(fixed)
        if not reps:
            self._trim_buffers(len(fixed) // 2)
            return

        last = 0
        for rep in reps:
            last = max(last, rep["end_idx"])
            idx = self.rep_count + 1
            # Store absolute indices (relative to debug memory/global timeline)
            abs_start = rep["start_idx"] + self.buffer_offset
            abs_end = rep["end_idx"] + self.buffer_offset
            self.rep_boundaries[idx] = (abs_start, abs_end)
            self.rep_paces[idx] = rep["frames"]
            self.rep_paces_time[idx] = rep["times"]
            self.rep_velocities[idx] = rep["velocities"]
            self.rep_count += 1

        self._trim_buffers(last + 1)

    def _trim_buffers(self, n: int) -> None:
        """Remove first *n* items from all rolling arrays and increment offset."""
        del self.tag_memory_history[:n]
        del self.center_mass_memory[:n]
        del self.bbox_memory[:n]
        del self.timestamp_memory[:n]
        del self.frame_id_memory[:n]
        self.buffer_offset += n

    def _find_valid_reps(self, tags: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect every full pose-sequence in *tags*, allowing long runs of each
        phase.  A rep is closed only after the contiguous block of
        `seq[-1]` **finishes** (optionally followed by Rest tags).
        """
        seq = self.pose_sequence
        rest = {self.revert_label_descriptions["Rest up"],
                self.revert_label_descriptions["Rest down"]}

        reps: List[Dict[str, Any]] = []
        idx = 0  # next element of seq we expect
        start = None  # start index of current candidate
        i = 0
        N = len(tags)

        while i < N:
            t = tags[i]

            # ----------------------------------------------------------
            # ignore rests everywhere
            # ----------------------------------------------------------
            if t in rest:
                i += 1
                continue

            # ----------------------------------------------------------
            # collect sequence
            # ----------------------------------------------------------
            if t == seq[idx]:
                if idx == 0:
                    start = i  # mark beginning
                idx += 1

                # --------------------------------------------------
                # full sequence encountered – now extend 'i' forward
                # through the whole block of seq[-1] (+ rests)
                # --------------------------------------------------
                if idx == len(seq):
                    end = i
                    j = i + 1
                    while j < N and (tags[j] == seq[-1] or tags[j] in rest):
                        end = j
                        j += 1

                    if self._validate_min_bbox_change(start, end):
                        rep_slice = tags[start:end + 1]
                        up = self.revert_label_descriptions["Going Up"]
                        down = self.revert_label_descriptions["Going Down"]
                        min_up = self.min_duration_up
                        min_down = self.min_duration_down
                        # Count contiguous frames for up/down (can be smarter if needed)
                        up_count = np.sum(rep_slice == up)
                        down_count = np.sum(rep_slice == down)
                        if up_count >= min_up and down_count >= min_down:
                            reps.append(
                                self._calc_rep_metrics(tags[start:end + 1], start, end)
                            )
                            self.logger.info(f'New rep: {reps[-1]}')
                        else:
                            self.logger.debug(
                                f"Discarded candidate rep (start={start}, end={end}) due to durations: "
                                f"up_count={up_count}, min_up={min_up}; down_count={down_count}, min_down={min_down}"
                            )

                    # restart search AFTER the block we just consumed
                    i = j
                    idx, start = 0, None
                    continue  # skip normal i++ at bottom

            # ----------------------------------------------------------
            # still in previous phase – just wait
            # ----------------------------------------------------------
            elif idx > 0 and t == seq[idx - 1]:
                pass

            # ----------------------------------------------------------
            # mismatch → maybe start a new sequence
            # ----------------------------------------------------------
            else:
                idx, start = (1, i) if t == seq[0] else (0, None)

            i += 1  # advance loop

        return reps

    def _calc_rep_metrics(self, rep_tags: np.ndarray, s: int, e: int) -> Dict[str, Any]:
        frames, secs = {}, {}
        cur = rep_tags[0]
        f0, t0 = self.frame_id_memory[s], self.timestamp_memory[s]
        for j in range(1, len(rep_tags)):
            if rep_tags[j] != cur:
                lbl = self.label_descriptions[cur]
                frames[lbl] = self.frame_id_memory[s + j] - f0
                secs[lbl] = self.timestamp_memory[s + j] - t0
                cur = rep_tags[j]
                f0, t0 = self.frame_id_memory[s + j], self.timestamp_memory[s + j]
        lbl = self.label_descriptions[cur]
        frames[lbl] = self.frame_id_memory[e] - f0 + 1
        secs[lbl] = self.timestamp_memory[e] - t0
        return {"frames": frames,
                "times": secs,
                "velocities": self._compute_rep_velocities(s, e),
                "start_idx": s,
                "end_idx": e}

    # ------------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------------
    def _validate_min_bbox_change(self, s: int, e: int) -> bool:
        seg = self.bbox_memory[s:e + 1]
        # get heights array from bbox list
        heights = [abs(b[3] - b[1]) for b in seg]  # assuming [x1, y1, x2, y2]
        if not heights: return False
        max_h, min_h = max(heights), min(heights)
        if max_h == 0: return False
        return (max_h - min_h) / max_h >= self.min_bbox_change

    def _reset_cycle_buffers(self) -> None:
        """Full abort – drop all traces and reset FSM."""
        self.tag_memory_history.clear()
        self.center_mass_memory.clear()
        self.bbox_memory.clear()
        self.timestamp_memory.clear()
        self.frame_id_memory.clear()
        self.sequence_index = 0
        self.waiting_for_exit = False
        self.invalid_transition_counter = 0

    # ------------------------------------------------------------------
    # LABEL CORRECTION
    # ------------------------------------------------------------------
    def _fix_labels(self) -> np.ndarray:
        tags = np.asarray(self.tag_memory_history, int)
        com = np.asarray(self.center_mass_memory, float)
        if tags.size == 0:
            return tags

        get = self.revert_label_descriptions
        unl, unk = get["Unlabeled"], get["Unknown"]
        start_label = self.pose_sequence[0]

        # Only start fixing after the first actual start label
        first_start_idx = next((i for i, t in enumerate(tags) if t == start_label), None)
        if first_start_idx is None:
            # No real start label ever seen—don't fix anything
            return tags

        diffs = np.diff(self._smooth(com))
        up, down = get["Going Up"], get["Going Down"]
        rest_up, rest_down = get["Rest up"], get["Rest down"]

        fixed = tags.copy()
        for i in range(first_start_idx + 1, len(tags) - 1):
            if fixed[i] in (unl, unk):
                left_idx = max(i - 1, 0)
                right_idx = min(i, len(diffs) - 1)
                slope = 0.5 * (diffs[left_idx] + diffs[right_idx])
                if slope > self.flat_thresh:
                    fixed[i] = down
                elif slope < -self.flat_thresh:
                    fixed[i] = up
                else:
                    fixed[i] = rest_up if fixed[i - 1] in (up, rest_up) else rest_down
        return fixed

    # ------------------------------------------------------------------
    # VELOCITY
    # ------------------------------------------------------------------
    def _compute_rep_velocities(self, s: int, e: int) -> Dict[str, float]:
        """
        Computes velocities for a rep using cm-per-px scaling from bbox heights.
        Returns: dict with values in m/s.
        """
        if self.user_height_cm <= 0:
            return {"Velocity Up": 0.0, "Velocity Down": 0.0}

        seg = np.asarray(self.center_mass_memory[s:e + 1])
        t = np.asarray(self.timestamp_memory[s:e + 1])
        bbox_seg = self.bbox_memory[s:e + 1]
        heights = np.array([abs(b[3] - b[1]) for b in bbox_seg])  # assuming [x1, y1, x2, y2]
        h_pix = heights.max() - heights.min()

        if h_pix == 0 or len(seg) < 3:
            return {"Velocity Up": 0.0, "Velocity Down": 0.0}

        cm_per_px = self.user_height_cm / h_pix
        self.logger.info(f'Got cm to px convert value: {cm_per_px}')
        peak = np.argmax(seg) if self.pose_sequence == [4, 2] else np.argmin(seg)
        down_cm = abs(seg[peak] - seg[0]) * cm_per_px
        up_cm = abs(seg[-1] - seg[peak]) * cm_per_px
        self.logger.info(f'Got down in cm and up cm as {down_cm}/{up_cm}')
        v_down = down_cm / max(t[peak] - t[0], 1e-3) / 100.0
        v_up = up_cm / max(t[-1] - t[peak], 1e-3) / 100.0
        return {"Velocity Down": v_down, "Velocity Up": v_up}

    # ------------------------------------------------------------------
    # SMOOTH
    # ------------------------------------------------------------------
    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        roll = arr[0]
        for i, v in enumerate(arr):
            roll = self.alpha * v + (1 - self.alpha) * roll
            out[i] = roll
        return out
