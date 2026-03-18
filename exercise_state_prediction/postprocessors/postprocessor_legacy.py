from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from utils.logging_utils import get_logger
from utils.profiler import Profiler
import logging

@dataclass
class Rep:
    boundaries: Tuple[int, int]
    n_frames: Dict[str, int]
    times: Dict[str, float]
    velocities: Dict[str, float]

class PostprocessorLegacy:
    def __init__(self, full_cfg: Dict[str, Any], movement: str, user_height: int = 0, logger: Optional[logging.Logger] = None):
        # Extract postprocessor config from full config
        self.pose_cfg = full_cfg.get("postprocessor", {})
        self.full_cfg = full_cfg  # Keep reference to full config for velocity_config
        self.user_height_cm = user_height
        self.logger = logger if logger is not None else get_logger(__name__)
        self.pose_sequence = self.pose_cfg["pose_sequence"]

        g = self.pose_cfg.get
        self.alpha = g("alpha", 0.9)
        self.flat_thresh = g("flat_thresh", 5e-4)
        self.max_invalid_transitions = g("max_invalid_transitions", 5)
        raw_min_bbox = g("min_bbox_change", 0.0)
        self.min_bbox_change = raw_min_bbox / 100 if raw_min_bbox > 1 else raw_min_bbox
        self.min_duration_up = g("min_duration_up", 1)
        self.min_duration_down = g("min_duration_down", 1)
        self._is_fix_labels = g("fix_labels", True)
        self._ignore_unlabeled = g("ignore_unlabeled", False)
        self.min_displacement_cm = g("min_displacement_cm", 0.0)

        # Load velocity configuration from full config (top level)
        self.velocity_cfg = full_cfg.get("velocity_config", {})
        self.velocity_method = self.velocity_cfg.get("method", "com")  # Default to COM for backward compatibility
        self.primary_joint = self.velocity_cfg.get("primary_joint", "LHip")
        self.velocity_axis = self.velocity_cfg.get("axis", "y")
        self.smoothing_method = self.velocity_cfg.get("smoothing", "ema")
        self.smoothing_alpha = self.velocity_cfg.get("smoothing_alpha", 0.3)
        self.calibration_ignore_labels = self.velocity_cfg.get("calibration_ignore_labels", [])
        self.use_rest_calibration = self.velocity_cfg.get("use_rest_calibration", True)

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
        self._seen_first_label = False
        self.global_ref_h_pixels = 0.0
        self.global_bone_h_pixels = 0.0
        self.max_bone_h_seen = 0.0 # Track the 'tallest' the person has stood
        self.last_img_height = 1080 # Default fallback
        self.torso_ratio = self.velocity_cfg.get("torso_ratio", 0.30)
        self.max_velocity_ms = self.velocity_cfg.get("max_velocity_threshold", 2.5) # m/s
        
        # Determine landmark indices for bone scaling
        target_names = self.pose_cfg.get("target_landmarks_names", [])
        self.neck_idx = target_names.index("Neck") if "Neck" in target_names else 1
        self.r_hip_idx = target_names.index("RHip") if "RHip" in target_names else 8
        self.l_hip_idx = target_names.index("LHip") if "LHip" in target_names else 11
        
        self._initialize_state()

    def run(self, tag: int, fid: int, com: float, ts: float, bbox: List[float], landmarks: np.ndarray = None, img_height: int = 1) -> List[Rep]:
        # Track last img_height for scalar fallbacks
        if img_height > 1:
            self.last_img_height = img_height
            
        # Normalize COM for consistency with joints
        com_norm = com / max(self.last_img_height, 1)
            
        with Profiler("PoseAnalysisPostprocess"):
            # ─── 0. Noise gate ──────────────────────────────────────────
            if not getattr(self, "_seen_first_label", False):
                if tag != self.pose_sequence[0]:
                    # record *consistent* dummy rows so tag & COM stay aligned
                    self.tag_memory_history.append(self.revert_label_descriptions["Unknown"])
                    self.center_mass_memory.append(com)
                    # Extract and store joint position
                    joint_pos = self._extract_joint_position(landmarks, img_height) if landmarks is not None else com
                    self.joint_position_memory.append(joint_pos)
                    self.timestamp_memory.append(ts)
                    self.frame_id_memory.append(fid)
                    self.bbox_memory.append(bbox)
                    self.debug_memory.append(
                        [self.revert_label_descriptions["Unknown"], com]
                    )
                    return self.reps
                # first real label observed: open the gate
                self._seen_first_label = True

            self.tag_memory_history.append(tag)
            self.center_mass_memory.append(com_norm)
            # Extract and store joint position
            joint_pos = self._extract_joint_position(landmarks, self.last_img_height) if landmarks is not None else com_norm
            self.joint_position_memory.append(joint_pos)
            self.timestamp_memory.append(ts)
            self.frame_id_memory.append(fid)
            self.debug_memory.append([tag, com_norm])
            self.bbox_memory.append(bbox)

            # Update Global Scaling Reference Height
            curr_h = abs(bbox[3] - bbox[1])
            is_rest = tag in self.rest_ids
            is_ignored = tag in self.calibration_ignore_labels

            # Bone-Based Calibration (Torso length)
            bone_h = 0.0
            is_vertical = False
            if landmarks is not None:
                # landmarks shape usually (17, 3) or (N, 3)
                if len(landmarks) == 17:
                    # COCO indices: 5 (LShoulder), 6 (RShoulder), 11 (LHip), 12 (RHip)
                    neck_pos = (landmarks[5] + landmarks[6]) / 2
                    mid_hip_pos = (landmarks[11] + landmarks[12]) / 2
                elif len(landmarks) > max(self.neck_idx, self.r_hip_idx, self.l_hip_idx):
                    neck_pos = landmarks[self.neck_idx]
                    mid_hip_pos = (landmarks[self.r_hip_idx] + landmarks[self.l_hip_idx]) / 2
                else: neck_pos = None

                if neck_pos is not None:
                    # Verticality Check: Ensure person isn't leaning (X-offset should be small compared to Y-offset)
                    dx = abs(neck_pos[0] - mid_hip_pos[0])
                    dy = abs(neck_pos[1] - mid_hip_pos[1])
                    # If leaning > 25 degrees, dx/dy will be > 0.46
                    is_vertical = dx < (0.35 * dy) if dy > 0 else False
                    
                    # Euclidean dist in pixels
                    bone_h = np.sqrt(dx**2 + dy**2)

            if curr_h > 0:
                can_update = not self.use_rest_calibration or (is_rest and not is_ignored)
                
                if can_update:
                    scaling_metric = self.velocity_cfg.get("bbox_scaling", "max")
                    alpha_calib = 0.05 if is_rest else 0.01

                    # Update BBox Reference (in Pixels)
                    if scaling_metric == "max":
                        self.global_ref_h_pixels = max(self.global_ref_h_pixels, curr_h)
                    elif self.global_ref_h_pixels == 0:
                        self.global_ref_h_pixels = curr_h
                    else:
                        self.global_ref_h_pixels = (1 - alpha_calib) * self.global_ref_h_pixels + alpha_calib * curr_h
                    
                    # Smart Bone Calibration:
                    # Ignore bone_h if it's physically impossible (e.g. > 50% of image height)
                    # or if it's a massive jump from the current average (noise filter)
                    is_sane = bone_h > 10 and bone_h < (0.6 * self.last_img_height)
                    if is_sane and self.global_bone_h_pixels > 0:
                         # If it's 30% bigger than current avg, it's likely noise
                         if bone_h > (1.3 * self.global_bone_h_pixels): is_sane = False

                    if is_vertical and is_sane:
                        # Update maximum known torso height with sanity
                        if self.max_bone_h_seen == 0:
                             self.max_bone_h_seen = bone_h
                        else:
                             # Slow adoption of a new 'Max' to avoid spikes
                             self.max_bone_h_seen = max(self.max_bone_h_seen, (0.95 * self.max_bone_h_seen + 0.05 * bone_h))
                        
                        # Only update the 'Active Ruler' (EMA) if we are near our max height
                        if bone_h > (0.85 * self.max_bone_h_seen):
                            if self.global_bone_h_pixels == 0:
                                self.global_bone_h_pixels = bone_h
                            else:
                                self.global_bone_h_pixels = (1 - alpha_calib) * self.global_bone_h_pixels + alpha_calib * bone_h

            if len(self.tag_memory_history) < self.state_threshold:
                return self.reps
            cur = max(set(self.tag_memory_history[-self.state_threshold:]),
                      key=self.tag_memory_history[-self.state_threshold:].count)

            if cur == self.previous_tag:
                return self.reps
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

        return self.reps

    def _initialize_state(self) -> None:
        """Clear all rolling buffers and FSM counters."""

        self.tag_memory_history: List[int] = []
        self.tag_memory = self.tag_memory_history  # compat alias
        self.center_mass_memory: List[float] = []
        self.joint_position_memory: List[float] = []  # NEW: Store joint positions for velocity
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
        self.reps: List[Rep] = []

        self.debug_memory: List[List[float]] = []

    def _handle_finished_cycle(self) -> None:
        if self._is_fix_labels:
            fixed = self._fix_labels()
        else:
            fixed = np.asarray(self.tag_memory_history, int)
        reps = self._find_valid_reps(fixed)
        if not reps:
            self._trim_buffers(len(fixed) // 2)
            return

        last = 0
        for rep in reps:
            last = max(last, rep["end_idx"])
            idx = self.rep_count + 1
            # Store absolute indices (relative to debug memory/global timeline)
            # abs_start = rep["start_idx"] + self.buffer_offset
            # abs_end = rep["end_idx"] + self.buffer_offset
            self.rep_boundaries[idx] = (rep["start_idx"], rep["end_idx"])
            self.rep_paces[idx] = rep["frames"]
            self.rep_paces_time[idx] = rep["times"]
            self.rep_velocities[idx] = rep["velocities"]
            self.reps.append(Rep(
                boundaries=self.rep_boundaries[idx],
                n_frames=rep["frames"],
                times=rep["times"],
                velocities=rep["velocities"]
            ))
            self.rep_count += 1

        self._trim_buffers(last + 1)

    def _trim_buffers(self, n: int) -> None:
        """Remove first *n* items from all rolling arrays and increment offset."""
        del self.tag_memory_history[:n]
        del self.center_mass_memory[:n]
        del self.joint_position_memory[:n]  # NEW: Also trim joint position memory
        del self.bbox_memory[:n]
        del self.timestamp_memory[:n]
        del self.frame_id_memory[:n]
        self.buffer_offset += n

    def _find_valid_reps(self, tags: np.ndarray) -> List[Dict[str, any]]:
        """
        Detect every full pose-sequence in *tags*, allowing long runs of each
        phase.  A rep is closed only after the contiguous block of
        `seq[-1]` **finishes** (optionally followed by Rest tags).
        """
        seq = self.pose_sequence
        rest = {self.revert_label_descriptions["Rest up"],
                self.revert_label_descriptions["Rest down"]}
        if self._ignore_unlabeled:
            rest.add(self.revert_label_descriptions["Unlabeled"])

        reps: List[Dict[str, any]] = []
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
                    for j in range(i + 1, N):
                        if tags[j] == seq[-1]:
                            end = j
                        elif tags[j] not in rest:
                            break

                    if self._validate_min_bbox_change(start, end):
                        rep_slice = tags[start:end + 1]
                        up = self.revert_label_descriptions["Going Up"]
                        down = self.revert_label_descriptions["Going Down"]
                        min_up = self.min_duration_up
                        min_down = self.min_duration_down
                        # Count contiguous frames for up/down (can be smarter if needed)
                        up_count = np.sum(rep_slice == up)
                        down_count = np.sum(rep_slice == down)
                        
                        # Validate duration AND physical displacement
                        if up_count >= min_up and down_count >= min_down:
                            if self._validate_min_displacement(start, end):
                                rep_data = self._calc_rep_metrics(tags[start:end + 1], start, end)
                                if rep_data is not None:
                                    reps.append(rep_data)
                                    self.logger.info(f'New rep: {reps[-1]}')
                                else: # Insane velocity discard
                                    pass
                            else:
                                self.logger.debug(
                                    f"Discarded candidate rep (start={start}, end={end}) due to low displacement"
                                )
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

    def _validate_min_displacement(self, s: int, e: int) -> bool:
        """Checks if the total vertical range of the rep exceeds the threshold."""
        if self.min_displacement_cm <= 0:
            return True

        if self.velocity_method == "joint" and len(self.joint_position_memory) > 0:
            seg = np.asarray(self.joint_position_memory[s:e + 1])
        else:
            seg = np.asarray(self.center_mass_memory[s:e + 1])

        # Final Scalar Logic (Prefer Bone Scaling)
        scaling_metric = self.velocity_cfg.get("bbox_scaling", "max")
        
        if scaling_metric == "bone" and self.global_bone_h_pixels > 50:
            # Distance_CM = Pixel_Delta * (Real_Torso_CM / Torso_Pixels)
            scalar = (self.user_height_cm * self.torso_ratio) / self.global_bone_h_pixels
        elif self.global_ref_h_pixels > 0:
            scalar = (self.user_height_cm * self.last_img_height) / self.global_ref_h_pixels
        else:
            return False

        total_range_cm = abs(np.max(seg) - np.min(seg)) * scalar
        return total_range_cm >= self.min_displacement_cm

    def _calc_rep_metrics(self, rep_tags: np.ndarray, s: int, e: int) -> Dict[str, any]:
        # Get processed metrics from velocity engine (which now returns durations too)
        metrics = self._compute_rep_velocities(s, e)
        
        if metrics is None:
            return None

        # Build the frame/secs dicts for the table report
        # We use the 'active' phase durations for synchronization
        frames = {
            "Going Up": metrics.get("ActiveFrames1", 0),
            "Going Down": metrics.get("ActiveFrames2", 0)
        }
        secs = {
            "Going Up": metrics.get("ActiveDuration1", 0.0),
            "Going Down": metrics.get("ActiveDuration2", 0.0)
        }
        
        # Map Phase names for backward compatibility in the logger
        vels = {
            "Phase 1": metrics.get("Phase 1", 0.0),
            "Phase 2": metrics.get("Phase 2", 0.0)
        }
        
        return {"frames": frames,
                "times": secs,
                "velocities": vels,
                "start_idx": self.frame_id_memory[s],
                "end_idx": self.frame_id_memory[e]}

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
        self.joint_position_memory.clear()  # NEW: Also clear joint position memory
        self.bbox_memory.clear()
        self.timestamp_memory.clear()
        self.frame_id_memory.clear()
        self.sequence_index = 0
        self.waiting_for_exit = False
        self.invalid_transition_counter = 0

    def _fix_labels(self) -> np.ndarray:
        tags = np.asarray(self.tag_memory_history, int)
        
        # Use joint position for label fixing if available, otherwise fallback to COM
        if self.velocity_method == "joint" and len(self.joint_position_memory) > 0:
            track_data = np.asarray(self.joint_position_memory, float)
            self.logger.debug("Using joint-based slope for label refinement")
        else:
            track_data = np.asarray(self.center_mass_memory, float)
            self.logger.debug("Using COM-based slope for label refinement")

        if tags.size == 0 or track_data.size < 2:
            return tags

        get = self.revert_label_descriptions
        unl, unk = get["Unlabeled"], get["Unknown"]
        start_label = self.pose_sequence[0]

        # Only start fixing after the first actual start label
        first_start_idx = next((i for i, t in enumerate(tags) if t == start_label), None)
        if first_start_idx is None:
            return tags

        # Smooth the tracking data for cleaner slope calculation
        diffs = np.diff(self._smooth(track_data))
        
        # Direction depends on exercise: for RDL/Deadlift [4,2], Down (4) is increasing Y
        # For Shoulder Press [2,4], Up (2) is decreasing Y
        up, down = get["Going Up"], get["Going Down"]
        rest_up, rest_down = get["Rest up"], get["Rest down"]

        fixed = tags.copy()
        for i in range(first_start_idx + 1, len(tags) - 1):
            if fixed[i] in (unl, unk):
                # Use a small window for slope stability
                left_idx = max(i - 1, 0)
                right_idx = min(i, len(diffs) - 1)
                slope = 0.5 * (diffs[left_idx] + diffs[right_idx])
                
                # Check for movement
                if abs(slope) > self.flat_thresh:
                    # Logic depends on coordinate direction (Y increases downwards in OpenCV)
                    if slope > 0: # Moving Down
                        fixed[i] = down
                    else: # Moving Up
                        fixed[i] = up
                else:
                    # Maintain state if stationary
                    fixed[i] = fixed[i-1] if fixed[i-1] in (up, down, rest_up, rest_down) else rest_up
        return fixed

    def _compute_rep_velocities(self, s: int, e: int) -> Dict[str, float]:
        """
        Computes velocities and active durations for a rep.
        Trims stationary frames from the start/end of phases for accuracy.
        """
        if self.user_height_cm <= 0:
            return {"Phase 1": 0.0, "Phase 2": 0.0}

        # Select data
        seg = np.asarray(self.joint_position_memory[s:e + 1]) if (self.velocity_method == "joint" and len(self.joint_position_memory) > 0) else np.asarray(self.center_mass_memory[s:e + 1])
        t = np.asarray(self.timestamp_memory[s:e + 1])
        
        # Final Scalar Logic (Prefer Bone Scaling)
        scaling_metric = self.velocity_cfg.get("bbox_scaling", "max")
        # Ensure we have a high-quality ruler (>50px torso) before trusting velocities
        if scaling_metric == "bone" and self.global_bone_h_pixels > 50:
            # scalar = Real_Torso_CM / Torso_Pixels
            scalar = (self.user_height_cm * self.torso_ratio) / self.global_bone_h_pixels
        elif self.global_ref_h_pixels > 0:
            scalar = (self.user_height_cm * self.last_img_height) / self.global_ref_h_pixels
        else:
            return {"Phase 1": 0.0, "Phase 2": 0.0}
        
        # Find peak
        peak_idx = np.argmax(seg) if self.pose_sequence == [4, 2] else np.argmin(seg)

        def calc_active_metrics(data, times):
            if len(data) < 2: return 0.0, 0, 0.0
            total_disp_cm = abs(data[-1] - data[0]) * scalar
            duration = max(times[-1] - times[0], 0.001)
            seg_fps = (len(times) - 1) / duration

            # Windowing logic to find the "active" lift time
            window_size = 3
            if len(data) < 5: 
                v = (total_disp_cm / duration) / 100.0 if total_disp_cm > 1.0 else 0.0
                return v, len(data), duration

            kernel = np.ones(window_size) / window_size
            smoothed_data = np.convolve(data, kernel, mode='same')
            diffs = np.abs(np.diff(smoothed_data)) * scalar
            vel_signal = diffs * seg_fps
            
            peak_v = np.max(vel_signal) if len(vel_signal) > 0 else 0
            threshold = max(2.5, 0.12 * peak_v) # Standard VBT noise floor
            
            moving_mask = vel_signal > threshold
            active_indices = np.where(moving_mask)[0]
            
            if len(active_indices) < 2:
                if total_disp_cm > 3.0: return (total_disp_cm / duration) / 100.0, len(data), duration
                return 0.0, len(data), duration

            start_i = active_indices[0]
            end_i = active_indices[-1] + 1
            
            active_dist = abs(data[end_i] - data[start_i]) * scalar
            active_dur = times[end_i] - times[start_i]
            active_frames = end_i - start_i
            
            vel = (active_dist / max(active_dur, 0.05)) / 100.0
            return vel, active_frames, active_dur

        v1, f1, d1 = calc_active_metrics(seg[:peak_idx + 1], t[:peak_idx + 1])
        v2, f2, d2 = calc_active_metrics(seg[peak_idx:], t[peak_idx:])

        # Sanity Check: If velocities are physically impossible for this lift (> 2.5 m/s), 
        # it's likely tracking noise or bar-dropping. Discard.
        if v1 > self.max_velocity_ms or v2 > (self.max_velocity_ms * 1.5): # Eccentric can be slightly faster
             self.logger.warning(f"Discarding rep due to insane velocity: P1={v1:.2f}, P2={v2:.2f}")
             return None

        # Log identifying parity
        self.logger.info(f"Report Sync: P1={v1:.2f} ({f1} fr / {d1:.2f}s), P2={v2:.2f} ({f2} fr / {d2:.2f}s) | TorsoPx={self.global_bone_h_pixels:.1f}")

        return {
            "Phase 1": v1, "Phase 2": v2,
            "ActiveFrames1": f1, "ActiveFrames2": f2,
            "ActiveDuration1": d1, "ActiveDuration2": d2
        }

    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        roll = arr[0]
        for i, v in enumerate(arr):
            roll = self.alpha * v + (1 - self.alpha) * roll
            out[i] = roll
        return out

    def _extract_joint_position(self, landmarks: np.ndarray, img_height: int = 1) -> float:
        """Extract specific joint position for velocity calculation."""
        if landmarks is None or len(landmarks) == 0:
            return 0.0
        
        # Map joint names to landmark indices (COCO format - 17 keypoints)
        joint_mapping = {
            "LHip": 11, "RHip": 12,
            "LWrist": 9, "RWrist": 10,
            "LAnkle": 15, "RAnkle": 16,
        }
        
        # Dual-joint fallback pairs
        fallbacks = {
            "LWrist": "RWrist", "RWrist": "LWrist",
            "LHip": "RHip", "RHip": "LHip",
            "LAnkle": "RAnkle", "RAnkle": "LAnkle"
        }
        
        def get_pos(name):
            idx = joint_mapping.get(name)
            if idx is not None and idx < len(landmarks) and landmarks[idx, 2] > 0.3: # Lower threshold for lockout reach
                # Return normalized Y position
                return float(landmarks[idx, 1]) / max(img_height, 1), float(landmarks[idx, 2])
            return None, 0.0

        # Try primary joint
        joint_pos, confidence = get_pos(self.primary_joint)
        
        # Fallback to secondary joint if primary is poor
        if joint_pos is None:
            secondary = fallbacks.get(self.primary_joint)
            if secondary:
                joint_pos, confidence = get_pos(secondary)
                if joint_pos is not None:
                    self.logger.debug(f"Primary {self.primary_joint} occluded, using fallback {secondary}")

        # If we found a valid joint pos (either primary or fallback)
        if joint_pos is not None:
            # Apply smoothing if enabled
            if self.smoothing_method == "ema" and len(self.joint_position_memory) > 0:
                prev_pos = self.joint_position_memory[-1]
                smoothed_pos = self.smoothing_alpha * joint_pos + (1 - self.smoothing_alpha) * prev_pos
                return smoothed_pos
            return joint_pos
        else:
            # Log why joint extraction failed
            primary_idx = joint_mapping.get(self.primary_joint)
            if primary_idx is not None:
                if primary_idx >= len(landmarks):
                    self.logger.warning(f"Joint {self.primary_joint}[{primary_idx}] index out of range (landmarks: {len(landmarks)})")
                else:
                    confidence = float(landmarks[primary_idx, 2])
                    self.logger.warning(f"Joint {self.primary_joint}[{primary_idx}] low confidence: {confidence:.3f} < 0.5")
            else:
                self.logger.warning(f"Joint {self.primary_joint} not found in joint mapping")
            
            # Fallback: use previous position if available
            if len(self.joint_position_memory) > 0:
                return self.joint_position_memory[-1]
            return 0.0

    @property
    def seen_first_label(self):
        return self._seen_first_label
