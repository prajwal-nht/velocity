from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from utils.logging_utils import get_logger
from utils.profiler import Profiler
import logging
from scipy.signal import savgol_filter

@dataclass
class Rep:
    boundaries: Tuple[int, int]
    n_frames: Dict[str, int]
    times: Dict[str, float]
    velocities: Dict[str, float]
    rom_cm: Optional[float] = 0.0
    rom_in: Optional[float] = 0.0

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
        self.calib_factor = self.velocity_cfg.get("calibration_factor", 1.0)
        self.use_rest_calibration = self.velocity_cfg.get("use_rest_calibration", False)
        
        # Savitzky-Golay parameters
        self.savgol_window = self.velocity_cfg.get("savgol_window_size", 7)
        self.savgol_polyorder = self.velocity_cfg.get("savgol_polyorder", 2)

        self.label_descriptions: Dict[int, str] = {
                                                      int(k): v for k, v in
                                                      self.pose_cfg.get("label_descriptions", {}).items()
                                                  } or {-1: "Unknown", 0: "Unlabeled", 1: "Rest up", 2: "Going Up",
                                                        3: "Rest down", 4: "Going Down", 5: "Special"}
        self.revert_label_descriptions = {v: k for k, v in self.label_descriptions.items()}
        
        # Derive rest_ids from pose_sequence: anything NOT in the sequence is a rest state
        # Always include Unknown (-1) and Unlabeled (0) as rest
        active_ids = set(self.pose_sequence)
        self.rest_ids = {-1, 0}  # Unknown, Unlabeled
        for label_id in self.label_descriptions.keys():
            if label_id not in active_ids and label_id not in {-1, 0}:
                self.rest_ids.add(label_id)
        self._seen_first_label = False
        self.global_ref_h_pixels = 0.0 # Stable running height for scaling
        self.last_img_height = 1080 # Default for safety
        self._initialize_state()

    def run(self, tag: int, fid: int, com: float, ts: float, bbox: List[float], landmarks: np.ndarray = None, img_height: int = 1) -> List[Rep]:
        # Track actual image resolution for universal scaling
        if img_height > 1:
            self.last_img_height = img_height

        with Profiler("PoseAnalysisPostprocess"):
            # ─── 0. Noise gate ──────────────────────────────────────────
            if not getattr(self, "_seen_first_label", False):
                # Wake up if we see the first sequence label OR any non-rest label
                is_valid_start = (tag == self.pose_sequence[0])
                is_not_rest = (tag not in self.rest_ids)
                
                if not (is_valid_start or is_not_rest):
                    # record *consistent* dummy rows so tag & COM stay aligned
                    self.tag_memory_history.append(-1)  # Unknown
                    self.center_mass_memory.append(com)
                    # Extract and store joint position
                    joint_pos = self._extract_joint_position(landmarks, img_height) if landmarks is not None else com
                    self.joint_position_memory.append(joint_pos)
                    self.timestamp_memory.append(ts)
                    self.frame_id_memory.append(fid)
                    self.bbox_memory.append(bbox)
                    self.debug_memory.append(
                        [-1, com]  # Unknown
                    )
                    return self.reps
                # first real label observed: open the gate
                self._seen_first_label = True

            # ─── 1. Roll traces ─────────────────────────────────────────
            self.tag_memory_history.append(tag)
            self.center_mass_memory.append(com)
            # Extract and store joint position
            joint_pos = self._extract_joint_position(landmarks, img_height) if landmarks is not None else com
            self.joint_position_memory.append(joint_pos)
            self.timestamp_memory.append(ts)
            self.frame_id_memory.append(fid)
            self.debug_memory.append([tag, com])
            self.bbox_memory.append(bbox)

            # --- STABLE SKELETON CALIBRATION: Only update reference height when standing (Rest Up) ---
            rest_up_id = self.revert_label_descriptions.get("Rest up", 1)
            if self.use_rest_calibration and tag == rest_up_id and landmarks is not None:
                # Use Shoulder-to-Ankle distance as a stable biometric reference
                # This is much more accurate than Bounding Box which includes noisy floor pixels.
                try:
                    l_sh, r_sh = landmarks[5, 1], landmarks[6, 1]
                    l_an, r_an = landmarks[15, 1], landmarks[16, 1]
                    l_sh_c, r_sh_c = landmarks[5, 2], landmarks[6, 2]
                    l_an_c, r_an_c = landmarks[15, 2], landmarks[16, 2]

                    # Only calibrate if joints are visible
                    if (l_sh_c > 0.5 or r_sh_c > 0.5) and (l_an_c > 0.5 or r_an_c > 0.5):
                        avg_sh = (l_sh + r_sh) / 2 if (l_sh_c > 0.5 and r_sh_c > 0.5) else (l_sh if l_sh_c > 0.5 else r_sh)
                        avg_an = (l_an + r_an) / 2 if (l_an_c > 0.5 and r_an_c > 0.5) else (l_an if l_an_c > 0.5 else r_an)
                        skeleton_h = abs(avg_an - avg_sh)
                        
                        if skeleton_h > 100: # Sanity check for minimum pixel height
                            # Shoulder-to-Ankle is approx 78% of total height in standing stance
                            virtual_h = skeleton_h / 0.78
                            
                            if self.global_ref_h_pixels == 0:
                                self.global_ref_h_pixels = virtual_h
                            else:
                                alpha_calib = 0.05
                                self.global_ref_h_pixels = (1 - alpha_calib) * self.global_ref_h_pixels + alpha_calib * virtual_h
                except:
                    pass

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
        self.joint_position_memory: List[float] = []  
        self.bbox_memory: List[float] = []
        self.timestamp_memory: List[float] = []
        self.frame_id_memory: List[int] = []

        # Global scale state
        self.global_ref_h_pixels = 0.0
        self.last_img_height = 1080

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
                velocities=rep["velocities"],
                rom_cm=rep.get("rom_cm", 0.0),
                rom_in=rep.get("rom_in", 0.0)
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
        # Use pre-computed rest_ids (derived from pose_sequence in __init__)
        # instead of hardcoded "Rest up"/"Rest down" lookups
        rest = set(self.rest_ids)
        if self._ignore_unlabeled:
            rest.add(0)  # Unlabeled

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
                        # Use pose_sequence indices for duration validation
                        phase1_id = self.pose_sequence[0]
                        phase2_id = self.pose_sequence[-1]
                        min_phase1 = self.min_duration_up if phase1_id == self.pose_sequence[0] else self.min_duration_down
                        min_phase2 = self.min_duration_down if phase2_id == self.pose_sequence[-1] else self.min_duration_up
                        
                        # Count frames for each phase
                        phase1_count = np.sum(rep_slice == phase1_id)
                        phase2_count = np.sum(rep_slice == phase2_id)
                        
                        # Validate duration AND physical displacement
                        if phase1_count >= min_phase1 and phase2_count >= min_phase2:
                            if self._validate_min_displacement(start, end):
                                reps.append(
                                    self._calc_rep_metrics(tags[start:end + 1], start, end)
                                )
                                self.logger.info(f'New rep: {reps[-1]}')
                            else:
                                self.logger.debug(
                                    f"Discarded candidate rep (start={start}, end={end}) due to low displacement"
                                )
                        else:
                            self.logger.debug(
                                f"Discarded candidate rep (start={start}, end={end}) due to durations: "
                                f"phase1_count={phase1_count}, min_phase1={min_phase1}; "
                                f"phase2_count={phase2_count}, min_phase2={min_phase2}"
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

        # Use the same logic as velocity for consistency
        if self.velocity_method == "joint" and len(self.joint_position_memory) > 0:
            seg = np.asarray(self.joint_position_memory[s:e + 1])
        else:
            seg = np.asarray(self.center_mass_memory[s:e + 1])

        bbox_seg = self.bbox_memory[s:e + 1]
        heights = np.array([abs(b[3] - b[1]) for b in bbox_seg])
        scaling_metric = self.velocity_cfg.get("bbox_scaling", "max")
        
        # Update Global Scaling Reference Height (EMA)
        # ONLY if not using rest-based calibration (which happens in run())
        if not self.use_rest_calibration:
            curr_h = abs(bbox_seg[-1][3] - bbox_seg[-1][1])
            if curr_h > 0:
                if self.global_ref_h_pixels == 0:
                    self.global_ref_h_pixels = curr_h
                else:
                    alpha_calib = 0.05
                    self.global_ref_h_pixels = (1 - alpha_calib) * self.global_ref_h_pixels + alpha_calib * curr_h

        # Standard Scaling Logic (Global-Safe)
        ref_h = self.global_ref_h_pixels
        if ref_h <= 0: return False

        scalar = self.user_height_cm / (ref_h * self.calib_factor)
        range_px = abs(np.max(seg) - np.min(seg))
        
        # Unit Safeguard: Use actual image height for resolution independence
        if ref_h < 2.0 and range_px > 5.0:
            scalar = scalar / float(self.last_img_height)

        total_range_cm = range_px * scalar
        
        self.logger.debug(
            f"Displacement check: range_px={abs(np.max(seg) - np.min(seg)):.1f}, "
            f"ref_h={ref_h:.1f}, scalar={scalar:.4f}, "
            f"range_cm={total_range_cm:.1f}, threshold={self.min_displacement_cm}"
        )

        return total_range_cm >= self.min_displacement_cm

    def _find_kinematic_bounds(self, s: int, e: int) -> Tuple[int, int, int, int, int]:
        pos = np.asarray(self.joint_position_memory)
        fps = 30
        window_start = max(0, s - int(2.5 * fps))
        window_end = min(len(pos) - 1, e + int(2.5 * fps))
        
        is_down_first = (self.pose_sequence[0] == 4 or self.pose_sequence[0] == 3)
        
        if is_down_first:
            peak_idx = int(np.argmax(pos[s:e+1]) + s)
            anchor1_idx = int(np.argmin(pos[window_start:peak_idx]) + window_start) if peak_idx > window_start else peak_idx
            anchor2_idx = int(np.argmin(pos[peak_idx:window_end+1]) + peak_idx) if window_end > peak_idx else peak_idx
        else:
            peak_idx = int(np.argmin(pos[s:e+1]) + s)
            anchor1_idx = int(np.argmax(pos[window_start:peak_idx]) + window_start) if peak_idx > window_start else peak_idx
            anchor2_idx = int(np.argmax(pos[peak_idx:window_end+1]) + peak_idx) if window_end > peak_idx else peak_idx
            
        p_peak = pos[peak_idx]
        p_anchor1 = pos[anchor1_idx]
        p_anchor2 = pos[anchor2_idx]
        
        diff1 = abs(p_peak - p_anchor1)
        diff2 = abs(p_peak - p_anchor2)
        
        # If the turnaround is very sharp, default to the peak
        if diff1 < 3.0 or diff2 < 3.0:
            return s, peak_idx, peak_idx, peak_idx, e
            
        threshold = 0.01 # 1% for start/end (Loosened from 3%)
        pause_thresh = 0.002 # 0.2% for pause (Loosened from 0.5%)
        
        if is_down_first:
            start_thresh = p_anchor1 + diff1 * threshold
            valid_starts = np.where(pos[:peak_idx] <= start_thresh)[0]
            true_s = int(np.max(valid_starts)) if len(valid_starts) > 0 else s
            
            end_thresh = p_anchor2 + diff2 * threshold
            valid_ends = np.where(pos[peak_idx:] <= end_thresh)[0]
            true_e = int(np.min(valid_ends)) + peak_idx if len(valid_ends) > 0 else e
            
            bottom_start_thresh = p_peak - diff1 * pause_thresh
            valid_b_s = np.where(pos[:peak_idx] <= bottom_start_thresh)[0]
            bottom_s = int(np.max(valid_b_s)) if len(valid_b_s) > 0 else peak_idx
            
            bottom_end_thresh = p_peak - diff2 * pause_thresh
            valid_b_e = np.where(pos[peak_idx:] <= bottom_end_thresh)[0]
            bottom_e = int(np.min(valid_b_e)) + peak_idx if len(valid_b_e) > 0 else peak_idx
        else:
            start_thresh = p_anchor1 - diff1 * threshold
            valid_starts = np.where(pos[:peak_idx] >= start_thresh)[0]
            true_s = int(np.max(valid_starts)) if len(valid_starts) > 0 else s
            
            end_thresh = p_anchor2 - diff2 * threshold
            valid_ends = np.where(pos[peak_idx:] >= end_thresh)[0]
            true_e = int(np.min(valid_ends)) + peak_idx if len(valid_ends) > 0 else e
            
            bottom_start_thresh = p_peak + diff1 * pause_thresh
            valid_b_s = np.where(pos[:peak_idx] >= bottom_start_thresh)[0]
            bottom_s = int(np.max(valid_b_s)) if len(valid_b_s) > 0 else peak_idx
            
            bottom_end_thresh = p_peak + diff2 * pause_thresh
            valid_b_e = np.where(pos[peak_idx:] >= bottom_end_thresh)[0]
            bottom_e = int(np.min(valid_b_e)) + peak_idx if len(valid_b_e) > 0 else peak_idx
            
        return true_s, bottom_s, peak_idx, bottom_e, true_e
            
        return true_s, bottom_s, peak_idx, bottom_e, true_e

    def _calc_rep_metrics(self, rep_tags: np.ndarray, s: int, e: int) -> Dict[str, any]:
        use_kinematics = self._is_fix_labels and self.velocity_method == "joint" and len(self.joint_position_memory) > e
        
        if use_kinematics:
            true_s, bottom_s, peak_idx, bottom_e, true_e = self._find_kinematic_bounds(s, e)
            
            is_down_first = (self.pose_sequence[0] == 4 or self.pose_sequence[0] == 3)
            phase1_lbl = self.label_descriptions[self.pose_sequence[0]]
            phase2_lbl = self.label_descriptions[self.pose_sequence[-1]]
            rest_lbl = "Rest down" if is_down_first else "Rest up"
            
            frames, secs = {}, {}
            f0 = self.frame_id_memory[true_s]
            f_pause_s = self.frame_id_memory[bottom_s]
            frames[phase1_lbl] = f_pause_s - f0
            secs[phase1_lbl] = self.timestamp_memory[bottom_s] - self.timestamp_memory[true_s]
            
            f_pause_e = self.frame_id_memory[bottom_e]
            frames[rest_lbl] = f_pause_e - f_pause_s
            secs[rest_lbl] = self.timestamp_memory[bottom_e] - self.timestamp_memory[bottom_s]
            
            f_end = self.frame_id_memory[true_e]
            frames[phase2_lbl] = f_end - f_pause_e
            secs[phase2_lbl] = self.timestamp_memory[true_e] - self.timestamp_memory[bottom_e]
            
            for k in list(frames.keys()):
                if frames[k] < 0: frames[k] = 0
                if secs[k] < 0: secs[k] = 0.0
                
            res = {"frames": frames,
                   "times": secs,
                   "start_idx": self.frame_id_memory[true_s],
                   "end_idx": self.frame_id_memory[true_e]}
            res["velocities"] = self._compute_rep_velocities(true_s, true_e, secs, absolute_peak_idx=peak_idx)
            res["rom_cm"] = res["velocities"].get("rom_cm", 0.0)
            res["rom_in"] = res["rom_cm"] / 2.54
            return res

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
        res = {"frames": frames,
                "times": secs,
                "start_idx": self.frame_id_memory[s],
                "end_idx": self.frame_id_memory[e]}
        # Compute velocities using the newly calculated phase times (secs)
        res["velocities"] = self._compute_rep_velocities(s, e, secs)
        res["rom_cm"] = res["velocities"].get("rom_cm", 0.0)
        res["rom_in"] = res["rom_cm"] / 2.54
        return res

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

        # Use IDs directly instead of string lookups
        unl, unk = 0, -1  # Unlabeled, Unknown
        start_label = self.pose_sequence[0]

        # Only start fixing after the first actual start label
        first_start_idx = next((i for i, t in enumerate(tags) if t == start_label), None)
        if first_start_idx is None:
            return tags

        # Smooth the tracking data for cleaner slope calculation
        diffs = np.diff(self._smooth(track_data))
        
        # Use pose_sequence indices instead of hardcoded names
        phase1_id = self.pose_sequence[0]
        phase2_id = self.pose_sequence[-1]
        
        # Get all rest IDs (anything not in pose_sequence)
        rest_ids_list = list(self.rest_ids)

        fixed = tags.copy()
        for i in range(first_start_idx + 1, len(tags) - 1):
            if fixed[i] in (unl, unk):
                # Use a small window for slope stability
                left_idx = max(i - 1, 0)
                right_idx = min(i, len(diffs) - 1)
                slope = 0.5 * (diffs[left_idx] + diffs[right_idx])
                
                # Check for movement
                if abs(slope) > self.flat_thresh:
                    # Direction-aware fixing
                    is_down_first = (self.pose_sequence[0] == 4 or self.pose_sequence[0] == 3)
                    if is_down_first:
                        fixed[i] = phase1_id if slope > 0 else phase2_id
                    else:
                        fixed[i] = phase1_id if slope < 0 else phase2_id
                else:
                    # Maintain state if stationary
                    if fixed[i-1] in (phase1_id, phase2_id) or fixed[i-1] in self.rest_ids:
                        fixed[i] = fixed[i-1]
                    else:
                        fixed[i] = rest_ids_list[0] if rest_ids_list else unl
        return fixed

    def _compute_rep_velocities(self, s: int, e: int, phase_times: Dict[str, float] = None, absolute_peak_idx: int = None) -> Dict[str, float]:
        """
        Computes velocities for a rep using VBT standards.
        Trims stationary frames from the start/end of phases for accuracy.
        """
        if self.user_height_cm <= 0:
            return {"Phase 1": 0.0, "Phase 2": 0.0}

        # Select data
        seg = np.asarray(self.joint_position_memory[s:e + 1]) if (self.velocity_method == "joint" and len(self.joint_position_memory) > 0) else np.asarray(self.center_mass_memory[s:e + 1])
        t = np.asarray(self.timestamp_memory[s:e + 1])
        bbox_seg = self.bbox_memory[s:e + 1]
        
        # ANATOMICAL CALIBRATION: Use Shoulder-to-Ankle distance if available
        # This is much more stable than Bounding Box which is affected by lighting/floor
        joints = np.asarray(self.joint_position_memory[s:e+1]) # We need a way to get landmarks here... 
        # Wait, joint_position_memory only stores the primary joint.
        # Let's stick to the stable global_ref_h_pixels but add a 'Torso Correction'
        
        # Scaling correction: Bounding boxes usually capture ~5-6% extra space (padding).
        # To match Ground Truth ROM, we need a 'true' human reference.
        # This calibration factor (1.11) accounts for lens perspective.
        heights = np.array([abs(b[3] - b[1]) for b in bbox_seg])
        base_h = self.global_ref_h_pixels if self.global_ref_h_pixels > 0 else np.max(heights)
        ref_h_norm = base_h * self.calib_factor
    
        if ref_h_norm == 0 or len(seg) < 5:
            return {"Phase 1": 0.0, "Phase 2": 0.0}

        scalar = self.user_height_cm / ref_h_norm

        if self.smoothing_method == "savgol" and len(seg) >= self.savgol_window:
            try:
                seg = savgol_filter(seg, self.savgol_window, self.savgol_polyorder)
                self.logger.debug(f"Applied Savitzky-Golay smoothing (win={self.savgol_window}, poly={self.savgol_polyorder})")
            except Exception as e:
                self.logger.warning(f"Savgol filter failed: {e}. Falling back to raw data.")

        # Unit Logic: If ref_h is normalized (0-1) but movement is in pixels
        if ref_h_norm < 2.0 and np.max(seg) > 5.0:
            scalar = scalar / float(self.last_img_height)
        
        # Find peak (bottom for RDL, top for Press)
        if absolute_peak_idx is not None:
            peak_idx = absolute_peak_idx - s
        else:
            peak_idx = np.argmax(seg) if self.pose_sequence[0] in [4, 3] else np.argmin(seg)

        def calc_mean_velocity(data, times):
            """Mean Concentric Velocity: Total Displacement / Total Duration.
            This matches how professional VBT sensors (PUSH, GymAware) report velocity.
            No active-window trimming — uses the full phase boundaries from the FSM."""
            if len(data) < 2: return 0.0
            
            total_disp_cm = abs(data[-1] - data[0]) * scalar
            total_dur = times[-1] - times[0]
            
            if total_dur < 0.05 or total_disp_cm < 1.0:
                return 0.0
            
            return (total_disp_cm / total_dur) / 100.0  # cm/s → m/s

        # Calculate velocities using the actual phase times from the FSM
        v1 = 0.0
        v2 = 0.0
        
        # Phase 1: Start to Absolute Peak (Descent)
        t1 = t[peak_idx] - t[0]
        d1 = abs(seg[peak_idx] - seg[0]) * scalar
        if t1 > 0.05:
            v1 = (d1 / t1) / 100.0

        # Phase 2: Absolute Peak to End (Concentric)
        # We start from the absolute peak frame to match VBT standards (includes turnaround)
        t2 = t[-1] - t[peak_idx]
        d2 = abs(seg[-1] - seg[peak_idx]) * scalar
        if t2 > 0.05:
            v2 = (d2 / t2) / 100.0

        self.logger.info(f"Final Rep {self.rep_count}: Dist1={d1:.1f}cm, Dist2={d2:.1f}cm | V1={v1:.2f}, V2={v2:.2f}")

        return {"Phase 1": v1, "Phase 2": v2, "rom_cm": d2, "rom_cm_descent": d1}

    def _smooth(self, arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        roll = arr[0]
        for i, v in enumerate(arr):
            roll = self.alpha * v + (1 - self.alpha) * roll
            out[i] = roll
        return out

    def _extract_joint_position(self, landmarks: np.ndarray, img_height: int = 1) -> float:
        """Extract specific joint position for velocity calculation - returns RAW pixel coordinates."""
        if landmarks is None or len(landmarks) == 0:
            return 0.0
        
        # Map joint names to landmark indices (COCO format - 17 keypoints)
        joint_mapping = {
            "LShoulder": 5, "RShoulder": 6,
            "LWrist": 9, "RWrist": 10,
            "LHip": 11, "RHip": 12,
            "LKnee": 13, "RKnee": 14,
            "LAnkle": 15, "RAnkle": 16,
        }
        
        # Dual-joint fallback pairs
        fallbacks = {
            "LShoulder": "RShoulder", "RShoulder": "LShoulder",
            "LWrist": "RWrist", "RWrist": "LWrist",
            "LHip": "RHip", "RHip": "LHip",
            "LKnee": "RKnee", "RKnee": "LKnee",
            "LAnkle": "RAnkle", "RAnkle": "LAnkle"
        }
        
        def get_pos(name):
            idx = joint_mapping.get(name)
            if idx is not None and idx < len(landmarks) and landmarks[idx, 2] > 0.5:
                # Return RAW Y position in pixels (not normalized)
                return float(landmarks[idx, 1]), float(landmarks[idx, 2])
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
            # Mild EMA smoothing reduces peak detection noise (2-3px jitter)
            # Alpha 0.3-0.4 preserves the displacement signal while filtering noise.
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
