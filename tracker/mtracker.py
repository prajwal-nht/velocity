import os
import yaml
import numpy as np
import logging
from typing import Dict, Any, List, Union, Optional
from tracker.tracker_object import Tracker
from utils.profiler import Profiler
from utils.logging_utils import get_logger


class Mtracker:
    """
    Minimal class that updates the tracker state (via self.tracker_manager.match)
    and handles user/track selection logic (the "selected ID").
    """

    def __init__(self,
                 config_path: str = "tracker/tracker_config.yaml",
                 debug: bool = False,
                 logger: Optional = None):
        """
        Loads a YAML config and initializes Mtracker + tracker_object.
        """
        self.logger = logger or get_logger('Mtracker', log_dir="logs",
                                           level=logging.DEBUG if debug else logging.INFO)

        with Profiler("MtrackerLoadConfig"):
            if not os.path.isfile(config_path):
                self.logger.error(f"Tracker config not found: {config_path}")
                raise FileNotFoundError(f"Tracker config not found: {config_path}")

            self.logger.info(f"Loading tracker config from: {config_path}")
            with open(config_path, "r") as f:
                self.cfg = yaml.safe_load(f)

        # Init the Tracker with the loaded config
        with Profiler("MtrackerInitTracker"):
            self.tracker_manager = Tracker(self.cfg, debug=debug)

        # Additional fields for user selection logic
        self.use_blacklist = self.cfg.get("use_blacklist", False)
        self.soft_iou_threshold = self.cfg.get("soft_iou_threshold", 0.5)
        self.min_select_size = self.cfg.get("min_select_size", [100, 100])
        self.valid_track_timeout = self.cfg.get("valid_track_timeout", 60)

        # Track selection state
        self.tracked_id = set()
        self.track_blacklist = set()
        self.last_bbox = None
        self.last_pose = None

        self.last_seen_count_threshold = self.cfg.get("last_seen_count_threshold", 5)
        self.last_seen_count = self.last_seen_count_threshold
        self.valid_track_counter = 0

        # Optional skeleton info
        self.skeleton_connections = [
            (5, 7), (7, 9),  # Right arm
            (6, 8), (8, 10),  # Left arm
            (5, 6), (5, 11), (6, 12), (11, 12),  # Middle body
            (11, 13), (13, 15),  # Right leg
            (12, 14), (14, 16)  # Left leg
        ]
        self.min_pose_score = self.cfg.get("min_pose_score", 0.8)
        self.draw_all_skeleton = self.cfg.get("draw_all_skeleton", True)
        self.track_history = []

        # for debugging
        self.last_updated_means = None

        self.logger.info("Mtracker initialization complete.")

    def reset(self):
        """
        Reset all tracking state.
        """
        with Profiler("MtrackerReset"):
            self.track_history.clear()
            self.tracked_id.clear()
            self.track_blacklist.clear()
            self.last_bbox = None
            self.last_pose = None
            self.last_seen_count = self.last_seen_count_threshold
            self.valid_track_counter = 0
            self.tracker_manager.reset()

    def track(
            self,
            frame_id: int,
            normalized_bboxes: np.ndarray,
            objectness: np.ndarray,
            features: np.ndarray,
            keypoints: Union[List[np.ndarray], None, np.ndarray] = None
    ) -> np.ndarray:
        """
        1) Updates the internal tracker_manager with the new detections.
        2) Performs user/track selection logic.
        3) Returns True if a valid track was found (self.last_pose != None).
        """
        with Profiler("MtrackerMatch"):
            updated_means = self.tracker_manager.match(
                frame_id,
                normalized_bboxes,
                objectness,
                features,
                keypoints
            )

        self.last_updated_means = updated_means
        selected_id = None
        with Profiler("MtrackerSelectLogic"):
            if updated_means:
                # Filter out blacklisted track IDs
                valid_track_ids = [tid for tid in updated_means if tid not in self.track_blacklist]

                if valid_track_ids:
                    # 1. If current tracked ID(s) is still valid
                    intersect_ids = self.tracked_id.intersection(valid_track_ids)
                    if intersect_ids:
                        # Example: pick the track with max Y
                        selected_id = max(list(intersect_ids),
                                          key=lambda tid: updated_means[tid]["measurement"][-1])
                        self.last_seen_count = 0
                        self.valid_track_counter = 0

                    # 2. IoU-based match if needed
                    if selected_id is None and self.last_seen_count < self.last_seen_count_threshold:
                        if self.last_bbox is not None:
                            ious = self.tracker_manager.iou(
                                self.last_bbox.reshape(1, -1),
                                np.array([updated_means[tid]["measurement"] for tid in valid_track_ids])
                            )
                            if ious.max() > self.soft_iou_threshold:
                                best_match_idx = ious.argmax()
                                selected_id = valid_track_ids[best_match_idx]
                                self.last_seen_count = 0
                                self.valid_track_counter = 0

                    # 3. Fallback selection
                    if selected_id is None:
                        use_size_filter = (self.valid_track_counter >= self.valid_track_timeout)
                        if use_size_filter and self.use_blacklist:
                            self.logger.debug("Clearing track blacklist due to size filter expiration.")
                            self.track_blacklist.clear()

                        # Filter out small boxes if size filter is active
                        valid_candidates = []
                        for tid in valid_track_ids:
                            w = updated_means[tid]["measurement"][2]
                            h = updated_means[tid]["measurement"][3]
                            if not use_size_filter or (w >= self.min_select_size[0] and h >= self.min_select_size[1]):
                                valid_candidates.append(tid)

                        if valid_candidates:
                            # pick track with max Y
                            selected_id = max(valid_candidates,
                                              key=lambda tid: updated_means[tid]["measurement"][-1])
                        else:
                            self.last_seen_count += 1
                            self.valid_track_counter += 1
                else:
                    # No valid tracks => increment counters
                    self.last_seen_count += 1
                    self.valid_track_counter += 1

            # Update selected track state
            if selected_id is not None:
                self.tracked_id.add(selected_id)
                self.last_bbox = updated_means[selected_id]["measurement"]
                bbox_center = (self.last_bbox[:2] + self.last_bbox[2:]) / 2
                self.track_history.append(bbox_center)
                self.last_pose = updated_means[selected_id]["pose"]
                self.last_seen_count = 0
                self.valid_track_counter = 0

            # Blacklist any unused track IDs
            if self.use_blacklist and updated_means:
                unused_tracks = [tid for tid in updated_means if tid not in self.tracked_id]
                self.track_blacklist.update(unused_tracks)

        return self.last_pose if self.last_pose is not None else np.zeros((17, 3), dtype=np.float32)
