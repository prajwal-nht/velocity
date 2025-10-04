from scipy.optimize import linear_sum_assignment
import numpy as np
from enum import Enum
from collections import OrderedDict
from tracker.kalman_class import FlexibleKalmanFilter
from utils.profiler import Profiler


class TrackState(Enum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class FuseCostOption(Enum):
    WEIGHTED_SUM = 0
    MULTIPLICATIVE = 1
    UNMODIFIED = 2


class Track:
    track_count = 0

    def __init__(self, mean, covariance, frame_id, pose=None, max_history=30, alpha=0.9, min_hits=1, max_misses=5,
                 max_timeout=300):
        self.track_id = Track.track_count
        Track.track_count += 1
        self.frame_id = frame_id
        self.alpha = alpha
        self.min_hits = min_hits
        self.max_misses = max_misses
        self.max_timeout = max_timeout
        self.mean = mean
        self.covariance = covariance
        self.pose = pose
        self.state = TrackState.NEW
        self.is_activated = False
        self.last_seen = frame_id
        self.misses = 0
        self.history = OrderedDict()
        self.feature_history = OrderedDict()
        self.max_history = max_history
        self.smooth_feature = None

    def update(self, detection, mean, covariance, frame_id, feature=None, pose=None, is_predict=False):
        self.mean = mean
        self.covariance = covariance
        self.last_seen = frame_id
        self.pose = pose
        if detection is not None:
            self.history[frame_id] = detection
        self.misses = self.misses + 1 if is_predict else 0
        if len(self.history) > self.max_history:
            self.history.popitem(last=False)
        if feature is not None:
            self.update_feature(feature, frame_id)
        if len(self.history) >= self.min_hits and not self.is_activated:
            self.state = TrackState.TRACKED
            self.is_activated = True
        if self.misses >= self.max_misses:
            self.mark_lost()

    def update_feature(self, feature, frame_id):
        if feature is None:
            return
        feature /= np.linalg.norm(feature)
        self.feature_history[frame_id] = feature
        if len(self.feature_history) > self.max_history:
            self.feature_history.popitem(last=False)
        if self.smooth_feature is None:
            self.smooth_feature = feature
        else:
            self.smooth_feature = self.alpha * self.smooth_feature + (1 - self.alpha) * feature
            self.smooth_feature /= np.linalg.norm(self.smooth_feature)

    def mark_lost(self):
        self.state = TrackState.LOST

    def mark_removed(self, frame_id=None):
        if frame_id is None or frame_id - self.last_seen > self.max_timeout:
            self.state = TrackState.REMOVED

    def reactivate(self, mean, covariance, frame_id, feature=None, pose=None):
        self.mean = mean
        self.covariance = covariance
        self.last_seen = frame_id
        self.pose = pose
        self.misses = 0
        self.state = TrackState.NEW
        if feature is not None:
            self.update_feature(feature, frame_id)


class Tracker:
    def __init__(self, cfg, debug=False):
        # Kalman filter initialization with dynamic config
        self.kalman_filter = FlexibleKalmanFilter(cfg)

        # General tracker parameters
        self.max_misses = cfg.get("max_misses", 5)
        self.max_history = cfg.get("max_history", 30)
        self.alpha = cfg.get("alpha", 0.9)
        self.new_track_threshold = cfg.get("new_track_threshold", 0.6)
        self.min_hits = cfg.get("min_hits", 1)
        self.max_timeout = cfg.get("max_timeout", 300)

        # Cost-related parameters
        self.max_inactive_iou_cost = cfg.get("max_inactive_iou_cost", 0.5)
        self.max_active_iou_cost = cfg.get("max_active_iou_cost", 0.5)
        self.max_mahalanobis_cost = cfg.get("max_mahalanobis_cost", 0.5)
        self.mahalanobis_weight = cfg.get("mahalanobis_weight", 0.5)
        self.fuse_cost_alpha = cfg.get("fuse_cost_alpha", 0.5)
        self.loss_max_cost = cfg.get("loss_max_cost", 0.5)
        # harder threshold for appearance only matching in addition to the merged one...
        # self.feature_threshold = cfg.get("feature_threshold", 0.8)

        # Adaptive mechanisms
        # self.adaptive_threshold_enabled = cfg.get("adaptive_threshold_enabled", True)
        # self.adaptive_weight_enabled = cfg.get("adaptive_weight_enabled", True)
        # Fuse cost option
        self.fuse_cost_option = FuseCostOption[cfg.get("fuse_cost_option", "UNMODIFIED")]  # UNMODIFIED

        # Tracks storage
        self.tracks = []

        # Set general key (debug)
        self.debug = debug
        self.debug_info = {}

    def __del__(self):
        self.reset()

    def reset(self):
        self.tracks = []

    def predict(self):
        # doing predict only for active tracks
        active_tracks = [t for t in self.tracks if t.state == TrackState.TRACKED]
        # if no active tracks we do not need to predict anything...
        if len(active_tracks) == 0:
            return

        with Profiler('kalman_predict'):
            means, covariances = self.kalman_filter.predict(
                np.array([t.mean for t in active_tracks]), np.array([t.covariance for t in active_tracks])
            )
        for track, mean, covariance in zip(active_tracks, means, covariances):
            track.mean, track.covariance = mean, covariance

    def add_tracks(self, frame_id, detections, features, poses):
        # initiate support batch detections!
        means, covariances = self.kalman_filter.initiate(detections)
        new_tracks_ids = []
        features = [None] * len(means) if features is None else features
        poses = [None] * len(means) if poses is None else poses
        for mean, covariance, feature, pose in zip(means, covariances, features, poses):
            new_track = Track(mean, covariance, frame_id, pose, self.max_history, self.alpha, self.min_hits,
                              self.max_misses, self.max_timeout)
            new_track.update_feature(feature, frame_id)
            self.tracks.append(new_track)
            new_tracks_ids.append(new_track.track_id)
        return new_tracks_ids

    def split_tracks(self):
        active, inactive, lost = [], [], []
        for track in self.tracks:
            if track.state == TrackState.NEW:
                inactive.append(track)
            elif track.state == TrackState.LOST:
                lost.append(track)
            else:
                active.append(track)
        return inactive, active, lost

    def match(self, frame_id, detections, scores, features=None, poses=None):
        """
        Matches detections to tracks and updates the tracks accordingly.

        Args:
            frame_id (int): Current frame ID.
            detections (np.ndarray): Array of detection bounding boxes (n_detections, 4).
            scores (np.ndarray): Array of detection confidence scores (n_detections,).
            features (np.ndarray): Array of detection features (n_detections, feature_dim).
            poses (np.ndarray): Optional array of pose data for detections (n_detections, pose_dim).

        Returns:
            tuple:
                - updated_means (dict[int, np.ndarray]): dict of new and active tracks means with track ids.
        """
        with Profiler('kalman_tracker_predict'):
            self.predict()

        inactive, active, lost = self.split_tracks()
        # setting ids for each detection
        unmatched_detections = list(range(detections.shape[0]))

        with Profiler('total_active_tracks'):
            active_matches, unmatched_detections = self.active_matcher(frame_id,
                                                                       active,
                                                                       detections,
                                                                       scores,
                                                                       unmatched_detections,
                                                                       features,
                                                                       poses)

        with Profiler('total_inactive_tracks'):
            inactive_matches, unmatched_detections = self.inactive_matcher(
                frame_id,
                inactive,
                detections[unmatched_detections],
                unmatched_detections,
                features[unmatched_detections] if features is not None else features,
                poses[unmatched_detections] if poses is not None else poses)

        with Profiler('total_loss_tracks'):
            loss_matches, unmatched_detections = self.loss_matcher(
                frame_id,
                lost,
                detections[unmatched_detections],
                unmatched_detections,
                features[unmatched_detections] if features is not None else features,
                poses[unmatched_detections] if poses is not None else poses)

        with Profiler('total_unmatched_detection'):
            new_detection_match_ids = self.handle_unmatched_detections(
                frame_id,
                unmatched_detections,
                detections[unmatched_detections],
                scores[unmatched_detections],
                features[unmatched_detections] if features is not None else features,
                poses[unmatched_detections] if poses is not None else poses)

        # Combine matches
        matches = active_matches + inactive_matches + loss_matches + new_detection_match_ids

        # Update means for tracks in states {NEW, TRACKED}
        filtered_tracks = [
            (track.track_id, track.mean, track.pose)
            for track in self.tracks if track.state in {TrackState.NEW, TrackState.TRACKED}
        ]

        if filtered_tracks:
            track_ids, means, poses = zip(*filtered_tracks)
            measurements = self.kalman_filter.readjust_measurement(np.array(means)[..., :4])

            updated_means = {track_id: {"mean": mean, "measurement": measurement, "pose": pose}
                             for track_id, mean, measurement, pose in zip(track_ids, means, measurements, poses)}
        else:
            updated_means = {}

        # Debugging
        if self.debug:
            self.debug_matching(matches, detections, scores, features)

        return updated_means

    def active_matcher(self, frame_id, active_tracks, detections, scores, detections_id, features, poses):
        """
        Matches active tracks with detections using a combination of Mahalanobis distance and IoU costs. Updates tracks accordingly.

        Args:
            frame_id (int): Current frame ID.
            active_tracks (list[Track]): List of active tracks.
            detections (np.ndarray): Array of detection bounding boxes (n_detections, 4).
            scores (np.ndarray): Array of detection confidence scores (n_detections,).
            detections_id (list[int]): List of detection IDs.
            features (np.ndarray): Array of detection features (n_detections, feature_dim).
            poses (np.ndarray): Optional array of pose data for detections (n_detections, pose_dim).

        Returns:
            tuple:
                - active_matches (list[tuple]): List of matched pairs as (detection_id, track_id).
                - unmatched_active_tracks (list[int]): List of IDs for unmatched active tracks.
                - unmatched_detections (list[int]): List of IDs for unmatched detections.
        """
        if len(active_tracks) == 0:
            return [], detections_id

        # Extract track IDs, means, covariances, and features for active tracks
        track_ids = [track.track_id for track in active_tracks]
        means = np.array([track.mean for track in active_tracks])
        covariances = np.array([track.covariance for track in active_tracks])

        active_matches = []
        unmatched_detections = detections_id
        unmatched_tracks = track_ids
        if len(detections_id) != 0:
            track_features = np.array([track.smooth_feature for track in active_tracks])

            # Compute Mahalanobis cost between detections and active tracks
            mahalanobis_distances = self.maha_cost(means, covariances, detections)

            if features is not None:
                # Compute feature cost between detections and track features
                feature_cost_matrix = self.dist_cost(features, track_features)

                # Combine Mahalanobis and feature costs
                combined_cost_matrix = (
                        self.mahalanobis_weight * mahalanobis_distances +
                        (1 - self.mahalanobis_weight) * feature_cost_matrix
                )

            else:
                combined_cost_matrix = mahalanobis_distances
            # threshold = self.dynamic_threshold(self.max_mahalanobis_cost, len(detections), track.age)
            # Perform matching using the combined cost
            maha_matches, unmatched_detections, unmatched_tracks = self.match_detections_to_tracks(
                combined_cost_matrix,
                self.max_mahalanobis_cost,
                detections_id,
                track_ids
            )

            iou_matches = []
            if unmatched_detections and unmatched_tracks:
                remaining_detections = detections[unmatched_detections]
                track_index = [track_idx for track_idx, track_id in enumerate(track_ids) if
                               track_id in unmatched_tracks]
                remaining_means = self.kalman_filter.readjust_measurement(means[track_index, :4])

                iou_cost_matrix = self.iou_cost(remaining_detections, remaining_means)

                iou_cost_matrix = self.fuse_cost(
                    iou_cost_matrix,
                    scores[unmatched_detections],
                    alpha=self.fuse_cost_alpha,
                    cost_option=self.fuse_cost_option
                )

                iou_matches, unmatched_detections, unmatched_tracks = self.match_detections_to_tracks(
                    iou_cost_matrix,
                    self.max_active_iou_cost,
                    unmatched_detections,
                    unmatched_tracks
                )

            active_matches = maha_matches + iou_matches

        # **Handle Matched Tracks**
        matched_means = []
        matched_covariances = []
        matched_detections = []

        for detection_id, track_id in active_matches:
            detection_idx = detections_id.index(detection_id)
            track_idx = track_ids.index(track_id)

            matched_means.append(means[track_idx])
            matched_covariances.append(covariances[track_idx])
            matched_detections.append(detections[detection_idx])

        if matched_means:
            updated_means, updated_covariances = self.kalman_filter.update(
                np.array(matched_means), np.array(matched_covariances), np.array(matched_detections)
            )

            for i, (detection_id, track_id) in enumerate(active_matches):
                track_idx = track_ids.index(track_id)
                detection_idx = detections_id.index(detection_id)

                active_tracks[track_idx].update(
                    detection=detections[detection_idx],
                    mean=updated_means[i],
                    covariance=updated_covariances[i],
                    frame_id=frame_id,
                    feature=features[detection_idx] if features is not None else None,
                    pose=poses[detection_idx] if poses is not None else None
                )

        # **Handle Unmatched Tracks**
        if unmatched_tracks:
            track_index = [track_idx for track_idx, track_id in enumerate(track_ids) if track_id in unmatched_tracks]
            unmatched_means = means[track_index]
            unmatched_covariances = covariances[track_index]

            predicted_means, predicted_covariances = self.kalman_filter.predict(unmatched_means, unmatched_covariances)

            for i, track_id in enumerate(unmatched_tracks):
                track_idx = track_ids.index(track_id)
                active_tracks[track_idx].update(
                    detection=None,
                    mean=predicted_means[i],
                    covariance=predicted_covariances[i],
                    frame_id=frame_id,
                    feature=None,
                    pose=None,
                    is_predict=True
                )

        # Return matched and unmatched information
        return active_matches, unmatched_detections

    def inactive_matcher(self, frame_id, inactive_tracks, detections, detections_id, features, poses):
        """
        Matches inactive tracks with detections using IoU cost and updates the tracks accordingly.

        Args:
            frame_id (int): Current frame ID.
            inactive_tracks (list[Track]): List of inactive tracks.
            detections (np.ndarray): Array of detection bounding boxes (n_detections, 4).
            detections_id (list[int]): List of detection IDs.
            features (np.ndarray): Array of detection features (n_detections, feature_dim).
            poses (np.ndarray): Optional array of pose data for detections (n_detections, pose_dim).

        Returns:
            tuple:
                - inactive_matches (list[tuple]): List of matched pairs as (detection_id, track_id).
                - unmatched_inactive_tracks (list[int]): List of IDs for unmatched inactive tracks.
                - unmatched_detections (list[int]): List of IDs for unmatched detections.
        """
        # Return early if no inactive tracks to match
        if len(inactive_tracks) == 0:
            return [], detections_id

        if len(detections_id) == 0:
            for track in inactive_tracks:
                track.mark_removed()

            return [], detections_id

        # Extract track IDs, means, and covariances for inactive tracks
        track_ids = [track.track_id for track in inactive_tracks]
        means = np.array([track.mean for track in inactive_tracks])
        covariances = np.array([track.covariance for track in inactive_tracks])

        # Convert means to measurement space (if needed by the Kalman filter)
        measurements = self.kalman_filter.readjust_measurement(means[..., :4])

        # Compute IoU cost matrix between detections and inactive track measurements
        inactive_cost_matrix = self.iou_cost(detections, measurements)

        # Perform matching using the Hungarian algorithm
        inactive_matches, unmatched_detections, unmatched_inactive_tracks = self.match_detections_to_tracks(
            inactive_cost_matrix,
            self.max_inactive_iou_cost,
            detections_id,
            track_ids
        )

        # **Handle Matched Tracks**
        matched_track_ids = set(track_id for _, track_id in inactive_matches)
        matched_means = []
        matched_covariances = []
        matched_detections = []

        # Filter and sort matched data for batch Kalman update
        for detection_id, track_id in inactive_matches:
            detection_idx = detections_id.index(detection_id)
            track_idx = track_ids.index(track_id)

            matched_means.append(means[track_idx])
            matched_covariances.append(covariances[track_idx])
            matched_detections.append(detections[detection_idx])

        # Perform batch Kalman update for matched tracks
        if matched_means:
            updated_means, updated_covariances = self.kalman_filter.update(
                np.array(matched_means), np.array(matched_covariances), np.array(matched_detections)
            )

            # Update each matched track
            for i, (detection_id, track_id) in enumerate(inactive_matches):
                track_idx = track_ids.index(track_id)
                detection_idx = detections_id.index(detection_id)

                inactive_tracks[track_idx].update(
                    detection=detections[detection_idx],
                    mean=updated_means[i],
                    covariance=updated_covariances[i],
                    frame_id=frame_id,
                    feature=features[detection_idx] if features is not None else None,
                    pose=poses[detection_idx] if poses is not None else None
                )

        # **Handle Unmatched Tracks**
        for track in inactive_tracks:
            if track.track_id not in matched_track_ids:
                track.mark_removed()

        # Return matched and unmatched information
        return inactive_matches, unmatched_detections

    def loss_matcher(self, frame_id, loss_tracks, detections, detections_id, features, poses):
        """
        Matches lost tracks with detections using feature cost and updates or reactivates tracks accordingly.

        Args:
            frame_id (int): Current frame ID.
            loss_tracks (list[Track]): List of lost tracks.
            detections (np.ndarray): Array of detection bounding boxes (n_detections, 4).
            detections_id (list[int]): List of detection IDs.
            features (np.ndarray): Array of detection features (n_detections, feature_dim).
            poses (np.ndarray): Optional array of pose data for detections (n_detections, pose_dim).

        Returns:
            tuple:
                - loss_matches (list[tuple]): List of matched pairs as (detection_id, track_id).
                - unmatched_loss_tracks (list[int]): List of IDs for unmatched lost tracks.
                - unmatched_detections (list[int]): List of IDs for unmatched detections.
        """
        # Handle the case where there are no lost tracks
        if len(loss_tracks) == 0:
            return [], detections_id

        # Handle the case where there are no detections
        if len(detections_id) == 0:
            # For all lost tracks, increment their misses and mark them removed if they exceed a threshold
            for track in loss_tracks:
                track.mark_removed(frame_id)
            return [], []

        # Extract track IDs and features for lost tracks
        track_ids = [track.track_id for track in loss_tracks]
        loss_features = np.array([track.smooth_feature for track in loss_tracks])

        if features is not None:
            # Compute feature cost matrix between detections and lost tracks
            loss_cost_matrix = self.dist_cost(features, loss_features)

            # Perform matching using the Hungarian algorithm
            loss_matches, unmatched_detections, unmatched_loss_tracks = self.match_detections_to_tracks(
                loss_cost_matrix,
                self.loss_max_cost,
                detections_id,
                track_ids
            )
        else:
            loss_matches, unmatched_detections, unmatched_loss_tracks = [], detections_id, track_ids
        # **Handle Matched Tracks**
        if loss_matches:
            matched_detections = []
            matched_indices = []

            # Collect detections and corresponding track indices for batch processing
            for detection_id, track_id in loss_matches:
                detection_idx = detections_id.index(detection_id)
                track_idx = track_ids.index(track_id)
                matched_detections.append(detections[detection_idx])
                matched_indices.append(track_idx)

            # Perform batch initiation for matched detections
            if matched_detections:
                means, covariances = self.kalman_filter.initiate(np.array(matched_detections))

                # Reactivate matched tracks with the initiated Kalman states
                for i, track_idx in enumerate(matched_indices):
                    detection_idx = detections_id.index(loss_matches[i][0])  # Ensure detection mapping is correct
                    loss_tracks[track_idx].reactivate(
                        mean=means[i],
                        covariance=covariances[i],
                        frame_id=frame_id,
                        feature=features[detection_idx] if features is not None else None,
                        pose=poses[detection_idx] if poses is not None else None
                    )

        # **Handle Unmatched Tracks**
        if unmatched_loss_tracks:
            for track_id in unmatched_loss_tracks:
                track_idx = track_ids.index(track_id)
                loss_tracks[track_idx].mark_removed(frame_id)

        # Return matched and unmatched information
        return loss_matches, unmatched_detections

    def handle_unmatched_detections(self, frame_id, detection_ids, detections, scores, features=None, poses=None):
        # only the one that above the new_track_threshold
        relevent_detections = np.where(scores >= self.new_track_threshold)[0]
        detection_ids = [det_id for idx, det_id in enumerate(detection_ids) if idx in relevent_detections]
        with Profiler('new_tracks'):
            new_track_ids = self.add_tracks(
                frame_id,
                detections[relevent_detections],
                features[relevent_detections] if features is not None else None,
                poses[relevent_detections] if poses is not None else None
            )
        matched_ids = []
        for det_idx, track_id in zip(detection_ids, new_track_ids):
            matched_ids.append((det_idx, track_id))
        return matched_ids

    def debug_matching(self, matches, detections, scores, features):
        """
        Debug the matching process by calculating IoU, feature, and Mahalanobis costs for each match.

        Args:
            matches (list[tuple]): Matched detection and track pairs as (det_id, track_id).
            detections (np.ndarray): Array of detection bounding boxes.
            scores (np.ndarray): Array of detection scores.
            features (np.ndarray): Array of detection features.
        """
        if not matches:
            self.debug_info = []
            return

        # Extract matched track IDs and their features, means, and covariances
        tracked_match_ids = [match[1] for match in matches]
        track_features = np.array(
            [track.smooth_feature for track in self.tracks if track.track_id in tracked_match_ids])
        means = np.array([track.mean for track in self.tracks if track.track_id in tracked_match_ids])
        covariances = [track.covariance for track in self.tracks if track.track_id in tracked_match_ids]
        local_track_indices = {track_id: idx for idx, track_id in enumerate(tracked_match_ids)}

        # Convert means to measurement space (if needed by the Kalman filter)
        measurements = self.kalman_filter.readjust_measurement(means[..., :4])

        # Calculate costs
        feature_cost_matrix = self.dist_cost(features, track_features) if features is not None else None
        iou_cost_matrix = self.iou_cost(detections, measurements)
        maha_cost_matrix = self.maha_cost(means, covariances, detections)

        # Construct debug information
        self.debug_info = [
            {
                "det_id": det_id,
                "track_id": track_id,
                "det_score": scores[det_id],
                "iou_cost": float(iou_cost_matrix[det_id, local_track_indices[track_id]]),
                "feature_cost": float(feature_cost_matrix[det_id, local_track_indices[
                    track_id]]) if feature_cost_matrix is not None else 1,
                "maha_cost": float(maha_cost_matrix[det_id, local_track_indices[track_id]])
            }
            for det_id, track_id in matches
        ]

    @staticmethod
    def dist_cost(feature1, feature2):
        return np.linalg.norm(feature1[:, None, :] - feature2[None, :, :], ord=2, axis=2) / 2

    def maha_cost(self, mean, covariance, measurements):
        return self.kalman_filter.gating_distance(mean, covariance, measurements)

    @staticmethod
    def iou(boxes_a, boxes_b):
        """
        Compute the Intersection over Union (IoU) between two sets of bounding boxes.
        Both inputs are in (x, y, width, height) format, converted internally to (x1, y1, x2, y2).
        Returns IoU matrix of shape (n, m).
        """
        # Convert boxes_a and boxes_b to (x1, y1, x2, y2) format
        boxes_a = boxes_a.copy()
        boxes_a[..., :2] -= boxes_a[..., 2:4] / 2
        boxes_a[..., 2:] += boxes_a[..., :2]

        boxes_b = boxes_b.copy()
        boxes_b[..., :2] -= boxes_b[..., 2:4] / 2
        boxes_b[..., 2:] += boxes_b[..., :2]

        x1_inter = np.maximum(boxes_a[:, np.newaxis, 0], boxes_b[np.newaxis, :, 0])
        y1_inter = np.maximum(boxes_a[:, np.newaxis, 1], boxes_b[np.newaxis, :, 1])
        x2_inter = np.minimum(boxes_a[:, np.newaxis, 2], boxes_b[np.newaxis, :, 2])
        y2_inter = np.minimum(boxes_a[:, np.newaxis, 3], boxes_b[np.newaxis, :, 3])

        inter_area = np.maximum(0, x2_inter - x1_inter) * np.maximum(0, y2_inter - y1_inter)

        area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
        area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

        iou_matrix = inter_area / (area_a[:, np.newaxis] + area_b[np.newaxis, :] - inter_area)
        return iou_matrix

    def iou_cost(self, detections, predictions):
        # Compute the IoU cost matrix between detections and predictions.
        # Lower cost implies higher IoU.
        return 1 - self.iou(detections, predictions)

    def adaptive_fuse_cost(self, iou_cost, feature_cost, detection_confidences, frame_density):
        """
        Dynamically fuses IoU and feature costs based on detection confidences and frame density.
        Scene Density: High detection counts per frame imply crowded scenes, where feature costs should be prioritized.
        Detection Confidence: High-confidence detections should rely more on IoU.
        """
        # Adaptive weight for IoU vs feature embedding
        # frame_density = len(detections)
        alpha = max(0.3, min(0.7, 1 - frame_density / 50))  # Adjust weight based on scene density
        confidence_weights = np.expand_dims(detection_confidences, axis=-1)

        if self.fuse_cost_option == FuseCostOption.WEIGHTED_SUM:
            cost = alpha * iou_cost + (1 - alpha) * feature_cost
        elif self.fuse_cost_option == FuseCostOption.MULTIPLICATIVE:
            cost = iou_cost * confidence_weights * feature_cost
        else:
            cost = iou_cost + feature_cost

        return cost

    @staticmethod
    def dynamic_threshold(base_threshold, scene_density, track_age=None):
        """
        Adjusts threshold dynamically based on scene density and optional track age.
        Scene Density: Higher density implies stricter thresholds to avoid false positives.
        Track Age: Older tracks might require looser thresholds to facilitate recovery.
        """
        adjusted_threshold = base_threshold * (1 + min(0.5, scene_density / 100))
        if track_age is not None:
            adjusted_threshold *= max(0.8, 1 - track_age / 50)  # Loosen threshold for older tracks
        return adjusted_threshold

    @staticmethod
    def fuse_cost(iou_cost, detection_confidences, alpha=0.5, cost_option=FuseCostOption.UNMODIFIED):
        if cost_option == FuseCostOption.WEIGHTED_SUM:
            confidence_weights = np.expand_dims(detection_confidences, axis=-1)
            cost = alpha * iou_cost + (1 - alpha) * (1 - confidence_weights)
        elif cost_option == FuseCostOption.MULTIPLICATIVE:
            confidence_weights = np.expand_dims(detection_confidences, axis=-1)
            cost = iou_cost * confidence_weights
        elif cost_option == FuseCostOption.UNMODIFIED:
            return iou_cost
        else:
            raise ValueError("None implement fuse cost option")
        return cost

    @staticmethod
    def match_detections_to_tracks(cost_matrix, max_cost_threshold, detection_ids, track_ids):
        """
        Match detections to tracks using the Hungarian algorithm.
        Returns a list of matched pairs (detection_index, track_index) and lists of unmatched detections and tracks.

        Parameters:
        - cost_matrix: The cost matrix of shape (n_detections, n_tracks).
        - max_cost_threshold: The maximum allowed cost for a match to be considered valid.
        - detection_ids: The original IDs of the detections.
        - track_ids: The original IDs of the tracks.

        Returns:
        - filtered_matches: A list of matched pairs as tuples (detection_id, track_id).
        - unmatched_detections: A list of unmatched detection IDs.
        - unmatched_tracks: A list of unmatched track IDs.
        """
        if cost_matrix.size == 0:
            return [], detection_ids, track_ids

        # Solve the linear assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Filter matches based on the max cost threshold
        filtered_matches = [(detection_ids[r], track_ids[c]) for r, c in zip(row_ind, col_ind) if
                            cost_matrix[r, c] < max_cost_threshold]
        matched_rows = set(r for r, c in zip(row_ind, col_ind) if cost_matrix[r, c] < max_cost_threshold)
        matched_cols = set(c for r, c in zip(row_ind, col_ind) if cost_matrix[r, c] < max_cost_threshold)

        # Calculate unmatched detections and tracks
        unmatched_detections = [detection_ids[i] for i in range(cost_matrix.shape[0]) if i not in matched_rows]
        unmatched_tracks = [int(track_ids[i]) for i in range(cost_matrix.shape[1]) if i not in matched_cols]

        return filtered_matches, unmatched_detections, unmatched_tracks
