
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase
import time

from object_detector.yolo_infer import YoloInfer
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug
from pose_analysis.pose_analysis_model import PoseAnalysisModel


class RealtimePoseProcessor(VideoProcessorBase):
    
    def __init__(self, exercise="deadlift", user_height=180):
        self.exercise = exercise
        self.user_height = user_height
        
        # Initialize components with relative paths
        self.detector = YoloInfer("object_detector/detector_config.yaml")
        self.reid = ReID("reid/reid_config.yaml")
        self.mtracker = Mtracker("tracker/tracker_config.yaml")
        self.pam = PoseAnalysisModel(
            exercise=exercise,
            model_type=exercise,
            user_height=user_height
        )
        
        self.frame_count = 0
        self.rep_count = 0
        self.last_update_time = time.time()
        
    def recv(self, frame):
       
        img = frame.to_ndarray(format="bgr24")
        
        self.frame_count += 1
        timestamp = time.time()
        
        # Run detection
        det_results = self.detector(img)
        
        if not det_results:
            # No detection - just show rep count
            cv2.putText(
                img,
                f"Reps: {self.rep_count}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                3
            )
            return frame.from_ndarray(img, format="bgr24")
        
        det_dict = det_results[0]
        bboxes = det_dict["bbox"]
        
        # Extract features
        features = self.reid.extract_features(img, bboxes)
        
        # Track
        normalized_bboxes = det_dict["normalize_bbox"]
        objectness = det_dict["objectness"]
        keypoints = det_dict["keypoints"]
        
        landmarks = self.mtracker.track(
            frame_id=self.frame_count,
            normalized_bboxes=normalized_bboxes,
            objectness=objectness,
            features=features,
            keypoints=keypoints
        )
        
        # Draw tracking debug info
        updated_means = self.mtracker.last_updated_means
        img_out = draw_tracker_debug(
            img,
            det_dict,
            updated_means,
            self.mtracker,
            frame_shape=img.shape[:2]
        )
        
        # Analyze pose
        if landmarks is not None:
            last_bbox = (
                self.mtracker.last_bbox.tolist()
                if self.mtracker.last_bbox is not None
                else [0, 0, 0, 0]
            )
            
            last_center = (
                self.mtracker.track_history[-1]
                if len(self.mtracker.track_history)
                else (0, 0)
            )
            
            rep_count, _ = self.pam.process_frame(
                landmarks,
                last_center[1],
                self.frame_count,
                timestamp,
                last_bbox
            )
            
            self.rep_count = rep_count
        
        # Add rep count to frame (large and visible)
        cv2.putText(
            img_out,
            f"Reps: {self.rep_count}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 255, 0),
            3
        )
        
        # Return processed frame
        return frame.from_ndarray(img_out, format="bgr24")
    
    def reset(self):
        """Reset the processor state"""
        self.frame_count = 0
        self.rep_count = 0
        self.mtracker = Mtracker("tracker/tracker_config.yaml")
        self.pam = PoseAnalysisModel(
            exercise=self.exercise,
            model_type=self.exercise,
            user_height=self.user_height
        )
