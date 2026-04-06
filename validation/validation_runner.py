
import os
import sys
import time
import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from validation.ground_truth_parser import GroundTruthParser
from video_handler.video_handler import VideoHandler
from object_detector.yolo_infer import YoloInfer
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug
from pose_analysis.pose_analysis_model import PoseAnalysisModel
from utils.logging_utils import get_logger
from pose_analysis.prediction_logger import PredictionLogger
from validation.frame_accuracy_metrics import compute_frame_accuracy


def display_debug_info(frame, pose_model):
    """Draw rep count and state info on frame."""
    # Current state
    current_state = pose_model.label_descriptions.get(
        pose_model.tag_memory[-1] if pose_model.tag_memory else -1, 
        "Unknown"
    )
    cv2.putText(frame, f'State: {current_state}', (30, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Rep count
    rep_count = len(pose_model.rep_paces)
    cv2.putText(frame, f'Reps: {rep_count}', (30, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return frame


class ValidationRunner:
    
    def __init__(self, debug: bool = False, save_videos: bool = False, cycle_name: str = "default"):
        self.logger = get_logger("ValidationRunner")
        self.debug = debug
        self.save_videos = save_videos
        self.cycle_name = cycle_name
        
        self.vh = VideoHandler(config_path="video_handler/video_config.yaml", debug=debug, open_source=False)
        self.detector = YoloInfer(config_path="object_detector/detector_config.yaml")
        self.reid = ReID(config_path="reid/reid_config.yaml", debug=debug)
        self.mtracker = Mtracker(config_path="tracker/tracker_config.yaml", debug=debug)
        self.pose_model = None
    
    def validate_video(self, video_path: str, csv_path: str, exercise_name: str) -> Dict:
       
        self.logger.info(f"Validating {video_path} against {csv_path}")
        
        # Load exercise config to get the correct pose sequence and labels
        cfg_path = Path("pose_analysis/exercises") / exercise_name / "cfg.yaml"
        if not cfg_path.exists():
            # Try absolute path or relative to project root
            cfg_path = Path(__file__).parent.parent / "pose_analysis" / "exercises" / exercise_name / "cfg.yaml"
        
        if cfg_path.exists():
            with open(cfg_path, 'r') as f:
                cfg = yaml.safe_load(f)
            pose_sequence = cfg.get("postprocessor", {}).get("pose_sequence", [])
            label_descriptions = cfg.get("postprocessor", {}).get("label_descriptions", {})
            sequence_names = [label_descriptions.get(int(id), str(id)).lower().replace(" ", "_") for id in pose_sequence]
            self.logger.info(f"Using {exercise_name} sequence from config: {sequence_names}")
            
            # Use custom sequence from config
            gt_parser = GroundTruthParser(csv_path, cycle="custom", sequence=sequence_names)
        else:
            self.logger.warning(f"Could not find cfg.yaml for {exercise_name} at {cfg_path}, using default cycle: {self.cycle_name}")
            gt_parser = GroundTruthParser(csv_path, cycle=self.cycle_name)
        
        # Parse ground truth
        gt_parser.load()
        gt_rep_count = gt_parser.count_reps()
        gt_state_dist = gt_parser.get_state_distribution()
        gt_rep_frames = gt_parser.get_rep_frames()
        
        self.logger.info(f"Ground truth: {gt_rep_count} reps")
        self.logger.info(f"State distribution: {gt_state_dist}")
        
        predicted_rep_count, frame_metrics = self._run_pipeline(video_path, exercise_name, csv_path, gt_rep_count)
        
        results = {
            'video_path': video_path,
            'csv_path': csv_path,
            'exercise': exercise_name,
            'ground_truth_reps': gt_rep_count,
            'predicted_reps': predicted_rep_count,
            'rep_difference': predicted_rep_count - gt_rep_count,
            'accuracy': self._calculate_accuracy(gt_rep_count, predicted_rep_count),
            'frame_level_accuracy': frame_metrics,
            'ground_truth_state_distribution': gt_state_dist,
            'ground_truth_rep_frames': gt_rep_frames
        }
        
        return results
    
    def display_debug_info(self, frame: np.ndarray, pam: PoseAnalysisModel, gt_reps: int = None) -> np.ndarray:
        """Display debug information on frame."""
        # Current state
        cv2.putText(frame,
                    f'Tag: {pam.label_descriptions[pam.tag_memory[-1]] if pam.tag_memory else "Unknown"}',
                    (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Rep count
        pred_count = len(pam.rep_paces)
        cv2.putText(frame,
                    f'Predicted: {pred_count} reps',
                    (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Ground truth (if provided)
        if gt_reps is not None:
            cv2.putText(frame,
                        f'Ground Truth: {gt_reps} reps',
                        (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Accuracy indicator
            diff = pred_count - gt_reps
            color = (0, 255, 0) if diff == 0 else (0, 165, 255) if abs(diff) <= 1 else (0, 0, 255)
            cv2.putText(frame,
                        f'Difference: {diff:+d}',
                        (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Current rep details (if in progress)
        if pam.rep_count in pam.rep_paces:
            down_duration = pam.rep_paces.get(pam.rep_count, {}).get('Going Down', 0)
            up_duration = pam.rep_paces.get(pam.rep_count, {}).get('Going Up', 0)
            cv2.putText(frame,
                        f'Up: {up_duration:.1f}f  Down: {down_duration:.1f}f',
                        (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return frame
    
    def _run_pipeline(self, video_path: str, exercise_name: str, csv_path: str = None, gt_reps: int = None) -> Tuple[int, Dict]:
        """Run video through pipeline and return predicted rep count and frame metrics."""
        self.mtracker.reset()
        
        self.vh.switch_source(video_path)
        
        self.pose_model = PoseAnalysisModel(model_type=exercise_name, user_height=180, debug=self.debug)
        
        # Setup prediction logger - saves frame-by-frame predictions like test_pose_analysis.py
        video_name = Path(video_path).stem
        pred_output_dir = Path("validation/predictions")
        pred_output_dir.mkdir(exist_ok=True)
        pred_log_path = pred_output_dir / f"{video_name}_predictions.txt"
        pred_logger = PredictionLogger(
            output_path=str(pred_log_path),
            label_descriptions=self.pose_model.label_descriptions
        )
        
        # Setup video writer if saving videos
        out_writer = None
        if self.save_videos:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            width = int(self.vh.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.vh.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.vh.rotation in [90, 270]:
                width, height = height, width
            fps = self.vh.required_fps
            
            # Create output directory
            output_dir = Path("validation/output_videos")
            output_dir.mkdir(exist_ok=True)
            video_name = Path(video_path).stem
            output_path = output_dir / f"{video_name}_{self.cycle_name}_validation.mp4"
            out_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            self.logger.info(f"Saving annotated video to: {output_path}")
        
        frame_count = 0
        while True:
            frame = self.vh.read_frame()
            if frame is None:
                break
            
            frame_count += 1
            
            det_results = self.detector(frame)
            if not det_results:
                # Still save frame if no detections
                if out_writer:
                    annotated_frame = self.display_debug_info(frame, self.pose_model, gt_reps)
                    out_writer.write(annotated_frame)
                continue
            
            det_dict = det_results[0]  # batch=1
            bboxes = det_dict["bbox"]
            normalized_bboxes = det_dict["normalize_bbox"]
            objectness = det_dict["objectness"]
            keypoints = det_dict["keypoints"]
            
            reid_features = self.reid.extract_features(frame, bboxes)
            
            # Tracking
            landmarks = self.mtracker.track(
                frame_id=frame_count,
                normalized_bboxes=normalized_bboxes,
                objectness=objectness,
                features=reid_features,
                keypoints=keypoints
            )
            
            # Draw tracking debug info
            updated_means = self.mtracker.last_updated_means
            frame_out = draw_tracker_debug(frame, det_dict, updated_means, self.mtracker, frame_shape=frame.shape[:2])
            
            last_center = self.mtracker.track_history[-1] if len(self.mtracker.track_history) else (0, 0)
            last_bbox = self.mtracker.last_bbox.tolist() if self.mtracker.last_bbox is not None else [0, 0, 0, 0]
            
            rep_count, cur_tag = self.pose_model.process_frame(
                landmarks, 
                last_center[1], 
                frame_count, 
                time.time(), 
                last_bbox
            )
            
            pred_logger.log_frame(
                frame_num=frame_count,
                timestamp=frame_count / (self.vh.cap.get(cv2.CAP_PROP_FPS) or 20),
                state_label=cur_tag,
                rep_count=rep_count,
                com_y=last_center[1]
            )
            
            # Add debug info overlay
            frame_out = self.display_debug_info(frame_out, self.pose_model, gt_reps)
            
            # Save annotated frame
            if out_writer:
                out_writer.write(frame_out)
        
        # Cleanup
        if out_writer:
            out_writer.release()
        
        pred_logger.write_to_file()
        self.logger.info(f"Predictions saved to: {pred_log_path}")
        
        # Calculate frame-level accuracy if GT CSV is available
        frame_metrics = {}
        if csv_path:
            try:
                from validation.frame_accuracy_metrics import parse_gt_csv, compute_frame_accuracy
                gt = parse_gt_csv(csv_path)
                
                # Get predicted mapping from logger's internal memory (no need to re-parse file)
                predicted = {p.frame_number: p.state_name for p in pred_logger.predictions}
                
                frame_metrics = compute_frame_accuracy(predicted, gt)
                self.logger.info(f"Frame-level accuracy: {frame_metrics.get('overall_accuracy', 0):.2f}%")
            except Exception as e:
                self.logger.warning(f"Could not compute frame-level accuracy: {e}")

        rep_count = len(self.pose_model.rep_paces)
        
        self.logger.info(f"Predicted: {rep_count} reps")
        
        return rep_count, frame_metrics
    
    def _calculate_accuracy(self, ground_truth: int, predicted: int) -> float:
        if ground_truth == 0:
            return 100.0 if predicted == 0 else 0.0
        
        error = abs(ground_truth - predicted)
        accuracy = max(0.0, (1.0 - error / ground_truth) * 100.0)
        return round(accuracy, 2)
