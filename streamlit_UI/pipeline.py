import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cv2
import os
import time
import numpy as np
from pathlib import Path

from video_handler.video_handler import VideoHandler
from object_detector.yolo_infer import YoloInfer
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug
from pose_analysis.pose_analysis_model import PoseAnalysisModel


def run_pose_pipeline(video_path, exercise="deadlift", user_height=180):

    # Use absolute paths based on ROOT_DIR
    vh = VideoHandler(
        config_path=str(ROOT_DIR / "video_handler" / "video_config.yaml"),
        debug=False,
        open_source=False  # Don't open source during init
    )

    vh.video_path = video_path
    vh.reset()

    detector = YoloInfer(str(ROOT_DIR / "object_detector" / "detector_config.yaml"))
    reid = ReID(str(ROOT_DIR / "reid" / "reid_config.yaml"))

    mtracker = Mtracker(str(ROOT_DIR / "tracker" / "tracker_config.yaml"))

    pam = PoseAnalysisModel(
        exercise=exercise,
        model_type=exercise,
        user_height=user_height
    )

    width = int(vh.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vh.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = vh.required_fps

    os.makedirs("output", exist_ok=True)

    output_video = os.path.join(
        "output",
        Path(video_path).stem + "_pose_out.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    frame_count = 0

    while True:

        frame = vh.read_frame()

        if frame is None:
            break

        frame_count += 1
        timestamp = time.time()

        det_results = detector(frame)

        if not det_results:
            writer.write(frame)
            continue

        det_dict = det_results[0]

        bboxes = det_dict["bbox"]

        features = reid.extract_features(frame, bboxes)

        normalized_bboxes = det_dict["normalize_bbox"]
        objectness = det_dict["objectness"]
        keypoints = det_dict["keypoints"]

        landmarks = mtracker.track(
            frame_id=frame_count,
            normalized_bboxes=normalized_bboxes,
            objectness=objectness,
            features=features,
            keypoints=keypoints
        )

        updated_means = mtracker.last_updated_means

        frame_out = draw_tracker_debug(
            frame,
            det_dict,
            updated_means,
            mtracker,
            frame_shape=frame.shape[:2]
        )

        last_bbox = (
            mtracker.last_bbox.tolist()
            if mtracker.last_bbox is not None
            else [0, 0, 0, 0]
        )

        last_center = (
            mtracker.track_history[-1]
            if len(mtracker.track_history)
            else (0, 0)
        )

        rep_count, _ = pam.process_frame(
            landmarks,
            last_center[1],
            frame_count,
            timestamp,
            last_bbox
        )

        cv2.putText(
            frame_out,
            f"Reps: {rep_count}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        writer.write(frame_out)

    vh.release()
    writer.release()

    return output_video, pam.rep_count