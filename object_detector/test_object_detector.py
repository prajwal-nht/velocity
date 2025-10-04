import cv2
import numpy as np
from typing import Dict, Optional, List
import random
import time
from object_detector.yolo_infer import YoloInfer
from utils.profiler import Profiler
from video_handler.video_handler import VideoHandler


def draw_detections(frame: np.ndarray,
                    detections: Dict[str, np.ndarray],
                    min_pose_score: float = 0.5,
                    color: Optional[List[int]] = None) -> np.ndarray:
    """
    Draw bounding boxes, skeletons, and objectness on the frame for debug.
    """
    bboxes = detections["bbox"]
    keypoints = detections["keypoints"]
    objectness = detections["objectness"]

    for box, kpts, score in zip(bboxes, keypoints, objectness):
        use_color = color if color is not None else [random.randint(0, 255) for _ in range(3)]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), use_color, 2)

        for kp in kpts:
            kp_x, kp_y, kp_conf = int(kp[0]), int(kp[1]), kp[2]
            if kp_conf > min_pose_score:
                cv2.circle(frame, (kp_x, kp_y), 3, use_color, -1)

        cv2.putText(frame, f"Conf: {score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, use_color, 1)

    return frame


def test_detector_video(show_results=False):
    """
    Simple test that runs the YOLO model on a video file and displays the results.
    """
    detector = YoloInfer()
    vh = VideoHandler()
    vh.reset()
    frame_count = 0
    dt = []

    while True:
        frame = vh.read_frame()
        if frame is None:
            print("No more frames or cannot read video.")
            break

        t0 = time.time()
        results = detector(frame)  # returns a list of detection dicts (one per batch size=1)
        dt.append(time.time() - t0)

        # If you only have batch_size=1, there's exactly one detection dict in results
        detection_dict = results[0] if results else {}
        frame_with_dets = draw_detections(frame, detection_dict)

        frame_count += 1

        if show_results:
            cv2.imshow("Detections", frame_with_dets)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    del vh
    cv2.destroyAllWindows()
    total_time = sum(dt)
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print(f"Processed {frame_count} frames in {total_time:.2f}s. Average FPS: {avg_fps:.2f}")
    Profiler.print()


if __name__ == "__main__":
    test_detector_video(show_results=False)
