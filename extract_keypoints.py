
import argparse
import pickle
import json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

from object_detector.yolo_infer import YoloInfer


ROTATION_MAP = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

def extract_keypoints_from_video(video_path: str, output_path: str, detector_config: str = "object_detector/detector_config.yaml", rotation: int = 0):
   
    print(f"Loading video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {width}x{height}")
    
    # Initialize detector
    print(f"Loading YOLO detector from: {detector_config}")
    detector = YoloInfer(config_path=detector_config, debug=False)
    
    all_keypoints = []
    all_bboxes = []
    all_timestamps = []
    all_frame_ids = []
    
    if rotation in [90, 270]:
        height, width = width, height
    print(f"Effective frame size after rotation: {width}x{height}")

    frame_id = 0
    pbar = tqdm(total=total_frames, desc="Extracting keypoints")
    rotate_code = ROTATION_MAP.get(rotation)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if rotate_code is not None:
            frame = cv2.rotate(frame, rotate_code)

        timestamp = frame_id / fps

        detections = detector(frame)
        
        if not detections or len(detections) == 0:
            keypoints = np.zeros((17, 3), dtype=np.float32)
            bbox = np.zeros(4, dtype=np.float32)
        else:
            det = detections[0]  
            
            if det["keypoints"].shape[0] == 0:
                # No person detected
                keypoints = np.zeros((17, 3), dtype=np.float32)
                bbox = np.zeros(4, dtype=np.float32)
            else:

                keypoints = det["keypoints"][0]  
                bbox = det["bbox"][0] 
        
        all_keypoints.append(keypoints)
        all_bboxes.append(bbox)
        all_timestamps.append(timestamp)
        all_frame_ids.append(frame_id)
        
        frame_id += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    keypoints_array = np.stack(all_keypoints)  # (N, 17, 3)
    bboxes_array = np.stack(all_bboxes)  # (N, 4)
    timestamps_array = np.array(all_timestamps)  # (N,)
    frame_ids_array = np.array(all_frame_ids)  # (N,)
    
    
    output_data = {
        "keypoints": keypoints_array,
        "bboxes": bboxes_array,
        "timestamps": timestamps_array,
        "frame_ids": frame_ids_array,
        "video_fps": fps,
        "video_shape": (height, width),
        "video_path": video_path,
        "rotation": rotation
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "wb") as f:
        pickle.dump(output_data, f)
    
    print(f"\nExtracted {len(all_keypoints)} frames")
    print(f"Saved to: {output_path}")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    json_path = output_path.with_suffix('.json')
    json_data = {
        "keypoints": keypoints_array.tolist(),
        "bboxes": bboxes_array.tolist(),
        "timestamps": timestamps_array.tolist(),
        "frame_ids": frame_ids_array.tolist(),
        "video_fps": fps,
        "video_shape": [height, width],
        "video_path": video_path,
        "rotation": rotation
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"Also saved JSON to: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract keypoints from video using YOLO pose detector")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--output", type=str, required=True, help="Path to output pickle file")
    parser.add_argument("--detector-config", type=str, default="object_detector/detector_config.yaml",
                        help="Path to YOLO detector config")
    
    parser.add_argument("--rotation", type=int, default=0, choices=[0, 90, 180, 270],
                        help="Rotation to apply to frames before detection (default: 0)")
    
    args = parser.parse_args()
    
    extract_keypoints_from_video(
        video_path=args.video,
        output_path=args.output,
        detector_config=args.detector_config,
        rotation=args.rotation
    )


if __name__ == "__main__":
    main()
