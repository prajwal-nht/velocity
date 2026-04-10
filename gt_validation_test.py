import os
import sys

# --- MASTER GPU DLL FIX (Production Logic) ---
DLL_PATHS = [
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\12.9\x64",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
]
# Auto-detect CUDA if above paths fail
if not any(os.path.isdir(p) for p in DLL_PATHS):
    base = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if os.path.isdir(base):
        for ver in os.listdir(base):
            DLL_PATHS.append(os.path.join(base, ver, "bin"))

print("Initializing GPU Paths:")
for path in DLL_PATHS:
    if os.path.isdir(path):
        try:
            os.add_dll_directory(path)
            os.environ['PATH'] = path + os.pathsep + os.environ['PATH']
            print(f"  [OK] Found: {path}")
        except: pass

import onnxruntime as ort
ort_capi_path = os.path.join(os.path.dirname(ort.__file__), "capi")
if os.path.isdir(ort_capi_path):
    try: 
        os.add_dll_directory(ort_capi_path)
        print(f"  [OK] ORT Capi: {ort_capi_path}")
    except: pass
# ---------------------------------------------

import pandas as pd
import numpy as np
import yaml
import logging

# Set up paths
project_root = r"D:\motivision\SmartPoseEdge_Motivision"
sys.path.append(project_root)

from pose_analysis.pose_analysis_model import PoseAnalysisModel
from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy
from object_detector.yolo_infer import YoloInfer

# Configure logging to see the rep metrics
logging.basicConfig(level=logging.INFO)

def run_gt_validation(csv_path, video_path, exercise_name="squat"):
    print(f"\n--- Running GT Validation for {os.path.basename(video_path)} ---")
    
    # 1. Load Ground Truth CSV
    gt_df = pd.read_csv(csv_path)
    tag_map = {
        "unlabelled": 0, "rest_up": 1, "going_up": 2, "rest_down": 3, "going_down": 4
    }
    gt_labels = gt_df["Tag"].map(tag_map).fillna(0).astype(int).values
    
    # 2. Setup Detector and Logic
    detector = YoloInfer(config_path=os.path.join(project_root, "object_detector/detector_config.yaml"))
    # We create the model just to get its postprocessor
    pam = PoseAnalysisModel(model_type=exercise_name, exercise=exercise_name, user_height=185)
    postprocessor = pam._postprocessor
    postprocessor._is_fix_labels = True
    
    # 3. Process Video
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps < 1: fps = 30.0
    print(f"Detected FPS: {fps}")
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_idx >= len(gt_labels):
            break
            
        # Get raw coordinates from detector
        results = detector(frame)
        frame_res = results[0]
        
        if len(frame_res["bbox"]) > 0:
            keypoints = frame_res["keypoints"][0] 
            bbox = frame_res["bbox"][0] 
            
            gt_tag = gt_labels[frame_idx]
            timestamp = frame_idx / float(fps)
            
            # Use Y-coordinate of shoulder (index 5 or 6) as a COM placeholder if needed
            com = float(keypoints[5, 1]) # Left shoulder Y
            
            # Update postprocessor with physical data + perfect label
            postprocessor.run(tag=gt_tag, fid=frame_idx, com=com, ts=timestamp, 
                             bbox=bbox.tolist(), landmarks=keypoints, img_height=frame.shape[0])
            
        frame_idx += 1
        if frame_idx % 200 == 0:
            print(f"Processed {frame_idx} frames...")
            
    cap.release()
    print("\nAnalysis complete.")

if __name__ == "__main__":
    sets = [
        {
            "csv": r"D:\motivision\Elp_Front_Squat_Set_1_2026_03_11_17_45_32_stream2 (1).csv",
            "vid": r"D:\motivision\elpfs1.mp4"
        },
        {
            "csv": r"D:\motivision\Elp_Front_Squat_Set_2_2026_03_11_17_46_45_stream2 (1).csv",
            "vid": r"D:\motivision\elpfs2.mp4"
        },
        {
            "csv": r"D:\motivision\Elp_Front_Squat_Set_3_2026_03_11_17_49_32_stream2 (1).csv",
            "vid": r"D:\motivision\elpfs3.mp4"
        }
    ]
    
    for s in sets:
        if os.path.exists(s["csv"]) and os.path.exists(s["vid"]):
            run_gt_validation(s["csv"], s["vid"])
        else:
            if not os.path.exists(s["csv"]): print(f"CSV Missing: {s['csv']}")
            if not os.path.exists(s["vid"]): print(f"Video Missing: {s['vid']}")
