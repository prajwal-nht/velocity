import os
import sys
import pandas as pd
import numpy as np
import logging
import yaml
import cv2

# MASTER DLL FIX
DLL_PATHS = [
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\12.9\x64",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"
]
for path in DLL_PATHS:
    if os.path.isdir(path):
        try: os.add_dll_directory(path)
        except: pass

project_root = r"D:\motivision\SmartPoseEdge_Motivision"
sys.path.append(project_root)

from exercise_state_prediction.postprocessors.postprocessor_legacy import PostprocessorLegacy

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("BarbellValidation")

def clean_and_run():
    cache_file = "barbell_cache.csv"
    csv_path = r"D:\motivision\Elp_Front_Squat_Set_2_2026_03_11_17_46_45_stream2 (1).csv"
    
    if not os.path.exists(cache_file):
        logger.error("No cache found! Please run the AI processing first.")
        return

    # 1. Load data
    df = pd.read_csv(cache_file)
    raw_cy = df['cy'].values
    bboxes = [eval(b) for b in df['bbox'].tolist()]
    
    # 2. Cleanup Spikes & Fill Zeros
    # First, fill the leading zeros with the first non-zero value
    clean_cy = raw_cy.copy()
    first_non_zero = next((x for x in clean_cy if x > 0), 0)
    clean_cy[clean_cy == 0] = first_non_zero

    for i in range(1, len(clean_cy)):
        if abs(clean_cy[i] - clean_cy[i-1]) > 50:
            clean_cy[i] = clean_cy[i-1]
            
    # 3. Smooth with Moving Average (Window=5)
    smooth_cy = pd.Series(clean_cy).rolling(window=5, center=True, min_periods=1).mean().values
    
    # 4. Setup Postprocessor
    with open(os.path.join(project_root, "pose_analysis/exercises/squat/cfg.yaml"), 'r') as f:
        cfg = yaml.safe_load(f)
    postprocessor = PostprocessorLegacy(full_cfg=cfg, movement="squat", user_height=185)
    
    fps = 30.0
    # Map 'unlabelled' (0) to 'rest_up' (1) so the tracker starts 'open'
    tag_map = {"rest_up": 1, "going_up": 2, "rest_down": 3, "going_down": 4, "unlabelled": 1}
    
    gt_df = pd.read_csv(csv_path)
    
    # 5. Run Kinematics
    for i in range(len(smooth_cy)):
        if i >= len(gt_df): break
        tag_name = gt_df.iloc[i]['Tag']
        tag_id = tag_map.get(tag_name, 0)
        timestamp = i / fps
        
        postprocessor.run(
            tag=tag_id, 
            fid=i, 
            com=smooth_cy[i], 
            ts=timestamp,
            bbox=bboxes[i]
        )

    # 6. Final Report
    logger.info("\n--- FINAL CLEANED BARBELL KINEMATICS ---")
    if not postprocessor.reps:
        logger.warning("No reps found matching the criteria.")
        
    for idx, rep in enumerate(postprocessor.reps):
        times = rep.times
        v_data = rep.velocities
        
        # Extact distance directly from the dictionary keys matching the log
        # The PostprocessorLegacy stores distances in the velocities dict
        d1 = v_data.get('dist1_cm', 0)
        d2 = v_data.get('dist2_cm', 0)
        
        # Last resort fallback if they are missing
        if d2 == 0 and 'Phase 2' in v_data:
            d2 = v_data['Phase 2'] * times.get('Going Up', 0) * 100
            
        logger.info(f"Rep {idx}: ROM={d2/2.54:.1f}\", Ascent={v_data.get('Phase 2',0):.2f}m/s, Descent={v_data.get('Phase 1',0):.2f}m/s")

if __name__ == "__main__":
    clean_and_run()
