
import argparse
import pickle
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm

from pose_analysis.pose_analysis_model import PoseAnalysisModel


def run_exercise_model_on_keypoints(
    keypoints_path: str,
    exercise: str = "deadlift",
    model_type: str = "deadlift",
    user_height: int = 180,
    debug: bool = False
):
    
    print(f"Loading keypoints from: {keypoints_path}")
    
    # Support both pickle and JSON
    keypoints_path_obj = Path(keypoints_path)
    if keypoints_path_obj.suffix == '.json':
        with open(keypoints_path, "r") as f:
            data = json.load(f)
        # Convert lists back to numpy arrays
        data["keypoints"] = np.array(data["keypoints"])
        data["bboxes"] = np.array(data["bboxes"])
        data["timestamps"] = np.array(data["timestamps"])
        data["frame_ids"] = np.array(data["frame_ids"])
        data["video_shape"] = tuple(data["video_shape"])
    else:
        with open(keypoints_path, "rb") as f:
            data = pickle.load(f)
    
    keypoints = data["keypoints"]  
    bboxes = data["bboxes"]  
    timestamps = data["timestamps"] 
    frame_ids = data["frame_ids"]  
    video_shape = data["video_shape"]  
    
    print(f"Loaded {len(keypoints)} frames")
    print(f"Video shape: {video_shape}")
    print(f"Exercise: {exercise}, Model: {model_type}, User height: {user_height} cm")
    
    print("Initializing exercise model...")
    pam = PoseAnalysisModel(
        exercise=exercise,
        model_type=model_type,
        user_height=user_height,
        debug=debug
    )
    
    print("Processing frames...")
    img_height = video_shape[0]
    
    for i in tqdm(range(len(keypoints)), desc="Running exercise model"):
        landmarks = keypoints[i]  # (17, 3)
        bbox = bboxes[i]  # (4,)
        timestamp = timestamps[i]
        frame_id = frame_ids[i]
        
        bbox_center_y = (bbox[1] + bbox[3]) / 2.0
        
        rep_count, current_tag = pam.process_frame(
            landmarks=landmarks,
            bbox_feature=bbox_center_y,
            frame_id=int(frame_id),
            timestamp=timestamp,
            bbox=bbox.tolist(),
            img_height=img_height
        )
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Total reps detected: {pam.rep_count}")
    
    if pam.rep_count > 0:
        print("\nPer-rep metrics:")
        print("-" * 60)
        
        for rep_idx in range(1, pam.rep_count + 1):
            print(f"\nRep {rep_idx}:")
            
            if rep_idx in pam.rep_paces:
                print(f"  Frame counts: {pam.rep_paces[rep_idx]}")
            
            if rep_idx in pam.rep_paces_time:
                times = pam.rep_paces_time[rep_idx]
                print(f"  Time durations:")
                for phase, duration in times.items():
                    print(f"    {phase}: {duration:.2f}s")
            
            if rep_idx in pam.rep_velocities:
                velocities = pam.rep_velocities[rep_idx]
                print(f"  Velocities:")
                for phase, velocity in velocities.items():
                    print(f"    {phase}: {velocity:.3f} m/s")
            
            if hasattr(pam._postprocessor, 'rep_boundaries') and rep_idx in pam._postprocessor.rep_boundaries:
                start, end = pam._postprocessor.rep_boundaries[rep_idx]
                print(f"  Frame range: {start} - {end}")
    
    print("\n" + "="*60)
    
    output_path = Path(keypoints_path).with_suffix('.results.pkl')
    results = {
        "rep_count": pam.rep_count,
        "rep_paces": pam.rep_paces,
        "rep_paces_time": pam.rep_paces_time,
        "rep_velocities": pam.rep_velocities,
        "rep_boundaries": pam._postprocessor.rep_boundaries if hasattr(pam._postprocessor, 'rep_boundaries') else {},
        "debug_memory": pam.debug_memory,
        "exercise": exercise,
        "model_type": model_type,
        "user_height": user_height
    }
    
    with open(output_path, "wb") as f:
        pickle.dump(results, f)
    
    print(f"\nResults saved to: {output_path}")
    
    json_path = output_path.with_suffix('.results.json')
    
    def convert_to_native(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        return obj
    
    json_results = convert_to_native(results)
    
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    
    print(f"Also saved JSON to: {json_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run exercise model on pre-extracted keypoints")
    parser.add_argument("--keypoints", type=str, required=True, 
                        help="Path to keypoints pickle file (from extract_keypoints.py)")
    parser.add_argument("--exercise", type=str, default="deadlift",
                        help="Exercise name (deadlift, shoulder, squat, clean)")
    parser.add_argument("--model-type", type=str, default=None,
                        help="Model folder name (defaults to same as exercise)")
    parser.add_argument("--user-height", type=int, default=180,
                        help="User height in cm for velocity calculation")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug logging")
    
    args = parser.parse_args()
    
    model_type = args.model_type if args.model_type else args.exercise
    
    run_exercise_model_on_keypoints(
        keypoints_path=args.keypoints,
        exercise=args.exercise,
        model_type=model_type,
        user_height=args.user_height,
        debug=args.debug
    )


if __name__ == "__main__":
    main()
