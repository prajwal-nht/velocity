"""
Live camera processing script for SmartPose
Run this separately for real-time camera analysis:
    python SmartPoseEdge_Motivision/streamlit_UI/camera_live.py
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import cv2
import argparse
from camera_processor import CameraProcessor


def main():
    parser = argparse.ArgumentParser(description="Live camera pose analysis")
    parser.add_argument("--exercise", type=str, default="deadlift", 
                       choices=["deadlift", "squat", "bench_press"],
                       help="Exercise type to analyze")
    parser.add_argument("--height", type=int, default=180,
                       help="User height in cm")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera device index")
    parser.add_argument("--save", type=str, default=None,
                       help="Path to save output video (optional)")
    
    args = parser.parse_args()
    
    print(f"Starting camera analysis for {args.exercise}...")
    print(f"User height: {args.height} cm")
    print("Press 'q' to quit, 'r' to reset rep count")
    
    # Initialize camera
    cap = cv2.VideoCapture(args.camera)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Get camera properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Camera: {width}x{height} @ {fps}fps")
    
    # Initialize processor
    processor = CameraProcessor(exercise=args.exercise, user_height=args.height)
    
    # Setup video writer if save path provided
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))
        print(f"Saving output to: {args.save}")
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to read frame")
                break
            
            # Process frame
            processed_frame = processor.process_frame(frame)
            
            # Save frame if writer is active
            if writer:
                writer.write(processed_frame)
            
            # Display
            cv2.imshow('SmartPose Live Analysis', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                processor.reset()
                print("Rep count reset")
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"\nFinal rep count: {processor.rep_count}")
        if args.save:
            print(f"Video saved to: {args.save}")


if __name__ == "__main__":
    main()
