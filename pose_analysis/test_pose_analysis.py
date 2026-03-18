import pickle
from pathlib import Path

import cv2
import time
import os
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
import datetime

from tqdm import tqdm

from video_handler.video_handler import VideoHandler
from object_detector.yolo_infer import YoloInfer
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug
from pose_analysis.pose_analysis_model import PoseAnalysisModel
from pose_analysis.prediction_logger import PredictionLogger
from utils.profiler import Profiler

def display_label(frame: np.ndarray, label: int):
    cv2.putText(frame,
                f'\nLabel: {label}',
                (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    return frame

def display_debug_info(frame: np.ndarray, pam: PoseAnalysisModel):
    """
    Display debug information by drawing on the frame.

    :param frame: The frame to draw debug information on.
    """
    cv2.putText(frame,
                f'Tag: {pam.label_descriptions[pam.tag_memory[-1]] if pam.tag_memory else "Unknown"}',
                (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    cv2.putText(frame,
                f'Count: {len(pam.rep_paces)}',
                # f'Count: {pam.rep_count}',
                (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)

    up_duration = pam.rep_paces.get(pam.rep_count, {}).get('Going Up', 0)
    up_duration_timestamp = pam.rep_paces_time.get(pam.rep_count, {}).get('Going Up', 0)
    down_duration = pam.rep_paces.get(pam.rep_count, {}).get('Going Down', 0)
    down_duration_timestamp = pam.rep_paces_time.get(pam.rep_count, {}).get('Going Down', 0)

    # Correct Mapping of Phase 1/2 to Up/Down based on exercise type
    # For Shoulder Press [2, 4]: Phase 1 is Up, Phase 2 is Down
    # For Deadlift [4, 2]: Phase 1 is Down, Phase 2 is Up
    if pam._postprocessor.pose_sequence == [2, 4]:
        up_velocity = pam.rep_velocities.get(pam.rep_count, {}).get('Phase 1', 0)
        down_velocity = pam.rep_velocities.get(pam.rep_count, {}).get('Phase 2', 0)
    else:
        down_velocity = pam.rep_velocities.get(pam.rep_count, {}).get('Phase 1', 0)
        up_velocity = pam.rep_velocities.get(pam.rep_count, {}).get('Phase 2', 0)

    cv2.putText(frame,
                f'Up duration: {up_duration:.2f}/ {up_duration_timestamp:.2f} sec',
                (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    cv2.putText(frame,
                f'Down duration: {down_duration:.2f}/ {down_duration_timestamp:.2f} sec',
                (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    cv2.putText(frame,
                f'Up velocity:  {up_velocity:.2f} m/s',
                (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    cv2.putText(frame,
                f'Down velocity:{down_velocity:.2f} m/s',
                (30, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)
    return frame


def draw_pose_debug_plots(pam: PoseAnalysisModel, vid_save_path: str):
    """
    Produce three PNGs + one TXT:
      • _tag_history.png
      • _com_vs_tag.png        (★ = rep bounds)
      • _rep_metrics.png       (velocities & scale)
      • _raw_debug.txt         (numeric dump)
    """
    tags, com = np.array(pam.debug_memory).T
    base = vid_save_path.replace(".mp4", "")

    # 0) raw dump ------------------------------------------------------
    np.savetxt(base + "_raw_debug.txt", pam.debug_memory, fmt="%.3f")

    # 1) tag history ---------------------------------------------------
    plt.figure(figsize=(10, 3))
    plt.plot(tags, ".-")
    plt.grid(True)
    yvals = sorted(set(tags))
    plt.yticks(yvals, [pam.label_descriptions.get(int(t), "?") for t in yvals])
    plt.title("Tag history")
    plt.savefig(base + "_tag_history.png");
    plt.close()

    # 2) COM-Y vs tag (+ ★) -------------------------------------------
    plt.figure(figsize=(10, 3))
    colors = ['r', 'b', 'g', 'k', 'm', 'c']
    for i, (y, t) in enumerate(zip(com, tags)):
        plt.scatter(i, y, color=colors[int(t) % len(colors)], s=8)

    # rep bounds can be dict{idx:(s,e)} or list[(s,e)]
    bounds = getattr(pam, "rep_boundaries", {})
    it = bounds.items() if isinstance(bounds, dict) else enumerate(bounds, 1)
    for rep_idx, (s, e) in it:
        plt.scatter([s, e], [com[s], com[e]], marker='*', s=140, color='gold')

    plt.title("COM-Y by tag   (★ = rep start / end)")
    plt.grid(True)
    plt.savefig(base + "_com_vs_tag.png");
    plt.close()

    # 3) per-rep metrics ----------------------------------------------
    if bounds:
        rep, h_px, scale, v_up, v_down = [], [], [], [], []
        for idx, (s, e) in it:
            seg = np.asarray(pam.center_mass_memory[s:e + 1])
            if seg.size == 0:
                print(f"Warning: Empty COM segment for rep {idx} (s={s}, e={e}), skipping.")
                continue
            hp = np.ptp(seg)
            h_px.append(hp)
            rep.append(idx)
            scale.append(pam.user_height_cm / hp if hp else 0)
            v_up.append(pam.rep_velocities[idx]["Velocity Up"])
            v_down.append(pam.rep_velocities[idx]["Velocity Down"])

            print(f"Rep {idx:2d}: height_px={hp:6.1f}  cm/px={scale[-1]:7.4f}  "
                  f"v_up={v_up[-1]:6.3f}  v_down={v_down[-1]:6.3f}")

        x = np.arange(len(rep))
        plt.figure(figsize=(10, 3))
        plt.bar(x - 0.2, v_down, width=0.2, label="Velocity Down")
        plt.bar(x, v_up, width=0.2, label="Velocity Up")
        plt.plot(x + 0.2, scale, "k.-", label="cm / px scale")
        plt.xticks(x, rep)
        plt.xlabel("Rep #");
        plt.legend();
        plt.grid(True, axis='y')
        plt.title("Velocities & scale per rep")
        plt.savefig(base + "_rep_metrics.png");
        plt.close()

    print("Saved plots next to video.")


def test_pose_analysis_flow(model_type="squat", exercise_name: str = "squat" , save_output=False, show=False, debug=False):
    """
    A minimal synchronous pipeline that:
      1) opens a video using VideoHandler
      2) runs YoloInfer for detection
      3) runs ReID for feature extraction
      4) calls Mtracker.track() to update tracks
      5) calls PoseAnalysisModel.process_frame() to update state machine
      6) draws results on the frame
    Optionally saves the output to a video file if 'save_output' is True.
    """
    # Initialize each component with its config
    vh = VideoHandler(config_path="video_handler/video_config.yaml", debug=debug)
    vh.reset()
    detector = YoloInfer(config_path="object_detector/detector_config.yaml")
    reid = ReID(config_path="reid/reid_config.yaml", debug=debug)
    mtracker = Mtracker(config_path="tracker/tracker_config.yaml", debug=debug)
    pam = PoseAnalysisModel(exercise=exercise_name,
                            model_type=model_type,
                            user_height=180,
                            debug=debug)

    # Initialize prediction logger
    video_name = Path(vh.video_path).stem if not vh.use_camera else "camera_feed"
    pred_log_path = os.path.join('output', f"{video_name}_predictions.txt")
    pred_logger = PredictionLogger(
        output_path=pred_log_path,
        label_descriptions=pam.label_descriptions
    )

    # Optional: set up output writer
    out_writer = None
    if save_output:
        # We need to read the first frame to know the exact dimensions and FPS
        success, first_frame = vh.cap.read()
        if not success:
            print("Error: Could not read first frame to initialize VideoWriter")
            return
        
        # Reset VideoHandler so we can process from frame 1
        vh.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Determine actual dimensions of the frame (after rotation)
        first_frame = vh.rotate_frame(first_frame)
        height, width = first_frame.shape[:2]
        
        # Get actual FPS from video file, or fallback to config
        file_fps = vh.cap.get(cv2.CAP_PROP_FPS)
        fps = file_fps if (file_fps > 0 and file_fps < 100) else vh.required_fps
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        os.makedirs("output", exist_ok=True)
        
        # Fix output path generation
        ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        outpath = os.path.join('output', f"{ts}.mp4")
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        
        out_writer = cv2.VideoWriter(outpath, fourcc, fps, (width, height))
        if not out_writer.isOpened():
            print(f"Warning: Could not open video writer for {outpath}")
            out_writer = None
        else:
            print(f"Saving output to {outpath} ({width}x{height} at {fps} FPS)")

    # Define video FPS for accurate timestamping
    video_fps = vh.cap.get(cv2.CAP_PROP_FPS) or vh.required_fps

    frame_count = 0
    dt = []
    total_reps = 0
    pbar = tqdm(total=0, position=0)  # total=0 lets it run indefinitely
    all_skeletons, all_labels, all_bboxes, all_coms = [], [], [], []
    while True:
        frame = vh.read_frame()
        if frame is None:
            print("No more frames or error reading frame. Exiting.")
            break

        frame_count += 1
        pbar.update(1)
        pbar.total = frame_count
        t0 = time.time()
        
        # Use real video timestamps for accurate duration on VFR/HFR files (like iPad)
        if not vh.use_camera:
            v_ts = vh.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            # If POS_MSEC is 0 (first frame) or fails (returns 0 for all frames on some codecs)
            # Use frame counting as a fallback, but preserve the 0.0 start.
            if v_ts > 0:
                timestamp = v_ts
            else:
                timestamp = (max(0, frame_count - 1) / video_fps)
        else:
            timestamp = t0
        # 1) Detector
        det_results = detector(frame)  # list of detection dicts, batch=1 => det_results[0]
        if not det_results:
            # No detections => skip
            dt.append(time.time() - t0)
            if out_writer:
                out_writer.write(frame)
            if show:
                cv2.imshow("Tracker Sync Pipeline", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            continue

        det_dict = det_results[0]  # we only have 1 image in the batch
        # 2) ReID
        # 'bbox' is shape (N,4), 'features' is None initially
        bboxes = det_dict["bbox"]  # each row: x1,y1,x2,y2 or x,y,w,h?

        # reid features
        features = reid.extract_features(frame, bboxes)  # shape (N, feat_dim)

        # 3) Mtracker
        # We also get 'normalize_bbox' from det_dict if that's what the tracker expects
        normalized_bboxes = det_dict["normalize_bbox"]  # shape (N,4)
        objectness = det_dict["objectness"]  # shape (N,)
        keypoints = det_dict["keypoints"]  # shape (N,17,3)

        landmarks = mtracker.track(
            frame_id=frame_count,
            normalized_bboxes=normalized_bboxes,
            objectness=objectness,
            features=features,
            keypoints=keypoints
        )

        updated_means = mtracker.last_updated_means
        # 4) Draw results
        frame_out = draw_tracker_debug(frame, det_dict, updated_means, mtracker, frame_shape=frame.shape[:2])
        last_bbox = mtracker.last_bbox.tolist() if mtracker.last_bbox is not None else [0, 0, 0, 0]
        last_center = mtracker.track_history[-1] if len(mtracker.track_history) else (0, 0)
        all_bboxes.append(last_bbox)
        all_skeletons.append(landmarks)
        all_coms.append(last_center)

        rep_count, cur_tag = pam.process_frame(landmarks, last_center[1], frame_count, timestamp, last_bbox, img_height=frame.shape[0])
        
        # Log frame prediction
        try:
            pred_logger.log_frame(
                frame_num=frame_count,
                timestamp=timestamp,
                state_label=cur_tag,
                rep_count=rep_count,
                com_y=last_center[1]
            )
        except Exception as e:
            if debug:
                print(f"Warning: Failed to log frame {frame_count}: {e}")
        
        if debug and total_reps != rep_count:
            total_reps = rep_count
            print(f"Frame: {frame_count}, rep_count={rep_count}, current_tag={cur_tag}")
            print(f"frame id durations\n:{pam.rep_paces[rep_count]}")
            print(f"frame timestamp durations\n:{pam.rep_paces_time[rep_count]}")
            print(f"frame velocity durations\n:{pam.rep_velocities[rep_count]}")

        frame_out = display_debug_info(frame_out, pam)

        dt.append(time.time() - t0)

        # 5) Show or save
        if out_writer:
            if frame_out.shape[1] == width and frame_out.shape[0] == height:
                out_writer.write(frame_out)
            else:
                print(f"Warning: Frame size mismatch at frame {frame_count}. "
                      f"Expected {width}x{height}, got {frame_out.shape[1]}x{frame_out.shape[0]}")
        if show:
            cv2.imshow("Tracker Sync Pipeline", frame_out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Cleanup
    vh.release()
    if out_writer:
        out_writer.release()
        print(f"Output video saved successfully")
    cv2.destroyAllWindows()

    # Write prediction log
    try:
        pred_logger.write_to_file()
    except Exception as e:
        print(f"Error writing prediction log: {e}")

    # Save analysis data to pickle
    try:
        all_bboxes = np.stack(all_bboxes)
        all_skeletons = np.stack(all_skeletons)
        all_coms = np.stack(all_coms)

        with open(Path('output') / f"{Path(vh.video_path).stem}.pkl", "wb") as f:
            pickle.dump({
                "bboxes": all_bboxes, 
                "skeletons": all_skeletons, 
                "coms": all_coms,
                "rep_count": pam.rep_count,
                "rep_velocities": pam.rep_velocities,
                "rep_paces": pam.rep_paces,
                "rep_paces_time": pam.rep_paces_time,
                "rep_boundaries": pam._postprocessor.rep_boundaries,
                "reps": pam._postprocessor.reps
            }, f)
        print(f"Analysis data saved to pickle file")
    except Exception as e:
        print(f"Error saving pickle file: {e}")
        print(f"Rep data still available: rep_count={pam.rep_count}, velocities={pam.rep_velocities}")

    total_time = sum(dt)
    avg_fps = frame_count / total_time if total_time else 0
    print(f"Processed {frame_count} frames, total time {total_time:.2f}s, avg FPS = {avg_fps:.2f}")

    # After the loop, we can show the tag history or do some matplot plots
    print("Final Rep Count:", pam.rep_count)

    if save_output:
        ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        vid_save_path = vh.video_path if not vh.use_camera else os.path.join(vh.output_path, f"{ts}.mp4")
        draw_pose_debug_plots(pam, os.path.join('output', os.path.basename(vid_save_path)))


if __name__ == "__main__":
    test_pose_analysis_flow(
        model_type="shoulder",      # Exercise folder name
        exercise_name="shoulder",   # Specific exercise variant
        save_output=True,           # Save annotated video
        show=False,                 # Set True to see live preview
        debug=True                  # Print detailed logs
    )
    Profiler.print()
