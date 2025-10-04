import os
import cv2
import time
import numpy as np
from typing import Tuple, Dict, Optional
from video_handler.video_handler import VideoHandler
from object_detector.yolo_infer import YoloInfer
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker


def draw_tracker_debug(frame,
                       detections: Dict,
                       updated_means: Dict,
                       mtracker: Mtracker,
                       frame_shape: Tuple[int]):
    """
    Draw detailed debug info on the frame: color-coded legend, skeletons for detections,
    bounding boxes for tracks and detections, matched lines between them, and cost info.

    Args:
        frame: The current video frame (BGR).
        detections: A dict with keys like "bbox", "keypoints", etc. from the detector:
            {
              "bbox": np.ndarray of shape (N, 4) => (x1,y1,x2,y2)
              "keypoints": np.ndarray of shape (N,17,3)  [optional]
              ...
            }
        updated_means: A dict of track data from the Mtracker, keyed by track ID. For each track ID:
            {
               "measurement": np.ndarray [x1,y1,x2,y2],  # see your pipeline
               "pose": np.ndarray [17,3] or None
               ...
            }
        mtracker: The Mtracker instance, so we can access:
            - mtracker.tracker_manager.debug_info: info about matched detections/tracks
            - mtracker.tracked_id: set of track IDs that are "selected"
            - mtracker.track_history: if you want to draw the points where track was
            - etc.
        frame_shape: the shape of the frame to un-normalize the updated_means
    Returns:
        The frame with all debug drawings overlaid.
    """

    # 1) Color-coded legend in bottom-left corner
    color_legend = [
        ("Predictions (Red)", (0, 0, 255)),
        ("Detections (Blue)", (255, 0, 0)),
        ("Tracks (Green)", (0, 255, 0)),
        ("Selected Track (White)", (255, 255, 255)),
    ]
    for i, (label, color) in enumerate(color_legend):
        y_pos = frame.shape[0] - (i + 1) * 20
        cv2.putText(frame, label, (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Draw track history
    for point in mtracker.track_history:
        center = tuple((point * [frame.shape[1], frame.shape[0]]).astype(int))
        # center = tuple((point * [1, 1]).astype(int))
        cv2.circle(frame, center, 2, (0, 255, 255), -1)  # Yellow dots for track history

    # 2) (Optional) Draw skeletons for the DETECTOR keypoints
    if len(detections.get("keypoints", [])) and mtracker.draw_all_skeleton:
        for kpts in detections["keypoints"]:
            for start, end in mtracker.skeleton_connections:
                kp_start, kp_end = kpts[start], kpts[end]
                if kp_start[2] > mtracker.min_pose_score and kp_end[2] > mtracker.min_pose_score:
                    cv2.line(frame,
                             (int(kp_start[0]), int(kp_start[1])),
                             (int(kp_end[0]), int(kp_end[1])),
                             (0, 255, 0), 2)

    # 3) Draw the TRACKS (from updated_means) in green or white if selected
    for tid, track_data in updated_means.items():
        bbox = track_data["measurement"] * (list(frame_shape[::-1]) * 2)  # [x1, y1, x2, y2]
        x1t, y1t, x2t, y2t = map(int, bbox)
        color = (0, 255, 0)  # default green

        # If track ID is in debug_info => optionally set color = red or something
        debug_track_ids = [info["track_id"] for info in mtracker.tracker_manager.debug_info]
        if tid in debug_track_ids:
            color = (255, 0, 0)  # or skip if you'd prefer

        # If it's selected, color = white
        if tid in mtracker.tracked_id:
            color = (255, 255, 255)

        # Draw the track bounding box
        cv2.rectangle(frame, (x1t, y1t), (x2t, y2t), color, 2)

        # If there's a pose for this track
        if tid in mtracker.tracked_id and "pose" in track_data and track_data["pose"] is not None:
            pose = track_data["pose"]
            for kp in pose:
                if kp[2] > mtracker.min_pose_score:
                    cv2.circle(frame,
                               (int(kp[0]), int(kp[1])),
                               4,
                               (255, 255, 255),
                               -1)

    # 4) Draw the DETECTIONS in blue (or white if matched to selected track)
    for info in mtracker.tracker_manager.debug_info:
        det_id = info["det_id"]
        # detection bbox => (x1,y1,x2,y2)
        x1_det, y1_det, x2_det, y2_det = map(int, detections["bbox"][det_id])
        det_color = (255, 0, 0)  # blue

        if info["track_id"] in mtracker.tracked_id:
            det_color = (255, 255, 255)  # white if matched to selected track

        # Draw detection box
        cv2.rectangle(frame, (x1_det, y1_det), (x2_det, y2_det), det_color, 2)

        # Draw a line connecting matched detection center -> track center
        track_id = info["track_id"]
        if track_id in updated_means:
            line_color = (255, 255, 255) if (track_id in mtracker.tracked_id) else (255, 255, 0)
            track_bbox = updated_means[track_id]["measurement"] * (list(frame_shape[::-1]) * 2)  # [x1,y1,x2,y2]
            x1t, y1t, x2t, y2t = map(int, track_bbox)
            # track center
            tx_c = (x1t + x2t) // 2
            ty_c = (y1t + y2t) // 2
            # detection center
            dx_c = (x1_det + x2_det) // 2
            dy_c = (y1_det + y2_det) // 2
            cv2.line(frame, (tx_c, ty_c), (dx_c, dy_c), line_color, 2)

        # Add text labels with cost info, detection score, etc.
        w_det = x2_det - x1_det
        h_det = y2_det - y1_det
        label_texts = [
            f"TrackID: {info['track_id']}",
            f"Score: {info['det_score']:.2f}",
            f"IoU: {info['iou_cost']:.2f}",
            f"Feature: {info['feature_cost']:.2f}",
            f"Maha: {info['maha_cost']:.2f}",
            f"W,H: ({w_det},{h_det})"
        ]
        for i_line, txt in enumerate(label_texts):
            y_text = y1_det - 10 - i_line * 15
            cv2.putText(frame,
                        txt,
                        (x1_det, y_text),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1)

    # 5) Draw track history (if you store e.g. (cx, cy) for each track over time)
    for point in mtracker.track_history:
        # If your track_history just stores (x,y) in absolute coords:
        cv2.circle(frame, (int(point[0]), int(point[1])), 3, (0, 255, 255), -1)

    return frame


def test_tracker_sync_pipeline(
        video_path: Optional[str] = None,
        save_output: bool = False,
        show: bool = False,
        debug: bool = False,
        out_path: Optional[str] = None
):
    """
    A minimal synchronous pipeline that:
      1) opens a video using VideoHandler (either from config or via video_path),
      2) runs YoloInfer for detection,
      3) runs ReID for feature extraction,
      4) calls Mtracker.track() to update tracks,
      5) draws results on the frame.

    :param video_path: if provided, overrides the path in VideoHandler config.
    :param save_output: whether to save the processed video
    :param show: whether to show the video in a window
    :param debug: debug logs
    :param out_path: if saving output, path of the .mp4 file to write
    """
    # Initialize each component with its config
    vh = VideoHandler(config_path="video_handler/video_config.yaml", debug=debug)

    # If a video_path is passed, override usage of camera or default path
    if video_path:
        vh.use_camera = False
        vh.record_output = False  # We handle our own writer if save_output=True
        vh.reset()
        vh.switch_source(video_path)  # Let VideoHandler open this video
    else:
        # Otherwise we use whatever is in the config
        vh.reset()

    detector = YoloInfer(config_path="object_detector/detector_config.yaml")
    reid = ReID(config_path="reid/reid_config.yaml", debug=debug)
    mtracker = Mtracker(config_path="tracker/tracker_config.yaml", debug=debug)

    # Optional: set up output writer
    out_writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(vh.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(vh.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # account for rotation if your VideoHandler sometimes rotates frames:
        if vh.rotation in [90, 270]:
            width, height = height, width

        fps = vh.required_fps

        if out_path is None:
            # default output path if none given
            out_path = os.path.join("output", "output_tracker_sync.mp4")

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        print(f"Saving output to {out_path}")
        out_writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frame_count = 0
    dt = []
    while True:
        frame = vh.read_frame()
        if frame is None:
            print("No more frames or error reading frame. Exiting.")
            break

        frame_count += 1
        t0 = time.time()

        # 1) Detector
        det_results = detector(frame)  # list of detection dicts, batch=1 => det_results[0]
        if not det_results:
            # No detections => skip
            dt.append(time.time() - t0)
            if out_writer:
                out_writer.write(frame)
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

        _ = mtracker.track(
            frame_id=frame_count,
            normalized_bboxes=normalized_bboxes,
            objectness=objectness,
            features=features,
            keypoints=keypoints
        )

        updated_means = mtracker.last_updated_means
        # 4) Draw results
        frame_out = draw_tracker_debug(frame, det_dict, updated_means, mtracker, frame_shape=frame.shape[:2])

        dt.append(time.time() - t0)

        # 5) Show or save
        if out_writer:
            out_writer.write(frame_out)
        if show:
            cv2.imshow("Tracker Sync Pipeline", frame_out)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # Cleanup
    vh.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()

    total_time = sum(dt)
    avg_fps = frame_count / total_time if total_time else 0
    print(f"Processed {frame_count} frames, total time {total_time:.2f}s, avg FPS = {avg_fps:.2f}")


def test_tracker_sync_pipeline_dir(
        input_dir: str,
        output_dir: str = "output",
        valid_ext: tuple = (".mp4", ".mov", ".avi"),
        save_output: bool = True,
        show: bool = False,
        debug: bool = False
):
    """
    Process all video files in `input_dir` whose extension is in `valid_ext`.
    For each valid video, run `test_tracker_sync_pipeline` and optionally save output.

    :param input_dir: directory containing video files
    :param output_dir: directory where output videos will be saved
    :param valid_ext: tuple/list of valid extensions (e.g. (".mp4", ".mov"))
    :param save_output: whether to save each processed video
    :param show: whether to display each video in a window
    :param debug: debug logs
    """
    # Create the output directory
    os.makedirs(output_dir, exist_ok=True)

    # Collect all valid videos in the directory
    video_files = []
    for fname in os.listdir(input_dir):
        fpath = os.path.join(input_dir, fname)
        if not os.path.isfile(fpath):
            continue
        lower_fname = fname.lower()
        if lower_fname.endswith(valid_ext):
            video_files.append(fpath)

    if not video_files:
        print(f"No video files found in {input_dir} with extensions {valid_ext}")
        return

    # Sort them alphabetically or by date, if desired
    video_files.sort()

    print(f"Found {len(video_files)} videos to process in {input_dir}.")

    # OPTIONAL: Load YOLO, ReID, Mtracker once for all videos (faster if many videos).
    # But then we must carefully re-init the VideoHandler for each video in a custom function.
    #
    # For clarity, we'll simply call `test_tracker_sync_pipeline()` for each video
    # so it does a full init for each video. That’s simpler to maintain but slower on GPU.

    for vpath in video_files:
        base = os.path.basename(vpath)
        name_wo_ext, _ = os.path.splitext(base)
        out_path = os.path.join(output_dir, f"{name_wo_ext}_tracker_sync.mp4")
        print(f"\n--- Processing: {vpath} ---")

        test_tracker_sync_pipeline(
            video_path=vpath,
            save_output=save_output,
            show=show,
            debug=debug,
            out_path=out_path
        )


if __name__ == "__main__":
    # test_tracker_sync_pipeline(save_output=False, show=False, debug=True)
    test_tracker_sync_pipeline_dir(
        input_dir="example_data/rotated_deadlift",
        output_dir="output/deadlift",
        valid_ext=(".mp4", ".mov"),
        save_output=True,
        show=False,
        debug=True
    )
