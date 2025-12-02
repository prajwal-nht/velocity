import logging
import os
import pickle
import random
from functools import partial
from pathlib import Path
from typing import Optional, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from object_detector.yolo_infer import YoloInfer
from pose_analysis.pose_analysis_model import PoseAnalysisModel
from pose_analysis.test_pose_analysis import display_label
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug
from utils.logging_utils import get_logger
from utils.profiler import Profiler
# local imports
from video_handler.video_handler import VideoHandler

logger = get_logger(__name__, log_dir="logs", level=logging.DEBUG)


class VideoPosePipeline:
    """
    A pipeline that:
      1) reads video frames (VideoHandler),
      2) runs YOLO -> detection,
      3) runs ReID if needed,
      4) uses Mtracker to get skeleton (17x3),
      5) returns a skeleton and label for each frame.
    """

    def __init__(self, logger=None, debug=True, debug_path: Optional[Path] = None, resize_width=None,
                 resize_height=None, cut_from_left=0, cut_from_right=0, cut_from_top=0, cut_from_bottom=0):
        self._cut_from_left = cut_from_left
        self._cut_from_right = cut_from_right
        self._cut_from_top = cut_from_top
        self._cut_from_bottom = cut_from_bottom
        self._resize_width = resize_width
        self._resize_height = resize_height
        self._debug_path = debug_path
        self.logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)
        self.debug = debug

        with Profiler("PipelineInitComponents"):
            self.vh = VideoHandler(config_path="video_handler/video_config.yaml", debug=debug, open_source=False)
            self.vh.record_output = False
            self.vh.use_camera = False

            self.detector = YoloInfer(config_path="object_detector/detector_config.yaml")
            self.reid = ReID(config_path="reid/reid_config.yaml", debug=debug)
            self.mtracker = Mtracker(config_path="tracker/tracker_config.yaml", debug=debug)

    def run_on_video(self, video_path, csv_path=None):
        """
        Reads frames from video_path, obtains (feature_vector, label) per frame.
        If csv_path is provided, tries to match frames => label.

        Returns:
            A tuple (all_features, all_labels).
        """

        with Profiler("PipelineRunOnVideo"):
            self.logger.info(f"Running pipeline on video: {video_path}")
            # switch VideoHandler source
            self.vh.switch_source(video_path)
            frame_id = 0
            all_skeletons, all_labels, all_bboxes, all_coms = [], [], [], []

            # read CSV if exists
            if not csv_path or not os.path.isfile(csv_path):
                return all_skeletons, all_labels

            labels_df = pd.read_csv(csv_path)
            if self._debug_path is not None:
                self._debug_path.mkdir(exist_ok=True, parents=True)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                if self._resize_width and self._resize_height:
                    out_size = (self._resize_width, self._resize_height)
                else:
                    out_size = (int(self.vh.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.vh.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                    if self.vh.rotation in [90, 270]:
                        out_size = (out_size[1], out_size[0])
                    out_size = (out_size[0] - self._cut_from_left - self._cut_from_right, out_size[1] - self._cut_from_top - self._cut_from_bottom)

                fps = self.vh.required_fps
                out_writer = cv2.VideoWriter((self._debug_path / Path(video_path).name).as_posix(), fourcc, fps, out_size)
            else:
                out_writer = None

            while True:
                frame = self.vh.read_frame()
                if frame is None:
                    self.logger.debug("No more frames or error reading frame.")
                    break

                # resize frame if needed
                if self._resize_width and self._resize_height:
                    logger.debug(f"Resizing frame to {self._resize_width}x{self._resize_height}")
                    frame = cv2.resize(frame, (self._resize_width, self._resize_height))
                else:
                    if self._cut_from_top:
                        logger.debug(f"Cutting frame from top by {self._cut_from_top}")
                        frame = frame[self._cut_from_top:]
                    if self._cut_from_bottom:
                        logger.debug(f"Cutting frame from bottom by {self._cut_from_bottom}")
                        frame = frame[:-self._cut_from_bottom]
                    if self._cut_from_left:
                        logger.debug(f"Cutting frame from left by {self._cut_from_left}")
                        frame = frame[:, self._cut_from_left:]
                    if self._cut_from_right:
                        logger.debug(f"Cutting frame from right by {self._cut_from_right}")
                        frame = frame[:, :-self._cut_from_right]


                # 1) Detector => list of detection dicts (size=1 if batch=1)
                det_results = self.detector(frame)
                det_dict = det_results[0]

                # 2) ReID => extract features if needed (optional)
                bboxes = det_dict["bbox"]
                feats = self.reid.extract_features(frame, bboxes)

                # 3) Mtracker => get last_pose from track
                normalized_bboxes = det_dict["normalize_bbox"]
                objectness = det_dict["objectness"]
                keypoints = det_dict["keypoints"]

                # pass to tracker
                skeleton_17x3 = self.mtracker.track(
                    frame_id=frame_id,
                    normalized_bboxes=normalized_bboxes,
                    objectness=objectness,
                    features=feats,
                    keypoints=keypoints
                )
                last_bbox = self.mtracker.last_bbox.tolist() if self.mtracker.last_bbox is not None else [0, 0, 0, 0]
                # updated_means = self.mtracker.last_updated_means
                com = self.mtracker.track_history[-1][:2] if len(self.mtracker.track_history) else [0, 0]
                frame_out = draw_tracker_debug(frame, det_dict, self.mtracker.last_updated_means, self.mtracker,
                                               frame_shape=frame.shape[:2])

                # get label if possible
                label = -1
                if labels_df is not None:
                    row = labels_df.loc[labels_df['Frame'] == frame_id]
                    if not row.empty:
                        label = max(0, int(row['Tag'].values[0]))
                frame_out = display_label(frame_out, label)
                if out_writer:
                    out_writer.write(frame_out)
                # increase frame count
                frame_id += 1

                all_skeletons.append(skeleton_17x3)
                all_labels.append(label)
                all_bboxes.append(last_bbox)
                all_coms.append(com)

        # end while
        self.vh.release()
        if out_writer:
            out_writer.release()
        return np.array(all_skeletons), np.array(all_labels), np.array(all_bboxes), np.array(all_coms)


def process_video(video_path, csv_path, pipeline, metadata_only: bool = False, debug_path: Optional[Path] = None,
                  resize_to: Optional[Tuple[int, int]] = None, cut_from_left: int = 0, cut_from_right: int = 0,
                  cut_from_top: int = 0, cut_from_bottom: int = 0):
    """
    Uses pipeline to get skeleton for each frame, plus label. Then
    retrieves metadata like frame_width, fps, etc.
    """
    if pipeline is None:
        pipeline = VideoPosePipeline(logger=logger, debug=True, debug_path=debug_path, resize_width=resize_to[0] if resize_to else None,
                                     resize_height=resize_to[1] if resize_to else None,
                                     cut_from_left=cut_from_left,
                                     cut_from_right=cut_from_right,
                                     cut_from_top=cut_from_top,
                                     cut_from_bottom=cut_from_bottom)
    pipeline.logger.info(f"[process_video] Processing video={video_path}")
    video_dict = {}
    with Profiler("ProcessVideo"):
        if not metadata_only:
            video_dict["skeletons"], video_dict["labels"], video_dict["bboxes"], video_dict[
                "coms"] = pipeline.run_on_video(video_path, csv_path)
        # Retrieve some metadata if needed
        cap = cv2.VideoCapture(video_path)
        video_dict["frame_width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_dict["frame_height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_dict["fps"] = int(cap.get(cv2.CAP_PROP_FPS))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        cap.release()

    return video_dict


def load_data(data_dir, pipeline, max_files: Optional[int] = None, run_pipeline: bool = True,
              metadata_only: bool = False, files_to_load: Optional[List[str]] = None, override_existing: bool = False,
              dest_path: Optional[Path] = None, debug_path: Optional[Path] = None, resize_to: Optional[Tuple[int, int]] = None,
              cut_from_left: int = 0, cut_from_right: int = 0, cut_from_top: int = 0, cut_from_bottom: int = 0):
    """
    Creates or loads data_cache.json,
    calls process_video(...) with the given pipeline for each new video.
    """
    data_dir = Path(data_dir)
    data_dict = {}
    if not run_pipeline:
        return data_dict
    n_files = len(data_dict)
    max_files = max_files if max_files is not None else float("inf")
    pbar = tqdm(desc="Loading data", position=0)
    if n_files < max_files:
        for file_path in data_dir.rglob("*"):
            if files_to_load is not None and file_path.stem not in files_to_load:
                logger.info(f"Skipping {file_path.name}")
                continue
            if file_path.suffix.lower() in ['.mp4', '.avi', '.mov']:
                if dest_path is None:
                    pickle_file_path = file_path.parent / f"{file_path.stem}_metadata.pkl" if metadata_only else file_path.with_suffix(
                        ".pkl")
                else:
                    pickle_file_path = dest_path / file_path.relative_to(
                        data_dir).parent / f"{file_path.stem}_metadata.pkl" if metadata_only else dest_path / file_path.relative_to(
                        data_dir).with_suffix(".pkl")
                    pickle_file_path.parent.mkdir(parents=True, exist_ok=True)
                if not override_existing and pickle_file_path.is_file():
                    with open(pickle_file_path, 'rb') as f:
                        data_dict_for_vid = pickle.load(f)
                    data_dict[file_path.as_posix()] = data_dict_for_vid
                    continue
                csv_path = file_path.with_suffix(".csv")
                if not csv_path.is_file():
                    logger.warning(f"Missing {csv_path} - skipping")
                    continue
                logger.info(f"Processing {file_path}")
                data_dict_for_vid = process_video(file_path.as_posix(), csv_path, pipeline, metadata_only=metadata_only,
                                                  debug_path=debug_path, resize_to=resize_to, cut_from_left=cut_from_left,
                                                  cut_from_right=cut_from_right, cut_from_top=cut_from_top,
                                                  cut_from_bottom=cut_from_bottom)
                with open(pickle_file_path, 'wb') as f:
                    pickle.dump(data_dict_for_vid, f)
                data_dict[file_path.relative_to(data_dir).as_posix()] = data_dict_for_vid
                n_files += 1
                pbar.update(1)
                if n_files >= max_files:
                    break
    return data_dict


def load_and_split_cache(data_dir, test_size=0.2, val_size=0.25, n_videos: Optional[int] = None):
    """
    Instead of pose_model, we use a pipeline that does detection/tracking/pose.
    """

    full_cache = load_data(data_dir, pipeline=None, run_pipeline=False)
    if n_videos is not None and n_videos < len(full_cache):
        logger.info(f"Keeping {n_videos} / {len(full_cache)} videos in cache.")
        full_cache = dict(random.sample(list(full_cache.items()), n_videos))

    video_paths = list(full_cache.keys())
    total_videos = len(video_paths)
    if total_videos == 0:
        logger.warning(f"No videos found in {data_dir}.")
        return {}, {}, {}

    # Calculate split sizes
    test_split = int(max(total_videos * test_size, 1))
    val_split = int(max((total_videos - test_split) * val_size, 1))
    train_split = int(total_videos - test_split - val_split)

    random.shuffle(video_paths)
    train_videos = video_paths[:train_split]
    val_videos = video_paths[train_split:train_split + val_split]
    test_videos = video_paths[train_split + val_split:]

    train_cache = {vp: full_cache[vp] for vp in train_videos}
    val_cache = {vp: full_cache[vp] for vp in val_videos}
    test_cache = {vp: full_cache[vp] for vp in test_videos}

    return train_cache, val_cache, test_cache


class ExerciseData(Dataset):
    def __init__(self, data_cache, window_size, stride, augmentations=None, is_train=False, logger=None, debug=False):
        """
        Initialize the dataset with cached data and optional augmentations.
        """
        self.debug = debug
        self.logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)

        self.data_cache = data_cache
        self.is_train = is_train
        self.augmentations = augmentations
        self.window_size = window_size
        self.stride = stride

        # Create a PoseAnalysisModel to do skeleton->featureVector
        with Profiler("InitPoseAnalysisModel"):
            self.pam = PoseAnalysisModel(config_path="pose_analysis/pose_analysis_config.yaml", debug=self.debug)

        self.video_keys = list(self.data_cache.keys())
        self.video_windows = {}
        self.video_labels = {}

        self.logger.info(f"[ExerciseData] init: #videos={len(self.video_keys)}")
        self.preprocess_epoch()

    def preprocess_epoch(self):
        """
        Preprocess training data: shuffle videos, create windows, and pad sequences.
        """
        with Profiler("ExerciseDataPreprocess"):
            self.video_windows.clear()
            self.video_labels.clear()

            max_windows = 0
            for video_path in self.video_keys:
                vdata = self.data_cache[video_path]
                skeletons = np.array(vdata["skeletons"], dtype=np.float32)  # shape (#frames,17,3)
                labels = np.array(vdata["labels"], dtype=np.int32)
                frame_width = vdata["frame_width"]
                fps = vdata["fps"]

                # Apply augmentations only for training
                if self.is_train and self.augmentations:
                    probabilities = self.augmentations.get("probabilities",
                                                           {"original": 0.5, "horizontal_flip": 0.25, "fps": 0.25})
                    selected_augmentation = \
                        random.choices(list(probabilities.keys()), weights=probabilities.values(), k=1)[
                            0]
                    if selected_augmentation == "horizontal_flip":
                        skeletons = self._apply_horizontal_flip(skeletons, frame_width)
                    elif selected_augmentation == "fps":
                        target_fps = random.choice([5, 10, 15, 20, 25])
                        skeletons, labels = self._adjust_fps(skeletons, labels, fps, target_fps)

                # Convert skeletons to feature vectors
                feature_vectors = np.array([self.pam.preprocess(np.array(landmarks)) for landmarks in skeletons],
                                           dtype=np.float32)  # (#frames, pose_size)

                # Create windows
                video_windows, video_labels = self.create_windows(feature_vectors, labels, self.window_size,
                                                                  self.stride)
                self.video_windows[video_path] = video_windows
                self.video_labels[video_path] = video_labels
                max_windows = max(max_windows, len(video_windows))

            # pad to max_windows
            for video_path in self.video_keys:
                cur_w = self.video_windows[video_path]  # shape (num_win, w_size, pose_size)
                cur_l = self.video_labels[video_path]  # shape (num_win, w_size)
                pad_size = max_windows - len(cur_w)
                if pad_size > 0:
                    pose_size = cur_w.shape[2] if len(cur_w) > 0 else 0
                    self.video_windows[video_path] = np.pad(
                        cur_w, ((0, pad_size), (0, 0), (0, 0)), 'constant', constant_values=0
                    )
                    self.video_labels[video_path] = np.pad(
                        cur_l, ((0, pad_size), (0, 0)), 'constant', constant_values=-1
                    )

    def __getitem__(self, index):
        """
        Retrieve all windows and labels for a single video.
        """
        vid_name = self.video_keys[index]
        windows = self.video_windows[vid_name]
        labels = self.video_labels[vid_name]

        # Convert to PyTorch tensors
        windows_tensor = torch.tensor(windows, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.long)

        return windows_tensor, labels_tensor

    def __len__(self):
        """
        Return the number of videos available.
        """
        return len(self.video_keys)

    @staticmethod
    def create_windows(X, Y, window_size, stride):
        """
                X shape: (#frames, pose_size)
                Y shape: (#frames,)
                Return:
                 windows: shape (num_windows, window_size, pose_size)
                 labels: shape (num_windows, window_size)
                """
        windows, labels, frame_idxs = [], [], []
        for i in range(0, len(X) - window_size + 1, stride):
            windows.append(X[i:i + window_size])
            labels.append(Y[i:i + window_size])
        return np.array(windows), np.array(labels)

    def _apply_horizontal_flip(self, skeletons, frame_width):
        flipped_skeletons = []
        for pose in skeletons:
            flipped_pose = []
            for landmark in pose:
                x, y, confidence = landmark
                flipped_x = frame_width - x  # Flip x-coordinate
                flipped_pose.append([flipped_x, y, confidence])
            flipped_skeletons.append(flipped_pose)
        return flipped_skeletons

    def _adjust_fps(self, skeletons, labels, original_fps, target_fps):
        ratio = original_fps / target_fps
        new_length = int(len(skeletons) / ratio)
        indices = np.linspace(0, len(skeletons) - 1, new_length).astype(int)
        adjusted_skeletons = [skeletons[i] for i in indices]
        adjusted_labels = [labels[i] for i in indices]
        return adjusted_skeletons, adjusted_labels


def create_loaders(data_path, window_size, stride, batch_size, test_size=0.2, val_size=0.25,
                   config_path: str = "train_pipeline/train_config.yaml", label_strategy="first", debug=True,
                   logger=None, n_videos: Optional[int] = None):
    """
    Creates a VideoPosePipeline, loads data from 'data_path', splits into train/val/test,
    and returns DataLoaders.
    """
    logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)
    with Profiler("CreateLoaders"):

        # Load & split data
        train_cache, val_cache, test_cache = load_and_split_cache(
            data_dir=data_path,
            test_size=test_size,
            val_size=val_size,
            n_videos=n_videos,
        )

        if os.path.isfile(config_path):
            with open(config_path, "r") as f:
                augmentations = yaml.safe_load(f)
        else:
            augmentations = None

        # Initialize datasets
        train_dataset = ExerciseData(train_cache, window_size, stride,
                                     augmentations=augmentations, is_train=True,
                                     logger=logger, debug=debug)
        val_dataset = ExerciseData(val_cache, window_size, stride,
                                   augmentations=None, is_train=False,
                                   logger=logger, debug=debug)
        test_dataset = ExerciseData(test_cache, window_size, stride,
                                    augmentations=None, is_train=False,
                                    logger=logger, debug=debug)

        # Create DataLoaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=partial(lstm_custom_collate_fn, label_strategy=label_strategy)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=partial(lstm_custom_collate_fn, label_strategy=label_strategy)
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=partial(lstm_custom_collate_fn, label_strategy=label_strategy)
        )

    return train_loader, val_loader, test_loader, train_dataset


def lstm_custom_collate_fn(batch, label_strategy="first"):
    """
    Collate function for LSTM.
    - 'label_strategy' can be 'first', 'last', or 'middle' to pick the label from each sequence window.
    """
    X_batch, Y_batch = zip(*batch)  # Unpack batch into X and Y

    # Pad X_batch
    X_list = [x.clone().detach().to(dtype=torch.float32) for x in X_batch]
    X_padded = pad_sequence(X_list, batch_first=True, padding_value=0.0)

    # Y_batch is a list of e.g. (W, window_size).
    # We'll pick a single label from each time window based on label_strategy.
    # For now, we assume Y_batch[i] is shape [NUM_WINDOWS_i, window_size], or your code says it's [NUM_WINDOWS_i, window_size].
    Y_list = []
    for y in Y_batch:
        # y is shape (num_windows, window_size)
        # we pick an int from each row depending on strategy
        if label_strategy == "first":
            chosen = [row[0] for row in y]  # first index
        elif label_strategy == "last":
            chosen = [row[-1] for row in y]  # last index
        elif label_strategy == "middle":
            mid_idx = y.shape[1] // 2
            chosen = [row[mid_idx] for row in y]
        else:
            chosen = [row[0] for row in y]  # fallback

        Y_list.append(torch.tensor(chosen, dtype=torch.long))

    # Now we pad that
    Y_padded = pad_sequence(Y_list, batch_first=True, padding_value=-1)

    return X_padded, Y_padded
