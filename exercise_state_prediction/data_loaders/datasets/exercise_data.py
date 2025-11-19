import logging
import random
from typing import Literal, Dict, Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from exercise_state_prediction.data_loaders.datasets.feature_extractors.feature_extractor_factory import \
    FeatureExtractorFactory
from utils.logging_utils import get_logger
from utils.profiler import Profiler


def lstm_custom_collate_fn(batch):
    """
    Collate function for LSTM.
    - 'label_strategy' can be 'first', 'last', or 'middle' to pick the label from each sequence window.
    """
    windows_tensors, labels_tensors, vid_names, frame_idxs = zip(*batch)  # Unpack batch into X and Y

    # Pad X_batch
    # X_list = [x.clone().detach().to(dtype=torch.float32) for x in X_batch]
    # X_padded = pad_sequence(X_list, batch_first=True, padding_value=0.0)
    windows_padded = pad_sequence(windows_tensors, batch_first=True, padding_value=0.0)
    # labels_padded = pad_sequence(labels_tensors, batch_first=True, padding_value=-1)
    labels_stacked = torch.stack(labels_tensors, dim=0)
    frame_idxs_stacked = torch.stack(frame_idxs, dim=0) if isinstance(frame_idxs[0], torch.Tensor) else torch.tensor(frame_idxs, dtype=torch.long)

    # Y_batch is a list of e.g. (W, window_size).
    # We'll pick a single label from each time window based on label_strategy.
    # For now, we assume Y_batch[i] is shape [NUM_WINDOWS_i, window_size], or your code says it's [NUM_WINDOWS_i, window_size].
    # Y_list = []
    # for y in Y_batch:
    #     # y is shape (num_windows, window_size)
    #     # we pick an int from each row depending on strategy
    #     if label_strategy == "first":
    #         chosen = [row[0] for row in y]  # first index
    #     elif label_strategy == "last":
    #         chosen = [row[-1] for row in y]  # last index
    #     elif label_strategy == "middle":
    #         mid_idx = y.shape[1] // 2
    #         chosen = [row[mid_idx] for row in y]
    #     else:
    #         chosen = [row[0] for row in y]  # fallback
    #
    #     Y_list.append(torch.tensor(chosen, dtype=torch.long))
    #
    # # Now we pad that
    # Y_padded = pad_sequence(Y_list, batch_first=True, padding_value=-1)

    return windows_padded, labels_stacked, list(vid_names), frame_idxs_stacked


class ExerciseData(Dataset):
    def __init__(self, data_cache, window_size, stride,
                 label_strategy: Literal["first", "last", "middle"], feature_extractor_cfg: Dict[str, Any],
                 augmentations=None, is_train=False, logger=None,
                 debug=False, norm_features: bool = False):
        """
        Initialize the dataset with cached data and optional augmentations.
        """
        self._norm_features = norm_features
        self._label_strategy = label_strategy
        self.debug = debug
        self.logger = logger or get_logger(__name__, log_dir="logs", level=logging.DEBUG if debug else logging.INFO)

        self.data_cache = data_cache
        self.is_train = is_train
        self.augmentations = augmentations
        self.window_size = window_size
        self.stride = stride

        self._feature_extractor = FeatureExtractorFactory.create(feature_extractor_cfg)

        self.video_keys = list(self.data_cache.keys())
        self.video_windows = []
        self.video_labels = []
        self.video_frame_idxs = []
        self.video_names = []

        self.logger.info(f"[ExerciseData] init: #videos={len(self.video_keys)}")
        self.preprocess_epoch()

    def preprocess_epoch(self):
        """
        Preprocess training data: shuffle videos, create windows, and pad sequences.
        """
        with Profiler("ExerciseDataPreprocess"):
            self.video_windows.clear()
            self.video_labels.clear()

            for video_path in self.video_keys:
                vdata = self.data_cache[video_path]
                skeletons = np.array(vdata["skeletons"], dtype=np.float32)  # shape (#frames,17,3)
                labels = np.array(vdata["labels"], dtype=np.int32)
                frame_width = vdata["frame_width"]
                frame_height = vdata["frame_height"]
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
                feature_vectors = self._feature_extractor.extract(skeletons, frame_width=frame_width,
                                                                  frame_height=frame_height, )

                # Create windows
                video_windows, video_labels, video_frame_idxs = self.create_windows(feature_vectors, labels,
                                                                                    self.window_size,
                                                                                    self.stride,
                                                                                    label_strategy=self._label_strategy)

                self.video_windows.extend(video_windows)
                self.video_labels.extend(video_labels)
                self.video_frame_idxs.extend(video_frame_idxs)
                self.video_names.extend([video_path] * len(video_windows))
        if self._norm_features:
            norm_factor = np.abs(np.stack(video_windows, axis=0)).max(axis=(0, 1))
            norm_factor[norm_factor == 0] = 1.0
            self.video_windows = [window / norm_factor for window in video_windows]

    def __getitem__(self, index):
        """
        Retrieve all windows and labels for a single video.
        """
        vid_name = self.video_names[index]
        windows = self.video_windows[index]
        labels = self.video_labels[index]
        frame_idx = self.video_frame_idxs[index]

        # Convert to PyTorch tensors
        windows_tensor = torch.tensor(windows, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        frame_idx = torch.tensor(frame_idx, dtype=torch.long) if frame_idx.ndim == 1 else frame_idx

        return windows_tensor, labels_tensor, vid_name, frame_idx

    def __len__(self):
        """
        Return the number of videos available.
        """
        return len(self.video_windows)

    @staticmethod
    def create_windows(X, Y, window_size, stride, label_strategy: Literal["first", "last", "middle"]):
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
            if label_strategy == "first":
                frame_idx = i

            elif label_strategy == "last":
                frame_idx = i + window_size
            elif label_strategy == "middle":
                frame_idx = i + window_size // 2
            elif label_strategy == "all":
                frame_idx = list(range(i, i + window_size))
            else:
                raise ValueError("label_strategy must be 'first', 'last', or 'middle'")
            labels.append(Y[frame_idx])
            frame_idxs.append(frame_idx)
        return np.array(windows), np.array(labels), np.array(frame_idxs)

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
