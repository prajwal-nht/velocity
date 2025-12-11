import cv2
import os
import yaml
import time
import datetime
from typing import Optional
import logging
from utils.profiler import Profiler
from utils.logging_utils import get_logger


class VideoHandler:
    def __init__(self, config_path: str = "video_handler/video_config.yaml", debug=False, logger=None,
                 open_source: bool = True):
        """
        Initialize VideoHandler from a YAML config.

        :param config_path: Path to the YAML configuration file.
        :param debug: boolean if to set system in debug mode.
        """
        # Load YAML config
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.logger = logger or get_logger('VideoHandler', log_dir="logs",
                                           level=logging.DEBUG if debug else logging.INFO)
        self.debug = debug
        # Extract config fields
        self.use_camera = self.cfg.get("use_camera", True)
        self.camera_index = self.cfg.get("camera_index", 0)
        self.video_path = self.cfg.get("video_path", "")
        self.record_output = self.cfg.get("record_output", False)
        self.output_path = self.cfg.get("output_path", "output")
        self.required_fps = self.cfg.get("required_fps", 30)
        self.rotation = self.cfg.get("rotation", 0)

        # Internal state
        self.cap: Optional[cv2.VideoCapture] = None
        self.out_writer: Optional[cv2.VideoWriter] = None
        self.last_frame_time = time.time()

        if open_source:
            self._open_source()

    def __del__(self):
        self.release()

    def reset(self):
        self.release()
        self._open_source()
        if self.record_output:
            self._init_writer()

    def switch_source(self, new_source):
        self.release()
        self.video_path = new_source
        self.cap = cv2.VideoCapture(new_source)

        if not self.cap.isOpened():
            msg = f"Failed to switch source. source={self.video_path}"
            self.logger.error(msg)
            raise RuntimeError(msg)

    def release_writer(self):
        if self.out_writer:
            self.out_writer.release()

    def finish_rec(self):
        if self.out_writer:
            self.out_writer.release()

    def _open_source(self):
        """Open camera or video file based on config."""
        if self.cap:
            self.cap.release()
        with Profiler("VideoHandlerOpen"):
            if self.use_camera:
                self.logger.info(f"Opening camera index={self.camera_index}")
                self.cap = cv2.VideoCapture(self.camera_index)
                self.logger.info(f"Camera backend: {self.cap.getBackendName()}")
            else:
                self.logger.info(f"Opening video file={self.video_path}")
                self.cap = cv2.VideoCapture(self.video_path)

            if not self.cap.isOpened():
                msg = f"Failed to open camera/video. use_camera={self.use_camera}, source={self.camera_index if self.use_camera else self.video_path}"
                self.logger.error(msg)
                raise RuntimeError(msg)

    def _init_writer(self):
        """Set up cv2.VideoWriter if record_output is True."""
        # We can read resolution from the capture or specify custom
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.rotation in [90, 270]:
            width, height = height, width
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        os.makedirs(self.output_path, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        file_name = os.path.join(self.output_path, f"{ts}.mp4")
        # i want to set a file name under output with the timestamp mark as YY_MM_DD_hh_mm_ss.mp4
        self.logger.info(f"Recording output to {file_name} at {self.required_fps} FPS, size=({width},{height})")
        self.out_writer = cv2.VideoWriter(file_name, fourcc, self.required_fps, (width, height))

    def read_frame(self):
        """
        Read the next frame.
        If required_fps is set, this method might skip frames or wait to maintain approximate real-time.
        """
        cam_fps = None
        with Profiler("VideoHandlerRead"):
            ret, frame = self.cap.read()
            if not ret:
                self.logger.warning("No more frames or read error.")
                return None
            if self.use_camera and cam_fps is None:
                cam_fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.logger.info(f"Camera FPS: {cam_fps}")
            frame = self.rotate_frame(frame)
            # If recording, write to out_writer
            if self.out_writer:
                self.out_writer.write(frame)

            # Possibly enforce some timing to approximate 'required_fps'
            # current_time = time.time()
            # elapsed = current_time - self.last_frame_time
            # expected_time = 1.0 / self.required_fps if self.use_camera else 1.0 / 30
            # if elapsed < expected_time:
            #     # Sleep or do nothing to maintain consistent FPS (optional)
            #     time.sleep(expected_time - elapsed)
            # self.last_frame_time = time.time()

            return frame

    def release(self):
        """Release the resources."""
        with Profiler("VideoHandlerRelease"):
            # if self.cap and self.cap.isOpened():
            if self.cap:
                self.cap.release()
            if self.out_writer:
                self.out_writer.release()
            self.logger.info("VideoHandler released all resources.")

    def rotate_frame(self, frame):
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame
