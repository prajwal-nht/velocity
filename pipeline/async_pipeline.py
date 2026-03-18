import asyncio
import datetime
import logging
import os
import time

import cv2
import numpy as np
import yaml

from object_detector.yolo_infer import YoloInfer
from pose_analysis.pose_analysis_model import PoseAnalysisModel
from pose_analysis.test_pose_analysis import display_debug_info, draw_pose_debug_plots  # pose analysis info drawing
from reid.reid_extractor import ReID
from tracker.mtracker import Mtracker
from tracker.test_tracker import draw_tracker_debug  # bounding box draws
from utils.logging_utils import get_logger
from utils.profiler import Profiler
from video_handler.video_handler import VideoHandler


class AsyncPipeline:
    def __init__(self,
                 pipeline_config_path: str = "pipeline/pipeline_config.yaml",
                 debug: bool = False,
                 logger=None):
        self.logger = logger or get_logger("AsyncPipeline", level=logging.DEBUG if debug else logging.INFO)

        with Profiler("PipelineLoadConfig"):
            with open(pipeline_config_path, "r") as f:
                self.cfg = yaml.safe_load(f)

        self.debug = debug

        with Profiler("PipelineInitComponents"):
            # 1) Video Handler
            self.vh = VideoHandler(config_path="video_handler/video_config.yaml", debug=self.debug, logger=self.logger)
            # 2) Detector
            self.detector = YoloInfer(config_path="object_detector/detector_config.yaml", logger=self.logger)
            # 3) ReID
            self.reid = ReID(config_path="reid/reid_config.yaml", debug=self.debug, logger=self.logger)
            # 4) Tracker
            self.mtracker = Mtracker(config_path="tracker/tracker_config.yaml", debug=self.debug, logger=self.logger)
            # 5) Pose Analysis
            self.pose_model = None

        self.socket_server = None  # optional reference
        self.pipeline_tasks = []
        self.pipeline_running = False

        # read queue sizes
        # Store queue sizes but don't create queues yet (they need an event loop)
        self.queue_sizes = self.cfg["queue_sizes"]
        self.frame_queue = None
        self.det_queue = None
        self.reid_queue = None
        self.track_queue = None
        self.pose_queue = None
        self.draw_queue = None

        self.mtracker.reset()

        self.max_batch_size = self.cfg.get("max_batch_size", 4)
        self.drop_policy = self.cfg.get("drop_policy", "drop")

        self.stopped = True  # pipeline not started yet
        self.draw_video = self.cfg.get("draw_video", False)  # boolean if we want to produce a labeled video
        self.show_window = self.cfg.get("show_window", False)  # boolean if we want to show with cv2.imshow

        self.out_writer = None
        self.vid_filename = None
        self.out_video_path = self.cfg.get("draw_video_path", "output")

        self.latencies = []

        Profiler.print(self.logger)

    def _initialize_queues(self):
        """Initialize async queues. Must be called when event loop is running."""
        qs = self.queue_sizes
        self.frame_queue = asyncio.Queue(maxsize=qs["frame"])
        self.det_queue = asyncio.Queue(maxsize=qs["detection"])
        self.reid_queue = asyncio.Queue(maxsize=qs["reid"])
        self.track_queue = asyncio.Queue(maxsize=qs["tracking"])
        self.pose_queue = asyncio.Queue(maxsize=qs["pose"])
        self.draw_queue = asyncio.Queue(maxsize=qs["draw"])

    async def clear_queues(self):
        """Flush all items from every queue so next run is fresh."""
        if self.frame_queue is None:
            return  # Queues not initialized yet
        self.logger.info("Clearing all pipeline queues...")
        for q in [self.frame_queue, self.det_queue, self.reid_queue, self.track_queue, self.pose_queue,
                  self.draw_queue]:
            while not q.empty():
                try:
                    q.get_nowait()
                    q.task_done()
                except asyncio.QueueEmpty:
                    break

    async def capture_frames(self):
        frame_id = 0
        last_frame_time = time.perf_counter()
        try:
            while not self.stopped:
                with Profiler("CaptureFrame"):
                    frame = self.vh.read_frame()
                    if frame is None:
                        self.logger.info("No more frames from VideoHandler.")
                        break
                    frame_id += 1
                    current_time = time.perf_counter()

                    with Profiler("CaptureFrame_QueuePut"): 
                        # put item
                        if self.drop_policy == "drop":
                            try:
                                self.frame_queue.put_nowait((frame_id, frame, current_time))
                            except asyncio.QueueFull:
                                self.logger.info("Frame queue is full, dropping frame.")
                        else:
                            await self.frame_queue.put((frame_id, frame, current_time))

                    with Profiler("CaptureFrame_Timing"):
                        elapsed = current_time - last_frame_time
                        expected_time = 1.0 / self.vh.required_fps
                        if elapsed < expected_time:
                            # Sleep or do nothing to maintain consistent FPS (optional)
                            await asyncio.sleep(expected_time - elapsed)
                        last_frame_time = time.perf_counter()

        except asyncio.CancelledError:
            self.logger.debug("capture_frames task canceled.")
        except Exception as e:
            self.logger.error(f"capture_frames crashed: {e}", exc_info=True)

        # sentinel
        await self.frame_queue.put((None, None, None))
        self.logger.info("capture_frames finished.")

    async def detection_loop(self):
        batch_frames, batch_ids, batch_timestamps = [], [], []
        try:
            while True:
                frame_id, frame, current_time = await self.frame_queue.get()
                self.frame_queue.task_done()
                if frame_id is None:
                    if batch_frames:
                        await self._run_detection_batch(batch_ids, batch_frames, batch_timestamps)
                    await self.det_queue.put((None, None, None, None))
                    break

                batch_frames.append(frame)
                batch_ids.append(frame_id)
                batch_timestamps.append(current_time)

                if len(batch_frames) >= self.max_batch_size:
                    await self._run_detection_batch(batch_ids, batch_frames, batch_timestamps)
                    batch_frames = []
                    batch_ids = []
                    batch_timestamps = []
        except asyncio.CancelledError:
            self.logger.debug("detection_loop task canceled.")
        except Exception as e:
            self.logger.error(f"detection_loop crashed: {e}", exc_info=True)
        self.logger.info("detection_loop finished.")

    async def _run_detection_batch(self, frame_ids, frames, timestamps):
        with Profiler("DetectorBatch"):
            dets_result = self.detector(np.array(frames))
        try:
            if self.drop_policy == "drop":
                self.det_queue.put_nowait((frames, frame_ids, timestamps, dets_result))
            else:
                await self.det_queue.put((frames, frame_ids, timestamps, dets_result))
        except asyncio.QueueFull:
            self.logger.info("Det queue is full, dropping detection result.")

    async def reid_loop(self):
        try:
            while True:
                frames, frame_ids, timestamps, dets_result = await self.det_queue.get()
                self.det_queue.task_done()
                if frame_ids is None:
                    await self.reid_queue.put((None, None, None, None, None))
                    break

                if not dets_result:
                    # pass empty along
                    for fid, tps in zip(frame_ids, timestamps):
                        await self.reid_queue.put((fid, tps, {}, frame, {}))
                    continue

                with Profiler("ReIDBatch"):
                    for fid, tps, frm, d in zip(frame_ids, timestamps, frames, dets_result):
                        if "bbox" not in d or len(d["bbox"]) == 0:
                            await self.reid_queue.put((fid, tps, {}, frm, d))
                            continue
                        bboxes = d["bbox"]
                        feats = self.reid.extract_features(frm, bboxes)
                        d["features"] = feats
                        await self.reid_queue.put((fid, tps, d, frm, d))
        except asyncio.CancelledError:
            self.logger.debug("reid_loop task canceled.")
        except Exception as e:
            self.logger.error(f"reid_loop crashed: {e}", exc_info=True)

        self.logger.info("reid_loop finished.")

    async def tracking_loop(self):
        try:
            while True:
                frame_id, timestamp, data, frame, detections = await self.reid_queue.get()
                self.reid_queue.task_done()
                if frame_id is None:
                    await self.track_queue.put((None, None, None, None))
                    break

                if not data:
                    await self.track_queue.put((frame_id, timestamp, {}, frame))
                    continue

                with Profiler("TrackerMatch"):
                    normalized_bboxes = data.get("normalize_bbox", [])
                    objectness = data.get("objectness", [])
                    features = data.get("features", [])
                    keypoints = data.get("keypoints", [])

                    last_pose = self.mtracker.track(
                        frame_id=frame_id,
                        normalized_bboxes=normalized_bboxes,
                        objectness=objectness,
                        features=features,
                        keypoints=keypoints
                    )
                    last_bbox = self.mtracker.last_bbox.tolist() if self.mtracker.last_bbox is not None else [0, 0, 0,
                                                                                                              0]
                    updated_means = self.mtracker.last_updated_means
                    com = self.mtracker.track_history[-1][1] if len(self.mtracker.track_history) else 0

                frame = draw_tracker_debug(frame, detections, updated_means, self.mtracker, frame.shape[:2])

                out_dict = {
                    "updated_means": updated_means,
                    "last_pose": last_pose,
                    "last_bbox": last_bbox,
                    "com": com
                }
                await self.track_queue.put((frame_id, timestamp, out_dict, frame))
        except asyncio.CancelledError:
            self.logger.debug("tracking_loop canceled.")
        except Exception as e:
            self.logger.error(f"tracking_loop crashed: {e}", exc_info=True)

        self.logger.info("tracking_loop finished.")

    async def pose_loop(self):
        try:
            while True:
                frame_id, timestamp, track_data, frame = await self.track_queue.get()
                self.track_queue.task_done()

                if frame_id is None:
                    await self.draw_queue.put(None)
                    break  # done, no sentinel needed further

                if not track_data:
                    if self.draw_video:
                        frame = display_debug_info(frame, self.pose_model)
                        await self.draw_queue.put(frame)
                    continue

                last_pose = track_data["last_pose"]
                last_bbox = track_data["last_bbox"]
                com = track_data["com"]
                # updated_means = track_data["updated_means"]

                # rep_count, cur_tag = (self.pose_model.rep_count, self.pose_model.current_tag)
                # if last_pose is not None and last_pose.size > 0:
                rep_before = self.pose_model.rep_count

                frame = display_debug_info(frame, self.pose_model)
                # forward to draw queue if we want to create a video
                if self.draw_video:
                    # we'll pass (frame_id, updated_means, rep_count)
                    await self.draw_queue.put(frame)

                if self.show_window:
                    cv2.imshow("AsyncPipeline Output", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                rep_count, cur_tag = self.pose_model.process_frame(last_pose, com, frame_id, timestamp, last_bbox)

                # latency calculation
                processing_end_time = time.perf_counter()
                latency = processing_end_time - timestamp
                self.latencies.append(latency)

                if rep_count > rep_before:
                    self.logger.info(
                        f'Reps={rep_count}, paces={self.pose_model.rep_paces[rep_count]}, paces_with_time={self.pose_model.rep_paces_time[rep_count]}')
                    if self.socket_server:
                        message = {rep: {
                            'downDuration': info.get('Going Down', 0),
                            'upDuration': info.get('Going Up', 0),
                            'upVelocity': self.pose_model.rep_velocities.get(rep, {}).get('Velocity Up', 0),
                            'downVelocity': self.pose_model.rep_velocities.get(rep, {}).get('Velocity Down', 0)
                        } for rep, info in self.pose_model.rep_paces_time.items()}
                        self.logger.info(f'sending message on socket {message}.')
                        await self.socket_server.send_message("test_data", message)


        except asyncio.CancelledError:
            self.logger.debug("pose_loop canceled.")
        except Exception as e:
            self.logger.error(f"pose_loop crashed: {e}", exc_info=True)

        self.logger.info("pose_loop finished.")

    async def draw_loop(self):
        """
        Reads (frame_id, updated_means, rep_count) from draw_queue, draws on the frame,
        then optionally writes to out_writer or displays in a window.
        We must store frames from detection or reid stage in a dictionary so we can retrieve them by frame_id.
        """
        # Let's define an internal dictionary: self.frames_dict = {}
        # We'll fill it in detection_loop or reid_loop. We'll do it in detection_loop for simplicity.
        # We'll also handle rotating if needed.

        try:
            while True:
                frame = await self.draw_queue.get()
                self.draw_queue.task_done()
                if frame is None:
                    # done
                    break

                # Now either write or show
                if self.out_writer is not None:
                    self.out_writer.write(frame)


        except asyncio.CancelledError:
            self.logger.debug("draw_loop canceled.")
        except Exception as e:
            self.logger.error(f"draw_loop crashed: {e}", exc_info=True)

        self.logger.info("draw_loop finished.")
        if self.out_writer is not None:
            self.out_writer.release()
            self.out_writer = None
            draw_pose_debug_plots(self.pose_model, self.vid_filename)
        if self.show_window:
            cv2.destroyAllWindows()

    async def start_pipeline(self, exercise_name="squat", member_id='', user_height=0):
        """Create tasks to run pipeline.  Resets and flushes queues, then starts tasks in background."""
        self.logger.info(f'running for member={member_id}')
        # Initialize queues if not already done (must be done within event loop)
        if self.frame_queue is None:
            self._initialize_queues()

        # Clear any existing queue items
        await self.clear_queues()
        if self.pipeline_running:
            self.logger.info("Pipeline is already running.")
            return

        if 'squat' in exercise_name.lower():
            model_type = 'squat'
        elif 'deadlift' in exercise_name.lower() or 'rdl' in exercise_name.lower():
            model_type = 'deadlift'
        elif 'clean' in exercise_name.lower():
            model_type = 'clean'
        else:
            model_type = 'shoulder'

        self.pose_model = PoseAnalysisModel(model_type=model_type,
                                            exercise=exercise_name,
                                            user_height=user_height,
                                            debug=self.debug,
                                            logger=self.logger)
        self.vh.reset()

        self.pipeline_running = True
        self.stopped = False

        # set up out_writer if user wants to record
        if self.draw_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            width = int(self.vh.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.vh.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.vh.rotation in [90, 270]:
                width, height = height, width
            fps = self.vh.required_fps

            ts = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
            file_name = os.path.join(self.out_video_path, f"pipe_async_{ts}.mp4")
            self.vid_filename = file_name
            os.makedirs(self.out_video_path, exist_ok=True)
            self.out_writer = cv2.VideoWriter(file_name, fourcc, fps, (width, height))
            self.logger.info(f"Recording output to {self.out_video_path}")

        self.logger.info(f"Starting pipeline with exercise_name={exercise_name}")
        self.pipeline_tasks = [
            asyncio.create_task(self.capture_frames(), name="capture_frames"),
            asyncio.create_task(self.detection_loop(), name="detection_loop"),
            asyncio.create_task(self.reid_loop(), name="reid_loop"),
            asyncio.create_task(self.tracking_loop(), name="tracking_loop"),
            asyncio.create_task(self.pose_loop(), name="pose_loop"),
        ]

        # only create draw_loop if self.draw_video
        if self.draw_video:
            self.pipeline_tasks.append(
                asyncio.create_task(self.draw_loop(), name="draw_loop")
            )

        if self.show_window:
            cv2.namedWindow("AsyncPipeline Output", cv2.WINDOW_NORMAL)

    async def stop_pipeline(self):
        """
        Cancels tasks, flushes queues, sets pipeline_running to False.
        """
        if not self.pipeline_running:
            self.logger.info("Pipeline not running; nothing to stop.")
            return
        self.logger.info("Stopping pipeline...")
        self.stopped = True

        # Optionally place sentinel items
        await self.frame_queue.put((None, None, None))
        await self.det_queue.put((None, None, None))
        await self.reid_queue.put((None, None))
        await self.track_queue.put((None, None))
        await self.draw_queue.put((None, None, None))  # for the draw_loop
        # no sentinel needed for pose? we do break on None

        # Cancel tasks
        for t in self.pipeline_tasks:
            if not t.done():
                t.cancel()

        done, pending = await asyncio.wait(self.pipeline_tasks, return_when=asyncio.ALL_COMPLETED)
        for t in done:
            if t.exception():
                self.logger.error(f"Task {t.get_name()} raised exception: {t.exception()}", exc_info=True)

        self.pipeline_tasks.clear()
        self.pipeline_running = False

        self.vh.release_writer()
        self.logger.info("Pipeline is fully stopped.")

        if self.out_writer:
            self.out_writer.release()

        self.mtracker.reset()

        # await self._calc_and_log_latency_metrics()

        self.logger.info("Clearing pipeline queues post-stop.")
        await self.clear_queues()
        Profiler.print(self.logger)

    def calc_and_log_latency_metrics(self):
        if self.latencies:
            latencies_np = np.array(self.latencies)
            min_latency = np.min(latencies_np)
            max_latency = np.max(latencies_np)
            p5_latency = np.percentile(latencies_np, 5)
            p95_latency = np.percentile(latencies_np, 95)
            mean_latency = np.mean(latencies_np)
            median_latency = np.median(latencies_np)

            self.logger.info("--- Frame Processing Latency Statistics ---")
            self.logger.info(f"Min: {min_latency:.4f}s")
            self.logger.info(f"Max: {max_latency:.4f}s")
            self.logger.info(f"5th Percentile: {p5_latency:.4f}s")
            self.logger.info(f"95th Percentile: {p95_latency:.4f}s")
            self.logger.info(f"Mean: {mean_latency:.4f}s")
            self.logger.info(f"Median: {median_latency:.4f}s")
            self.logger.info("-----------------------------------------")
            self.latencies.clear()

    def stop(self):
        """Stop signal if external code calls it. For consistency."""
        self.logger.info("stop() called, setting self.stopped=True")
        self.stopped = True

    async def run_forever(self):
        """(Optional) If you want a single method that starts pipeline and waits for completion."""
        await self.start_pipeline('push_press')
        # block until tasks finish
        await asyncio.gather(*self.pipeline_tasks)
        self.logger.info("All pipeline tasks done.")
