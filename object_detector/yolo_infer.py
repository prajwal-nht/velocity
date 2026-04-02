import os
import sys

# MUST happen before onnxruntime or cv2 imports to fix DLL issues on Windows (Python 3.8+)
DLL_PATHS = [
    r"C:\Program Files\NVIDIA\CUDNN\v9.20\bin\12.9\x64",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin",
    r"D:\CUDA\v12.6\bin",
]

for path in DLL_PATHS:
    if os.path.isdir(path):
        try:
            os.add_dll_directory(path)
            # Also add to PATH as fallback for some internal loads
            os.environ['PATH'] = path + os.pathsep + os.environ['PATH']
        except (AttributeError, OSError):
            pass

import onnxruntime as ort

# Add ORT capi path
ort_capi_path = os.path.join(os.path.dirname(ort.__file__), "capi")
if os.path.isdir(ort_capi_path):
    try:
        os.add_dll_directory(ort_capi_path)
    except (AttributeError, OSError):
        pass

import numpy as np
import torch
import cv2
import yaml
import os
import random
import logging
from typing import Tuple, List, Dict, Any, Union, Optional
from utils.profiler import Profiler
from utils.logging_utils import get_logger

# TensorRT and PyCUDA are only available on Jetson devices
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # Initializes CUDA driver
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    trt = None
    cuda = None


class YoloInfer:
    def __init__(self, config_path: str = "object_detector/detector_config.yaml", debug: bool = False,
                 logger=None):
        """
        Initialize the YoloInfer class with a YAML configuration file.
        """
        # set logger
        self.debug = debug
        self.logger = logger or get_logger('YoloInfer', level=logging.DEBUG if debug else logging.INFO)

        # Load YAML config
        with Profiler("DetectorLoadConfig"):
            with open(config_path, "r") as f:
                self.cfg = yaml.safe_load(f)
        self.logger.info(f"Loaded detector config from {config_path}")

        # Extract config fields
        self.max_nms_iou_threshold = self.cfg.get("max_nms_iou_threshold", 0.5)
        self.min_confidence_threshold = self.cfg.get("min_confidence_threshold", 0.5)
        self.min_size = tuple(self.cfg.get("min_size", (50, 50)))
        self.keep_aspect_ratio = self.cfg.get("keep_aspect_ratio", False)
        self.use_gpu = self.cfg.get("use_gpu", True)
        self.input_size = tuple(self.cfg.get("input_size", (640, 640)))  # (H, W)
        self.to_rgb = self.cfg.get("to_rgb", True)
        self.use_tensorrt = self.cfg.get("use_tensorrt", False) and TENSORRT_AVAILABLE
        # self.device = 'cuda' if self.use_gpu and torch.cuda.is_available() else 'cpu'

        # ONNX / TensorRT model paths
        if self.use_tensorrt:
            self.model_path = self.cfg.get("tensorrt_model_path", "checkpoints/yolov8s-pose.trt")
            self.logger.info(f"Using TensorRT engine: {self.model_path}")
            self.trt_logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.trt_logger)
            self.engine = self.load_trt_engine(self.model_path)
            self.context = self.engine.create_execution_context()

            # Allocate buffers for input/output
            self.allocate_buffers()

            if not os.path.isfile(self.model_path):
                self.logger.info(f"No TRT engine at {self.model_path}, building it now...")
                self.build_trt_engine(self.cfg["onnx_model_path"], self.model_path)

        else:
            self.model_path = self.cfg.get("onnx_model_path", "checkpoints/yolov8s-pose.onnx")
            providers = ["CUDAExecutionProvider"] if self.cfg.get("use_gpu", True) else ["CPUExecutionProvider"]
            self.logger.info(f"Loading ONNX model: {self.model_path}")
            self.model = ort.InferenceSession(self.model_path, providers=providers)

            self.input_name = self.model.get_inputs()[0].name
            self.logger.info("Detector successfully initialized.")

        # Load the model
        # with Profiler("DetectorLoadModel"):
        #     if not os.path.isfile(self.model_path):
        #         msg = f"Model file does not exist: {self.model_path}"
        #         self.logger.error(msg)
        #         raise FileNotFoundError(msg)

        #     self.logger.info(f"Loading model: {self.model_path}")
        #     self.model = ort.InferenceSession(self.model_path, providers=providers)
        # dummy_input = np.zeros((640, 640, 3))
        # for _ in range(5):
        #     _ = self(dummy_input)
        self.logger.info("Detector successfully initialized.")

    def load_trt_engine(self, engine_path: str):
        """Load a serialized TensorRT engine."""
        self.logger.info(f"Loading TensorRT engine from {engine_path}")
        with open(engine_path, "rb") as f:
            return self.runtime.deserialize_cuda_engine(f.read())

    def allocate_buffers(self):
        """Allocate input/output buffers for TensorRT."""
        self.inputs = []
        self.outputs = []
        self.bindings = []

        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding))
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))

            # Workaround for deprecated `np.bool`
            if dtype == np.bool:
                dtype = np.bool_

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))
            if self.engine.binding_is_input(binding):
                self.inputs.append({"host": host_mem, "device": device_mem})
            else:
                self.outputs.append({"host": host_mem, "device": device_mem})

    def infer_trt(self, input_image: np.ndarray) -> np.ndarray:
        """Run inference with TensorRT."""
        # Copy input to device
        np.copyto(self.inputs[0]["host"], input_image.ravel())
        cuda.memcpy_htod(self.inputs[0]["device"], self.inputs[0]["host"])

        # Run inference
        self.context.execute_v2(bindings=self.bindings)

        # Copy output back to host
        cuda.memcpy_dtoh(self.outputs[0]["host"], self.outputs[0]["device"])

        # Get output shape from the engine binding
        output_shape = self.engine.get_binding_shape(1)  # Assuming output is at binding index 1
        output_shape = tuple(dim if dim != -1 else 1 for dim in output_shape)  # Handle dynamic shapes

        # Reshape the output to the expected shape (e.g., [B, 85, No])
        return np.array(self.outputs[0]["host"]).reshape(output_shape)

    def build_trt_engine(self, onnx_file: str, trt_file: str):
        # Attempt system call or pythonic TensorRT to build engine
        # E.g.:
        command = f"trtexec --onnx={onnx_file} --saveEngine={trt_file} --fp16 --shapes=images:1x3x640x640"
        self.logger.info(f"Building TRT with: {command}")
        ret = os.system(command)
        if ret != 0:
            self.logger.error("TRT build failed!")
            raise RuntimeError("Failed building TRT engine.")

    def __call__(self, image: np.ndarray) -> List[Dict[str, np.ndarray]]:
        """
        Perform inference on the input image and apply postprocessing.
        :param image: The input image as a numpy array in BGR or RGB format.
        :return: A list of dictionaries with detection results (bbox, keypoints, confidence, etc.).
        """
        with Profiler("DetectorCall"):
            if image is None:
                raise ValueError("Invalid input image in YOLO!")

            if len(image.shape) == 3:
                image = image[None, ...]
            original_shape = image.shape[1:3]  # (H, W)

            with Profiler("DetectorPreprocess"):
                input_image = self.preprocess(image)

            if self.use_tensorrt:
                with Profiler("DetectorInfer"):
                    yolo_output_data = self.infer_trt(input_image)
            else:
                with Profiler("DetectorInfer"):
                    yolo_output_data = self.model.run(None, {self.input_name: input_image})[0]

            with Profiler("DetectorPostprocess"):
                results = self.postprocess(yolo_output_data, original_shape)

        return results

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess the input image for YOLO inference:
        - Optionally letterbox or direct resize
        - Convert BGR->RGB if needed
        - Scale [0,255] -> [0,1]
        - Convert shape to (B, C, H, W)
        """

        if self.keep_aspect_ratio:
            image = self.letterbox(image, self.input_size)
        else:
            image = np.array([cv2.resize(im, self.input_size) for im in image])

        if self.to_rgb:
            image = image[..., ::-1]  # BGR -> RGB

        # Add batch dimension if needed
        if len(image.shape) == 3:  # (H, W, C)
            image = image[None, :, :, :]

        # Scale to [0, 1]
        image = image.astype(np.float32, copy=False) / 255.0

        # Reorder to (B, C, H, W)
        image = image.transpose((0, 3, 1, 2))

        return image

    def letterbox(self, image: np.ndarray, new_shape: Tuple[int, int],
                  color: Tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """
        Resize image to keep aspect ratio by padding (letterbox).
        """
        shape = image.shape[:2]  # (H, W)
        ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))  # (width, height)
        dw = new_shape[1] - new_unpad[0]
        dh = new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2

        # Resize
        resized_image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

        # Pad
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded_image = cv2.copyMakeBorder(
            resized_image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
        )

        return padded_image

    def infer(self, input_image: np.ndarray) -> torch.Tensor:
        """
        Perform ONNX runtime inference on the preprocessed image.
        :param input_image: shape (B, C, H, W) in numpy float32.
        :return: A torch.Tensor with shape (B, ...).
        """
        # Run the model
        outputs = self.model.run(None, {self.input_name: input_image})[0]
        return torch.tensor(outputs)  # convert to torch tensor for easier postprocess

    def postprocess(self, yolo_output_data: torch.Tensor,
                    original_shape: Tuple[int, int]) -> List[Dict[str, np.ndarray]]:
        """
        - Apply custom NMS
        - Rescale bboxes and keypoints back to original size
        - Return a list of detection dicts
        """
        # Ensure yolo_output_data is a PyTorch tensor
        if isinstance(yolo_output_data, np.ndarray):
            yolo_output_data = torch.tensor(yolo_output_data, dtype=torch.float32)

        # YOLOv8 format: (B, No, 85) or something similar
        yolo_output_data = yolo_output_data.permute(0, 2, 1)  # (B, 85, No) -> (B, No, 85)

        predictions = self.non_max_suppression(
            yolo_output_data,
            conf_thres=self.min_confidence_threshold,
            iou_thres=self.max_nms_iou_threshold
        )

        results = []
        for pred in predictions:
            if pred.shape[0] == 0:
                # No detections
                result = {
                    "bbox": np.empty((0, 4)),
                    "normalize_bbox": np.empty((0, 4)),
                    "objectness": np.empty((0,)),
                    "keypoints": np.empty((0, 17, 3)),
                    "features": None
                }
            else:
                boxes = pred[:, :4]  # x,y,w,h (center-based or top-left-based)
                boxes = self.xywh2xyxy(boxes)
                boxes = self.scale_boxes(self.input_size, boxes, original_shape).round()

                keypoints = pred[:, 5:].view(len(pred), -1, 3)
                keypoints = self.scale_coords(self.input_size, keypoints, original_shape)

                # Filter out boxes too small
                w = boxes[:, 2] - boxes[:, 0]
                h = boxes[:, 3] - boxes[:, 1]
                size_filter = (w > self.min_size[0]) & (h > self.min_size[1])

                filtered_boxes = boxes[size_filter]
                filtered_keypoints = keypoints[size_filter]
                filtered_conf = pred[:, 4][size_filter]

                # Normalize for later usage
                height, width = original_shape
                norm_boxes = filtered_boxes.clone()
                norm_boxes[:, [0, 2]] /= width
                norm_boxes[:, [1, 3]] /= height

                result = {
                    "bbox": filtered_boxes.cpu().numpy(),
                    "normalize_bbox": norm_boxes.cpu().numpy(),
                    "objectness": filtered_conf.cpu().numpy(),
                    "keypoints": filtered_keypoints.cpu().numpy(),
                    "features": None
                }

            results.append(result)

        return results

    # --------------------------------------
    # NMS & scaling functions
    # --------------------------------------

    def non_max_suppression(self, prediction: torch.Tensor,
                            conf_thres: float = 0.25,
                            iou_thres: float = 0.45,
                            max_det: int = 300) -> List[torch.Tensor]:
        """
        Like your custom NMS. Returns a list of Tensors (one per batch).
        """
        output = []
        for img_pred in prediction:
            # Filter by conf
            conf_mask = img_pred[:, 4] > conf_thres
            img_pred = img_pred[conf_mask]

            if img_pred.size(0) == 0:
                output.append(torch.zeros((0, 6)))
                continue

            boxes = img_pred[:, :4]
            boxes = self.xywh2xyxy(boxes)
            scores = img_pred[:, 4]

            keep = self.nms(boxes, scores, iou_thres)
            if len(keep) > max_det:
                keep = keep[:max_det]

            out = img_pred[keep]  # shape: Nx(4+1+ 80?) or Nx(4+1+ (keypoints?), etc
            output.append(out)

        return output

    def nms(self, boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        """
        A custom NMS. Same approach you had.
        """
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.long)

        x1, y1, x2, y2 = boxes.unbind(1)
        areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        _, order = scores.sort(0, descending=True)

        keep = []
        while order.numel() > 0:
            if order.numel() == 1:
                i = order.item()
                keep.append(i)
                break
            else:
                i = order[0].item()
                keep.append(i)

            xx1 = torch.max(x1[i], x1[order[1:]])
            yy1 = torch.max(y1[i], y1[order[1:]])
            xx2 = torch.min(x2[i], x2[order[1:]])
            yy2 = torch.min(y2[i], y2[order[1:]])

            w = (xx2 - xx1).clamp(min=0)
            h = (yy2 - yy1).clamp(min=0)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            remaining = (iou <= iou_threshold).nonzero(as_tuple=False).squeeze()
            if remaining.numel() == 0:
                break
            order = order[remaining + 1]

        return torch.tensor(keep, dtype=torch.long)

    @staticmethod
    def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
        """
        Convert [x, y, w, h] to [x1, y1, x2, y2].
        """
        y = torch.empty_like(x)
        xy = x[:, :2]  # center x,y
        wh = x[:, 2:] / 2
        y[:, :2] = xy - wh
        y[:, 2:] = xy + wh
        return y

    def scale_boxes(self, img_shape: Tuple[int, int],
                    boxes: torch.Tensor,
                    original_shape: Tuple[int, int]) -> torch.Tensor:
        """
        Rescale from input_size back to original shape.
        """
        # simple ratio approach
        gain_w = original_shape[1] / img_shape[1]
        gain_h = original_shape[0] / img_shape[0]
        boxes[:, [0, 2]] *= gain_w
        boxes[:, [1, 3]] *= gain_h

        boxes = self.clip_boxes(boxes, original_shape)
        return boxes

    @staticmethod
    def clip_boxes(boxes: torch.Tensor, shape: Tuple[int, int]) -> torch.Tensor:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, shape[0])
        return boxes

    def scale_coords(self, img_shape: Tuple[int, int],
                     coords: torch.Tensor,
                     original_shape: Tuple[int, int]) -> torch.Tensor:
        """
        Scale keypoints from input_size back to original shape.
        coords shape: (N, num_keypoints, 3)
        """
        gain_w = original_shape[1] / img_shape[1]
        gain_h = original_shape[0] / img_shape[0]

        coords[..., 0] *= gain_w
        coords[..., 1] *= gain_h

        coords[..., 0] = coords[..., 0].clamp(0, original_shape[1])
        coords[..., 1] = coords[..., 1].clamp(0, original_shape[0])
        return coords

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: Dict[str, np.ndarray], min_pose_score: float = 0.5,
                        use_color: Optional[List[int]] = None) -> np.ndarray:
        """
        Draw bounding boxes, skeletons, and labels on the frame.

        :param frame: The input image frame as a numpy array.
        :param detections: A dict of detection results from the YOLO model.
        :param min_pose_score: A minimum score for each pose landmark before drawing it.
        :param use_color: color to use, if not given we will pick randomly.
        :return: The image frame with drawn detections.
        """
        for bbox, keypoints, objectness in zip(detections['bbox'], detections['keypoints'], detections['objectness']):

            # Generate a random color for this detection
            color = [random.randint(0, 255) for _ in range(3)] if use_color is None else use_color

            # Draw the bounding box
            x, y, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(frame, (x, y), (x2, y2), color, 2)

            # Draw the keypoints
            for kps in keypoints:
                kp_x, kp_y, kp_score = int(kps[0]), int(kps[1]), float(kps[2])
                if kp_x > 0 and kp_y > 0 and kp_score > min_pose_score:
                    cv2.circle(frame, (kp_x, kp_y), 5, color, -1)

            # Write the objectness above the bounding box
            label = f'Conf: {objectness:.2f}'
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return frame


if __name__ == "__main__":
    # Example configuration dictionary
    import time
    import json

    with open('infers/cfg.json', 'r') as f:
        cfg = json.load(f)
    cfg = cfg["detector_cfg"]
    yolo_object = YoloInfer(cfg)  # Initialize with config dictionary

    cap = cv2.VideoCapture('example_data/shoulder_example.mp4')
    count = 0
    dt = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        count += 1
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        t0 = time.time()
        detections = yolo_object(frame)
        dt.append(time.time() - t0)

        # Draw the detections on the frame
        frame_with_detections = YoloInfer.draw_detections(frame, detections[0])

        cv2.imshow('Detections', frame_with_detections)
        k = cv2.waitKey(30)
        if k == ord('q'):
            break

    cv2.destroyAllWindows()
    print(f'Average FPS = {count / sum(dt)}')
