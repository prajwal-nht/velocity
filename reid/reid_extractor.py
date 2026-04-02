import os
import sys
import yaml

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

import cv2

import numpy as np
import logging
from typing import Dict, Any, List, Union, Optional
from utils.logging_utils import get_logger
from utils.profiler import Profiler

# TensorRT and PyCUDA are only available on Jetson devices
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # Ensures CUDA driver is initialized
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    trt = None
    cuda = None


class ReID:
    def __init__(self,
                 config_path: str = "reid/reid_config.yaml",
                 debug: bool = False,
                 logger: Optional = None):
        """
        Loads the ReID model (ONNX or TensorRT) and sets up preprocessing from YAML config.
        """
        self.logger = logger or get_logger('ReID', log_dir="logs", level=logging.DEBUG if debug else logging.INFO)

        with Profiler("ReIDLoadConfig"):
            if not os.path.isfile(config_path):
                self.logger.error(f"ReID config not found: {config_path}")
                raise FileNotFoundError(f"ReID config not found: {config_path}")

            self.logger.info(f"Loading ReID config from: {config_path}")
            with open(config_path, "r") as f:
                self.cfg = yaml.safe_load(f)

        # Extract config fields
        self.model_path = self.cfg.get("model_path", "checkpoints/osnet_x0_5.onnx")
        self.resize_shape = tuple(self.cfg.get("resize_shape", [128, 256]))
        self.keep_aspect_ratio = self.cfg.get("keep_aspect_ratio", False)
        self.mean = np.array(self.cfg.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        self.std = np.array(self.cfg.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
        self.use_gpu = self.cfg.get("use_gpu", True)

        # **New**: TensorRT flags/paths
        self.use_tensorrt = self.cfg.get("use_tensorrt", False) and TENSORRT_AVAILABLE
        self.tensorrt_model_path = self.cfg.get("tensorrt_model_path", "checkpoints/osnet_x0_5.trt")

        if self.use_tensorrt:
            # Initialize TensorRT
            self.logger.info("Using TensorRT for ReID.")
            self.trt_logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.trt_logger)

            # If you want to build on the fly if not existing, you can check:
            if not os.path.isfile(self.tensorrt_model_path):
                self.logger.info(f"No TRT engine at {self.tensorrt_model_path}, building it now...")
                # If you want an automatic builder, implement build_trt_engine:
                self.build_trt_engine(self.model_path, self.tensorrt_model_path)

            # Load the engine and create context
            self.engine = self.load_trt_engine(self.tensorrt_model_path)
            self.context = self.engine.create_execution_context()

            # For dynamic shapes, you must set the binding shape before allocating buffers.
            # If your model is fully static (e.g. [1,3,256,128]), you can do direct allocation.
            # Otherwise, you might allocate per-inference call.
            # For simplicity, let's assume a fixed batch dimension for now:
            self.allocate_buffers()
        else:
            # Use ONNXRuntime
            providers = ["CUDAExecutionProvider"] if self.use_gpu else ["CPUExecutionProvider"]
            with Profiler("ReIDLoadModel"):
                if not os.path.isfile(self.model_path):
                    msg = f"ReID ONNX model file does not exist: {self.model_path}"
                    self.logger.error(msg)
                    raise FileNotFoundError(msg)

                self.logger.info(f"Loading ReID ONNX model: {self.model_path}")
                self.model = ort.InferenceSession(self.model_path, providers=providers)
                self.input_name = self.model.get_inputs()[0].name

        # Optional: do some dummy warmup calls
        dummy_input = np.zeros((128, 256, 3), dtype=np.uint8)
        for _ in range(5):
            _ = self.infer([dummy_input])

        self.logger.info("ReID initialization complete.")

    # -------------------------------------------------------------------
    # TensorRT utility methods
    # -------------------------------------------------------------------

    def load_trt_engine(self, engine_path: str):
        """Load a serialized TensorRT engine from disk."""
        self.logger.info(f"Loading TensorRT engine from: {engine_path}")
        with open(engine_path, "rb") as f:
            engine_data = f.read()
        return self.runtime.deserialize_cuda_engine(engine_data)

    def build_trt_engine(self, onnx_file: str, trt_file: str):
        """
        Build a TRT engine using trtexec (system call) or the Python API.
        Here we illustrate a system call for simplicity.
        Adjust the input name/shape to match your ONNX model.
        """
        # IMPORTANT: Your model might have an input named "input" or something else.
        #            Adjust --shapes accordingly to match your model's input name.
        input_name = "input"
        dynamic_shape = "1x3x256x128"  # Or whatever shape you typically use
        command = f"trtexec --onnx={onnx_file} --saveEngine={trt_file} --fp16 --shapes={input_name}:{dynamic_shape}"
        self.logger.info(f"Building TRT with: {command}")
        ret = os.system(command)
        if ret != 0:
            self.logger.error("TRT build failed!")
            raise RuntimeError("Failed building TRT engine.")

    def allocate_buffers(self):
        """
        Allocate host/device buffers for input and output based on the engine bindings.
        For dynamic shapes, you can re-allocate each inference call if needed.
        """
        self.inputs = []
        self.outputs = []
        self.bindings = []

        for binding in self.engine:
            binding_idx = self.engine.get_binding_index(binding)
            shape = self.engine.get_binding_shape(binding_idx)
            size = abs(trt.volume(shape))  # volume can be negative if dynamic
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))

            # We will just do a "worst-case" allocation if shape is dynamic (e.g. batch size up to some max).
            # For a simpler approach, assume shape is constant [1, 3, 256, 128] or batch=N.
            # If truly dynamic, you'll want to handle that in `infer_trt` each time.

            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)

            self.bindings.append(int(device_mem))
            if self.engine.binding_is_input(binding_idx):
                self.inputs.append({"index": binding_idx, "host": host_mem, "device": device_mem})
            else:
                self.outputs.append({"index": binding_idx, "host": host_mem, "device": device_mem})

        self.logger.info("TRT buffers allocated.")

    def infer_trt(self, batch_input: np.ndarray) -> np.ndarray:
        """
        Perform inference using the TensorRT engine.
        :param batch_input: A float32 numpy array of shape (N, C, H, W).
        :return: The ReID features as a numpy array (N, feat_dim).
        """
        # Ensure the shape is set in case the engine is dynamic
        self.context.set_binding_shape(
            self.inputs[0]["index"], tuple(batch_input.shape)
        )

        # Number of total elements in the input
        np.copyto(self.inputs[0]["host"], batch_input.ravel())

        # Transfer input to the GPU
        cuda.memcpy_htod(self.inputs[0]["device"], self.inputs[0]["host"])

        # Execute
        self.context.execute_v2(bindings=self.bindings)

        # Transfer predictions back
        output = self.outputs[0]  # Assuming only one output
        cuda.memcpy_dtoh(output["host"], output["device"])

        # The engine's output shape might be (N, feature_dim), but let's query it properly:
        out_shape = self.context.get_binding_shape(output["index"])
        # If any dimension is -1 (dynamic), replace with the actual dimension from batch_input
        out_shape = tuple(dim if dim != -1 else batch_input.shape[0] for dim in out_shape)

        # Reshape output to the correct shape and return
        reid_output = np.array(output["host"]).reshape(out_shape)
        return reid_output

    # -------------------------------------------------------------------
    # Preprocessing
    # -------------------------------------------------------------------
    def _resize_with_aspect_ratio(self, image: np.ndarray) -> np.ndarray:
        """
        Resize while keeping aspect ratio, then pad to self.resize_shape.
        """
        h, w = image.shape[:2]
        target_h, target_w = self.resize_shape

        # Decide which dimension to fit
        if h / w > target_h / target_w:
            # match height
            new_h = target_h
            new_w = int((w * target_h) / h)
        else:
            # match width
            new_w = target_w
            new_h = int((h * target_w) / w)

        resized_image = cv2.resize(image, (new_w, new_h))
        pad_h = target_h - new_h
        pad_w = target_w - new_w

        # pad the bottom & right sides if needed
        padded = cv2.copyMakeBorder(
            resized_image, 0, pad_h, 0, pad_w,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0)  # black padding
        )
        return padded

    def _preprocess_single(self, crop: np.ndarray) -> np.ndarray:
        """
        Preprocess a single cropped image.
        - resize (with or without aspect ratio)
        - scale [0,1]
        - subtract mean / std
        - transpose to (C, H, W)
        """
        if self.keep_aspect_ratio:
            crop = self._resize_with_aspect_ratio(crop)
        else:
            crop = cv2.resize(crop, self.resize_shape)

        # Convert to float [0,1]
        crop = crop.astype(np.float32) / 255.0
        # Normalize
        crop -= self.mean
        crop /= self.std

        # (H, W, C) -> (C, H, W)
        crop = crop.transpose(2, 0, 1)
        return crop

    def preprocess(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Preprocess a list of cropped images -> (N, C, H, W).
        """
        with Profiler("ReIDPreprocess"):
            if not (isinstance(crops, list) or (isinstance(crops, np.ndarray) and len(crops.shape) == 4)):
                raise ValueError("ReID preprocess expects a list of crops or a 4D np.ndarray.")

            processed_list = [self._preprocess_single(crop) for crop in crops]
            processed_batch = np.stack(processed_list, axis=0).astype(np.float32)
        return processed_batch

    # -------------------------------------------------------------------
    # Inference (ONNX or TRT)
    # -------------------------------------------------------------------
    def infer(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Perform inference on the processed crops to obtain feature vectors (N, feat_dim).
        """
        with Profiler("ReIDInfer"):
            # Preprocess
            batch_input = self.preprocess(crops)

            if self.use_tensorrt:
                # TensorRT inference
                reid_output = self.infer_trt(batch_input)
            else:
                # ONNX runtime inference
                reid_output = self.model.run(None, {self.input_name: batch_input})[0]

            return reid_output

    # -------------------------------------------------------------------
    # Feature extraction
    # -------------------------------------------------------------------
    def extract_features(self, frame: np.ndarray, bboxes: Union[List[List[int]], np.ndarray]) -> np.ndarray:
        """
        Extract feature vectors for a list of bounding boxes from a frame.

        :param frame: The original frame from which to extract features.
        :param bboxes: Each bounding box is [x1, y1, x2, y2] or [x, y, w, h] (depending on your usage).
        :return: (N, feat_dim) array of feature vectors for each bounding box.
        """
        with Profiler("ReIDExtractFeatures"):
            if len(bboxes) == 0:
                self.logger.info("No bounding boxes, returning empty features.")
                return np.empty((0, 512), dtype=np.float32)

            # Convert [x1, y1, x2, y2] into crops
            features = []
            # crops = []
            for bbox in bboxes:
                x1, y1, x2, y2 = map(int, bbox)
                crop = frame[y1:y2, x1:x2]
                features.append(self.infer([crop]))
                # crops.append(crop)

            # features = self.infer(crops)

            # L2 normalize each feature
            norms = np.linalg.norm(features, axis=1, keepdims=True)
            features = features / (norms + 1e-8)
            features = features.reshape(-1, 512)

        return features
