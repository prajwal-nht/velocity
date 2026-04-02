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

from typing import Optional
import numpy as np
import onnxruntime as ort

# Add ORT capi path
ort_capi_path = os.path.join(os.path.dirname(ort.__file__), "capi")
if os.path.isdir(ort_capi_path):
    try:
        os.add_dll_directory(ort_capi_path)
    except (AttributeError, OSError):
        pass

import torch


class ModelOnnx:
    def __init__(self, model_path: str, use_gpu: bool):
        providers = ["CUDAExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(model_path, providers=providers)
        self._input_names = [inpt.name for inpt in self._session.get_inputs()]
        self.use_movement_embedding = len(self._input_names) > 1


    def __call__(self, features: torch.Tensor, movements: Optional[torch.Tensor] = None):
        inpt_dict = {self._input_names[0]: features.numpy()}
        if movements is not None:
            inpt_dict[self._input_names[1]] = movements.numpy()
        res = self._session.run(None, inpt_dict)
        if isinstance(res, list):
            return torch.tensor(res[0])
        else:
            return  torch.tensor(res)