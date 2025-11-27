import numpy as np
import onnxruntime as ort
import torch


class ModelOnnx:
    def __init__(self, model_path: str, use_gpu: bool):
        providers = ["CUDAExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(model_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def __call__(self, features: torch.Tensor):
        return  torch.tensor(np.squeeze(self._session.run(None, {self._input_name: features.numpy()}), axis=1))