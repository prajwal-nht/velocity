from typing import Optional

import numpy as np
import onnxruntime as ort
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
            return  torch.tensor(np.squeeze(self._session.run(None, inpt_dict), axis=1))