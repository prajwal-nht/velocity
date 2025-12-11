import argparse
from pathlib import Path
from typing import Literal

import torch
import yaml

from exercise_state_prediction.models.model_factory import ModelFactory


class ModelConverter:
    def __init__(self, model_path: Path, target_format: Literal["onnx", "trt"], conf_path: Path):
        self._model_path = model_path
        self._model_conf = yaml.load(conf_path.open("r"), Loader=yaml.FullLoader)["model"]
        self._target_format = target_format

    def convert(self):
        if self._model_path.suffix == ".pth":
            model = ModelFactory.create_model(self._model_conf, device="cpu", movements=["front_squat", "squat"])
            model.load_state_dict(torch.load(self._model_path, map_location=torch.device("cpu")))
            # model = torch.load(self._model_path, map_location=torch.device('cpu'))
            model.eval()
        else:
            raise NotImplementedError("Model format unsupported")
        if self._target_format == "onnx":
            model_target_path = self._model_path.with_suffix(".onnx")
            dummy_x = torch.randn(1, 16, 18, 3, dtype=torch.float32)
            if getattr(model, "use_movement_embedding", False):
                dummy_movements = torch.randint(low=0, high=1, size=(1,), dtype=torch.long)
                inputs = (dummy_x, dummy_movements)
                input_names = ["x", "movements"]
            else:
                inputs = dummy_x
                input_names = ["x"]
            torch.onnx.export(model, inputs, model_target_path.as_posix(),
                              input_names=input_names, output_names=["output"], opset_version=17)
        else:
            raise NotImplementedError("Target format unsupported")

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_path", type=Path, required=True)
    parser.add_argument("-f", "--target_format", type=str, required=True)
    parser.add_argument("-c", "--conf_path", type=Path, required=True)
    return parser.parse_args()

def main():
    args = _parse_args()
    converter = ModelConverter(args.model_path, args.target_format, args.conf_path)
    converter.convert()

if __name__ == "__main__":
    main()
