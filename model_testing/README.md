# Batch Frame-Level Validation

Runs frame-level accuracy validation across a folder of videos against ground-truth CSV files.

## Requirements

- Python 3.11
- NVIDIA GPU with CUDA 12 compatible driver (`nvidia-smi` should show CUDA Version >= 12.0)

## Setup

### 1. Create and activate virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
# With GPU:
pip install -r requirements_gpu.txt

# Without GPU (CPU only):
pip install -r requirements_cpu.txt
```

### 3. Set up GPU support
```bash
source setup_env.sh --permanent
```

This installs any missing nvidia libs and permanently writes the `LD_LIBRARY_PATH`
to your venv so you never need to run it again.

> If you don't have a GPU, set `use_gpu: false` in `models/exercises/<exercise>/cfg.yaml`
> and skip this step.


## Folder Layout

```
models/
    yolo/
        yolo11s-pose.onnx
    exercises/
        <exercise>/
            best_rep_model.onnx
            best_rep_model.onnx.data
            cfg.yaml
```

## Usage

```bash
# Run validation (saves predicted CSVs to predictions/ by default)
python batch_validation.py --path /path/to/videos --exercise squat

# Skip saving predicted CSVs
python batch_validation.py --path /path/to/videos --no-save

# Custom models folder
python batch_validation.py --path /path/to/videos --models /path/to/models

# Override individual model/config files directly
python batch_validation.py --path /path/to/videos \
    --yolo /path/to/yolo.onnx \
    --model /path/to/best_rep_model.onnx \
    --config /path/to/cfg.yaml
```