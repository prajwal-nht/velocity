#!/bin/bash
# Sets up LD_LIBRARY_PATH for ONNX Runtime GPU support.
#
# Usage:
#   source setup_env.sh              # current session only
#   source setup_env.sh --permanent  # also writes to venv/bin/activate

SCRIPT_DIR="$(pwd)"

# Find venv
if [ -d "$SCRIPT_DIR/venv" ]; then
    VENV_DIR="$SCRIPT_DIR/venv"
elif [ -d "$SCRIPT_DIR/.venv" ]; then
    VENV_DIR="$SCRIPT_DIR/.venv"
else
    echo "[setup_env] ERROR: No venv found in $SCRIPT_DIR"
    echo "[setup_env] Make sure you run this from your project root directory."
    return 1
fi

# Install all required nvidia packages one by one to avoid one failure blocking others
echo "[setup_env] Installing nvidia packages..."
PACKAGES=(
    nvidia-cublas-cu12
    nvidia-cudnn-cu12
    nvidia-curand-cu12
    nvidia-cufft-cu12
    nvidia-cuda-runtime-cu12
    nvidia-cuda-nvrtc-cu12
    nvidia-cusparse-cu12
    nvidia-cusolver-cu12
    nvidia-nvjitlink-cu12
)
for pkg in "${PACKAGES[@]}"; do
    pip install "$pkg" --quiet 2>/dev/null || echo "[setup_env] Skipping $pkg (not available)"
done

# Find all nvidia lib dirs
NVIDIA_LIB_PATH=$(find "$VENV_DIR" -path "*/nvidia/*/lib" -type d 2>/dev/null | tr '\n' ':')

if [ -z "$NVIDIA_LIB_PATH" ]; then
    echo "[setup_env] ERROR: Could not find nvidia libs even after install."
    return 1
fi

export LD_LIBRARY_PATH="$NVIDIA_LIB_PATH$LD_LIBRARY_PATH"
echo "[setup_env] LD_LIBRARY_PATH updated."

# Verify
python -c "
import onnxruntime as ort
providers = ort.get_available_providers()
if 'CUDAExecutionProvider' in providers:
    print('[setup_env] GPU ready:', providers)
else:
    print('[setup_env] WARNING: CUDAExecutionProvider not available:', providers)
"

# --permanent: write to venv/bin/activate
if [ "$1" == "--permanent" ]; then
    ACTIVATE="$VENV_DIR/bin/activate"
    MARKER="# nvidia_lib_path_setup"
    # Remove old entry if exists
    if grep -q "$MARKER" "$ACTIVATE" 2>/dev/null; then
        grep -v "$MARKER\|nvidia_lib_path_setup\|LD_LIBRARY_PATH.*nvidia" "$ACTIVATE" > "$ACTIVATE.tmp" && mv "$ACTIVATE.tmp" "$ACTIVATE"
    fi
    echo "" >> "$ACTIVATE"
    echo "$MARKER" >> "$ACTIVATE"
    echo "export LD_LIBRARY_PATH=\"${NVIDIA_LIB_PATH}\$LD_LIBRARY_PATH\"" >> "$ACTIVATE"
    echo "[setup_env] Permanently added to $ACTIVATE"
    echo "[setup_env] Reactivate with: deactivate && source venv/bin/activate"
fi