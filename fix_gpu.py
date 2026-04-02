import os
import onnxruntime as ort

# Explicitly add the DLL directory for the CUDA/cuDNN files
ort_capi_path = r"D:\motivision\SmartPoseEdge_Motivision\venv\Lib\site-packages\onnxruntime\capi"
if os.path.exists(ort_capi_path):
    os.add_dll_directory(ort_capi_path)

print("Checking for GPU support...")
try:
    # We use a dummy session or just check providers
    providers = ort.get_available_providers()
    print(f"Available providers: {providers}")
    if 'CUDAExecutionProvider' in providers:
        print("SUCCESS: CUDA Provider is available!")
    else:
        print("FAILED: CUDA Provider not found in available providers.")
except Exception as e:
    print(f"ERROR: {e}")
