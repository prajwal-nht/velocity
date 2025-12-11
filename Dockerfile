ARG FROM_IMAGE=nvcr.io/nvidia/l4t-cuda:11.4.19-devel
FROM $FROM_IMAGE

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
WORKDIR /opt

RUN apt update && apt-get install -y software-properties-common && add-apt-repository ppa:deadsnakes/ppa -y && \
    apt update && apt-get install -q -y --no-install-recommends \
    --reinstall ca-certificates gstreamer1.0-plugins-ugly \
    gstreamer1.0-plugins-bad gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good gstreamer1.0-libav \
    gstreamer1.0-tools v4l-utils ffmpeg \
    python3.8 python3-pip python3.8-venv \
    python3.8-dev libopenblas-dev libopenmpi-dev \
    cuda-toolkit-11-4 wget python3-libnvinfer-dev

ENV PATH=/usr/local/cuda-11.4/bin:${PATH}

COPY requirements.txt .


RUN python3.8 -m venv $VIRTUAL_ENV && . $VIRTUAL_ENV/bin/activate && pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt && \ 
    wget https://nvidia.box.com/shared/static/iizg3ggrtdkqawkmebbfixo7sce6j365.whl -O onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl && \
    pip install onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl && rm onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl && \
    pip install https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl && \
    pip install pycuda==2024.1 numpy==1.23.5

RUN ln -s /usr/lib/python3.8/dist-packages/tensorrt $VIRTUAL_ENV/lib/python3.8/site-packages/tensorrt

COPY . .

RUN chmod +x docker_entrypoint.sh
ENTRYPOINT ["./docker_entrypoint.sh"]