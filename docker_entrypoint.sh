#!/bin/bash

# Add the SmartPoseEdge directory to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/opt:/usr/lib/aarch64-linux-gnu/nvidia/

# Activate the Python virtual environment
. /opt/venv/bin/activate

# copy dynamic config files from host to docker
cp /opt/configs/video_config.yaml /opt/video_handler/video_config.yaml

cd /opt

echo "Starting up SmartPoseEdge ..."
# Run the Python inference script
python3 /opt/app.py
