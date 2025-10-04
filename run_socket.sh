#!/bin/bash

# Add the SmartPoseEdge directory to PYTHONPATH
export PYTHONPATH=$PYTHONPATH:/home/jetson/workspace/SmartPoseEdge

# Activate the Python virtual environment
source /home/jetson/workspace/SmartPoseEdge/venv/bin/activate

# Run the Python inference script
python3 /home/jetson/workspace/SmartPoseEdge/app.py
