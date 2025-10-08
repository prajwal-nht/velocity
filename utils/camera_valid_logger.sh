#!/bin/bash
log_dir="$HOME/camera_logs"
mkdir -p "$log_dir"
timestamp=$(date +"%Y_%m_%d_%H_%M_%S")
log_file="$log_dir/camera_log_${timestamp}.log"

/bin/bash ~/workspace/SmartPoseEdge/utils/camera_valid.sh > "$log_file" 2>&1
