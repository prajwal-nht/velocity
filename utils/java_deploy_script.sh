#!/bin/bash

JETSON_PASSWORD="1"

declare -A devices=(
  ["reck1"]="10.120.21.176"
  ["reck2"]="10.120.12.117"
  ["reck3"]="10.120.11.252"
  ["reck4"]="10.120.11.172"
  ["reck5"]="10.120.15.23"
  ["reck6"]="10.120.15.24"
  ["reck7"]="10.120.11.176"
  ["reck8"]="10.120.11.181"
  ["reck9"]="10.120.15.25"
  ["reck10"]="10.120.15.27"
)

# Local files
LOCAL_JAR="$HOME/workspace/SmartPoseEdge/utils/deploy-files/motivision-jetson-task-runner-1.2.1.jar"
LOCAL_SERVICE="$HOME/workspace/SmartPoseEdge/utils/deploy-files/motivision-jetson.service"  # adjust if needed

REMOTE_JAVA_DIR="/home/jetson/workspace/javascripts"
REMOTE_JAR="$REMOTE_JAVA_DIR/motivision-jetson-task-runner-1.2.1.jar"
REMOTE_SERVICE="/etc/systemd/system/motivision-jetson.service"

success_devices=()
fail_devices=()

for device_name in "${!devices[@]}"; do
  ip="${devices[$device_name]}"
  echo "------------------------------------------------------------"
  echo "Deploying Motivision Java Runner on $device_name at $ip"
  echo "------------------------------------------------------------"

  # 1. Create remote dir
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" \
    "mkdir -p $REMOTE_JAVA_DIR && chmod 777 $REMOTE_JAVA_DIR"

  # 2. Copy the JAR file
  sshpass -p "$JETSON_PASSWORD" scp -o StrictHostKeyChecking=no "$LOCAL_JAR" jetson@"$ip":"$REMOTE_JAR"
  if [ $? -ne 0 ]; then
    echo "[$device_name] ERROR: Failed to copy JAR."
    fail_devices+=("$device_name")
    continue
  fi

  # 3. Copy the service file
  sshpass -p "$JETSON_PASSWORD" scp -o StrictHostKeyChecking=no "$LOCAL_SERVICE" jetson@"$ip":/tmp/motivision-jetson.service
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" \
    "echo $JETSON_PASSWORD | sudo -S mv /tmp/motivision-jetson.service $REMOTE_SERVICE && sudo chmod 644 $REMOTE_SERVICE"

  # 4. Reload systemd, enable, start service
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" "
    echo $JETSON_PASSWORD | sudo -S systemctl daemon-reload &&
    sudo systemctl enable motivision-jetson.service &&
    sudo systemctl restart motivision-jetson.service
  "

  # 5. Status check
  if sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" "systemctl is-active motivision-jetson.service" | grep -q 'active'; then
    echo "[$device_name] Motivision Java service running."
    success_devices+=("$device_name")
  else
    echo "[$device_name] ERROR: Service did not start."
    fail_devices+=("$device_name")
  fi

  echo ""
done

echo "================= MOTIVISION JAVA DEPLOY SUMMARY ================"
echo "Success:"
if [ ${#success_devices[@]} -eq 0 ]; then echo "  None"; else for d in "${success_devices[@]}"; do echo "  $d"; done; fi
echo "Failed:"
if [ ${#fail_devices[@]} -eq 0 ]; then echo "  None"; else for d in "${fail_devices[@]}"; do echo "  $d"; done; fi
echo "================================================================="
