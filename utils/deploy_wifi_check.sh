#!/bin/bash

# Jetson SSH password
JETSON_PASSWORD="1"

# List of edge devices with IP addresses
declare -A devices=(
  ["reck1"]="10.120.21.176"
  ["reck2"]="10.120.21.177"
  ["reck3"]="10.120.11.252"
  ["reck4"]="10.120.11.172"
  ["reck5"]="10.120.15.23"
  ["reck6"]="10.120.15.24"
  ["reck7"]="10.120.11.176"
  ["reck8"]="10.120.11.181"
  ["reck9"]="10.120.15.25"
  ["reck10"]="10.120.15.27"
)

# Paths to local files
LOCAL_SCRIPT_PATH="$HOME/workspace/SmartPoseEdge/utils/deploy-files/wifi-check.sh"
LOCAL_SERVICE_PATH="$HOME/workspace/SmartPoseEdge/utils/deploy-files/wifi-check.service"
LOCAL_TIMER_PATH="$HOME/workspace/SmartPoseEdge/utils/deploy-files/wifi-check.timer"

# Remote locations
REMOTE_SCRIPT_PATH="/usr/local/bin/wifi-check.sh"
REMOTE_SERVICE_PATH="/etc/systemd/system/wifi-check.service"
REMOTE_TIMER_PATH="/etc/systemd/system/wifi-check.timer"

success_devices=()
fail_devices=()

for device_name in "${!devices[@]}"; do
  ip="${devices[$device_name]}"
  echo "------------------------------------------------------------"
  echo "Configuring Wi-Fi check service on $device_name at $ip"
  echo "------------------------------------------------------------"

  # 1. Copy wifi-check.sh
  sshpass -p "$JETSON_PASSWORD" scp -o StrictHostKeyChecking=no "$LOCAL_SCRIPT_PATH" jetson@"$ip":/tmp/wifi-check.sh
  # Move it and set permissions
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" "echo $JETSON_PASSWORD | sudo -S mv /tmp/wifi-check.sh $REMOTE_SCRIPT_PATH && sudo chmod +x $REMOTE_SCRIPT_PATH"

  # 2. Copy service and timer files
  sshpass -p "$JETSON_PASSWORD" scp -o StrictHostKeyChecking=no "$LOCAL_SERVICE_PATH" jetson@"$ip":/tmp/wifi-check.service
  sshpass -p "$JETSON_PASSWORD" scp -o StrictHostKeyChecking=no "$LOCAL_TIMER_PATH" jetson@"$ip":/tmp/wifi-check.timer

  # Move and set permissions for service/timer
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" \
    "echo $JETSON_PASSWORD | sudo -S mv /tmp/wifi-check.service $REMOTE_SERVICE_PATH && \
     echo $JETSON_PASSWORD | sudo -S mv /tmp/wifi-check.timer $REMOTE_TIMER_PATH && \
     sudo chmod 644 $REMOTE_SERVICE_PATH $REMOTE_TIMER_PATH"

  # 3. Reload systemd, enable/start timer
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" "
    echo $JETSON_PASSWORD | sudo -S systemctl daemon-reload &&
    sudo systemctl enable --now wifi-check.timer &&
    sudo systemctl restart wifi-check.timer
  "

  # 4. Test: Check if timer is active
  if sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no jetson@"$ip" "systemctl is-active wifi-check.timer" | grep -q 'active'; then
    echo "[$device_name] Wi-Fi check service deployed & timer active."
    success_devices+=("$device_name")
  else
    echo "[$device_name] ERROR: Wi-Fi check timer NOT active."
    fail_devices+=("$device_name")
  fi

  echo ""
done

echo "==================== DEPLOYMENT SUMMARY ====================="
echo "Success:"
if [ ${#success_devices[@]} -eq 0 ]; then echo "  None"; else for d in "${success_devices[@]}"; do echo "  $d"; done; fi
echo "Failed:"
if [ ${#fail_devices[@]} -eq 0 ]; then echo "  None"; else for d in "${fail_devices[@]}"; do echo "  $d"; done; fi
echo "============================================================="
