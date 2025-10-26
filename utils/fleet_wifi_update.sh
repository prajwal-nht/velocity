#!/bin/bash

# fleet_wifi_update.sh
#
# This script copies a validated Wi‑Fi setup script to a fleet of Jetson devices
# and executes it with hard‑coded parameters. It assumes that the script
# `setup_hidden_wifi.sh` is present in the same directory as this file on
# your local machine. The script creates the target workspace directory on
# each device, transfers the Wi‑Fi setup script, and runs it with the
# parameters for the hidden network (SSID, PSK, interface, and country code).
#
# The list of devices and their IP addresses is defined in the `devices`
# associative array. The SSH password for all devices must be set via
# JETSON_PASSWORD. Successes and failures are tracked and reported at
# the end of the run.

#---------------------------------------------------------------------------
# Configuration
#---------------------------------------------------------------------------

# SSH password for the Jetson devices. It is assumed this password
# grants SSH access and is also used for `sudo` on the devices. Change
# this value to match your environment.
JETSON_PASSWORD="1"

# Wi‑Fi network parameters. These correspond to the hidden SSID that
# all devices should connect to. Adjust them as needed.
SSID="Parish-Athletic"
PSK="P4ssword!"
IFACE="wlan0"
COUNTRY="IL"

# Associative array of device names mapped to their IP addresses. Add
# or remove entries as required.
declare -A devices=(
  ["reck1"]="10.100.250.146"
  ["reck2"]="10.100.250.24"
  ["reck3"]="10.100.250.149"
  ["reck4"]="10.100.250.27"
  ["reck5"]="10.100.250.150"
  ["reck6"]="10.100.250.152"
  ["reck7"]="10.100.250.30"
  ["reck8"]="10.100.250.29"
  ["reck9"]="10.100.250.154"
  ["reck10"]="10.100.250.31"
  ["reck11"]="10.100.250.33"
  ["reck12"]="10.100.250.34"
)

# Arrays to track results
wifi_ok=()
wifi_fail=()

# Name of the Wi‑Fi setup script on the local machine. This file must
# exist in the same directory from which you run this script.
LOCAL_SETUP_SCRIPT="setup_hidden_wifi.sh"

# Remote location where the setup script will be placed on each device.
REMOTE_DIR="/home/jetson/workspace"
REMOTE_SCRIPT="$REMOTE_DIR/${LOCAL_SETUP_SCRIPT}"

# Check that the local setup script exists before starting.
if [[ ! -f "$LOCAL_SETUP_SCRIPT" ]]; then
  echo "ERROR: The Wi‑Fi setup script '$LOCAL_SETUP_SCRIPT' was not found in $(pwd)."
  echo "Please ensure '$LOCAL_SETUP_SCRIPT' is in the same directory as this deploy script."
  exit 1
fi

#---------------------------------------------------------------------------
# Function: run_command_on_device
#
# Wraps an SSH command with sshpass and passes the Jetson password. If the
# command fails, a non‑zero exit code is returned.
#
# Arguments:
#   $1 - Device IP address
#   $2 - Command to run remotely
# Returns:
#   Exit code of the remote command
run_command_on_device() {
  local ip="$1"
  local cmd="$2"
  sshpass -p "$JETSON_PASSWORD" \
    ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    "jetson@$ip" "${cmd}"
  return $?
}

#---------------------------------------------------------------------------
# Function: deploy_to_device
#
# Handles the workflow for a single device: creates the workspace directory,
# copies the setup script, runs it, and adds the device to the appropriate
# success/failure array.
#
# Arguments:
#   $1 - Device name (key)
#   $2 - Device IP address
deploy_to_device() {
  local device_name="$1"
  local ip="$2"

  echo "============================================================"
  echo "Updating Wi‑Fi on $device_name at $ip..."
  echo "============================================================"

  # Create remote workspace directory
  echo "[${device_name}] Creating workspace directory..."
  if ! run_command_on_device "$ip" "mkdir -p $(printf '%q' "$REMOTE_DIR")"; then
    echo "[${device_name}] Failed to create remote directory."
    wifi_fail+=("$device_name")
    return
  fi

  # Copy the setup script to remote device
  echo "[${device_name}] Copying setup script..."
  if ! sshpass -p "$JETSON_PASSWORD" scp -q -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      "$LOCAL_SETUP_SCRIPT" "jetson@$ip:$REMOTE_SCRIPT"; then
    echo "[${device_name}] Failed to copy setup script."
    wifi_fail+=("$device_name")
    return
  fi

  # Set executable permissions for the script
  echo "[${device_name}] Setting executable permissions..."
  if ! run_command_on_device "$ip" "chmod +x $(printf '%q' "$REMOTE_SCRIPT")"; then
    echo "[${device_name}] Failed to set script permissions."
    wifi_fail+=("$device_name")
    return
  fi

  # Build the command to run the setup script with sudo. Use 'sudo -S' to
  # feed the password via stdin in case the Jetson requires it. We echo
  # the password first to the remote shell.
  remote_run_cmd="cd $(printf '%q' "$REMOTE_DIR") && echo \"$JETSON_PASSWORD\" | sudo -S ./$(printf '%q' "$LOCAL_SETUP_SCRIPT") \"$SSID\" \"$PSK\" \"$IFACE\" \"$COUNTRY\""

  echo "[${device_name}] Executing Wi‑Fi setup script..."
  if ! run_command_on_device "$ip" "$remote_run_cmd"; then
    echo "[${device_name}] Wi‑Fi update failed."
    wifi_fail+=("$device_name")
  else
    echo "[${device_name}] Wi‑Fi updated successfully."
    wifi_ok+=("$device_name")
  fi
}

#---------------------------------------------------------------------------
# Main deployment loop
#---------------------------------------------------------------------------

for device_name in "${!devices[@]}"; do
  ip="${devices[$device_name]}"
  deploy_to_device "$device_name" "$ip"
  echo ""
done

#---------------------------------------------------------------------------
# Print final summary
#---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "              WI‑FI UPDATE SUMMARY FOR FLEET              "
echo "============================================================"

echo "Devices successfully updated:"
if [ ${#wifi_ok[@]} -eq 0 ]; then
  echo "  None"
else
  for dev in "${wifi_ok[@]}"; do
    echo "  $dev"
  done
fi

echo ""
echo "Devices that failed to update:"
if [ ${#wifi_fail[@]} -eq 0 ]; then
  echo "  None"
else
  for dev in "${wifi_fail[@]}"; do
    echo "  $dev"
  done
fi

echo ""
echo "============================================================"
echo "Wi‑Fi update completed for all specified units."
echo "============================================================"
