#!/bin/bash

# SSH password for the Jetson devices
JETSON_PASSWORD="1"

# List of edge devices with IP addresses
declare -A devices=(
  ["reck1"]="10.120.9.75"
  ["reck2"]="10.120.14.251"
  ["reck3"]="10.120.20.208"
  ["reck4"]="10.120.8.161"
  ["reck5"]="10.120.20.207"
  ["reck6"]="10.120.14.77"
  ["reck7"]="10.120.11.176"
  ["reck8"]="10.120.12.9"
  ["reck9"]="10.120.15.26"
  ["reck10"]="10.120.15.144"
)

# Arrays to track results
camera_ok=()
camera_fail=()

# Iterate over each device
for device_name in "${!devices[@]}"; do
  ip="${devices[$device_name]}"

  echo "============================================================"
  echo "Checking cameras on $device_name at $ip..."
  echo "============================================================"

  # Run the command to check for /dev/video0 and /dev/video1
  sshpass -p "$JETSON_PASSWORD" ssh -o StrictHostKeyChecking=no "jetson@$ip" <<-EOF > /tmp/camera_check.log 2>&1
    if [[ -e /dev/video0 && -e /dev/video1 ]]; then
      echo "Cameras OK"
    else
      echo "Cameras NOT OK"
    fi
EOF

  # Check the result
  if grep -q "Cameras OK" /tmp/camera_check.log; then
    echo "==> $device_name: Cameras are working."
    camera_ok+=("$device_name")
  else
    echo "==> $device_name: Cameras are NOT working."
    camera_fail+=("$device_name")
  fi

  echo ""
done

#-----------------------------
# Print final summary
#-----------------------------
echo ""
echo "============================================================"
echo "                CAMERA HEALTH CHECK SUMMARY                "
echo "============================================================"

echo "Devices with cameras OK:"
if [ ${#camera_ok[@]} -eq 0 ]; then
  echo "  None"
else
  for dev in "${camera_ok[@]}"; do
    echo "  $dev"
  done
fi

echo ""
echo "Devices with camera problems:"
if [ ${#camera_fail[@]} -eq 0 ]; then
  echo "  None"
else
  for dev in "${camera_fail[@]}"; do
    echo "  $dev"
  done
fi

echo ""
echo "============================================================"
echo " Camera health check completed for all units."
echo "============================================================"

