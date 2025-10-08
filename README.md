# Jetson Device Setup Guide

## Overview

This guide provides comprehensive steps to configure a Jetson device, set up a hidden Wi-Fi connection, install
necessary packages, and deploy services such as a Java task runner and a Python socket application. It also covers how
to ensure CUDA is properly set up for PyCUDA and how to integrate TensorRT Python bindings into a virtual environment.

## Prerequisites

- A Jetson device (e.g., Orin Nano, Xavier, Nano) with JetPack installed (which includes CUDA and TensorRT).
- A host PC for initial setup and file transfers.
- Network access credentials for the hidden Wi-Fi.

## Setup Steps

### 0. nuke most have!
install sshpass with apt install on the nuke for fleet updates.
```bash
sudo apt install sshpass -y
```

### 1. Connect Jetson to Hidden Wi-Fi

```bash
sudo picocom /dev/ttyACM0 -b 115200
sudo nmcli connection add type wifi ifname wlan0 con-name WeightRm ssid WeightRm
sudo nmcli connection modify WeightRm wifi-sec.key-mgmt wpa-psk
sudo nmcli connection modify WeightRm wifi-sec.psk "godragons"
sudo nmcli connection modify WeightRm wifi.hidden yes
sudo nmcli connection up WeightRm
```

### 2. Set to Multi-User Mode

```bash
sudo systemctl set-default multi-user.target
```

### 3. Update and Install Packages

```bash
sudo apt install -y --fix-missing --fix-broken
sudo apt update && sudo apt upgrade -y
sudo apt autoremove -y
sudo apt install -y gstreamer1.0-plugins-ugly gstreamer1.0-plugins-bad gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav gstreamer1.0-tools v4l-utils ffmpeg vlc openjdk-8-jdk nano python3-venv python3-pip python3-dev libopenblas-dev libopenmpi-dev
```

### 4. Create Project Directories

```bash
mkdir -p /home/jetson/workspace/javascripts
mkdir -p /home/jetson/workspace/SmartPoseEdge
```

### 5. Transfer Files

```bash
export ip=192.168.0.1  # Replace with actual Jetson IP
scp -r ~/workspace/SmartPoseEdge jetson@$ip:/home/jetson/workspace
scp ~/workspace/motivision-jetson-task-runner-1.2.1.jar jetson@$ip:/home/jetson/workspace/javascripts/
```

### 6. Configure Java Task Runner Service

Create the service definition:

```bash
sudo nano /etc/systemd/system/motivision-jetson.service
```

```ini
[Unit]
Description=Motivision Java Task Runner
After=network.target

[Service]
WorkingDirectory=/home/jetson/workspace/javascripts
ExecStart=/usr/bin/java -jar /home/jetson/workspace/javascripts/motivision-jetson-task-runner-1.2.1.jar
Restart=always
RestartSec=5
Environment="JAVA_HOME=/usr/lib/jvm/java-11-openjdk-arm64/"
Environment="PATH=$JAVA_HOME/bin:$PATH"

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable motivision-jetson.service
sudo systemctl start motivision-jetson.service
sudo systemctl status motivision-jetson.service
```

### 7. Configure Python Socket Service

Create the service file:

```bash
sudo nano /etc/systemd/system/python-socket.service
```

```ini
[Unit]
Description=Motivision Python Socket Task Runner
After=network.target

[Service]
WorkingDirectory=/home/jetson/workspace/SmartPoseEdge
ExecStart=bash /home/jetson/workspace/SmartPoseEdge/run_socket.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable python-socket.service
sudo systemctl start python-socket.service
sudo journalctl -u python-socket.service -f
```

### 8. Configure Wi-Fi Connection Scripts

Run the following to create wifi service

```bash
sudo tee /usr/local/sbin/wifi-check.sh >/dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

# === CONFIG ===
SSID="${SSID:-Parish-Athletic}"
PSK="${PSK:-P4ssword!}"        # If changed, keep special chars inside single quotes when exporting
IFACE="${IFACE:-$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')}"

log(){ echo "[wifi-check] $*"; }

# Unblock & bring interface up
rfkill unblock wifi || true
ip link set "$IFACE" up || true
nmcli radio wifi on || true
nmcli device set "$IFACE" managed yes || true

# Ensure profile exists exactly as requested
if ! nmcli -t -f NAME,TYPE connection show | awk -F: '$2=="802-11-wireless"{print $1}' | grep -Fxq "$SSID"; then
  log "Creating Wi-Fi profile for '$SSID' on $IFACE"
  nmcli connection add type wifi ifname "$IFACE" con-name "$SSID" ssid "$SSID"
fi

# Apply security + hidden + autoconnect every run (idempotent)
nmcli connection modify "$SSID" 802-11-wireless-security.key-mgmt wpa-psk
nmcli connection modify "$SSID" 802-11-wireless-security.psk "$PSK"
nmcli connection modify "$SSID" 802-11-wireless.hidden yes
nmcli connection modify "$SSID" connection.autoconnect yes
nmcli connection modify "$SSID" connection.autoconnect-priority 100

# If currently connected to some other SSID, don’t hop—force ours
CUR_SSID="$(nmcli -t -f NAME,TYPE,ACTIVE connection show --active | awk -F: '$2=="802-11-wireless" && $3=="yes"{print $1; exit}')"
if [[ "${CUR_SSID:-}" != "$SSID" ]]; then
  log "Bringing up '$SSID' on $IFACE"
  nmcli connection up "$SSID" ifname "$IFACE" || {
    log "nmcli up failed; trying direct connect..."
    nmcli dev wifi connect "$SSID" ifname "$IFACE" password "$PSK" hidden yes name "$SSID"
  }
else
  log "Already connected to '$SSID'"
fi

exit 0
EOF

sudo chmod 700 /usr/local/sbin/wifi-check.sh
sudo chown root:root /usr/local/sbin/wifi-check.sh

# Service
sudo tee /etc/systemd/system/wifi-check.service >/dev/null <<'EOF'
[Unit]
Description=Ensure Wi-Fi is connected to Parish-Athletic (hidden SSID)
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/wifi-check.sh
User=root
Group=root
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

# Timer (runs every 60s after boot)
sudo tee /etc/systemd/system/wifi-check.timer >/dev/null <<'EOF'
[Unit]
Description=Run wifi-check every 60 seconds

[Timer]
OnBootSec=30s
OnUnitActiveSec=60s
AccuracySec=10s
Persistent=true
Unit=wifi-check.service

[Install]
WantedBy=timers.target
EOF

# Reload + enable + start
sudo systemctl daemon-reload
sudo systemctl enable --now wifi-check.timer
# Kick once immediately:
sudo systemctl start wifi-check.service

# Quick sanity checks
systemctl status --no-pager wifi-check.service | sed -n '1,20p'
systemctl list-timers | grep wifi-check || true
```


Or just run bash utils/deploy_wifi.sh

### 10. Set Up Python Environment

```bash
cd ~/workspace/SmartPoseEdge
sudo systemctl stop python-socket.service  # Ensure the socket service is stopped.
source ~/.bashrc
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 11. Configure CUDA (For PyCUDA)

1. **Check that CUDA is installed** (JetPack usually includes it):
   ```bash
   ls /usr/local/cuda
   # Should see bin, lib64, etc.
   ```

2. **Add CUDA to PATH**. If needed, append to `~/.bashrc`:
   ```bash
   echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
   source ~/.bashrc
   ```

   or
      ```bash
      export PATH=/usr/local/cuda/bin:$PATH
      export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
      ```

3. **Check `nvcc`**:
   ```bash
   nvcc --version
   ```
   > Note: On Jetson, `nvidia-smi` is typically *not* available, which is normal.

### 12. Install ONNX Runtime, PyTorch, and PyCUDA

```bash
# Inside your virtual environment
wget https://nvidia.box.com/shared/static/iizg3ggrtdkqawkmebbfixo7sce6j365.whl -O onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl
pip install onnxruntime_gpu-1.16.0-cp38-cp38-linux_aarch64.whl

pip install https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl

pip install pycuda==2024.1 numpy==1.23.5
```

### 13. Integrate TensorRT Python Bindings

Jetson devices usually have TensorRT Python bindings pre-installed in a system path. Common locations include:

- `/usr/lib/python3.8/dist-packages/tensorrt`
- `/usr/lib/aarch64-linux-gnu/python3.8/dist-packages/tensorrt`
- `/usr/lib/python3.8/dist-packages/nvidia/tensorrt`

If you do not have it, install:

```bash
sudo apt-get update
sudo apt-get install python3-libnvinfer python3-libnvinfer-dev
```

Find the **`tensorrt`** directory:

```bash
sudo find /usr/lib -type d -name "tensorrt"
```

Create a symlink in your virtual environment (adjust if your path differs):

```bash
ln -s /usr/lib/python3.8/dist-packages/tensorrt venv/lib/python3.8/site-packages/tensorrt
```

Verify TensorRT:

```bash
python -c "import tensorrt; print(tensorrt.__version__)"
```

### 14. Restart Python Socket Service

After all installations are done, re-enable the Python socket service:

```bash
sudo systemctl restart python-socket.service
```

### 15. Test Camera and GStreamer

```bash
sudo udevadm control --reload-rules
sudo udevadm trigger
mkdir -p ~/videos
gst-launch-1.0 v4l2src device=/dev/video0 num-buffers=300 ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! x264enc ! h264parse ! splitmuxsink location=~/videos/test_%02d.mp4 max-size-time=60000000000 muxer=qtmux
ls ~/videos
```

---

**Done!**

You now have a fully configured Jetson environment, connected to Wi-Fi, running Java and Python services automatically
at startup, and properly set up for CUDA, PyCUDA, and TensorRT usage within your virtual environment.

### Kernal bug:

# 1. Temporarily short-circuit the script

sudo sed -i '1s/^/exit 0\n/' /var/lib/dpkg/info/nvidia-l4t-kernel.postinst

# 2. Re-run configuration

sudo dpkg --configure -a

sudo apt-mark hold 'nvidia-l4t-kernel*' 'nvidia-l4t-display-kernel*'

# --- black-list Jetson kernel packages that break on single-rootfs boards ---

KERNEL_PKGS_PATTERN='nvidia-l4t-*kernel*'
sudo apt-mark hold $KERNEL_PKGS_PATTERN  >/dev/null 2>&1 || true

sudo apt-mark unhold nvidia-l4t-kernel-headers
sudo apt-get install nvidia-l4t-kernel-headers
sudo apt-mark hold nvidia-l4t-kernel-headers
