#!/bin/bash
SSID="EHS-Students"
PASSWORD="ehsknights"
if nmcli -t -f active,ssid dev wifi | grep -q "^yes:${SSID}$"; then
    echo "$(date): Already connected to ${SSID}"
    exit 0
fi
echo "$(date): Not connected to ${SSID}. Trying to connect…"
if ! nmcli connection up "${SSID}"; then
    echo "$(date): Connection profile not found. Creating it."
    nmcli connection add type wifi ifname wlan0 con-name "${SSID}" ssid "${SSID}"
    nmcli connection modify "${SSID}" wifi-sec.key-mgmt wpa-psk
    nmcli connection modify "${SSID}" wifi-sec.psk "${PASSWORD}"
    nmcli connection up "${SSID}" || echo "$(date): Failed to connect to ${SSID}"
fi
