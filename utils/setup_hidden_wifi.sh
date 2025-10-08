#!/usr/bin/env bash
# setup_hidden_wifi.sh
# Usage: sudo ./setup_hidden_wifi.sh 'SSID' 'PSK' [IFACE] [COUNTRY] [BSSID]
set -euo pipefail
set +H  # disable '!' history expansion just in case

if [[ "${EUID}" -ne 0 ]]; then
  exec sudo -E -- "$0" "$@"
fi

SSID="${1:-Parish-Athletic}"
PSK="${2:-P4ssword!}"
IFACE="${3:-}"
COUNTRY="${4:-IL}"
BSSID="${5:-}"   # optional; if set, we pin to this AP (recommended for hidden SSIDs)

log(){ echo "[setup] $*"; }
req(){ command -v "$1" >/dev/null 2>&1 || { echo "Missing '$1'"; exit 1; }; }

for c in nmcli systemctl awk sed grep find ip rfkill; do req "$c"; done

# Detect Wi-Fi iface if not provided
if [[ -z "${IFACE}" ]]; then
  IFACE="$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')"
  [[ -n "${IFACE}" ]] || { echo "No Wi-Fi interface found."; exit 1; }
fi

log "Using SSID='${SSID}', IFACE='${IFACE}', COUNTRY='${COUNTRY}', BSSID='${BSSID:-<none>}'"

# Unblock & bring interface up; set reg-domain (best effort)
rfkill unblock wifi || true
ip link set "${IFACE}" up || true
nmcli radio wifi on || true
iw reg set "${COUNTRY}" >/dev/null 2>&1 || true

# Remove old helper units/scripts that might fight us
log "Removing any old wifi-check units/scripts…"
systemctl disable --now wifi-check.timer  >/dev/null 2>&1 || true
systemctl disable --now wifi-check.service>/dev/null 2>&1 || true
rm -f /etc/systemd/system/wifi-check.timer /etc/systemd/system/wifi-check.service
rm -f /usr/local/sbin/wifi-check.sh
systemctl daemon-reload || true

# Delete ALL saved Wi-Fi profiles to start clean
log "Purging existing Wi-Fi profiles…"
nmcli -t -f UUID,TYPE connection show \
| awk -F: '$2=="802-11-wireless"{print $1}' \
| xargs -r -n1 nmcli connection delete uuid

# Belt-and-suspenders: remove any leftover keyfiles
find /etc/NetworkManager/system-connections -maxdepth 1 -type f \
  -exec grep -l "^\[wifi\]" {} \; -exec rm -f {} \; 2>/dev/null || true

# Restart NM to re-scan and flush state
systemctl restart NetworkManager
sleep 2

# Create fresh profile for hidden SSID
log "Creating clean profile '${SSID}'…"
nmcli connection add type wifi ifname "${IFACE}" con-name "${SSID}" ssid "${SSID}"

# Apply security + hidden + autoconnect; prefer WPA2/CCMP; PMF optional
nmcli connection modify "${SSID}" \
  802-11-wireless-security.key-mgmt wpa-psk \
  802-11-wireless-security.psk "${PSK}" \
  802-11-wireless-security.proto rsn \
  802-11-wireless-security.group ccmp \
  802-11-wireless-security.pairwise ccmp \
  802-11-wireless-security.pmf 1 \
  802-11-wireless.hidden yes \
  connection.autoconnect yes \
  connection.autoconnect-priority 100

# If a BSSID was supplied, pin to it (helps hidden SSIDs)
if [[ -n "${BSSID}" ]]; then
  nmcli connection modify "${SSID}" 802-11-wireless.bssid "${BSSID}"
fi

# Try to bring it up (fallback to direct connect with hidden=yes)
log "Bringing up '${SSID}' on ${IFACE}…"
if ! nmcli connection up "${SSID}" ifname "${IFACE}"; then
  log "Profile up failed; trying direct connect (hidden=yes)…"
  nmcli dev wifi connect "${SSID}" ifname "${IFACE}" password "${PSK}" hidden yes name "${SSID}" ${BSSID:+bssid "${BSSID}"} || true
fi

# --- Install idempotent ensure script (with lock & de-dupe) ---
log "Installing /usr/local/sbin/wifi-ensure.sh…"
tee /usr/local/sbin/wifi-ensure.sh >/dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
set +H

SSID="${SSID:-Parish-Athletic}"
PSK="${PSK:-P4ssword!}"
IFACE="${IFACE:-$(nmcli -t -f DEVICE,TYPE device | awk -F: '$2=="wifi"{print $1; exit}')}"
BSSID="${BSSID:-}"  # optional

exec 9>/run/wifi-ensure.lock
if ! flock -n 9; then
  echo "[wifi-ensure] Another run in progress; exiting."
  exit 0
fi

log(){ echo "[wifi-ensure] $*"; }

rfkill unblock wifi || true
ip link set "$IFACE" up || true
nmcli radio wifi on || true
nmcli device set "$IFACE" managed yes || true

# De-duplicate same-name wifi profiles to avoid "secrets required" on wrong one
mapfile -t DUPS < <(nmcli -t -f NAME,UUID,TYPE connection show | \
  awk -F: -v s="$SSID" '$1==s && $3=="802-11-wireless"{print $2}')
if (( ${#DUPS[@]} > 1 )); then
  log "Found ${#DUPS[@]} duplicates; deleting all and recreating."
  for U in "${DUPS[@]}"; do nmcli connection delete uuid "$U" || true; done
fi

# Ensure the profile exists
if ! nmcli -t -f NAME,TYPE connection show | awk -F: '$2=="802-11-wireless"{print $1}' | grep -Fxq "$SSID"; then
  log "Creating profile '$SSID' on $IFACE"
  nmcli connection add type wifi ifname "$IFACE" con-name "$SSID" ssid "$SSID"
fi

# Enforce settings each run (idempotent)
nmcli connection modify "$SSID" \
  802-11-wireless-security.key-mgmt wpa-psk \
  802-11-wireless-security.psk "$PSK" \
  802-11-wireless-security.proto rsn \
  802-11-wireless-security.group ccmp \
  802-11-wireless-security.pairwise ccmp \
  802-11-wireless-security.pmf 1 \
  802-11-wireless.hidden yes \
  connection.autoconnect yes \
  connection.autoconnect-priority 100

[[ -n "$BSSID" ]] && nmcli connection modify "$SSID" 802-11-wireless.bssid "$BSSID" || true

CUR="$(nmcli -t -f NAME,TYPE,ACTIVE connection show --active | awk -F: '$2=="802-11-wireless" && $3=="yes"{print $1; exit}')"
if [[ "${CUR:-}" != "$SSID" ]]; then
  log "Connecting to '$SSID' on $IFACE"
  if ! nmcli connection up "$SSID" ifname "$IFACE"; then
    log "Profile up failed; trying direct connect (hidden=yes)…"
    nmcli dev wifi connect "$SSID" ifname "$IFACE" password "$PSK" hidden yes name "$SSID" ${BSSID:+bssid "$BSSID"}
  fi
else
  log "Already connected to '$SSID'"
fi
EOF
chmod 700 /usr/local/sbin/wifi-ensure.sh
chown root:root /usr/local/sbin/wifi-ensure.sh

# --- Install systemd service + timer ---
log "Installing systemd units…"
tee /etc/systemd/system/wifi-ensure.service >/dev/null <<'EOF'
[Unit]
Description=Ensure Wi-Fi connection to target (hidden SSID safe)
Requires=NetworkManager.service
After=NetworkManager.service

[Service]
Type=oneshot
Environment=SSID=%i
Environment=PSK=
Environment=IFACE=
Environment=BSSID=
ExecStart=/usr/local/sbin/wifi-ensure.sh
User=root
Group=root
StandardOutput=journal
StandardError=journal
TimeoutSec=60
EOF

tee /etc/systemd/system/wifi-ensure.timer >/dev/null <<'EOF'
[Unit]
Description=Periodically ensure Wi-Fi connection

[Timer]
OnBootSec=45s
OnUnitInactiveSec=60s
RandomizedDelaySec=10s
AccuracySec=10s
Persistent=true
Unit=wifi-ensure.service

[Install]
WantedBy=timers.target
EOF

# We won't use the %i templating above in this simple setup, but it's harmless.
systemctl daemon-reload
systemctl enable --now wifi-ensure.timer
systemctl start wifi-ensure.service || true

# Export env to the ensure script on next runs via /etc/default (optional)
# Keeping it simple: we rely on defaults or you can override at runtime.

# Show status
echo
log "===== Current connections ====="
nmcli -f NAME,UUID,TYPE,DEVICE,AUTOCONNECT,ACTIVE connection
echo
log "===== Timers ====="
systemctl list-timers | grep wifi-ensure || true
echo
log "Done. To override on demand:"
echo "  sudo env SSID='${SSID}' PSK='${PSK}' IFACE='${IFACE}' BSSID='${BSSID}' /usr/local/sbin/wifi-ensure.sh"
