#!/bin/bash
# BLE link parameters for the five Climbtrics wearables on one adapter.
#
# Interval: a fixed 30 ms (BlueZ default 30-50 ms; the adapter picks 50 ms).
# Packets wait for the next connection event, so a shorter interval cuts the
# delay, and gives ~2x the needed capacity so a backlog after a fade drains
# quickly. Costs some wearable battery.
#
# Timeout: 5 s instead of BlueZ's 420 ms.
# With five wearables on one adapter, a link that misses ~8 connection events
# in a row (420 ms at a 50 ms interval) is dropped with "Connection Timeout
# (0x08)". The default comes from /etc/bluetooth/main.conf [LE], but the
# kernel keeps a per-device copy from each device's first connection, and a
# bluetoothd restart does not clear it. Reloading btusb does.
#
# Run with sudo while main.py is stopped. After a reboot this is not needed:
# main.conf is read at boot and the kernel starts with no per-device copies.
set -euo pipefail

CONF=/etc/bluetooth/main.conf
TIMEOUT=500   # units of 10 ms -> 5 s
MIN_INT=24    # units of 1.25 ms -> 30 ms
MAX_INT=24    # -> 30 ms

[[ $EUID -eq 0 ]] || { echo "Run with sudo" >&2; exit 1; }

set_le() {  # set_le Key Value: set or add "Key=Value" in the [LE] section
  if grep -qE "^#?$1=" "$CONF"; then
    sed -i -E "s/^#?$1=.*/$1=$2/" "$CONF"
  else
    sed -i "/^\[LE\]/a $1=$2" "$CONF"
  fi
}
set_le MinConnectionInterval "$MIN_INT"
set_le MaxConnectionInterval "$MAX_INT"
set_le ConnectionLatency 0
set_le ConnectionSupervisionTimeout "$TIMEOUT"

systemctl stop bluetooth
modprobe -r btusb
modprobe btusb
systemctl start bluetooth

for _ in $(seq 1 20); do
  hciconfig hci0 2>/dev/null | grep -q "UP RUNNING" && break
  sleep 0.5
done

D=/sys/kernel/debug/bluetooth/hci0
echo "conn interval: $(cat $D/conn_min_interval)-$(cat $D/conn_max_interval) x1.25 ms"
echo "supervision timeout: $(cat $D/supervision_timeout) x10 ms"
echo "Check a live link with: sudo btmon | grep -A12 'Connection Complete' | grep -E 'interval|Supervision'"
