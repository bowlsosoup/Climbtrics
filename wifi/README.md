# Climbtrics Wi-Fi

The Pi hosts the open `Climbtrics` network on 2.4 GHz channel 6 at
`10.42.0.1`. The wearables obtain addresses through DHCP and send IMU and
sEMG batches to UDP port `50000`. Clock probes and clock updates use the
same UDP socket on the Pi and port `50001` on each wearable.

## Raspberry Pi hotspot

On a Pi managed by NetworkManager, `python main.py` creates and activates the
open hotspot when capture starts. Starting capture from the dashboard does
the same. Set `CLIMBTRICS_WIFI_INTERFACE` if the Wi-Fi interface is different
from `wlan0`. Activating the hotspot switches that interface to access-point
mode, so use Ethernet or a local console when starting capture.

If NetworkManager requires administrator permission to create or activate the
profile, run these commands first. Create the profile only once.

```sh
sudo nmcli connection add type wifi ifname wlan0 con-name Climbtrics-UDP \
  ssid Climbtrics connection.autoconnect no wifi.mode ap wifi.band bg \
  wifi.channel 6 ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled
sudo nmcli connection up Climbtrics-UDP
```

Start the dashboard from this directory with `python dashboard.py`, or run
`python main.py` directly. Use `POSE_BACKEND=cpu` if you're running capture
with MediaPipe instead of the MemryX accelerator. The receiver binds to
`10.42.0.1` by default. Set `CLIMBTRICS_UDP_BIND` to use a different local
address and update `PI_ADDRESS` in the sketch to match. A custom bind address
uses an externally managed network. Use `--headless` to skip the OpenCV preview.

## XIAO ESP32-C3 wearables

Open `main-timesync/main-timesync.ino` and select the XIAO ESP32-C3 board.
The sketch uses Arduino-ESP32 3.x and the Adafruit AHRS library. Set
`DEVICE_ID` before uploading to each wearable.

| ID | Placement |
| --- | --- |
| 1 | Left forearm |
| 2 | Right forearm |
| 3 | Left calf |
| 4 | Right calf |
| 5 | Waist |

The dashboard's Bluetooth controls are for headphones and earbuds.

NetworkManager profile reference [nm-settings-nmcli](https://networkmanager.pages.freedesktop.org/NetworkManager/NetworkManager/nm-settings-nmcli.html).
