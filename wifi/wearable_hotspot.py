"""Activate the Raspberry Pi access point used by the wearables."""

import os
import subprocess

PROFILE = "Climbtrics-UDP"


def ensure_hotspot():
    """Configure the default access point before capture starts."""
    if os.environ.get("CLIMBTRICS_UDP_BIND"):
        return  # A custom bind address uses an externally configured network.

    interface = os.environ.get("CLIMBTRICS_WIFI_INTERFACE", "wlan0")

    def nmcli(*args):
        return subprocess.run(["nmcli", *args], check=True, capture_output=True,
                              text=True, timeout=35).stdout.strip()

    try:
        active = nmcli("-g", "GENERAL.CONNECTION", "device", "show", interface)
        if active == PROFILE:
            return
        profiles = nmcli("-g", "NAME", "connection", "show").splitlines()
        if PROFILE not in profiles:
            nmcli("connection", "add", "type", "wifi", "ifname", interface,
                  "con-name", PROFILE, "ssid", "Climbtrics", "connection.autoconnect", "no",
                  "wifi.mode", "ap", "wifi.band", "bg", "wifi.channel", "6",
                  "ipv4.method", "shared", "ipv4.addresses", "10.42.0.1/24",
                  "ipv6.method", "disabled")
        print(f"Activating the Climbtrics hotspot on {interface} (channel 6).", flush=True)
        nmcli("--wait", "30", "connection", "up", "id", PROFILE, "ifname", interface)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(f"Could not activate the Climbtrics hotspot on {interface}: "
                           f"{detail.strip()}") from exc
