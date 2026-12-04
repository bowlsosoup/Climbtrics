"""Play coaching WAV files through the system's default audio output.

Run as your desktop user (without sudo) after selecting the Bluetooth earbuds
as the audio output. No Bluetooth pairing or device configuration is needed.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import time


AUDIO_DIR = Path(__file__).resolve().parents[1] / "audio"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", nargs="*", help="WAV filenames in rpi5/audio (default: play all)"
    )
    parser.add_argument("--list", action="store_true", help="List available WAV files")
    parser.add_argument(
        "--gap", type=float, default=1.0, help="Seconds between files (default: 1)"
    )
    args = parser.parse_args()
    if not 0 <= args.gap < float("inf"):
        parser.error("--gap must be a finite, nonnegative number")

    available = sorted(AUDIO_DIR.glob("*.wav"))
    if not available:
        parser.error(f"No WAV files found in {AUDIO_DIR}")
    if args.list:
        for path in available:
            print(path.name)
        return 0

    by_name = {path.name: path for path in available}
    selected = []
    for name in args.files:
        if name not in by_name:
            parser.error(f"Unknown WAV file: {name}. Use --list to see available files.")
        selected.append(by_name[name])
    selected = selected or available

    # Both players use the current user's selected system output by default.
    player = shutil.which("pw-play") or shutil.which("paplay")
    if player is None:
        parser.error(
            "Install a system audio player: sudo apt install pipewire-bin "
            "(pw-play) or pulseaudio-utils (paplay)"
        )

    print(f"Playing {len(selected)} file(s) through the default audio output.", flush=True)
    try:
        for index, path in enumerate(selected):
            print(f"[{index + 1}/{len(selected)}] {path.name}", flush=True)
            result = subprocess.run([player, str(path)], check=False)
            if result.returncode:
                print("Playback failed. Check the selected output and audio session.")
                return 1
            if index + 1 < len(selected):
                time.sleep(args.gap)
    except KeyboardInterrupt:
        print("\nPlayback stopped.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
