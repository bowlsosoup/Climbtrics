#!/usr/bin/env python3
"""Save every video frame timestamped from 6:44 up to 6:45 as a PNG."""

import argparse
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Path to the MP4 file")
    parser.add_argument("-o", "--output", type=Path, default=Path("frames_6m44s"),
                        help="Output directory (default: frames_6m44s)")
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if shutil.which("ffmpeg") is None:
        parser.error("Install FFmpeg and make sure ffmpeg is on your PATH.")

    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.glob("frame_*.png")):
            parser.error("Output directory already contains frame images. Choose another directory.")
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
            "-ss", "404", "-i", str(args.video.resolve()), "-t", "1",
            "-map", "0:V:0", "-fps_mode", "passthrough", "-enc_time_base", "-1",
            "-c:v", "png",
            str(args.output.resolve()).replace("%", "%%") + "/frame_%06d.png",
        ], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Could not extract frames: {exc}\n")

    if not (args.output / "frame_000001.png").is_file():
        parser.exit(1, "No video frames found between 6:44 and 6:45.\n")
    print(f"Saved frames in {args.output}")


if __name__ == "__main__":
    main()
