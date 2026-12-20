"""Run the live pose model and BLE timing without coaching or fusion."""

import argparse
import asyncio
import csv
from datetime import datetime
import math
from pathlib import Path
import threading
import time

import cv2

from bluetooth import RELAY_CHILDREN, RELAY_DEVICE, run_ble
from forearm_timing import DEVICE as FOREARM_DEVICE, LIMB as FOREARM_LIMB, ForearmTiming
from forearm_video import ForearmVideo
from pose_cpu import draw_pose, landmarks_to_points
from pose_runtime import (POSE_BACKEND, CameraError, LatestPoseCamera, create_pose_landmarker,
                          is_live_camera, open_pose_camera, timed_pose)
from sensors import (DEVICE_LOCATIONS, get_imu_frame_data,
                     get_imu_samples, wait_for_imu_samples)

DEFAULT_IMU_WAIT_MS = 150.0
CLOCK_BANNER_HIGHLIGHT_S = 8
FOREARM_START_DELAY_S = 5.0
FOREARM_START_MAX_PACKET_AGE_S = .25

CSV_FIELDS = (
    "frame", "elapsed_s", "backend", "pose_found", "pose_age_ms", "cv_call_ms",
    "device", "limb", "connected", "clock_ready", "clock_source",
    "imu_timestamp_us", "imu_aligned_time_s",
    "imu_minus_pose_ms", "sample_delivery_ms", "packet_age_ms",
    "probe_elapsed_s", "probe_device_s", "probe_offset_s", "fit_offset_s",
    "probe_protocol", "probe_uncertainty_ms", "probe_best_rtt_ms", "probe_replies", "fit_probes",
    "fit_span_s", "drift_ppm",
    "imu_minus_pose_before_wait_ms", "imu_wait_ms",
)


def timing_values(device, timing, sample, pose_time, start_time, wait_ms):
    immediate = timing["nearest"]
    fit = timing["clock_fit"]
    probe = fit.observations[-1] if fit else None
    packet_age = timing["packet_age_s"]
    pi_timestamp = sample["pi_timestamp"] if sample else timing["pi_timestamp"]
    source = None
    if pi_timestamp:
        source = "pi-timestamp-in-packet"
    elif sample is not None or packet_age is not None:
        source = "pi-converted-uptime" if fit else "packet-arrival"
    return (
        device, DEVICE_LOCATIONS[device], int(timing["connected"]),
        int(sample["clock_ready"]) if sample else None,
        source,
        sample["device_timestamp_us"] if sample else None,
        sample["host_aligned_time"] if sample else None,
        (sample["host_aligned_time"] - pose_time) * 1000 if sample else None,
        (sample["received_monotonic"] - sample["host_aligned_time"]) * 1000 if sample else None,
        packet_age * 1000 if packet_age is not None else None,
        probe.measured_at - start_time if probe else None,
        probe.device_s if probe else None,
        probe.offset_s if probe else None,
        fit.offset_s if fit else None,
        probe.protocol if probe else None,
        probe.uncertainty_s * 1000 if probe else None,
        probe.best_rtt_s * 1000 if probe else None,
        probe.replies if probe else None,
        len(fit.observations) if fit else None,
        probe.device_s - fit.observations[0].device_s if probe else None,
        fit.rate_error * 1e6 if fit else None,
        (immediate["host_aligned_time"] - pose_time) * 1000 if immediate else None,
        wait_ms,
    )


def forearm_start_status(frame_time, start_at, timing, samples, found, ready):
    age = timing["packet_age_s"]
    streaming = (timing["connected"] and age is not None
                 and age <= FOREARM_START_MAX_PACKET_AGE_S
                 and any(sample["clock_ready"] for sample in samples))
    if frame_time < start_at:
        return f"STAY NEAR PI  {math.ceil(start_at - frame_time)}s", False
    if not streaming:
        return "STAY NEAR PI - WAITING FOR IMU", False
    if not found:
        return "STEP INTO CAMERA VIEW", True
    return ("FOREARM READY" if ready else "HOLD LEFT ARM DOWN"), True


def draw_forearm_status(frame, prompt, timing, now):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    writes = timing["pi_clock_writes"]
    sent_at = timing["pi_clock_sent_at"]
    recent = sent_at is not None and now - sent_at < CLOCK_BANNER_HIGHLIGHT_S
    labels = [
        (prompt, (100, 255, 130) if prompt == "FOREARM READY" else (230, 230, 230)),
        (f"PI CLOCK SENT TO WEARABLE  #{writes}" if writes else "WAITING FOR PI CLOCK",
         (80, 225, 255) if recent else (230, 230, 230)),
    ]
    row_height = max(1, round(height * .11))
    thickness = max(1, round(height / 150))
    cv2.rectangle(frame, (0, height - 2 * row_height), (width, height), (15, 15, 15), -1)
    for row, (label, color) in enumerate(labels):
        (full_width, full_height), _ = cv2.getTextSize(label, font, 1, thickness)
        scale = min(width * .94 / full_width, row_height * .63 / full_height)
        (text_width, text_height), _ = cv2.getTextSize(label, font, scale, thickness)
        x = (width - text_width) // 2
        y = height - (2 - row) * row_height + (row_height + text_height) // 2
        cv2.putText(frame, label, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def run(args):
    recording = None
    try:
        if args.forearm_test and not args.no_record_video:
            filename = args.csv.with_name(f"{args.csv.stem}_forearm.mp4")
            recording = ForearmVideo(filename)
        run_diagnostic(args, recording)
    finally:
        if recording is not None:
            recording.close()


def run_diagnostic(args, recording):
    stop = threading.Event()
    ble_errors = []
    worker = None
    landmarker = None
    devices = () if args.no_ble else tuple(dict.fromkeys(args.devices))
    limbs = tuple(DEVICE_LOCATIONS[device] for device in devices)
    targets = dict.fromkeys(RELAY_DEVICE if name in RELAY_CHILDREN.values() else name
                            for name in devices)
    source = int(args.camera) if args.camera.isdecimal() else args.camera
    live = is_live_camera(source)
    on_frame = recording.capture if recording else None
    cap = LatestPoseCamera(source, on_frame=on_frame) if live else open_pose_camera(source)
    forearm = ForearmTiming() if args.forearm_test else None
    start = None

    def receive():
        try:
            asyncio.run(run_ble(stop, targets))
        except Exception as exc:
            ble_errors.append(exc)
            stop.set()

    frames = poses = 0
    try:
        landmarker = create_pose_landmarker()
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(CSV_FIELDS)
            print(f"Pose backend {POSE_BACKEND}. Writing {args.csv}", flush=True)
            start = time.monotonic()
            if recording:
                recording.start = start
            if devices:
                worker = threading.Thread(target=receive, name="BLEReceiver")
                worker.start()
            if forearm:
                print(f"Forearm test. Stay near the Pi for at least {args.forearm_start_delay_s:g} s "
                      f"with {FOREARM_DEVICE} on your left forearm. When prompted, step into view and hold "
                      "your arm straight down once the wireframe appears.", flush=True)

            while not stop.is_set() and time.monotonic() - start < args.duration:
                if live:
                    frame, frame_time = cap.read()
                    if frame is None:
                        raise CameraError(f"Could not read a frame from camera {source}. "
                                          "Check that the device is still connected and available.")
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame_time = time.monotonic()
                if frame_time < start:
                    continue
                cv_start = time.monotonic()
                pose, pose_time = timed_pose(frame, landmarker, frame_time, start)
                cv_ms = (time.monotonic() - cv_start) * 1000
                found = bool(pose.pose_landmarks)
                frames += 1
                poses += int(found)
                if recording and found:
                    height, width = frame.shape[:2]
                    recording.observe_pose(pose, pose_time, frames, (width, height))
                row = (frames, frame_time - start, POSE_BACKEND, int(found),
                       (frame_time - pose_time) * 1000 if found else None, cv_ms)
                _, timing = get_imu_frame_data(
                    frame_time, pose_time if found else None,
                    before_s=0, after_s=0, timing_limbs=limbs,
                )
                show_wireframe = found
                if forearm:
                    forearm_timing = timing[FOREARM_LIMB]
                    samples = get_imu_samples(time.monotonic(), before_s=.5).get(FOREARM_LIMB, ())
                    start_at = start + args.forearm_start_delay_s
                    prompt, can_begin = forearm_start_status(
                        frame_time, start_at, forearm_timing, samples, found, forearm.axis is not None,
                    )
                    show_wireframe &= can_begin or forearm.axis is not None
                if devices:
                    connected = [limb for limb in limbs if timing[limb]["connected"]]
                    if found and connected and args.imu_wait_ms > 0:
                        wait_start = time.monotonic()
                        # Report the closest ready sample even when it misses
                        # the live fusion limit. Wait for an exact hit or a
                        # sample on the far side of the requested timestamp.
                        matches = wait_for_imu_samples(
                            connected, pose_time,
                            deadline=wait_start + args.imu_wait_ms / 1000,
                            max_delta_s=math.inf, target_delta_s=0.0,
                        )
                        wait_ms = (time.monotonic() - wait_start) * 1000
                    else:
                        matches = {limb: timing[limb]["nearest"] for limb in limbs}
                        wait_ms = 0.0 if found else None
                    for device, limb in zip(devices, limbs):
                        values = timing_values(device, timing[limb], matches.get(limb),
                                               pose_time, start, wait_ms)
                        writer.writerow((*row, *values))
                    if forearm:
                        height, width = frame.shape[:2]
                        fit = forearm_timing["clock_fit"]
                        uncertainty = fit.observations[-1].uncertainty_s * 1000 if fit else None
                        if (can_begin and found and pose_time >= start_at) or forearm.axis is not None:
                            forearm.observe(pose, pose_time, frames, (width, height),
                                            matches.get(FOREARM_LIMB) if can_begin else None,
                                            samples, uncertainty)
                        else:
                            forearm.baseline.clear()
                        if can_begin and found and forearm.axis is not None:
                            prompt = "FOREARM READY"
                else:
                    writer.writerow((*row, *(None for _ in CSV_FIELDS[len(row):])))
                if frames % 60 == 0:
                    output.flush()
                if args.display:
                    if show_wireframe:
                        height, width = frame.shape[:2]
                        draw_pose(frame, landmarks_to_points(pose.pose_landmarks[0], width, height))
                    if forearm:
                        draw_forearm_status(frame, prompt, forearm_timing, time.monotonic())
                    cv2.imshow("ClimbTrics timing test", frame)
                    if cv2.waitKey(1) & 0xff == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if live:
            cap.close()
        else:
            cap.release()
        if landmarker is not None:
            landmarker.close()
        if args.display:
            cv2.destroyAllWindows()
        if worker is not None:
            worker.join()
    if ble_errors:
        raise RuntimeError("BLE receiver failed") from ble_errors[0]
    if forearm and start is not None:
        report = forearm.report(args.csv.with_name(f"{args.csv.stem}_forearm_apex.csv"), start)
        if recording:
            print("Rendering timestamp-aligned forearm video.", flush=True)
            recording.render(report)
    print(f"Processed {frames} frames, {poses} with pose landmarks. CSV saved to {args.csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, help="run time in seconds (forearm test defaults to 45)")
    parser.add_argument("--camera", default="0", help="camera index, V4L2 device path, or video file")
    parser.add_argument("--devices", nargs="+", choices=tuple(DEVICE_LOCATIONS),
                        default=tuple(DEVICE_LOCATIONS), help="wearables to include in the timing log")
    parser.add_argument("--no-ble", action="store_true", help="run only the camera and pose model")
    parser.add_argument("--imu-wait-ms", type=float, default=DEFAULT_IMU_WAIT_MS,
                        help="maximum IMU wait per pose in milliseconds (0 takes an immediate snapshot)")
    parser.add_argument("--forearm-test", action="store_true",
                        help=f"compare left arm sweep reversals using a live camera and {FOREARM_DEVICE}")
    parser.add_argument("--no-record-video", action="store_true",
                        help="skip the annotated MP4 during the forearm test")
    parser.add_argument("--forearm-start-delay-s", type=float, default=FOREARM_START_DELAY_S,
                        help="minimum time to stay near the Pi before the forearm hold")
    parser.add_argument("--display", action="store_true", help="show the wireframe. Press q to exit")
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent /
                        "wearable_data" / f"timesync_{datetime.now():%Y%m%d_%H%M%S}.csv")
    args = parser.parse_args()
    if args.duration is None:
        args.duration = 45 if args.forearm_test else 7200
    if args.forearm_test and (args.no_ble or FOREARM_DEVICE not in args.devices
                              or not (args.camera.isdecimal() or is_live_camera(args.camera))):
        parser.error(f"--forearm-test requires a live camera and {FOREARM_DEVICE}")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a finite positive number")
    if not math.isfinite(args.imu_wait_ms) or args.imu_wait_ms < 0:
        parser.error("--imu-wait-ms must be finite and nonnegative")
    if not math.isfinite(args.forearm_start_delay_s) or args.forearm_start_delay_s < 0:
        parser.error("--forearm-start-delay-s must be finite and nonnegative")
    try:
        run(args)
    except CameraError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
