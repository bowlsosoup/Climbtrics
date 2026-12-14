
# Raspberry Pi Hub

## File Structure

| File | Purpose |
|------|---------|
| `main.py` | Main entry point. Opens the webcam, runs pose detection, retrieves sensor data, displays feedback, controls pan/tilt tracking and handles shutdown. Runs Bluetooth in a background thread. |
| `bluetooth.py` | Scans for ESP32 devices, establishes Bluetooth connections using bound ports, subscribes to notifications, sends start/stop commands and handles disconnections. |
| `sensors.py` | Decodes sensor packets, converts readings, maintains sensor history, calculates sampling rates and packet loss, and logs data to CSV files. |
| `pose.py` | Runs MediaPipe pose detection, draws the skeleton, calculates arm directions and elbow angles, and generates technique feedback. |
| `fusion.py` | Receives camera landmarks and timestamped wearable measurements for future sensor fusion and improved pose detection. |
| `pantilt.py` | Controls pan/tilt servos, including positioning and movement limits. |
| `conditions.py` | Uses data from camera, IMU and SEMG to determine which coaching cases are happening. |


## Dependencies & Setup

### 1. Install System Packages

```bash
sudo apt update
sudo apt install python3-venv python3-pip bluetooth bluez
```

### 2. Create and Activate Virtual Environment

From the project directory:

```bash
# Requires the MemryX SDK environment at ~/mx
source ~/mx/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

Make sure the virtual environment is activated:

```bash
python main.py
```

To deactivate the virtual environment:

```bash
deactivate
```

## Browser replay dashboard

Run the local post-processing dashboard from the project root:

```bash
python rpi5/dashboard.py
```

Open **http://127.0.0.1:8000** in a browser on the Pi. The server needs the project's
Python/numpy environment, but does not start the camera, GPIO, Bluetooth, MemryX,
or a Tk window. Browser assets are local; no CDN or cloud upload is used.

To review from a phone or laptop on the same network:

```bash
python rpi5/dashboard.py --host 0.0.0.0
```

Open `http://<PI-IP-ADDRESS>:8000` on that device. This exposes the dashboard and
recordings to the local network; this version has no login or Internet hosting.

The dashboard provides:

- Recording selection, playback speed, frame stepping, exact frame-number jumps,
  and a shared timeline. Space toggles playback; left/right step frames.
- A wireframe with relative EMG colors on both forearms and calves. Missing EMG
  stays gray. Relative levels are not calibrated maximum voluntary contraction.
- Raw points (including purple raw short wrists), averages, predictions, and
  joint-level rejection, proportion, and four-way short/long comparison details.
- Synchronized EMG RMS, raw sEMG, and XYZ IMU acceleration charts. Choose a sensor,
  change the chart window, or click a chart to move the shared playhead. Recorded
  waveform phase averages/events are also shown when available.
- Background reprocessing using the same `replay_reprocess.py` and tracker as the
  desktop replay. Results are saved separately under `rpi5/assist-video/reprocessed/`;
  the original CSV is preserved. Set the original camera dimensions before running.
- CSV download and explicit pairing with a matching file from `wearable_data/`.

**New recordings:** restart `main.py` after this update to log per-frame EMG RMS,
color scales, camera dimensions, and acceleration from all five wearable locations.
Raw wearable CSVs now include monotonic sample/receipt times too. Reprocessing
preserves these fields.

**Older recordings:** select their matching wearable CSV to compute DC-removed
250 ms RMS (at least five samples). Legacy files require matching synchronized IMU
packets to establish each device's clock alignment. Unrelated files are not aligned
by filename date. If no matching EMG is available, the UI explicitly shows missing
data rather than zero. Older logs with only arm IMUs cannot provide leg/waist
acceleration unless aligned data is present in the wearable CSV.

Optional directories and port:

```bash
python rpi5/dashboard.py --recordings /path/to/recordings --wearables /path/to/wearable_data --port 8000
```

Tests (including a temporary localhost HTTP server):

```bash
python -m unittest discover -s rpi5 -p test_dashboard.py -v
```

Completed recordings are prepared automatically while `dashboard.py` runs. Keep
the dashboard server running during a climb to have reports and browser video
prepared after capture finishes; opening it later prepares existing sessions in
the background. Saved live tracking is reused, so calibration is not rerun.
Original files are preserved; prepared reports/video are cached on disk.

Review excludes calibration and untracked frames and automatically skips those
intervals in video and wireframe playback. Original timestamps remain visible to
keep sensor signals and cue timestamps aligned. The joint-decision debugging
panel has been removed. Preparation needs local `ffmpeg` for browser video.
New recordings save an exact video association; legacy recordings use a unique
video filename within three seconds, otherwise review remains wireframe only.
Video start offset remains adjustable for older recordings. Recorded annotations
remain original. Rule-based strengths mean no matching warning during sufficient
reliable tracking; missing data is unassessed, not a strength.

Video review now uses independent native playback controls. The wireframe is
hidden by default behind Show wireframe and has its own playhead/speed controls.
Sensor charts are hidden. Coaching timestamps seek video without moving the
wireframe. New recordings save plain camera frames rather than annotated status
frames; historical videos crop the bottom status panel in the dashboard but
cannot remove annotations already drawn over the camera image.

Sensor charts remain available with the wireframe under Show wireframe & sensor
data: IMU XYZ acceleration, EMG RMS, raw EMG, and recorded motion phases. They
follow the wireframe playhead while video keeps independent playback.

Euler orientation charts now use the shared sensor_visualizer conversion
(sensor_orientation.py): normalized wxyz quaternions to roll/pitch/yaw in degrees
0–360. New wireframe CSV sample JSON preserves quaternions; replay reprocessing
retains them. Historical sessions can recover Euler data from a matching wearable
CSV selected in Sensor signals. Missing rotation stays unavailable. Angular wraps
break chart lines rather than drawing a misleading 360-degree sweep.

Stable IMU fusion: a calibrated limb may override a conflicting camera direction
when >=3 distinct synchronized orientations span >=60ms within a 200ms window,
with <=8 degrees of direction variation, <=120ms sample gaps, and newest age
<=150ms. This path does not require camera direction agreement. Without stable
evidence, the existing <=20ms pairing and <=10-degree agreement rules remain.
Trusted geometry/anchors and projected-length checks still apply. Camera points
that disagree with stable IMU direction do not update learned forearm lengths.
This constrains forearm direction, not absolute elbow location.

New live wireframe CSV rows are written after fusion and retain original tracker
fields plus per-joint visibility, presence, final fused X/Y, and fusion decision
JSON (mode, stability, sample age, angle disagreement, candidate geometry, and
application/block reason where evaluated). Replay wireframe and dashboard have
Fused points (cyan), Visibility, and Fusion decisions toggles. Historical logs
cannot recover unrecorded fusion decisions; record a new live session for them.

Recordings are separated into rpi5/assist-video/videos/ (MP4s) and
rpi5/assist-video/csv/ (wireframe CSVs and session/report metadata). Existing
recordings were moved, preserving relative reprocessed/ paths and associations.
Dashboard defaults now use these directories; --recordings overrides the CSV
directory, --videos overrides the video directory. Live writers use the same
new defaults. Restart recording/review processes after this change.

Live calibration now shows **Validator calibration** and separate **Fusion Left
Arm / Right Arm** status in the recorded status panel. The validator's completed
arms-down hold is reused to check saved fusion alignment (24° maximum error).
A failing fit cannot override camera points; its shared down hold becomes pose1,
so follow the side-on pose2 prompt to finish alignment. Press **C** to restart
both calibrations if shared evidence is unavailable or wearables were remounted.
The camera holds position while calibration is pending. Wrist plausibility
extends35% of torso height above the shoulders for head occlusion; side bounds
remain unchanged.

Fusion side-pose retries now retain the accepted arms-down reference. Movement,
visibility loss, packet interruptions and the observation timeout clear only the
current hold. A failed two-pose fit retries pose2; shared-reference validation
runs before saving a new fit, and an incompatible saved fit becomes actionable
for a side-only retry. A detected sensor clock restart requires C/new shared
standing reference. Press C after remounting a wearable or moving the camera.
The existing1s/8deg stability requirements remain unchanged.
