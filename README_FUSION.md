# Climbtrics: conservative IMU-assisted occlusion correction

**Modified files:** `fusion.py`, `sensors.py`, `main.py`. `pose.py`, `bluetooth.py`, and `conditions.py` do not need changes. Only NumPy and Python standard-library utilities are used beyond the project's existing dependencies.

## Enable safely

1. Back up your existing `main.py`, `fusion.py`, `sensors.py`. Copy the three replacement files into the project directory.
2. **Verify `sensors.py` `DEVICE_LOCATIONS` matches the real current mounting.** In the supplied code, `climbtrics-imu-1` is `left_forearm`, `-2` is `right_forearm`, `-3` is `left_calf`, `-4` is `right_calf`. Your current `main.py` also treats `-1` as `right_calf` for sEMG testing; this is inconsistent. Update `DEVICE_LOCATIONS` to match the real hardware **before turning on IMU fusion**, or invalid orientation corrections may result. The MAC addresses are mapped to logical device names in `main.py` `BT_DEVICES`.
3. In `main.py`, set `ENABLE_IMU_FUSION = True`. With it False, `fuse_pose` outputs the original camera pixel points unchanged and fusion does not access the IMU history.
4. Run `python main.py`. Normal camera tracking and condition displays remain as before; newly enabled fusion estimates only qualifying occluded limb joints.

## Orientation convention verification

- Incoming `bluetooth.py` IMU packets contain seven floats; this code interprets the first four as **`(w,x,y,z)`** and the last three as acceleration. Verify the ESP32 firmware's quaternion order; the packet structure alone **cannot** prove it. For another order, adapt decoding before calibration.
- `QUATERNION_HANDEDNESS = 'right'` is a **configuration assumption**, not a hardware-verified fact. Check your sensor fusion library's axis/handedness convention and use `'left'` only when verified. A wrong-handed axis definition can produce a plausible-looking but wrong orientation.
- `QUATERNION_DIRECTION = 'auto'` compares `sensor_to_reference` versus `reference_to_sensor` across many reliable camera poses and refuses ambiguous solutions. If verified in firmware, set the correct convention explicitly.
- Check direction physically: keep elbow/wrist visible, rotate the forearm around at least two axes and verify the calibrated `reference_to_camera` rotation gives distal direction consistent with **elbow → wrist**; repeat **knee → ankle** for calves. Never assume an absolute camera heading from one static pose.
- If you **know** the physical sensor-local proximal-to-distal axis (e.g. local +Y aligned along elbow→wrist), define `SENSOR_MOUNTS['left_forearm'] = [0,1,0]`. If you do not know it, leave `None`: the calibrator will jointly fit the local axis and a proper 3×3 per-sensor reference-to-camera rotation **only after sufficiently varied 3D observations**. A 1-axis wave or one pose is intentionally rejected.

## Calibration session

1. Start with the wearer **fully visible, limbs unobstructed and moving slowly**. The camera must yield the elbow/wrist, knee/ankle and shoulder/hip pairs above `OCCLUSION_EXIT_THRESHOLD` and with good presence/3D-length plausibility. Calibrating while occluded or from reconstructed landmarks is prohibited by the code.
2. Gather at least 30 reliable frames of each of the eight bones. The code uses robust 3D MediaPipe **world landmarks (metres)** to calibrate upper-arm/forearm/thigh/calf lengths, rejects physically implausible observations and freezes lengths once accepted. It does **not** use image pixel distances as bone lengths.
3. For each worn forearm/calf sensor, collect at least 45 *synchronized, trustworthy* camera+IMU samples while rotating the segment across multiple different 3D directions. Move the forearms and calves forward/back, sideways and through changes in orientation, not just hold a static pose. Use controlled motion to avoid motion blur. The background fitter waits for sufficiently varied directions and rejects an ambiguous alignment.
4. Watch for `[fusion] Calibrated left_forearm ...` and equivalent messages, plus bone length logs. Calibration saves to `fusion_calibration.json` next to `fusion.py` automatically and is loaded on later runs.
5. Check the plotted fused position using a test where the camera briefly hides **both elbow and wrist** or **both knee and ankle**. The system should correct only that pair, preserve the other joints, then return to camera observations after a small visibility hysteresis. Only recent upper-arm/thigh directions (≤ 0.35 s old) can be predicted; prolonged occlusion correctly falls back to the unreliable camera estimate with low provenance confidence.
6. **Recalibrate when changing sensor placement, swapping devices, re-strapping, changing camera orientation or changing firmware quaternion convention.** Stop `main.py`, delete the old `fusion_calibration.json`, then repeat calibration. Slippage flagged by persistent reliable-camera/IMU direction disagreement also persists and disables correction for that limb until recalibration.

## Timestamp and latency limitations

- Each IMU sample retains `device_timestamp_us`, `received_monotonic` and `host_aligned_time` in a bounded 600-sample / ~3-second buffer per wearable.
- The receiver estimates Pi monotonic clock offset from minimum-delay one-way Bluetooth packet arrivals. **One-way Bluetooth reception cannot measure a true absolute clock offset separately from fixed transmission delay**. This is a best-effort sync approximation, and `clock_ready` rejects excessive timing jitter. For strict synchronization, add an ESP32 ↔ Pi round-trip time-sync protocol (or shared hardware timebase) in the future.
- `frame_time` in the supplied camera code is Pi `time.monotonic()` immediately after `cap.read()`, **not a hardware exposure timestamp**. Camera buffering can introduce unmeasured age; fusion therefore uses strict IMU age/gap checks and falls back if uncertain.
- `interp_imu` SLERPs between samples bracketing the frame timestamp when possible; otherwise accepts only a sufficiently close sample and never waits on the Bluetooth receiver.
- Alignment fitting runs off the inference thread; each camera frame only does small array operations unless an occlusion is being corrected. Calibration updates use **raw reliable** camera 3D only. Small reliable direction differences can slowly update alignment; persistent large differences trigger a slippage warning and disable that limb.

## Reconstruction and confidence

- Enter occlusion after two consecutive frames where both relevant joint visibilities are below `MIN_VISIBILITY` (currently 0.5). Exit after two consecutive reliable frames at/above `OCCLUSION_EXIT_THRESHOLD` (currently 0.75), with direct camera observation preferred as soon as it is reliable.
- Shoulder or hip must be reliable, calibrated upper/lower segment lengths must exist, synchronized IMU data must be recent, recent upper-arm/thigh direction history must exist, and joint angle and image projection must pass sanity checks. Otherwise output is the original camera pixel point.
- **Elbow/knee position:** the shoulder/hip plus an estimated upper-arm/thigh direction and calibrated 3D length; this is a **predicted** proximal segment, not measured by the distal IMU.
- **Wrist/ankle position:** the reconstructed elbow/knee plus the **measured IMU-based distal orientation** and calibrated 3D length. Its position is still reconstructed, not directly observed.
- The per-joint source and conservative confidence are available via `fusion_metadata()`; they are also reported in the terminal for active occlusion, distinguishing `predicted_proximal`, `imu_distal_plus_predicted_proximal`, `camera_unreliable_fallback` and `camera` (camera-only joints are available in metadata).
- This is a *limb-only, weak-perspective 3D-to-image projection*, not full-body IK and not calibrated camera projection. Significant depth motion, inconsistent MediaPipe world geometry or unreliable pose can cause projection gating and return unchanged camera pixels.

## Tests

A separate local test harness verified quaternion interpolation and normalization, fitting on diverse synthetic 3D orientations and refusing a static pose, fallback without calibration, reconstruction of an occluded elbow/wrist pair, camera return and prediction timeout. The **real Pi + ESP32 sensor direction, handedness, timestamp offset, camera scale and frame-to-frame accuracy are not yet hardware-validated**.
