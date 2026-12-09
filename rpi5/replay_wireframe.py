"""Replay a wireframe diagnostic CSV without the camera video."""

import argparse
from bisect import bisect_right
import csv
import json
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from pose_layout import BODY_CONNECTIONS, BODY_JOINTS, TORSO
from replay_imu import AccelerationPlots, AccelerationRecording
from pose_motion import (
    AVERAGE_JUMP_WIDTH_FRACTION, FAST_LAST_GOOD_JUMP_WIDTH_FRACTION,
    LAST_GOOD_JUMP_WIDTH_FRACTION, SHORT_AVERAGE_SPEED_THRESHOLD_PX_S, JumpCheck, fit_slopes, project_position,
)

BONES = [(BODY_JOINTS[a], BODY_JOINTS[b]) for a, b in BODY_CONNECTIONS]
ARM_JOINTS = tuple(f"{side}_{joint}" for side in ("left", "right")
                   for joint in ("shoulder", "elbow", "wrist"))


@dataclass
class Joint:
    position: tuple[float, float] | None
    last_good: tuple[float, float] | None
    average: tuple[float, float] | None
    short_average: tuple[float, float] | None
    label: str
    average_distance: float | None
    last_good_distance: float | None
    velocity: tuple[float, float] | None = None
    check: JumpCheck | None = None
    corrected_position: tuple[float, float] | None = None
    forearm_length_jump: bool = False
    forearm_jump_reason: str = ""
    correction_accepted: bool = False
    fused_position: tuple[float, float] | None = None
    visibility: float | None = None
    presence: float | None = None
    fusion: dict = field(default_factory=dict)

    @property
    def long_distance(self):
        return distance(self.position, self.average)

    @property
    def short_distance(self):
        return distance(self.position, self.short_average)

    @property
    def accepted_short(self):
        return self.label == "short" or self.correction_accepted

    @property
    def rejected(self):
        return self.label in ("jump", "bad") and not self.accepted_short

    @property
    def drawn_position(self):
        if (
            self.check is not None and self.check.display_position is not None
            and not self.correction_accepted
        ):
            return self.check.display_position
        if self.corrected_position is not None:
            return self.corrected_position
        if self.label in ("jump", "bad", "short") and self.last_good is not None:
            return self.last_good
        return self.position


@dataclass
class Frame:
    number: str
    elapsed: float
    label: str
    shoulder_width: float | None
    joints: dict[str, Joint]
    average_window: float | None
    short_average_window: float | None
    imu_stage: str = ""
    last_good_center: tuple[float, float] | None = None
    recovering: bool = False

    @property
    def calibrating(self):
        return self.label != "good" and (
            self.imu_stage in ("baseline", "overhead", "forward") or self.shoulder_width is None
        )


def optional_number(value):
    if not value:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def point(row, prefix):
    x = optional_number(row.get(f"{prefix}_x"))
    y = optional_number(row.get(f"{prefix}_y"))
    return (x, y) if x is not None and y is not None else None


def distance(position, reference):
    return math.dist(position, reference) if position is not None and reference is not None else None


def logged_jump_check(row, name):
    mode = row.get(f"{name}_jump_mode")
    if not mode:
        return None
    return JumpCheck(
        mode, row[f"{name}_average_reference"],
        float(row[f"{name}_average_limit_px"]), float(row[f"{name}_last_good_limit_px"]),
        row[f"{name}_average_exceeded"] == "1", row[f"{name}_last_good_exceeded"] == "1",
        prediction_distance=optional_number(row.get(f"{name}_prediction_distance_px")),
        prediction_limit=optional_number(row.get(f"{name}_prediction_limit_px")),
        prediction_accepted=row.get(f"{name}_prediction_accepted") == "1",
        predicted_position=point(row, f"{name}_prediction"),
        imu_motion=row.get(f"{name}_imu_motion") or "",
        display_position=point(row, f"{name}_display"),
        prediction_rejected=row.get(f"{name}_prediction_rejected") == "1",
        trajectory_used=row.get(f"{name}_trajectory_used") == "1",
        predicted_velocity=point(row, f"{name}_prediction_velocity"),
        imu_velocity=point(row, f"{name}_imu_velocity"),
        imu_velocity_weight=optional_number(row.get(f"{name}_imu_velocity_weight")),
        imu_speed=optional_number(row.get(f"{name}_imu_speed_px_s")),
        imu_speed_weight=optional_number(row.get(f"{name}_imu_speed_weight")),
        camera_reacquired=row.get(f"{name}_camera_reacquired") == "1",
        prediction_tolerated=row.get(f"{name}_prediction_tolerated") == "1",
        paired_motion=row.get(f"{name}_paired_motion") == "1",
        tracking_velocity=point(row, f"{name}_tracking_velocity"),
        imu_turning=row.get(f"{name}_imu_turning") == "1",
        imu_turn_direction=int(row.get(f"{name}_imu_turn_direction") or 0),
        turn_prediction=row.get(f"{name}_turn_prediction") == "1",
        imu_assisted=row.get(f"{name}_imu_assisted") == "1",
        comparison_position=point(row, f"{name}_prediction_comparison"),
        previous_short_raw_distance=optional_number(row.get(f"{name}_previous_short_raw_distance_px")),
        previous_short_limit=optional_number(row.get(f"{name}_previous_short_limit_px")),
        rejection_reason=row.get(f"{name}_rejection_reason") or "",
        segment_checks=tuple(json.loads(row.get(f"{name}_segment_checks_json") or "[]")),
        wrist_comparisons=tuple(json.loads(row.get(f"{name}_wrist_comparisons_json") or "[]")),
        turn_grace=row.get(f"{name}_turn_grace") == "1",
        motion_direction=int(row.get(f"{name}_motion_direction") or 0),
    )


def load_frames(path, *, acceleration=None):
    frames = []
    center = None
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"elapsed_s", "frame_label", "shoulder_reference_px"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Expected a wireframe CSV with elapsed time, frame label, and shoulder reference.")
        for row in reader:
            elapsed = optional_number(row["elapsed_s"])
            if elapsed is None or elapsed < 0 or (frames and elapsed < frames[-1].elapsed):
                raise ValueError(f"Invalid or out-of-order elapsed time on CSV line {reader.line_num}.")
            if acceleration is not None:
                acceleration.add_row(row, elapsed)
            joints = {}
            if row["frame_label"] != "null":
                for name in BODY_JOINTS.values():
                    joints[name] = Joint(
                        point(row, name),
                        point(row, f"{name}_last_good"),
                        point(row, f"{name}_average"),
                        point(row, f"{name}_short_average"),
                        row.get(f"{name}_label") or "",
                        optional_number(row.get(f"{name}_distance_px")),
                        optional_number(row.get(f"{name}_last_good_distance_px")),
                        check=logged_jump_check(row, name),
                        corrected_position=point(row, f"{name}_corrected"),
                        forearm_length_jump=row.get(f"{name}_forearm_length_jump") == "1",
                        forearm_jump_reason=row.get(f"{name}_forearm_jump_reason") or "",
                        correction_accepted=row.get(f"{name}_correction_accepted") == "1",
                        fused_position=point(row, f"{name}_fused"),
                        visibility=optional_number(row.get(f"{name}_visibility")),
                        presence=optional_number(row.get(f"{name}_presence")),
                        fusion=json.loads(row.get(f"{name}_fusion_json") or "{}"),
                    )
            frames.append(Frame(
                row.get("frame_number") or str(len(frames) + 1), elapsed, row["frame_label"],
                optional_number(row["shoulder_reference_px"]), joints,
                optional_number(row.get("average_window_s")),
                optional_number(row.get("short_average_window_s")), row.get("imu_stage") or "",
            ))
            frame = frames[-1]
            frame.recovering = len(frames) > 1 and frames[-2].label != "good" and not frames[-2].calibrating
            if frame.calibrating:
                center = None
            elif frame.label == "good":
                torso = [joints[BODY_JOINTS[index]] for index in TORSO]
                positions = [joint.last_good if joint.rejected else joint.drawn_position for joint in torso]
                if all(position is not None for position in positions):
                    center = tuple((min(axis) + max(axis)) / 2 for axis in zip(*positions))
            frame.last_good_center = center
    if not frames:
        raise ValueError("The wireframe CSV contains no frames.")
    return frames


def estimate_arm_velocity(frames):
    history = {name: deque(maxlen=3) for name in ARM_JOINTS}
    tracking = False
    for frame in frames:
        has_checks = any(joint.check is not None or joint.last_good_distance is not None
                         for joint in frame.joints.values())
        if tracking and frame.label == "good" and not has_checks:
            for samples in history.values():
                samples.clear()
            tracking = False
        tracking |= has_checks
        for name, joint in frame.joints.items():
            samples = history.get(name)
            previous_velocity = (
                fit_slopes(samples) if samples is not None and len(samples) == samples.maxlen else None
            )
            if joint.check is None and frame.shoulder_width is not None and (
                joint.average_distance is not None or joint.last_good_distance is not None
            ):
                fast = previous_velocity is not None and math.hypot(*previous_velocity) > SHORT_AVERAGE_SPEED_THRESHOLD_PX_S
                reference = "short" if fast and joint.short_distance is not None else "long"
                average_limit = AVERAGE_JUMP_WIDTH_FRACTION * frame.shoulder_width
                last_good_fraction = FAST_LAST_GOOD_JUMP_WIDTH_FRACTION if fast else LAST_GOOD_JUMP_WIDTH_FRACTION
                last_good_limit = last_good_fraction * frame.shoulder_width
                joint.check = JumpCheck(
                    "fast" if fast else "slow", reference, average_limit, last_good_limit,
                    joint.average_distance is not None and joint.average_distance > average_limit,
                    joint.last_good_distance is not None and joint.last_good_distance > last_good_limit,
                    estimated=True,
                )
            if (
                joint.check is not None and joint.check.prediction_distance is not None
                and joint.check.predicted_position is None and previous_velocity is not None
            ):
                joint.check.predicted_position = project_position(samples[-1], previous_velocity, frame.elapsed)
            joint.velocity = None
            if samples is None or frame.label != "good":
                continue
            if joint.check is not None and joint.check.trajectory_used:
                position = joint.check.display_position
            elif joint.correction_accepted:
                position = joint.corrected_position
            else:
                position = joint.position if joint.label == "good" else None
            if position is None or (samples and frame.elapsed == samples[-1][0]):
                continue
            samples.append((frame.elapsed, position))
            if len(samples) == samples.maxlen:
                joint.velocity = fit_slopes(samples)


def format_velocity(value):
    if value is None:
        return "—"
    x, y = value
    return f"{x:+.0f}, {y:+.0f}  |  {math.hypot(x, y):.0f}"


def format_pixels(value):
    return "—" if value is None else f"{value:.2f}"


def format_check(value, limit, exceeded, shoulder_width):
    if value is None:
        return "—"
    fraction = f" ({Fraction(limit / shoulder_width).limit_denominator(100)} SW)" if shoulder_width else ""
    operator = ">" if exceeded else "≤"
    return f"{value:.2f} {operator} {limit:.2f}{fraction}"


def segment_details(check):
    if check is None or not check.segment_checks:
        return "Not recorded; use --reprocess to calculate segment checks."
    def operator(entry):
        if entry.get("boundary") == "minimum":
            return "<" if entry["exceeded"] else ">="
        return ">" if entry["exceeded"] else "<="

    return " | ".join(
        f"{entry['segment'].replace('_', ' ')} [{entry['stage']}]: "
        f"{entry['length_px']:.2f} {operator(entry)} {entry['limit_px']:.2f}px "
        f"({'min' if entry.get('boundary') == 'minimum' else 'max'} "
        f"{entry['multiplier']:g}x expected {entry['expected_px']:.2f}px)"
        for entry in check.segment_checks
    )


def wrist_comparison_details(check):
    if check is None:
        return ""
    return " | ".join(
        f"current {pair['current']} / previous {pair['previous']}: "
        f"{pair['distance_px']:.2f} {'>' if pair['exceeded'] else '<='} {pair['limit_px']:.2f}px"
        for pair in check.wrist_comparisons
    )


def active_check(frame, joint, check):
    if check.wrist_comparisons:
        return "short/long pairs", wrist_comparison_details(check)
    # Older recordings called the sole average "long" even in moving mode.
    if check.reference == "last good" and (check.mode == "still" or frame.recovering):
        value = joint.last_good_distance
        limit = check.prediction_limit if check.mode == "moving" else check.average_limit
        reference = "last good"
    elif check.mode == "moving":
        value, limit = check.prediction_distance, check.prediction_limit
        reference = "prediction"
    else:
        value, limit = joint.average_distance, check.average_limit
        reference = "average"
    detail = format_check(value, limit, value > limit if value is not None and limit is not None else False,
                          frame.shoulder_width)
    if check.comparison_position is not None and reference == "prediction":
        extended = distance(check.comparison_position, check.predicted_position)
        if extended is not None and limit is not None:
            detail += f" · extended {format_check(extended, limit, extended > limit, frame.shoulder_width)}"
    if check.previous_short_limit is not None:
        distances = (joint.last_good_distance, check.previous_short_raw_distance)
        if all(value is not None for value in distances):
            nearest = min(distances)
            limit = check.previous_short_limit
            detail += f" · previous short {format_check(nearest, limit, nearest > limit, frame.shoulder_width)}"
    return f"{check.mode} / {reference}", detail


class WireframePlayer:
    def __init__(self, root, frames, width, height, *, imu_series=None, imu_phases=None):
        import tkinter as tk
        from tkinter import ttk
        self.root = root
        self.frames = frames
        self.imu_series = imu_series or {}
        self.imu_phases = imu_phases or {}
        self.imu_plots = None
        self.single_average = any(
            joint.check and joint.check.mode in ("still", "moving")
            for frame in frames for joint in frame.joints.values()
        ) or any(frame.average_window is not None for frame in frames) and not any(
            frame.short_average_window is not None for frame in frames
        )
        self.timestamps = [frame.elapsed for frame in frames]
        first_good = next(
            (i for i, frame in enumerate(frames) if frame.label == "good" and frame.joints), None,
        )
        self.first_tracking_frame = next(
            (i for i, frame in enumerate(frames)
             if frame.label == "good" and any(joint.check and not joint.check.estimated
                                              for joint in frame.joints.values())),
            first_good,
        )
        self.width, self.height = width, height
        self.index = (self.first_tracking_frame or 0) if self.single_average else 0
        self.playhead = self.timestamps[self.index]
        self.started_at = None
        self.timer = None
        self.timeline_position = tk.DoubleVar(master=root, value=self.playhead)
        self.show_raw_jumps = tk.BooleanVar(master=root, value=False)
        self.show_averages = tk.BooleanVar(master=root, value=False)
        self.show_short_averages = tk.BooleanVar(master=root, value=False)
        self.show_predictions = tk.BooleanVar(master=root, value=False)
        self.show_fused = tk.BooleanVar(master=root, value=False)

        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(4, weight=1)
        self.status = ttk.Label(root, padding=8)
        self.status.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.canvas = tk.Canvas(root, width=width, height=height, bg="#101820", highlightthickness=0)
        self.canvas.grid(row=4, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda event: self.draw_wireframe())

        table_panel = ttk.Frame(root)
        table_panel.grid(row=4, column=1, sticky="nsew")
        table_panel.columnconfigure(0, weight=1)
        table_panel.rowconfigure(0, weight=1)
        columns = (
            "joint", "label", "long", "short", "last_good", "mode",
            "average_check", "last_good_check", "prediction", "imu_motion", "velocity",
            "reason", "segments", "visibility", "presence", "fusion_source", "fusion_decision",
        )
        self.table = ttk.Treeview(table_panel, columns=columns, show="headings", height=22)
        for column, title, column_width in zip(
            columns,
            ("Joint", "Result", "Long (px)", "Short (px)", "Last good (px)", "Mode / average",
             "Average check (px)", "Last good check (px)", "Prediction check (px)", "IMU motion", "Tracking velocity x, y | speed (px/s)", "Rejection reason", "Segment lengths / limits (px)", "Visibility", "Presence", "Fusion source", "Fusion decision"),
            (105, 105, 65, 65, 80, 95, 175, 175, 175, 85, 225, 270, 450, 85, 85, 145, 340),
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=column_width, stretch=False,
                              anchor="w" if column in ("joint", "label", "mode", "fusion_source", "fusion_decision") else "e")
        if self.single_average:
            self.table.configure(displaycolumns=(
                "joint", "label", "visibility", "presence", "fusion_source", "fusion_decision", "reason", "segments", "mode", "long", "last_good", "prediction", "imu_motion", "velocity",
            ))
            self.table.heading("long", text="Average (px)")
            self.table.heading("mode", text="Mode / reference")
            self.table.column("mode", width=125)
            self.table.heading("prediction", text="Active check (px)")
            self.table.column("prediction", width=310)
        self.table.tag_configure("jump", background="#dbeafe", foreground="#174c9c")
        for name in BODY_JOINTS.values():
            self.table.insert("", "end", iid=name)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table_panel, command=self.table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table_panel, orient="horizontal", command=self.table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.table.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)

        self.joint_detail = ttk.Label(table_panel, text="Select a joint to inspect its rejection and length checks.",
                                      wraplength=650, justify="left", padding=8)
        self.joint_detail.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.table.bind("<<TreeviewSelect>>", self.show_joint_detail)

        timeline = ttk.Frame(root, padding=(8, 8, 8, 0))
        timeline.grid(row=3, column=0, columnspan=2, sticky="ew")
        timeline.columnconfigure(0, weight=1)
        self.timeline = ttk.Scale(
            timeline, from_=self.timestamps[0], to=self.timestamps[-1],
            variable=self.timeline_position, command=self.seek,
        )
        self.timeline.grid(row=0, column=0, sticky="ew")
        self.timeline.bind("<Button-1>", self.seek_on_trough)
        if self.timestamps[0] == self.timestamps[-1]:
            self.timeline.state(["disabled"])
        ttk.Label(timeline, text=f"{self.timestamps[-1]:.3f} s").grid(row=0, column=1, padx=(8, 0))

        controls = ttk.Frame(root, padding=8)
        controls.grid(row=1, column=0, columnspan=2)
        ttk.Button(controls, text="← Previous frame", command=lambda: self.step(-1)).pack(side="left")
        self.play_button = ttk.Button(controls, text="Play", command=self.toggle)
        self.play_button.pack(side="left", padx=8)
        ttk.Button(controls, text="Next frame →", command=lambda: self.step(1)).pack(side="left")
        if self.first_tracking_frame:
            ttk.Button(controls, text="Start", command=self.go_to_start).pack(side="left", padx=(12, 0))
            ttk.Button(controls, text="Jump to tracking", command=self.jump_to_tracking).pack(side="left", padx=8)
        self.raw_jumps_checkbox = ttk.Checkbutton(
            controls, text="Show raw jump positions",
            variable=self.show_raw_jumps, command=self.draw_wireframe,
        )
        self.raw_jumps_checkbox.pack(side="left", padx=(12, 0))
        overlays = ttk.Frame(root, padding=(8, 0, 8, 8))
        overlays.grid(row=2, column=0, columnspan=2)
        self.averages_checkbox = ttk.Checkbutton(
            overlays, text="Show joint averages",
            variable=self.show_averages, command=self.draw_wireframe,
        )
        self.averages_checkbox.pack(side="left")
        self.short_averages_checkbox = ttk.Checkbutton(
            overlays, text="Show short-window averages",
            variable=self.show_short_averages, command=self.draw_wireframe,
        )
        if not self.single_average:
            self.short_averages_checkbox.pack(side="left", padx=(12, 0))
        self.predictions_checkbox = ttk.Checkbutton(
            overlays, text="Show predictions (amber)",
            variable=self.show_predictions, command=self.draw_wireframe,
        )
        self.predictions_checkbox.pack(side="left", padx=(12, 0))
        for title, variable in (("Fused points (cyan)", self.show_fused),):
            ttk.Checkbutton(overlays, text=title, variable=variable, command=self.draw_wireframe).pack(side="left", padx=(8, 0))
        imu_button = ttk.Button(overlays, text="IMU acceleration", command=self.open_imu_plots)
        imu_button.pack(side="left", padx=(12, 0))
        if not any(self.imu_series.values()):
            imu_button.state(["disabled"])
        joints = [joint for frame in frames for joint in frame.joints.values()]
        for checkbox, available in (
            (self.raw_jumps_checkbox, any(joint.rejected and joint.position is not None for joint in joints)),
            (self.averages_checkbox, any(joint.average is not None for joint in joints)),
            (self.short_averages_checkbox, any(joint.short_average is not None for joint in joints)),
            (self.predictions_checkbox, any(joint.check and joint.check.predicted_position is not None for joint in joints)),
        ):
            if not available:
                checkbox.state(["disabled"])
        first = frames[0]
        if first.average_window is not None:
            self.averages_checkbox.configure(text=f"Show {first.average_window * 1000:g} ms averages (green)")
        if first.short_average_window is not None:
            self.short_averages_checkbox.configure(
                text=f"Show {first.short_average_window * 1000:g} ms averages (purple)"
            )
        root.bind("<space>", self.toggle)
        root.bind("<Left>", lambda event: self.step(-1))
        root.bind("<Right>", lambda event: self.step(1))
        root.bind("<Home>", self.go_to_start)
        self.show_frame(self.index)

    def open_imu_plots(self):
        if self.imu_plots is None:
            self.imu_plots = AccelerationPlots(
                self.root, self.imu_series, self.close_imu_plots, phases=self.imu_phases,
            )
            self.imu_plots.window.bind("<space>", self.toggle)
            self.imu_plots.window.bind("<Left>", lambda event: self.step(-1))
            self.imu_plots.window.bind("<Right>", lambda event: self.step(1))
            self.imu_plots.update(self.frames[self.index].elapsed)
        else:
            self.imu_plots.window.lift()

    def close_imu_plots(self):
        self.imu_plots.window.destroy()
        self.imu_plots = None

    def show_frame(self, index):
        self.index = index
        frame = self.frames[index]
        if self.imu_plots is not None:
            self.imu_plots.update(frame.elapsed)
        self.status.configure(text=(
            f"Frame {frame.number}  |  {frame.elapsed:.3f} s  |  {frame.label.upper()}"
            f"  |  Shoulder reference {format_pixels(frame.shoulder_width)} px"
            + (f"  |  Calibration · {frame.imu_stage}" if self.single_average and frame.calibrating else "")
            + ("  |  ~ Estimated mode and limits" if any(
                joint.check is not None and joint.check.estimated for joint in frame.joints.values()
            ) else "")
        ))
        for name in BODY_JOINTS.values():
            joint = frame.joints.get(name)
            check = joint.check if joint else None
            last_good_distance = joint.last_good_distance if joint else None
            if joint and last_good_distance is None:
                last_good_distance = distance(joint.position, joint.last_good)
            result = joint.label if joint else ""
            if joint and joint.accepted_short:
                result = "short (good)"
            elif joint and joint.forearm_length_jump:
                if self.single_average and result == "bad" and joint.forearm_jump_reason:
                    result = f"bad ({joint.forearm_jump_reason})"
                elif result != "bad":
                    result = f"{joint.forearm_jump_reason} forearm" if joint.forearm_jump_reason else "length jump"
            elif result == "good" and check and check.turn_prediction:
                result = "good (turn)"
            elif result == "good" and check and check.paired_motion:
                result = "good (paired motion)"
            elif result == "good" and check and check.prediction_tolerated:
                result = "good (trend)"
            elif result == "good" and check and check.camera_reacquired:
                result = "good (reacquired)"
            elif result == "good" and check and check.prediction_accepted:
                result = "good (prediction)"
            prediction = "—"
            if check and check.prediction_distance is not None and check.prediction_limit is not None:
                prediction = format_check(check.prediction_distance, check.prediction_limit,
                                          check.prediction_distance > check.prediction_limit, frame.shoulder_width)
                if check.comparison_position is not None:
                    prediction += " · full length"
            if check and check.previous_short_limit is not None:
                prediction = (
                    f"Prev. short: {format_pixels(last_good_distance)} / "
                    f"{format_pixels(check.previous_short_raw_distance)} vs {check.previous_short_limit:.2f}"
                )
            mode = f"{'~' if check.estimated else ''}{check.mode} / {check.reference}" if check else "—"
            if self.single_average and check:
                mode, prediction = active_check(frame, joint, check)
            if check and check.wrist_comparisons:
                mode, prediction = "short/long pairs", wrist_comparison_details(check)
            if check and check.turn_grace:
                mode += " / turn grace"
            self.table.item(name, values=(
                name.replace("_", " "),
                result,
                format_pixels(joint.long_distance if joint else None),
                format_pixels(joint.short_distance if joint else None),
                format_pixels(last_good_distance),
                mode,
                format_check(joint.average_distance, check.average_limit, check.average_exceeded,
                             frame.shoulder_width) if check else "—",
                format_check(joint.last_good_distance, check.last_good_limit, check.last_good_exceeded,
                             frame.shoulder_width) if check else "—",
                prediction,
                ("down (supported)" if check.motion_direction > 0 else "up (supported)" if check.motion_direction < 0
                 else "turn down" if check.imu_turn_direction > 0 else "turn up" if check.imu_turn_direction < 0
                 else "turning" if check.imu_turning else "braking" if check.turn_prediction else check.imu_motion)
                if check and check.imu_motion else "—",
                format_velocity(
                    (check.tracking_velocity or check.predicted_velocity or joint.velocity) if check
                    else joint.velocity if joint else None
                ),
                check.rejection_reason if check and check.rejection_reason else
                "Not recorded; reprocess" if joint and joint.rejected else "",
                segment_details(check),
                f"{joint.visibility:.3f}" if joint and joint.visibility is not None else "—",
                f"{joint.presence:.3f}" if joint and joint.presence is not None else "—",
                joint.fusion.get("source", "—") if joint else "—",
                joint.fusion.get("decision", "—") if joint else "—",
            ), tags=("jump",) if joint and joint.rejected else ())
        if not self.table.selection():
            default = next((name for name, joint in frame.joints.items() if joint.rejected), None)
            if default:
                self.table.selection_set(default)
        self.show_joint_detail()
        self.draw_wireframe()

    def show_joint_detail(self, event=None):
        selection = self.table.selection()
        if not selection:
            return
        name = selection[0]
        joint = self.frames[self.index].joints.get(name)
        if joint is None:
            return
        check = joint.check
        reason = (check.rejection_reason if check and check.rejection_reason else
                  "Reason not recorded; use --reprocess." if joint.rejected else "Accepted")
        if check and check.motion_direction:
            reason += " | Camera + IMU direction: " + ("down" if check.motion_direction > 0 else "up")
        if check and check.turn_grace:
            reason += " | Turn grace: arm motion limit = 1 shoulder width"
        pairs = wrist_comparison_details(check)
        detail = f"{name.replace('_', ' ').title()} — {reason}\n{segment_details(check)}"
        if pairs:
            detail += f"\n{pairs}"
        detail += f"\nVisibility: {joint.visibility} · Presence: {joint.presence} · Fused: {joint.fused_position}\nFusion: {json.dumps(joint.fusion, sort_keys=True)}"
        self.joint_detail.configure(text=detail)

    def draw_wireframe(self):
        self.canvas.delete("all")
        frame = self.frames[self.index]
        canvas_width, canvas_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(canvas_width / self.width, canvas_height / self.height)
        offset_x = (canvas_width - self.width * scale) / 2
        offset_y = (canvas_height - self.height * scale) / 2
        def canvas_point(point):
            return offset_x + point[0] * scale, offset_y + point[1] * scale

        if self.single_average and frame.label != "good" and not frame.calibrating:
            if frame.last_good_center is not None:
                x, y = canvas_point(frame.last_good_center)
                self.canvas.create_oval(x-7, y-7, x+7, y+7, fill="#ff6464", outline="")
            return

        points = {
            name: canvas_point(point)
            for name, joint in frame.joints.items()
            if (point := (joint.position if self.single_average and frame.calibrating else joint.drawn_position)) is not None
        }
        if not points:
            self.canvas.create_text(
                canvas_width / 2, canvas_height / 2, fill="#ccd9e3",
                text="Calibration · no pose in this frame"
                if self.single_average and frame.calibrating else "No pose in this frame",
            )
        for a, b in BONES:
            if a in points and b in points:
                self.canvas.create_line(*points[a], *points[b], fill="#eb9ddd" if self.single_average and frame.calibrating else "#73889c", width=2)
        for name, (x, y) in points.items():
            joint = frame.joints[name]
            radius = 5 if joint.rejected or joint.accepted_short else 3
            color = "#facc15" if joint.accepted_short else "#65aaff" if joint.rejected else "#e1edf7"
            if self.single_average and frame.calibrating:
                color = "#eb9ddd"
            self.canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline="")
            if joint.rejected and not (self.single_average and frame.calibrating):
                self.canvas.create_text(x+8, y-8, anchor="sw", fill=color, text=name.replace("_", " "))

        if self.single_average and frame.calibrating:
            return

        if self.show_averages.get():
            for joint in frame.joints.values():
                if joint.average is None:
                    continue
                x, y = canvas_point(joint.average)
                self.canvas.create_rectangle(x-5, y-5, x+5, y+5, outline="#53df9a", width=2)

        if self.show_short_averages.get():
            for joint in frame.joints.values():
                if joint.short_average is None:
                    continue
                x, y = canvas_point(joint.short_average)
                self.canvas.create_polygon(
                    x, y-7, x+7, y, x, y+7, x-7, y, fill="", outline="#c084fc", width=2,
                )

        if self.show_fused.get():
            fused = {name: canvas_point(joint.fused_position) for name, joint in frame.joints.items()
                     if joint.fused_position is not None}
            for a, b in BONES:
                if a in fused and b in fused:
                    self.canvas.create_line(*fused[a], *fused[b], fill="#35e5ee", width=3)
            for x, y in fused.values():
                self.canvas.create_oval(x-4, y-4, x+4, y+4, outline="#35e5ee", width=2)
        if self.show_predictions.get():
            for joint in frame.joints.values():
                point = joint.check.predicted_position if joint.check else None
                if point is None:
                    continue
                x, y = canvas_point(point)
                self.canvas.create_line(x-7, y, x+7, y, fill="#ffba52", width=2)
                self.canvas.create_line(x, y-7, x, y+7, fill="#ffba52", width=2)

        if self.show_raw_jumps.get():
            for name, joint in frame.joints.items():
                if joint.position is None:
                    continue
                x, y = canvas_point(joint.position)
                if joint.accepted_short:
                    self.canvas.create_oval(x-5, y-5, x+5, y+5, fill="#c084fc", outline="")
                    continue
                if not joint.rejected:
                    continue
                color = "#ff6464"
                self.canvas.create_oval(x-7, y-7, x+7, y+7, outline=color, width=2)
                self.canvas.create_text(
                    x+8, y+8, anchor="nw", fill=color, text=f"{name.replace('_', ' ')} (raw)",
                )

    def pause(self):
        if self.started_at is not None:
            self.playhead = min(self.timestamps[-1], time.monotonic() - self.started_at)
            self.started_at = None
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def toggle(self, event=None):
        if self.started_at is not None:
            self.pause()
        else:
            if self.index == len(self.frames) - 1:
                self.playhead = self.timestamps[0]
            self.started_at = time.monotonic() - self.playhead
            self.play_button.configure(text="Pause")
            self.tick()
        return "break"

    def tick(self):
        self.timer = None
        elapsed = time.monotonic() - self.started_at
        index = max(0, bisect_right(self.timestamps, elapsed) - 1)
        self.timeline_position.set(min(self.timestamps[-1], elapsed))
        if index != self.index:
            self.show_frame(index)
        if index == len(self.frames) - 1:
            self.pause()
        else:
            delay = self.timestamps[index + 1] - (time.monotonic() - self.started_at)
            self.timer = self.root.after(max(1, math.ceil(delay * 1000)), self.tick)

    def seek_on_trough(self, event):
        if self.timeline.identify(event.x, event.y) == "trough":
            self.seek(self.timeline.get(event.x, event.y))
            return "break"

    def seek(self, value):
        elapsed = min(self.timestamps[-1], max(self.timestamps[0], float(value)))
        was_playing = self.started_at is not None
        self.pause()
        self.playhead = elapsed
        self.timeline_position.set(elapsed)
        self.show_frame(bisect_right(self.timestamps, elapsed) - 1)
        if was_playing and elapsed < self.timestamps[-1]:
            self.started_at = time.monotonic() - elapsed
            self.play_button.configure(text="Pause")
            self.tick()

    def go_to_start(self, event=None):
        self.go_to_frame(0)
        return "break"

    def jump_to_tracking(self):
        if self.first_tracking_frame is not None:
            self.go_to_frame(self.first_tracking_frame)

    def step(self, direction):
        self.go_to_frame(min(len(self.frames) - 1, max(0, self.index + direction)))
        return "break"

    def go_to_frame(self, index):
        self.pause()
        self.playhead = self.timestamps[index]
        self.timeline_position.set(self.playhead)
        self.show_frame(index)


def main():
    import tkinter as tk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--width", type=int, default=640, help="original camera width in pixels")
    parser.add_argument("--height", type=int, default=480, help="original camera height in pixels")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reprocess", action="store_true", help="re-run the current tracker before opening the player")
    mode.add_argument("--save-reprocessed", type=Path, metavar="CSV",
                      help="write the current tracker's results to a new CSV and exit")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("Camera dimensions must be positive.")
    try:
        acceleration = AccelerationRecording()
        if args.reprocess or args.save_reprocessed is not None:
            from replay_reprocess import reprocess_recording

            if args.save_reprocessed is not None:
                output = reprocess_recording(args.csv_file, args.save_reprocessed, args.width, args.height)
                print(f"Saved reprocessed recording to {output}")
                return
            with TemporaryDirectory() as directory:
                output = reprocess_recording(args.csv_file, Path(directory) / "reprocessed.csv", args.width, args.height)
                frames = load_frames(output, acceleration=acceleration)
        else:
            frames = load_frames(args.csv_file, acceleration=acceleration)
        estimate_arm_velocity(frames)
        root = tk.Tk()
    except (OSError, ValueError, tk.TclError) as exc:
        parser.exit(1, f"{exc}\n")
    source = "Reprocessed" if args.reprocess else "Recorded"
    root.title(f"Wireframe replay — {source} — {args.csv_file.name}")
    imu_series = acceleration.series()
    WireframePlayer(root, frames, args.width, args.height, imu_series=imu_series,
                    imu_phases=acceleration.phases(imu_series))
    root.update_idletasks()
    width = min(root.winfo_reqwidth(), root.winfo_screenwidth())
    height = min(root.winfo_reqheight(), root.winfo_screenheight())
    root.geometry(f"{width}x{height}")
    root.mainloop()


if __name__ == "__main__":
    main()
