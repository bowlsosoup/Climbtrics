"""Offline coaching summary using the live condition rules, without audio."""
from conditions import ConditionDetector
from pose_layout import BODY_JOINTS

CATEGORIES = {
    "Arm efficiency": ({"extend_arms"}, ()),
    "Leg-driven movement": ({"pull_before_push", "repeated_pull_before_push"}, ("left_forearm", "left_calf")),
    "Reach technique": ({"Drop right knee", "Drop left knee"}, ("left_forearm", "right_forearm")),
    "Weight placement": ({"Shift weight left", "Shift weight right"}, ("left_calf", "right_calf")),
}


def build_report(recording):
    detector = ConditionDetector(feedback_enabled=False)
    categories = {name: {"category": name, "assessed_seconds": 0., "flagged_seconds": 0., "events": []}
                  for name in CATEGORIES}
    previous = None
    open_events = {}
    for index, frame in enumerate(recording.frames):
        now = frame.elapsed
        dt = min(.25, max(0., now - previous)) if previous is not None else 0.
        if previous is not None and now - previous > .25:
            detector = ConditionDetector(feedback_enabled=False)
            open_events.clear()
        previous = now
        # Exclude reconstructed and rejected joints from coaching judgments.
        valid = not frame.calibrating and frame.label == "good"
        points = [None] * 33
        for joint_index, name in BODY_JOINTS.items():
            joint = frame.joints.get(name)
            if joint is not None and not joint.rejected:
                points[joint_index] = joint.drawn_position
        required = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26)
        valid = valid and all(points[i] is not None for i in required)
        emg = recording.extra[index]["emg"]
        results = detector.evaluate(points if valid else None, {}, emg, now)
        active = {item["id"]: item["message"] for item in results["active_conditions"]}
        for name, (ids, sensors) in CATEGORIES.items():
            category = categories[name]
            assessed = valid and all(emg.get(limb) is not None for limb in sensors)
            if assessed:
                category["assessed_seconds"] += dt
            flags = ids.intersection(active) if assessed else set()
            if flags:
                category["flagged_seconds"] += dt
            for condition in ids:
                key = (name, condition)
                if condition not in flags:
                    open_events.pop(key, None)
                    continue
                if key not in open_events:
                    event = {"start": now, "end": now, "instruction": active[condition]}
                    category["events"].append(event); open_events[key] = event
                open_events[key]["end"] = now
    improvements, strengths, unassessed = [], [], []
    for category in categories.values():
        seconds = category["assessed_seconds"]
        if seconds < 5:
            category["detail"] = "Not enough reliable pose/sensor data (at least 5 seconds required)."
            unassessed.append(category)
        elif category["events"]:
            category["detail"] = f'{len(category["events"])} cue episodes; {category["flagged_seconds"]:.1f}s flagged in {seconds:.1f}s assessed.'
            improvements.append(category)
        else:
            category["detail"] = f'No matching coaching warning observed during {seconds:.1f}s of assessable movement. This is limited evidence, not a technique score.'
            strengths.append(category)
    unassessed.append({"category": "Balance / barn door", "detail": "Requires synchronized waist rotation; embedded replay acceleration alone is insufficient."})
    return {"improvements": improvements, "strengths": strengths, "unassessed": unassessed,
            "note": "Rule-based review, not a climbing grade. Strengths mean no matching warning observed. Calibration, lost tracking, rejected joints and missing sensors are excluded. Leg-driven rules currently use the left arm and calf."}
