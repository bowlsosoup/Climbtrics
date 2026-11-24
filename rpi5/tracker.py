import sys
import numpy as np
import cv2
import hailo
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

from hailo_platform import VDevice, HailoSchedulingAlgorithm, FormatType

from hailo_apps.python.core.gstreamer.gstreamer_app import app_callback_class
from hailo_apps.python.core.common.buffer_utils import get_caps_from_pad, get_numpy_from_buffer
from hailo_apps.python.pipeline_apps.pose_estimation.pose_estimation_pipeline import GStreamerPoseEstimationApp

# default to the Pi camera
if "--input" not in sys.argv:
    sys.argv += ["--input", "rpi"]   # or "usb"

CONF_THRESH = 0.4
HEAD_IDX = {0, 1, 2, 3, 4}

HAND_HEF = "resources/models/hand_landmark_lite.hef"
HAND_PRESENCE_THRESH = 0.5
CROP_SCALE = 1.6     # crop size vs forearm length - tune if hands get cut off
DEBUG = False         # print presence scores + save first crops to /tmp

# hand model points we actually use
HM_WRIST, HM_MID_KNUCKLE = 0, 9

# hands: (wrist, elbow, slot for hand point)
HANDS = {"l_hand": (9, 7, 17), "r_hand": (10, 8, 18)}
# feet: (ankle, knee, slot) - still extended from the knee
FEET = {"l_foot": (15, 13, 19), "r_foot": (16, 14, 20)}
FOOT_EXTEND = 0.20

PAIRS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (9, 17), (10, 18), (15, 19), (16, 20),
]


# ---------- hand model ----------

class HandModel:
    def __init__(self, hef_path):
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        params.group_id = "SHARED"
        self.vdevice = VDevice(params)

        self.model = self.vdevice.create_infer_model(hef_path)
        self.model.set_batch_size(1)
        self.model.input().set_format_type(FormatType.UINT8)
        for out in self.model.outputs:
            out.set_format_type(FormatType.FLOAT32)
        self.configured = self.model.configure()

        self.in_h, self.in_w = self.model.input().shape[:2]
        self.outputs = {o.name: o.shape for o in self.model.outputs}
        print(f"[hand model] input {self.model.input().shape}, outputs {self.outputs}")

        self.lm63 = [n for n, s in self.outputs.items() if int(np.prod(s)) == 63]
        self.singles = [n for n, s in self.outputs.items() if int(np.prod(s)) == 1]
        # set this to the presence output's name once you see the debug print
        self.presence_name = None

    def run(self, img):
        bindings = self.configured.create_bindings()
        bindings.input().set_buffer(np.ascontiguousarray(img))
        bufs = {}
        for name, shape in self.outputs.items():
            bufs[name] = np.empty(shape, dtype=np.float32)
            bindings.output(name).set_buffer(bufs[name])
        self.configured.run([bindings], 1000)

        # image landmarks = the 63-output with big values (pixels), not the tiny meters one
        lm_name = max(self.lm63, key=lambda n: np.abs(bufs[n]).max())
        lm = bufs[lm_name].reshape(21, 3)[:, :2].copy()
        if np.abs(lm).max() <= 1.5:          # normalized 0..1 -> model pixels
            lm *= [self.in_w, self.in_h]

        singles = {n: float(bufs[n].ravel()[0]) for n in self.singles}
        if DEBUG:
            print("    singles:", {n: round(v, 2) for n, v in singles.items()})

        score = 1.0
        if self.presence_name in singles:
            score = singles[self.presence_name]
            if score < 0 or score > 1:
                score = 1 / (1 + np.exp(-score))
        return lm, score

# ---------- geometry ----------

def to_frame(p, bbox):
    return (p.x() * bbox.width() + bbox.xmin(),
            p.y() * bbox.height() + bbox.ymin())


def to_bbox(x, y, bbox):
    return ((x - bbox.xmin()) / bbox.width(),
            (y - bbox.ymin()) / bbox.height())


def hand_affine(w, e, S):
    """w, e: wrist/elbow in frame pixels. Returns crop->frame affine with the
    forearm pointing 'up' in the crop (how the hand model expects it)."""
    d = w - e
    forearm = np.linalg.norm(d)
    if forearm < 5:
        return None
    d = d / forearm
    r = np.array([-d[1], d[0]])
    side = max(forearm * CROP_SCALE, 48)
    c = w + d * side * 0.35
    k = side / S
    return np.array([
        [k * r[0], -k * d[0], c[0] - S / 2 * k * r[0] + S / 2 * k * d[0]],
        [k * r[1], -k * d[1], c[1] - S / 2 * k * r[1] + S / 2 * k * d[1]],
    ], dtype=np.float32)


def crop_to_frame(M, uv):
    return np.hstack([uv, np.ones((len(uv), 1))]) @ M.T


def signed_angle(a, b):
    """Angle from vector a to vector b in degrees, -180..180."""
    ang = np.degrees(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
    return (ang + 180) % 360 - 180


# ---------- callback ----------

class UserData(app_callback_class):
    def __init__(self):
        super().__init__()
        self.hand_model = HandModel(HAND_HEF)
        self.saved = 0
        self.warned = False


def app_callback(element, buffer, user_data):
    if buffer is None:
        return Gst.PadProbeReturn.OK

    fmt, fw, fh = get_caps_from_pad(element.get_static_pad("src"))
    frame = None
    if fmt is not None and fw is not None:
        frame = get_numpy_from_buffer(buffer, fmt, fw, fh)
    if frame is None and not user_data.warned:
        print("[warn] couldn't read frame pixels - hand model can't run")
        user_data.warned = True

    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)
    hm = user_data.hand_model

    for det in detections:
        if det.get_label() != "person":
            continue
        bbox = det.get_bbox()
        landmarks = det.get_objects_typed(hailo.HAILO_LANDMARKS)
        if not landmarks:
            continue
        pose = landmarks[0]
        points = pose.get_points()

        new_points = [
            hailo.HailoPoint(p.x(), p.y(), 0.0 if i in HEAD_IDX else p.confidence())
            for i, p in enumerate(points)
        ]
        new_points += [hailo.HailoPoint(0.0, 0.0, 0.0) for _ in range(4)]

        out = {}

        # ----- hands: hand model -> knuckle point + angle -----
        for name, (w_idx, e_idx, slot) in HANDS.items():
            w, e = points[w_idx], points[e_idx]
            if frame is None or w.confidence() < CONF_THRESH or e.confidence() < CONF_THRESH:
                continue
            wpx = np.array(to_frame(w, bbox)) * [fw, fh]
            epx = np.array(to_frame(e, bbox)) * [fw, fh]

            M = hand_affine(wpx, epx, hm.in_w)
            if M is None:
                continue
            crop = cv2.warpAffine(frame[:, :, :3], M, (hm.in_w, hm.in_h),
                                  flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            lm, score = hm.run(crop)

            if DEBUG:
                print(f"  {name} presence={score:.2f}")
                if user_data.saved < 6:
                    cv2.imwrite(f"/tmp/hand_crop_{user_data.saved}.png",
                                cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                    user_data.saved += 1
            if score < HAND_PRESENCE_THRESH:
                continue

            lm_px = crop_to_frame(M, lm[[HM_WRIST, HM_MID_KNUCKLE]])   # frame pixels
            hand_wrist, knuckle = lm_px[0], lm_px[1]

            # angle between forearm (elbow->wrist) and hand (wrist->middle knuckle)
            angle = signed_angle(wpx - epx, knuckle - hand_wrist)
            out[name + "_angle"] = round(float(angle), 1)

            kx, ky = knuckle[0] / fw, knuckle[1] / fh
            out[name] = (round(kx, 3), round(ky, 3))
            new_points[slot] = hailo.HailoPoint(*to_bbox(kx, ky, bbox), 1.0)

        # ----- feet: extended from knee -----
        for name, (a_idx, k_idx, slot) in FEET.items():
            a, kn = points[a_idx], points[k_idx]
            if a.confidence() < CONF_THRESH or kn.confidence() < CONF_THRESH:
                continue
            rx = a.x() + FOOT_EXTEND * (a.x() - kn.x())
            ry = a.y() + FOOT_EXTEND * (a.y() - kn.y())
            new_points[slot] = hailo.HailoPoint(rx, ry, 1.0)
            fx = rx * bbox.width() + bbox.xmin()
            fy = ry * bbox.height() + bbox.ymin()
            out[name] = (round(fx, 3), round(fy, 3))

        det.remove_object(pose)
        det.add_object(hailo.HailoLandmarks(pose.get_landmarks_type(), new_points,
                                            pose.get_threshold(), PAIRS))

        #print(out)

    return Gst.PadProbeReturn.OK


if __name__ == "__main__":
    user_data = UserData()
    app = GStreamerPoseEstimationApp(app_callback, user_data)

    it = app.pipeline.iterate_recurse()
    while True:
        res, el = it.next()
        if res != Gst.IteratorResult.OK:
            break
        factory = el.get_factory()
        if factory and factory.get_name() == "hailooverlay":
            el.set_property("landmark-point-radius", 8)

    app.run()