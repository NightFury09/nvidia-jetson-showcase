"""Multi-person pose (YOLO11-pose on TensorRT) and the Robot Mirror solver.

Robot Mirror: the visitor's arms, torso and head drive a dual-arm robot. Keypoints
are lifted to 3-D with the RealSense depth, put into the visitor's own body frame,
and turned into joint angles for a 4-DOF arm (shoulder pitch / roll / yaw, elbow).
The robot is the visitor's *mirror image*: your right arm drives its left arm, so it
moves on the same side of the screen as you do.

Frames
  body frame (== three.js frame of the robot): x = its left, y = up, z = forward
  camera frame (RealSense): x right, y down, z away from camera
"""
import math
import os
import random
import time
from contextlib import contextmanager

import cv2
import numpy as np

# COCO keypoints
NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 5, 6, 7, 8, 9, 10, 11, 12
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
LIMB_COLORS = [(0, 185, 118), (0, 185, 118), (255, 170, 0), (255, 170, 0), (200, 80, 220),
               (200, 80, 220), (200, 80, 220), (200, 80, 220), (0, 200, 255), (0, 200, 255),
               (60, 120, 255), (60, 120, 255), (230, 230, 230), (230, 230, 230), (230, 230, 230),
               (230, 230, 230)]
KP_CONF = 0.45


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class PoseEngine:
    def __init__(self, prof, models_dir):
        self.name = prof["pose_model"]
        self.imgsz = int(prof["pose_imgsz"])
        self.dir = models_dir
        self.model = None
        self.half = False
        self.backend = ""
        self.ms = 0.0

    def engine_path(self):
        return os.path.join(self.dir, f"{self.name}-{self.imgsz}.engine")

    def build(self):
        """Download weights and export a TensorRT FP16 engine for THIS GPU (one-off)."""
        from ultralytics import YOLO
        os.makedirs(self.dir, exist_ok=True)
        if os.path.exists(self.engine_path()):
            return self.engine_path()
        with _cwd(self.dir):
            pt = YOLO(f"{self.name}.pt")
            out = pt.export(format="engine", half=True, imgsz=self.imgsz, device=0, verbose=False)
            os.replace(os.path.abspath(out), self.engine_path())
        return self.engine_path()

    def load(self):
        from ultralytics import YOLO
        try:
            # Newer Ultralytics replays TensorRT engines from a captured CUDA graph; that capture
            # fails on JetPack 6 / TensorRT 10.3 (cudaErrorStreamCaptureInvalidated). Use the
            # plain enqueue path instead -- it costs ~50 us per frame.
            from ultralytics.nn.backends import tensorrt as _trt_backend
            _trt_backend.TORCH_1_10 = False
        except ImportError:
            pass
        path = self.engine_path()
        try:
            if not os.path.exists(path):
                print(f"[pose] building TensorRT engine for {self.name} (first run, a few minutes)", flush=True)
                self.build()
            self.model = YOLO(path, task="pose")
            self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, verbose=False)
            self.backend = "TensorRT FP16"
        except Exception as e:  # noqa: BLE001
            # e.g. a TensorRT version Ultralytics can't export with (JetPack 7.x): run the
            # PyTorch model on the GPU instead -- still real-time on Thor / AGX.
            print(f"[pose] TensorRT unavailable ({e}); using PyTorch FP16 on the GPU", flush=True)
            with _cwd(self.dir):
                self.model = YOLO(f"{self.name}.pt")
            self.half = True
            self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, device=0,
                               half=True, verbose=False)
            self.backend = "PyTorch FP16"
        print(f"[pose] {self.name} {self.backend} ready", flush=True)

    def infer(self, bgr):
        t = time.time()
        kw = {"device": 0, "half": True} if self.half else {}
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=0.4, verbose=False, **kw)[0]
        self.ms = (time.time() - t) * 1000
        people = []
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return people
        kps = r.keypoints.data.cpu().numpy()          # N x 17 x 3
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        for kp, b, s in zip(kps, boxes, scores):
            people.append({"kp": kp, "box": b, "score": float(s)})
        return people


def draw_people(img, people, mirror, highlight=None):
    """Draw skeletons onto the (already mirrored if `mirror`) display image."""
    w = img.shape[1]

    def P(kp, i):
        x, y = kp[i, 0], kp[i, 1]
        return (int(w - 1 - x) if mirror else int(x), int(y))

    for n, p in enumerate(people):
        kp = p["kp"]
        thick = 5 if n == highlight else 3
        for (a, b), col in zip(SKELETON, LIMB_COLORS):
            if kp[a, 2] > KP_CONF and kp[b, 2] > KP_CONF:
                cv2.line(img, P(kp, a), P(kp, b), col, thick, cv2.LINE_AA)
        for i in range(17):
            if kp[i, 2] > KP_CONF:
                cv2.circle(img, P(kp, i), 4 if n != highlight else 6, (255, 255, 255), -1, cv2.LINE_AA)


# --------------------------------------------------------------------------- robot
LKNEE, RKNEE, LANK, RANK = 13, 14, 15, 16
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"]
LEG_JOINTS = ["hip_pitch", "hip_roll", "knee"]
FINGER_JOINTS = ["thumb", "index", "middle", "ring", "pinky"]
JOINT_NAMES = (["torso_yaw", "head_yaw", "head_pitch"]
               + [f"left_{j}" for j in ARM_JOINTS] + [f"right_{j}" for j in ARM_JOINTS]
               + [f"left_{j}" for j in LEG_JOINTS] + [f"right_{j}" for j in LEG_JOINTS]
               + [f"left_{j}" for j in FINGER_JOINTS] + [f"right_{j}" for j in FINGER_JOINTS])
FINGER_MAX = 1.5                       # rad of curl for a closed fist
LIMITS = {"shoulder_pitch": (-1.0, 3.1), "shoulder_roll": (-0.3, 2.6),
          "shoulder_yaw": (-1.6, 1.6), "elbow": (0.0, 2.5),
          "hip_pitch": (-0.6, 1.9), "hip_roll": (-0.3, 0.9), "knee": (0.0, 2.2),
          "torso_yaw": (-0.8, 0.8), "head_yaw": (-1.0, 1.0), "head_pitch": (-0.5, 0.5),
          **{f: (0.0, FINGER_MAX) for f in FINGER_JOINTS}}

# Robot dimensions (metres) -- shared with the browser (/robot.json) and the URDF.
DIMS = {"shoulder_width": 0.44, "upper_arm": 0.30, "forearm": 0.25, "torso_height": 0.55,
        "neck": 0.10, "head": 0.20, "hip_width": 0.20, "thigh": 0.36, "shin": 0.34,
        "foot": 0.20, "palm": 0.08, "finger": 0.065, "base_height": 0.76}


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def arm_fk(pitch, roll, yaw, elbow):
    """Unit directions (upper arm, forearm) for a LEFT arm in the body frame.
    pitch>0 swings forward, roll>0 swings outward, elbow>0 bends forward."""
    R = _rx(-pitch) @ _rz(roll)
    up = R @ np.array([0, -1.0, 0])
    fore = R @ _ry(yaw) @ np.array([0, -math.cos(elbow), math.sin(elbow)])
    return up, fore


def _blend(new, old, w):
    return old + w * (new - old)


def arm_ik(u, f, prev):
    """Inverse of arm_fk. u, f: unit upper-arm / forearm vectors (left-arm convention).

    Near the two singularities the angle is ill-defined and noise swings it wildly, so
    it is faded towards its previous value instead of switched hard:
      * pitch, when the upper arm points straight out sideways (no forward/up component)
      * shoulder yaw (upper-arm twist), when the elbow is nearly straight
    """
    pitch_p, roll_p, yaw_p, _ = prev
    roll = math.asin(float(np.clip(u[0], -1, 1)))
    horiz = math.hypot(u[1], u[2])
    pitch_raw = math.atan2(u[2], -u[1])
    pitch_raw = pitch_p + _wrap(pitch_raw - pitch_p)
    pitch = _blend(pitch_raw, pitch_p, float(np.clip((horiz - 0.15) / 0.35, 0, 1)))
    R = _rx(-pitch) @ _rz(roll)
    fl = R.T @ f
    elbow = math.acos(float(np.clip(-fl[1], -1, 1)))
    yaw_raw = yaw_p + _wrap(math.atan2(fl[0], fl[2]) - yaw_p)
    w = float(np.clip((math.sin(elbow) - 0.3) / 0.4, 0, 1))
    yaw = _blend(yaw_raw, yaw_p * 0.97, w)
    return [pitch, roll, yaw, elbow]


def leg_ik(u, f):
    """u, f: unit thigh / shin vectors (left-leg convention, outward = +x)."""
    roll = math.asin(float(np.clip(u[0], -1, 1)))
    pitch = math.atan2(u[2], -u[1])
    knee = math.acos(float(np.clip(np.dot(u, f), -1, 1)))
    return [pitch, roll, knee]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp(name, v):
    key = name.replace("left_", "").replace("right_", "")
    lo, hi = LIMITS[key]
    return min(hi, max(lo, v))


class OneEuro:
    """Low-lag smoothing: steady when you hold still, quick when you move."""

    def __init__(self, min_cutoff=1.0, beta=0.5, dcutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, dcutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def reset(self):
        self.x = None

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0 * x, t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        dx = (x - self.x) / dt
        self.dx = self.dx + self._a(self.dc, dt) * (dx - self.dx)
        cut = self.mc + self.beta * np.abs(self.dx)
        self.x = self.x + self._a(cut, dt) * (x - self.x)
        return self.x


# per-joint smoothing: (min_cutoff Hz, beta, deadband rad, max speed rad/s)
TUNE = {"torso_yaw": (0.4, 0.3, 0.035, 2.5), "head_yaw": (0.8, 0.4, 0.03, 4.0),
        "head_pitch": (0.6, 0.3, 0.03, 3.0), "arm": (1.2, 0.8, 0.02, 7.0),
        "leg": (0.6, 0.3, 0.03, 5.0), "finger": (1.5, 0.5, 0.04, 9.0)}


def _tune(name):
    key = name.replace("left_", "").replace("right_", "")
    if key in ARM_JOINTS:
        return TUNE["arm"]
    if key in LEG_JOINTS:
        return TUNE["leg"]
    if key in FINGER_JOINTS:
        return TUNE["finger"]
    return TUNE[key]


class MirrorSolver:
    """Turns the nearest person's keypoints (+ depth, + finger curls) into robot joints."""
    LOCK_LOST_S = 0.8          # keep mirroring the same person through short dropouts
    HOLD_S = 0.5               # hold a limb this long when its keypoints vanish, then relax

    def __init__(self):
        self.q = {n: 0.0 for n in JOINT_NAMES}
        self.filters = {n: OneEuro(*_tune(n)[:2]) for n in JOINT_NAMES}
        self.kp_filter = OneEuro(1.5, 0.05)        # image-space keypoint smoothing (pixels)
        self.z_filter = OneEuro(1.0, 0.2)          # per-keypoint depth smoothing (metres)
        self.last_seen = {n: 0.0 for n in JOINT_NAMES}
        self.target = None          # index into the current people list
        self.lock_box = None
        self.lock_t = 0.0
        self.tracking = False
        self.used_depth = False
        self.legs_visible = False
        self.kp = None              # smoothed keypoints of the mirrored person
        self.z0, self.z0_t = None, 0.0   # filtered chest distance
        self._t = time.time()

    # ------------------------------------------------------------- who to mirror
    @staticmethod
    def _iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / area if area > 0 else 0.0

    def pick(self, people, frame):
        now = time.time()
        ok = []
        for i, p in enumerate(people):
            kp = p["kp"]
            if kp[LSH, 2] < KP_CONF or kp[RSH, 2] < KP_CONF:
                continue
            if abs(kp[LSH, 0] - kp[RSH, 0]) < 22:       # too far away to mirror well
                continue
            ok.append(i)
        if not ok:
            return None
        # stick with the person we were mirroring
        if self.lock_box is not None and now - self.lock_t < self.LOCK_LOST_S:
            best = max(ok, key=lambda i: self._iou(people[i]["box"], self.lock_box))
            if self._iou(people[best]["box"], self.lock_box) > 0.25:
                return best
        # otherwise the nearest one (depth), or the biggest when there is no depth
        def key(i):
            kp = people[i]["kp"]
            mid = ((kp[LSH, 0] + kp[RSH, 0]) / 2, (kp[LSH, 1] + kp[RSH, 1]) / 2)
            z = frame.point(*mid, win=5)
            return -z[2] if z is not None else abs(kp[LSH, 0] - kp[RSH, 0]) / 1000.0
        best = max(ok, key=key)
        self.kp_filter.reset()
        self.z_filter.reset()
        self.z0 = None
        return best

    # -------------------------------------------------------------------- update
    def _relax(self, now, names=None):
        for n in names or self.q:
            if now - self.last_seen[n] > self.HOLD_S:
                target = 0.25 * FINGER_MAX if n.split("_")[-1] in FINGER_JOINTS else 0.0
                self.q[n] += (target - self.q[n]) * 0.06
                self.filters[n].reset()

    def update(self, people, frame, finger_curls=None):
        now = time.time()
        idx = self.pick(people, frame)
        self.target = idx
        if idx is None:
            self.tracking = False
            self.kp = None
            self._relax(now)
            return self.q
        self.tracking = True
        self.lock_box, self.lock_t = people[idx]["box"].copy(), now

        raw_kp = people[idx]["kp"]
        conf = raw_kp[:, 2]
        xy = self.kp_filter(raw_kp[:, :2].astype(np.float64), now)
        if self.kp is not None:                      # don't let a low-confidence point jump
            low = conf < KP_CONF
            xy[low] = self.kp[low, :2]
        self.kp = np.column_stack([xy, conf])

        # ---- lift to 3-D with depth, rejecting outliers
        fx = frame.intr[0] if frame.intr else 600.0
        cx, cy = (frame.intr[2], frame.intr[3]) if frame.intr else (frame.bgr.shape[1] / 2, frame.bgr.shape[0] / 2)
        # Reference distance = the chest, not the shoulders: shoulder keypoints sit on the
        # body outline, so their depth often hits the wall behind the visitor.
        msh = (xy[LSH] + xy[RSH]) / 2
        sw = float(np.linalg.norm(xy[LSH] - xy[RSH]))
        chest_xy = ((xy[LHIP] + xy[RHIP]) / 2 * 0.3 + msh * 0.7) if conf[LHIP] > KP_CONF and conf[RHIP] > KP_CONF \
            else msh + np.array([0.0, 0.35 * sw])
        chest = frame.point(chest_xy[0], chest_xy[1], win=max(4, int(sw * 0.12)))
        if chest is not None and (self.z0 is None or abs(chest[2] - self.z0) < 0.5 or now - self.z0_t > 0.5):
            self.z0 = chest[2] if self.z0 is None else self.z0 + 0.35 * (chest[2] - self.z0)
            self.z0_t = now
        self.used_depth = self.z0 is not None and now - self.z0_t < 1.0
        z0 = self.z0 if self.used_depth else 2.0
        z = np.full(17, z0)
        if self.used_depth:
            for i in range(17):
                if conf[i] < KP_CONF:
                    continue
                u, v = xy[i]
                if i in (LSH, RSH):                 # step 15 % inwards, off the silhouette edge
                    u, v = (u, v) + (msh - (u, v)) * 0.3
                p = frame.point(u, v, win=3)
                if p is not None:
                    # a hand can be ~0.7 m in front of the shoulders, never far behind them;
                    # anything else is depth leaking past the limb onto the background
                    d = p[2] - z0
                    z[i] = z0 + (d if -0.75 < d < 0.3 else 0.0)
            z = self.z_filter(z, now)
        pts = {i: np.array([(xy[i, 0] - cx) * z[i] / fx, (xy[i, 1] - cy) * z[i] / fx, z[i]])
               for i in range(17) if conf[i] >= KP_CONF}

        # ---- body frame from shoulders (+ hips when visible), in camera coords
        X = _unit(pts[LSH] - pts[RSH])                         # person's left
        mid_sh = (pts[LSH] + pts[RSH]) / 2
        hips = LHIP in pts and RHIP in pts
        up0 = _unit(mid_sh - (pts[LHIP] + pts[RHIP]) / 2) if hips else np.array([0, -1.0, 0])
        Y = _unit(up0 - np.dot(up0, X) * X)
        Z = np.cross(X, Y)                                     # person's forward (towards camera)
        B = np.stack([X, Y, Z])                                # camera -> body

        raw = {}
        raw["torso_yaw"] = -0.8 * math.atan2(float(X[2]), float(X[0]))   # mirror turns the other way
        if NOSE in pts and (LEAR in pts or REAR in pts):
            ears = [pts[i] for i in (LEAR, REAR) if i in pts]
            d = B @ (pts[NOSE] - sum(ears) / len(ears))
            raw["head_yaw"] = -math.atan2(float(d[0]), 0.09)
            raw["head_pitch"] = math.atan2(float(-d[1]), 0.12) * 0.7

        # arms: person's RIGHT arm drives robot's LEFT arm (mirror), and vice versa
        for p_side, r_side, s in (("right", "left", -1), ("left", "right", 1)):
            shi, eli, wri = (RSH, REL, RWR) if p_side == "right" else (LSH, LEL, LWR)
            if shi not in pts or eli not in pts:
                continue
            u = B @ _unit(pts[eli] - pts[shi])
            f = B @ _unit(pts[wri] - pts[eli]) if wri in pts else u.copy()
            u[0] *= s
            f[0] *= s
            prev = [self.q[f"{r_side}_{j}"] for j in ARM_JOINTS]
            for j, v in zip(ARM_JOINTS, arm_ik(_unit(u), _unit(f), prev)):
                raw[f"{r_side}_{j}"] = v

        # legs (only when the camera sees knees)
        self.legs_visible = False
        for p_side, r_side, s in (("right", "left", -1), ("left", "right", 1)):
            hi, ki, ai = (RHIP, RKNEE, RANK) if p_side == "right" else (LHIP, LKNEE, LANK)
            if hi not in pts or ki not in pts:
                continue
            self.legs_visible = True
            u = B @ _unit(pts[ki] - pts[hi])
            f = B @ _unit(pts[ai] - pts[ki]) if ai in pts else u.copy()
            u[0] *= s
            f[0] *= s
            for j, v in zip(LEG_JOINTS, leg_ik(_unit(u), _unit(f))):
                raw[f"{r_side}_{j}"] = v

        # fingers: person's right hand -> robot's left hand
        if finger_curls:
            for p_side, r_side in (("right", "left"), ("left", "right")):
                for fname, c in finger_curls.get(p_side, {}).items():
                    raw[f"{r_side}_{fname}"] = c * FINGER_MAX

        dt = max(1e-3, now - self._t)
        self._t = now
        for n, v in raw.items():
            mc, beta, dead, vmax = _tune(n)
            v = self.q[n] + _wrap(v - self.q[n])               # no 2*pi jumps into the filter
            v = float(self.filters[n](v, now))
            self.last_seen[n] = now
            step = v - self.q[n]
            if abs(step) < dead:                               # deadband: ignore ~1 degree shiver
                continue
            step -= math.copysign(dead, step) * 0.5            # ease out of the deadband, no jump
            step = max(-vmax * dt, min(vmax * dt, step))       # speed limit: no snapping
            self.q[n] = _clamp(n, self.q[n] + step)
        self._relax(now)
        return self.q


# --------------------------------------------------------------------- the game
POSES = [
    ("Touchdown!", {"pitch": 3.0, "roll": 0.15, "elbow": 0.1}, None),
    ("Airplane", {"pitch": 0.0, "roll": 1.55, "elbow": 0.05}, None),
    ("Zombie", {"pitch": 1.55, "roll": 0.05, "elbow": 0.05}, None),
    ("Strongman", {"pitch": 0.0, "roll": 1.5, "elbow": 1.55, "yaw": -1.55}, None),
    ("Wave hello", {"pitch": 0.0, "roll": 1.45, "elbow": 1.5, "yaw": -1.5},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Point the way", {"pitch": 0.0, "roll": 1.55, "elbow": 0.05},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Superhero", {"pitch": 3.0, "roll": 0.2, "elbow": 0.05},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Hands on hips", {"pitch": -0.2, "roll": 0.7, "elbow": 1.7, "yaw": 1.2}, None),
    ("Robot arms", {"pitch": 0.1, "roll": 0.1, "elbow": 1.55}, None),
]
ROUND_S = 45.0
HOLD_S = 0.6


def _pose_joints(left, right):
    right = right if right is not None else left
    q = {}
    for side, spec in (("left", left), ("right", right)):
        for j, key in zip(ARM_JOINTS, ("pitch", "roll", "yaw", "elbow")):
            q[f"{side}_{j}"] = spec.get(key, 0.0)
    return q


class Challenge:
    """'Strike the Pose': match the ghost robot as many times as you can in 45 s."""

    def __init__(self):
        self.active = False
        self.score = 0
        self.best = []            # [(score, when)]
        self.total_matches = 0
        self.target = None
        self.target_name = ""
        self.match = 0.0
        self.t_end = 0.0
        self._hold_since = None
        self.flash_until = 0.0

    def start(self):
        self.active, self.score = True, 0
        self.t_end = time.time() + ROUND_S
        self._next()

    def _next(self):
        name, left, right = random.choice([p for p in POSES if p[0] != self.target_name])
        if right is not None and random.random() < 0.5:   # one-armed poses: either side
            left, right = right, left
        self.target_name, self.target = name, _pose_joints(left, right)
        self._hold_since = None

    @staticmethod
    def similarity(q, target):
        """0..1, how well q matches target, compared on limb directions (no angle wrap issues)."""
        sims = []
        for side in ("left", "right"):
            a = arm_fk(*[q[f"{side}_{j}"] for j in ARM_JOINTS])
            b = arm_fk(*[target[f"{side}_{j}"] for j in ARM_JOINTS])
            sims += [float(np.dot(a[0], b[0])), float(np.dot(a[1], b[1]))]
        return min(1.0, max(0.0, (min(sims) - 0.55) / 0.40))   # cos>=0.95 everywhere -> 1.0

    def update(self, q, tracking):
        if not self.active:
            return
        now = time.time()
        if now >= self.t_end:
            self.active = False
            self.best = sorted(self.best + [(self.score, time.strftime("%H:%M"))], reverse=True)[:5]
            return
        self.match = self.similarity(q, self.target) if tracking else 0.0
        if self.match >= 0.99:
            self._hold_since = self._hold_since or now
            if now - self._hold_since >= HOLD_S:
                self.score += 1
                self.total_matches += 1
                self.flash_until = now + 0.8
                self._next()
        else:
            self._hold_since = None

    def state(self):
        now = time.time()
        return {"active": self.active, "score": self.score, "pose": self.target_name,
                "target": self.target if self.active else None,
                "match": round(self.match, 2), "left": max(0, round(self.t_end - now, 1)),
                "flash": now < self.flash_until, "best": self.best,
                "total": self.total_matches}
