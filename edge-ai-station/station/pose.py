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
        if not os.path.exists(path):
            print(f"[pose] building TensorRT engine for {self.name} (first run, a few minutes)", flush=True)
            self.build()
        self.model = YOLO(path, task="pose")
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, verbose=False)
        print(f"[pose] {self.name} TensorRT ready", flush=True)

    def infer(self, bgr):
        t = time.time()
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=0.4, verbose=False)[0]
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
ARM_JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"]
JOINT_NAMES = (["torso_yaw", "head_yaw", "head_pitch"]
               + [f"left_{j}" for j in ARM_JOINTS] + [f"right_{j}" for j in ARM_JOINTS])
LIMITS = {"shoulder_pitch": (-1.0, 3.1), "shoulder_roll": (-0.3, 2.6),
          "shoulder_yaw": (-1.6, 1.6), "elbow": (0.0, 2.5),
          "torso_yaw": (-0.9, 0.9), "head_yaw": (-1.0, 1.0), "head_pitch": (-0.5, 0.5)}

# Robot dimensions (metres) -- shared with the browser (/robot.json) and the URDF.
DIMS = {"shoulder_width": 0.44, "upper_arm": 0.30, "forearm": 0.27, "torso_height": 0.55,
        "neck": 0.10, "head": 0.20, "base_height": 0.75}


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


def arm_ik(u, f, prev):
    """Inverse of arm_fk. u, f: unit upper-arm / forearm vectors (left-arm convention)."""
    pitch_p, roll_p, yaw_p, _ = prev
    roll = math.asin(float(np.clip(u[0], -1, 1)))
    horiz = math.hypot(u[1], u[2])
    pitch = math.atan2(u[2], -u[1]) if horiz > 0.2 else pitch_p   # singular when arm is straight out sideways
    R = _rx(-pitch) @ _rz(roll)
    fl = R.T @ f
    elbow = math.acos(float(np.clip(-fl[1], -1, 1)))
    yaw = math.atan2(fl[0], fl[2]) if math.sin(elbow) > 0.3 else yaw_p * 0.9
    return [pitch, roll, yaw, elbow]


def _clamp(name, v):
    key = name.replace("left_", "").replace("right_", "")
    lo, hi = LIMITS[key]
    return min(hi, max(lo, v))


class OneEuro:
    """Low-lag smoothing so the robot is steady when you are, and quick when you move."""

    def __init__(self, min_cutoff=1.2, beta=0.6, dcutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, dcutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * math.pi * cut * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(1e-3, t - self.t)
        self.t = t
        dx = (x - self.x) / dt
        self.dx = self.dx + self._a(self.dc, dt) * (dx - self.dx)
        cut = self.mc + self.beta * abs(self.dx)
        self.x = self.x + self._a(cut, dt) * (x - self.x)
        return self.x


class MirrorSolver:
    def __init__(self):
        self.q = {n: 0.0 for n in JOINT_NAMES}
        self.filters = {n: OneEuro() for n in JOINT_NAMES}
        self.target = None          # index of the person being mirrored
        self.tracking = False
        self.used_depth = False

    @staticmethod
    def pick(people, frame):
        """Mirror the nearest person with both shoulders visible."""
        best, best_key = None, None
        for i, p in enumerate(people):
            kp = p["kp"]
            if kp[LSH, 2] < KP_CONF or kp[RSH, 2] < KP_CONF:
                continue
            width = abs(kp[LSH, 0] - kp[RSH, 0])
            mid = ((kp[LSH, 0] + kp[RSH, 0]) / 2, (kp[LSH, 1] + kp[RSH, 1]) / 2)
            z = frame.point(*mid, win=5) if frame.depth is not None else None
            key = -z[2] if z is not None else width / 1000.0   # nearer (or bigger) wins
            if best_key is None or key > best_key:
                best, best_key = i, key
        return best

    def update(self, people, frame):
        now = time.time()
        idx = self.pick(people, frame)
        self.target = idx
        if idx is None:
            self.tracking = False
            # drift gently back to a neutral stance
            for n in self.q:
                self.q[n] *= 0.92
            return self.q
        kp = people[idx]["kp"]
        self.tracking = True

        pts = {}
        sh_z = None
        for i in (LSH, RSH):
            p = frame.point(kp[i, 0], kp[i, 1], win=4)
            if p is not None:
                sh_z = p[2] if sh_z is None else (sh_z + p[2]) / 2
        self.used_depth = sh_z is not None
        fx = frame.intr[0] if frame.intr else 600.0
        cx, cy = (frame.intr[2], frame.intr[3]) if frame.intr else (frame.bgr.shape[1] / 2, frame.bgr.shape[0] / 2)
        z0 = sh_z or 2.0
        for i in range(17):
            if kp[i, 2] < KP_CONF:
                continue
            p = frame.point(kp[i, 0], kp[i, 1], win=3) if self.used_depth else None
            if p is None or abs(p[2] - z0) > 0.7:     # missing depth or hit the background
                p = np.array([(kp[i, 0] - cx) * z0 / fx, (kp[i, 1] - cy) * z0 / fx, z0], np.float32)
            pts[i] = p

        # body frame from shoulders (+ hips when visible), expressed in camera coords
        X = _unit(pts[LSH] - pts[RSH])                         # person's left
        mid_sh = (pts[LSH] + pts[RSH]) / 2
        if LHIP in pts and RHIP in pts:
            up0 = _unit(mid_sh - (pts[LHIP] + pts[RHIP]) / 2)
        else:
            up0 = np.array([0, -1.0, 0])
        Y = _unit(up0 - np.dot(up0, X) * X)
        Z = np.cross(X, Y)                                     # person's forward (towards camera)
        B = np.stack([X, Y, Z])                                # camera -> body

        raw = {}
        # torso yaw: how far the shoulder line is turned from facing the camera
        person_yaw = math.atan2(float(X[2]), float(X[0]))
        raw["torso_yaw"] = -person_yaw                          # mirror image turns the other way
        # head from nose vs ears (2-D, robust when close)
        if NOSE in pts and (LEAR in pts or REAR in pts):
            ears = [pts[i] for i in (LEAR, REAR) if i in pts]
            em = sum(ears) / len(ears)
            d = B @ (pts[NOSE] - em)
            raw["head_yaw"] = -math.atan2(float(d[0]), 0.09)
            raw["head_pitch"] = math.atan2(float(-d[1]), 0.12) * 0.8
        # arms: person's RIGHT arm drives robot's LEFT arm (mirror), and vice versa
        for person_side, robot_side, s in (("right", "left", -1), ("left", "right", 1)):
            sh, el, wr = (RSH, REL, RWR) if person_side == "right" else (LSH, LEL, LWR)
            if sh not in pts or el not in pts:
                continue
            u = B @ _unit(pts[el] - pts[sh])
            f = B @ _unit(pts[wr] - pts[el]) if wr in pts else u.copy()
            u[0] *= s          # make "outward" +x for both arms
            f[0] *= s
            prev = [self.q[f"{robot_side}_{j}"] for j in ARM_JOINTS]
            for j, v in zip(ARM_JOINTS, arm_ik(_unit(u), _unit(f), prev)):
                raw[f"{robot_side}_{j}"] = v

        for n, v in raw.items():
            self.q[n] = _clamp(n, self.filters[n](v, now))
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
