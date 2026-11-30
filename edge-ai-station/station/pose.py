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


class _LeanTRT:
    """Runs an Ultralytics YOLO-pose TensorRT engine directly, everything on the GPU.

    Ultralytics' predict() spends ~11 ms of a 21 ms frame on CPU pre/post-processing on
    Orin Nano (letterbox, tensor copies, NMS). Here the frame is uploaded once, letterboxed,
    inferred, confidence-filtered and NMS'd on the GPU; only the few detections come back.
    """

    def __init__(self, path, imgsz):
        import json
        import struct

        import tensorrt as trt
        import torch
        self.torch = torch
        with open(path, "rb") as f:
            raw = f.read()
        n = struct.unpack("<i", raw[:4])[0]                 # Ultralytics metadata header
        try:
            json.loads(raw[4:4 + n])
            blob = raw[4 + n:]
        except ValueError:
            blob = raw
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(blob)
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.size = imgsz
        dt = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            t = torch.empty(shape, dtype=dt[self.engine.get_tensor_dtype(name)], device="cuda")
            self.bufs[name] = t
            self.ctx.set_tensor_address(name, t.data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name

    def __call__(self, bgr, conf=0.4, iou=0.6):
        torch = self.torch
        import torch.nn.functional as F
        import torchvision
        h, w = bgr.shape[:2]
        s = self.size / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        with torch.cuda.stream(self.stream):
            x = torch.from_numpy(bgr).to("cuda", non_blocking=True)
            x = x.permute(2, 0, 1)[[2, 1, 0]].unsqueeze(0).float().div_(255)   # BGR->RGB, CHW
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
            inp = self.bufs[self.inp]
            inp.fill_(114 / 255)
            inp[:, :, top:top + nh, left:left + nw] = x.to(inp.dtype)
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            p = self.bufs[self.out][0].float().T                 # (N, 5 + 17*3)
            p = p[p[:, 4] > conf]
            if p.shape[0]:
                b = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
                keep = torchvision.ops.nms(b, p[:, 4], iou)[:20]
                p, b = p[keep], b[keep]
                b[:, [0, 2]] = (b[:, [0, 2]] - left) / s
                b[:, [1, 3]] = (b[:, [1, 3]] - top) / s
                k = p[:, 5:].reshape(-1, 17, 3).clone()
                k[..., 0] = (k[..., 0] - left) / s
                k[..., 1] = (k[..., 1] - top) / s
                out = (b.cpu().numpy(), p[:, 4].cpu().numpy(), k.cpu().numpy())
            else:
                out = None
        self.stream.synchronize()
        if out is None:
            return []
        boxes, scores, kps = out
        return [{"kp": k, "box": b, "score": float(sc)} for b, sc, k in zip(boxes, scores, kps)]


class PoseEngine:
    def __init__(self, prof, models_dir):
        self.name = prof["pose_model"]
        self.imgsz = int(prof["pose_imgsz"])
        self.dir = models_dir
        self.model = None
        self.lean = None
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
            try:                             # lean GPU-side runner (~2x less CPU per frame)
                self.lean = _LeanTRT(path, self.imgsz)
                self.lean(np.zeros((480, 640, 3), np.uint8))
                self.backend = "TensorRT FP16 (lean)"
            except Exception as e:  # noqa: BLE001
                print(f"[pose] lean runner unavailable ({e}); using Ultralytics", flush=True)
                self.lean = None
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
        if self.lean is not None:
            people = self.lean(bgr)
            self.ms = (time.time() - t) * 1000
            return people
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
WRIST_JOINTS = ["wrist_roll", "wrist_pitch"]
FINGER_JOINTS = ["thumb", "index", "middle", "ring", "pinky"]
HAND_JOINTS = FINGER_JOINTS + ["thumb_spread"]
JOINT_NAMES = (["torso_yaw", "head_yaw", "head_pitch"]
               + [f"left_{j}" for j in ARM_JOINTS + WRIST_JOINTS] + [f"right_{j}" for j in ARM_JOINTS + WRIST_JOINTS]
               + [f"left_{j}" for j in LEG_JOINTS] + [f"right_{j}" for j in LEG_JOINTS]
               + [f"left_{j}" for j in HAND_JOINTS] + [f"right_{j}" for j in HAND_JOINTS])
NEUTRAL = {"thumb_spread": 0.35, **{f: 0.37 for f in FINGER_JOINTS}}   # relaxed hand; others 0
FINGER_MAX = 1.5                       # rad of curl for a closed fist
LIMITS = {"shoulder_pitch": (-1.0, 3.1), "shoulder_roll": (-0.3, 2.6),
          "shoulder_yaw": (-1.6, 1.6), "elbow": (0.0, 2.5),
          "hip_pitch": (-0.6, 1.9), "hip_roll": (-0.3, 0.9), "knee": (0.0, 2.2),
          "torso_yaw": (-1.3, 1.3), "head_yaw": (-1.0, 1.0), "head_pitch": (-0.5, 0.5),
          "wrist_roll": (-2.4, 2.4), "wrist_pitch": (-1.0, 1.2), "thumb_spread": (0.0, 1.2),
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


def forearm_frame(pitch, roll, yaw, elbow):
    """Rotation of the (left-convention) forearm: at zero it hangs down (-y), palm facing
    the body (-x), thumb forward (+z)."""
    return _rx(-pitch) @ _rz(roll) @ _ry(yaw) @ _rx(-elbow)


def wrist_fk(roll, pitch):
    """Palm normal and finger direction in the forearm frame. roll turns the palm about the
    forearm axis (0 = palm facing the body); pitch>0 bends the hand towards the palm."""
    R = _ry(roll) @ _rz(-pitch)
    return R @ np.array([-1.0, 0, 0]), R @ np.array([0, -1.0, 0])


def wrist_ik(n, d, prev_roll):
    """Inverse of wrist_fk; n, d in the forearm frame. Roll is held when the palm normal
    lines up with the forearm (ill-defined)."""
    if math.hypot(n[0], n[2]) < 0.3:
        roll = prev_roll
    else:
        roll = prev_roll + _wrap(math.atan2(n[2], -n[0]) - prev_roll)
    h = _ry(-roll) @ d
    return [roll, math.atan2(-h[0], -h[1])]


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
TUNE = {"torso_yaw": (0.3, 0.3, 0.05, 2.5), "head_yaw": (0.7, 0.4, 0.035, 4.0),
        "head_pitch": (0.5, 0.3, 0.035, 3.0), "arm": (1.2, 0.8, 0.02, 7.0),
        "wrist": (0.8, 0.5, 0.04, 6.0), "leg": (0.6, 0.3, 0.03, 5.0),
        "finger": (1.0, 0.5, 0.05, 8.0)}


def _tune(name):
    key = name.replace("left_", "").replace("right_", "")
    if key in ARM_JOINTS:
        return TUNE["arm"]
    if key in LEG_JOINTS:
        return TUNE["leg"]
    if key in WRIST_JOINTS:
        return TUNE["wrist"]
    if key in HAND_JOINTS:
        return TUNE["finger"]
    return TUNE[key]


class MirrorSolver:
    """Turns the nearest person's keypoints (+ depth, + finger curls) into robot joints."""
    LOCK_LOST_S = 1.0          # keep mirroring the same person through short dropouts
    HOLD_S = 1.2               # hold a limb this long when its keypoints vanish, then ease back
    RELAX = 0.025              # fraction of the way back to neutral per frame (~1.5 s to settle)

    def __init__(self):
        self.q = {n: NEUTRAL.get(n.split("_", 1)[1], 0.0) for n in JOINT_NAMES}
        self.filters = {n: OneEuro(*_tune(n)[:2]) for n in JOINT_NAMES}
        self.kp_filter = OneEuro(1.5, 0.05)        # image-space keypoint smoothing (pixels)
        self.last_seen = {n: 0.0 for n in JOINT_NAMES}
        self.target = None          # index into the current people list
        self.lock_box = None
        self.lock_t = 0.0
        self.tracking = False
        self.used_depth = False
        self.legs_visible = False
        self.sideways = False
        self.kp = None              # smoothed keypoints of the mirrored person
        self.z0, self.z0_t = None, 0.0   # filtered chest distance
        self.sw3 = None             # this visitor's real shoulder width (m), learned while facing
        self.X_held = None          # last clean shoulder-line direction (torso turn)
        self.L = {}                 # this visitor's limb lengths (m), refined from depth
        self.debug = {}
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
        self.z0 = None
        self.sw3, self.L, self.X_held = None, {}, None
        return best

    # -------------------------------------------------------------------- update
    @staticmethod
    def _near_arm(pt, xy, conf, radius):
        """Is image point pt on (or right next to) either arm -- shoulder, elbow, wrist?"""
        for chain in ((LSH, LEL, LWR), (RSH, REL, RWR)):
            for a, b in zip(chain, chain[1:]):
                if conf[a] < KP_CONF or conf[b] < KP_CONF:
                    continue
                A, Bp = xy[a], xy[b]
                ab = Bp - A
                tt = float(np.clip(np.dot(pt - A, ab) / max(np.dot(ab, ab), 1e-6), 0, 1))
                if a != chain[0] or tt > 0.25:          # the shoulder end itself is allowed
                    if np.linalg.norm(A + tt * ab - pt) < radius:
                        return True
        return False

    @staticmethod
    def _chest_depth(frame, xy, win):
        """Chest distance: the FAR part of the depth in a window on the chest. An arm held in
        front of the chest is nearer; the chest is what's behind it."""
        if frame.depth is None:
            return None
        h, w = frame.depth.shape
        u, v = int(round(xy[0])), int(round(xy[1]))
        if not (0 <= u < w and 0 <= v < h):
            return None
        patch = frame.depth[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
        good = patch[(patch > 0.3) & (patch < 8.0)]
        if good.size < 8:
            return None
        near_body = good[good < np.percentile(good, 90) + 0.05]     # drop background leaks
        return float(np.percentile(near_body, 75)) if near_body.size else None

    def _limb_lengths(self, sw3):
        """Limb lengths for this visitor: anthropometric ratios to shoulder (joint-to-joint)
        width to start, then refined from clean depth measurements."""
        floor = {"upper": 0.72 * sw3, "fore": 0.6 * sw3, "thigh": 1.0 * sw3, "shin": 0.95 * sw3}
        for k, v in floor.items():
            if k not in self.L:
                self.L[k] = v
            self.L[k] = float(np.clip(self.L[k] * 0.9985, v, 1.6 * v))   # slow decay, sane range
        self.L["arm"] = self.L["upper"] + self.L["fore"]
        return self.L

    def _relax(self, now, names=None):
        for n in names or self.q:
            if now - self.last_seen[n] > self.HOLD_S:
                target = NEUTRAL.get(n.split("_", 1)[1], 0.0)
                self.q[n] += (target - self.q[n]) * self.RELAX
                self.filters[n].reset()

    def update(self, people, frame, hand_poses=None):
        now = time.time()
        h_img, w_img = frame.bgr.shape[:2]
        for p in people:                     # a keypoint off the image edge is a guess: drop it
            k = p["kp"]
            off = (k[:, 0] < 2) | (k[:, 0] > w_img - 3) | (k[:, 1] < 2) | (k[:, 1] > h_img - 3)
            k[off, 2] = 0.0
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

        # ---- 3-D lift ---------------------------------------------------------
        fx = frame.intr[0] if frame.intr else 600.0
        cx, cy = (frame.intr[2], frame.intr[3]) if frame.intr else (frame.bgr.shape[1] / 2, frame.bgr.shape[0] / 2)

        def P(u, v, zz):
            return np.array([(u - cx) * zz / fx, (v - cy) * zz / fx, zz])

        def ray(i):
            return np.array([(xy[i, 0] - cx) / fx, (xy[i, 1] - cy) / fx, 1.0])

        # Reference distance = the chest, not the shoulders: shoulder keypoints sit on the
        # body outline, so their depth often hits the wall behind the visitor.
        msh = (xy[LSH] + xy[RSH]) / 2
        sw_px = float(np.linalg.norm(xy[LSH] - xy[RSH]))
        hips_seen = conf[LHIP] > KP_CONF and conf[RHIP] > KP_CONF
        chest_xy = ((xy[LHIP] + xy[RHIP]) / 2 * 0.3 + msh * 0.7) if hips_seen else msh + np.array([0.0, 0.35 * sw_px])
        zc = self._chest_depth(frame, chest_xy, max(5, int(sw_px * 0.15)))
        if zc is not None and (self.z0 is None or abs(zc - self.z0) < 0.5 or now - self.z0_t > 0.5):
            self.z0 = zc if self.z0 is None else self.z0 + 0.35 * (zc - self.z0)
            self.z0_t = now
        # depth is "live" if the chest was measured recently; the distance itself is HELD for
        # as long as we track this visitor (an arm reaching at the camera covers the chest --
        # dropping to a default distance there would scale every limb wrongly)
        self.used_depth = self.z0 is not None and now - self.z0_t < 1.0
        z0 = self.z0 if self.z0 is not None else 2.0

        def meas_z(i, win=3):
            """Measured depth of keypoint i, or None when missing (e.g. a hand closer than the
            camera's ~0.5 m minimum range) or implausible (leaked onto the background)."""
            if not self.used_depth or conf[i] < KP_CONF:
                return None
            p = frame.point(xy[i, 0], xy[i, 1], win=win)
            if p is None or not (-0.9 < p[2] - z0 < 0.35):
                return None
            return float(p[2])

        # ---- shoulder line (torso turn). Depth is sampled 25 % in from each shoulder, on
        # the chest; the turn comes from where those samples really are in 3-D.
        X, yaw_src = None, "none"
        if self.used_depth:
            sl, sr = xy[LSH] + (msh - xy[LSH]) * 0.25, xy[RSH] + (msh - xy[RSH]) * 0.25
            arm_r = max(6.0, 0.07 * fx / z0)            # an arm is ~7 cm thick: its radius in px
            if self._near_arm(sl, xy, conf, arm_r) or self._near_arm(sr, xy, conf, arm_r):
                # an arm is in front of the chest sample: its depth would read as a big turn
                if self.X_held is not None:
                    X, yaw_src = self.X_held, "held (arm over chest)"
            else:
                pl, pr = frame.point(sl[0], sl[1], win=4), frame.point(sr[0], sr[1], win=4)
                if pl is not None and pr is not None and abs(pl[2] - z0) < 0.25 and abs(pr[2] - z0) < 0.25:
                    v = pl - pr
                    if np.linalg.norm(v[[0, 2]]) > 0.04:
                        X, yaw_src = _unit(v), "depth"
                        self.X_held = X
                elif self.X_held is not None:
                    X, yaw_src = self.X_held, "held (no clean depth)"
        sw_flat = sw_px * z0 / fx                          # shoulder width as seen, metres
        d2 = xy[LSH] - xy[RSH]
        # their real shoulder width = the widest it has looked (a turned body only looks
        # narrower); slow decay so a new visitor of a different size takes over
        if X is None or abs(X[2]) < 0.25:
            self.sw3 = float(np.clip(max(sw_flat, (self.sw3 or sw_flat) * 0.9985), 0.22, 0.6))
        sw3 = self.sw3 or float(np.clip(sw_flat, 0.3, 0.5))
        if X is None:                                      # no depth: turn from foreshortening
            ratio = float(np.clip(sw_flat / sw3, 0.0, 1.0))
            mag = math.acos(ratio) if ratio < 0.93 else 0.0
            sign = 1.0
            if conf[NOSE] > KP_CONF:                       # the face points the way they turned
                sign = 1.0 if xy[NOSE, 0] - msh[0] > 0 else -1.0
            X = np.array([math.cos(mag) * np.sign(d2[0] or 1.0), d2[1] / max(sw_px, 1.0) * math.cos(mag), sign * math.sin(mag)])
            X, yaw_src = _unit(X), "foreshortening"
        mid = P(msh[0], msh[1], z0)
        pts = {LSH: mid + X * sw3 / 2, RSH: mid - X * sw3 / 2}
        for i in (NOSE, LEYE, REYE, LEAR, REAR, LHIP, RHIP):
            if conf[i] >= KP_CONF:
                zi = meas_z(i)
                pts[i] = P(xy[i, 0], xy[i, 1], zi if zi is not None else z0)

        # ---- limbs: known-length lift. The joint lies on its camera ray at limb-length L
        # from its parent; that leaves two answers (nearer / farther). Depth picks one; with
        # no usable depth, nearer -- people reach towards the camera, not behind themselves.
        L = self._limb_lengths(sw3)
        dbg = {}

        def lift(parent, i, length, key):
            r = ray(i)
            # the limb's length as it appears in the image plane (at the parent's distance);
            # a limb in that plane shows its true length, so the longest view is the real one
            planar = float(np.linalg.norm(P(xy[i, 0], xy[i, 1], parent[2]) - parent))
            if key in self.L and planar > self.L[key]:
                self.L[key] = min(planar, self.L[key] * 1.15)
                length = self.L[key]
            rr, ra, c = r @ r, r @ parent, parent @ parent - length * length
            disc = ra * ra - rr * c
            zm = meas_z(i)
            if disc <= 0:                                  # looks longer than L: L too short
                t = ra / rr
                self.L[key] = min(self.L[key] * 1.02, 0.75)
                how = "stretch"
            else:
                sq = math.sqrt(disc)
                t_near, t_far = (ra - sq) / rr, (ra + sq) / rr
                seg = np.linalg.norm(P(xy[i, 0], xy[i, 1], zm) - parent) if zm is not None else 0.0
                if zm is not None and 0.6 * length < seg < 1.35 * length:
                    # good, plausible depth: it is the measurement -- use it as is, and let it
                    # correct this visitor's limb length (both ways)
                    self.L[key] = float(np.clip(0.95 * self.L[key] + 0.05 * seg, 0.15, 0.75))
                    dbg[key + ":" + str(i)] = "depth"
                    return P(xy[i, 0], xy[i, 1], zm)
                if zm is not None:              # depth present but implausible: pick the side
                    t = t_near if abs(t_near - zm) <= abs(t_far - zm) else t_far
                    how = "length, side from depth"
                elif planar >= 0.88 * length:              # (almost) in the image plane
                    t, how = ra / rr, "in-plane (no depth)"
                else:
                    t, how = t_near, "near (no depth)"
            dbg[key + ":" + str(i)] = how
            return t * r

        for shi, eli, wri in ((LSH, LEL, LWR), (RSH, REL, RWR)):
            A = pts[shi]
            if conf[eli] >= KP_CONF:
                pts[eli] = lift(A, eli, L["upper"], "upper")
                if conf[wri] >= KP_CONF:
                    pts[wri] = lift(pts[eli], wri, L["fore"], "fore")
            elif conf[wri] >= KP_CONF:
                # elbow hidden behind the forearm (pointing at the camera): straight arm
                W = lift(A, wri, L["upper"] + L["fore"], "arm")
                pts[wri], pts[eli] = W, A + (W - A) * L["upper"] / (L["upper"] + L["fore"])
                dbg["elbow-hidden:" + str(eli)] = "straight arm"
        for hi, ki, ai in ((LHIP, LKNEE, LANK), (RHIP, RKNEE, RANK)):
            if hi in pts and conf[ki] >= KP_CONF:
                pts[ki] = lift(pts[hi], ki, L["thigh"], "thigh")
                if conf[ai] >= KP_CONF:
                    pts[ai] = lift(pts[ki], ai, L["shin"], "shin")

        # ---- body frame from the shoulder line (+ hips when visible), camera coords
        mid_sh = (pts[LSH] + pts[RSH]) / 2
        hips = LHIP in pts and RHIP in pts
        up0 = _unit(mid_sh - (pts[LHIP] + pts[RHIP]) / 2) if hips else np.array([0, -1.0, 0])
        Y = _unit(up0 - np.dot(up0, X) * X)
        Z = np.cross(X, Y)                                     # person's forward (towards camera)
        B = np.stack([X, Y, Z])                                # camera -> body

        raw = {}
        person_yaw = math.atan2(float(X[2]), float(X[0]))
        raw["torso_yaw"] = -person_yaw                          # mirror image turns the other way
        self.debug = {"z0": round(z0, 2), "yaw_deg": round(math.degrees(person_yaw)), "yaw_from": yaw_src,
                      "shoulder_m": round(sw3, 3), "lengths": {k: round(v, 3) for k, v in L.items()}, "lift": dbg}
        if NOSE in pts and (LEAR in pts or REAR in pts):
            ears = [pts[i] for i in (LEAR, REAR) if i in pts]
            d = B @ (pts[NOSE] - sum(ears) / len(ears))
            raw["head_yaw"] = -math.atan2(float(d[0]), 0.09)
            raw["head_pitch"] = math.atan2(float(-d[1]), 0.12) * 0.7

        # Turned sideways, left and right keypoints get confused: hold the arms rather than
        # flail. (Shoulder width in the image vs the person's height.)
        box = people[idx]["box"]
        self.sideways = float(np.linalg.norm(xy[LSH] - xy[RSH])) < 0.16 * float(box[3] - box[1])

        # arms: person's RIGHT arm drives robot's LEFT arm (mirror), and vice versa
        arm_now = {}
        for p_side, r_side, s in (("right", "left", -1), ("left", "right", 1)):
            shi, eli, wri = (RSH, REL, RWR) if p_side == "right" else (LSH, LEL, LWR)
            if self.sideways:
                # visitor is still here, just turned: hold the arm exactly where it is
                # (don't let it time out and sag to neutral)
                for j in ARM_JOINTS + WRIST_JOINTS:
                    self.last_seen[f"{r_side}_{j}"] = now
                continue
            if shi not in pts or eli not in pts:
                continue
            u = B @ _unit(pts[eli] - pts[shi])
            u[0] *= s
            prev = [self.q[f"{r_side}_{j}"] for j in ARM_JOINTS]
            if wri in pts:
                f = B @ _unit(pts[wri] - pts[eli])
                f[0] *= s
                ang = arm_ik(_unit(u), _unit(f), prev)
                names = ARM_JOINTS
            else:                            # wrist out of view: move the upper arm only, keep the elbow
                ang = arm_ik(_unit(u), arm_fk(*prev)[1], prev)[:2]
                names = ARM_JOINTS[:2]
                for j in ARM_JOINTS[2:] + WRIST_JOINTS:     # ...and keep holding it while tracked
                    self.last_seen[f"{r_side}_{j}"] = now
            for j, v in zip(names, ang):
                raw[f"{r_side}_{j}"] = v
            arm_now[r_side] = [raw.get(f"{r_side}_{j}", self.q[f"{r_side}_{j}"]) for j in ARM_JOINTS]

        # hands: fingers, thumb spread, and the wrist from the palm's orientation
        if hand_poses and not self.sideways:
            for p_side, r_side, s in (("right", "left", -1), ("left", "right", 1)):
                hp = hand_poses.get(p_side)
                if not hp:
                    continue
                for fname, c in hp["curls"].items():
                    raw[f"{r_side}_{fname}"] = c * FINGER_MAX
                raw[f"{r_side}_thumb_spread"] = hp["spread"] * 1.2
                if hp.get("normal") is not None and r_side in arm_now:
                    n = B @ hp["normal"]
                    d = B @ hp["dir"]
                    n[0] *= s
                    d[0] *= s
                    Rf = forearm_frame(*arm_now[r_side])
                    roll, pitch = wrist_ik(Rf.T @ _unit(n), Rf.T @ _unit(d), self.q[f"{r_side}_wrist_roll"])
                    raw[f"{r_side}_wrist_roll"] = roll
                    raw[f"{r_side}_wrist_pitch"] = pitch

        # legs: only from clearly-seen, anatomically plausible hips and knees. A seated
        # visitor's legs are hidden by the desk and the model "invents" them.
        self.legs_visible = False
        for p_side, r_side, s in (("right", "left", -1), ("left", "right", 1)):
            hi, ki, ai = (RHIP, RKNEE, RANK) if p_side == "right" else (LHIP, LKNEE, LANK)
            if hi not in pts or ki not in pts or min(conf[hi], conf[ki]) < 0.65:
                continue
            thigh = pts[ki] - pts[hi]
            if not (0.25 < np.linalg.norm(thigh) < 0.7) or (B @ thigh)[1] > -0.12:
                continue                     # wrong length, or the "knee" isn't below the hip
            self.legs_visible = True
            u = B @ _unit(thigh)
            ok_shin = ai in pts and conf[ai] >= 0.6 and 0.2 < np.linalg.norm(pts[ai] - pts[ki]) < 0.7
            f = B @ _unit(pts[ai] - pts[ki]) if ok_shin else u.copy()
            u[0] *= s
            f[0] *= s
            for j, v in zip(LEG_JOINTS, leg_ik(_unit(u), _unit(f))):
                raw[f"{r_side}_{j}"] = v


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
    ("Strongman", {"pitch": 0.0, "roll": 1.5, "elbow": 1.55, "yaw": 1.55}, None),
    ("Wave hello", {"pitch": 0.0, "roll": 1.45, "elbow": 1.5, "yaw": 1.5},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Point the way", {"pitch": 0.0, "roll": 1.55, "elbow": 0.05},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Superhero", {"pitch": 3.0, "roll": 0.2, "elbow": 0.05},
     {"pitch": 0.0, "roll": 0.05, "elbow": 0.05}),
    ("Hands on hips", {"pitch": -0.24, "roll": 0.59, "elbow": 1.19, "yaw": -1.69}, None),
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
