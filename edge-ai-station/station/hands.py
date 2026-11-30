"""Finger tracking for Robot Mirror: MediaPipe Hand Landmarker on the (otherwise idle) CPU.

Body pose already knows where each wrist is, so instead of searching the whole frame
(hands are ~30 px wide at 2 m) each hand gets its own crop around the wrist, scaled
up for the landmark model. One worker thread per hand, so both run in parallel with
the GPU pose loop and never slow the 30 fps video.

Output per hand: five finger curls (0 = straight, 1 = fully closed) and the 21
landmarks in full-frame pixels for the overlay.
"""
import math
import os
import threading
import time

import cv2
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CHAINS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
          "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
FULL_BEND = {"thumb": 1.3, "index": 2.6, "middle": 2.7, "ring": 2.6, "pinky": 2.5}  # rad, sum of joint bends
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
RELAXED = 0.25        # curl the robot drifts to when a hand is not seen
CROP = 256


def _angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1)))


def _bend(world, chain, base=None):
    pts = [world[i] for i in chain]
    segs = [b - a for a, b in zip(pts, pts[1:])]
    if base is not None:
        segs = [base] + segs
    return sum(_angle(a, b) for a, b in zip(segs, segs[1:]))


def hand_pose(world, person_side):
    """world: 21x3 metric landmarks (camera-aligned axes: x right, y down, z away).

    Returns finger curls 0..1, thumb spread 0..1, and the palm normal + hand direction
    (unit vectors in camera axes) that drive the robot's wrist.
    """
    curls = {}
    for f, chain in CHAINS.items():
        if f == "thumb":
            bend = _bend(world, chain[1:])                  # MCP + IP flexion only
            curls[f] = float(np.clip((bend - 0.25) / 1.2, 0.0, 1.0))
        else:
            bend = _bend(world, chain, base=world[chain[0]] - world[0])
            curls[f] = float(np.clip((bend - 0.3) / (FULL_BEND[f] - 0.3), 0.0, 1.0))
    # Thumb spread: signed angle of the thumb (CMC -> tip) away from the index metacarpal,
    # in the palm plane, positive towards the thumb side. Tucked across the palm < 0.
    fd = world[5] - world[0]
    fd = fd / (np.linalg.norm(fd) + 1e-9)
    radial = world[5] - world[17]                              # pinky -> index knuckle
    radial = radial - np.dot(radial, fd) * fd
    radial = radial / (np.linalg.norm(radial) + 1e-9)
    t = world[4] - world[1]
    spread = math.atan2(float(np.dot(t, radial)), float(np.dot(t, fd)))
    a, b = world[5] - world[0], world[17] - world[0]          # index / pinky metacarpals
    n = np.cross(a, b)
    n = n if person_side == "right" else -n                   # out of the palm, either hand
    d = world[9] - world[0]                                   # wrist -> middle knuckle
    nn, dn = np.linalg.norm(n), np.linalg.norm(d)
    return {"curls": curls,
            "spread": float(np.clip((spread - 0.1) / 0.8, 0.0, 1.0)),
            "normal": n / nn if nn > 1e-6 else None,
            "dir": d / dn if dn > 1e-6 else None}


class _HandWorker:
    """One hand, one thread. Uses MediaPipe's VIDEO mode: while the hand stays in view it
    tracks the landmarks from the previous frame and skips the palm detector (the crop is
    re-centred on the wrist every frame, so the hand stays put inside the crop)."""

    def __init__(self, model_path, side):
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.side = side
        self.job = None
        self.cond = threading.Condition()
        self.result = None          # (t, hand_pose dict, pts_full_frame)
        self.ms = 0.0
        self.rate = 0.0
        self._ts = 0
        self._n, self._t0 = 0, time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, crop_rgb, x0, y0, scale, wrist_xy):
        with self.cond:
            self.job = (crop_rgb, x0, y0, scale, wrist_xy)
            self.cond.notify()

    def _run(self):
        import mediapipe as mp
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                crop, x0, y0, scale, wrist_xy = self.job
                self.job = None
            t = time.time()
            self._ts = max(self._ts + 1, int(t * 1000))          # VIDEO mode needs rising ms
            try:
                r = self.lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), self._ts)
            except Exception:  # noqa: BLE001
                continue
            self.ms = (time.time() - t) * 1000
            self._n += 1
            if time.time() - self._t0 >= 1.0:
                self.rate, self._n, self._t0 = self._n / (time.time() - self._t0), 0, time.time()
            if not r.hand_landmarks:
                continue
            pts = np.array([[x0 + p.x * CROP / scale, y0 + p.y * CROP / scale]
                            for p in r.hand_landmarks[0]], np.float32)
            # reject anything that isn't the hand on THIS arm (the other hand, a face...):
            # its wrist landmark must sit close to the body-pose wrist
            if np.linalg.norm(pts[0] - wrist_xy) > 0.45 * CROP / scale:
                continue
            world = np.array([[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]], np.float32)
            self.result = (time.time(), hand_pose(world, self.side), pts)


class HandTracker:
    """Feed it the mirrored person's keypoints every frame; read .poses / .points."""
    HOLD_S = 1.0          # keep the last finger pose this long when a hand drops out

    def __init__(self, models_dir):
        self.path = os.path.join(models_dir, "hands", "hand_landmarker.task")
        self.workers = {}
        self.ready = False
        relaxed = {"curls": {f: RELAXED for f in FINGERS}, "spread": 0.3, "normal": None, "dir": None}
        self.poses = {s: dict(relaxed) for s in ("left", "right")}     # PERSON's hands
        self.points = {"left": None, "right": None}
        self.seen = {"left": False, "right": False}

    def load(self):
        if not os.path.exists(self.path):
            raise RuntimeError(f"hand model missing ({self.path}); run ./setup.sh models")
        self.workers = {s: _HandWorker(self.path, s) for s in ("left", "right")}
        self.ready = True
        print("[hands] MediaPipe hand landmarker ready (CPU, 1 thread per hand, tracking mode)", flush=True)

    def rates(self):
        return {s: round(w.rate, 1) for s, w in self.workers.items()}

    def submit(self, frame_bgr, kp, conf=0.45):
        """kp: 17x3 COCO keypoints of the person being mirrored."""
        if not self.ready:
            return
        h, w = frame_bgr.shape[:2]
        for side, (el, wr) in (("left", (7, 9)), ("right", (8, 10))):
            if kp[wr, 2] < conf or kp[el, 2] < conf:
                continue
            e, r = kp[el, :2], kp[wr, :2]
            fore = r - e
            n = float(np.linalg.norm(fore))
            if n < 8:
                continue
            c = r + fore * 0.45                       # the hand sits beyond the wrist
            size = int(max(72, 1.6 * n))
            x0, y0 = int(c[0] - size / 2), int(c[1] - size / 2)
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + size), min(h, y0 + size)
            if xb - xa < 24 or yb - ya < 24:
                continue
            crop = np.zeros((size, size, 3), np.uint8)
            crop[ya - y0:yb - y0, xa - x0:xb - x0] = frame_bgr[ya:yb, xa:xb]
            scale = CROP / size
            rgb = cv2.cvtColor(cv2.resize(crop, (CROP, CROP), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            self.workers[side].submit(np.ascontiguousarray(rgb), x0, y0, scale, r.copy())

    def update(self):
        """Newest hand poses; when a hand is lost, hold it, then let the fingers relax."""
        now = time.time()
        for side, wk in self.workers.items():
            res = wk.result
            if res and now - res[0] < 0.25:
                self.poses[side] = res[1]
                self.points[side] = res[2]
                self.seen[side] = True
            else:
                self.seen[side] = False
                self.points[side] = None
                if not res or now - res[0] > self.HOLD_S:
                    p = self.poses[side]
                    self.poses[side] = {"curls": {f: v + (RELAXED - v) * 0.05 for f, v in p["curls"].items()},
                                        "spread": p["spread"] + (0.3 - p["spread"]) * 0.05,
                                        "normal": None, "dir": None}
        return self.poses


def draw_hands(img, points, mirror):
    w = img.shape[1]
    for pts in points.values():
        if pts is None:
            continue
        P = [(int(w - 1 - x) if mirror else int(x), int(y)) for x, y in pts]
        for a, b in HAND_LINKS:
            cv2.line(img, P[a], P[b], (255, 200, 60), 2, cv2.LINE_AA)
        for p in P:
            cv2.circle(img, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
