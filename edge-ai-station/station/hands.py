"""Finger tracking for Robot Mirror: MediaPipe Hand Landmarker on the (otherwise idle) CPU.

Body pose already knows where each wrist is, so instead of searching the whole frame
(hands are ~30 px wide at 2 m) each hand gets its own crop around the wrist, scaled
up for the landmark model. One worker thread per hand, so both run in parallel with
the GPU pose loop and never slow the 30 fps video.

Output per hand: five finger curls (0 = straight, 1 = fully closed) and the 21
landmarks in full-frame pixels for the overlay.
"""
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


def finger_curls(world):
    """world: 21x3 metric landmarks -> {finger: curl 0..1}."""
    out = {}
    for f, (a, b, c, d) in CHAINS.items():
        base = world[b] - world[a] if f == "thumb" else world[a] - world[0]
        segs = [world[b] - world[a], world[c] - world[b], world[d] - world[c]]
        if f == "thumb":
            bend = _angle(segs[0], segs[1]) + _angle(segs[1], segs[2])
        else:
            bend = _angle(base, segs[0]) + _angle(segs[0], segs[1]) + _angle(segs[1], segs[2])
        out[f] = float(np.clip(bend / FULL_BEND[f], 0.0, 1.0))
    return out


class _HandWorker:
    def __init__(self, model_path):
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.35)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.job = None
        self.cond = threading.Condition()
        self.result = None          # (t, curls, pts_full_frame)
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, crop_rgb, x0, y0, scale):
        with self.cond:
            self.job = (crop_rgb, x0, y0, scale)
            self.cond.notify()

    def _run(self):
        import mediapipe as mp
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                crop, x0, y0, scale = self.job
                self.job = None
            try:
                r = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            except Exception:  # noqa: BLE001
                continue
            if not r.hand_landmarks:
                continue
            world = np.array([[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]], np.float32)
            pts = np.array([[x0 + p.x * CROP / scale, y0 + p.y * CROP / scale]
                            for p in r.hand_landmarks[0]], np.float32)
            self.result = (time.time(), finger_curls(world), pts)


class HandTracker:
    """Feed it the mirrored person's keypoints every frame; read .curls / .points."""

    def __init__(self, models_dir):
        self.path = os.path.join(models_dir, "hands", "hand_landmarker.task")
        self.workers = {}
        self.ready = False
        self.curls = {s: {f: RELAXED for f in FINGERS} for s in ("left", "right")}  # PERSON's hands
        self.points = {"left": None, "right": None}
        self.seen = {"left": False, "right": False}

    def load(self):
        if not os.path.exists(self.path):
            raise RuntimeError(f"hand model missing ({self.path}); run ./setup.sh models")
        self.workers = {s: _HandWorker(self.path) for s in ("left", "right")}
        self.ready = True
        print("[hands] MediaPipe hand landmarker ready (CPU, 2 threads)", flush=True)

    def submit(self, frame_bgr, kp, conf=0.4):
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
            self.workers[side].submit(np.ascontiguousarray(rgb), x0, y0, scale)

    def update(self):
        """Pull the newest finger results; fingers relax if a hand is lost for 0.6 s."""
        now = time.time()
        for side, wk in self.workers.items():
            res = wk.result
            if res and now - res[0] < 0.6:
                self.curls[side] = res[1]
                self.points[side] = res[2]
                self.seen[side] = True
            else:
                self.seen[side] = False
                self.points[side] = None
                self.curls[side] = {f: v + (RELAXED - v) * 0.1 for f, v in self.curls[side].items()}
        return self.curls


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
