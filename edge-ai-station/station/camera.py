"""One shared camera for every tab.

Prefers an Intel RealSense (colour + depth aligned to colour, so every pixel has a
distance). Falls back to a V4L2 webcam, then to a test card so the UI still runs on
a bench with nothing plugged in. Re-opens the device if it drops out.
"""
import os
import threading
import time

import cv2
import numpy as np


class Frame:
    __slots__ = ("bgr", "depth", "intr", "t", "seq")

    def __init__(self, bgr, depth, intr, seq):
        self.bgr = bgr          # HxWx3 uint8, NOT mirrored
        self.depth = depth      # HxW float32 metres (0 = unknown) or None
        self.intr = intr        # (fx, fy, cx, cy) or None
        self.t = time.time()
        self.seq = seq

    def point(self, u, v, win=3):
        """3-D point (x right, y down, z forward, metres) at pixel u,v, or None."""
        if self.depth is None or self.intr is None:
            return None
        h, w = self.depth.shape
        u, v = int(round(u)), int(round(v))
        if not (0 <= u < w and 0 <= v < h):
            return None
        patch = self.depth[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
        good = patch[(patch > 0.2) & (patch < 8.0)]
        if good.size < 3:
            return None
        z = float(np.median(good))
        fx, fy, cx, cy = self.intr
        return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float32)

    def box_distance(self, x0, y0, x1, y1):
        if self.depth is None:
            return None
        sub = self.depth[max(0, y0):y1, max(0, x0):x1]
        good = sub[(sub > 0.2) & (sub < 8.0)]
        return float(np.median(good)) if good.size > 20 else None


class Camera:
    def __init__(self, width=640, height=480, fps=30):
        self.w, self.h, self.fps = width, height, fps
        self.source = os.environ.get("STATION_CAMERA", "auto")   # auto|realsense|webcam|test
        self.kind = "none"
        self.name = ""
        self._frame = None
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = False
        self.fps_meas = 0.0
        threading.Thread(target=self._run, name="camera", daemon=True).start()

    # ---------------------------------------------------------------- public
    def latest(self):
        return self._frame

    def wait(self, after_seq, timeout=1.0):
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None and self._frame.seq != after_seq,
                                timeout=timeout)
            return self._frame

    def stop(self):
        self._stop = True

    # --------------------------------------------------------------- sources
    def _publish(self, bgr, depth, intr):
        self._seq += 1
        f = Frame(bgr, depth, intr, self._seq)
        with self._cond:
            self._frame = f
            self._cond.notify_all()

    def _realsense(self):
        import pyrealsense2 as rs
        ctx = rs.context()
        if len(ctx.query_devices()) == 0:
            raise RuntimeError("no RealSense connected")
        dev = ctx.query_devices()[0]
        self.name = dev.get_info(rs.camera_info.name)
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.w, self.h, rs.format.bgr8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.w, self.h, rs.format.z16, self.fps)
        try:
            prof = pipe.start(cfg)
        except RuntimeError:
            # some USB-2 links / modules cannot do the tier resolution; fall back to VGA
            self.w, self.h = 640, 480
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            prof = pipe.start(cfg)
        dsen = prof.get_device().first_depth_sensor()
        scale = dsen.get_depth_scale()
        if dsen.supports(rs.option.visual_preset):
            try:
                dsen.set_option(rs.option.visual_preset, float(rs.rs400_visual_preset.high_density))
            except RuntimeError:
                pass
        align = rs.align(rs.stream.color)
        holes = rs.hole_filling_filter(1)
        ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intr = (ci.fx, ci.fy, ci.ppx, ci.ppy)
        self.kind = "realsense"
        print(f"[camera] {self.name} {self.w}x{self.h}@{self.fps} colour+depth", flush=True)
        try:
            while not self._stop:
                fs = align.process(pipe.wait_for_frames(3000))
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if not c or not d:
                    continue
                d = holes.process(d)
                depth = np.asanyarray(d.get_data()).astype(np.float32) * scale
                self._publish(np.asanyarray(c.get_data()).copy(), depth, intr)
        finally:
            pipe.stop()

    def _webcam(self):
        dev = os.environ.get("STATION_WEBCAM", "0")
        cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"no webcam at {dev}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.kind, self.name = "webcam", f"/dev/video{dev}" if dev.isdigit() else dev
        print(f"[camera] webcam {self.name}", flush=True)
        try:
            while not self._stop:
                ok, img = cap.read()
                if not ok:
                    raise RuntimeError("webcam read failed")
                self._publish(img, None, None)
        finally:
            cap.release()

    def _test_card(self, seconds):
        """Animated card so the station is usable without a camera."""
        self.kind, self.name = "test", "no camera"
        end = time.time() + seconds
        while not self._stop and time.time() < end:
            img = np.zeros((self.h, self.w, 3), np.uint8)
            img[:] = (40, 20, 30)
            t = time.time()
            cx = int(self.w / 2 + self.w / 4 * np.sin(t))
            cv2.circle(img, (cx, self.h // 2), 40, (0, 185, 118), -1)
            cv2.putText(img, "No camera connected - plug in a RealSense or USB webcam",
                        (20, self.h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            self._publish(img, None, None)
            time.sleep(1 / 15)

    def _run(self):
        order = {"auto": ["realsense", "webcam"], "realsense": ["realsense"],
                 "webcam": ["webcam"], "test": []}[self.source]
        while not self._stop:
            for kind in order:
                try:
                    (self._realsense if kind == "realsense" else self._webcam)()
                except Exception as e:  # noqa: BLE001 - any device error -> try the next source
                    print(f"[camera] {kind}: {e}", flush=True)
            # nothing worked (or a device dropped): show the test card, then retry
            self._test_card(5.0 if order else 1e9)


def fps_meter():
    """Tiny helper: call .tick() per item, read .fps."""
    class M:
        def __init__(self):
            self.t, self.n, self.fps = time.time(), 0, 0.0

        def tick(self):
            self.n += 1
            dt = time.time() - self.t
            if dt >= 1.0:
                self.fps, self.t, self.n = self.n / dt, time.time(), 0
    return M()
