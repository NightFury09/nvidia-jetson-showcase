"""Edge AI Station -- five on-device AI demos behind one touch UI.

    Ask the Camera · Generative AI · Pose · AI Detect · Robot Mirror  (+ Platform)

Run with ./run.sh (http://<jetson>:8020). One camera thread feeds a vision loop that
runs whatever the open tab needs; heavy models are loaded per the device tier
(station/device.py): all resident on AGX/NX 16 GB, swapped on demand on Orin Nano.
"""
import asyncio
import json
import os
import queue
import threading
import time
import traceback

import cv2
import numpy as np
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import ros_bridge, telemetry
from .ask import Ask
from .camera import Camera, fps_meter
from .detect import OwlEngine, draw_dets
from .device import profile
from .genai import GenAI
from .hands import HandTracker, draw_hands
from .pose import DIMS, JOINT_NAMES, Challenge, MirrorSolver, PoseEngine, draw_people
from .robot import urdf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("STATION_MODELS", os.path.join(HERE, "models"))
MIRROR_VIEW = os.environ.get("STATION_MIRROR", "1") == "1"
MODES = ("ask", "genai", "pose", "detect", "mirror", "platform")

PROF = profile()
print(f"[station] {PROF['module']} -> tier {PROF['tier']} ({PROF['memory_mode']})", flush=True)


class Station:
    def __init__(self):
        self.mode = "mirror"
        self.cam = Camera(*PROF["cam"])
        self.ros = ros_bridge.make()
        self.pose = PoseEngine(PROF, MODELS)
        self.owl = OwlEngine(PROF, MODELS)
        self.gen = GenAI(PROF)
        self.ask = Ask(PROF, MODELS)
        self.solver = MirrorSolver()
        self.game = Challenge()
        self.hands = HandTracker(MODELS)
        self.status = {k: "waiting" for k in ("pose", "hands", "detect", "speech", "vlm", "genai")}
        self.res = {}                       # newest inference results, drawn by _render
        self.res_seq = 0
        self.res_cond = threading.Condition()
        self.jpeg = None
        self.jpeg_seq = 0
        self.jpeg_cond = threading.Condition()
        self.view_fps = fps_meter()
        self.infer_fps = fps_meter()
        self.info = {"people": 0, "dets": [], "infer_ms": 0.0}
        self.jobs = queue.Queue()
        self.gen_count = 0
        threading.Thread(target=self._loader, name="loader", daemon=True).start()
        threading.Thread(target=self._infer, name="infer", daemon=True).start()
        threading.Thread(target=self._render, name="render", daemon=True).start()

    # ------------------------------------------------------------ model loading
    def _load(self, key, fn):
        if self.status[key] == "ready":
            return
        self.status[key] = "loading"
        try:
            fn()
            self.status[key] = "ready"
        except Exception as e:  # noqa: BLE001 - keep the other demos alive
            traceback.print_exc()
            self.status[key] = f"error: {e}"[:160]

    def _unload_vlm(self):
        if self.status["vlm"] == "ready":
            self.ask.unload()
        self.status["vlm"] = "waiting"

    def _unload_gen(self):
        if self.gen.loaded:
            self.gen.unload()
        self.status["genai"] = "waiting"

    def _loader(self):
        # light models first, so the camera tabs come alive quickly
        self._load("pose", self.pose.load)
        self._load("hands", self.hands.load)
        self._load("detect", self.owl.load)
        self._load("speech", self.ask.load_speech)
        if PROF["memory_mode"] == "resident":
            self._load("vlm", self._warm_vlm)
            self._load("genai", self.gen.load)
        else:
            # a previous run may have left the VLM resident in Ollama; free it until Ask is opened
            if self.ask.ollama_up():
                self.ask.unload()
            self.jobs.put(self.mode)
        while True:
            mode = self.jobs.get()
            while not self.jobs.empty():            # only the latest tab matters
                mode = self.jobs.get()
            if PROF["memory_mode"] != "swap":
                continue
            if mode == "genai":
                self._unload_vlm()
                self._load("genai", self.gen.load)
            elif mode == "ask":
                self._unload_gen()
                self._load("vlm", self._warm_vlm)

    def _warm_vlm(self):
        for _ in range(60):
            if self.ask.ollama_up():
                break
            time.sleep(1)
        self.ask.warm()

    def set_mode(self, mode):
        if mode in MODES and mode != self.mode:
            self.mode = mode
            self.jobs.put(mode)
            if mode != "mirror":
                self.game.active = False

    # --------------------------------------------------------------- vision loops
    # Three independent loops so nothing waits on anything else:
    #   _infer   GPU: pose / NanoOWL on the newest frame, IK, ROS publishing
    #   hands    CPU: two MediaPipe workers (station/hands.py), fed by _infer
    #   _render  CPU: draws the newest results on every camera frame + JPEG, always ~30 fps
    def _infer(self):
        seq = 0
        while True:
            f = self.cam.wait(seq)
            if f is None or f.seq == seq:
                continue
            seq = f.seq
            mode = self.mode
            try:
                if mode in ("pose", "mirror") and self.status["pose"] == "ready":
                    people = self.pose.infer(f.bgr)
                    hl, hand_pts = None, None
                    if mode == "mirror":
                        poses = self.hands.update() if self.status["hands"] == "ready" else None
                        q = self.solver.update(people, f, poses)
                        hl = self.solver.target
                        if hl is not None and self.status["hands"] == "ready":
                            self.hands.submit(f.bgr, self.solver.kp)
                            hand_pts = dict(self.hands.points)
                        self.ros.joint_state(JOINT_NAMES, [q[n] for n in JOINT_NAMES])
                        self.game.update(q, self.solver.tracking)
                    self.res = {"people": people, "hl": hl, "hands": hand_pts, "dets": None}
                    self.info.update(people=len(people), infer_ms=self.pose.ms)
                    if people and f.seq % 3 == 0:
                        self.ros.json("/edge_ai/people", [
                            {"score": round(p["score"], 2),
                             "keypoints": np.round(p["kp"], 1).tolist()} for p in people])
                elif mode == "detect" and self.status["detect"] == "ready":
                    dets = self.owl.detect(f)
                    self.res = {"people": None, "dets": dets}
                    self.info["dets"] = [{"label": d["label"], "score": d["score"], "dist": d["dist"]}
                                         for d in dets]
                    self.info["infer_ms"] = self.owl.ms
                    self.ros.json("/edge_ai/detections", self.info["dets"])
                else:
                    self.res = {}
                    continue
                self.infer_fps.tick()
                with self.res_cond:
                    self.res_seq += 1
                    self.res_cond.notify_all()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                time.sleep(0.5)

    def _render(self):
        seq = 0
        while True:
            f = self.cam.wait(seq)
            if f is None or f.seq == seq:
                continue
            seq = f.seq
            img = cv2.flip(f.bgr, 1) if MIRROR_VIEW else f.bgr.copy()
            r = self.res
            try:
                if r.get("people") is not None and self.mode in ("pose", "mirror"):
                    draw_people(img, r["people"], MIRROR_VIEW, r.get("hl"))
                    if r.get("hands"):
                        draw_hands(img, r["hands"], MIRROR_VIEW)
                elif r.get("dets") is not None and self.mode == "detect":
                    draw_dets(img, r["dets"], MIRROR_VIEW)
            except Exception:  # noqa: BLE001 - a bad overlay must never stop the video
                traceback.print_exc()
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.jpeg_cond:
                    self.jpeg, self.jpeg_seq = buf.tobytes(), self.jpeg_seq + 1
                    self.jpeg_cond.notify_all()
                self.view_fps.tick()

    def wait_result(self, after, timeout):
        with self.res_cond:
            self.res_cond.wait_for(lambda: self.res_seq != after, timeout=timeout)
            return self.res_seq

    def next_jpeg(self, after):
        with self.jpeg_cond:
            self.jpeg_cond.wait_for(lambda: self.jpeg_seq != after, timeout=2.0)
            return self.jpeg, self.jpeg_seq

    def state(self):
        s = {"mode": self.mode, "fps": round(self.view_fps.fps, 1), "ai_fps": round(self.infer_fps.fps, 1),
             "infer_ms": round(self.info["infer_ms"], 1), "people": self.info["people"],
             "status": self.status, "stats": telemetry.STATS, "ros": ros_bridge.RATES,
             "ros_on": self.ros.available, "camera": {"kind": self.cam.kind, "name": self.cam.name}}
        if self.mode == "detect":
            s["dets"] = self.info["dets"]
            s["prompt"] = self.owl.prompt
        if self.mode == "mirror":
            s["q"] = {k: round(v, 3) for k, v in self.solver.q.items()}
            s["tracking"] = self.solver.tracking
            s["depth3d"] = self.solver.used_depth
            s["legs"] = self.solver.legs_visible
            s["hands_seen"] = self.hands.seen
            s["sideways"] = self.solver.sideways
            s["mirror_debug"] = self.solver.debug       # measured turn, limb lengths, depth vs length lift
            if self.hands.ready:
                s["hands_hz"] = self.hands.rates()
            s["game"] = self.game.state()
        if self.mode == "ask":
            s["vlm_last"] = self.ask.last
        s["gen"] = self.gen.info()          # the model actually running (after any fallback)
        if self.mode == "genai":
            s["gen_ms"] = round(self.gen.last_ms)
            s["gen_count"] = self.gen_count
        return s


ST = Station()
telemetry.start()
app = FastAPI(title="Edge AI Station")


@app.middleware("http")
async def no_stale_ui(request: Request, call_next):
    """Make browsers re-check the UI files on every load (cheap: 304 via ETag when unchanged).
    Without this, Chrome guesses a cache lifetime and keeps showing an old app.js after an update."""
    resp = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/api/info")
def info():
    return {"profile": PROF, "joints": JOINT_NAMES, "dims": DIMS}


@app.get("/robot.json")
def robot_json():
    return {"joints": JOINT_NAMES, "dims": DIMS}


@app.get("/robot.urdf")
def robot_urdf():
    return PlainTextResponse(urdf(), media_type="application/xml")


@app.post("/api/mode")
async def api_mode(req: Request):
    ST.set_mode((await req.json()).get("mode", ""))
    return {"mode": ST.mode}


@app.post("/api/detect/prompt")
async def api_prompt(req: Request):
    ST.owl.set_prompt((await req.json()).get("text", ""))
    return {"prompt": ST.owl.prompt}


@app.post("/api/challenge/start")
def api_challenge():
    ST.set_mode("mirror")
    ST.game.start()
    return ST.game.state()


@app.post("/api/genai")
async def api_genai(req: Request):
    prompt = ((await req.json()).get("prompt") or "").strip()[:300]
    if not prompt:
        return JSONResponse({"error": "empty prompt"}, 400)
    if not ST.gen.loaded:
        return JSONResponse({"error": "image model is still loading", "status": ST.status["genai"]}, 503)
    jpg, ms = await asyncio.to_thread(ST.gen.generate, prompt)
    ST.gen_count += 1
    gi = ST.gen.info()
    return Response(jpg, media_type="image/jpeg",
                    headers={"X-Gen-Ms": f"{ms:.0f}", "X-Gen-Model": gi["model"],
                             "X-Gen-Steps": str(gi["steps"]), "X-Gen-Size": str(gi["size"])})


@app.post("/api/stt")
async def api_stt(audio: UploadFile = File(...)):
    if ST.status["speech"] != "ready":
        return JSONResponse({"error": "speech model loading"}, 503)
    data = await audio.read()
    t = time.time()
    text = await asyncio.to_thread(ST.ask.transcribe, data)
    return {"text": text, "ms": int((time.time() - t) * 1000)}


@app.post("/api/ask")
async def api_ask(req: Request):
    body = await req.json()
    narrate = bool(body.get("narrate"))
    question = (body.get("question") or "").strip()[:300]
    if not narrate and not question:
        return JSONResponse({"error": "empty question"}, 400)
    f = ST.cam.latest()
    if f is None:
        return JSONResponse({"error": "no camera frame"}, 503)
    img = f.bgr.copy()
    q = queue.Queue()

    def pump():
        # One automatic retry: if the Ollama runner crashed (seen with some VLMs on JetPack 7),
        # reload the model and ask again before showing an error to the visitor.
        for attempt in (1, 2):
            sent = False
            try:
                for chunk in ST.ask.stream_answer(img, question, narrate):
                    sent = True
                    q.put(chunk)
                break
            except Exception as e:  # noqa: BLE001
                if sent or attempt == 2:
                    q.put(f"\n[the vision-language model is not ready: {e}]")
                    break
                print(f"[ask] VLM error ({e}); reloading and retrying once", flush=True)
                try:
                    ST.ask.unload()
                    ST.ask.warm()
                except Exception:  # noqa: BLE001
                    pass
        q.put(None)

    threading.Thread(target=pump, daemon=True).start()

    async def body_iter():
        while True:
            chunk = await asyncio.to_thread(q.get)
            if chunk is None:
                ST.ros.text("/edge_ai/caption", ST.ask.last.get("a", ""))
                break
            yield chunk

    return StreamingResponse(body_iter(), media_type="text/plain; charset=utf-8")


@app.post("/api/tts")
async def api_tts(req: Request):
    text = ((await req.json()).get("text") or "")[:600]
    wav = await asyncio.to_thread(ST.ask.speak, text)
    return Response(wav, media_type="audio/wav") if wav else Response(status_code=204)


@app.get("/stream")
async def stream():
    async def frames():
        seq = 0
        while True:
            jpg, seq = await asyncio.to_thread(ST.next_jpeg, seq)
            if jpg:
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=f")


@app.get("/snapshot.jpg")
def snapshot():
    return Response(ST.jpeg or b"", media_type="image/jpeg")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        seq = 0
        while True:
            # push as soon as a new pose/detection exists (no fixed-rate polling lag);
            # at least 10x/s for telemetry when nothing is being inferred
            seq = await asyncio.to_thread(ST.wait_result, seq, 0.1)
            await sock.send_text(json.dumps(ST.state()))
    except (WebSocketDisconnect, RuntimeError):
        pass


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True), name="web")
