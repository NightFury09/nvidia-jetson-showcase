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
        self.status = {k: "waiting" for k in ("pose", "detect", "speech", "vlm", "genai")}
        self.jpeg = None
        self.jpeg_seq = 0
        self.jpeg_cond = threading.Condition()
        self.view_fps = fps_meter()
        self.info = {"people": 0, "dets": [], "infer_ms": 0.0}
        self.jobs = queue.Queue()
        self.gen_count = 0
        threading.Thread(target=self._loader, name="loader", daemon=True).start()
        threading.Thread(target=self._vision, name="vision", daemon=True).start()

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

    # --------------------------------------------------------------- vision loop
    def _vision(self):
        seq = 0
        while True:
            f = self.cam.wait(seq)
            if f is None:
                continue
            seq = f.seq
            mode = self.mode
            img = cv2.flip(f.bgr, 1) if MIRROR_VIEW else f.bgr.copy()
            try:
                if mode in ("pose", "mirror") and self.status["pose"] == "ready":
                    people = self.pose.infer(f.bgr)
                    self.info["people"] = len(people)
                    self.info["infer_ms"] = self.pose.ms
                    hl = None
                    if mode == "mirror":
                        q = self.solver.update(people, f)
                        hl = self.solver.target
                        self.ros.joint_state(JOINT_NAMES, [q[n] for n in JOINT_NAMES])
                        self.game.update(q, self.solver.tracking)
                    draw_people(img, people, MIRROR_VIEW, hl)
                    if people and f.seq % 3 == 0:
                        self.ros.json("/edge_ai/people", [
                            {"score": round(p["score"], 2),
                             "keypoints": np.round(p["kp"], 1).tolist()} for p in people])
                elif mode == "detect" and self.status["detect"] == "ready":
                    dets = self.owl.detect(f)
                    self.info["dets"] = [{"label": d["label"], "score": d["score"], "dist": d["dist"]}
                                         for d in dets]
                    self.info["infer_ms"] = self.owl.ms
                    draw_dets(img, dets, MIRROR_VIEW)
                    if f.seq % 3 == 0:
                        self.ros.json("/edge_ai/detections", self.info["dets"])
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                time.sleep(0.5)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.jpeg_cond:
                    self.jpeg, self.jpeg_seq = buf.tobytes(), self.jpeg_seq + 1
                    self.jpeg_cond.notify_all()
                self.view_fps.tick()

    def next_jpeg(self, after):
        with self.jpeg_cond:
            self.jpeg_cond.wait_for(lambda: self.jpeg_seq != after, timeout=2.0)
            return self.jpeg, self.jpeg_seq

    def state(self):
        s = {"mode": self.mode, "fps": round(self.view_fps.fps, 1),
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
            s["game"] = self.game.state()
        if self.mode == "ask":
            s["vlm_last"] = self.ask.last
        if self.mode == "genai":
            s["gen_ms"] = round(self.gen.last_ms)
            s["gen_count"] = self.gen_count
        return s


ST = Station()
telemetry.start()
app = FastAPI(title="Edge AI Station")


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
    return Response(jpg, media_type="image/jpeg", headers={"X-Gen-Ms": f"{ms:.0f}"})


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
    gen = ST.ask.stream_answer(f.bgr.copy(), question, narrate)
    q = queue.Queue()

    def pump():
        try:
            for chunk in gen:
                q.put(chunk)
        except Exception as e:  # noqa: BLE001
            q.put(f"\n[the vision-language model is not ready: {e}]")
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
        while True:
            await sock.send_text(json.dumps(ST.state()))
            await asyncio.sleep(1 / 20)
    except (WebSocketDisconnect, RuntimeError):
        pass


app.mount("/", StaticFiles(directory=os.path.join(HERE, "web"), html=True), name="web")
