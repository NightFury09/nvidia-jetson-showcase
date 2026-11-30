"""Ask the Camera: speak a question, a vision-language model answers about the live view.

  speech -> text   faster-whisper (CPU, int8)
  image + text     Qwen2.5-VL via Ollama on the GPU (streamed token by token)
  text -> speech   Piper (CPU)
All on the Jetson; nothing leaves the box.
"""
import base64
import io
import json
import os
import threading
import time
import wave

import cv2
import requests

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA

SYSTEM = ("You are the friendly camera of an NVIDIA Jetson robot at a robotics conference booth. "
          "Answer about what you see in the image. Be concrete and brief: one to three short "
          "sentences, no lists, no markdown. If you are unsure, say what it looks like.")
NARRATE_SMALL = "Describe the people in this image and what they are doing, in one sentence."
NARRATE = ("Describe what you see right now in one short, upbeat sentence, like a live "
           "sports commentator. Mention people, what they wear or hold, and what they are doing.")


class Ask:
    def __init__(self, prof, models_dir):
        self.vlm = prof["vlm"]
        self.whisper_name = prof["whisper"]
        self.dir = models_dir
        self.whisper = None
        self.voice = None
        self.vlm_warm = False
        self.lock = threading.Lock()
        self.last = {"q": "", "a": "", "ms": 0, "tok_s": 0.0}

    # ------------------------------------------------------------ speech models
    def load_speech(self):
        from faster_whisper import WhisperModel
        self.whisper = WhisperModel(self.whisper_name, device="cpu", compute_type="int8",
                                    download_root=os.path.join(self.dir, "whisper"))
        try:
            from piper import PiperVoice
            path = os.path.join(self.dir, "piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx")
            self.voice = PiperVoice.load(path)
        except Exception as e:  # noqa: BLE001 - answers still show as text
            print(f"[ask] no TTS voice ({e})", flush=True)
        print(f"[ask] whisper {self.whisper_name} + piper ready", flush=True)

    def transcribe(self, audio_bytes):
        segs, _ = self.whisper.transcribe(io.BytesIO(audio_bytes), language="en", beam_size=1,
                                          vad_filter=True)
        return " ".join(s.text.strip() for s in segs).strip()

    def speak(self, text):
        if self.voice is None or not text:
            return None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        return buf.getvalue()

    # ---------------------------------------------------------------------- VLM
    def ollama_up(self):
        try:
            return requests.get(f"{OLLAMA}/api/version", timeout=1).ok
        except requests.RequestException:
            return False

    def warm(self):
        """Load the VLM into GPU memory and keep it there."""
        r = requests.post(f"{OLLAMA}/api/generate",
                          json={"model": self.vlm, "prompt": "", "keep_alive": -1}, timeout=300)
        r.raise_for_status()
        self.vlm_warm = True
        print(f"[ask] {self.vlm} loaded in Ollama", flush=True)

    def unload(self):
        try:
            requests.post(f"{OLLAMA}/api/generate", json={"model": self.vlm, "keep_alive": 0}, timeout=30)
        except requests.RequestException:
            pass
        self.vlm_warm = False
        print(f"[ask] {self.vlm} unloaded", flush=True)

    @staticmethod
    def _jpeg_b64(bgr, longest=448):
        h, w = bgr.shape[:2]
        s = longest / max(h, w)
        small = cv2.resize(bgr, (int(w * s) // 28 * 28, int(h * s) // 28 * 28), interpolation=cv2.INTER_AREA)
        return base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()

    def stream_answer(self, bgr, question, narrate=False):
        """Yield answer text chunks as the VLM produces them."""
        max_sentences = 2 if narrate else 3
        opts = {"num_predict": 90 if narrate else 160, "num_ctx": 2048}
        if "moondream" in self.vlm:
            # Moondream's chat template in Ollama yields empty/garbled answers ("urn..."); its
            # native raw "Question/Answer" prompt is reliable. No system prompt for it.
            q = NARRATE_SMALL if narrate else question
            url = f"{OLLAMA}/api/generate"
            body = {"model": self.vlm, "raw": True, "prompt": f"\n\nQuestion: {q}\n\nAnswer:",
                    "images": [self._jpeg_b64(bgr, 640)],
                    "options": {**opts, "temperature": 0.5 if narrate else 0.0, "stop": ["Question:", "\n\n"]}}
        else:
            url = f"{OLLAMA}/api/chat"
            body = {"model": self.vlm, "options": {**opts, "temperature": 0.4},
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": NARRATE if narrate else question,
                                  "images": [self._jpeg_b64(bgr)]}]}
        body.update(stream=True, keep_alive=-1)
        t0, n, first, answer = time.time(), 0, None, []
        with self.lock, requests.post(url, json=body, stream=True, timeout=180) as r:
            r.raise_for_status()
            self.vlm_warm = True
            for line in r.iter_lines():
                if not line:
                    continue
                msg = json.loads(line)
                chunk = msg.get("message", {}).get("content", "") or msg.get("response", "")
                if not answer:
                    chunk = chunk.lstrip()
                if chunk:
                    first = first or time.time()
                    n += 1
                    answer.append(chunk)
                    yield chunk
                    text = "".join(answer).strip()
                    if sum(text.count(c) for c in ".!?") >= max_sentences and text[-1] in ".!?":
                        msg["done"] = True          # booth answers stay short
                if msg.get("done"):
                    ev = msg.get("eval_count") or n
                    dur = (msg.get("eval_duration") or 0) / 1e9 or max(1e-3, time.time() - (first or t0))
                    self.last = {"q": "(narrate)" if narrate else question, "a": "".join(answer).strip(),
                                 "ms": int(((first or time.time()) - t0) * 1000),
                                 "tok_s": round(ev / dur, 1)}
                    break
