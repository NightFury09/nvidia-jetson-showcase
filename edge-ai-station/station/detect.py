"""AI Detect: open-vocabulary detection with NanoOWL (OWL-ViT on TensorRT).

Type any object names ("a red cup, a lanyard, a robot") and it boxes them live, with
the RealSense distance to each one.
"""
import os
import time

import cv2
import numpy as np

NV = (0, 185, 118)
DEFAULT_PROMPT = "a person, a bottle, a phone, a laptop, a cup, a backpack"
THRESH = float(os.environ.get("STATION_OWL_THRESH", "0.12"))


def parse_prompt(text):
    labels = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]
    return labels[:12]


class OwlEngine:
    def __init__(self, prof, models_dir):
        self.engine = os.path.join(models_dir, "owl_image_encoder_patch32.engine")
        self.model_name = prof["owl_model"]
        self.predictor = None
        self.labels = []
        self.encodings = None
        self.prompt = DEFAULT_PROMPT
        self.dets = []
        self.backend = ""
        self.ms = 0.0

    def load(self):
        from nanoowl.owl_predictor import OwlPredictor
        if os.path.exists(self.engine):
            self.predictor = OwlPredictor(self.model_name, image_encoder_engine=self.engine)
            self.backend = "TensorRT"
        else:
            # No engine (e.g. TensorRT 11 on JetPack 7.2 dropped the --fp16 flag NanoOWL's
            # builder uses): run the OWL-ViT image encoder in PyTorch on the GPU instead.
            self.predictor = OwlPredictor(self.model_name, image_encoder_engine=None)
            self.backend = "PyTorch"
        self.set_prompt(self.prompt)
        print(f"[detect] NanoOWL ready ({self.backend})", flush=True)

    def set_prompt(self, text):
        labels = parse_prompt(text) or parse_prompt(DEFAULT_PROMPT)
        self.prompt = ", ".join(labels)
        if self.predictor is not None:
            self.encodings = self.predictor.encode_text(labels)
        self.labels = labels

    def detect(self, frame):
        import PIL.Image
        if self.predictor is None or not self.labels:
            return []
        t = time.time()
        pil = PIL.Image.fromarray(cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB))
        out = self.predictor.predict(image=pil, text=self.labels,
                                     text_encodings=self.encodings, threshold=THRESH)
        boxes = out.boxes.detach().cpu().numpy()
        labs = out.labels.detach().cpu().numpy()
        scores = out.scores.detach().cpu().numpy()
        h, w = frame.bgr.shape[:2]
        dets = []
        for cls in set(labs.tolist()):                     # per-class NMS
            idx = np.where(labs == cls)[0]
            rects = [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b in boxes[idx]]
            keep = cv2.dnn.NMSBoxes(rects, [float(scores[i]) for i in idx], THRESH, 0.4)
            for j in (np.array(keep).flatten().tolist() if len(keep) else []):
                i = idx[j]
                x0, y0, x1, y1 = [int(v) for v in boxes[i]]
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
                dets.append({"box": (x0, y0, x1, y1), "label": self.labels[int(labs[i])],
                             "score": round(float(scores[i]), 2),
                             "dist": frame.box_distance(x0, y0, x1, y1)})
        self.dets = dets
        self.ms = (time.time() - t) * 1000
        return dets


def draw_dets(img, dets, mirror):
    w = img.shape[1]
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        if mirror:
            x0, x1 = w - 1 - x1, w - 1 - x0
        cv2.rectangle(img, (x0, y0), (x1, y1), NV, 3, cv2.LINE_AA)
        txt = d["label"].removeprefix("a ").removeprefix("an ")
        if d["dist"]:
            txt += f"  {d['dist']:.2f} m"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 10, y0)
        x0 = max(0, min(x0, w - tw - 12))             # keep the label on screen
        cv2.rectangle(img, (x0, ty - th - 10), (x0 + tw + 12, ty), NV, -1)
        cv2.putText(img, txt, (x0 + 6, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
