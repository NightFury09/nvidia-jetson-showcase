"""Generative AI: text-to-image on the GPU, sized to the board.

  Orin Nano / NX   SD-Turbo,      1 step, 512 px, FP16 + tiny VAE    (~0.6 s on Orin Nano)
  AGX Orin 32 GB   SDXL-Turbo,    2 steps, 512 px, FP16 + full SDXL VAE (fp16-fix)
  AGX Orin 64 GB   FLUX.1-schnell, 4 steps, 512 px, BF16 + tiny VAE  (fallback: the 32 GB setup)
  AGX Thor         FLUX.1-schnell, 4 steps, 768 px, BF16 + tiny VAE  (much higher quality)

If the main model can't load (not downloaded, gated, out of memory) or its warm-up image
takes longer than `sd_max_s`, the station falls back to `sd_fallback` automatically, so the
tab always works. `self.model_id` is what is actually running; the UI shows it.
"""
import gc
import io
import threading
import time

import torch

TINY_VAE = {"flux": "madebyollin/taef1", "sdxl": "madebyollin/taesdxl", "sd": "madebyollin/taesd"}


def family(model_id):
    m = model_id.lower()
    if "flux" in m:
        return "flux"
    if "xl" in m:
        return "sdxl"
    return "sd"


class GenAI:
    def __init__(self, prof):
        self.wanted = prof["sd_model"]
        self.vae_main = prof.get("sd_vae")
        self.fallback = prof.get("sd_fallback")
        self.size = int(prof["sd_size"])
        self.steps = int(prof.get("sd_steps", 1))
        self.max_s = float(prof.get("sd_max_s", 0) or 0)   # 0 = no speed check
        self.fb_vae = prof.get("sd_fallback_vae")
        self.fb_steps = int(prof["sd_fallback_steps"]) if prof.get("sd_fallback_steps") else None
        self.model_id = self.wanted
        self.note = ""                  # why we fell back, shown in the UI
        self.pipe = None
        self.fam = family(self.wanted)
        self.lock = threading.Lock()
        self.last_ms = 0.0

    @property
    def loaded(self):
        return self.pipe is not None

    # ------------------------------------------------------------------ loading
    def _build(self, model_id):
        fam = family(model_id)
        if fam == "flux":
            from diffusers import FluxPipeline as Pipe
            dtype = torch.bfloat16          # FLUX overflows in FP16
            kw = {}
        else:
            # concrete pipelines: AutoPipeline imports every pipeline in diffusers, some of
            # which need a newer transformers than NanoOWL works with
            from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
            Pipe = StableDiffusionXLPipeline if fam == "sdxl" else StableDiffusionPipeline
            dtype = torch.float16
            kw = {"variant": "fp16"}
            if fam == "sd":
                kw.update(safety_checker=None, requires_safety_checker=False)
        pipe = Pipe.from_pretrained(model_id, torch_dtype=dtype, **kw)
        vae = self.vae_for(model_id)
        if vae.lower() != "none":
            # "madebyollin/tae*" = tiny preview decoder (fast); anything else = a full
            # AutoencoderKL, e.g. sdxl-vae-fp16-fix (sharper; plain SDXL VAE overflows in FP16)
            from diffusers import AutoencoderKL, AutoencoderTiny
            Vae = AutoencoderTiny if vae.split("/")[-1].lower().startswith("tae") else AutoencoderKL
            try:
                pipe.vae = Vae.from_pretrained(vae, torch_dtype=dtype)
            except Exception as e:  # noqa: BLE001 - the model's own VAE still works, just slower
                print(f"[genai] VAE {vae} unavailable ({e}); using the model's own VAE", flush=True)
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        if fam != "flux":
            pipe.unet.to(memory_format=torch.channels_last)
        return pipe, fam

    def _try(self, model_id):
        t = time.time()
        self.pipe, self.fam = self._build(model_id)
        self.model_id = model_id
        self._generate("a robot", seed=0)               # warm-up: kernels + allocator
        _, ms = self._generate("a friendly robot waving", seed=1)
        print(f"[genai] {model_id} ready in {time.time() - t:.0f}s, {ms:.0f} ms per image "
              f"({self.steps_for()} steps, {self.size_for()} px)", flush=True)
        return ms

    def load(self):
        try:
            ms = self._try(self.wanted)
            if self.max_s and ms / 1000 > self.max_s and self.fallback:
                self.note = f"{self.wanted.split('/')[-1]} took {ms / 1000:.1f} s per image"
                print(f"[genai] {self.note} (> {self.max_s:.0f} s): switching to {self.fallback}", flush=True)
                self._free()
                self._try(self.fallback)
        except Exception as e:  # noqa: BLE001
            if not self.fallback or self.model_id == self.fallback:
                raise
            err = str(e)
            name = self.wanted.split('/')[-1]
            if "401" in err or "gated" in err.lower() or "GatedRepo" in type(e).__name__:
                self.note = f"{name} needs a Hugging Face login (see README: FLUX.1-schnell)"
            elif "out of memory" in err.lower():
                self.note = f"{name} did not fit in GPU memory"
            elif any(k in err.lower() for k in ("does not appear to have", "not found", "offline", "not cached")):
                self.note = f"{name} is not downloaded yet (./setup.sh models)"
            else:
                self.note = f"{name} unavailable: {err.splitlines()[0][:100]}"
            print(f"[genai] {self.note}; using {self.fallback}", flush=True)
            self._free()
            self._try(self.fallback)

    def _free(self):
        self.pipe = None
        gc.collect()
        torch.cuda.empty_cache()

    def unload(self):
        with self.lock:
            self._free()
        print("[genai] unloaded", flush=True)

    # ------------------------------------------------------------- generating
    def vae_for(self, model_id):
        if model_id == self.wanted and self.vae_main:
            return self.vae_main
        if model_id == self.fallback and self.fb_vae:
            return self.fb_vae
        return TINY_VAE[family(model_id)]

    def steps_for(self):
        # turbo/schnell models are distilled: SD(XL)-Turbo is best at 1 step unless the
        # tier asks for more; FLUX.1-schnell is made for 4
        if self.model_id == self.wanted:
            return self.steps
        if self.model_id == self.fallback and self.fb_steps:
            return self.fb_steps
        return 4 if family(self.model_id) == "flux" else 1

    def size_for(self):
        return self.size if self.model_id == self.wanted else 512

    def _generate(self, prompt, seed=None):
        g = torch.Generator("cuda").manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
        size, steps = self.size_for(), self.steps_for()
        kw = dict(prompt=prompt, num_inference_steps=steps, guidance_scale=0.0,
                  width=size, height=size, generator=g)
        if self.fam == "flux":
            kw["max_sequence_length"] = 256
        torch.cuda.synchronize()
        t = time.time()
        img = self.pipe(**kw).images[0]
        torch.cuda.synchronize()
        self.last_ms = (time.time() - t) * 1000
        return img, self.last_ms

    def generate(self, prompt, seed=None):
        with self.lock:
            img, ms = self._generate(prompt, seed)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), ms

    def info(self):
        return {"model": self.model_id.split("/")[-1], "steps": self.steps_for(),
                "size": self.size_for(), "note": self.note}
