"""Generative AI: text-to-image in about a second with SD-Turbo / SDXL-Turbo.

Single denoising step (adversarial diffusion distillation) plus a tiny VAE decoder
(TAESD), FP16 on the GPU. SD-Turbo on Orin Nano / NX, SDXL-Turbo on AGX Orin.
"""
import gc
import io
import threading
import time

import torch


class GenAI:
    def __init__(self, prof):
        self.model_id = prof["sd_model"]
        self.vae_id = prof["sd_vae"]
        self.size = int(prof["sd_size"])
        self.pipe = None
        self.lock = threading.Lock()
        self.last_ms = 0.0

    @property
    def loaded(self):
        return self.pipe is not None

    def load(self):
        # Import the concrete pipeline: AutoPipeline imports every pipeline in diffusers, some of
        # which need a newer transformers than NanoOWL works with.
        from diffusers import AutoencoderTiny
        if "xl" in self.model_id.lower():
            from diffusers import StableDiffusionXLPipeline as Pipe
        else:
            from diffusers import StableDiffusionPipeline as Pipe
        t = time.time()
        pipe = Pipe.from_pretrained(self.model_id, torch_dtype=torch.float16, variant="fp16",
                                    safety_checker=None, requires_safety_checker=False) \
            if Pipe.__name__ == "StableDiffusionPipeline" else \
            Pipe.from_pretrained(self.model_id, torch_dtype=torch.float16, variant="fp16")
        pipe.vae = AutoencoderTiny.from_pretrained(self.vae_id, torch_dtype=torch.float16)
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        pipe.unet.to(memory_format=torch.channels_last)
        self.pipe = pipe
        self.generate("a robot", seed=0)          # warm-up: cuDNN autotune + allocator
        print(f"[genai] {self.model_id} ready in {time.time() - t:.0f}s", flush=True)

    def unload(self):
        with self.lock:
            self.pipe = None
            gc.collect()
            torch.cuda.empty_cache()
        print("[genai] unloaded", flush=True)

    def generate(self, prompt, seed=None):
        with self.lock:
            g = torch.Generator("cuda").manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
            torch.cuda.synchronize()
            t = time.time()
            img = self.pipe(prompt=prompt, num_inference_steps=1, guidance_scale=0.0,
                            width=self.size, height=self.size, generator=g).images[0]
            torch.cuda.synchronize()
            self.last_ms = (time.time() - t) * 1000
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), self.last_ms
