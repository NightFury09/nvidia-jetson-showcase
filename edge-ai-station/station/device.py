"""Detect which Jetson we are on and pick models that fit it.

Every model choice lives in TIERS below. A tier is chosen from the module name and
total memory, and any field can be overridden with an environment variable, e.g.
    STATION_TIER=nx  STATION_VLM=qwen2.5vl:3b  STATION_SD=stabilityai/sd-turbo
Put such lines in edge-ai-station/station.env to make them stick (run.sh and setup.sh read it).
"""
import os
import re

# memory_mode:
#   "resident" -> every model stays loaded; tab switches are instant (16 GB+).
#   "swap"     -> only one *heavy* model (VLM or diffusion) is held at a time; the
#                 other is unloaded on tab switch (8 GB Orin Nano / small NX).
TIERS = {
    # Orin Nano 4/8 GB, Orin NX 8 GB
    "nano": {
        "label": "Jetson Orin Nano",
        "memory_mode": "swap",
        # Qwen2.5-VL-3B needs ~4.4 GB in Ollama (1.8 GB vision graph): too much next to
        # the other demos on 8 GB. Moondream2 is 1.2 GB and fully on the GPU.
        "vlm": "moondream",
        "sd_model": "stabilityai/sd-turbo",
        "sd_vae": "madebyollin/taesd",
        "sd_size": 512,
        "pose_model": "yolo11s-pose",       # lean TensorRT runner: 22 ms on Orin Nano
        "pose_imgsz": 480,
        "owl_model": "google/owlvit-base-patch32",
        "whisper": "tiny.en",
        "cam": (640, 480, 30),
        "disk_gb": 15,                      # free space setup.sh needs (models + venv)
    },
    # Orin NX 16 GB
    "nx": {
        "label": "Jetson Orin NX",
        "memory_mode": "resident",
        "vlm": "qwen2.5vl:3b",
        "sd_model": "stabilityai/sd-turbo",
        "sd_vae": "madebyollin/taesd",
        "sd_size": 512,
        "pose_model": "yolo11s-pose",
        "pose_imgsz": 640,
        "owl_model": "google/owlvit-base-patch32",
        "whisper": "base.en",
        "cam": (640, 480, 30),
        "disk_gb": 20,
    },
    # Jetson AGX Thor (T5000 128 GB / T4000 64 GB), JetPack 7
    "thor": {
        "label": "Jetson AGX Thor",
        "memory_mode": "resident",
        "vlm": "qwen2.5vl:7b",
        # FLUX.1-schnell (12B, Apache-2.0): far better images than the Turbo models.
        # Falls back to SDXL-Turbo if it can't load or a warm-up image takes > sd_max_s.
        "sd_model": "black-forest-labs/FLUX.1-schnell",
        "sd_vae": "madebyollin/taef1",
        "sd_size": 768,
        "sd_steps": 4,
        "sd_max_s": 8,
        "sd_fallback": "stabilityai/sdxl-turbo",
        "pose_model": "yolo11x-pose",
        "pose_imgsz": 640,
        "owl_model": "google/owlvit-base-patch32",
        "whisper": "small.en",
        "cam": (848, 480, 30),
        "disk_gb": 80,
    },
    # AGX Orin 32 GB (and Orin Industrial 64 GB if you pin STATION_TIER=agx)
    "agx": {
        "label": "Jetson AGX Orin",
        "memory_mode": "resident",
        "vlm": "qwen2.5vl:7b",
        # SDXL-Turbo at 2 steps with the full (FP16-safe) SDXL decoder: much sharper than
        # 1 step + the tiny preview decoder, still ~1-2 s per image. FLUX needs ~34 GB: no fit.
        "sd_model": "stabilityai/sdxl-turbo",
        "sd_vae": "madebyollin/sdxl-vae-fp16-fix",
        "sd_size": 512,
        "sd_steps": 2,
        "pose_model": "yolo11m-pose",
        "pose_imgsz": 640,
        "owl_model": "google/owlvit-base-patch32",
        "whisper": "base.en",
        "cam": (848, 480, 30),
        "disk_gb": 40,
    },
    # AGX Orin 64 GB
    "agx64": {
        "label": "Jetson AGX Orin 64GB",
        "memory_mode": "resident",
        "vlm": "qwen2.5vl:7b",
        # FLUX.1-schnell fits in 64 GB next to the other demos. Orin is ~4x slower than Thor,
        # so 512 px (not 768) and a 15 s cap; slower than that -> the agx SDXL-Turbo setup.
        "sd_model": "black-forest-labs/FLUX.1-schnell",
        "sd_vae": "madebyollin/taef1",
        "sd_size": 512,
        "sd_steps": 4,
        "sd_max_s": 15,
        "sd_fallback": "stabilityai/sdxl-turbo",
        "sd_fallback_vae": "madebyollin/sdxl-vae-fp16-fix",
        "sd_fallback_steps": 2,
        "pose_model": "yolo11l-pose",
        "pose_imgsz": 640,
        "owl_model": "google/owlvit-base-patch32",
        "whisper": "small.en",
        "cam": (848, 480, 30),
        "disk_gb": 80,
    },
}

ENV_OVERRIDES = {
    "vlm": "STATION_VLM",
    "sd_model": "STATION_SD",
    "sd_vae": "STATION_SD_VAE",
    "sd_size": "STATION_SD_SIZE",
    "sd_steps": "STATION_SD_STEPS",
    "sd_max_s": "STATION_SD_MAX_S",
    "sd_fallback": "STATION_SD_FALLBACK",
    "sd_fallback_vae": "STATION_SD_FALLBACK_VAE",
    "sd_fallback_steps": "STATION_SD_FALLBACK_STEPS",
    "pose_model": "STATION_POSE",
    "whisper": "STATION_WHISPER",
    "memory_mode": "STATION_MEMORY_MODE",
}


def _read(path, default=""):
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="ignore").strip("\x00\n ")
    except OSError:
        return default


def module_name():
    return _read("/proc/device-tree/model", "unknown device")


def total_mem_gb():
    m = re.search(r"MemTotal:\s+(\d+)", _read("/proc/meminfo"))
    return int(m.group(1)) / 1024 / 1024 if m else 0.0


def pick_tier(model, mem_gb):
    name = model.lower()
    if "thor" in name:          # "NVIDIA Jetson AGX Thor Developer Kit" / "NVIDIA Jetson Thor ..."
        return "thor"
    if "agx" in name or mem_gb > 24:
        # MemTotal reads ~61 GB on the 64 GB module and ~30 GB on the 32 GB one
        return "agx64" if mem_gb > 48 else "agx"
    if "nx" in name and mem_gb > 12:
        return "nx"
    if mem_gb > 12:
        return "nx"
    return "nano"


def profile():
    model = module_name()
    mem = total_mem_gb()
    tier = os.environ.get("STATION_TIER") or pick_tier(model, mem)
    if tier not in TIERS:
        raise SystemExit(f"STATION_TIER must be one of {list(TIERS)}, got {tier!r}")
    p = dict(TIERS[tier])
    for key, env in ENV_OVERRIDES.items():
        if os.environ.get(env):
            p[key] = os.environ[env]
    p.update(tier=tier, module=model, mem_gb=round(mem, 1))
    return p


if __name__ == "__main__":
    import json
    print(json.dumps(profile(), indent=2))
