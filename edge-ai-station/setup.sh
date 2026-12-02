#!/usr/bin/env bash
# One-time setup for the Edge AI Station on any Jetson: Orin Nano / NX / AGX Orin
# (JetPack 6) and Jetson AGX Thor (JetPack 7).
#   ./setup.sh            everything (checks + python deps + models for THIS board)
#   ./setup.sh check      only show what was detected and what is missing
#   ./setup.sh deps       python venv only
#   ./setup.sh models     download models + build TensorRT engines only
# Picks models for the board automatically (station/device.py); override with
# STATION_TIER=nano|nx|agx|agx64|thor, on the command line or in station.env (one
# VAR=value per line; run.sh reads it too). Safe to re-run: finished steps are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
[ -f "$HERE/station.env" ] && { set -a; . "$HERE/station.env"; set +a; }
VENV="$HERE/.venv"
MODELS="$HERE/models"
PY="$VENV/bin/python"
mkdir -p "$MODELS"
export HF_HOME="$MODELS/hf"

say()  { printf '\n\033[1;35m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m  ! %s\033[0m\n' "$*"; }

# ------------------------------------------------------------------ what board is this
L4T="$(head -1 /etc/nv_tegra_release 2>/dev/null | grep -oE 'R[0-9]+' | tr -d R || true)"
CUDA="$(grep -m1 -oE '"version" *: *"[0-9]+\.[0-9]+' /usr/local/cuda/version.json 2>/dev/null | grep -oE '[0-9]+\.[0-9]+$' || true)"
MODEL="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo unknown)"
case "$L4T" in
  36) JP=6 ;;
  38|39) JP=7 ;;
  *) JP="?" ;;
esac
# PyTorch with CUDA for this JetPack (override with TORCH_INDEX=..., or drop wheels in ./wheels)
TORCH_INDEX_SET="${TORCH_INDEX:-}"
if [ -z "${TORCH_INDEX:-}" ]; then
  case "$CUDA" in
    12.*) TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126" ;;          # JetPack 6
    13.*) TORCH_INDEX="https://download.pytorch.org/whl/cu${CUDA/./}" ;;    # JetPack 7: cu130 / cu132
    *)    TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126" ;;
  esac
fi

check() {
  say "board"
  echo "  module   : $MODEL"
  echo "  L4T      : R${L4T:-?}  (JetPack $JP)   CUDA ${CUDA:-?}   python $(python3 -c 'import platform;print(platform.python_version())')"
  echo "  torch    : $TORCH_INDEX"
  local ok=1
  python3 -c "import ensurepip" 2>/dev/null || { warn "python venv support missing: sudo apt install -y python3-venv python3-pip"; ok=0; }
  command -v git >/dev/null || { warn "git missing: sudo apt install -y git"; ok=0; }
  python3 -c "import tensorrt" 2>/dev/null \
    && echo "  TensorRT : $(python3 -c 'import tensorrt;print(tensorrt.__version__)')" \
    || warn "TensorRT python bindings not found (sudo apt install -y nvidia-jetpack). Pose/NanoOWL will fall back to PyTorch."
  command -v ollama >/dev/null && echo "  Ollama   : $(ollama --version 2>/dev/null | tail -1)" \
    || warn "Ollama not installed (setup will install it: curl -fsSL https://ollama.com/install.sh | sh)"
  ls /opt/ros 2>/dev/null | grep -qE 'humble|jazzy' && echo "  ROS 2    : $(ls /opt/ros | tr '\n' ' ')" \
    || warn "ROS 2 not found: optional (Robot Mirror still works, just no /joint_states topic)"
  lsusb 2>/dev/null | grep -qi '8086:0b' && echo "  camera   : Intel RealSense found" \
    || warn "no RealSense on USB right now (plug a D455 into a USB-3 port; a webcam also works)"
  # tier + disk need come from station/device.py (stdlib only, so the system python works)
  local tier need
  tier="$(python3 -c 'from station.device import profile; p=profile(); print(p["tier"], p.get("disk_gb", 40))' 2>/dev/null || echo "? 40")"
  need="${tier#* }"; tier="${tier%% *}"
  echo "  tier     : $tier$([ -n "${STATION_TIER:-}" ] && echo ' (pinned by STATION_TIER)')   ->   python3 -m station.device shows every model"
  local free_gb have; free_gb="$(df -BG --output=avail "$HERE" | tail -1 | tr -dc 0-9)"
  have="$(du -sBG "$MODELS" "$VENV" 2>/dev/null | awk '{s+=$1} END {print s+0}')"   # already downloaded
  echo "  disk     : ${free_gb} GB free (tier '$tier' needs ~${need} GB; ${have} GB of it already here)"
  if [ "$((free_gb + have))" -lt "$need" ]; then
    warn "not enough disk for tier '$tier'. The AGX Orin dev kit's 64 GB eMMC is too small for it:"
    warn "  clone onto an NVMe SSD, or pin a smaller tier:  echo STATION_TIER=agx >> station.env"
    ok=0
  fi
  # Full speed: MAXN power mode + jetson_clocks (fixed clocks = steady frame rates)
  local pm; pm="$(nvpmodel -q 2>/dev/null | grep -m1 -oE 'Power Mode: *[A-Za-z0-9_]+' | sed 's/.*: *//' || true)"
  if [ -n "$pm" ]; then
    case "$pm" in MAXN*) echo "  power    : $pm" ;;
      *) warn "power mode is $pm, not MAXN: sudo nvpmodel -m 0 && sudo jetson_clocks (reboot if asked)" ;; esac
  fi
  # JetPack 6.0 has CUDA 12.2; the PyTorch wheels need JetPack 6.1/6.2 (CUDA 12.6)
  if [ "$JP" = 6 ] && [ -z "$TORCH_INDEX_SET" ] && [[ "$CUDA" =~ ^12\.[0-5]$ ]] \
     && ! ls "$HERE"/wheels/torch-*.whl >/dev/null 2>&1; then
    warn "CUDA $CUDA (JetPack 6.0): the PyTorch wheels need JetPack 6.2. Upgrade first (NVIDIA's"
    warn "  'Upgrade JetPack 6.0 to 6.2' guide, or reflash with SDK Manager), then re-run ./setup.sh"
    ok=0
  fi
  [ "$ok" = 1 ] || { echo; echo "Fix the items marked ! above, then re-run ./setup.sh"; exit 1; }
}

deps() {
  say "python venv ($VENV)"
  # --system-site-packages: TensorRT python bindings + ROS 2 rclpy come from the OS
  [ -x "$PY" ] || python3 -m venv --system-site-packages "$VENV"
  "$PY" -m pip install -q --upgrade pip wheel
  if ! "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    if ls "$HERE"/wheels/torch-*.whl >/dev/null 2>&1; then
      "$PY" -m pip install -q "numpy<2" "$HERE"/wheels/torch-*.whl "$HERE"/wheels/torchvision-*.whl
    else
      "$PY" -m pip install -q "numpy<2" torch torchvision --index-url "$TORCH_INDEX"
    fi
  fi
  "$PY" -m pip install -q -r "$HERE/requirements.txt"
  # MediaPipe (finger tracking) without its opencv-contrib dependency: OpenCV is already here
  "$PY" -m pip install -q --no-deps "mediapipe>=1.2,<2"
  "$PY" -m pip install -q "absl-py>=2" "flatbuffers>=24" sounddevice
  # torch.onnx.export imports onnxscript on newer PyTorch; without it the NanoOWL engine build fails
  "$PY" -m pip install -q onnxscript
  # NanoOWL (open-vocabulary detection) + torch2trt, straight from NVIDIA-AI-IOT.
  # torch2trt is only needed for the TensorRT engine; NanoOWL runs without it.
  if ! "$PY" -c "import nanoowl" 2>/dev/null; then
    "$PY" -m pip install -q --no-build-isolation "git+https://github.com/NVIDIA-AI-IOT/torch2trt" \
      || warn "torch2trt did not install; AI Detect will use PyTorch instead of TensorRT"
    "$PY" -m pip install -q --no-build-isolation --no-deps "git+https://github.com/NVIDIA-AI-IOT/nanoowl"
  fi
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'; print('torch', torch.__version__, 'CUDA ok,', torch.cuda.get_device_name(0))"
}

models() {
  [ -x "$PY" ] || { echo "run ./setup.sh deps first"; exit 1; }
  local P; P="$("$PY" -m station.device)"
  get() { echo "$P" | "$PY" -c "import json,sys; print(json.load(sys.stdin).get('$1', ''))"; }
  say "device: $(get module)  ->  tier '$(get tier)' ($(get mem_gb) GB)"

  say "pose: $(get pose_model) -> TensorRT"
  "$PY" - <<EOF || warn "pose TensorRT export failed; the station will run the PyTorch model on the GPU"
from station.device import profile
from station.pose import PoseEngine
print(PoseEngine(profile(), "$MODELS").build())
EOF
  ( cd "$MODELS" && "$PY" -c "from ultralytics import YOLO; YOLO('$(get pose_model).pt')" >/dev/null )  # .pt for the fallback

  say "Robot Mirror fingers: MediaPipe hand landmarker"
  mkdir -p "$MODELS/hands"
  [ -f "$MODELS/hands/hand_landmarker.task" ] || curl -fsSL -o "$MODELS/hands/hand_landmarker.task" \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

  say "AI Detect: $(get owl_model)"
  "$PY" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$(get owl_model)", allow_patterns=["*.json", "*.txt", "*.safetensors"])
EOF
  local OWL="$MODELS/owl_image_encoder_patch32.engine"
  local TRT_MAJOR; TRT_MAJOR="$("$PY" -c 'import tensorrt;print(tensorrt.__version__.split(".")[0])' 2>/dev/null || echo 0)"
  if [ -f "$OWL" ]; then
    echo "  engine already built"
  elif [ "$TRT_MAJOR" = 10 ] && "$PY" -c "import torch2trt" 2>/dev/null; then
    PATH="/usr/src/tensorrt/bin:$PATH" "$PY" -m nanoowl.build_image_encoder_engine "$OWL" \
      --model_name "$(get owl_model)" --fp16_mode True || true
    [ -s "$OWL" ] || { rm -f "$OWL"; warn "NanoOWL engine build failed; AI Detect will use PyTorch"; }
  else
    # TensorRT 11 (JetPack 7.2) removed the --fp16 flag NanoOWL's builder relies on
    warn "TensorRT $TRT_MAJOR.x: skipping the NanoOWL engine; AI Detect runs the encoder in PyTorch"
  fi

  say "Generative AI: $(get sd_model) (+ fallback: $(get sd_fallback))"
  "$PY" - <<EOF || warn "image model download incomplete; see above"
import sys
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from station.genai import TINY_VAE, family

def patterns(m):
    if family(m) == "flux":   # diffusers folders only (skips the 24 GB single-file duplicate)
        return ["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*",
                "tokenizer/*", "tokenizer_2/*", "transformer/*", "vae/*"]
    return ["*.json", "*.txt", "*fp16.safetensors"]

def vae_patterns(v):           # full VAEs: just the safetensors weights, not the .bin/.ckpt copies
    return None if v.split("/")[-1].lower().startswith("tae") else ["*.json", "diffusion_pytorch_model.safetensors"]

main, vae, fb, fb_vae = "$(get sd_model)", "$(get sd_vae)", "$(get sd_fallback)", "$(get sd_fallback_vae)"
ok = True
fallback = (fb, fb_vae or TINY_VAE[family(fb)]) if fb not in ("", "None") else (None, None)
for m, v in (fallback, (main, vae)):
    if not m:
        continue
    try:
        snapshot_download(m, allow_patterns=patterns(m))
        if v and v.lower() != "none":
            snapshot_download(v, allow_patterns=vae_patterns(v))
        print("  ok:", m, "+", v or "its own VAE")
    except (GatedRepoError, RepositoryNotFoundError) as e:
        ok = False
        print(f"""
  ! {m} needs a (free) Hugging Face login and one click to accept its licence:
      1. sign in at https://huggingface.co and open https://huggingface.co/{m}
      2. click "Agree and access repository"
      3. on this Jetson:  $VENV/bin/hf auth login     (paste a read token)
      4. re-run:          ./setup.sh models
    Until then the station uses the fallback model.""")
sys.exit(0 if ok else 1)
EOF
  say "speech: whisper $(get whisper) + piper voice"
  "$PY" - <<EOF
from faster_whisper import WhisperModel
WhisperModel("$(get whisper)", device="cpu", compute_type="int8", download_root="$MODELS/whisper")
from huggingface_hub import hf_hub_download
for f in ("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"):
    hf_hub_download("rhasspy/piper-voices", "en/en_US/lessac/medium/" + f, local_dir="$MODELS/piper")
EOF

  say "Ask the Camera: $(get vlm) via Ollama"
  if ! command -v ollama >/dev/null; then
    echo "  installing Ollama (asks for your sudo password)"
    curl -fsSL https://ollama.com/install.sh | sh
  fi
  "$HERE/run.sh" ollama
  ollama pull "$(get vlm)"
  say "desktop icon"
  "$HERE/run.sh" desktop || warn "could not install the desktop icon (run ./run.sh desktop later)"
  say "done -- double-click 'Edge AI Station' on the Jetson's desktop, or: ./run.sh kiosk"
}

case "${1:-all}" in
  check) check ;;
  deps) check; deps ;;
  models) models ;;
  all) check; deps; models ;;
  *) echo "usage: $0 [check|deps|models|all]"; exit 2 ;;
esac
