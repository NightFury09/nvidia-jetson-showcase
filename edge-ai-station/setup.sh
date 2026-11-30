#!/usr/bin/env bash
# One-time setup for the Edge AI Station on any JetPack 6 Jetson.
#   ./setup.sh            everything (deps + models for THIS device's tier)
#   ./setup.sh deps       python venv only
#   ./setup.sh models     download models + build TensorRT engines only
# Picks models for the board automatically (see station/device.py); override with
# STATION_TIER=nano|nx|agx. Safe to re-run: finished steps are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
VENV="$HERE/.venv"
MODELS="$HERE/models"
PY="$VENV/bin/python"
mkdir -p "$MODELS"
export HF_HOME="$MODELS/hf"

# PyTorch for JetPack 6 (CUDA 12.6). Put local wheels in ./wheels to install offline.
TORCH_INDEX="${TORCH_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}"

say() { printf '\n\033[1;35m==> %s\033[0m\n' "$*"; }

deps() {
  say "python venv ($VENV)"
  # system site-packages: TensorRT python bindings + ROS 2 rclpy come from the OS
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
  # NanoOWL (open-vocabulary detection) + torch2trt, straight from NVIDIA-AI-IOT
  if ! "$PY" -c "import nanoowl" 2>/dev/null; then
    "$PY" -m pip install -q --no-build-isolation "git+https://github.com/NVIDIA-AI-IOT/torch2trt"
    "$PY" -m pip install -q --no-build-isolation "git+https://github.com/NVIDIA-AI-IOT/nanoowl"
  fi
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'; print('torch', torch.__version__, 'CUDA ok')"
}

models() {
  [ -x "$PY" ] || { echo "run ./setup.sh deps first"; exit 1; }
  local P; P="$("$PY" -m station.device)"
  get() { echo "$P" | "$PY" -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }
  say "device: $(get module)  ->  tier '$(get tier)' ($(get mem_gb) GB)"

  say "pose: $(get pose_model) -> TensorRT"
  "$PY" - <<EOF
from station.device import profile
from station.pose import PoseEngine
print(PoseEngine(profile(), "$MODELS").build())
EOF

  say "AI Detect: NanoOWL image encoder -> TensorRT"
  local OWL="$MODELS/owl_image_encoder_patch32.engine"
  if [ ! -f "$OWL" ]; then
    PATH="/usr/src/tensorrt/bin:$PATH" "$PY" -m nanoowl.build_image_encoder_engine "$OWL" \
      --model_name "$(get owl_model)" --fp16_mode True
  fi

  say "Generative AI: $(get sd_model) + tiny VAE"
  "$PY" - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$(get sd_model)", allow_patterns=["*.json", "*.txt", "*fp16.safetensors"])
snapshot_download("$(get sd_vae)")
snapshot_download("$(get owl_model)", allow_patterns=["*.json", "*.txt", "*.safetensors"])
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
  "$HERE/run.sh" ollama
  ollama pull "$(get vlm)"
  say "done -- start with ./run.sh"
}

case "${1:-all}" in
  deps) deps ;;
  models) models ;;
  all) deps; models ;;
  *) echo "usage: $0 [deps|models|all]"; exit 2 ;;
esac
