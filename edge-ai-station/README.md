# Edge AI Station

Five on-device AI demos behind one touch UI, on **any JetPack 6 Jetson** (Orin Nano, Orin NX, AGX Orin). No internet, nothing in the cloud.

| Tab | What visitors do | Model (picked per board) |
|---|---|---|
| **Ask the Camera** | Hold the button and ask out loud; the camera answers and can narrate the scene | Qwen2.5-VL 3B/7B or Moondream2 (Ollama) + Whisper + Piper |
| **Generative AI** | Type or say a prompt and get an image in about a second | SD-Turbo / SDXL-Turbo, 1 step + TAESD |
| **Pose** | Live skeletons for everyone in view | YOLO11-pose, TensorRT FP16 |
| **AI Detect** | Name any object; it is boxed with its distance | NanoOWL (OWL-ViT), TensorRT |
| **Robot Mirror** 🆕 | A dual-arm robot copies your arms, torso and head; *Strike the Pose* game | YOLO11-pose + RealSense depth → IK → ROS 2 `/joint_states` |

The station idles on **Robot Mirror** with a "Wave at the robot" banner, so anyone walking past sees the robot copy them. That loop is what pulls people in.

## Quick start

```bash
cd edge-ai-station
./setup.sh          # venv + models for THIS board (one-off, needs internet, ~20-40 min)
./run.sh            # -> http://<jetson-ip>:8020
./run.sh kiosk      # full-screen UI on the Jetson's own display
```

`kiosk` also works over SSH, but someone must be **logged into the Jetson's desktop**: it can't draw on the login screen.

### Booth mode (power on → demo running)

```bash
./run.sh autostart   # station + kiosk start at desktop login
sudo sed -i 's/^#\?\s*AutomaticLoginEnable.*/AutomaticLoginEnable = true/; s/^#\?\s*AutomaticLogin =.*/AutomaticLogin = rptech/' /etc/gdm3/custom.conf
```

Optional, on the booth unit only: keep the screen from blanking or locking during the show.

```bash
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.desktop.screensaver lock-enabled false
```

Plug an **Intel RealSense D455** into a USB-3 port. A USB webcam also works (no depth, so Robot Mirror runs in 2-D), and without any camera a test card keeps the UI usable.

## Runs on any Jetson: the model tiers

`station/device.py` reads the module name and memory and picks a tier:

| Tier | Boards | VLM | Image model | Pose | Memory mode |
|---|---|---|---|---|---|
| `nano` | Orin Nano 4/8 GB, Orin NX 8 GB | moondream ¹ | SD-Turbo | yolo11n-pose @480 | **swap**: VLM and diffusion take turns |
| `nx` | Orin NX 16 GB | qwen2.5vl:3b | SD-Turbo | yolo11s-pose | resident |
| `agx` | AGX Orin 32/64 GB, Thor | qwen2.5vl:7b | SDXL-Turbo | yolo11m-pose | resident: all five loaded at once |

¹ Qwen2.5-VL-3B needs ~4.4 GB inside Ollama (its vision graph alone is 1.8 GB), which doesn't fit next to the other demos on 8 GB. Moondream2 is 1.2 GB and runs fully on the GPU; it is prompted in its raw `Question/Answer` format because its Ollama chat template returns empty answers.

In **swap** mode the light models (pose, NanoOWL, speech) stay loaded, and opening *Ask the Camera* or *Generative AI* swaps the matching heavy model in (a few seconds on first open). Every choice can be overridden:

```bash
STATION_TIER=nx ./run.sh
STATION_VLM=gemma3:4b STATION_SD=stabilityai/sd-turbo ./run.sh
STATION_CAMERA=webcam STATION_WEBCAM=0 ./run.sh
```

TensorRT engines are built **on the board that runs them** (they are GPU-specific). Moving to a different Jetson means running `./setup.sh models` there.

## Measured on Orin Nano 8 GB Super (`nano` tier, D455)

| | |
|---|---|
| Robot Mirror / Pose | 26–30 fps, ~25 ms pose inference, `/joint_states` 29.7 Hz |
| AI Detect (NanoOWL) | ~13 fps, ~37 ms per frame |
| Generative AI (SD-Turbo 512²) | 0.5–0.76 s per image, ~9 s to load on tab open |
| Ask the Camera (moondream) | first word ~0.15–0.2 s when warm, 43–52 tok/s; Piper TTS ~0.3 s |

## ROS 2

When ROS 2 (Humble or Jazzy) is installed, `run.sh` sources it and the station publishes:

| Topic | Type | |
|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | Robot Mirror joints, ~30 Hz |
| `/edge_ai/people` | `std_msgs/String` (JSON) | pose keypoints |
| `/edge_ai/detections` | `std_msgs/String` (JSON) | NanoOWL label, score, distance |
| `/edge_ai/caption` | `std_msgs/String` | the VLM's last answer |

To show the same robot in RViz on the Jetson (or any ROS 2 machine on the LAN with the same `ROS_DOMAIN_ID`):

```bash
./run.sh rviz
```

The Robot Mirror's joint names and signs match `/robot.urdf`, so a real dual-arm robot can subscribe to `/joint_states` too.

## Layout

```
station/app.py        FastAPI server, vision loop, model loader
station/device.py     board detection + model tiers
station/camera.py     RealSense (colour + aligned depth) / webcam / test card
station/pose.py       YOLO11-pose TensorRT, mirror IK, Strike-the-Pose game
station/detect.py     NanoOWL open-vocabulary detection
station/genai.py      SD-Turbo / SDXL-Turbo
station/ask.py        Ollama VLM + faster-whisper + Piper
station/robot.py      URDF generated from the same dimensions the browser uses
station/ros_bridge.py optional ROS 2 publishers
web/                  touch UI (three.js vendored, so it works offline)
```

`models/` (weights, engines) and `.venv/` are not committed.

## Mic note

Browsers only allow the microphone on `localhost` or HTTPS. The kiosk (`./run.sh kiosk`) is fine. To use the voice features from a phone or laptop, run `STATION_HTTPS=1 ./run.sh` and accept the self-signed certificate.
