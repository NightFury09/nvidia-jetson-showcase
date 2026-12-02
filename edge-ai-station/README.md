# Edge AI Station

Five on-device AI demos behind one touch screen, on **any NVIDIA Jetson**: Orin Nano, Orin NX, AGX Orin (JetPack 6) and AGX Thor (JetPack 7). No internet and nothing in the cloud once it is set up.

| Tab | What visitors do | Runs on |
|---|---|---|
| **Ask the Camera** | Hold the button and ask out loud; the camera answers and can narrate the scene | VLM via Ollama + Whisper + Piper |
| **Generative AI** | Type or say a prompt and get an image in seconds | SD-Turbo (Orin Nano/NX), SDXL-Turbo (AGX Orin 32 GB), FLUX.1-schnell (AGX Orin 64 GB, Thor) |
| **Pose** | Live skeletons for everyone in view | YOLO11-pose on TensorRT |
| **AI Detect** | Name any object; it is boxed with its distance | NanoOWL (OWL-ViT) + RealSense depth |
| **Robot Mirror** | A robot copies your arms, wrists, fingers, thumb, legs, torso and head; *Strike the Pose* game | pose + hand tracking + depth → IK → ROS 2 `/joint_states` |

When nobody touches the screen, it falls back to **Robot Mirror** with a "Wave at the robot" banner, so anyone walking past sees the robot copy them.

---

## Setting it up on a Jetson

### 1. What you need

| | |
|---|---|
| Jetson | Orin Nano 8 GB, Orin NX, AGX Orin, or AGX Thor, flashed with **JetPack 6.x** (Orin) or **JetPack 7.x** (Thor) |
| Camera | **Intel RealSense D455** (D435 also works) on a **USB-3** port. A USB webcam works too; without depth, Robot Mirror runs in 2-D and AI Detect shows no distances. |
| Display | Monitor or touch screen on the Jetson, logged into the desktop (for the full-screen kiosk) |
| Network | Internet **during setup only**: ~15 GB of downloads on Orin Nano, ~40 GB on AGX Orin 32 GB, ~70 GB on AGX Orin 64 GB / Thor |
| Disk | Free space for those downloads. The AGX Orin dev kit's built-in 64 GB eMMC is **not enough for the 64 GB tier**: use an NVMe SSD (see the AGX Orin notes) |
| Optional | ROS 2 (Humble on JetPack 6, Jazzy on JetPack 7) for the `/joint_states` topics and RViz. A USB mic or speakerphone and speakers for Ask the Camera. |

### 2. System packages (once per Jetson)

```bash
sudo apt update
sudo apt install -y git curl python3-venv python3-pip nvidia-jetpack
```

`nvidia-jetpack` brings CUDA, cuDNN and TensorRT (most flashed images already have it).

Then run the board at full performance:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

On Orin Nano/NX "Super", choose **MAXN SUPER** in the power-mode menu instead of `-m 0`.

### 3. Get the code and run setup

```bash
git clone -b main https://github.com/NightFury09/nvidia-jetson-showcase.git
cd nvidia-jetson-showcase/edge-ai-station
./setup.sh
```

`setup.sh` first prints what it found (board, JetPack, CUDA, TensorRT, Ollama, ROS 2, camera, disk space) and stops if a required package is missing. It then:

1. creates `.venv` and installs the **PyTorch build that matches the JetPack**:
   - JetPack 6: `pypi.jetson-ai-lab.io/jp6/cu126`
   - JetPack 7: `download.pytorch.org/whl/cu130` or `cu132`
2. installs the Python packages, NanoOWL and MediaPipe;
3. picks the **models for this board** (see the tiers below) and downloads them;
4. builds the TensorRT engines **on this board**. Engines are GPU-specific and can't be copied between Jetsons.
5. installs Ollama if it's missing (asks for sudo) and pulls the vision-language model.

It takes 20–40 minutes. Re-running it is safe: finished steps are skipped. `./setup.sh check` shows the detection without installing anything.

### 4. Run it

**On the Jetson's desktop (no SSH needed):** `setup.sh` puts an **Edge AI Station** icon on the desktop and in the app menu.

- **Double-click it:** starts the station and opens it full screen. The camera demos are ready in about 15 s.
- **Right-click it:**
  - **Open in a window:** the same UI in a normal, resizable window.
  - **Stop the station:** stops everything and closes the window.
- **Leave full screen:** press **Alt+F4**.

The first time, GNOME may ask you to *Allow Launching*: right-click the icon and choose **Allow Launching**. To reinstall the icon, run `./run.sh desktop`.

**From a terminal (on the Jetson or over SSH):**

```bash
./run.sh            # start the station  ->  http://<jetson-ip>:8020
./run.sh kiosk      # full screen on the Jetson's monitor (works from SSH too)
./run.sh status     # what's running
./run.sh window     # same, in a normal window
./run.sh quit       # stop the station and close its window
./run.sh stop       # stop the station only
./run.sh logs       # follow the log
```

Models load in the background after start; each tab shows its own loading status. Robot Mirror is ready in about 15 s.

`kiosk` needs someone **logged into the Jetson's desktop**. It can't draw on the login screen.

### 5. Booth mode: power on → demo running

```bash
./run.sh autostart     # start the station + kiosk whenever the desktop logs in
sudo sed -i 's/^#\?\s*AutomaticLoginEnable.*/AutomaticLoginEnable = true/; s/^#\?\s*AutomaticLogin =.*/AutomaticLogin = rptech/' /etc/gdm3/custom.conf
```

The `sed` line turns on automatic desktop login; replace `rptech` with your user name. Optionally, on the booth unit only, keep the screen from blanking or locking during the show:

```bash
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.desktop.screensaver lock-enabled false
```

---

## Model tiers: how it fits any Jetson

`station/device.py` reads the module name and memory and picks a tier. Check what it picked with `.venv/bin/python -m station.device`.

| Tier | Boards | Ask the Camera | Generative AI | Pose | Memory mode |
|---|---|---|---|---|---|
| `nano` | Orin Nano 4/8 GB, Orin NX 8 GB | moondream ¹ | SD-Turbo | yolo11s-pose @480 | **swap** |
| `nx` | Orin NX 16 GB | qwen2.5vl:3b | SD-Turbo | yolo11s-pose | resident |
| `agx` | AGX Orin 32 GB | qwen2.5vl:7b | SDXL-Turbo, 2 steps, full VAE ³ | yolo11m-pose | resident |
| `agx64` | AGX Orin 64 GB | qwen2.5vl:7b | **FLUX.1-schnell** @512 ² | yolo11l-pose | resident |
| `thor` | AGX Thor (T5000 / T4000) | qwen2.5vl:7b | **FLUX.1-schnell** @768 ² | yolo11x-pose | resident |

- **swap:** the VLM and the image model take turns in memory; opening one of those tabs loads it in a few seconds.
- **resident:** all five demos stay loaded, so tab switches are instant.

Every tier also runs MediaPipe finger tracking (CPU), NanoOWL and Whisper/Piper.

¹ Qwen2.5-VL-3B needs ~4.4 GB inside Ollama (its vision graph alone is 1.8 GB), which doesn't fit next to the other demos on 8 GB. Moondream2 needs 1.2 GB and runs fully on the GPU. It's prompted in its raw `Question/Answer` format because its Ollama chat template returns empty answers.

² FLUX.1-schnell is a 12B model, a generation ahead of the Turbo models in image quality (faces, hands, readable text). It runs at 4 steps: 768 px on Thor, 512 px on AGX Orin 64 GB. If it can't load, or its warm-up image is too slow (over 8 s on Thor, 15 s on AGX Orin), the station switches to **SDXL-Turbo** automatically, and the Generative AI tab says why. It needs a one-time Hugging Face login (see **FLUX.1-schnell** below).

³ The Turbo models normally run with a *tiny* preview decoder (TAESD), which is fast but blurs fine detail. AGX Orin has the headroom for the full SDXL decoder ([`sdxl-vae-fp16-fix`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix), the version that doesn't overflow in FP16) and a second step, which gives visibly sharper images. The same setup is the fallback on `agx64`.

Override any choice, for one run or for good:

```bash
STATION_TIER=agx ./run.sh
STATION_VLM=gemma3:12b ./run.sh         # pull it first: ollama pull gemma3:12b
STATION_POSE=yolo11x-pose ./setup.sh models && STATION_POSE=yolo11x-pose ./run.sh
STATION_CAMERA=webcam STATION_WEBCAM=0 ./run.sh

# make it stick (setup.sh, run.sh and the desktop icon all read station.env):
echo STATION_TIER=agx >> station.env
```

### FLUX.1-schnell (AGX Orin 64 GB and Thor)

FLUX.1-schnell is Apache-2.0 but gated, so Hugging Face asks you to accept its terms once:

1. Sign in at huggingface.co and open https://huggingface.co/black-forest-labs/FLUX.1-schnell.
2. Click **Agree and access repository**.
3. Run `.venv/bin/hf auth login` with a *read* token.
4. Run `./setup.sh models`. It downloads ~34 GB (only the parts the station uses).

Without the login, the station runs SDXL-Turbo instead, and `setup.sh` prints these steps.

---

## Notes for Jetson AGX Orin (JetPack 6)

Full step-by-step guide, from flashing to booth mode: **[AGX_ORIN_SETUP.md](AGX_ORIN_SETUP.md)**.

`setup.sh` picks **`agx64`** on the 64 GB module and **`agx`** on the 32 GB one (from the memory it reads; `./setup.sh check` prints the tier). The full run on an AGX Orin:

```bash
sudo apt update && sudo apt install -y git curl python3-venv python3-pip nvidia-jetpack
sudo nvpmodel -m 0 && sudo jetson_clocks          # MAXN: 60 W on 64 GB, 40 W on 32 GB
git clone -b main https://github.com/NightFury09/nvidia-jetson-showcase.git
cd nvidia-jetson-showcase/edge-ai-station
./setup.sh check                                  # board, tier, disk, power mode
./setup.sh
```

- **JetPack 6.2 (L4T R36.4, CUDA 12.6).** The PyTorch wheels come from `pypi.jetson-ai-lab.io/jp6/cu126` and need CUDA 12.6. On JetPack 6.0 (CUDA 12.2) `setup.sh check` stops and says so: upgrade with NVIDIA's *JetPack 6.0 → 6.2* apt steps, or reflash with SDK Manager. Check with `cat /etc/nv_tegra_release` (R36 revision 4.x = 6.1/6.2).
- **Disk: use an NVMe SSD on the 64 GB tier.** The dev kit's built-in eMMC is 64 GB, and JetPack already uses ~25 GB of it; `agx64` needs ~80 GB free (FLUX alone is ~34 GB). Either:
  - put an NVMe SSD in the M.2 slot, format and mount it (e.g. at `/ssd`), and clone the repo there: everything (venv, models, Hugging Face cache) lives under `edge-ai-station/`, or
  - stay on the eMMC with the 32 GB setup: `echo STATION_TIER=agx >> station.env` (needs ~40 GB).

  `setup.sh check` compares the free space with what the tier needs and stops early if it won't fit.
- **Power mode.** `setup.sh check` warns when the board isn't in MAXN. `sudo nvpmodel -m 0` may ask to reboot; `jetson_clocks` does not survive a reboot, so in booth mode add it to the autostart (or run it by hand after power-on).
- **Image speed on AGX Orin 64 GB:** FLUX at 4 steps and 512 px is expected to take roughly 6–12 s per image (an estimate until it's measured; `./run.sh logs` prints `ms per image` at startup). Over 15 s, the station switches to SDXL-Turbo (2 steps, full VAE) by itself. To force the faster model for a busy show: `echo STATION_TIER=agx >> station.env`. To allow FLUX more time: `STATION_SD_MAX_S=30`.
- **TensorRT 10.3** builds every engine (pose and the NanoOWL encoder), so AI Detect and Pose run on TensorRT, as on Orin Nano.
- **ROS 2:** Humble (`sudo apt install ros-humble-ros-base` after adding the ROS 2 apt repository). `run.sh` sources it automatically.
- **DLA:** AGX Orin has two DLA cores; the station doesn't use them yet (everything runs on the GPU).

---

## Notes for Jetson AGX Thor (JetPack 7)

- **Check your JetPack first:** `cat /etc/nv_tegra_release`. R38 = JetPack 7.0/7.1 (CUDA 13.0, TensorRT 10.13). R39 = JetPack 7.2 (CUDA 13.2, TensorRT 11). `setup.sh` handles both.
- **PyTorch** comes from `download.pytorch.org/whl/cu130` (or `cu132` on 7.2), which includes Thor's GPU (sm_110). Check it with `.venv/bin/python -c "import torch;print(torch.cuda.get_arch_list())"`; the list should contain `sm_110`.
- **TensorRT fallbacks.** Where a TensorRT engine can't be built on JetPack 7, the station uses PyTorch on the GPU instead. Thor is fast enough that this is still real-time. `./run.sh logs` shows which backend each model uses.
  - Pose: Ultralytics expects TensorRT ≥ 10.15.
  - AI Detect: TensorRT 11 removed the `--fp16` flag that NanoOWL's builder uses.
- **pyrealsense2:** the PyPI wheel for Python 3.12 / aarch64 is built for JetPack 7. If the camera isn't found, install the udev rules: clone [librealsense](https://github.com/IntelRealSense/librealsense) and run `./scripts/setup_udev_rules.sh`, then replug the camera.
- **Ollama:** the installer prints "Unsupported JetPack version" on JetPack 7. That message is harmless: its CUDA 13 backend runs on Thor's GPU. Check with `ollama ps` while Ask the Camera is open; it should say `100% GPU`.
  - Some people see `qwen2.5vl` crash after many requests on Thor. The station reloads the model and retries automatically.
  - If it keeps happening, switch models: `STATION_VLM=gemma3:12b`.
- **FLUX.1-schnell needs a one-time Hugging Face login:** see [FLUX.1-schnell](#flux1-schnell-agx-orin-64-gb-and-thor).
- **Image speed on Thor:** the setting is FLUX at 4 steps and 768 px, with an 8 s cap before falling back. This is an estimate until it's measured on the device; `./run.sh logs` prints `ms per image` at startup. To trade quality for speed, use `STATION_SD_SIZE=512`.
- **ROS 2:** Jazzy (`sudo apt install ros-jazzy-ros-base`). `run.sh` sources it automatically.
- Thor has no DLA; everything runs on the GPU, and the 14 CPU cores handle finger tracking and speech.

---

## Measured on Orin Nano 8 GB Super (`nano` tier, D455)

| | |
|---|---|
| Video | 30 fps, decoupled from inference |
| Robot Mirror / Pose | AI 29–30 fps with yolo11s-pose (22 ms, lean TensorRT runner); hand tracking ~20 Hz per hand on the CPU; `/joint_states` ~30 Hz |
| AI Detect (NanoOWL TensorRT) | ~13 fps, ~37 ms per frame |
| Generative AI (SD-Turbo 512²) | 0.5–0.76 s per image, ~9 s to load on tab open |
| Ask the Camera (moondream) | first word ~0.15–0.2 s when warm, 43–52 tok/s; Piper TTS ~0.3 s |

## Model licences (check before commercial use)

A booth at a trade show is commercial use. Read each licence and decide with whoever handles licensing. These are the licences as published on Hugging Face (checked 2026-11-30):

| Model | Used by | Licence |
|---|---|---|
| FLUX.1-schnell | Generative AI on `agx64` / `thor` | Apache-2.0 |
| SD-Turbo / SDXL-Turbo | Generative AI on `nano` / `nx` / `agx`; fallback on `agx64` / `thor` | Stability AI Community License: free for research, non-commercial and *limited* commercial use; organisations above Stability's revenue threshold need an Enterprise licence |
| sdxl-vae-fp16-fix | Image decoder on `agx` / `agx64` | MIT |
| Qwen2.5-VL-7B | Ask the Camera on `agx` / `agx64` / `thor` | Apache-2.0 |
| Qwen2.5-VL-3B | Ask the Camera on `nx` | Qwen Research License: research and evaluation only; commercial use needs a licence from Alibaba Cloud |
| moondream2 | Ask the Camera on `nano` | Apache-2.0 |
| YOLO11-pose (Ultralytics) | Pose, Robot Mirror | AGPL-3.0 (fine for this open-source repo; closed-source use needs an Ultralytics licence) |
| OWL-ViT (NanoOWL) | AI Detect | Apache-2.0 |
| MediaPipe hand landmarker | Robot Mirror fingers | Apache-2.0 |
| faster-whisper, Piper voice, TAESD/TAEF1 | speech, tiny VAEs | MIT |

To avoid the restricted models on a given board, pick a different one, e.g. `STATION_VLM=moondream` or `STATION_VLM=qwen2.5vl:7b` instead of the 3B.

## Robot Mirror: how it stays smooth

The robot is your mirror image: your right arm drives its left arm, so it moves on the same side of the screen as you.

1. YOLO11-pose finds body keypoints.
2. Each keypoint is smoothed (One-Euro filter) and lifted to 3-D with the RealSense depth. The reference distance is your **chest**, not your shoulders, because shoulder points sit on the body's outline, where depth often hits the wall behind you. Depth readings that are physically impossible for a limb are rejected.
3. Arms, legs, torso and head are solved in your own body frame.
   - Angles that are mathematically unstable fade towards their last good value instead of flipping. Examples: upper-arm twist with a straight elbow, and arm pitch with the arm straight out sideways.
   - Every joint is unwrapped, filtered, deadbanded (~1°) and speed-limited.
4. The robot locks onto one person and doesn't jump to someone else walking behind them.
5. Hands come from MediaPipe on a close crop around each wrist, so they're found even at 2–3 m:
   - each finger's curl;
   - thumb spread, measured as a signed angle in the palm plane (out vs. tucked);
   - the palm's 3-D orientation, which drives a 2-DOF wrist (roll + flex) relative to the robot's own forearm.
   A detected hand must sit on that arm's wrist, otherwise it's ignored (the other hand, a face).
6. The robot never moves on its own:
   - no idle animation;
   - a joint whose keypoints drop out holds its pose for 1.2 s, then eases back over ~1.5 s;
   - the elbow holds while your wrist is out of view;
   - arms hold while you're turned sideways (left and right get confused in profile);
   - legs only move from clearly seen, anatomically plausible hips and knees, so a seated visitor gets no phantom legs;
   - keypoints off the image edge are ignored rather than guessed.

On a synthetic test with realistic keypoint noise and depth dropouts, the arm holds steady to **under 1°**. The first version jumped by up to 113° in a single frame. The robot also settles within 0.2 s after a fast move.

These scenarios each move the robot **0°**:
- the wrist leaving the frame (it used to move 75°);
- the person vanishing for 0.6 s (15°);
- phantom knees on a seated visitor;
- knees below the image edge.

## ROS 2

When ROS 2 is installed, `run.sh` sources it and the station publishes:

| Topic | Type | |
|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | 33 Robot Mirror joints (torso, head, arms, wrists, legs, fingers, thumb spread), ~30 Hz |
| `/edge_ai/people` | `std_msgs/String` (JSON) | pose keypoints |
| `/edge_ai/detections` | `std_msgs/String` (JSON) | NanoOWL label, score, distance |
| `/edge_ai/caption` | `std_msgs/String` | the VLM's last answer |

`./run.sh rviz` shows the same robot in RViz (`robot_state_publisher` + the URDF served at `/robot.urdf`). A real robot can subscribe to `/joint_states` too; the joint names and signs match the URDF.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "no camera" in the corner | `./run.sh stop && ./run.sh`. Another program (or a stuck copy) may be holding the RealSense; `stop` now stops every copy. Check `lsusb \| grep 8086`. |
| Video dropouts, low fps | Plug the D455 straight into a **USB-3** port, not a hub; check with `lsusb -t` (5000M = USB 3). |
| `./run.sh kiosk`: "No desktop session" | Log into the Jetson's desktop first, or set up booth mode. |
| Microphone doesn't work from a phone/laptop | Browsers only allow the mic on `localhost` or HTTPS: `STATION_HTTPS=1 ./run.sh` and accept the certificate. |
| Ask the Camera: "not ready" | `./run.sh status` should list Ollama; `ollama ps` should show the model on the GPU. |
| Out of memory on an 8 GB board | Close other GPU apps and containers; keep the `nano` tier (swap mode). |
| Robot doesn't move | Stand 1.5–3 m away, facing the camera, shoulders visible. The badge on the robot says what's being tracked. |

## Layout

```
setup.sh / run.sh        install, start/stop, kiosk, autostart, rviz
station/app.py           FastAPI server: model loader, inference loop, render loop, API
station/device.py        board detection + model tiers
station/camera.py        RealSense (colour + aligned depth) / webcam / test card
station/pose.py          YOLO11-pose, mirror IK + smoothing, Strike-the-Pose game
station/hands.py         MediaPipe finger tracking on the CPU
station/detect.py        NanoOWL open-vocabulary detection
station/genai.py         SD-Turbo / SDXL-Turbo
station/ask.py           Ollama VLM + faster-whisper + Piper
station/robot.py         URDF generated from the same dimensions the browser uses
station/ros_bridge.py    optional ROS 2 publishers
web/                     touch UI (three.js vendored, so it works offline)
```

`models/` (weights, engines) and `.venv/` are not committed.
