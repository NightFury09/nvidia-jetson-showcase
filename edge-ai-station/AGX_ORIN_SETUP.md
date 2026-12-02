# Edge AI Station on Jetson AGX Orin: setup guide

Step-by-step setup for the **Jetson AGX Orin Developer Kit** (32 GB or 64 GB), from a freshly flashed board to the station running full screen. Expect about 1 hour, most of it downloads.

> Status (2026-12-02): the AGX Orin settings are new and have not been run on an AGX Orin yet. Everything else (setup, run, kiosk) is the same as on the Orin Nano, where it's tested.

---

## 0. What you get on AGX Orin

`setup.sh` reads the board's memory and picks one of two setups ("tiers"):

| | **AGX Orin 64 GB** (`agx64`) | **AGX Orin 32 GB** (`agx`) |
|---|---|---|
| Ask the Camera | Qwen2.5-VL-7B (Ollama) + Whisper small.en | Qwen2.5-VL-7B (Ollama) + Whisper base.en |
| Generative AI | **FLUX.1-schnell**, 512 px, 4 steps. If it can't load or takes over 15 s per image, it switches to the 32 GB setup automatically | SDXL-Turbo, 512 px, 2 steps, full SDXL decoder |
| Pose / Robot Mirror | yolo11l-pose (TensorRT) | yolo11m-pose (TensorRT) |
| AI Detect | NanoOWL (TensorRT) + depth | NanoOWL (TensorRT) + depth |
| Free disk needed | **~80 GB** (use an NVMe SSD) | ~40 GB |

All demos stay loaded, so switching tabs is instant.

---

## 1. Hardware checklist

- [ ] Jetson AGX Orin Developer Kit (32 GB or 64 GB) with its power supply
- [ ] **NVMe SSD** in the M.2 Key M slot (strongly recommended; required for the 64 GB setup). The built-in 64 GB eMMC is too small once JetPack is on it.
- [ ] Intel RealSense **D455** (or D435) on a **USB-3** port, plugged straight in, not through a hub. A USB webcam also works, but without depth.
- [ ] Monitor or touch screen, keyboard and mouse
- [ ] Internet (Ethernet or Wi-Fi), needed **during setup only**
- [ ] Optional: USB mic or speakerphone and speakers, for Ask the Camera
- [ ] A free [Hugging Face](https://huggingface.co) account (64 GB board only, for FLUX)

---

## 2. Flash JetPack 6.2

The station needs **JetPack 6.1 or 6.2** (L4T R36.4, CUDA 12.6). JetPack 6.0 (CUDA 12.2) won't work, because the PyTorch wheels are built for CUDA 12.6.

Check what's on the board:

```bash
cat /etc/nv_tegra_release        # want: R36 (release), REVISION: 4.x
```

If it's older, reflash with **NVIDIA SDK Manager**, or follow NVIDIA's *JetPack 6.0 → 6.2* apt upgrade steps. Finish the Ubuntu first-boot setup and log into the desktop.

---

## 3. Prepare the NVMe SSD

Skip this if you'll use the 32 GB setup on the eMMC (see step 6).

> ⚠️ `mkfs` **erases the drive**. Check the device name with `lsblk` first; it's normally `/dev/nvme0n1`.

```bash
lsblk                                            # find the NVMe drive
sudo mkfs.ext4 /dev/nvme0n1                      # ERASES it
sudo mkdir -p /ssd
sudo mount /dev/nvme0n1 /ssd
sudo chown "$USER":"$USER" /ssd
echo "/dev/nvme0n1 /ssd ext4 defaults 0 2" | sudo tee -a /etc/fstab   # mount at every boot
df -h /ssd                                       # check the size
```

Everything the station downloads (Python venv, models, Hugging Face cache) lives inside the repo folder, so cloning onto `/ssd` is all it takes.

---

## 4. System packages and full power

```bash
sudo apt update
sudo apt install -y git curl python3-venv python3-pip nvidia-jetpack
```

Run the board at full speed:

```bash
sudo nvpmodel -m 0          # MAXN: 60 W on 64 GB, 40 W on 32 GB (may ask to reboot)
sudo jetson_clocks          # fixed max clocks for steady frame rates
```

`jetson_clocks` resets at every reboot. To keep it on a booth unit, run `sudo crontab -e` and add this line:

```
@reboot /usr/bin/jetson_clocks
```

---

## 5. Get the code

```bash
cd /ssd                     # or ~ if you're using the eMMC
git clone -b main https://github.com/NightFury09/nvidia-jetson-showcase.git
cd nvidia-jetson-showcase/edge-ai-station
```

Use `-b main`. The repo's default branch is still an older one without the AGX Orin and Thor setups.

---

## 6. Check the board

```bash
./setup.sh check
```

You should see:

| Line | Expected |
|---|---|
| `module` | NVIDIA Jetson AGX Orin … |
| `L4T` | R36 (JetPack 6), CUDA 12.6, Python 3.10 |
| `TensorRT` | 10.3.x |
| `tier` | `agx64` on 64 GB, `agx` on 32 GB |
| `disk` | enough free space for the tier |
| `power` | MAXN |
| `camera` | Intel RealSense found |

It stops with a `!` line if something needs fixing:

- **Not enough disk for `agx64`:** move to the NVMe (step 3). Or use the 32 GB setup on a 64 GB board:
  ```bash
  echo STATION_TIER=agx >> station.env
  ```
  `station.env` is read by `setup.sh`, `run.sh` and the desktop icon, so the choice sticks.
- **CUDA 12.2 (JetPack 6.0):** upgrade to 6.2 (step 2).
- **Power mode isn't MAXN:** step 4.
- **Ollama not installed** is only a note; setup installs it.

---

## 7. FLUX login (64 GB setup only)

FLUX.1-schnell is free (Apache-2.0), but Hugging Face asks you to accept its terms once:

1. Sign in at https://huggingface.co and open https://huggingface.co/black-forest-labs/FLUX.1-schnell
2. Click **Agree and access repository**.
3. Make a **read** token: https://huggingface.co/settings/tokens

You'll paste the token in step 8. If you skip this, the station still works, using SDXL-Turbo.

---

## 8. Run setup

```bash
./setup.sh
```

It takes 30–60 minutes and is safe to re-run; finished steps are skipped. It:

1. creates `.venv` and installs PyTorch for JetPack 6 (`pypi.jetson-ai-lab.io/jp6/cu126`);
2. installs the Python packages, NanoOWL and MediaPipe;
3. builds the TensorRT engines for pose and AI Detect **on this board**;
4. downloads the image models (SDXL-Turbo first, then FLUX on 64 GB);
5. downloads the speech models (Whisper, Piper);
6. installs Ollama (asks for your sudo password) and pulls `qwen2.5vl:7b`;
7. puts an **Edge AI Station** icon on the desktop.

**If it prints "needs a (free) Hugging Face login"** for FLUX:

```bash
.venv/bin/hf auth login       # paste the read token from step 7
./setup.sh models             # downloads FLUX (~34 GB)
```

**If a download stalls** for more than ~10 minutes: press Ctrl+C and run `./setup.sh models`. Finished downloads are kept.

The last line should read: `done -- double-click 'Edge AI Station' on the Jetson's desktop`.

---

## 9. Start the station

**From the desktop:** double-click **Edge AI Station**. The first time, right-click it and choose **Allow Launching**.

- Right-click → **Open in a window** / **Stop the station**
- **Alt+F4** leaves full screen

**From a terminal:**

```bash
./run.sh kiosk      # full screen on the Jetson's monitor
./run.sh            # station only -> http://<jetson-ip>:8020 from any browser
./run.sh status     # what's running
./run.sh logs       # follow the log
./run.sh quit       # stop everything
```

Robot Mirror is ready in about 15 s; the other tabs show their own loading status. On 64 GB, FLUX takes a few minutes to load (it's a 12B model) before the Generative AI tab is ready.

---

## 10. Check it worked

```bash
./run.sh logs
```

Look for:

- `tier agx64` (or `agx`) at the top
- `[genai] black-forest-labs/FLUX.1-schnell ready in …, NNNN ms per image`. **Note this number**; it goes on the signage. If you see `switching to stabilityai/sdxl-turbo` instead, the reason is on the same line.
- The pose and AI Detect lines show which backend each uses; on AGX Orin both should be TensorRT.

Then try each tab:

- [ ] **Robot Mirror:** stand 1.5–2 m away; the robot copies your arms and turns.
- [ ] **Pose:** skeletons on everyone in view.
- [ ] **AI Detect:** type "cup" or "phone"; boxes with distances.
- [ ] **Generative AI:** a prompt makes an image.
- [ ] **Ask the Camera:** hold the button and ask "what do you see?". Check `ollama ps` shows `100% GPU`.

---

## 11. Booth mode (optional)

Power on → demo running, with no keyboard needed:

```bash
./run.sh autostart
sudo sed -i 's/^#\?\s*AutomaticLoginEnable.*/AutomaticLoginEnable = true/; s/^#\?\s*AutomaticLogin =.*/AutomaticLogin = YOUR_USER/' /etc/gdm3/custom.conf
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.desktop.screensaver lock-enabled false
```

Replace `YOUR_USER` with your login name (`whoami`). Also keep `jetson_clocks` on at boot (step 4).

---

## 12. Tuning

Put any of these in `station.env` (one per line) to make them stick, or prefix a single `./run.sh` with them:

| Setting | Effect |
|---|---|
| `STATION_TIER=agx` | 32 GB setup on a 64 GB board: SDXL-Turbo (~1–2 s per image), less disk |
| `STATION_SD_MAX_S=30` | Give FLUX up to 30 s per image before falling back |
| `STATION_SD_SIZE=768` | Bigger FLUX images (slower: about 2× the time) |
| `STATION_POSE=yolo11x-pose` | Bigger pose model (run `./setup.sh models` after setting it) |
| `STATION_VLM=gemma3:12b` | Different Ask the Camera model (`ollama pull gemma3:12b` first) |
| `STATION_CAMERA=webcam` | Use a USB webcam instead of the RealSense |

`python3 -m station.device` prints every model the current settings pick.

---

## 13. Troubleshooting

| Symptom | Fix |
|---|---|
| `setup.sh check` stops on disk | NVMe (step 3) or `echo STATION_TIER=agx >> station.env` |
| `torch has no CUDA` during setup | JetPack is older than 6.1: `cat /etc/nv_tegra_release`, then upgrade (step 2) |
| Generative AI says "needs a Hugging Face login" | Step 7, then `.venv/bin/hf auth login` and `./setup.sh models` |
| Generative AI says FLUX "took NN s per image" | It fell back to SDXL-Turbo on purpose. Allow more time with `STATION_SD_MAX_S=30`, or keep SDXL with `STATION_TIER=agx` |
| "NanoOWL engine build failed" | AI Detect still works in PyTorch. Make sure `git pull` brought in the `onnxscript` fix, then `./setup.sh models` |
| No icon on the desktop | `./run.sh desktop`, then right-click it → **Allow Launching** |
| "no camera" in the corner | `./run.sh stop && ./run.sh`; check `lsusb \| grep 8086` and use a USB-3 port, not a hub |
| Ask the Camera: "not ready" | `./run.sh status` should list Ollama; `ollama ps` should show the model on the GPU |
| `./run.sh kiosk`: "No desktop session" | Log into the Jetson's desktop first, or set up booth mode |
| Low frame rates | Check `sudo nvpmodel -q` says MAXN and run `sudo jetson_clocks` |

More detail: [README.md](README.md) (model tiers, licences, ROS 2 topics).
