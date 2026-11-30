# Hand-off: where the Edge AI Station work stands (2026-11-30)

The chat that built this won't be reachable for a few days. Everything needed to continue is in this repo.

## Already on `main` (done, tested on Orin Nano + D455)
- The Edge AI Station: 5 tabs (Ask the Camera, Generative AI, Pose, AI Detect, **Robot Mirror**) plus Platform. It runs on any Jetson, with model tiers in `edge-ai-station/station/device.py`.
- Robot Mirror: arms, wrists, fingers and thumb, legs, the Strike the Pose game, ROS 2 `/joint_states` and the URDF.
- Thor support: JetPack 7 detection, PyTorch fallbacks, and FLUX.1-schnell for Generative AI (falls back to SDXL-Turbo).
- Desktop launcher (`./run.sh desktop`), the any-Jetson setup guide (`edge-ai-station/README.md`), and the signage PDF (`edge-ai-station/signage/`).

## Robot Mirror depth calibration: merged into `main` (2026-11-30), live check still to do
**Problem:** with the RealSense, pointing at the camera made the robot's forearm hang down instead of reaching forward, and turning the body barely registered.

**Fix on the branch** (`station/pose.py`, `MirrorSolver.update`):
- **Known-limb-length 3-D lift.** Each joint sits on its camera ray at the limb's length from its parent.
  - Good depth is used directly.
  - When depth is missing (a hand inside the D455's ~0.5 m minimum range, or a webcam), the joint is placed towards the camera.
  - Limb lengths are learned per visitor.
- **Hidden elbow** (forearm pointing at the camera): treated as a straight arm from shoulder to wrist.
- **Torso turn** comes from where the chest depth samples really are. Samples covered by an arm are rejected, and the last clean value is held.
- **Visitor distance** is held while their arm covers their chest, instead of dropping to a 2 m default.
- The torso-turn limit is raised to ±75°.
- **Diagnostics:** the WebSocket state includes `mirror_debug` (distance, measured turn, limb lengths, depth vs length per joint).

**Verified:**
- Realistic synthetic scenes: pointing (including a hand inside the minimum range and a hidden elbow), reaching back, hanging arm, turns of 15–60° (within about 2°).
- The earlier steadiness and "no wonky motion" tests still pass.

**Not verified yet: a live check at booth distance.**
- The one live take was at 0.55–1.0 m, too close for depth on a pointing hand. It also showed the turn reading jumping when an arm crossed the chest; that's now fixed but untested live.
- The second take didn't record (the station screen was on the Ask the Camera tab).

**To finish (the live check):**
1. On the Nano: `cd ~/nvidia-jetson-showcase && git checkout main && git pull && cd edge-ai-station && ./run.sh`.
2. Open the **Robot Mirror** tab. Stand **1.5–2 m** from the D455 and try: right arm pointing at the camera, left arm, both arms forward, turn left, turn right.
3. If something is off, read `mirror_debug` in the WebSocket state (it shows which joints came from depth vs the length method). The previous solver is `main` at commit `87d0428`, if you need to compare.

## Next steps on Jetson AGX Thor
1. Accept the FLUX.1-schnell terms at https://huggingface.co/black-forest-labs/FLUX.1-schnell (free Hugging Face account).
2. Clone the repo:
   ```bash
   git clone https://github.com/NightFury09/nvidia-jetson-showcase.git
   ```
3. Check what it detects:
   ```bash
   cd nvidia-jetson-showcase/edge-ai-station && ./setup.sh check
   ```
4. Run `./setup.sh`. If the FLUX download stops, run `.venv/bin/hf auth login`, then `./setup.sh models`.
5. Double-click **Edge AI Station** on the desktop. `./run.sh logs` shows each model's backend and the FLUX seconds per image.
6. Update the signage's "~1 s" for Generative AI once Thor's speed is measured (`edge-ai-station/signage/signage.html`, then `render.sh`).

## Housekeeping
- On GitHub, set the default branch to `main` (Settings → General).
- Delete the merged branches when convenient: `edge-ai-station`, `fix-tab-sync`, `desktop-launcher`, `flux-mode`, `depth-calibration`.
- The Nano's GitHub token can't open PRs on this repo; merges so far were fast-forwards of `main`.
- **Licences:** see the "Model licences" table in `edge-ai-station/README.md`. SD/SDXL-Turbo and Qwen2.5-VL-3B have commercial-use limits; the Thor tier's models are Apache-2.0.
