# NVIDIA Jetson Showcase

Booth demos for NVIDIA Jetson, built to run entirely on the device.

| Demo | |
|---|---|
| [**Edge AI Station**](edge-ai-station/) | Five on-device AI demos on one touch screen: Ask the Camera, Generative AI, Pose, AI Detect and **Robot Mirror** (ROS 2). Runs on Orin Nano, Orin NX, AGX Orin and AGX Thor; models are sized to the board automatically. |

**Set it up on any Jetson:** see [edge-ai-station/README.md](edge-ai-station/README.md#setting-it-up-on-a-jetson).

```bash
git clone https://github.com/NightFury09/nvidia-jetson-showcase.git
cd nvidia-jetson-showcase/edge-ai-station
./setup.sh && ./run.sh kiosk
```
