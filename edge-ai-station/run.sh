#!/usr/bin/env bash
# Edge AI Station launcher.
#   ./run.sh            start (or restart) -> http://<jetson>:8020
#   ./run.sh stop       stop the station
#   ./run.sh status     what is running
#   ./run.sh logs       follow the log
#   ./run.sh kiosk      open the UI full-screen on the Jetson's own display
#   ./run.sh ollama     make sure the Ollama server is up (used by setup.sh)
#   ./run.sh rviz       show the Robot Mirror robot in RViz (ROS 2)
# Env: STATION_PORT (8020) STATION_TIER (nano|nx|agx) STATION_CAMERA (auto|realsense|webcam|test)
#      STATION_HTTPS=1 serve HTTPS with a self-signed cert (needed for the mic on other devices)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PORT="${STATION_PORT:-8020}"
PY="$HERE/.venv/bin/python"
LOG="$HERE/station.log"
export HF_HOME="$HERE/models/hf" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" YOLO_OFFLINE=1

pid_of() { ss -tlnp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | head -1; }

ollama_up() {
  curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null 2>&1 && return 0
  command -v ollama >/dev/null || { echo "  Ollama not installed: curl -fsSL https://ollama.com/install.sh | sh"; return 1; }
  echo "  starting ollama serve"
  OLLAMA_KEEP_ALIVE=-1 OLLAMA_FLASH_ATTENTION=1 nohup ollama serve >"$HERE/ollama.log" 2>&1 &
  for _ in $(seq 30); do curl -s -m 1 http://127.0.0.1:11434/api/version >/dev/null && return 0; sleep 1; done
  echo "  ollama did not come up (see ollama.log)"; return 1
}

stop() {
  local pid; pid="$(pid_of)"
  if [ -n "$pid" ]; then kill "$pid" && echo "stopped station (pid $pid)"; sleep 2; else echo "station not running"; fi
}

start() {
  [ -x "$PY" ] || { echo "run ./setup.sh first"; exit 1; }
  stop >/dev/null
  ollama_up || true
  # ROS 2 (optional): makes rclpy importable so /joint_states etc. are published
  for d in /opt/ros/jazzy /opt/ros/humble; do
    [ -f "$d/setup.bash" ] && { set +u; source "$d/setup.bash"; set -u; break; }
  done
  local tls=()
  if [ "${STATION_HTTPS:-0}" = 1 ]; then
    [ -f certs/key.pem ] || { mkdir -p certs; openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
      -subj "/CN=edge-ai-station" -keyout certs/key.pem -out certs/cert.pem 2>/dev/null; }
    tls=(--ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem)
  fi
  nohup "$PY" -m uvicorn station.app:app --host 0.0.0.0 --port "$PORT" --log-level warning \
    "${tls[@]}" >"$LOG" 2>&1 &
  echo "station starting (pid $!) -> log: $LOG"
  for _ in $(seq 60); do [ -n "$(pid_of)" ] && break; sleep 1; done
  local ip; ip="$(hostname -I | awk '{print $1}')"
  local scheme=http; [ "${STATION_HTTPS:-0}" = 1 ] && scheme=https
  echo "open  $scheme://localhost:$PORT   or   $scheme://$ip:$PORT"
  echo "models keep loading in the background; each tab shows its status"
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  restart) start ;;
  status)
    pid="$(pid_of)"; [ -n "$pid" ] && echo "station: up on :$PORT (pid $pid)" || echo "station: down"
    curl -s -m 2 http://127.0.0.1:11434/api/ps 2>/dev/null | "$PY" -c \
      "import json,sys; print('ollama:', [m['name'] for m in json.load(sys.stdin)['models']])" 2>/dev/null \
      || echo "ollama: down" ;;
  logs) tail -f "$LOG" ;;
  ollama) ollama_up ;;
  rviz)
    # show the Robot Mirror robot in RViz (needs the station running + ROS 2)
    for d in /opt/ros/jazzy /opt/ros/humble; do [ -f "$d/setup.bash" ] && { set +u; source "$d/setup.bash"; set -u; break; }; done
    urdf="$(curl -s "http://127.0.0.1:$PORT/robot.urdf")"
    ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$urdf" &
    rviz2 -d "$HERE/ros/mirror.rviz"; kill %1 2>/dev/null ;;
  kiosk)
    url="http://localhost:$PORT"
    for b in chromium chromium-browser google-chrome; do
      command -v "$b" >/dev/null && exec "$b" --kiosk --noerrdialogs --disable-infobars \
        --autoplay-policy=no-user-gesture-required --use-fake-ui-for-media-stream "$url"
    done
    echo "no chromium found; open $url" ;;
  *) echo "usage: $0 [start|stop|status|logs|kiosk|ollama]"; exit 2 ;;
esac
