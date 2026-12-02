#!/usr/bin/env bash
# Edge AI Station launcher.
#   ./run.sh            start (or restart) -> http://<jetson>:8020
#   ./run.sh stop       stop the station
#   ./run.sh status     what is running
#   ./run.sh logs       follow the log
#   ./run.sh kiosk      open the UI full-screen on the Jetson's own display (works over SSH too)
#   ./run.sh window     open the UI in a normal window instead
#   ./run.sh quit       stop the station and close its window
#   ./run.sh desktop    install the "Edge AI Station" icon (desktop + app menu)
#   ./run.sh autostart  start station + kiosk automatically at desktop login (booth mode)
#   ./run.sh ollama     make sure the Ollama server is up (used by setup.sh)
#   ./run.sh rviz       show the Robot Mirror robot in RViz (ROS 2)
# Env: STATION_PORT (8020) STATION_TIER (nano|nx|agx|agx64|thor) STATION_CAMERA (auto|realsense|webcam|test)
#      STATION_HTTPS=1 serve HTTPS with a self-signed cert (needed for the mic on other devices)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
# Persistent settings (e.g. STATION_TIER=agx): one VAR=value per line; the desktop icon uses them too
[ -f "$HERE/station.env" ] && { set -a; . "$HERE/station.env"; set +a; }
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

station_pids() { pgrep -f "$PY -m uvicorn station.app:app" || true; }

stop() {
  # Stop EVERY copy, not just the one on the port: a copy that is still draining
  # connections has already released the port but can still hold the camera open.
  local pids; pids="$(station_pids)"
  if [ -z "$pids" ]; then echo "station not running"; return; fi
  kill $pids 2>/dev/null
  for _ in $(seq 10); do [ -z "$(station_pids)" ] && break; sleep 0.5; done
  if [ -n "$(station_pids)" ]; then kill -9 $(station_pids) 2>/dev/null; sleep 1; fi
  echo "stopped station (pid $(echo $pids | tr '\n' ' '))"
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
  nohup "$PY" -m uvicorn station.app:app --host 0.0.0.0 --port "$PORT" --log-level warning --timeout-graceful-shutdown 2 \
    "${tls[@]}" >"$LOG" 2>&1 &
  echo "station starting (pid $!) -> log: $LOG"
  for _ in $(seq 60); do [ -n "$(pid_of)" ] && break; sleep 1; done
  local ip; ip="$(hostname -I | awk '{print $1}')"
  local scheme=http; [ "${STATION_HTTPS:-0}" = 1 ] && scheme=https
  echo "open  $scheme://localhost:$PORT   or   $scheme://$ip:$PORT"
  echo "models keep loading in the background; each tab shows its status"
}

# A dedicated browser profile: the kiosk opens full screen even if a normal Chromium is
# already open, and "quit" closes only the station's window. (Snap Chromium may only
# write inside ~/snap/chromium, so the profile lives there when Chromium is a snap.)
ui_profile() {
  if [ "$(readlink -f "$(command -v chromium 2>/dev/null)" 2>/dev/null)" = /usr/bin/snap ] || [ -d "$HOME/snap/chromium" ]; then
    echo "$HOME/snap/chromium/common/edge-ai-station"
  else
    echo "$HOME/.cache/edge-ai-station-browser"
  fi
}

notify() { command -v notify-send >/dev/null && notify-send -i "$HERE/desktop/edge-ai-station.svg" "Edge AI Station" "$1" 2>/dev/null || true; }

open_ui() {                       # $1 = kiosk | window
  if [ -z "$(pid_of)" ]; then
    notify "Starting the station... the camera demos are ready in about 15 seconds."
    start
  fi
  local url="http://localhost:$PORT" prof; prof="$(ui_profile)"
  for _ in $(seq 40); do curl -s -m 1 -o /dev/null "$url/api/info" && break; sleep 1; done
  mkdir -p "$prof"
  local how=(--kiosk); [ "$1" = window ] && how=(--app="$url" --start-maximized)
  for b in chromium chromium-browser google-chrome; do
    if command -v "$b" >/dev/null; then
      pkill -f -- "--user-data-dir=$prof" 2>/dev/null || true; sleep 0.5    # one station window at a time
      nohup "$b" --user-data-dir="$prof" "${how[@]}" --noerrdialogs --disable-infobars --no-first-run \
        --password-store=basic --autoplay-policy=no-user-gesture-required --use-fake-ui-for-media-stream \
        "$url" >"$HERE/kiosk.log" 2>&1 &
      echo "$1 opened on ${DISPLAY:-$WAYLAND_DISPLAY} -> $url"
      return 0
    fi
  done
  echo "no Chromium found; open $url in any browser"
}

install_desktop() {
  # "Edge AI Station" icon on the desktop and in the app menu: double-click to start the
  # station full screen; right-click for "Open in a window" / "Stop the station".
  local apps="$HOME/.local/share/applications" desk; desk="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
  mkdir -p "$apps"
  cat >"$apps/edge-ai-station.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Edge AI Station
GenericName=NVIDIA Jetson AI demos
Comment=Five on-device AI demos + Robot Mirror, full screen (press Alt+F4 to leave)
Exec=$HERE/run.sh kiosk
Icon=$HERE/desktop/edge-ai-station.svg
Terminal=false
Categories=Utility;
Keywords=jetson;nvidia;ai;robot;ros;demo;kiosk;
StartupNotify=true
Actions=window;stop;

[Desktop Action window]
Name=Open in a window
Exec=$HERE/run.sh window

[Desktop Action stop]
Name=Stop the station
Exec=$HERE/run.sh quit
EOF
  chmod +x "$apps/edge-ai-station.desktop"
  command -v desktop-file-validate >/dev/null && desktop-file-validate "$apps/edge-ai-station.desktop"
  if [ -d "$desk" ]; then
    install -m 755 "$apps/edge-ai-station.desktop" "$desk/edge-ai-station.desktop"
    # GNOME only runs desktop icons marked trusted (otherwise: right-click > Allow Launching)
    gio set "$desk/edge-ai-station.desktop" metadata::trusted true 2>/dev/null \
      || echo "  (on the desktop: right-click the icon > Allow Launching, once)"
  fi
  update-desktop-database "$apps" 2>/dev/null || true
  echo "installed: Edge AI Station icon -> $desk and the app menu"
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
  kiosk|window)
    # Works from the desktop icon, a terminal on the Jetson, or over SSH (finds this user's session).
    if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
      found=""
      for s in $(loginctl list-sessions --no-legend 2>/dev/null | awk -v u="$USER" '$3==u {print $1}'); do
        eval "$(loginctl show-session "$s" -p Type -p Display -p State | sed 's/^/S_/')"
        if [ "${S_Type:-}" = x11 ] && [ -n "${S_Display:-}" ]; then
          export DISPLAY="$S_Display"; found=1
          for xa in "/run/user/$(id -u)/gdm/Xauthority" "$HOME/.Xauthority"; do [ -f "$xa" ] && export XAUTHORITY="$xa"; done
          break
        elif [ "${S_Type:-}" = wayland ]; then
          export XDG_RUNTIME_DIR="/run/user/$(id -u)" WAYLAND_DISPLAY=wayland-0; found=1; break
        fi
      done
      if [ -z "$found" ]; then
        echo "No desktop session for '$USER' on this Jetson's screen (it is at the login screen)."
        echo "  1) Log in on the Jetson's own screen, then run ./run.sh kiosk again (from there or SSH)."
        echo "  2) For the booth, make it start by itself on power-up:"
        echo "       ./run.sh autostart        # launch station + kiosk at desktop login"
        echo "       sudo sed -i 's/^#\\?\\s*AutomaticLoginEnable.*/AutomaticLoginEnable = true/; s/^#\\?\\s*AutomaticLogin =.*/AutomaticLogin = $USER/' /etc/gdm3/custom.conf"
        echo "  Meanwhile the UI is reachable from any device: http://$(hostname -I | awk '{print $1}'):$PORT"
        exit 1
      fi
    fi
    open_ui "${1}" ;;
  quit)
    stop
    pkill -f -- "--user-data-dir=$(ui_profile)" 2>/dev/null && echo "closed the station window" || true ;;
  desktop) install_desktop ;;
  autostart)
    # start station + full-screen UI whenever this user logs into the desktop
    mkdir -p "$HOME/.config/autostart"
    cat >"$HOME/.config/autostart/edge-ai-station.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Edge AI Station
Exec=bash -c 'sleep 8; "$HERE/run.sh" kiosk'
X-GNOME-Autostart-enabled=true
EOF
    echo "autostart installed: ~/.config/autostart/edge-ai-station.desktop"
    echo "(remove that file to undo)" ;;
  *) echo "usage: $0 [start|stop|status|logs|kiosk|window|quit|desktop|autostart|rviz|ollama]"; exit 2 ;;
esac
