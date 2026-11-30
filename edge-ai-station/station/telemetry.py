"""Live board telemetry from tegrastats: GPU load, RAM, power, temperature."""
import re
import shutil
import subprocess
import threading

STATS = {"gpu": 0, "ram_used": 0, "ram_total": 0, "power_w": 0.0, "temp_c": 0.0, "cpu": 0}

_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_GPU = re.compile(r"GR3D_FREQ (\d+)%")
_PWR = re.compile(r"VDD_IN (\d+)mW")
_TMP = re.compile(r"(?:tj|gpu)@([\d.]+)C")
_CPU = re.compile(r"CPU \[([^\]]*)\]")


def _parse(line):
    if m := _RAM.search(line):
        STATS["ram_used"], STATS["ram_total"] = int(m.group(1)), int(m.group(2))
    if m := _GPU.search(line):
        STATS["gpu"] = int(m.group(1))
    if m := _PWR.search(line):
        STATS["power_w"] = round(int(m.group(1)) / 1000, 1)
    if m := _TMP.search(line):
        STATS["temp_c"] = float(m.group(1))
    if m := _CPU.search(line):
        loads = [int(x) for x in re.findall(r"(\d+)%@", m.group(1))]
        STATS["cpu"] = round(sum(loads) / len(loads)) if loads else 0


def start():
    exe = shutil.which("tegrastats") or "/usr/bin/tegrastats"

    def run():
        try:
            p = subprocess.Popen([exe, "--interval", "1000"], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        for line in p.stdout:
            _parse(line)

    threading.Thread(target=run, name="tegrastats", daemon=True).start()
