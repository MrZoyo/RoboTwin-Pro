"""Probe the NVIDIA driver in a disposable process and launch native SAPIEN."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from .common import require, sha

NATIVE = Path(__file__).resolve().parent / "native"


def probe():
    proc = subprocess.run(
        [sys.executable, "-I", str(NATIVE / "pro_probe.py"), "libcuda.so.1"],
        timeout=20,
        capture_output=True,
        text=True,
    )
    require(
        proc.returncode == 0, f"CUDA driver probe failed: {proc.stderr.strip()[-300:] or proc.returncode}"
    )
    return [json.loads(proc.stdout)]


def select_device(request, env):
    mask = env.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        require(
            mask.split(",")[0].strip().lower() not in ("", "-1", "nodevfiles", "none"),
            "CUDA_VISIBLE_DEVICES masks the devices",
        )
    probes = probe()
    names = [name for record in probes for name in record["names"]]
    require(names, "No visible NVIDIA device")
    for name in names:
        require(re.match(r"^(?:NVIDIA\b|Tesla\b|L20Y\b)", name, re.I), f"Unknown accelerator: {name}")
    require(request in ("auto", "nvidia"), f"Requested {request}, detected nvidia")
    return "nvidia", probes


def executable(path):
    path = Path(path).absolute()  # A venv's bin/python must keep its symlink.
    require(path.is_file() and os.access(path, os.X_OK), f"Missing executable: {path}")
    return str(path)


def simulator(device, sim_python, parent):
    require(device == "nvidia", "Native SAPIEN requires NVIDIA")
    env = dict(parent)
    env.pop("PYTHONPATH", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1")
    for key in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES", "VK_INSTANCE_LAYERS"):
        require(
            not re.search(r"lvp_icd|lavapipe|llvmpipe|swiftshader|fake_semfd", env.get(key, ""), re.I),
            f"Software or emulated Vulkan driver in {key}",
        )
    require(sim_python, "Set --sim-python to the NVIDIA simulator venv")
    overlay = Path(env.get("MP_CUROBO_OVERLAY", ""))
    require(overlay.is_absolute(), "Set MP_CUROBO_OVERLAY for corrected.v6 on NVIDIA")
    return (
        executable(sim_python),
        env,
        {
            "renderer": "sapien-native",
            "overlay_marker_sha256": sha(overlay / "MP_OVERLAY.json"),
        },
    )
