"""Run scripts from blender/ headless. SNAP3D_BLENDER may point at a Blender binary,
or at a Python interpreter that has the `bpy` package (pip install bpy)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import config

SCRIPTS = config.ROOT / "blender"


def available() -> bool:
    return bool(config.BLENDER_PATH)


def run(script: str, args: list[str], timeout: int = 600) -> str:
    exe = config.BLENDER_PATH
    path = str(SCRIPTS / script)
    if "python" in Path(exe).name:
        cmd = [exe, path, "--", *args]
    else:
        cmd = [exe, "-b", "--factory-startup", "-P", path, "--", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        tail = (r.stderr.strip() or r.stdout.strip())[-1500:]
        raise RuntimeError(f"Blender {script} failed:\n{tail}")
    return r.stdout
