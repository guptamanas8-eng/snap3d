"""Optional cleanup in headless Blender (decimate, recenter, apply transforms)."""
from pathlib import Path

from . import blender, config


def enabled() -> bool:
    return blender.available() and config.BLENDER_CLEANUP


def cleanup(src: Path, dst: Path) -> None:
    blender.run("cleanup.py", [str(src), str(dst), "--target-faces", str(config.TARGET_FACES)])
    if not dst.exists():
        raise RuntimeError("Blender cleanup wrote no file")
