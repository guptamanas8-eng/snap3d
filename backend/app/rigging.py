"""Auto-rigging: picks a rig type, finds body keypoints for people, and runs
blender/autorig.py in headless Blender."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import blender, config

RIG_TYPES = ("humanoid", "quadruped")

# COCO labels the detector can return -> rig type.
HUMANOID_LABELS = {"person", "teddy bear"}
QUADRUPED_LABELS = {"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


def suggest_rig(label: str) -> str | None:
    if label in HUMANOID_LABELS:
        return "humanoid"
    if label in QUADRUPED_LABELS:
        return "quadruped"
    return None


@lru_cache(maxsize=1)
def _pose_model():
    from ultralytics import YOLO
    return YOLO(config.POSE_MODEL)


def _alpha_bbox(cutout: Image.Image):
    a = np.array(cutout.split()[-1]) > 127
    ys, xs = np.nonzero(a)
    return a, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def body_keypoints(cutout: Image.Image):
    """17 COCO keypoints as [s, t, conf], s/t in 0..1 inside the object's bounding box.
    Returns None when no person pose is found."""
    try:
        model = _pose_model()
    except ImportError:
        return None
    bg = Image.new("RGBA", cutout.size, (128, 128, 128, 255))
    rgb = Image.alpha_composite(bg, cutout).convert("RGB")
    res = model.predict(np.array(rgb)[:, :, ::-1], conf=0.25, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return None
    best = int(np.argmax(res.boxes.conf.cpu().numpy()))
    xy = res.keypoints.xy[best].cpu().numpy()
    conf = res.keypoints.conf[best].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(xy))
    _, (x0, y0, x1, y1) = _alpha_bbox(cutout)
    return [[float((x - x0) / (x1 - x0)), float((y - y0) / (y1 - y0)), float(c)] for (x, y), c in zip(xy, conf)]


def silhouette_rows(cutout: Image.Image, longest: int = 64) -> list[str]:
    """The object's silhouette inside its bounding box, aspect kept, as '0101' rows."""
    a, (x0, y0, x1, y1) = _alpha_bbox(cutout)
    crop = Image.fromarray(a[y0:y1, x0:x1].astype(np.uint8) * 255)
    k = longest / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.BILINEAR)
    m = np.array(crop) > 127
    return ["".join("1" if c else "0" for c in row) for row in m]


def autorig(src: Path, dst: Path, cutout: Image.Image, rig_type: str) -> dict:
    if rig_type not in RIG_TYPES:
        raise ValueError(f"rig type must be one of {RIG_TYPES}")
    if not blender.available():
        raise RuntimeError("Rigging needs Blender. Set SNAP3D_BLENDER to a Blender 4.2+ binary "
                           "(or to a Python that has the `bpy` package).")
    params = {"rig_type": rig_type, "mask": silhouette_rows(cutout), "fbx": True}
    if rig_type == "humanoid":
        params["keypoints"] = body_keypoints(cutout)
    params_path = dst.with_suffix(".params.json")
    params_path.write_text(json.dumps(params))
    blender.run("autorig.py", [str(src), str(dst), str(params_path)], timeout=900)
    if not dst.exists():
        raise RuntimeError("Blender finished but wrote no rigged model")
    return json.loads(dst.with_suffix(".json").read_text())
