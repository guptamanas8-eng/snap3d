"""Runtime settings, read from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SNAP3D_DATA", ROOT / "data"))
FRONTEND_DIR = ROOT / "frontend"

# Which segmenter finds objects: "yolo" (multi-object, needs ultralytics) or
# "single" (treat the photo as one object; uses rembg if installed).
SEGMENTER = os.environ.get("SNAP3D_SEGMENTER", "yolo")
YOLO_MODEL = os.environ.get("SNAP3D_YOLO_MODEL", "yolo11n-seg.pt")
MIN_SCORE = float(os.environ.get("SNAP3D_MIN_SCORE", "0.35"))
POSE_MODEL = os.environ.get("SNAP3D_POSE_MODEL", "yolo11n-pose.pt")
MAX_OBJECTS = int(os.environ.get("SNAP3D_MAX_OBJECTS", "8"))

# Which image->3D model: "relief" (CPU preview, no GPU), "hunyuan3d", "trellis".
GENERATOR = os.environ.get("SNAP3D_GENERATOR", "relief")
HUNYUAN_TEXTURE = os.environ.get("SNAP3D_HUNYUAN_TEXTURE", "1") == "1"

# Blender is used for cleanup and auto-rigging. A Blender 4.2+ binary, or a Python
# interpreter with the `bpy` pip package. Leave empty to disable both.
BLENDER_PATH = os.environ.get("SNAP3D_BLENDER", "")
BLENDER_CLEANUP = os.environ.get("SNAP3D_BLENDER_CLEANUP", "1") == "1"
TARGET_FACES = int(os.environ.get("SNAP3D_TARGET_FACES", "40000"))

MAX_UPLOAD_MB = int(os.environ.get("SNAP3D_MAX_UPLOAD_MB", "20"))
