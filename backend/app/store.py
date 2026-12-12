"""Scans live on disk: data/scans/<id>/{photo.jpg, scan.json, obj_N.png, obj_N.glb}."""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

from . import config

_lock = threading.RLock()


def scans_dir() -> Path:
    d = config.DATA_DIR / "scans"
    d.mkdir(parents=True, exist_ok=True)
    return d


def scan_dir(scan_id: str) -> Path:
    return scans_dir() / scan_id


def new_scan() -> dict:
    scan = {"id": uuid.uuid4().hex[:12], "created": time.time(), "status": "queued",
            "error": None, "objects": []}
    scan_dir(scan["id"]).mkdir(parents=True)
    save(scan)
    return scan


def load(scan_id: str) -> dict | None:
    if not scan_id.isalnum():
        return None
    p = scan_dir(scan_id) / "scan.json"
    with _lock:
        return json.loads(p.read_text()) if p.exists() else None


def save(scan: dict) -> None:
    p = scan_dir(scan["id"]) / "scan.json"
    with _lock:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(scan, indent=2))
        tmp.replace(p)


def update(scan_id: str, fn) -> dict:
    """Read-modify-write a scan under the lock."""
    with _lock:
        scan = load(scan_id)
        fn(scan)
        save(scan)
        return scan


def list_scans(limit: int = 30) -> list[dict]:
    items = [load(p.name) for p in scans_dir().iterdir() if (p / "scan.json").exists()]
    return sorted((s for s in items if s), key=lambda s: -s["created"])[:limit]


def recover_interrupted() -> None:
    """Anything left running when the server stopped is marked as failed so it can be retried."""
    for scan in list_scans(limit=10_000):
        def fix(s):
            if s["status"] in ("queued", "detecting"):
                s["status"], s["error"] = "failed", "Server restarted; upload again."
            for o in s["objects"]:
                if o["status"] in ("queued", "generating", "cleaning"):
                    o["status"], o["error"] = "failed", "Server restarted; press Generate again."
                if o.get("rig_status") in ("queued", "rigging"):
                    o["rig_status"], o["rig_error"] = "failed", "Server restarted; rig again."
        update(scan["id"], fix)
