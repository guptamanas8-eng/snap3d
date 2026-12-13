"""Background work. Detection and generation run on separate threads so a quick
detection never waits behind a slow 3D generation. Generation is one-at-a-time:
a hobbyist GPU only fits one model run."""
from __future__ import annotations

import queue
import threading
import time
import traceback

from PIL import Image

from . import postprocess, rigging, segment, store
from .generators import get_generator

detect_q: queue.Queue = queue.Queue()
generate_q: queue.Queue = queue.Queue()
rig_q: queue.Queue = queue.Queue()


def _detect_loop():
    while True:
        scan_id = detect_q.get()
        try:
            store.update(scan_id, lambda s: s.update(status="detecting"))
            d = store.scan_dir(scan_id)
            img = segment.load_photo(d / "photo")
            img.save(d / "photo.jpg", quality=90)
            dets = segment.segment(img)
            objects = []
            for i, det in enumerate(dets):
                det.cutout.save(d / f"obj_{i}.png")
                objects.append({"id": i, "label": det.label, "score": round(det.score, 3),
                                "bbox": det.bbox, "status": "detected", "error": None,
                                "seconds": None, "suggested_rig": rigging.suggest_rig(det.label),
                                **RIG_RESET})
            store.update(scan_id, lambda s: s.update(status="ready", objects=objects))
        except Exception as e:
            traceback.print_exc()
            store.update(scan_id, lambda s: s.update(status="failed", error=short_error(e)))


def short_error(e: Exception, limit: int = 300) -> str:
    """One readable line for the web page; the full traceback is in the server log."""
    msg = " ".join(str(e).split()) or type(e).__name__
    return msg if len(msg) <= limit else msg[:limit] + "… (full error in the server log)"


RIG_RESET = {"rig_status": None, "rig_type": None, "rig_error": None, "rig_info": None}


def _set_obj(scan_id, obj_id, **fields):
    def fn(s):
        s["objects"][obj_id].update(fields)
    store.update(scan_id, fn)


def _generate_loop():
    while True:
        scan_id, obj_id = generate_q.get()
        t0 = time.time()
        try:
            _set_obj(scan_id, obj_id, status="generating", error=None, **RIG_RESET)
            d = store.scan_dir(scan_id)
            for old in d.glob(f"obj_{obj_id}.rigged.*"):
                old.unlink()
            cutout = Image.open(d / f"obj_{obj_id}.png").convert("RGBA")
            raw = d / f"obj_{obj_id}.raw.glb"
            get_generator().generate(cutout, raw)
            final = d / f"obj_{obj_id}.glb"
            if postprocess.enabled():
                _set_obj(scan_id, obj_id, status="cleaning")
                postprocess.cleanup(raw, final)
            else:
                raw.replace(final)
            _set_obj(scan_id, obj_id, status="done", seconds=round(time.time() - t0, 1),
                     generator=get_generator().name)
        except Exception as e:
            traceback.print_exc()
            _set_obj(scan_id, obj_id, status="failed", error=short_error(e))


def _rig_loop():
    while True:
        scan_id, obj_id, rig_type = rig_q.get()
        t0 = time.time()
        try:
            _set_obj(scan_id, obj_id, rig_status="rigging", rig_error=None)
            d = store.scan_dir(scan_id)
            cutout = Image.open(d / f"obj_{obj_id}.png").convert("RGBA")
            info = rigging.autorig(d / f"obj_{obj_id}.glb", d / f"obj_{obj_id}.rigged.glb", cutout, rig_type)
            info["seconds"] = round(time.time() - t0, 1)
            _set_obj(scan_id, obj_id, rig_status="done", rig_info=info)
        except Exception as e:
            traceback.print_exc()
            _set_obj(scan_id, obj_id, rig_status="failed", rig_error=short_error(e))


def start():
    threading.Thread(target=_detect_loop, daemon=True, name="detect").start()
    threading.Thread(target=_generate_loop, daemon=True, name="generate").start()
    threading.Thread(target=_rig_loop, daemon=True, name="rig").start()
