"""Snap3D web server: upload a photo, pick detected objects, get .glb models."""
from __future__ import annotations

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import blender, config, rigging, store, worker

app = FastAPI(title="Snap3D")


@app.on_event("startup")
def _startup():
    store.recover_interrupted()
    worker.start()


def _public(scan: dict) -> dict:
    base = f"/files/{scan['id']}"
    out = dict(scan, photo_url=f"{base}/photo.jpg")
    out["objects"] = []
    for o in scan["objects"]:
        o = dict(o, cutout_url=f"{base}/obj_{o['id']}.png")
        if o["status"] == "done":
            o["glb_url"] = f"{base}/obj_{o['id']}.glb"
        if o.get("rig_status") == "done":
            o["rigged_glb_url"] = f"{base}/obj_{o['id']}.rigged.glb"
            o["rigged_fbx_url"] = f"{base}/obj_{o['id']}.rigged.fbx"
        out["objects"].append(o)
    return out


@app.get("/api/config")
def get_config():
    return {"segmenter": config.SEGMENTER, "generator": config.GENERATOR,
            "blender_cleanup": bool(config.BLENDER_PATH) and config.BLENDER_CLEANUP,
            "rigging": blender.available(), "rig_types": list(rigging.RIG_TYPES)}


@app.post("/api/scans")
async def create_scan(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Photo is larger than {config.MAX_UPLOAD_MB} MB")
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "Please upload an image")
    scan = store.new_scan()
    (store.scan_dir(scan["id"]) / "photo").write_bytes(data)
    worker.detect_q.put(scan["id"])
    return _public(scan)


@app.get("/api/scans")
def list_scans():
    return [_public(s) for s in store.list_scans()]


@app.get("/api/scans/{scan_id}")
def get_scan(scan_id: str):
    scan = store.load(scan_id)
    if not scan:
        raise HTTPException(404, "Scan not found")
    return _public(scan)


@app.post("/api/scans/{scan_id}/objects/{obj_id}/generate")
def generate(scan_id: str, obj_id: int):
    scan = store.load(scan_id)
    if not scan or not (0 <= obj_id < len(scan["objects"])):
        raise HTTPException(404, "Object not found")
    o = scan["objects"][obj_id]
    if o["status"] in ("queued", "generating", "cleaning") or o.get("rig_status") in ("queued", "rigging"):
        return _public(scan)
    def fn(s):
        s["objects"][obj_id].update(status="queued", error=None)
    scan = store.update(scan_id, fn)
    worker.generate_q.put((scan_id, obj_id))
    return _public(scan)


@app.post("/api/scans/{scan_id}/objects/{obj_id}/rig")
def rig(scan_id: str, obj_id: int, rig_type: str = Body(..., embed=True)):
    scan = store.load(scan_id)
    if not scan or not (0 <= obj_id < len(scan["objects"])):
        raise HTTPException(404, "Object not found")
    if rig_type not in rigging.RIG_TYPES:
        raise HTTPException(422, f"rig_type must be one of {rigging.RIG_TYPES}")
    if not blender.available():
        raise HTTPException(409, "Rigging needs Blender: set SNAP3D_BLENDER and restart")
    o = scan["objects"][obj_id]
    if o["status"] != "done":
        raise HTTPException(409, "Generate the 3D model first")
    if o.get("rig_status") in ("queued", "rigging"):
        return _public(scan)
    def fn(s):
        s["objects"][obj_id].update(rig_status="queued", rig_type=rig_type, rig_error=None)
    scan = store.update(scan_id, fn)
    worker.rig_q.put((scan_id, obj_id, rig_type))
    return _public(scan)


@app.get("/files/{scan_id}/{name}")
def get_file(scan_id: str, name: str):
    allowed = name == "photo.jpg" or (name.startswith("obj_") and name.endswith((".png", ".glb", ".fbx")))
    if not scan_id.isalnum() or "/" in name or ".." in name or not allowed:
        raise HTTPException(404)
    path = store.scan_dir(scan_id) / name
    if not path.exists():
        raise HTTPException(404)
    headers = {"Content-Disposition": f'attachment; filename="{scan_id}_{name}"'} if name.endswith((".glb", ".fbx")) else None
    return FileResponse(path, headers=headers)


app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
