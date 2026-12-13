# Snap3D

Take a photo, let Snap3D find the objects in it, and turn any of them into a 3D
model (`.glb`) you can open in Blender. People and four-legged animals can be
auto-rigged and come with ready-made animations. Runs on your own machine with open models.

```
photo ─► YOLO11-seg (find + cut out objects) ─► image→3D model ─► optional Blender cleanup ─► .glb
                                                       └─► auto-rig + animations (Blender) ─► rigged .glb / .fbx
```

## Run it from your phone (Google Colab, no computer needed)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guptamanas8-eng/snap3d/blob/main/colab/snap3d_colab.ipynb)

Open the link on your phone, sign in to Google, tap **Runtime → Run all** and wait for
a link ending in `trycloudflare.com`. Open it and take a photo. For real 3D shapes, pick
**Runtime → Change runtime type → T4 GPU** first and set the generator to `hunyuan3d`
in step 1 (experimental). Free Colab sessions stop after a few hours, and the link
changes every time. Tick *Save to Drive* to keep your models.

### A fixed link instead of a new random one each time

You need a Cloudflare account and a domain name on Cloudflare. The address only works
while the notebook is running.
1. In the Cloudflare dashboard open **Zero Trust → Networks → Tunnels → Create a tunnel**,
   pick **Cloudflared**, name it `snap3d`, and copy the token (the long text after `--token`).
2. Add a **public hostname**, e.g. `snap3d` on your domain, with service type **HTTP** and URL `127.0.0.1:8000`.
3. In Colab, open **Secrets** (key icon), add `CLOUDFLARE_TUNNEL_TOKEN` with the token,
   and turn on **Notebook access**.
4. In step 1 of the notebook set **FIXED_URL** to your address, e.g. `https://snap3d.example.com`, and run all.

## Quick start (any computer, no GPU)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r backend/requirements.txt
scripts/run.sh
# open http://localhost:8000 (on your phone: http://<your-pc-ip>:8000 to use the camera)
```

Without a GPU the app uses the **relief** generator. It inflates each object's
silhouette into a rounded, textured shape. That's good for trying the app and for
quick placeholders, but it is not a real 3D reconstruction. For real models, use
one of the GPU generators below.

## Real 3D models (NVIDIA GPU)

| `SNAP3D_GENERATOR` | Model | VRAM | Notes |
|---|---|---|---|
| `relief` (default) | built-in | none | CPU preview only |
| `hunyuan3d` | Tencent Hunyuan3D-2 | ~6 GB shape, ~16 GB with texture | Set `SNAP3D_HUNYUAN_TEXTURE=0` for grey shape only |
| `trellis` | Microsoft TRELLIS image-large | 16 GB+ | Strong geometry and textures |

Install steps are in the top comment of `backend/app/generators/hunyuan3d.py` and
`trellis.py`. Install the model into the same virtualenv, then run:

```bash
SNAP3D_GENERATOR=hunyuan3d scripts/run.sh
```

Weights download from Hugging Face on first use. The model loads on the first
Generate click, so the first one is slow. Check each model's licence before
using outputs commercially.

## Blender (needed for rigging and cleanup)

Set `SNAP3D_BLENDER` to either:
- a Blender 4.2+ binary, e.g. `/Applications/Blender.app/Contents/MacOS/Blender`, or
- a Python interpreter that has the `bpy` package, which needs no separate Blender install:
  ```bash
  python3 -m venv .bpy-venv && .bpy-venv/bin/pip install bpy
  SNAP3D_BLENDER=$PWD/.bpy-venv/bin/python scripts/run.sh
  ```
  `bpy` pins its own Python and numpy versions, so keep it in a separate venv.

## Auto-rigging and animation

After a model is generated, each card gets a **Rig** button with a skeleton type.
The type is pre-selected from the detected label: `person` and `teddy bear` get a
humanoid skeleton, and cat, dog, horse, sheep, cow, elephant, bear, zebra and
giraffe get a quadruped skeleton. You can override the choice, for example for an
object detected as a generic "object".

| | Humanoid (17 bones) | Quadruped (13–15 bones) |
|---|---|---|
| Joints placed by | Body keypoints detected in the photo (YOLO11-pose), mapped onto the mesh; standard proportions if no pose is found | Analysing the mesh shape: where the legs, head and tail are |
| Animations | Idle, Walk (in place), Wave | Idle, Walk (in place, diagonal gait), tail wag |
| Scale | 1.75 m tall | 1 m tall |

How it works (`blender/autorig.py`):
1. It compares the photo silhouette with the mesh seen from 4 sides, so it knows
   which way the model faces whichever generator made it. It then turns the model
   to face glTF +Z, the usual "front" in Blender and game engines.
2. It places joints. Joint depth is set by ray-casting through the mesh so bones sit
   inside the body.
3. It skins the mesh with Blender's automatic (heat) weights. If more than 2% of the
   vertices end up unweighted, which is common on messy generated meshes, it falls
   back to distance-based weights.
4. It bakes the animations as separate actions and exports a rigged `.glb` and an
   `.fbx` with embedded textures. Bone names use Blender's `.L`/`.R` convention.

The viewer plays each animation and can show the bones. In Blender, imported
animations appear as actions (Action Editor / NLA). The FBX imports into Unity,
Unreal and Godot.

Limits: rigging assumes the subject is standing roughly upright. A sitting dog or
a person curled up will rig, but the animation will look wrong. Fingers, faces and
tails on a humanoid are not rigged. For production-quality humanoid rigs you can
upload the unrigged `.glb` (converted to FBX) to Mixamo, or rig further with Rigify.

## Mesh cleanup

When Blender is configured, Snap3D also cleans each generated model by default
(set `SNAP3D_BLENDER_CLEANUP=0` to turn this off). After each generation it joins the meshes,
merges duplicate vertices, decimates the mesh to a face budget, smooths it,
scales it to 1 m tall and puts the origin at the bottom centre:

```bash
SNAP3D_BLENDER=/path/to/blender SNAP3D_TARGET_FACES=40000 scripts/run.sh
```

You can also run it yourself on any file:
`blender -b -P blender/cleanup.py -- in.glb out.glb --target-faces 20000`

In Blender: **File → Import → glTF 2.0** and choose the downloaded `.glb`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SNAP3D_SEGMENTER` | `yolo` | `yolo` = many objects (80 everyday classes); `single` = whole photo is one object (uses `rembg` if installed) |
| `SNAP3D_MIN_SCORE` | `0.35` | Detection confidence cut-off |
| `SNAP3D_BLENDER` | empty | Blender binary or bpy Python; enables rigging and cleanup |
| `SNAP3D_BLENDER_CLEANUP` | `1` | Run mesh cleanup after generation when Blender is set |
| `SNAP3D_POSE_MODEL` | `yolo11n-pose.pt` | Body keypoint model used for humanoid rigs |
| `SNAP3D_MAX_OBJECTS` | `8` | Max objects per photo |
| `SNAP3D_DATA` | `./data` | Where scans and models are stored |
| `SNAP3D_MAX_UPLOAD_MB` | `20` | Upload size limit |

If YOLO finds nothing it recognises, the whole photo is treated as one object.

## Tips for good results
- Use one object, fully in frame, on a plain background, in even light.
- Objects hidden behind other objects come out with holes. Photograph them on their own.
- The back of the object is invented by the model. Expect the front to look best.

## Layout
```
backend/app/main.py        HTTP API + serves the web page
backend/app/segment.py     detection, masks, square RGBA cutouts
backend/app/generators/    relief (CPU), hunyuan3d, trellis
backend/app/rigging.py     rig type choice, body keypoints, runs autorig
backend/app/blender.py     runs blender/ scripts (Blender binary or bpy Python)
backend/app/worker.py      background threads (detect, generate, rig)
backend/app/store.py       scans saved as folders with scan.json
blender/cleanup.py         headless Blender cleanup
blender/autorig.py         skeleton fitting, skinning, animations, .glb/.fbx export
frontend/                  plain HTML/JS + three.js viewer
```

## API
- `POST /api/scans` (multipart `file`) creates a scan and starts detection
- `GET /api/scans/{id}` returns status, detected objects and model URLs
- `POST /api/scans/{id}/objects/{n}/generate` queues 3D generation
- `POST /api/scans/{id}/objects/{n}/rig` with `{"rig_type": "humanoid" | "quadruped"}` queues rigging
- `GET /files/{id}/obj_{n}.glb` downloads a model; `obj_{n}.rigged.glb` / `.rigged.fbx` download the rigged versions

## Roadmap
- Multi-photo input for better backs
- Learned auto-rigging (e.g. UniRig) as a GPU option for any shape, including birds and creatures
- More animations (run, jump, sit) and retargeting of mocap clips
- A Blender add-on that pulls models straight into the scene
