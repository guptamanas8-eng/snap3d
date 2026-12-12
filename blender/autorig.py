"""Auto-rig a generated mesh as a person (humanoid) or a four-legged animal (quadruped),
skin it, add a few looping animations and export .glb (+ .fbx).

    blender -b --factory-startup -P autorig.py -- in.glb out.glb params.json
    python autorig.py -- in.glb out.glb params.json        # with the `bpy` pip module

params.json:
    rig_type   "humanoid" | "quadruped"
    height     final height in metres (default 1.75 humanoid, 1.0 quadruped)
    keypoints  optional, 17 COCO body keypoints [s, t, conf] with s,t in 0..1 measured
               inside the object's bounding box in the photo (s: left->right, t: top->bottom)
    mask       optional, the object's silhouette in the photo as a list of "0101.." rows
               (used to work out which way the mesh faces)
    fbx        also write a .fbx next to the .glb (default true)

Working frame after `canonicalize`: Z up, the character faces -Y (glTF +Z, the usual
"front"), its left side is +X. Blender 4.2+ / 5.x.
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

FPS = 30
UP, DOWN = Vector((0, 0, 1)), Vector((0, 0, -1))
X_AXIS, Z_AXIS = Vector((1, 0, 0)), Vector((0, 0, 1))


def log(*a):
    print("autorig:", *a, flush=True)


# --------------------------------------------------------------------------- scene / mesh

def load_mesh(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        sys.exit("autorig: no mesh in " + str(path))
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    for o in list(bpy.context.scene.objects):  # drop empties/cameras left by the importer
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = "Model"
    # Heat weighting is slow on dense meshes and generators often emit 200k+ faces.
    if len(obj.data.polygons) > 60000:
        mod = obj.modifiers.new("decimate", "DECIMATE")
        mod.ratio = 50000 / len(obj.data.polygons)
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def verts_np(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def sample_points(obj):
    """Vertices plus face centres: enough density to rasterise a silhouette."""
    v = verts_np(obj)
    c = np.empty(len(obj.data.polygons) * 3)
    obj.data.polygons.foreach_get("center", c)
    return np.concatenate([v, c.reshape(-1, 3)])


def rotate_obj(obj, angle_z):
    # Rotate the mesh data itself: imported glTF objects use quaternion rotation
    # mode, so setting rotation_euler would be silently ignored.
    obj.data.transform(Matrix.Rotation(angle_z, 4, "Z"))
    obj.data.update()


def normalise(obj, height):
    """Scale to `height`, centre on X/Y, feet on the floor."""
    v = verts_np(obj)
    lo, hi = v.min(0), v.max(0)
    k = height / max(hi[2] - lo[2], 1e-6)
    obj.data.transform(Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))))
    obj.data.transform(Matrix.Scale(k, 4))
    obj.data.update()


# --------------------------------------------------------------------------- orientation

def _grid(u, v, n=48):
    """Occupancy grid of points normalised to their own bounding box."""
    u = (u - u.min()) / max(np.ptp(u), 1e-9)
    v = (v - v.min()) / max(np.ptp(v), 1e-9)
    g = np.zeros((n, n), bool)
    g[np.clip((v * (n - 1)).astype(int), 0, n - 1), np.clip((u * (n - 1)).astype(int), 0, n - 1)] = True
    return _dilate(g)


def _dilate(g):
    d = g.copy()
    d[1:] |= g[:-1]; d[:-1] |= g[1:]; d[:, 1:] |= g[:, :-1]; d[:, :-1] |= g[:, 1:]
    return d


def _mask_grid(rows, n=48):
    m = np.array([[c == "1" for c in r] for r in rows], bool)
    ys, xs = np.nonzero(m)
    # keep image convention: row 0 is the top -> flip so v grows upward like the mesh
    return _grid(xs.astype(float), (m.shape[0] - 1 - ys).astype(float), n), np.ptp(xs) / max(np.ptp(ys), 1)


# Camera directions to test. "turn" rotates the mesh about Z so that camera ends up at -Y.
# (camera axis, image-right axis, turn)
VIEWS = [
    ("-Y", np.array([1, 0, 0]), 0.0),
    ("+Y", np.array([-1, 0, 0]), math.pi),
    ("-X", np.array([0, -1, 0]), -math.pi / 2),
    ("+X", np.array([0, 1, 0]), math.pi / 2),
]


def canonicalize(obj, mask_rows):
    """Turn the mesh so the side seen in the photo faces -Y.

    Compares the photo silhouette with the mesh's outline seen from 4 directions.
    Generators differ in which way their output faces, so this keeps the rig
    independent of the generator. Without a mask we assume glTF's +Z front."""
    if not mask_rows:
        return "-Y (assumed)"
    pts = sample_points(obj)
    ref, ref_ar = _mask_grid(mask_rows)
    scores = []
    for name, right, turn in VIEWS:
        u = pts @ right
        g = _grid(u, pts[:, 2])
        iou = (g & ref).sum() / max((g | ref).sum(), 1)
        ar = np.ptp(u) / max(np.ptp(pts[:, 2]), 1e-9)
        scores.append(iou * min(ar, ref_ar) / max(ar, ref_ar, 1e-9))
    best = int(np.argmax(scores))
    # Prefer the conventional front unless another view is clearly better.
    if scores[0] >= scores[best] - 0.02:
        best = 0
    log("view scores", {VIEWS[i][0]: round(s, 3) for i, s in enumerate(scores)}, "->", VIEWS[best][0])
    if VIEWS[best][2]:
        rotate_obj(obj, VIEWS[best][2])
    return VIEWS[best][0]


# --------------------------------------------------------------------------- depth helper

class Depth:
    """Puts joints in the middle of the body along the viewing (Y) axis."""

    def __init__(self, obj):
        dg = bpy.context.evaluated_depsgraph_get()
        self.bvh = BVHTree.FromObject(obj, dg)
        v = verts_np(obj)
        self.ylo, self.yhi = v[:, 1].min() - 1, v[:, 1].max() + 1
        self.ymid = (v[:, 1].min() + v[:, 1].max()) / 2

    def __call__(self, x, z):
        a = self.bvh.ray_cast(Vector((x, self.ylo, z)), Vector((0, 1, 0)))[0]
        b = self.bvh.ray_cast(Vector((x, self.yhi, z)), Vector((0, -1, 0)))[0]
        if a is not None and b is not None:
            return Vector((x, (a.y + b.y) / 2, z))
        hit = self.bvh.find_nearest(Vector((x, self.ymid, z)))[0]
        return Vector((x, hit.y if hit else self.ymid, z))


# --------------------------------------------------------------------------- humanoid joints

COCO = ["nose", "eye_l", "eye_r", "ear_l", "ear_r", "shoulder_l", "shoulder_r", "elbow_l", "elbow_r",
        "wrist_l", "wrist_r", "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r"]


def humanoid_template(lo, hi):
    """Standard proportions inside the bounding box (x, z only). Detects T-pose by width."""
    w, h = hi[0] - lo[0], hi[2] - lo[2]
    cx = (lo[0] + hi[0]) / 2
    z = lambda f: lo[2] + f * h
    sh = min(0.13 * h, 0.3 * w)
    j = {"hip_l": (cx + 0.06 * h, z(.50)), "hip_r": (cx - 0.06 * h, z(.50)),
         "knee_l": (cx + 0.06 * h, z(.28)), "knee_r": (cx - 0.06 * h, z(.28)),
         "ankle_l": (cx + 0.06 * h, z(.05)), "ankle_r": (cx - 0.06 * h, z(.05)),
         "shoulder_l": (cx + sh, z(.81)), "shoulder_r": (cx - sh, z(.81)),
         "head": (cx, z(.92))}
    if w > 0.75 * h:  # arms out sideways
        reach = w / 2 - sh
        for s, sign in (("l", 1), ("r", -1)):
            j[f"elbow_{s}"] = (cx + sign * (sh + 0.45 * reach), z(.81))
            j[f"wrist_{s}"] = (cx + sign * (sh + 0.85 * reach), z(.81))
    else:             # arms hanging
        for s, sign in (("l", 1), ("r", -1)):
            x = cx + sign * min(sh + 0.03 * h, w / 2 - 0.02 * h)
            j[f"elbow_{s}"] = (x, z(.63))
            j[f"wrist_{s}"] = (x, z(.48))
    return j


def humanoid_joints(obj, keypoints):
    v = verts_np(obj)
    lo, hi = v.min(0), v.max(0)
    tpl = humanoid_template(lo, hi)
    j, used = dict(tpl), 0
    if keypoints:
        def to_world(s, t):
            return (lo[0] + s * (hi[0] - lo[0]), hi[2] - t * (hi[2] - lo[2]))
        kp = {COCO[i]: (to_world(s, t), c) for i, (s, t, c) in enumerate(keypoints)}
        core = ["shoulder_l", "shoulder_r", "hip_l", "hip_r"]
        if all(kp[n][1] > 0.3 for n in core):
            for n in ["shoulder_l", "shoulder_r", "hip_l", "hip_r", "elbow_l", "elbow_r",
                      "wrist_l", "wrist_r", "knee_l", "knee_r", "ankle_l", "ankle_r"]:
                if kp[n][1] > 0.3:
                    j[n] = kp[n][0]
                    used += 1
            face = [kp[n][0] for n in ("nose", "eye_l", "eye_r", "ear_l", "ear_r") if kp[n][1] > 0.3]
            if face:
                j["head"] = (sum(p[0] for p in face) / len(face), sum(p[1] for p in face) / len(face))
            # A person photographed from the front has their left on the image right (+X).
            # If the detector swapped sides, swap back so .L really is the left.
            if j["shoulder_l"][0] < j["shoulder_r"][0]:
                for a in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
                    j[f"{a}_l"], j[f"{a}_r"] = j[f"{a}_r"], j[f"{a}_l"]
    depth = Depth(obj)
    P = {n: depth(x, z) for n, (x, z) in j.items()}
    P["mid_hip"] = (P["hip_l"] + P["hip_r"]) / 2
    P["mid_sh"] = (P["shoulder_l"] + P["shoulder_r"]) / 2
    P["chest"] = P["mid_hip"].lerp(P["mid_sh"], 0.5)
    P["neck"] = P["mid_sh"].lerp(P["head"], 0.45)
    P["head_top"] = Vector((P["head"].x, P["head"].y, hi[2]))
    for s in ("l", "r"):
        P[f"hand_{s}"] = P[f"wrist_{s}"] + (P[f"wrist_{s}"] - P[f"elbow_{s}"]) * 0.45
        P[f"toe_{s}"] = Vector((P[f"ankle_{s}"].x, P[f"ankle_{s}"].y - 0.07 * (hi[2] - lo[2]), lo[2]))
    method = f"pose keypoints ({used}/12 limb joints)" if used else "proportional template"
    return P, method


def humanoid_bones(P):
    b = [("root", None, Vector((P["mid_hip"].x, P["mid_hip"].y, 0)), Vector((P["mid_hip"].x, P["mid_hip"].y, 0.15)), False),
         ("hips", "root", P["mid_hip"], P["chest"], True),
         ("chest", "hips", P["chest"], P["mid_sh"], True),
         ("neck", "chest", P["mid_sh"], P["neck"], True),
         ("head", "neck", P["neck"], P["head_top"], True)]
    for s, S in (("l", "L"), ("r", "R")):
        b += [(f"upper_arm.{S}", "chest", P[f"shoulder_{s}"], P[f"elbow_{s}"], True),
              (f"forearm.{S}", f"upper_arm.{S}", P[f"elbow_{s}"], P[f"wrist_{s}"], True),
              (f"hand.{S}", f"forearm.{S}", P[f"wrist_{s}"], P[f"hand_{s}"], True),
              (f"thigh.{S}", "hips", P[f"hip_{s}"], P[f"knee_{s}"], True),
              (f"shin.{S}", f"thigh.{S}", P[f"knee_{s}"], P[f"ankle_{s}"], True),
              (f"foot.{S}", f"shin.{S}", P[f"ankle_{s}"], P[f"toe_{s}"], True)]
    return b


# --------------------------------------------------------------------------- quadruped joints

def _two_clusters(y, iters=20):
    a, b = np.percentile(y, 20), np.percentile(y, 80)
    for _ in range(iters):
        m = np.abs(y - a) < np.abs(y - b)
        if m.all() or not m.any():
            break
        a, b = y[m].mean(), y[~m].mean()
    return a, b


def face_head_forward(obj):
    """After canonicalize the animal is seen side-on, body along X. Find the head
    (the taller end) and turn the mesh so the head points -Y."""
    v = verts_np(obj)
    x = v[:, 0]
    lo, hi = x.min(), x.max()
    L = hi - lo
    left = v[x < lo + 0.3 * L, 2]
    right = v[x > hi - 0.3 * L, 2]
    head_at_plus_x = (right.max() if len(right) else 0) >= (left.max() if len(left) else 0)
    # head at +X -> turn -90deg (+X -> -Y); head at -X -> turn +90deg
    rotate_obj(obj, -math.pi / 2 if head_at_plus_x else math.pi / 2)


def quadruped_joints(obj):
    v = verts_np(obj)
    lo, hi = v.min(0), v.max(0)
    H, L, W = hi[2] - lo[2], hi[1] - lo[1], hi[0] - lo[0]
    x, y, z = v[:, 0], v[:, 1], v[:, 2]

    # Leg top: lowest height at which the body covers most of its length without gaps.
    bins = 30
    leg_top = lo[2] + 0.4 * H
    for f in np.linspace(0.08, 0.7, 32):
        band = (z > lo[2] + f * H - 0.03 * H) & (z < lo[2] + f * H + 0.03 * H)
        if band.sum() < 10:
            continue
        occ = np.histogram(y[band], bins=bins, range=(lo[1], hi[1]))[0] > 0
        idx = np.nonzero(occ)[0]
        span = idx.max() - idx.min() + 1
        if span > 0.45 * bins and occ[idx.min():idx.max() + 1].mean() > 0.85:
            leg_top = lo[2] + f * H
            break

    feet = z < lo[2] + 0.12 * H
    fy, by = _two_clusters(y[feet]) if feet.sum() > 10 else (lo[1] + 0.25 * L, hi[1] - 0.25 * L)
    front_y, back_y = min(fy, by), max(fy, by)  # forward is -Y

    torso = z > leg_top
    top_at = lambda yy: z[torso & (np.abs(y - yy) < 0.08 * L)].max(initial=leg_top + 0.3 * H)
    t_mid = lambda yy: (leg_top + top_at(yy)) / 2
    lat = 0.22 * W
    depth_mid = lambda yy, zz: Vector((0, yy, zz))

    P = {"hip": depth_mid(back_y, t_mid(back_y)), "shoulder": depth_mid(front_y, t_mid(front_y))}
    P["mid"] = P["hip"].lerp(P["shoulder"], 0.5)

    # Head: what lies in front of the front legs, above the torso centre.
    fore = (y < front_y - 0.05 * L) & (z > P["shoulder"].z - 0.1 * H)
    if fore.sum() > 10:
        tip_i = np.argmin(np.where(fore, y, np.inf))
        tip = Vector((0, y[tip_i] + 0.03 * L, z[tip_i]))
        base_y = front_y + 0.45 * (tip.y - front_y)
        near = fore & (np.abs(y - base_y) < 0.06 * L)
        base = Vector((0, base_y, z[near].mean() if near.any() else tip.z))
    else:  # head above the front legs (e.g. giraffe seen oddly): go up from the shoulder
        base = P["shoulder"] + Vector((0, -0.05 * L, 0.25 * H))
        tip = Vector((0, front_y - 0.1 * L, top_at(front_y)))
    P["neck"], P["head_tip"] = base, tip

    # Tail: anything well behind the back legs.
    aft = (y > back_y + 0.08 * L) & (z > leg_top)
    P["tail"] = None
    if aft.sum() > 10:
        ti = np.argmax(np.where(aft, y, -np.inf))
        P["tail"] = Vector((0, y[ti], z[ti]))

    for end, yy in (("front", front_y), ("back", back_y)):
        for s, sign in (("L", 1), ("R", -1)):
            top = Vector((sign * lat, yy, leg_top + 0.15 * (P["hip"].z - leg_top) + 0.1 * H))
            foot = Vector((sign * lat, yy, lo[2]))
            P[f"{end}_top.{s}"] = top
            P[f"{end}_knee.{s}"] = top.lerp(foot, 0.5) + Vector((0, 0.02 * L if end == "front" else -0.02 * L, 0))
            P[f"{end}_foot.{s}"] = foot
    return P, "body-shape analysis"


def quadruped_bones(P):
    mh = P["hip"]
    b = [("root", None, Vector((0, mh.y / 2 + P["shoulder"].y / 2, 0)), Vector((0, mh.y / 2 + P["shoulder"].y / 2, 0.15)), False),
         ("hips", "root", P["hip"], P["mid"], True),
         ("chest", "hips", P["mid"], P["shoulder"], True),
         ("neck", "chest", P["shoulder"], P["neck"], True),
         ("head", "neck", P["neck"], P["head_tip"], True)]
    if P["tail"] is not None:
        mid = P["hip"].lerp(P["tail"], 0.5)
        b += [("tail.1", "hips", P["hip"], mid, True), ("tail.2", "tail.1", mid, P["tail"], True)]
    for end, parent in (("front", "chest"), ("back", "hips")):
        for s in ("L", "R"):
            b += [(f"{end}_upper.{s}", parent, P[f"{end}_top.{s}"], P[f"{end}_knee.{s}"], True),
                  (f"{end}_lower.{s}", f"{end}_upper.{s}", P[f"{end}_knee.{s}"], P[f"{end}_foot.{s}"], True)]
    return b


# --------------------------------------------------------------------------- armature + skin

def build_armature(bones):
    arm = bpy.data.armatures.new("Armature")
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, head, tail, deform in bones:
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail = head, tail
        if (tail - head).length < 1e-4:
            eb.tail = head + Vector((0, 0, 0.02))
        eb.use_deform = deform
        if parent:
            eb.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm.display_type = "STICK"
    return rig


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def distance_weights(obj, rig):
    """Fallback skinning: weight each vertex by inverse distance to the nearest bones."""
    for vg in list(obj.vertex_groups):
        obj.vertex_groups.remove(vg)
    v = verts_np(obj)
    bones = [b for b in rig.data.bones if b.use_deform]
    d = np.stack([_seg_dist(v, np.array(b.head_local), np.array(b.tail_local)) for b in bones], 1)
    w = 1.0 / (d + 1e-3) ** 4
    top = np.argsort(-w, 1)[:, :3]
    keep = np.zeros_like(w, bool)
    np.put_along_axis(keep, top, True, 1)
    w = np.where(keep, w, 0)
    w /= w.sum(1, keepdims=True)
    for j, b in enumerate(bones):
        vg = obj.vertex_groups.new(name=b.name)
        for i in np.nonzero(w[:, j] > 0.01)[0]:
            vg.add([int(i)], float(w[i, j]), "REPLACE")
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None) or obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    obj.parent = rig


def unweighted_fraction(obj):
    n = sum(1 for v in obj.data.vertices if sum(g.weight for g in v.groups) < 1e-3)
    return n / max(len(obj.data.vertices), 1)


def skin(obj, rig):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        miss = unweighted_fraction(obj)
    except RuntimeError as e:
        log("heat weighting failed:", e)
        miss = 1.0
    if miss > 0.02:
        log(f"heat weighting left {miss:.0%} of vertices unweighted; using distance weights")
        distance_weights(obj, rig)
        return "distance"
    return "heat"


# --------------------------------------------------------------------------- animation

def q(axis, deg):
    return Quaternion(axis, math.radians(deg))


def aim(rest_dir, target):
    return rest_dir.rotation_difference(Vector(target).normalized())


def humanoid_clips(rig, H):
    rest = {b.name: b.vector.normalized() for b in rig.data.bones}

    def idle(t):  # t in 0..1
        s = math.sin(2 * math.pi * t)
        return {"chest": q(X_AXIS, 1.5 * s), "head": q(Z_AXIS, 10 * math.sin(2 * math.pi * t)) @ q(X_AXIS, 2 * s),
                "upper_arm.L": q(Vector((0, 1, 0)), 2 * s), "upper_arm.R": q(Vector((0, 1, 0)), -2 * s)}, 0.004 * H * (1 + s)

    def walk(t):
        p = 2 * math.pi * t
        out = {"hips": q(Z_AXIS, 4 * math.sin(p)), "chest": q(Z_AXIS, -6 * math.sin(p))}
        for S, ph in (("L", 0.0), ("R", math.pi)):
            swing = 28 * math.sin(p + ph)              # + = leg forward
            thigh = q(X_AXIS, -swing)
            knee = 35 * max(0.0, math.sin(p + ph - 1.2))  # bend while the leg swings through
            out[f"thigh.{S}"] = thigh
            out[f"shin.{S}"] = thigh @ q(X_AXIS, knee)
            out[f"foot.{S}"] = thigh @ q(X_AXIS, knee * 0.4)
            arm = q(X_AXIS, 22 * math.sin(p + ph))     # arms swing opposite their leg
            out[f"upper_arm.{S}"] = arm
            out[f"forearm.{S}"] = arm @ q(X_AXIS, -12)
        bob = 0.012 * H * abs(math.cos(p))
        return out, bob

    def wave(t):
        p = 2 * math.pi * t
        up = aim(rest["upper_arm.R"], (-0.55, -0.1, 0.83))
        fore = aim(rest["forearm.R"], (-0.15 + 0.35 * math.sin(2 * p), -0.15, 1.0))
        return {"upper_arm.R": up, "forearm.R": fore, "hand.R": fore,
                "head": q(Z_AXIS, -8), "chest": q(Z_AXIS, -3)}, 0.0

    return [("Idle", 60, idle), ("Walk", 32, walk), ("Wave", 48, wave)]


def quadruped_clips(rig, H):
    has_tail = "tail.1" in rig.data.bones

    def walk(t):
        p = 2 * math.pi * t
        out = {"chest": q(Z_AXIS, 3 * math.sin(p)), "head": q(X_AXIS, 3 * math.sin(2 * p))}
        # diagonal pairs move together: front-left with back-right
        for name, ph in (("front_upper.L", 0), ("back_upper.R", 0), ("front_upper.R", math.pi), ("back_upper.L", math.pi)):
            swing = 24 * math.sin(p + ph)
            upper = q(X_AXIS, -swing)
            knee = 30 * max(0.0, math.sin(p + ph - 1.2))
            out[name] = upper
            out[name.replace("upper", "lower")] = upper @ q(X_AXIS, knee)
        if has_tail:
            out["tail.1"] = q(Z_AXIS, 12 * math.sin(p))
            out["tail.2"] = q(Z_AXIS, 22 * math.sin(p - 0.6))
        return out, 0.01 * H * abs(math.cos(p))

    def idle(t):
        p = 2 * math.pi * t
        out = {"chest": q(X_AXIS, 1.5 * math.sin(p)), "neck": q(X_AXIS, 4 * math.sin(p)),
               "head": q(Z_AXIS, 12 * math.sin(p))}
        if has_tail:
            out["tail.1"] = q(Z_AXIS, 18 * math.sin(2 * p))
            out["tail.2"] = q(Z_AXIS, 30 * math.sin(2 * p - 0.8))
        return out, 0.0

    return [("Idle", 60, idle), ("Walk", 32, walk)]


def bake_clips(rig, clips):
    """Each clip returns world-space rotations G (about each bone's head) plus a root lift.
    Pose basis for a bone with armature-space rest rotation R:  B = R^-1 G_parent^-1 G R.
    Bones a clip doesn't mention follow their parent rigidly."""
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    order = []
    def visit(b):
        order.append(b)
        for c in b.children:
            visit(c)
    for b in rig.data.bones:
        if b.parent is None:
            visit(b)
    rest_q = {b.name: b.matrix_local.to_quaternion() for b in order}
    rest_m = {b.name: b.matrix_local.to_3x3() for b in order}
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"

    rig.animation_data_create()
    names = []
    for clip_name, frames, fn in clips:
        action = bpy.data.actions.new(clip_name)
        action.use_fake_user = True
        rig.animation_data.action = action
        prev = {}
        for f in range(0, frames + 1, 2):
            G_map, lift = fn((f % frames) / frames)
            G = {}
            for b in order:
                parent_G = G[b.parent.name] if b.parent else Quaternion()
                G[b.name] = G_map.get(b.name, parent_G)
                B = rest_q[b.name].inverted() @ parent_G.inverted() @ G[b.name] @ rest_q[b.name]
                if b.name in prev and prev[b.name].dot(B) < 0:
                    B.negate()
                prev[b.name] = B
                pb = rig.pose.bones[b.name]
                pb.rotation_quaternion = B
                pb.keyframe_insert("rotation_quaternion", frame=f + 1)
            root = rig.pose.bones["root"]
            root.location = rest_m["root"].transposed() @ Vector((0, 0, lift))
            root.keyframe_insert("location", frame=f + 1)
        track = rig.animation_data.nla_tracks.new()
        track.name = clip_name
        track.strips.new(clip_name, 1, action)
        names.append(clip_name)
        # reset pose for the next clip
        for pb in rig.pose.bones:
            pb.rotation_quaternion = Quaternion()
            pb.location = Vector()
    rig.animation_data.action = None
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.scene.render.fps = FPS
    return names


# --------------------------------------------------------------------------- main

def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    src, dst, params_path = argv[:3]
    params = json.loads(Path(params_path).read_text())
    rig_type = params["rig_type"]
    height = float(params.get("height") or (1.75 if rig_type == "humanoid" else 1.0))

    obj = load_mesh(src)
    view = canonicalize(obj, params.get("mask"))
    if rig_type == "quadruped":
        face_head_forward(obj)
    normalise(obj, height)

    if rig_type == "humanoid":
        P, method = humanoid_joints(obj, params.get("keypoints"))
        rig = build_armature(humanoid_bones(P))
        weights = skin(obj, rig)
        clips = bake_clips(rig, humanoid_clips(rig, height))
    elif rig_type == "quadruped":
        P, method = quadruped_joints(obj)
        rig = build_armature(quadruped_bones(P))
        weights = skin(obj, rig)
        clips = bake_clips(rig, quadruped_clips(rig, height))
    else:
        sys.exit(f"autorig: unknown rig_type {rig_type!r}")

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", export_skins=True,
                              export_animations=True, export_animation_mode="ACTIONS",
                              export_force_sampling=True, export_frame_range=False)
    if params.get("fbx", True):
        # The glTF importer puts a Mix node (vertex-colour multiply) between the texture
        # and Base Color; the FBX exporter only follows a direct link.
        for mat in bpy.data.materials:
            if not mat.use_nodes:
                continue
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            tex = next((n for n in nodes if n.type == "TEX_IMAGE"), None)
            if bsdf and tex:
                links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        # glTF textures live packed in memory; FBX embedding needs real files.
        tex_dir = Path(dst).with_suffix(".textures")
        tex_dir.mkdir(exist_ok=True)
        for i, img in enumerate(bpy.data.images):
            if img.packed_file or not img.filepath:
                img.filepath_raw = str(tex_dir / f"tex_{i}.png")
                img.file_format = "PNG"
                img.save()
        bpy.ops.export_scene.fbx(filepath=str(Path(dst).with_suffix(".fbx")), add_leaf_bones=False,
                                 bake_anim=True, bake_anim_use_all_actions=True,
                                 bake_anim_use_nla_strips=False, path_mode="COPY", embed_textures=True)
    info = {"rig_type": rig_type, "method": method, "weights": weights, "view": view,
            "bones": len(rig.data.bones), "animations": clips, "height_m": height}
    Path(dst).with_suffix(".json").write_text(json.dumps(info))
    log("done", info)


if __name__ == "__main__":
    main()
