"""Headless Blender cleanup for generated meshes.

    blender -b --factory-startup -P cleanup.py -- in.glb out.glb [--target-faces 40000]

Steps: import -> join meshes -> merge doubles -> decimate to a face budget ->
shade smooth with auto-smooth-like normals -> origin at the bottom centre,
scaled to 1 m tall, standing on the floor -> export .glb.
Tested API: Blender 4.x.
"""
import argparse
import sys

import bpy
import bmesh
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--target-faces", type=int, default=40000)
ap.add_argument("--height", type=float, default=1.0, help="final height in metres")
args = ap.parse_args(argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args.src)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    sys.exit("no mesh in " + args.src)

bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# Merge duplicate vertices left by generators.
bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
bm.to_mesh(obj.data)
bm.free()

faces = len(obj.data.polygons)
if faces > args.target_faces:
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.ratio = args.target_faces / faces
    bpy.ops.object.modifier_apply(modifier=mod.name)

bpy.ops.object.shade_smooth()
try:  # Blender 4.1+
    bpy.ops.object.shade_auto_smooth(angle=0.6)
except Exception:
    pass

# Normalise size and put the origin at the bottom centre.
corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
size = hi - lo
scale = args.height / max(size.z, 1e-6)
obj.location -= Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
bpy.ops.object.transform_apply(location=True)
obj.scale = (scale, scale, scale)
bpy.ops.object.transform_apply(scale=True)

bpy.ops.export_scene.gltf(filepath=args.dst, export_format="GLB", use_selection=False)
print(f"cleanup: {faces} -> {len(obj.data.polygons)} faces, wrote {args.dst}")
