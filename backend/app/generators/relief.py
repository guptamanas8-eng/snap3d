"""CPU fallback: "inflate" the cutout's silhouette into a puffy, textured shape.

It is not a real reconstruction. It exists so the whole app runs on any laptop
without a GPU, and it gives a usable placeholder mesh for Blender.
"""
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage


class ReliefGenerator:
    name = "relief"

    def __init__(self, grid: int = 160, puff: float = 0.8):
        self.grid = grid
        self.puff = puff  # dome height as a fraction of the shape's local half-width

    def generate(self, cutout: Image.Image, out_path: Path) -> None:
        small = cutout.resize((self.grid, self.grid), Image.BILINEAR)
        mask = np.array(small.split()[-1]) > 127
        mask = ndimage.binary_opening(mask) | (mask & ndimage.binary_erosion(mask))
        # Height grows with sqrt(distance to the silhouette edge): a rounded "balloon".
        # Scaled by the thickest part, so thin shapes (a standing person) stay thin
        # and narrow parts (arms, legs) stay narrow.
        dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        h = self.puff * np.sqrt(dist * dist.max()) / (self.grid - 1)

        n = self.grid
        ys, xs = np.mgrid[0:n, 0:n]
        x = xs / (n - 1) - 0.5
        y = 0.5 - ys / (n - 1)
        uv = np.stack([xs / (n - 1), 1 - ys / (n - 1)], -1).reshape(-1, 2)

        idx = np.arange(n * n).reshape(n, n)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        keep = (mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]).ravel()
        quads = np.stack([a.ravel(), b.ravel(), c.ravel(), d.ravel()], 1)[keep]
        front_f = np.concatenate([quads[:, [0, 2, 1]], quads[:, [1, 2, 3]]])
        back_f = front_f[:, ::-1] + n * n  # same grid, flipped winding

        front_v = np.stack([x, y, h], -1).reshape(-1, 3)
        back_v = np.stack([x, y, -h], -1).reshape(-1, 3)
        verts = np.concatenate([front_v, back_v])
        faces = np.concatenate([front_f, back_f])
        uvs = np.concatenate([uv, uv])  # back shows the mirrored photo

        mesh = trimesh.Trimesh(verts, faces, process=False)
        tex = cutout.convert("RGB").resize((1024, 1024))
        mesh.visual = trimesh.visual.TextureVisuals(uv=uvs, image=tex)
        mesh.remove_unreferenced_vertices()
        # Merge front/back where they meet at the rim so the mesh is closed-ish.
        mesh.merge_vertices(merge_tex=False, merge_norm=True)
        mesh.export(out_path)
