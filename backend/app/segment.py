"""Find objects in a photo and cut each one out onto a square, transparent canvas.

Image->3D models work best on one centered object with the background removed,
so every detection becomes its own RGBA cutout.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import config


@dataclass
class Detection:
    label: str
    score: float
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in original pixels
    cutout: Image.Image               # RGBA, square, object centered


def load_photo(path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # phone photos carry rotation in EXIF
    img = img.convert("RGB")
    img.thumbnail((2048, 2048))
    return img


def make_cutout(img: Image.Image, mask: np.ndarray, pad: float = 0.12, size: int = 768) -> tuple[Image.Image, tuple]:
    """Crop the masked object, pad it to a square and resize."""
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgba = img.convert("RGBA")
    alpha = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    rgba.putalpha(alpha)
    crop = rgba.crop((x0, y0, x1, y1))
    side = int(max(crop.size) * (1 + 2 * pad))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas.resize((size, size), Image.LANCZOS), (int(x0), int(y0), int(x1), int(y1))


@lru_cache(maxsize=1)
def _yolo():
    from ultralytics import YOLO  # imported lazily: heavy
    return YOLO(config.YOLO_MODEL)


def _polygon_mask(size, polygons) -> np.ndarray:
    m = Image.new("L", size, 0)
    draw = ImageDraw.Draw(m)
    for poly in polygons:
        if len(poly) >= 3:
            draw.polygon([tuple(p) for p in poly], fill=255)
    return np.array(m)


def segment_yolo(img: Image.Image) -> list[Detection]:
    res = _yolo().predict(np.array(img)[:, :, ::-1], conf=config.MIN_SCORE, verbose=False)[0]
    if res.masks is None:
        return []
    out = []
    order = np.argsort(-res.boxes.conf.cpu().numpy())
    for i in order[: config.MAX_OBJECTS]:
        mask = _polygon_mask(img.size, [res.masks.xy[i]])
        if mask.sum() < 255 * 400:  # skip tiny specks
            continue
        cutout, bbox = make_cutout(img, mask)
        out.append(Detection(res.names[int(res.boxes.cls[i])], float(res.boxes.conf[i]), bbox, cutout))
    return out


def _background_mask(img: Image.Image) -> np.ndarray:
    """Foreground mask for a single-object photo. Uses rembg when installed,
    otherwise keys out the colour found around the image border."""
    try:
        from rembg import remove
        return np.array(remove(img).split()[-1]) > 127
    except ImportError:
        pass
    from scipy import ndimage
    a = np.asarray(img).astype(np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 90)
    fg = np.linalg.norm(a - bg, axis=2) > max(30.0, spread * 1.5)
    fg = ndimage.binary_opening(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    labels, n = ndimage.label(fg)
    if n == 0:
        return np.ones(fg.shape, bool)
    sizes = ndimage.sum(fg, labels, range(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def segment_single(img: Image.Image) -> list[Detection]:
    mask = _background_mask(img).astype(np.uint8) * 255
    cutout, bbox = make_cutout(img, mask)
    return [Detection("object", 1.0, bbox, cutout)]


def segment(img: Image.Image) -> list[Detection]:
    if config.SEGMENTER == "yolo":
        dets = segment_yolo(img)
        # Nothing recognised (YOLO knows 80 everyday classes): fall back to one object.
        return dets or segment_single(img)
    return segment_single(img)
