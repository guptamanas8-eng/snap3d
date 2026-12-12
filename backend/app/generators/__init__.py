"""Image->3D backends. Each takes an RGBA cutout and writes a .glb file."""
from functools import lru_cache

from .. import config


@lru_cache(maxsize=1)
def get_generator():
    name = config.GENERATOR
    if name == "relief":
        from .relief import ReliefGenerator
        return ReliefGenerator()
    if name == "hunyuan3d":
        from .hunyuan3d import Hunyuan3DGenerator
        return Hunyuan3DGenerator()
    if name == "trellis":
        from .trellis import TrellisGenerator
        return TrellisGenerator()
    raise ValueError(f"Unknown SNAP3D_GENERATOR: {name!r}")
