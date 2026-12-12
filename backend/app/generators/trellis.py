"""Microsoft TRELLIS (image-large): structured latents -> textured mesh.

Install (Linux, CUDA GPU with 16 GB+ VRAM):
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS && cd TRELLIS
    . ./setup.sh --basic --xformers --flash-attn --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
    # then run Snap3D with TRELLIS on PYTHONPATH
Weights download from Hugging Face (microsoft/TRELLIS-image-large) on first run.
"""
from pathlib import Path

from PIL import Image


class TrellisGenerator:
    name = "trellis"

    def __init__(self, repo: str = "microsoft/TRELLIS-image-large"):
        from trellis.pipelines import TrellisImageTo3DPipeline
        self.pipe = TrellisImageTo3DPipeline.from_pretrained(repo)
        self.pipe.cuda()

    def generate(self, cutout: Image.Image, out_path: Path) -> None:
        from trellis.utils import postprocessing_utils
        out = self.pipe.run(cutout, seed=1)
        glb = postprocessing_utils.to_glb(
            out["gaussian"][0], out["mesh"][0], simplify=0.95, texture_size=1024
        )
        glb.export(str(out_path))
