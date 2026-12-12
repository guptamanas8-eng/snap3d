"""Tencent Hunyuan3D-2: shape (DiT flow matching) + optional texture painting.

Install (CUDA GPU, ~16 GB VRAM for shape+texture, ~6 GB shape only):
    git clone https://github.com/Tencent/Hunyuan3D-2 && cd Hunyuan3D-2
    pip install -r requirements.txt && pip install -e .
    # texture painter needs its CUDA extensions built:
    cd hy3dgen/texgen/custom_rasterizer && python setup.py install && cd ../../..
    cd hy3dgen/texgen/differentiable_renderer && python setup.py install
Weights download from Hugging Face (tencent/Hunyuan3D-2) on first run.
Check the model licence before using outputs commercially.
"""
from pathlib import Path

from PIL import Image

from .. import config


class Hunyuan3DGenerator:
    name = "hunyuan3d"

    def __init__(self, repo: str = "tencent/Hunyuan3D-2"):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        self.shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo)
        self.paint = None
        if config.HUNYUAN_TEXTURE:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline
            self.paint = Hunyuan3DPaintPipeline.from_pretrained(repo)

    def generate(self, cutout: Image.Image, out_path: Path) -> None:
        from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover
        mesh = self.shape(image=cutout)[0]
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh)
        if self.paint is not None:
            mesh = self.paint(mesh, image=cutout)
        mesh.export(out_path)
