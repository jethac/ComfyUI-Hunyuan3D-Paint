"""ComfyUI Hunyuan3D 2.1 Paint custom node pack entry point."""


async def comfy_entrypoint():
    from .hy3d_paint.nodes import Hunyuan3DPaintExtension

    return Hunyuan3DPaintExtension()
