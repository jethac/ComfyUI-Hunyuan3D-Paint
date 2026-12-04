"""Standalone Hunyuan3D 2.1 multi-view PBR paint package for ComfyUI."""

from .attention import (
    MaterialAttention,
    apply_rotary,
    cross_view_attention,
    rotary_tables,
    voxelize_position_maps,
)
from .loader import detect_paint_config, load_paint_unet
from .model import Hunyuan3DPaint, Hunyuan3DPaintConfig, Hunyuan3Dv2_1Paint
from .unet import PaintReferenceBank, UNet2p5DConditionModel

__all__ = [
    "Hunyuan3DPaint",
    "Hunyuan3DPaintConfig",
    "Hunyuan3Dv2_1Paint",
    "MaterialAttention",
    "PaintReferenceBank",
    "UNet2p5DConditionModel",
    "apply_rotary",
    "cross_view_attention",
    "detect_paint_config",
    "load_paint_unet",
    "rotary_tables",
    "voxelize_position_maps",
]
