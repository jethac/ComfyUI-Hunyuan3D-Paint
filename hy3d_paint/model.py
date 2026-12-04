"""ComfyUI model integration for Hunyuan3D 2.1 PBR paint (no core patches required)."""

import torch

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.supported_models_base

from .unet import UNet2p5DConditionModel


class Hunyuan3Dv2_1Paint(comfy.latent_formats.SD15):
    """SD-2.1 image latents with the paint model's albedo/MR views packed on a
    non-batch axis: (B, 4, n_pbr * views, H, W)."""

    latent_dimensions = 3

    def __init__(self):
        super().__init__()
        # The SD15 TAESD decoder assumes (B, C, H, W); previews of the packed
        # layout go through latent2rgb, which handles the 5D case (first view).
        self.taesd_decoder_name = None


class Hunyuan3DPaint(comfy.model_base.BaseModel):
    """Hunyuan3D 2.1 paint UNet with packed multiview PBR latents."""

    def __init__(
        self,
        model_config,
        model_type=comfy.model_base.ModelType.V_PREDICTION,
        device=None,
    ):
        super().__init__(
            model_config,
            model_type,
            device=device,
            unet_model=UNet2p5DConditionModel,
        )

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        concat_latent_image = kwargs.get("concat_latent_image")
        if concat_latent_image is not None:
            out["c_concat"] = comfy.conds.CONDNoiseShape(
                self.process_latent_in(concat_latent_image)
            )
        ref_bank = kwargs.get("ref_bank")
        if ref_bank is not None:
            out["ref_bank"] = comfy.conds.CONDConstant(ref_bank)
        dino_features = kwargs.get("dino_features")
        if dino_features is not None:
            out["dino_features"] = comfy.conds.CONDRegular(dino_features)
        position_maps = kwargs.get("position_maps")
        if position_maps is not None:
            out["position_maps"] = comfy.conds.CONDRegular(position_maps)
        ref_scale = kwargs.get("ref_scale")
        if ref_scale is not None:
            out["ref_scale"] = comfy.conds.CONDRegular(torch.FloatTensor([ref_scale]))
        return out


class Hunyuan3DPaintConfig(comfy.supported_models_base.BASE):
    """Standalone ComfyUI model config for hunyuan3d-paintpbr-v2-1."""

    unet_config = {
        "image_model": "hunyuan3d_paint",
    }

    unet_extra_config = {}

    # DDIM v-prediction, scaled-linear betas, zero terminal SNR — matching the
    # released hunyuan3d-paintpbr-v2-1/scheduler_config.json.
    sampling_settings = {
        "beta_schedule": "linear",
        "linear_start": 0.00085,
        "linear_end": 0.012,
        "zsnr": True,
    }

    # Calibrated against a measured 6-view 512 px fp16 run (input (3, 4, 12, 64, 64),
    # ~6.6 GiB activations); the packed view axis is part of input_shape so the
    # estimate scales with the view count.
    memory_usage_factor = 2.5

    latent_format = Hunyuan3Dv2_1Paint

    def model_type(self, state_dict, prefix=""):
        return comfy.model_base.ModelType.V_PREDICTION

    def get_model(self, state_dict, prefix="", device=None):
        return Hunyuan3DPaint(self, device=device)

    def clip_target(self, state_dict={}):
        return None
