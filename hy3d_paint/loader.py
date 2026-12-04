"""Detection + standalone loading for the Hunyuan3D 2.1 paint (hunyuan3d-paintpbr-v2-1) UNet.

Detection is pure state_dict-shape inspection; loading constructs
``Hunyuan3DPaintConfig`` and wraps the model in a standard ComfyUI
``ModelPatcher`` so ``model_management`` owns dtype selection, device placement,
and offloading without requiring any patches to ComfyUI core.
"""

import inspect

import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.utils

from .model import Hunyuan3DPaintConfig

# Fixed SD-2.1 head dim of the released paint checkpoint (config.json:
# attention_head_dim [5, 10, 20, 20] over block_out_channels [320, 640, 1280, 1280]).
_HEAD_DIM = 64


def detect_paint_config(state_dict, prefix=""):
    """Return a UNet2p5DConditionModel config dict if ``state_dict`` looks like the
    Hunyuan3D 2.1 paint UNet, else ``None``. Everything derivable is read from tensor
    shapes; only the (weight-invisible) attention head dim and group count are assumed.

    Raises ValueError (never KeyError) when the checkpoint matches the paint family
    but is missing keys the config derivation needs (truncated / renamed weights).
    """

    def ck(k):
        return f"{prefix}{k}"

    conv_in = ck("unet.conv_in.weight")
    if conv_in not in state_dict:
        return None
    if ck("unet_dual.conv_in.weight") not in state_dict:
        return None
    if ck("unet.learned_text_clip_albedo") not in state_dict:
        return None

    def need(key):
        full = ck(key)
        if full not in state_dict:
            raise ValueError(
                f"checkpoint looks like a Hunyuan3D 2.1 paint UNet but is missing "
                f"'{full}'; the file appears truncated or its keys were renamed "
                f"(expected the hunyuan3d-paintpbr-v2-1 layout)"
            )
        return state_dict[full]

    in_channels = state_dict[conv_in].shape[1]
    ref_in_channels = state_dict[ck("unet_dual.conv_in.weight")].shape[1]
    out_channels = need("unet.conv_out.weight").shape[0]

    # block_out_channels from each down block's resnet output width
    block_out_channels = []
    i = 0
    while ck(f"unet.down_blocks.{i}.resnets.0.conv2.weight") in state_dict:
        block_out_channels.append(
            state_dict[ck(f"unet.down_blocks.{i}.resnets.0.conv2.weight")].shape[0]
        )
        i += 1

    # layers_per_block = number of resnets in the first down block
    layers_per_block = 0
    while ck(f"unet.down_blocks.0.resnets.{layers_per_block}.conv2.weight") in state_dict:
        layers_per_block += 1

    # transformer_layers_per_block
    transformer_layers = 0
    while (
        ck(
            f"unet.down_blocks.0.attentions.0.transformer_blocks.{transformer_layers}.transformer.norm1.weight"
        )
        in state_dict
    ):
        transformer_layers += 1

    if not block_out_channels or layers_per_block == 0 or transformer_layers == 0:
        raise ValueError(
            "checkpoint looks like a Hunyuan3D 2.1 paint UNet but its down_blocks "
            "layout is incomplete; the file appears truncated (expected the "
            "hunyuan3d-paintpbr-v2-1 layout)"
        )

    cross_attention_dim = need(
        "unet.down_blocks.0.attentions.0.transformer_blocks.0.transformer.attn2.to_k.weight"
    ).shape[1]

    num_attention_heads = [max(1, c // _HEAD_DIM) for c in block_out_channels]

    # PBR settings from learned_text_clip_{token}
    pbr_setting = ["albedo"]
    if ck("unet.learned_text_clip_mr") in state_dict:
        pbr_setting.append("mr")
    pbr_token_channels = state_dict[ck("unet.learned_text_clip_albedo")].shape[0]

    use_dino = ck("unet.image_proj_model_dino.proj.weight") in state_dict
    dino_embeddings_dim = 1536
    if use_dino:
        dino_embeddings_dim = state_dict[
            ck("unet.image_proj_model_dino.proj.weight")
        ].shape[1]

    return {
        "in_channels": in_channels,
        "ref_in_channels": ref_in_channels,
        "out_channels": out_channels,
        "block_out_channels": tuple(block_out_channels),
        "layers_per_block": layers_per_block,
        "cross_attention_dim": cross_attention_dim,
        "num_attention_heads": tuple(num_attention_heads),
        "transformer_layers_per_block": transformer_layers,
        "norm_num_groups": 32,
        "pbr_setting": tuple(pbr_setting),
        "pbr_token_channels": pbr_token_channels,
        "dino_embeddings_dim": dino_embeddings_dim,
        "use_dino": use_dino,
    }


def _describe_checkpoint_family(state_dict):
    """Best-effort guess at what an unrecognised checkpoint actually is, so loader
    errors say 'this looks like X' instead of a bare key dump."""
    keys = list(state_dict.keys())

    def has(prefix):
        return any(k.startswith(prefix) for k in keys)

    if has("unet.conv_in") and not has("unet_dual."):
        return (
            "a single-stream 'unet.*' checkpoint without the paint model's "
            "dual-stream reference UNet ('unet_dual.*')"
        )
    if has("model.diffusion_model."):
        return (
            "a ComfyUI/LDM diffusion checkpoint ('model.diffusion_model.*') - "
            "load it with the standard checkpoint/diffusion-model loader"
        )
    if has("double_blocks.") or has("single_blocks.") or has("joint_blocks."):
        return "a DiT-style diffusion model (double/single/joint blocks)"
    if has("down_blocks.") and has("conv_in."):
        return (
            "a plain diffusers UNet (unprefixed 'down_blocks.*') without the "
            "paint model's 'unet.*'/'unet_dual.*' dual-stream layout"
        )
    if has("decoder.") and has("encoder."):
        return "a VAE (encoder/decoder) checkpoint"
    sample = ", ".join(sorted(keys)[:3]) if keys else "no keys at all"
    return f"an unrecognised checkpoint (first keys: {sample})"


def build_paint_model_config(state_dict, prefix=""):
    """Detect and construct a ``Hunyuan3DPaintConfig`` from a state dict, or return ``None``."""
    config = detect_paint_config(state_dict, prefix=prefix)
    if config is None:
        return None
    unet_config = dict(config)
    unet_config["image_model"] = "hunyuan3d_paint"
    return Hunyuan3DPaintConfig(unet_config)


def load_paint_unet(state_dict, model_options=None, metadata=None, disable_dynamic=False):
    """Load a hunyuan3d-paintpbr-v2-1 state_dict into a ComfyUI ``ModelPatcher``
    wrapping ``Hunyuan3DPaint`` (v-prediction + zero-terminal-SNR + packed
    multiview latents).

    Raises ValueError with a family diagnosis when the checkpoint is not a
    hunyuan3d-paintpbr-v2-1 paint UNet, or when it matches the family but is
    missing weights (truncated file)."""
    model_options = dict(model_options or {})
    sd = dict(state_dict)

    custom_operations = model_options.get("custom_operations", None)
    if custom_operations is None and hasattr(comfy.utils, "convert_old_quants"):
        sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    # Support checkpoints wrapped under a standard diffusion_model prefix
    diffusion_model_prefix = comfy.model_detection.unet_prefix_from_state_dict(sd)
    if diffusion_model_prefix:
        temp_sd = comfy.utils.state_dict_prefix_replace(
            sd, {diffusion_model_prefix: ""}, filter_keys=True
        )
        if len(temp_sd) > 0:
            sd = temp_sd
            if custom_operations is None and hasattr(comfy.utils, "convert_old_quants"):
                sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)

    model_config = build_paint_model_config(sd)
    if model_config is None:
        raise ValueError(
            f"this looks like {_describe_checkpoint_family(state_dict)}; expected a "
            f"Hunyuan3D 2.1 paint UNet (hunyuan3d-paintpbr-v2-1) with "
            f"'unet.*'/'unet_dual.*' keys and learned_text_clip_* embeddings"
        )

    provided_keys = set(sd.keys())
    parameters = comfy.utils.calculate_parameters(sd)
    weight_dtype = comfy.utils.weight_dtype(sd)

    load_device = model_options.get(
        "load_device", comfy.model_management.get_torch_device()
    )
    offload_device = model_options.get(
        "offload_device", comfy.model_management.unet_offload_device()
    )
    unet_weight_dtype = list(model_config.supported_inference_dtypes)
    if getattr(model_config, "quant_config", None) is not None:
        weight_dtype = None

    dtype = model_options.get("dtype", model_options.get("weight_dtype", None))
    if dtype is None:
        unet_dtype = comfy.model_management.unet_dtype(
            model_params=parameters,
            supported_dtypes=unet_weight_dtype,
            weight_dtype=weight_dtype,
        )
    else:
        unet_dtype = dtype

    if getattr(model_config, "quant_config", None) is not None:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            None, load_device, model_config.supported_inference_dtypes
        )
    else:
        manual_cast_dtype = comfy.model_management.unet_manual_cast(
            unet_dtype, load_device, model_config.supported_inference_dtypes
        )

    try:
        model_config.set_inference_dtype(
            unet_dtype, manual_cast_dtype, device=load_device
        )
    except TypeError:
        model_config.set_inference_dtype(unet_dtype, manual_cast_dtype)

    if custom_operations is not None:
        model_config.custom_operations = custom_operations

    if model_options.get("fp8_optimizations", False):
        model_config.optimizations["fp8"] = True

    model = model_config.get_model(sd, "")
    patcher_cls = (
        comfy.model_patcher.ModelPatcher
        if disable_dynamic or not hasattr(comfy.model_patcher, "CoreModelPatcher")
        else comfy.model_patcher.CoreModelPatcher
    )
    patcher_kwargs = {"load_device": load_device, "offload_device": offload_device}
    if hasattr(comfy, "storage") and hasattr(comfy.storage, "state_dict_fast_disk"):
        if "fast_disk" in inspect.signature(patcher_cls.__init__).parameters:
            patcher_kwargs["fast_disk"] = comfy.storage.state_dict_fast_disk(sd)

    patcher = patcher_cls(model, **patcher_kwargs)
    if not comfy.model_management.is_device_cpu(offload_device):
        model.to(offload_device)

    is_dynamic = patcher.is_dynamic() if hasattr(patcher, "is_dynamic") else False
    try:
        model.load_model_weights(sd, "", assign=is_dynamic)
    except TypeError:
        model.load_model_weights(sd, "")

    # Core loads strict=False and only warns; a paint checkpoint that passes
    # detection but lacks weights would silently keep random tensors, so hard-fail.
    missing = [
        k
        for k in patcher.model.diffusion_model.state_dict().keys()
        if k not in provided_keys
    ]
    if missing:
        raise ValueError(
            f"Hunyuan3D 2.1 paint checkpoint is missing {len(missing)} weights "
            f"(e.g. {missing[:3]}); the file appears truncated or from a different "
            f"model revision than hunyuan3d-paintpbr-v2-1"
        )
    return patcher
