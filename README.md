# ComfyUI-Hunyuan3D-Paint

Standalone, pure-PyTorch ComfyUI V3 custom nodes for **Hunyuan3D 2.1 multi-view PBR mesh painting** (`mesh -> 6-view albedo + metallic/roughness diffusion -> UV bake -> textured GLB`).

Originally developed for [`Comfy-Org/ComfyUI#15020`](https://github.com/Comfy-Org/ComfyUI/pull/15020) and extracted into a self-contained custom node pack so it works on stock ComfyUI with **zero core patches** and **zero extra Python/C++ dependencies** (no `diffusers`, no `custom_rasterizer`, no `nvdiffrast`, no `xatlas`).

> **Note on newer upstream alternatives:** Upstream ComfyUI now ships native 2K multi-view mesh texturing via **UltraTex** (`Comfy-Org/ComfyUI#17636`, FLUX.2 Klein 9B LoRA). This extension remains useful if you specifically want the **Hunyuan3D 2.1 PBR paint** model — notably for lower-VRAM GPUs (<5–9 GB VRAM peak depending on resolution).

---

## Features

- **Pure PyTorch, zero extra dependencies:** Uses ComfyUI's standard `ModelPatcher`, `KSampler` / `SamplerCustomAdvanced`, `VAEDecode`, and `SaveGLB` nodes.
- **Native PBR output:** Generates both `baseColorTexture` (albedo) and glTF-packed `metallicRoughnessTexture` (`G=roughness`, `B=metallic`), attached directly to ComfyUI's native `MESH` type.
- **Preserves existing UVs:** If the input `MESH` already has per-vertex UVs (artist-authored or from an unwrap node), `Hunyuan3DBakeMultiView` bakes directly onto those UVs; UV-less meshes automatically fall back to a non-overlapping per-triangle UV atlas with gutter dilation + push-pull hole filling.
- **Low VRAM footprint:** Validated end-to-end on an RTX 5060 Ti 16 GB at <5 GB peak VRAM (6 views @ 256 px / 15 steps / 512 px textures, ~52s) and ~8.6 GB peak VRAM (6 views @ 512 px / 20 steps, ~72s).
- **Clean-room specification-only implementation** backed by a deterministic chirality-cube convention suite and tiny-golden forward-parity tests.

---

## Installation

Clone into your ComfyUI `custom_nodes` directory and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/jethac/ComfyUI-Hunyuan3D-Paint.git
```

No `pip install` step is needed — the pack uses only stock ComfyUI dependencies (`torch`, `numpy`, `pillow`, `safetensors`).

---

## Weights

Place the Hunyuan3D 2.1 PBR paint weights from [`tencent/Hunyuan3D-2.1`](https://huggingface.co/tencent/Hunyuan3D-2.1) (converted to `.safetensors` or `.bin`/`.pt` readable by `comfy.utils.load_torch_file`) into your ComfyUI model folders:

| Component | Source in `tencent/Hunyuan3D-2.1` | ComfyUI folder |
|---|---|---|
| Paint UNet | `hunyuan3d-paintpbr-v2-1/unet/diffusion_pytorch_model.bin` | `models/diffusion_models/` (e.g. `hunyuan3d-paintpbr-v2-1.safetensors`) |
| Paint VAE (SD 2.1) | `hunyuan3d-paintpbr-v2-1/vae/diffusion_pytorch_model.bin` | `models/vae/` (e.g. `hunyuan3d_paintpbr_v2_1_vae.safetensors`) |

> **Model weight license:** This repository contains no model weights. The `hunyuan3d-paintpbr-v2-1` weights remain subject to Tencent's Hunyuan3D 2.1 community license (note its geographic restrictions).

---

## Nodes

| Node | Category | Purpose |
|---|---|---|
| **`Hunyuan3DPaintModelLoader`** | `loaders/hunyuan 3d` | Loads `hunyuan3d-paintpbr-v2-1` into a standard ComfyUI `MODEL` (`ModelPatcher`, v-prediction + zero-terminal-SNR schedule), with clear diagnostics for wrong-family or truncated checkpoints. |
| **`Hunyuan3DPaintConditioning`** | `conditioning/3d_models` | Renders object-space normal & position maps, runs the dual-stream reference bank pass, attaches per-view CFG scaling, and outputs `model`, `positive`, `negative`, packed 5D `latent`, `cameras`, `normal_maps`, and `position_maps`. |
| **`Hunyuan3DPaintScheduler`** | `sampling/custom_sampling/schedulers` | Emits exact DDIM trailing-spacing sigmas for `SamplerCustomAdvanced` + `euler` sampler. (`KSampler` with `sgm_uniform` is a close approximation.) |
| **`Hunyuan3DPaintSplitLatent`** | `latent/3d` | Unpacks the sampled 5D latent `(B, 4, n_pbr*V, h, w)` into `albedo` and `mr` latent batches for standard `VAEDecode`. |
| **`Hunyuan3DBakeMultiView`** | `model/hunyuan 3d` | Back-projects decoded multiview `albedo` + `mr` images onto the mesh's UVs with cosine-exponent view weighting and two-stage hole fill, outputting a textured `MESH` ready for `SaveGLB`. |

See [`examples/hunyuan3d_21_paint_api.json`](examples/hunyuan3d_21_paint_api.json) for a full image → Hunyuan3D 2.1 shape → paint → `SaveGLB` API workflow.

---

## Coordinate Conventions & Testing

Coordinate, camera, rasterizer, and UV conventions are documented in [`CONVENTIONS.md`](CONVENTIONS.md) and enforced by the chirality-cube mutation armor in [`tests/test_paint_conventions.py`](tests/test_paint_conventions.py).

To run the full unit test suite locally against a ComfyUI checkout:

```bash
COMFYUI_ROOT=/path/to/ComfyUI pytest -v
ruff check .
```

## License

Code in this repository is licensed under the [MIT License](LICENSE). Model weights are separately licensed by their respective authors.
