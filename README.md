# RCIR · Single-View Inverse Rendering with Relighting Consistency

**Enhanced Single-View Image Inverse Rendering via Pre-trained Diffusion and Relighting Consistency**  
Zhaorui Liu, Lili Wan, Zhizhuo Zhang, Shenghui Wang, and Wanru Xu · October 2026 preprint  
[English](README.md) · [简体中文](README_zh.md) · [Manuscript](manuscript_v2.pdf)

RCIR estimates albedo, roughness, metalness, surface normals, and environment lighting from a single RGB image, an object mask, and a calibrated camera. It fits each view independently and uses ground-truth maps only for quality evaluation.

## Installation

Use a Linux x86-64 server with an NVIDIA GPU and a CUDA 12.4-compatible driver. Run the examples in Bash from this repository's root. Assign a physical GPU using `CUDA_VISIBLE_DEVICES`. PyTorch uses logical device 0 and Mitsuba uses its `cuda_ad_rgb` variant in the same process.

```bash
export CUDA_VISIBLE_DEVICES=0
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The manuscript reports PyTorch 1.11 and CUDA 11.3. This implementation targets PyTorch 2.5.1 and CUDA 12.4 for non-reentrant activation checkpointing of the frozen UNet, together with Mitsuba 3.6.4 and its matching Dr.Jit package. [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/) · [Mitsuba–PyTorch interoperability](https://mitsuba.readthedocs.io/en/v3.6.4/src/inverse_rendering/pytorch_mitsuba_interoperability.html)

### Pretrained models

| Component | Assets | Use |
| --- | --- | --- |
| Illumination | DPI indoor or outdoor UNet checkpoint | Place the chosen checkpoint at `weights/dpi/indoor.pt` or `weights/dpi/outdoor.pt`. The loader requires a complete state dictionary. [DPI checkpoints](https://drive.google.com/drive/folders/1c0wtEafQN7ShzdfPbJaetCKv4h7_oSXs?usp=sharing) |
| Albedo | IntrinsicAnything source, albedo project YAML, `checkpoints/last.ckpt`, and its CLIP encoder | Place the albedo checkpoint under `third_party/IntrinsicAnything/weights/albedo/checkpoints/` alongside the existing model configuration in the sibling `configs/` directory. [Albedo checkpoint](https://huggingface.co/LittleFrog/IntrinsicAnything/tree/main/albedo) |
| Normals | StableNormal source, YOSO initializer, StableNormal refinement weights, and the upstream DINOv2 prior | StableNormal uses its upstream cache by default. To use local diffusion weights pass `--weights DIR`, where DIR contains both model subdirectories. [YOSO](https://huggingface.co/Stable-X/yoso-normal-v0-3) · [StableNormal](https://huggingface.co/Stable-X/stable-normal-v0-1) |

The two initialization models use separate environments. If registered prior maps are already available, fitting requires only the main environment and the DPI illumination weights.

```bash
mkdir -p third_party
git clone https://github.com/zju3dv/IntrinsicAnything.git third_party/IntrinsicAnything
git -C third_party/IntrinsicAnything checkout 5fa5ec07f7e09101710c80bc95738fabb0cbfc80
git clone https://github.com/Stable-X/StableNormal.git third_party/StableNormal
git -C third_party/StableNormal checkout 594b934630ab3bc71f35c77d14ec7feb98480cd0

python3.10 -m venv .venv-albedo
python3.10 -m venv .venv-normal
.venv-albedo/bin/python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
.venv-albedo/bin/python -m pip install -r requirements/albedo.txt
.venv-normal/bin/python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
.venv-normal/bin/python -m pip install -r requirements/normal.txt
.venv-albedo/bin/huggingface-cli download LittleFrog/IntrinsicAnything albedo/checkpoints/last.ckpt \
  --local-dir third_party/IntrinsicAnything/weights
```

The albedo environment imports OpenCV via CarveKit and needs the server's OpenGL and GLib runtime libraries (Debian packages `libgl1` and `libglib2.0-0`). On a network-isolated server, stage the model repositories, checkpoint files, CLIP/DINOv2 caches and LPIPS backbone weights before fitting and evaluation.

## Data preparation

Use one entry per calibrated view. Relative paths in the JSON resolve from the directory containing the manifest. Replace the example paths and camera intrinsics with those for each observation. [Example manifest](examples/manifest.json)

| Field | Convention |
| --- | --- |
| `scene`, `view` | Unique pair of directory-safe identifiers. Keep view IDs consistent across methods and illumination conditions. |
| `image`, `mask` | Registered RGB and binary silhouette. PNG/JPEG RGB is sRGB. HDR, EXR, and floating-point HWC RGB NPY observations are linear. The mask uses a threshold of 128 on the alpha channel or grayscale intensity. |
| `camera` | OpenGL/Blender camera-to-world 4 × 4 matrix, with axes right, up, backward. Use `fx, fy, cx, cy, width, height` in source pixels, with (0.5, 0.5) at the top-left pixel center. A centered square-pixel camera also accepts `fov_x_degrees, width, height`. Undistort real images and update intrinsics after cropping. |
| `novel_light` | Nonnegative, linear RGB latitude–longitude panorama in EXR, HDR, or HWC float NPY, in the Mitsuba world frame (+Y at the zenith). Held fixed throughout the relighting branch. |
| `prior_albedo`, `prior_normal` | Registered PNGs or float HWC NPYs. Albedo uses sRGB in [0, 1]. Normals use camera coordinates (+X right, +Y up, +Z toward the camera), signed in NPY. RGB PNG normals encode (n + 1) / 2. |
| `gt_albedo`, `gt_normal` | Optional references for the selected quality metrics, with the same color and normal conventions as the priors. Convert world-space reference normals into the view frame before evaluation. |

**NeRF Synthetic.** Create a manifest from the Blender training split. The alpha channel in each RGBA frame supplies the object mask. The three pretrained models initialize albedo and normals and estimate lighting. RCIR fits each view independently. [NeRF dataset](https://www.matthewtancik.com/nerf)

```bash
python -m rcir.prepare_nerf --transforms data/nerf_synthetic/hotdog/transforms_train.json \
  --scene hotdog --novel-light data/lights/studio.exr --output data/hotdog.json
```

**COSy.** Supply the view list, masks, camera calibration and references used for the comparison. The manuscript describes 14 scenes with four or five 512 × 512 views per scene. The original public COSy publication describes 10 scenes with four views each. The exact manuscript split is unavailable here. The evaluator records the actual scene/view membership and weights every scene equally. [COSy dataset](https://www.robots.ox.ac.uk/~vgg/research/derender3d/) · [Public dataset description](https://www.robots.ox.ac.uk/~vgg/publications/2022/Wimbauer22/wimbauer22.pdf)

**Mip-NeRF 360.** Supply a calibrated, undistorted single-object view, its mask, and a novel light in the same manifest format. Use the saved maps and relit image for the qualitative comparison in Section 4.3. [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/)

## Experiments

The following example uses an outdoor illumination checkpoint and a prepared COSy manifest. First generate and cache both intrinsic priors for each view. For HDR or EXR observations, place an aligned sRGB preview at the same stem with a `.png` extension for these two isolated inference environments. For linear NPY observations the adapter constructs the preview directly.

```bash
manifest=data/cosy.json
prepare_priors() {
  .venv-albedo/bin/python -m rcir.prepare_prior albedo --repo third_party/IntrinsicAnything --manifest "$1" &&
  .venv-normal/bin/python -m rcir.prepare_prior normal --repo third_party/StableNormal --manifest "$1"
}
prepare_priors "$manifest"

dpi=(--task_config configs/raytracing_config_outdoor.yaml --checkpoint weights/dpi/outdoor.pt)
python sample_condition.py "${dpi[@]}" --manifest "$manifest" --save_dir runs/full --seed 0
```

Use `--scene` and `--view` to select one row. For an indoor run, select `configs/raytracing_config_indoor.yaml` and `weights/dpi/indoor.pt`. The entry point chooses the matching model YAML and the shared diffusion YAML by default. Use `--model_config` and `--diffusion_config` to select them explicitly. In a model YAML, `model_path` resolves relative to that YAML. A command-line `--checkpoint` resolves relative to the working directory. The operator decodes DDPM output to linear radiance using the selected domain's calibration. Use `--illumination-scale` and `--spp` to override the task's intensity scale and samples per pixel.

Every completed view is written to `runs/full/<scene>/<view>/`. Float NPY arrays store `albedo`, `roughness`, `metallic`, `normal`, `environment`, `reconstruction`, and, in relighting variants, `relit`. PNG previews show the albedo, normals, reconstruction, and relighting. `losses.csv` samples the loss trajectory. `run.json` records the seed, camera, input paths, DPI base revision, resolved configuration, and device information. Synchronized fit time covers initialization of the lighting noise, reverse sampling, and final renders. Model loading, prior preparation and output serialization fall outside that interval. The peak memory counter measures PyTorch allocations.

## Citation and acknowledgments

```bibtex
@unpublished{liu2026rcir,
  title  = {Enhanced Single-View Image Inverse Rendering via Pre-trained Diffusion and Relighting Consistency},
  author = {Liu, Zhaorui and Wan, Lili and Zhang, Zhizhuo and Wang, Shenghui and Xu, Wanru},
  year   = {2026},
  note   = {Preprint}
}

@article{lyu2023dpi,
  title   = {Diffusion Posterior Illumination for Ambiguity-aware Inverse Rendering},
  author  = {Lyu, Linjie and Tewari, Ayush and Habermann, Marc and Saito, Shunsuke and Zollhöfer, Michael and Leimkühler, Thomas and Theobalt, Christian},
  journal = {ACM Transactions on Graphics},
  volume  = {42},
  number  = {6},
  year    = {2023}
}
```

This project uses DPI’s illumination UNet, two intrinsic estimators, a differentiable renderer, and a perceptual metric. The upstream code and weights are subject to each project's terms of use. [DPI](https://github.com/LinjieLyu/DPI) · [IntrinsicAnything](https://github.com/zju3dv/IntrinsicAnything) · [StableNormal](https://github.com/Stable-X/StableNormal) · [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) · [LPIPS](https://github.com/richzhang/PerceptualSimilarity)
