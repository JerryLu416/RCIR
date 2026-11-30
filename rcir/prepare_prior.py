"""Cache image-aligned stage-0 priors in the selected upstream model environment."""

import argparse
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import cuda_device, linear_to_srgb, read_manifest


def seed_prior(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_image(image_path, mask_path):
    ext = image_path.suffix.lower()
    if ext == ".npy":
        linear = np.load(image_path, allow_pickle=False)
        if (not np.issubdtype(linear.dtype, np.floating) or linear.ndim != 3 or linear.shape[-1] != 3
                or not np.isfinite(linear).all() or (linear < 0).any()):
            raise ValueError(f"{image_path}: expected nonnegative finite float H×W×3 radiance")
        srgb = linear_to_srgb(torch.from_numpy(linear.astype(np.float32))).clamp(0, 1)
        rgba = Image.fromarray(srgb.mul(255).round().byte().numpy()).convert("RGBA")
    else:
        # The isolated DDPM environments do not need a Mitsuba/EXR installation.
        if ext in {".exr", ".hdr"}:
            preview = image_path.with_suffix(".png")
            if not preview.is_file():
                raise FileNotFoundError(f"{image_path}: supply a registered sRGB preview at {preview}")
            image_path = preview
        with Image.open(image_path) as image:
            rgba = image.convert("RGBA")
    with Image.open(mask_path) as mask:
        alpha = mask.getchannel("A") if "A" in mask.getbands() else mask.convert("L")
        if alpha.size != rgba.size:
            raise ValueError(f"{mask_path}: mask and image must share the same pixel grid")
        alpha = alpha.point(lambda value: 255 if value >= 128 else 0)
        if not alpha.getbbox():
            raise ValueError(f"{mask_path}: empty foreground")
        rgba.putalpha(alpha)
    return rgba


def save_prior(result, size, output):
    if result.size != size:
        raise ValueError(f"Prior returned size {result.size} for input of size {size}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".png", delete=False) as handle:
        staged = Path(handle.name)
    try:
        result.save(staged)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


def prepare_albedos(jobs, repo, weights, seed):
    """Reuse IntrinsicAnything's native mask crop, DDIM sampler and paste-back."""
    if not (repo / "inference.py").is_file():
        raise FileNotFoundError(f"Missing IntrinsicAnything inference.py under {repo}")
    if not (weights / "checkpoints" / "last.ckpt").is_file():
        raise FileNotFoundError(f"Expected {weights}/checkpoints/last.ckpt")
    if not list((weights / "configs").glob("*project.yaml")):
        raise FileNotFoundError(f"Expected an albedo project YAML under {weights}/configs")
    sys.path[:0] = [str(repo), str(repo / "models")]
    from inference import InferenceModel

    # The upstream loader takes directories, crops to alpha and restores the grid.
    # Keep one slot in its file list, replacing the staged observation for each view.
    with tempfile.TemporaryDirectory(prefix="rcir-albedo-") as directory:
        folder = Path(directory)
        inputs, outputs = folder / "input", folder / "output"
        inputs.mkdir()
        model = None
        for image, mask, output in jobs:
            rgba = masked_image(image, mask)
            rgba.save(inputs / "observation.png")
            if model is None:
                model = InferenceModel(
                    input_dir=str(inputs), mask_dir=None, output_dir=str(outputs),
                    guidance_dir=None, split_overlap=0, padding=10, split_hw=[1, 1],
                    inference_padding=0, ckpt_path=str(weights), use_ddim=True, gpu_id=0,
                )
            result_path = outputs / "observation.png"
            result_path.unlink(missing_ok=True)
            seed_prior(seed)
            with torch.no_grad():
                model.generation(dps_scale=0, uc_score=1, ddim_steps=100, batch_size=1, n_samples=1)
            with Image.open(result_path) as result:
                save_prior(result.convert("RGB"), rgba.size, output)


def prepare_normals(jobs, repo, weights, seed, device):
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"Missing StableNormal hubconf.py under {repo}")
    predictor = torch.hub.load(
        str(repo), "StableNormal", source="local", device=str(device),
        local_cache_dir=str(weights) if weights is not None else None,
        yoso_version="yoso-normal-v0-3", diffusion_version="stable-normal-v0-1",
    )
    for image, mask, output in jobs:
        rgba = masked_image(image, mask)
        seed_prior(seed)
        with torch.no_grad():
            encoded = predictor(rgba, data_type="object", match_input_resolution=True)
        # Convert the original release's image-left red direction to camera-right.
        rgb = np.array(encoded.convert("RGB"))
        rgb[..., 0] = 255 - rgb[..., 0]
        save_prior(Image.fromarray(rgb), rgba.size, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("albedo", "normal"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="Prepare the corresponding prior for every row")
    source.add_argument("--image", type=Path, help="Registered single-view input")
    parser.add_argument("--mask", type=Path, help="Grayscale mask or an image with alpha")
    parser.add_argument("--repo", type=Path, required=True, help="Checkout for the selected model")
    parser.add_argument("--weights", type=Path, help="Albedo model directory or StableNormal cache root")
    parser.add_argument("--output", type=Path, help="Image-aligned output PNG for --image")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.manifest:
        if args.mask is not None or args.output is not None:
            parser.error("--manifest reads masks and output paths from its rows")
        samples = read_manifest(args.manifest)
        jobs = [(s.image, s.mask, getattr(s, f"prior_{args.kind}")) for s in samples]
        protected = {p for s in samples for p in (s.gt_normal, s.gt_albedo, s.novel_light) if p}
        other = "prior_albedo" if args.kind == "normal" else "prior_normal"
        protected.update(getattr(s, other) for s in samples)
    else:
        if not args.mask or not args.output:
            parser.error("--image requires --mask and --output")
        jobs = [(args.image.resolve(), args.mask.resolve(), args.output.resolve())]
        protected = set()
    for image, mask, _ in jobs:
        protected.update((image, mask))
        if image.suffix.lower() in {".hdr", ".exr"}:
            protected.add(image.with_suffix(".png"))
    outputs = [output for _, _, output in jobs]
    if any(p is None or p.suffix.lower() != ".png" for p in outputs):
        parser.error(f"Provide a lossless .png prior_{args.kind} destination for each observation")
    if protected.intersection(outputs) or len(set(outputs)) != len(outputs):
        parser.error("Each prior output must have its own path, distinct from inputs and references")

    device = cuda_device()
    repo = args.repo.resolve()
    weights = args.weights.resolve() if args.weights else None
    if args.kind == "albedo":
        prepare_albedos(jobs, repo, weights or repo / "weights/albedo", args.seed)
    else:
        prepare_normals(jobs, repo, weights, args.seed, device)


if __name__ == "__main__":
    main()
