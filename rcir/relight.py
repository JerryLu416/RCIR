"""Generate registered input observations for the illumination-invariance experiment."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .data import (cuda_device, linear_to_srgb, load_environment, load_mask, read_manifest,
                   save_preview)
from .renderer import Renderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--light", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spp", type=int, default=16)
    args = parser.parse_args()
    if args.spp < 1 or not 0 <= args.seed < 2**31:
        parser.error("spp must be positive and seed must be in [0, 2^31)")
    samples = read_manifest(args.manifest)
    device = cuda_device()
    environment = load_environment(args.light, device)
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(f"Output already exists: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".relight-", dir=root.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        render_dataset(samples, args, environment, device, stage)
        stage.rename(root)


@torch.no_grad()
def render_dataset(samples, args, environment, device, root):
    rows = []
    for sample in samples:
        mask = load_mask(sample.mask, device)
        renderer = Renderer(sample.camera, mask, spp=args.spp)
        prediction_dir = args.predictions / sample.scene / sample.view
        maps = [torch.from_numpy(np.load(prediction_dir / f"{key}.npy", allow_pickle=False)).to(device)
                for key in ("albedo", "roughness", "metallic", "normal")]
        radiance = renderer(*maps, environment, seed=args.seed)
        if not torch.isfinite(radiance).all():
            raise FloatingPointError(f"Invalid relit observation for {sample.scene}/{sample.view}")
        view = Path(sample.scene) / sample.view
        folder = root / view
        folder.mkdir(parents=True)
        np.save(folder / "observation.npy", radiance.cpu().numpy(), allow_pickle=False)
        save_preview(folder / "observation.png", linear_to_srgb(radiance))
        rows.append({
            "scene": sample.scene, "view": sample.view, "mask": str(sample.mask),
            "camera": sample.camera, "image": str(view / "observation.npy"),
            "prior_albedo": str(view / "albedo.png"), "prior_normal": str(view / "normal.png"),
            "novel_light": str(sample.novel_light) if sample.novel_light else None,
        })
    payload = {"samples": rows, "observation_light": str(args.light.resolve()),
               "parent_predictions": str(args.predictions.resolve()), "render_seed": args.seed,
               "render_spp": args.spp}
    (root / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
