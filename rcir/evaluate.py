"""Evaluate registered COSy views, predicted baselines, and repeated decompositions."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .data import TEXTURE_SIZE, cuda_device, load_mask, read_manifest, tensor_digest, texture_mask


MAP_SIZE = (TEXTURE_SIZE, TEXTURE_SIZE)
MAPS = ("albedo", "normal")


def prediction_path(root, sample, kind):
    folder = root / sample.scene / sample.view
    for extension in (".npy", ".png"):
        path = folder / (kind + extension)
        if path.is_file():
            return path
    raise FileNotFoundError(f"{folder}: missing {kind}.npy or {kind}.png")


def read_map(path, kind, mask, foreground):
    """Resize a registered map using only foreground colors, then normalize normals."""
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"{path}: NPY maps must be floating point")
    else:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        if kind == "normal":
            array = 2 * array - 1

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"{path}: expected H x W x 3")
    data = torch.tensor(array, dtype=torch.float32, device=mask.device)
    data = data.permute(2, 0, 1).unsqueeze(0)
    native_mask = F.interpolate(mask, size=data.shape[-2:], mode="nearest-exact")
    selected = data[0, :, native_mask[0, 0].bool()]
    lower = 0 if kind == "albedo" else -1
    if (selected.numel() == 0 or not torch.isfinite(selected).all()
            or selected.min() < lower - 1e-5 or selected.max() > 1.00001):
        raise ValueError(f"{path}: expected finite foreground {kind} values in [{lower}, 1]")
    data = torch.where(native_mask.bool(), data, 0.0)
    if data.shape[-2:] != MAP_SIZE:
        resize = dict(size=MAP_SIZE, mode="bilinear", align_corners=False, antialias=True)
        weight = F.interpolate(native_mask, **resize)
        if (weight[foreground] <= 0).any():
            raise ValueError(f"{path}: foreground cannot be aligned to the evaluation mask")
        data = F.interpolate(data, **resize) / weight.clamp_min(1e-8)
    if kind == "normal":
        length = torch.linalg.vector_norm(data, dim=1, keepdim=True)
        if (length[foreground] < 1e-6).any():
            raise ValueError(f"{path}: zero-length foreground normal")
        data = data / length.clamp_min(1e-6)
    return data


def masked_ssim(x, y, mask):
    """Gaussian-window RGB SSIM with local statistics over the object region."""
    axis = torch.arange(-5, 6, dtype=x.dtype, device=x.device)
    gaussian = torch.exp(-0.5 * (axis / 1.5).square())
    gaussian /= gaussian.sum()
    kernel = torch.outer(gaussian, gaussian)[None, None]

    def blur(value):
        return F.conv2d(value.reshape(-1, 1, *x.shape[-2:]), kernel, padding=5).reshape_as(value)

    weight = blur(mask.float()).clamp_min(1e-8)
    fields = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
    mx, my, xx, yy, xy = (blur(fields * mask) / weight).chunk(5, dim=1)
    vx = (xx - mx.square()).clamp_min(0)
    vy = (yy - my.square()).clamp_min(0)
    covariance = xy - mx * my
    score = ((2 * mx * my + 0.01 ** 2) * (2 * covariance + 0.03 ** 2)
             / ((mx.square() + my.square() + 0.01 ** 2) * (vx + vy + 0.03 ** 2)))
    return score.masked_select(mask).mean().item()


def quality_scores(kind, estimate, target, mask, perceptual):
    if kind == "normal":
        squared_distance = (estimate - target).square().sum(dim=1, keepdim=True)
        cosine = (estimate * target).sum(dim=1, keepdim=True)
        sine = torch.linalg.vector_norm(torch.linalg.cross(estimate, target, dim=1),
                                        dim=1, keepdim=True)
        return {
            "normal_mse": squared_distance[mask].mean().item(),
            "normal_mae_deg": torch.rad2deg(torch.atan2(sine[mask], cosine[mask])).mean().item(),
        }
    mse = (estimate - target).square().masked_select(mask).mean().item()
    # Both LPIPS inputs have the same mid-gray background after mapping to [-1, 1].
    distance = perceptual((2 * estimate - 1) * mask, (2 * target - 1) * mask)
    return {
        "albedo_psnr_db": -10 * math.log10(mse) if mse > 0 else math.inf,
        "albedo_ssim": masked_ssim(estimate, target, mask),
        "albedo_lpips": distance[mask].mean().item(),
    }


def summarize(rows):
    rows = list(rows)
    mean, std = {}, {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        mean[key] = statistics.mean(values)
        std[key] = statistics.pstdev(values) if all(map(math.isfinite, values)) else None
    return {"mean": mean, "std": std, "count": len(rows)}


def json_numbers(value):
    if isinstance(value, dict):
        return {k: json_numbers(v) for k, v in value.items()}
    if isinstance(value, float) and value == math.inf:
        return "+inf"
    return value


def validate_trials(mode, roots, sample, mask):
    """Use native run metadata when available. External baselines can supply maps alone."""
    paths = [root / sample.scene / sample.view / "run.json" for root in roots]
    if not any(path.is_file() for path in paths):
        return False
    if not all(path.is_file() for path in paths):
        raise ValueError(f"{sample.scene}/{sample.view}: incomplete trial metadata")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    mask_digest = tensor_digest(mask)
    for path, record in zip(paths, records):
        if (record["scene"], record["view"]) != (sample.scene, sample.view):
            raise ValueError(f"{path}: trial metadata and manifest identify different views")
        if record["camera"] != sample.camera or record["mask_sha256"] != mask_digest:
            raise ValueError(f"{path}: trial camera or mask differs from the evaluation manifest")
    same = ["camera", "mask_sha256", "variant", "lambda_fixed", "novel_light", "domain", "checkpoint",
            "spp", "steps", "lr", "illumination_scale"]
    # A study must use one sampling implementation. Previous results recorded
    # an external checkout path; native runs record the base commit and configs.
    native = ["dpi_revision" in record for record in records]
    if any(native) and not all(native):
        raise ValueError(f"{sample.scene}/{sample.view}: mixed sampling implementations")
    same.extend(["dpi_revision", "settings"] if all(native) else ["dpi_repo"])
    if mode == "sample":
        same.extend(["image_sha256", "prior_albedo", "prior_normal"])
        distinct = "seed"
    else:
        same.append("seed")
        distinct = "image_sha256"
    for key in same:
        if any(record[key] != records[0][key] for record in records[1:]):
            raise ValueError(f"{sample.scene}/{sample.view}: inconsistent {key} across {mode} trials")
    if len({record[distinct] for record in records}) != len(records):
        raise ValueError(f"{sample.scene}/{sample.view}: expected a distinct {distinct} per trial")
    return True


@torch.no_grad()
def evaluate(mode, manifest, roots, maps, device):
    if mode == "quality" and len(roots) != 1:
        raise ValueError("Quality evaluation needs one prediction root")
    if mode == "sample" and len(roots) != 5:
        raise ValueError("Run-to-run variance needs five independent prediction roots")
    if mode == "invariance" and len(roots) < 2:
        raise ValueError("Relighting variance needs at least two different input illuminations")
    if len({root.resolve() for root in roots}) != len(roots):
        raise ValueError("Duplicate prediction roots would bias the variance")

    samples = read_manifest(manifest)
    if not samples:
        raise ValueError(f"{manifest}: no views to evaluate")
    perceptual = None
    if mode == "quality" and "albedo" in maps:
        import lpips

        perceptual = lpips.LPIPS(net="alex", spatial=True, version="0.1").to(device).eval()

    per_view = {}
    verified_trials = 0
    for sample in samples:
        original_mask = load_mask(sample.mask, device)
        if mode != "quality":
            verified_trials += validate_trials(mode, roots, sample, original_mask)
        foreground = texture_mask(original_mask)[None, None]
        mask = original_mask[None, None].float()
        scores = {}
        for kind in maps:
            estimates = [
                read_map(prediction_path(root, sample, kind), kind, mask, foreground)
                for root in roots
            ]
            if mode == "quality":
                path = getattr(sample, "gt_" + kind)
                if path is None:
                    raise ValueError(f"{sample.scene}/{sample.view}: missing gt_{kind}")
                target = read_map(path, kind, mask, foreground)
                scores.update(quality_scores(kind, estimates[0], target, foreground, perceptual))
            else:
                variance = torch.stack(estimates).var(dim=0, unbiased=False)
                subscript = "sample" if mode == "sample" else "invar"
                scores[f"{kind}_sigma2_{subscript}"] = variance.masked_select(foreground).mean().item()
        per_view.setdefault(sample.scene, {})[sample.view] = scores

    scenes = {scene: summarize(views.values()) for scene, views in per_view.items()}
    return json_numbers({
        "mode": mode,
        "manifest": str(manifest.resolve()),
        "predictions": [str(root.resolve()) for root in roots],
        "resolution": list(MAP_SIZE),
        "views_with_checked_trial_metadata": verified_trials if mode != "quality" else None,
        "overall": summarize(scene["mean"] for scene in scenes.values()),
        "scenes": scenes,
        "views": per_view,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quality", "sample", "invariance"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--maps", nargs="+", choices=MAPS, default=list(MAPS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.mode, args.manifest, args.predictions, args.maps, cuda_device())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
