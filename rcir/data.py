"""Manifest, radiometric conventions, and image-aligned intrinsic maps."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


TEXTURE_SIZE = 256


def tensor_digest(value: torch.Tensor) -> str:
    data = value.detach().contiguous().cpu().numpy()
    digest = hashlib.sha256(str((data.shape, data.dtype.str)).encode())
    digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


@dataclass(frozen=True)
class Sample:
    scene: str
    view: str
    image: Path
    mask: Path
    camera: dict
    novel_light: Path | None
    prior_albedo: Path | None
    prior_normal: Path | None
    gt_albedo: Path | None
    gt_normal: Path | None


def read_manifest(path: Path) -> list[Sample]:
    path = Path(path).resolve()
    rows = json.loads(path.read_text())["samples"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty samples list")
    samples, seen = [], set()
    for row in rows:
        scene, view = row["scene"], row["view"]
        for name in (scene, view):
            if not isinstance(name, str) or name in {"", ".", ".."} or Path(name).name != name:
                raise ValueError(f"{path}: scene and view must be single path components")
        if (scene, view) in seen:
            raise ValueError(f"{path}: duplicate sample {scene}/{view}")
        seen.add((scene, view))
        paths = {}
        for key in ("image", "mask", "novel_light", "prior_albedo", "prior_normal", "gt_albedo", "gt_normal"):
            value = row.get(key)
            paths[key] = (path.parent / value).resolve() if value else None
        if paths["image"] is None or paths["mask"] is None:
            raise ValueError(f"{scene}/{view}: image and mask are required")
        samples.append(Sample(scene=scene, view=view, camera=row["camera"], **paths))
    return samples


def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires an NVIDIA GPU and a CUDA PyTorch build.")
    torch.cuda.set_device(0)
    return torch.device("cuda:0")


def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.clamp_min(0)
    return torch.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb.pow(1 / 2.4) - 0.055)


def _float_rgb(path: Path, device: torch.device) -> torch.Tensor:
    if path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False)
        if not np.issubdtype(values.dtype, np.floating):
            raise ValueError(f"{path}: expected floating-point RGB data in .npy")
    elif path.suffix.lower() in {".hdr", ".exr"}:
        import mitsuba as mi

        mi.set_variant("cuda_ad_rgb")
        bitmap = mi.Bitmap(str(path)).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False)
        values = np.array(bitmap)
    else:
        with Image.open(path) as image:
            values = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    if values.ndim != 3 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected a finite H×W×3 RGB array")
    return torch.from_numpy(np.array(values, dtype=np.float32, order="C", copy=True)).to(device)


def load_mask(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        # An RGBA input may serve as both observation and silhouette.
        mask = image.getchannel("A") if "A" in image.getbands() else image.convert("L")
        values = np.asarray(mask) >= 128
    if not values.any():
        raise ValueError(f"{path}: foreground is empty")
    return torch.from_numpy(values).to(device)


def load_observation(sample: Sample, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    image = _float_rgb(sample.image, device)
    if sample.image.suffix.lower() not in {".npy", ".hdr", ".exr"}:
        image = srgb_to_linear(image)
    if (image < 0).any():
        raise ValueError(f"{sample.image}: expected nonnegative radiance")
    mask = load_mask(sample.mask, device)
    if image.shape[:2] != mask.shape:
        raise ValueError(f"{sample.scene}/{sample.view}: RGB and silhouette must be registered")
    return image, mask


def load_environment(path: Path, device: torch.device) -> torch.Tensor:
    if path.suffix.lower() not in {".exr", ".hdr", ".npy"}:
        raise ValueError(f"{path}: supply a linear radiance panorama (.exr, .hdr or .npy)")
    env = _float_rgb(path, device)
    if min(env.shape[:2]) < 3 or (env < 0).any() or not (env > 0).any():
        raise ValueError(f"{path}: expected a nonblack, nonnegative environment at least 3×3")
    return env


def resize_hwc(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    batch = image.permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(batch, size=(height, width), mode="bilinear", align_corners=False,
                            antialias=True)
    return resized[0].permute(1, 2, 0).contiguous()


def texture_mask(mask: torch.Tensor) -> torch.Tensor:
    scaled = F.interpolate(mask[None, None].float(), size=(TEXTURE_SIZE, TEXTURE_SIZE),
                           mode="nearest-exact")
    result = scaled[0, 0].bool()
    if not result.any():
        raise ValueError("No foreground at the 256×256 texture resolution")
    return result


def load_priors(sample: Sample, film_mask: torch.Tensor, map_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if sample.prior_albedo is None or sample.prior_normal is None:
        raise ValueError(f"{sample.scene}/{sample.view}: supply both stage-0 prior files")
    albedo = _float_rgb(sample.prior_albedo, film_mask.device)
    normal = _float_rgb(sample.prior_normal, film_mask.device)
    if sample.prior_normal.suffix.lower() != ".npy":
        normal = 2 * normal - 1
    if (albedo < 0).any() or (albedo > 1).any() or (normal.abs() > 1.0001).any():
        raise ValueError("Prior values must be sRGB [0,1] and signed camera normals [-1,1]")
    def resample(values):
        native = F.interpolate(film_mask[None, None].float(), size=values.shape[:2],
                               mode="nearest-exact")[0].permute(1, 2, 0)
        weight = resize_hwc(native, TEXTURE_SIZE, TEXTURE_SIZE)
        return resize_hwc(values * native, TEXTURE_SIZE, TEXTURE_SIZE) / weight.clamp_min(1e-8)

    albedo, normal = resample(albedo), resample(normal)
    if (normal[map_mask].norm(dim=-1) < 1e-6).any():
        raise ValueError(f"{sample.prior_normal}: zero-length foreground normal")
    return albedo, F.normalize(normal, dim=-1)


def save_preview(path: Path, rgb: torch.Tensor) -> None:
    pixels = rgb.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(pixels).save(path)
