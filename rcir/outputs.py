"""Store registered map arrays and calibrated-view previews."""
import numpy as np
import torch

from .data import linear_to_srgb, save_preview


def save_result(directory, outputs, mask):
    for name, value in outputs.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite final {name}")
        np.save(directory / f"{name}.npy", value.detach().cpu().numpy(), allow_pickle=False)
        if name == "normal":
            valid = value.norm(dim=-1, keepdim=True) > 0
            save_preview(directory / "normal.png", (value + 1) * 0.5 * valid)
        elif name == "albedo":
            save_preview(directory / "albedo.png", value)
        elif name in ("reconstruction", "relit"):
            save_preview(directory / f"{name}.png", linear_to_srgb(value) * mask[..., None])
