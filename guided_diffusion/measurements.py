"""DPI measurement operators, adapted for single-view RCIR (Algorithm 1)."""

from abc import ABC, abstractmethod
import math

import torch
from torch import nn
from torch.nn import functional as F

from rcir.data import Sample, TEXTURE_SIZE, load_priors, texture_mask
from rcir.renderer import Renderer


__OPERATOR__ = {}

def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __OPERATOR__[name] = cls
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if name.startswith("raytracing-"):
        name = "raytracing"
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class NonLinearOperator(ABC):
    @abstractmethod
    def forward(self, data, **kwargs):
        pass


class IntrinsicMaps(nn.Module):
    """Two instances hold independent original-view and relit estimates."""

    def __init__(self, basecolor, normal, mask):
        super().__init__()
        self.register_buffer("foreground", mask[..., None])
        self.basecolor = nn.Parameter(basecolor.detach().clone())
        self.roughness = nn.Parameter(torch.full_like(basecolor[..., :1], 0.1))
        self.metallic = nn.Parameter(torch.full_like(basecolor[..., :1], 0.1))
        self.normal = nn.Parameter(normal.detach().clone())

    def maps(self):
        channels = (self.basecolor, self.roughness, self.metallic, F.normalize(self.normal, dim=-1))
        return tuple(channel * self.foreground for channel in channels)

    @torch.no_grad()
    def project(self):
        self.basecolor.clamp_(0, 1)
        self.roughness.clamp_(0, 1)
        self.metallic.clamp_(0, 1)
        self.normal.copy_(F.normalize(self.normal, dim=-1))


def rank_one_residual(first, second):
    """Squared distance of two flattened RGB rows to the rank-one matrices."""
    with torch.no_grad():
        a, b = first.reshape(-1).double(), second.reshape(-1).double()
        # Principal eigenvector of the 2x2 row Gram matrix (Appendix B).
        angle = 0.5 * torch.atan2(2 * a.dot(b), a.dot(a) - b.dot(b))
        sin, cos = angle.sin().to(first.dtype), angle.cos().to(first.dtype)
    # The orthogonal projection avoids subtracting nearly equal eigenvalues.
    # Holding the best fit fixed in this derivative gives Eq. B.3.
    return (cos * second - sin * first).square().sum()


@register_operator(name="raytracing")
class RaytracingOperator(NonLinearOperator):
    """DPI's differentiable illumination measurement with learnable RCIR intrinsics."""

    def __init__(self, *, sample: Sample, mask, novel, variant, seed, spp=16, lr=0.01,
                 illumi_scale=1.0, illumi_gamma=2.4, illumi_normalize=0.5,
                 texture_res=TEXTURE_SIZE):
        if texture_res != TEXTURE_SIZE:
            raise ValueError("The RCIR intrinsic maps are 256 by 256")
        if variant not in {"full", "no-prior", "no-relighting", "l2"}:
            raise ValueError(f"Unknown RCIR variant {variant!r}")
        if not all(math.isfinite(v) and v > 0 for v in (illumi_scale, illumi_gamma, illumi_normalize, lr)):
            raise ValueError("Illumination decoding parameters and learning rate must be finite and positive")
        if variant != "no-relighting" and novel is None:
            raise ValueError(f"{sample.scene}/{sample.view}: the relighting stage requires a novel environment")

        self.device = mask.device
        self.mask = mask
        self.map_mask = texture_mask(mask)
        self.renderer = Renderer(sample.camera, mask, spp=spp)
        self.gamma = illumi_gamma
        self.scale = illumi_scale
        self.normalizer = illumi_normalize
        self.seed = seed
        self.variant = variant
        self.novel = None if novel is None else novel.detach()

        if variant == "no-prior":
            # Fix this ablation's starting maps independently of the DDPM / path-tracing seeds.
            gen = torch.Generator(device=self.device).manual_seed(0)
            hwc = (texture_res, texture_res, 3)
            basecolor = torch.rand(hwc, device=self.device, generator=gen)
            normal = torch.randn(hwc, device=self.device, generator=gen)
            normal[..., 2].abs_()
            normal = F.normalize(normal, dim=-1)
        else:
            basecolor, normal = load_priors(sample, mask, self.map_mask)

        self.primary = IntrinsicMaps(basecolor, normal, self.map_mask)
        self.optimizer = torch.optim.Adam(self.primary.parameters(), lr=lr)
        self.relit = None
        self.relit_optimizer = None
        if variant != "no-relighting":
            self.relit = IntrinsicMaps(basecolor, normal, self.map_mask)
            self.relit_optimizer = torch.optim.Adam(self.relit.parameters(), lr=lr)

    def radiance(self, data):
        """DPI's domain-specific illumination decoding, from NCHW to linear HWC."""
        if data.shape != (1, 3, TEXTURE_SIZE, TEXTURE_SIZE):
            raise ValueError("Expected a single RGB DPI illumination sample at 256 by 256")
        data = ((data + 1.0) / 2).clamp(0, 1)
        data = self.scale * torch.pow(data / self.normalizer, self.gamma)
        return data[0].permute(1, 2, 0)

    def render_seed(self, timestep):
        # Three disjoint forward seeds per step, also paired across ablations.
        return (self.seed * 3003 + 3 * (1000 - timestep)) % (2**31 - 4)

    def forward(self, data, *, seed):
        return self.renderer(*self.primary.maps(), self.radiance(data), seed=seed)

    def prepare_material(self, joint):
        self.primary.requires_grad_(joint)
        self.optimizer.zero_grad(set_to_none=True)

    def update_material(self):
        """Advance DPI's material optimizer using the joint forward pass's Eq. 8 gradients."""
        self.optimizer.step()
        self.primary.project()

    def update_relighting(self, *, weight, seed):
        # Render after the primary Adam step. Finish each differentiable render's
        # backward pass before the next call mutates the Mitsuba scene parameters.
        with torch.no_grad():
            originals = self.primary.maps()
            target = self.renderer(*originals, self.novel, seed=seed)
        self.relit_optimizer.zero_grad(set_to_none=True)
        estimates = self.relit.maps()
        prediction = self.renderer(*estimates, self.novel, seed=seed + 1)
        image_loss = torch.linalg.vector_norm((prediction - target)[self.mask])
        consistency = prediction.new_zeros(())
        for i in (0, 3):  # Albedo and normals only (Appendix B).
            a, b = originals[i][self.map_mask], estimates[i][self.map_mask]
            if self.variant == "l2":
                consistency = consistency + (a - b).square().sum()
            else:
                consistency = consistency + rank_one_residual(a, b)
        (image_loss + weight * consistency).backward()
        self.relit_optimizer.step()
        self.relit.project()
        return image_loss.detach(), consistency.detach()

    @torch.no_grad()
    def results(self, final_light):
        state = self.primary if self.relit is None else self.relit
        names = ("albedo", "roughness", "metallic", "normal")
        maps = state.maps()
        result = dict(zip(names, maps))
        result["environment"] = self.radiance(final_light)
        seed = self.render_seed(1) + 3
        result["reconstruction"] = self.renderer(*maps, result["environment"], seed=seed)
        if self.relit is not None:
            result["relit"] = self.renderer(*maps, self.novel, seed=seed + 1)
        return result
