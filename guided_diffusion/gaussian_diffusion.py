"""DDPM inference path adapted from LinjieLyu/DPI dcee657 for RCIR Algorithm 1."""

import numpy as np
import torch

from .posterior_mean_variance import get_mean_processor, get_var_processor


__SAMPLER__ = {}

def register_sampler(name: str):
    def wrapper(cls):
        if __SAMPLER__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __SAMPLER__[name] = cls
        return cls
    return wrapper


def get_sampler(name: str):
    if __SAMPLER__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __SAMPLER__[name]


def create_sampler(sampler, steps, noise_schedule, model_mean_type, model_var_type,
                   dynamic_threshold, clip_denoised, rescale_timesteps, timestep_respacing=""):
    """Build the native DDPM specified by DPI's illumination diffusion YAML."""
    if steps != 1000 or timestep_respacing not in ("", steps, str(steps), [steps], None):
        raise ValueError("Algorithm 1 uses all 1,000 native DPI timesteps.")
    if noise_schedule != "linear":
        raise ValueError("The released illumination checkpoints use the linear beta schedule.")
    sampler = get_sampler(name=sampler)
    betas = get_named_beta_schedule(noise_schedule, steps)
    return sampler(betas=betas, model_mean_type=model_mean_type, model_var_type=model_var_type,
                   dynamic_threshold=dynamic_threshold, clip_denoised=clip_denoised,
                   rescale_timesteps=rescale_timesteps)


class GaussianDiffusion:
    """DPI sampling loop and measurement callback, specialized to one calibrated view."""

    def __init__(self, betas, model_mean_type, model_var_type, dynamic_threshold,
                 clip_denoised, rescale_timesteps):
        # As in DPI, compute the cumulative schedule in float64.
        betas = np.asarray(betas, dtype=np.float64)
        if betas.ndim != 1 or not ((0 < betas) & (betas < 1)).all():
            raise ValueError("betas must be a one-dimensional array with entries in (0, 1)")
        self.num_timesteps = len(betas)
        self.rescale_timesteps = rescale_timesteps
        self.mean_processor = get_mean_processor(model_mean_type, betas=betas,
                                                 dynamic_threshold=dynamic_threshold,
                                                 clip_denoised=clip_denoised)
        self.var_processor = get_var_processor(model_var_type, betas=betas)

    def p_sample_loop(self, model, x_start, measurement, measurement_cond_fn, generator):
        if x_start.shape != (1, 3, 256, 256) or x_start.dtype != torch.float32:
            raise ValueError("DPI requires one FP32 256×256 RGB illumination sample.")
        if not x_start.is_cuda or measurement.device != x_start.device or generator.device != x_start.device:
            raise ValueError("Lighting, observation and sampling generator must share a CUDA device.")
        img = x_start
        with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
            for idx in range(self.num_timesteps - 1, -1, -1):
                # One fresh leaf per step: the measurement gradient flows through
                # the denoiser and renderer without retaining earlier timesteps.
                img = img.detach().requires_grad_()
                time = torch.full((img.shape[0],), idx, device=img.device, dtype=torch.long)
                out = self.p_sample(model=model, x=img, t=time, idx=idx, generator=generator)
                img = measurement_cond_fn(
                    x_prev=img, x_t=out["sample"], x_0_hat=out["pred_xstart"],
                    measurement=measurement, timestep=idx + 1,
                    score_scale=float(self.mean_processor.score_scale[idx]),
                ).detach()
        return img

    def p_sample(self, model, x, t, idx, generator):
        raise NotImplementedError

    def p_mean_variance(self, model, x, t, idx):
        model_output = model(x, self._scale_timesteps(t))
        if model_output.shape != (x.shape[0], 2 * x.shape[1], *x.shape[2:]):
            raise ValueError("Expected DPI's six-channel epsilon and learned-variance prediction.")
        model_output, model_var_values = torch.split(model_output, x.shape[1], dim=1)
        model_mean, pred_xstart = self.mean_processor.get_mean_and_xstart(x, idx, model_output)
        with torch.no_grad():
            model_variance, model_log_variance = self.var_processor.get_variance(model_var_values, idx)
        return {"mean": model_mean, "variance": model_variance,
                "log_variance": model_log_variance, "pred_xstart": pred_xstart}

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t


@register_sampler(name="ddpm")
class DDPM(GaussianDiffusion):
    def p_sample(self, model, x, t, idx, generator):
        out = self.p_mean_variance(model, x, t, idx)
        with torch.no_grad():
            sample = out["mean"]
            if idx != 0:
                noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
                sample = sample + torch.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    raise ValueError(f"Unknown DPI beta schedule {schedule_name!r}")
