"""Posterior mean and variance processors adapted from LinjieLyu/DPI dcee657."""

import numpy as np
import torch


__MODEL_MEAN_PROCESSOR__ = {}

def register_mean_processor(name: str):
    def wrapper(cls):
        if __MODEL_MEAN_PROCESSOR__.get(name, None):
            raise NameError(f"Name {name} is already registered.")
        __MODEL_MEAN_PROCESSOR__[name] = cls
        return cls
    return wrapper

def get_mean_processor(name: str, **kwargs):
    if __MODEL_MEAN_PROCESSOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __MODEL_MEAN_PROCESSOR__[name](**kwargs)


@register_mean_processor(name="epsilon")
class EpsilonXMeanProcessor:
    """DPI epsilon processor with RCIR's single-step lighting estimate (A.5)."""

    def __init__(self, betas, dynamic_threshold, clip_denoised):
        if dynamic_threshold:
            raise ValueError("The released DPI lighting configuration disables dynamic thresholding.")
        self.clip_denoised = clip_denoised
        self.betas = betas
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        self.sqrt_recip_alphas = 1.0 / np.sqrt(alphas)
        self.one_minus_alphas_cumprod = 1.0 - alphas_cumprod
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(self.one_minus_alphas_cumprod)
        self.score_scale = betas * self.sqrt_recip_alphas

    def get_mean_and_xstart(self, x, t, model_output):
        # The Python index t selects step t+1 in the paper. Float64 schedule
        # coefficients are scalars; all image-sized arithmetic stays on CUDA.
        score = -model_output / float(self.sqrt_one_minus_alphas_cumprod[t])
        recip = float(self.sqrt_recip_alphas[t])
        pred_xstart = (x + float(self.one_minus_alphas_cumprod[t]) * score) * recip
        if self.clip_denoised:
            pred_xstart = pred_xstart.clamp(-1, 1)
        with torch.no_grad():
            mean = (x + float(self.betas[t]) * score) * recip
        return mean, pred_xstart


__MODEL_VAR_PROCESSOR__ = {}

def register_var_processor(name: str):
    def wrapper(cls):
        if __MODEL_VAR_PROCESSOR__.get(name, None):
            raise NameError(f"Name {name} is already registered.")
        __MODEL_VAR_PROCESSOR__[name] = cls
        return cls
    return wrapper

def get_var_processor(name: str, **kwargs):
    if __MODEL_VAR_PROCESSOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __MODEL_VAR_PROCESSOR__[name](**kwargs)


@register_var_processor(name='learned_range')
class LearnedRangeVarianceProcessor:
    def __init__(self, betas):
        self.log_betas = np.log(betas)

        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = np.log(
            np.append(posterior_variance[1], posterior_variance[1:])
        )


    def get_variance(self, x, t):
        min_log = float(self.posterior_log_variance_clipped[t])
        max_log = float(self.log_betas[t])
        # DPI uses the second half of the UNet output to interpolate log variance.
        frac = (x + 1.0) / 2.0
        model_log_variance = frac * max_log + (1 - frac) * min_log
        return torch.exp(model_log_variance), model_log_variance
