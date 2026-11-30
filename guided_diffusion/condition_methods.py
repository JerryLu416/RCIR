"""DPI posterior conditioning specialized to the RCIR ray-tracing likelihood."""
from abc import ABC, abstractmethod
import math

import torch

__CONDITIONING_METHOD__ = {}

def register_conditioning_method(name: str):
    def wrapper(cls):
        if __CONDITIONING_METHOD__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __CONDITIONING_METHOD__[name] = cls
        return cls
    return wrapper

def get_conditioning_method(name: str, operator, **kwargs):
    if __CONDITIONING_METHOD__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __CONDITIONING_METHOD__[name](operator=operator, **kwargs)


class ConditioningMethod(ABC):
    def __init__(self, operator):
        self.operator = operator

    def grad_and_value(self, x_prev, x_0_hat, measurement, *, seed):
        prediction = self.operator.forward(x_0_hat, seed=seed)
        difference = (measurement - prediction)[self.operator.mask]
        norm = torch.linalg.vector_norm(difference)
        # Share a single render / backward between the illumination gradient and
        # Eq. 8 material gradients. x_prev is the fresh sampling leaf for this t.
        norm.backward()
        return x_prev.grad.detach(), norm.detach()

    @abstractmethod
    def conditioning(self, *, x_prev, x_t, x_0_hat, measurement, timestep, score_scale):
        pass


@register_conditioning_method(name="rt-ps+")
class RayTracingPosteriorSamplingPlus(ConditioningMethod):
    """Single-view version of DPI's ray-tracing posterior conditioning."""

    def __init__(self, operator, lambda_fixed=None, log=None):
        super().__init__(operator)
        if lambda_fixed is not None and not (math.isfinite(lambda_fixed) and lambda_fixed >= 0):
            raise ValueError("The fixed consistency weight must be finite and nonnegative")
        self.lambda_fixed = lambda_fixed
        self.log = log

    def conditioning(self, *, x_prev, x_t, x_0_hat, measurement, timestep, score_scale):
        joint = timestep < 800
        self.operator.prepare_material(joint)
        seed = self.operator.render_seed(timestep)
        norm_grad, norm = self.grad_and_value(x_prev, x_0_hat, measurement, seed=seed)

        # A.4 differentiates ||y-F||². The maps above receive the gradient of
        # ||y-F|| (Eq. 8). score_scale is beta_t / sqrt(alpha_t) from A.1.
        rho = 0.1 + 0.9 * max(600 - timestep, 0) / 599
        with torch.no_grad():
            x_t = x_t - score_scale * rho * (2 * norm) * norm_grad

        image_loss = penalty = weight = None
        if joint:
            self.operator.update_material()
            if self.operator.relit is not None:
                weight = self.lambda_fixed
                if weight is None:
                    weight = 0.2 + 0.3 * (799 - timestep) / 798
                image_loss, penalty = self.operator.update_relighting(weight=weight, seed=seed + 1)

        if timestep in (1000, 800, 799, 1) or timestep % 50 == 0:
            values = [value.item() if value is not None else None for value in (norm, image_loss, penalty)]
            if not torch.isfinite(x_t).all() or any(v is not None and not math.isfinite(v) for v in values):
                raise FloatingPointError(f"Nonfinite posterior or loss at timestep {timestep}")
            if self.log is not None:
                self.log(timestep, rho, weight, *values)
        return x_t
