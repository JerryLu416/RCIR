"""Differentiable, masked single-view rendering with Mitsuba 3 on CUDA."""

import math
from functools import cache

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from .data import srgb_to_linear


def _calibration(camera, film_width, film_height):
    """Return normalized pinhole intrinsics and a rigid OpenGL pose."""
    pose = np.asarray(camera["camera_to_world"], dtype=np.float32)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)):
        raise ValueError("camera_to_world must be a finite 4x4 affine matrix")
    rotation = pose[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise ValueError("camera_to_world must use a right-handed, rigid camera pose")

    width = float(camera.get("width", film_width))
    height = float(camera.get("height", film_height))
    if not (math.isfinite(width) and math.isfinite(height) and min(width, height) > 0):
        raise ValueError("camera width and height must be positive")
    if "fov_x_degrees" in camera:
        if any(key in camera for key in ("fx", "fy", "cx", "cy")):
            raise ValueError("Supply either fov_x_degrees or fx, fy, cx, cy")
        fov = float(camera["fov_x_degrees"])
        if not 0 < fov < 180:
            raise ValueError("fov_x_degrees must lie between 0 and 180")
        fx = fy = 0.5 * width / math.tan(math.radians(fov) / 2)
        cx, cy = width / 2, height / 2
    else:
        fx, fy, cx, cy = (float(camera[k]) for k in ("fx", "fy", "cx", "cy"))
    if not np.isfinite((fx, fy, cx, cy)).all() or min(fx, fy) <= 0:
        raise ValueError("Pinhole parameters must be finite with positive focal lengths")
    return fx / width, fy / height, cx / width, cy / height, pose


@cache
def _register_sensor():
    # mi.Sensor is variant-specific. Register after selecting cuda_ad_rgb.
    class CalibratedPinhole(mi.Sensor):
        def __init__(self, props):
            super().__init__(props)
            self.fx = props["fx"]
            self.fy = props["fy"]
            self.cx = props["cx"]
            self.cy = props["cy"]

        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            transform = self.world_transform()
            direction = mi.Vector3f(
                (sample2.x - self.cx) / self.fx,
                (self.cy - sample2.y) / self.fy,
                -1.0,
            )
            direction = dr.normalize(transform @ direction)
            origin = mi.Point3f(transform.translation())
            # The RGB sensor sees three color channels with unit response.
            # Ray3f's default wavelength array is empty in cuda_ad_rgb.
            return mi.Ray3f(origin, direction, time), mi.Color3f(1.0)

        def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
            ray, weight = self.sample_ray(time, sample1, sample2, sample3, active)
            # The bitmap BSDF uses bilinear samples and needs no ray differentials.
            return mi.RayDifferential3f(ray), weight

        def bbox(self):
            return mi.ScalarBoundingBox3f()

        def to_string(self):
            return "CalibratedPinhole[]"

    mi.register_sensor("rcir_pinhole", lambda props: CalibratedPinhole(props))


def _texture(value):
    # Mitsuba fixes the channel count at plugin construction.
    data = np.broadcast_to(value, (2, 2, len(value))).astype(np.float32)
    return {
        "type": "bitmap",
        "data": mi.TensorXf(data),
        "raw": True,
        "filter_type": "bilinear",
        "wrap_mode": "clamp",
        # Rectangle v increases up and image rows increase down.
        "to_uv": mi.ScalarTransform4f().translate([0, 1, 0]).scale([1, -1, 1]),
    }


class Renderer:
    """Path trace one calibrated view with an image-space shading-normal proxy.

    Material textures use HWC layout. Albedo is sRGB, normals are signed
    camera-space directions (right/up/toward viewer), light and output are
    linear RGB. The film has the mask resolution. Backpropagate through each
    differentiable call before assigning new inputs to this scene.
    """

    def __init__(self, camera: dict, mask: torch.Tensor, *, spp: int = 16):
        if mask.device != torch.device("cuda:0") or mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError("mask must be a boolean HxW tensor on cuda:0")
        if min(mask.shape) < 1 or spp < 1:
            raise ValueError("The mask and sample count must be nonempty")
        mi.set_variant("cuda_ad_rgb")
        _register_sensor()
        height, width = mask.shape
        fx, fy, cx, cy, pose = _calibration(camera, width, height)
        to_world = mi.ScalarTransform4f(pose)
        center = [(0.5 - cx) / fx, (cy - 0.5) / fy, -1.0]
        # At z=-1 the rectangle covers the exact calibrated viewing frustum.
        # Its local tangent/bitangent/normal coincide with the OpenGL camera axes.
        local = mi.ScalarTransform4f().translate(center) @ mi.ScalarTransform4f().scale(
            [0.5 / fx, 0.5 / fy, 1]
        )
        surface_transform = to_world @ local
        self.mask = mask
        scene = mi.load_dict({
            "type": "scene",
            "integrator": {"type": "prb"},
            "sensor": {
                "type": "rcir_pinhole",
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "to_world": to_world,
                "film": {
                    "type": "hdrfilm", "width": width, "height": height,
                    "pixel_format": "rgb", "rfilter": {"type": "box"},
                },
                "sampler": {"type": "independent", "sample_count": spp},
            },
            "surface": {
                "type": "rectangle",
                "to_world": surface_transform,
                "bsdf": {
                    "type": "normalmap",
                    "normalmap": _texture([0.5, 0.5, 1]),
                    "bsdf": {
                        "type": "principled",
                        "base_color": _texture([0.5, 0.5, 0.5]),
                        "roughness": _texture([0.1]),
                        "metallic": _texture([0.1]),
                    },
                },
            },
            "light": {
                "type": "envmap",
                "bitmap": mi.Bitmap(np.ones((3, 4, 3), dtype=np.float32)),
            },
        })
        params = mi.traverse(scene)
        # Pass only the five texture tensors to the render custom operation.
        params.keep(r".*\.data$")
        material = "surface.bsdf.nested_bsdf."

        @dr.wrap(source="torch", target="drjit")
        def trace(base, rough, metal, normals, env, seed):
            params[material + "base_color.data"] = base
            params[material + "roughness.data"] = rough
            params[material + "metallic.data"] = metal
            params["surface.bsdf.normalmap.data"] = normals
            params["light.data"] = env
            params.update()
            return mi.render(scene, params, spp=spp, seed=seed)

        self._trace = trace

    def __call__(self, albedo, roughness, metallic, normal, environment, *, seed: int):
        maps = (albedo, roughness, metallic, normal, environment)
        if any(x.device != self.mask.device or x.dtype != torch.float32 for x in maps):
            raise ValueError("Renderer inputs must all be float32 on cuda:0")
        if any(x.ndim != 3 or x.shape[-1] != c for x, c in zip(maps, (3, 1, 1, 3, 3))):
            raise ValueError("Expected HWC albedo, roughness, metallic, normals and environment")
        if min(albedo.shape[:2]) < 2 or any(x.shape[:2] != albedo.shape[:2] for x in maps[1:4]):
            raise ValueError("Material and normal maps must share a resolution of at least 2x2")
        if environment.shape[0] < 3 or environment.shape[1] < 2:
            raise ValueError("A latitude-longitude environment must be at least 3 rows by 2 columns")

        base = srgb_to_linear(albedo)
        # Normalizing the zero vector or constructing a tangent parallel to
        # the normal is undefined inside Mitsuba's normalmap adapter.
        length = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
        forward = normal.new_tensor([0, 0, 1])
        normal = torch.where(length > 1e-8, normal / length.clamp_min(1e-8), forward)
        normal = torch.where(normal[..., :1].abs() >= 1.0 - 1e-7, normal + 1e-4 * forward, normal)
        encoded = 0.5 * (normal + 1.0)

        # The envmap plugin stores an extra copy of the first longitude at the seam.
        textures = [x.contiguous() for x in (base, roughness, metallic, encoded)]
        periodic = torch.cat((environment, environment[:, :1]), dim=1).contiguous()
        image = self._trace(*textures, periodic, seed & 0xffffffff)
        return torch.where(self.mask.unsqueeze(-1), image, 0.0)
