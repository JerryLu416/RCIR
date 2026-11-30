"""DPI's sampling entry point adapted to the single-view RCIR experiment."""
import argparse
import csv
import json
import math
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from guided_diffusion import DPI_REVISION
from guided_diffusion.condition_methods import get_conditioning_method
from guided_diffusion.gaussian_diffusion import create_sampler
from guided_diffusion.measurements import get_operator
from guided_diffusion.unet import create_model
from rcir.data import cuda_device, load_environment, load_observation, read_manifest, tensor_digest
from rcir.outputs import save_result


CONFIGS = Path(__file__).resolve().parent / "configs"


def load_yaml(file_path):
    with file_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{file_path}: expected a YAML mapping")
    return config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_config", type=Path, help="DPI illumination UNet YAML")
    parser.add_argument("--diffusion_config", type=Path, default=CONFIGS / "diffusion_config.yaml")
    parser.add_argument("--task_config", type=Path, help="RCIR indoor or outdoor ray-tracing YAML")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--save_dir", "--output", dest="save_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Override the model YAML checkpoint path")
    parser.add_argument("--domain", choices=("indoor", "outdoor"), help="Select a bundled task YAML")
    parser.add_argument("--illumination-scale", type=float)
    parser.add_argument("--variant", choices=("full", "no-prior", "no-relighting", "l2"), default="full")
    parser.add_argument("--lambda-fixed", type=float)
    parser.add_argument("--spp", type=int, help="Override the task samples per pixel")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene")
    parser.add_argument("--view")
    parser.add_argument("--dpi-repo", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.task_config is None:
        args.task_config = CONFIGS / f"raytracing_config_{args.domain or 'outdoor'}.yaml"
    if args.dpi_repo is not None:
        warnings.warn("--dpi-repo is obsolete. The sampling entry uses the bundled DPI source.",
                      FutureWarning, stacklevel=2)
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must be in [0, 2^31)")
    if args.lambda_fixed is not None and (args.variant == "no-relighting" or
                                          not math.isfinite(args.lambda_fixed) or args.lambda_fixed < 0):
        parser.error("--lambda-fixed requires a relighting variant and a finite nonnegative weight")
    if args.spp is not None and args.spp < 1:
        parser.error("--spp must be positive")
    if args.illumination_scale is not None and not (0 < args.illumination_scale < math.inf):
        parser.error("--illumination-scale must be finite and positive")
    return args


def select_samples(args):
    samples = [s for s in read_manifest(args.manifest)
               if args.scene in (None, s.scene) and args.view in (None, s.view)]
    if not samples:
        raise ValueError("No samples matched the requested scene and view")
    required = ["image", "mask"]
    if args.variant != "no-prior":
        required.extend(["prior_albedo", "prior_normal"])
    if args.variant != "no-relighting":
        required.append("novel_light")
    for sample in samples:
        destination = args.save_dir / sample.scene / sample.view
        if destination.exists():
            raise FileExistsError(f"Output exists: {destination}. Select a new run directory.")
        for field in required:
            path = getattr(sample, field)
            if path is None or not path.is_file():
                raise FileNotFoundError(f"{sample.scene}/{sample.view}: missing {field} file ({path})")
    return samples


def main():
    args = parse_args()
    samples = select_samples(args)
    task_config = load_yaml(args.task_config)
    domain = task_config["domain"]
    if domain not in ("indoor", "outdoor") or args.domain not in (None, domain):
        raise ValueError(f"Invalid or conflicting illumination domain in {args.task_config}")
    model_path = args.model_config or CONFIGS / f"model_config_{domain}.yaml"
    model_config = load_yaml(model_path)
    checkpoint = (args.checkpoint or model_path.parent / model_config["model_path"]).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DPI illumination checkpoint not found: {checkpoint}")
    model_config["model_path"] = str(checkpoint)
    model_config["use_fp16"] = False  # Section 4.1 specifies a frozen FP32 lighting network.
    if model_config["image_size"] != 256 or not model_config["learn_sigma"] or model_config["class_cond"]:
        raise ValueError("The lighting checkpoint requires the unconditional 256px learned-variance UNet")
    diffusion_config = load_yaml(args.diffusion_config)
    cond_config = task_config["conditioning"]
    cond_params = dict(cond_config.get("params") or {})
    if args.lambda_fixed is not None:
        cond_params["lambda_fixed"] = args.lambda_fixed
    if cond_params.get("lambda_fixed") is not None and args.variant == "no-relighting":
        raise ValueError("A fixed consistency weight requires a relighting variant")
    operator_config = dict(task_config["measurement"]["operator"])
    if args.illumination_scale is not None:
        operator_config["illumi_scale"] = args.illumination_scale
    if args.spp is not None:
        operator_config["spp"] = args.spp
    if type(operator_config["spp"]) is not int or operator_config["spp"] < 1:
        raise ValueError("Samples per pixel must be a positive integer")

    device = cuda_device()
    model = create_model(**model_config).to(device=device, dtype=torch.float32)
    sampler = create_sampler(**diffusion_config)
    # Save resolved configs so equal-cohort comparisons also check YAML overrides.
    settings = {"model": model_config, "diffusion": diffusion_config, "operator": operator_config,
                "conditioning": {"method": cond_config["method"], "params": cond_params}}
    for sample in samples:
        print(f"Fitting {sample.scene}/{sample.view} ({args.variant})", flush=True)
        image, mask = load_observation(sample, device)
        novel = (load_environment(sample.novel_light, device)
                 if args.variant != "no-relighting" else None)
        operator = get_operator(sample=sample, mask=mask, novel=novel, variant=args.variant,
                                seed=args.seed, **operator_config)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        image_digest, mask_digest = tensor_digest(image[mask]), tensor_digest(mask)
        destination = args.save_dir / sample.scene / sample.view
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".rcir-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "result"
            stage.mkdir()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            with (stage / "losses.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("t", "rho", "lambda", "observed_l2", "relit_l2", "consistency"))
                condition = get_conditioning_method(cond_config["method"], operator=operator,
                                                    log=lambda *row: writer.writerow(row), **cond_params)
                x_start = torch.randn((1, 3, 256, 256), dtype=torch.float32, device=device,
                                      generator=generator)
                lighting = sampler.p_sample_loop(model=model, x_start=x_start, measurement=image,
                                                 measurement_cond_fn=condition.conditioning,
                                                 generator=generator)
                outputs = operator.results(lighting)
            torch.cuda.synchronize(device)
            metadata = {
                "scene": sample.scene, "view": sample.view, "seed": args.seed,
                "image": str(sample.image), "mask": str(sample.mask), "camera": sample.camera,
                "image_sha256": image_digest, "mask_sha256": mask_digest,
                "prior_albedo": str(sample.prior_albedo) if args.variant != "no-prior" else None,
                "prior_normal": str(sample.prior_normal) if args.variant != "no-prior" else None,
                "novel_light": str(sample.novel_light) if novel is not None else None,
                "domain": domain, "checkpoint": str(checkpoint), "variant": args.variant,
                "dpi_revision": DPI_REVISION, "settings": settings,
                "lambda_fixed": cond_params.get("lambda_fixed"), "spp": operator_config["spp"],
                "lr": operator_config["lr"], "steps": sampler.num_timesteps,
                "illumination_scale": operator_config["illumi_scale"],
                "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                "cuda": torch.version.cuda, "fit_seconds": time.perf_counter() - start,
                "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
            }
            save_result(stage, outputs, mask)
            (stage / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
            stage.rename(destination)
        del operator, condition, outputs


if __name__ == "__main__":
    main()
