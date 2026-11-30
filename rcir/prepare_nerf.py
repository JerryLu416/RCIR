"""Build a manifest from a NeRF Synthetic Blender transforms file and RGBA frames."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transforms", required=True, type=Path)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--novel-light", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if Path(args.scene).name != args.scene or args.scene in {"", ".", ".."}:
        parser.error("scene must be a single directory name")
    source = args.transforms.resolve()
    spec = json.loads(source.read_text())
    samples = []
    seen = set()
    for frame in spec["frames"]:
        image = source.parent / frame["file_path"]
        if not image.suffix:
            image = image.with_suffix(".png")
        view = image.stem
        if view in seen:
            raise ValueError(f"{source}: duplicate view ID {view}")
        seen.add(view)
        with Image.open(image) as rgba:
            if "A" not in rgba.getbands():
                raise ValueError(f"{image}: NeRF Synthetic frames require an alpha silhouette")
            width, height = rgba.size
        camera = {"width": width, "height": height,
                  "fov_x_degrees": math.degrees(spec["camera_angle_x"]),
                  "camera_to_world": frame["transform_matrix"]}
        samples.append({
            "scene": args.scene, "view": view, "image": str(image), "mask": str(image),
            "camera": camera, "novel_light": str(args.novel_light.resolve()),
            "prior_albedo": f"priors/{args.scene}/{view}/albedo.png",
            "prior_normal": f"priors/{args.scene}/{view}/normal.png",
        })
    if not samples:
        raise ValueError(f"{source} has no frames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump({"samples": samples}, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
