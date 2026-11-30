"""Create comparison tables and figures from rcir.evaluate JSON reports."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


LABELS = {
    "normal_mse": "Normal MSE ↓",
    "normal_mae_deg": "Mean normal angular error (degrees) ↓",
    "albedo_psnr_db": "Albedo PSNR (dB) ↑",
    "albedo_ssim": "Albedo SSIM ↑",
    "albedo_lpips": "Albedo LPIPS ↓",
    "normal_sigma2_sample": "Normal run-to-run variance",
    "normal_sigma2_invar": "Normal relighting variance",
    "albedo_sigma2_sample": "Albedo run-to-run variance",
    "albedo_sigma2_invar": "Albedo relighting variance",
}


def read_rows(inputs):
    rows = []
    cohorts = {}
    seen = set()
    for series, label, filename in inputs:
        report = json.loads(Path(filename).read_text(encoding="utf-8"))
        mode = report["mode"]
        views = {(scene, view) for scene, group in report["views"].items() for view in group}
        cohort = (views, tuple(report["resolution"]))
        if not views or cohort != cohorts.setdefault(mode, cohort):
            raise ValueError(f"{filename}: {mode} reports must cover the same views and resolution")
        stats = report["overall"]  # Mean and population SD over equally weighted scene means.
        for metric, mean in stats["mean"].items():
            key = (series, label, metric)
            if metric not in LABELS or key in seen:
                raise ValueError(f"{filename}: unknown or repeated measurement {key}")
            seen.add(key)
            deviation = stats.get("std", {}).get(metric)
            std = float(deviation) if deviation is not None else math.nan
            if std < 0:
                raise ValueError(f"{filename}: negative standard deviation for {metric}")
            rows.append(dict(series=series, label=label, mode=mode, metric=metric,
                             mean=float(mean) if mean is not None else math.nan,
                             scene_std=std if math.isfinite(std) else None,
                             scenes=stats["count"], views=len(views), report=filename))
    return rows


def save_figure(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def comparison_plot(metric, rows, path):
    fig, ax = plt.subplots(figsize=(6.0, max(2.3, 0.42 * len(rows) + 1.0)))
    for i, row in enumerate(rows):
        if math.isfinite(row["mean"]):
            ax.errorbar(row["mean"], i, xerr=row["scene_std"], fmt="o", color="#225c89", capsize=3)
        else:
            ax.text(0.02, i, str(row["mean"]), va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), labels=[r["label"] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(LABELS[metric])
    ax.set_title("Scene mean ± one standard deviation")
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, path)


def sensitivity_plot(metric, fixed, scheduled, path):
    fixed = sorted(fixed, key=lambda r: float(r["label"]))
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.axvspan(0.2, 0.5, color="#a6c8bd", alpha=0.32, label="Scheduled weight range")
    weights = [float(r["label"]) for r in fixed]
    means = [r["mean"] if math.isfinite(r["mean"]) else math.nan for r in fixed]
    ax.plot(weights, means, "o-", color="#225c89", label="Fixed weight")
    for weight, row in zip(weights, fixed):
        if math.isfinite(row["mean"]) and row["scene_std"] is not None:
            ax.errorbar(weight, row["mean"], yerr=row["scene_std"], fmt="none",
                        color="#225c89", capsize=3)
        elif not math.isfinite(row["mean"]):
            ax.text(weight, 0.02, str(row["mean"]), ha="center", transform=ax.get_xaxis_transform())
    if scheduled and math.isfinite(scheduled[0]["mean"]):
        ax.axhline(scheduled[0]["mean"], color="#a74f21", linestyle="--", label="Scheduled mean")
    ax.set_xlabel("Fixed consistency weight λ")
    ax.set_ylabel(LABELS[metric])
    ax.set_xticks(weights)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize="small")
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", nargs=2, action="append", metavar=("NAME", "REPORT"), default=[])
    parser.add_argument("--fixed", nargs=2, action="append", metavar=("WEIGHT", "REPORT"), default=[])
    parser.add_argument("--scheduled", action="append", metavar="REPORT", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [("method", name, path) for name, path in args.method]
    for value, path in args.fixed:
        weight = float(value)
        if not math.isfinite(weight) or weight < 0:
            parser.error("Fixed weights must be finite and nonnegative")
        inputs.append(("fixed", str(weight), path))
    inputs.extend(("scheduled", "0.2–0.5", path) for path in args.scheduled)
    if not inputs:
        parser.error("Supply at least one evaluation report")
    rows = read_rows(inputs)
    if not rows:
        raise ValueError("Evaluation reports are empty")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for metric in LABELS:
        entries = [r for r in rows if r["metric"] == metric]
        methods = [r for r in entries if r["series"] == "method"]
        fixed = [r for r in entries if r["series"] == "fixed"]
        if methods:
            comparison_plot(metric, methods, args.output / f"comparison_{metric}.pdf")
        if fixed:
            scheduled = [r for r in entries if r["series"] == "scheduled"]
            sensitivity_plot(metric, fixed, scheduled, args.output / f"sensitivity_{metric}.pdf")


if __name__ == "__main__":
    main()
