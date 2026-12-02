# python summarize_rmse_by_level.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from tap import Tap


class Parser(Tap):
    fnn: Path = Path("checkpoints/fnn_128x128_best.pt")
    control_fnn: Path = Path("checkpoints/control_fnn_616x117_best.pt")
    fnn_gpoint: Path = Path("checkpoints/fnn_128x128_gpoints_best.pt")
    transformer: Path = Path("checkpoints/transformer_log_pressure_best.pt")
    transformer_gpoint: Path = Path("checkpoints/transformer_gpoints_best.pt")
    results_dir: Path = Path("results/zonal_metrics")
    output: Path = Path("rmse_by_level.png")
    control_output: Path = Path("control_fnn_vs_transformer.png")


def test_metrics_by_level(path, model):
    with xr.open_dataset(path) as dataset:
        rmse = dataset[f"{model}_masked_rmse"].sel(split="test")
        mbe = dataset[f"{model}_masked_mbe"].sel(split="test")
        return (
            np.sqrt((rmse**2).mean("latitude", skipna=True)).load(),
            mbe.mean("latitude", skipna=True).load(),
        )


def load_summary(paths):
    metrics = [test_metrics_by_level(next(iter(paths.values())), "climatology")]
    metrics.extend(test_metrics_by_level(path, "fnn") for path in paths.values())
    profiles = xr.align(*(profile for pair in metrics for profile in pair), join="exact")
    names = [
        f"{name}_{metric}"
        for name in ("climatology", *paths)
        for metric in ("rmse", "mbe")
    ]
    return xr.Dataset(dict(zip(names, profiles)))


def main():
    args = Parser().parse_args()
    plt.rcParams.update({"font.size": 24})
    checkpoints = {
        "fnn_band": args.fnn,
        "control_fnn": args.control_fnn,
        "fnn_gpoint": args.fnn_gpoint,
        "transformer_band": args.transformer,
        "transformer_gpoint": args.transformer_gpoint,
    }
    paths = {
        name: args.results_dir / checkpoint.stem / "zonal_metrics.nc"
        for name, checkpoint in checkpoints.items()
    }
    missing = [path for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing zonal metrics; run plot_zonal_metrics.py first:\n"
            + "\n".join(map(str, missing))
        )

    summary = load_summary(paths)
    csv_path = args.output.with_suffix(".csv")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_dataframe().to_csv(csv_path)

    labels = {
        "climatology": "Climatology",
        "fnn_band": "FNN (bands)",
        "fnn_gpoint": "FNN (g-points)",
        "transformer_band": "TR (bands)",
        "transformer_gpoint": "TR (g-points)",
        "control_fnn": "Control FNN",
    }
    colors = {
        "climatology": "black",
        "fnn_band": "blue",
        "control_fnn": "green",
        "fnn_gpoint": "darkblue",
        "transformer_band": "#ff8c00",
        "transformer_gpoint": "#8c2d04",
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(12, 8), sharey=True, constrained_layout=True
    )
    for name, label in labels.items():
        axes[0].plot(
            summary[f"{name}_rmse"],
            summary.level,
            label=label,
            color=colors[name],
            linestyle="--" if name == "climatology" else "-",
        )
        axes[1].plot(
            summary[f"{name}_mbe"],
            summary.level,
            label=label,
            color=colors[name],
            linestyle="--" if name == "climatology" else "-",
        )
    axes[0].set(xlabel="RMSE [K day⁻¹]", ylabel="Pressure [hPa]")
    axes[1].set(xlabel="MBE [K day⁻¹]")
    axes[1].axvline(0, color="0.5", linewidth=0.8)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1000, 1)
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.05, 0.5))
    figure.savefig(args.output, dpi=200)
    plt.close(figure)

    figure, axes = plt.subplots(
        1, 2, figsize=(12, 8), sharey=True, constrained_layout=True
    )
    for name in ("transformer_band", "control_fnn"):
        axes[0].plot(
            summary[f"{name}_rmse"],
            summary.level,
            label=labels[name],
            color=colors[name],
        )
        axes[1].plot(
            summary[f"{name}_mbe"],
            summary.level,
            label=labels[name],
            color=colors[name],
        )
    axes[0].set(xlabel="RMSE [K day⁻¹]", ylabel="Pressure [hPa]")
    axes[1].set(xlabel="MBE [K day⁻¹]")
    axes[1].axvline(0, color="0.5", linewidth=0.8)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1000, 1)
    for axis in axes:
        axis.grid(alpha=0.3)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.05, 0.5))
    args.control_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.control_output, dpi=200)
    plt.close(figure)
    print(csv_path)
    print(args.output)
    print(args.control_output)


if __name__ == "__main__":
    main()
