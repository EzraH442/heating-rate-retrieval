# python summarize_rmse_by_level.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from tap import Tap


class Parser(Tap):
    fnn: Path = Path("checkpoints/fnn_128x128_best.pt")
    fnn_gpoint: Path = Path("checkpoints/fnn_128x128_gpoints_best.pt")
    transformer: Path = Path("checkpoints/transformer_best.pt")
    transformer_gpoint: Path = Path("checkpoints/transformer_gpoints_best.pt")
    results_dir: Path = Path("results/zonal_metrics")
    output: Path = Path("rmse_by_level.png")


def test_rmse_by_level(path):
    with xr.open_dataset(path) as dataset:
        rmse = dataset.fnn_rmse.sel(split="test")
        return np.sqrt((rmse**2).mean("latitude", skipna=True)).load()


def load_summary(paths):
    profiles = [test_rmse_by_level(path) for path in paths.values()]
    profiles = xr.align(*profiles, join="exact")
    return xr.Dataset(dict(zip(paths, profiles)))


def main():
    args = Parser().parse_args()
    checkpoints = {
        "fnn_band": args.fnn,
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
        "fnn_band": "FNN (bands)",
        "fnn_gpoint": "FNN (g-points)",
        "transformer_band": "Transformer (bands)",
        "transformer_gpoint": "Transformer (g-points)",
    }
    figure, axis = plt.subplots(figsize=(7, 8), constrained_layout=True)
    for name, profile in summary.data_vars.items():
        axis.plot(profile, summary.level, label=labels[name])
    axis.set(xlabel="Test RMSE (°C/day)", ylabel="Pressure (hPa)")
    axis.set_yscale("log")
    axis.set_ylim(1000, 1)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.savefig(args.output, dpi=200)
    plt.close(figure)
    print(csv_path)
    print(args.output)


if __name__ == "__main__":
    main()
