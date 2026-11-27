# python plot_band_ablation_rmse.py

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from tap import Tap
from tqdm import tqdm

from evaluate_model import load_predictions, prediction_shape

RRTMG_LW_BAND_EDGES = np.array(
    [
        10,
        350,
        500,
        630,
        700,
        820,
        980,
        1080,
        1180,
        1390,
        1480,
        1800,
        2080,
        2250,
        2380,
        2600,
        3250,
    ]
)


def coordinate_edges(centers):
    centers = np.asarray(centers)
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.concatenate(
        (
            [centers[0] - (midpoints[0] - centers[0])],
            midpoints,
            [centers[-1] + (centers[-1] - midpoints[-1])],
        )
    )


class Parser(Tap):
    baseline_checkpoint: Path = Path("checkpoints/fnn_128x128_best.pt")
    data_dir: Path = Path("data/preprocessed")
    test_year: int = 2014
    output: Path = Path("band_ablation_rmse.png")


def accumulate(squared_error, count, row, predictions, targets):
    valid = np.isfinite(predictions) & np.isfinite(targets)
    errors = np.where(valid, predictions - targets, 0)
    squared_error[row] += np.sum(errors**2, axis=0, dtype=np.float64)
    count[row] += valid.sum(axis=0)


def extreme_profiles(targets, threshold=99):
    indices = np.flatnonzero(np.any(np.abs(targets) > threshold, axis=1))
    profiles = targets[indices]
    maxima = np.take_along_axis(
        profiles, np.nanargmax(np.abs(profiles), axis=1)[:, None], axis=1
    )[:, 0]
    return indices, maxima


def main():
    args = Parser().parse_args()
    suffix = "_best.pt"
    if not args.baseline_checkpoint.name.endswith(suffix):
        raise ValueError("--baseline_checkpoint must end in _best.pt")
    prefix = args.baseline_checkpoint.name.removesuffix(suffix)
    checkpoint_paths = [args.baseline_checkpoint] + [
        args.baseline_checkpoint.with_name(
            f"{prefix}_without_band_{band}_best.pt"
        )
        for band in range(1, 17)
    ]
    data_path = args.data_dir / f"data_{args.test_year}.nc"
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    with xr.open_dataset(data_path) as dataset:
        levels = dataset.level.values
        shape = prediction_shape(dataset)
        predictions = [
            load_predictions(checkpoint, data_path, shape)
            for checkpoint in checkpoint_paths
        ]
        squared_error = np.zeros((17, len(levels)), dtype=np.float64)
        count = np.zeros((17, len(levels)), dtype=np.int64)
        nlon = dataset.sizes["longitude"]
        samples_per_time = dataset.sizes["latitude"] * nlon
        extreme_records = []

        for time_index in tqdm(
            range(dataset.sizes["time"]), desc=f"validate {args.test_year}"
        ):
            targets = dataset.htr_lw.isel(time=time_index).transpose(
                "latitude", "longitude", "level"
            ).values.reshape(-1, len(levels))
            extreme_indices, extreme_maxima = extreme_profiles(targets)
            extreme_records.extend(
                (time_index, index, maximum)
                for index, maximum in zip(extreme_indices, extreme_maxima)
            )

            start = time_index * samples_per_time
            end = start + samples_per_time
            for row, output in enumerate(predictions):
                accumulate(
                    squared_error,
                    count,
                    row,
                    np.asarray(output[start:end]),
                    targets,
                )

    rmse = np.sqrt(squared_error / count)
    increase = rmse[1:] - rmse[0]
    extreme_time = np.array([record[0] for record in extreme_records], dtype=int)
    extreme_flat = np.array([record[1] for record in extreme_records], dtype=int)
    extreme_heating_rate = np.array([record[2] for record in extreme_records])
    results = xr.Dataset(
        {
            "baseline_rmse": ("level", rmse[0]),
            "rmse_increase": (("band", "level"), increase),
            "extreme_time_index": ("extreme_profile", extreme_time),
            "extreme_latitude_index": ("extreme_profile", extreme_flat // nlon),
            "extreme_longitude_index": ("extreme_profile", extreme_flat % nlon),
            "extreme_heating_rate": ("extreme_profile", extreme_heating_rate),
        },
        coords={"band": np.arange(1, 17), "level": levels},
        attrs={
            "test_year": args.test_year,
            "absolute_heating_rate_threshold": 99.0,
        },
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_netcdf(args.output.with_suffix(".nc"))
    limit = max(float(np.nanmax(np.abs(increase))), np.finfo(float).eps)
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.pcolormesh(
        RRTMG_LW_BAND_EDGES,
        coordinate_edges(levels),
        increase.T,
        shading="flat",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    axis.set_xlabel(r"Wavenumber (cm$^{-1}$)")
    axis.set_ylabel("Pressure (hPa)")
    axis.invert_yaxis()
    axis.set_title(f"FNN validation RMSE increase relative to all bands ({args.test_year})")
    figure.colorbar(image, ax=axis, label="RMSE increase")
    figure.tight_layout()
    figure.savefig(args.output, dpi=200)
    plt.close(figure)
    print(args.output)
    print(args.output.with_suffix(".nc"))
    print(f"Profiles with |heating rate| >99 C/day: {len(extreme_records)}")


if __name__ == "__main__":
    main()
