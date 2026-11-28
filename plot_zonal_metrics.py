# python plot_zonal_metrics.py --checkpoint checkpoints/fnn_128x128_best.pt

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from tap import Tap
from tqdm import tqdm

from evaluate_model import (
    cached_predictions,
    load_predictions,
    load_targets,
    mark_current,
    prediction_path,
    prediction_shape,
)


class Parser(Tap):
    checkpoint: Path
    climatology: Path = Path("checkpoints/climatology.nc")
    data_dir: Path = Path("data/preprocessed")
    results_dir: Path = Path("results/zonal_metrics")
    train_year: int = 2013
    test_year: int = 2014
    recompute: bool = False


def update_metrics(total, squared, count, predictions, targets):
    valid = np.isfinite(predictions) & np.isfinite(targets)
    error = np.zeros(predictions.shape, dtype=np.float64)
    np.subtract(predictions, targets, out=error, where=valid)
    total += error.sum(axis=1)
    squared += (error**2).sum(axis=1)
    count += valid.sum(axis=1)


def mask_extreme_heating_rates(targets):
    return np.where(np.abs(targets) > 99, np.nan, targets)


def mask_predictions(predictions, masked_targets):
    valid = np.isfinite(masked_targets) & (np.abs(predictions) <= 99)
    return np.where(valid, predictions, np.nan)


def finish_metrics(total, squared, count):
    if not np.any(count):
        raise ValueError("No finite test targets")
    mbe = np.full(total.shape, np.nan)
    mse = np.full(total.shape, np.nan)
    np.divide(total, count, out=mbe, where=count > 0)
    np.divide(squared, count, out=mse, where=count > 0)
    return mbe, np.sqrt(mse)


def staged_time_slice(values, time_index, samples_per_time):
    start = time_index * samples_per_time
    return np.asarray(values[start : start + samples_per_time])


def load_climatology_predictions(climatology, dataset, climatology_path, data_path):
    shape = prediction_shape(dataset)
    path = (
        Path.home()
        / "links"
        / "scratch"
        / f"{climatology_path.stem}_{data_path.stem.removeprefix('data_')}_predictions.npy"
    )
    predictions = cached_predictions(path, shape, (climatology_path, data_path))
    if predictions is not None:
        return predictions

    lookup = climatology.transpose(
        "month", "hr", "latitude", "longitude", "level"
    ).values
    months = climatology.indexes["month"].get_indexer(dataset.time.dt.month.values)
    hours = climatology.indexes["hr"].get_indexer(dataset.time.dt.hour.values)
    if np.any(months < 0) or np.any(hours < 0):
        raise ValueError("Climatology does not cover every data month and hour")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    predictions = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=shape
    )
    samples_per_time = dataset.sizes["latitude"] * dataset.sizes["longitude"]
    for time_index in tqdm(
        range(0, dataset.sizes["time"], 16), desc="stage climatology"
    ):
        end_time = min(time_index + 16, dataset.sizes["time"])
        start = time_index * samples_per_time
        end = end_time * samples_per_time
        predictions[start:end] = lookup[
            months[time_index:end_time], hours[time_index:end_time]
        ].reshape(-1, shape[1])
    predictions.flush()
    del predictions
    os.replace(temporary, path)
    mark_current(path, (climatology_path, data_path))
    return np.load(path, mmap_mode="r")


def evaluate(
    dataset,
    climatology_predictions,
    predictions,
    targets,
):
    nlat = dataset.sizes["latitude"]
    nlon = dataset.sizes["longitude"]
    nlevel = dataset.sizes["level"]
    shape = (nlat, nlevel)
    accumulators = {
        name: [np.zeros(shape, dtype=np.float64) for _ in range(3)]
        for name in ("climatology", "fnn", "climatology_masked", "fnn_masked")
    }
    for time_index in tqdm(range(dataset.sizes["time"]), desc="Evaluating"):
        time_targets = staged_time_slice(targets, time_index, nlat * nlon).reshape(
            nlat, nlon, nlevel
        )
        baseline = staged_time_slice(
            climatology_predictions, time_index, nlat * nlon
        ).reshape(nlat, nlon, nlevel)
        masked_targets = mask_extreme_heating_rates(time_targets)
        update_metrics(*accumulators["climatology"], baseline, time_targets)
        update_metrics(
            *accumulators["climatology_masked"],
            mask_predictions(baseline, masked_targets),
            masked_targets,
        )

        time_predictions = staged_time_slice(
            predictions, time_index, nlat * nlon
        ).reshape(nlat, nlon, nlevel)
        update_metrics(*accumulators["fnn"], time_predictions, time_targets)
        update_metrics(
            *accumulators["fnn_masked"],
            mask_predictions(time_predictions, masked_targets),
            masked_targets,
        )

    metrics = {
        name: finish_metrics(*values) for name, values in accumulators.items()
    }
    return metrics


def plot(metrics, latitude, level, output, title=None):
    climatology_mbe, climatology_rmse = metrics["climatology"]
    fnn_mbe, fnn_rmse = metrics["fnn"]
    rmse_ratio = np.full(climatology_rmse.shape, np.nan)
    np.divide(
        fnn_rmse,
        climatology_rmse,
        out=rmse_ratio,
        where=climatology_rmse > 0,
    )
    forecast_skill = 1.0 - rmse_ratio
    fields = [
        (climatology_mbe, climatology_rmse),
        (fnn_mbe, fnn_rmse),
        (forecast_skill, climatology_rmse - fnn_rmse),
    ]
    mbe_limit = max(
        1e-12, np.nanmax(np.abs([climatology_mbe, fnn_mbe]))
    )
    mbe_norm = TwoSlopeNorm(vmin=-mbe_limit, vcenter=0.0, vmax=mbe_limit)
    skill_norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    rmse_norm = Normalize(vmin=0.0, vmax=5.0, clip=True)
    change_norm = TwoSlopeNorm(vmin=-5.0, vcenter=0.0, vmax=5.0)
    mbe_cmap = plt.get_cmap("RdBu_r").copy()
    rmse_colors = plt.get_cmap("Blues")(np.linspace(0, 1, 256))
    rmse_colors[0, :3] = 1.0
    rmse_cmap = ListedColormap(rmse_colors)
    change_cmap = plt.get_cmap("RdYlGn").copy()
    mbe_cmap.set_bad("0.7")
    rmse_cmap.set_bad("0.7")
    change_cmap.set_bad("0.7")

    figure, axes = plt.subplots(
        3, 2, figsize=(14, 13), sharex=True, sharey=True, constrained_layout=True
    )
    if title:
        figure.suptitle(title)
    row_titles = [
        "(a) Climatology",
        "(b) Model",
        "(c) Improvement over climatology",
    ]
    for row, ((mbe, rmse), title) in enumerate(zip(fields, row_titles)):
        if row < 2:
            mbe_image = axes[row, 0].pcolormesh(
                latitude,
                level,
                mbe.T,
                cmap=mbe_cmap,
                norm=mbe_norm,
                shading="auto",
            )
        else:
            mbe_image = axes[row, 0].pcolormesh(
                latitude,
                level,
                mbe.T,
                cmap=change_cmap,
                norm=skill_norm,
                shading="auto",
            )
        figure.colorbar(
            mbe_image,
            ax=axes[row, 0],
            label="Forecast skill" if row == 2 else "MBE",
            pad=0.02,
        )
        if row < 2:
            rmse_image = axes[row, 1].pcolormesh(
                latitude, level, rmse.T, cmap=rmse_cmap, norm=rmse_norm, shading="auto"
            )
            figure.colorbar(rmse_image, ax=axes[row, 1], label="RMSE", pad=0.02)
        else:
            change_image = axes[row, 1].pcolormesh(
                latitude,
                level,
                rmse.T,
                cmap=change_cmap,
                norm=change_norm,
                shading="auto",
            )
            figure.colorbar(
                change_image,
                ax=axes[row, 1],
                label="RMSE improvement (positive is better)",
                pad=0.02,
            )
        axes[row, 0].set_ylabel("Pressure level")
        left_metric = "Forecast skill" if row == 2 else "MBE"
        axes[row, 0].set_title(f"{title}: {left_metric}")
        axes[row, 1].set_title(f"{title}: RMSE")

    for axis in axes[-1]:
        axis.set_xlabel("Latitude")
    if np.all(np.asarray(level) > 0):
        axes[0, 0].set_yscale("log")
        axes[0, 0].invert_yaxis()
        axes[0, 0].set_ylim(1000, 1)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def save_metrics(
    metrics,
    latitude,
    level,
    train_year,
    test_year,
    path,
):
    splits = list(metrics)
    dataset = xr.Dataset(
        coords={
            "split": splits,
            "latitude": latitude,
            "level": level,
        }
    )
    for model in ("climatology", "fnn", "climatology_masked", "fnn_masked"):
        dataset[f"{model}_mbe"] = (
            ("split", "latitude", "level"),
            np.stack([metrics[split][model][0] for split in splits]),
        )
        dataset[f"{model}_rmse"] = (
            ("split", "latitude", "level"),
            np.stack([metrics[split][model][1] for split in splits]),
        )
    dataset.attrs.update(
        {
            "train_year": train_year,
            "test_year": test_year,
            "absolute_heating_rate_mask_threshold": 99.0,
            "masked_predictions": 2,
        }
    )
    dataset.to_netcdf(path)


def load_metrics(path, split, masked=False):
    with xr.open_dataset(path) as dataset:
        metrics = {
            model: (
                dataset[f"{model}{'_masked' if masked else ''}_mbe"]
                .sel(split=split)
                .values,
                dataset[f"{model}{'_masked' if masked else ''}_rmse"]
                .sel(split=split)
                .values,
            )
            for model in ("climatology", "fnn")
        }
        return metrics, dataset.latitude.values, dataset.level.values


def main():
    args = Parser().parse_args()
    if args.train_year == args.test_year:
        raise ValueError("Training and testing years must differ")
    checkpoint_name = args.checkpoint.stem
    results_dir = args.results_dir / checkpoint_name
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "zonal_metrics.nc"
    output = results_dir / "zonal_metrics.png"
    prediction_paths = {
        year: prediction_path(args.checkpoint, year)
        for year in (args.train_year, args.test_year)
    }
    cache_sources = [
        args.checkpoint,
        args.climatology,
        *(args.data_dir / f"data_{year}.nc" for year in prediction_paths),
        *prediction_paths.values(),
    ]
    cache_complete = False
    if metrics_path.exists():
        with xr.open_dataset(metrics_path) as cached:
            cache_complete = all(
                f"{model}_{metric}" in cached
                for model in (
                    "climatology",
                    "fnn",
                    "climatology_masked",
                    "fnn_masked",
                )
                for metric in ("mbe", "rmse")
            ) and all(
                (
                    "split" in cached.coords,
                    set(cached.split.values) == {"train", "test"},
                    cached.attrs.get("train_year") == args.train_year,
                    cached.attrs.get("test_year") == args.test_year,
                    cached.attrs.get("masked_predictions") == 2,
                    all(path.exists() for path in cache_sources),
                    metrics_path.stat().st_mtime
                    >= max(path.stat().st_mtime for path in cache_sources)
                    if all(path.exists() for path in cache_sources)
                    else False,
                )
            )

    if cache_complete and not args.recompute:
        print(f"Loading {metrics_path}")
    else:
        split_metrics = {}
        with xr.open_dataarray(args.climatology) as climatology:
            if (
                climatology.attrs.get("train_year") != args.train_year
                or climatology.attrs.get("test_year") != args.test_year
            ):
                raise ValueError("Climatology training/testing years do not match")
            for split, year in (
                ("train", args.train_year),
                ("test", args.test_year),
            ):
                path = args.data_dir / f"data_{year}.nc"
                if not path.exists():
                    raise FileNotFoundError(path)
                with xr.open_dataset(path) as data:
                    aligned_climatology = climatology.sel(
                        latitude=data.latitude,
                        longitude=data.longitude,
                        level=data.level,
                    ).load()
                    predictions = load_predictions(
                        args.checkpoint, path, prediction_shape(data)
                    )
                    targets = load_targets(path, prediction_shape(data))
                    climatology_predictions = load_climatology_predictions(
                        aligned_climatology, data, args.climatology, path
                    )
                    metrics = evaluate(
                        data,
                        climatology_predictions,
                        predictions,
                        targets,
                    )
                    print(f"Loading {prediction_paths[year]}")
                    split_metrics[split] = metrics
                    if split == "test":
                        latitude = data.latitude.values
                        level = data.level.values
        save_metrics(
            split_metrics,
            latitude,
            level,
            args.train_year,
            args.test_year,
            metrics_path,
        )
        print(f"Saved {metrics_path}")

    all_outputs = []
    for split in ("test", "train"):
        for masked in (False, True):
            metrics, latitude, level = load_metrics(metrics_path, split, masked)
            suffix = "_masked" if masked else ""
            if split == "test":
                split_output = output.with_stem(output.stem + suffix)
            else:
                split_output = results_dir / f"train_zonal_metrics{suffix}.png"
            mask_title = " (|heating rate| ≤ 99 C/day)" if masked else ""
            plot(
                metrics,
                latitude,
                level,
                split_output,
                title=f"{split.title()} zonal metrics{mask_title}",
            )
            all_outputs.append(split_output)
    for plot_output in all_outputs:
        print(plot_output)


if __name__ == "__main__":
    main()
