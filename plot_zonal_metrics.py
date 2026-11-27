import os
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from tap import Tap
from tqdm import tqdm

from models import FNN, ControlFNN, TransformerModel
from train import load_data


class Parser(Tap):
    checkpoint: Path | None = None
    climatology: Path = Path("checkpoints/climatology.nc")
    data_dir: Path = Path("data/preprocessed")
    results_dir: Path = Path("results/zonal_metrics")
    output: Path | None = None
    batch_size: int = 4096
    device: Literal["cpu", "cuda"] = "cpu"
    recompute: bool = False
    profile_longitude: float = 0.0
    train_year: int = 2013
    test_year: int = 2014


def update_metrics(total, squared, count, predictions, targets):
    valid = np.isfinite(predictions) & np.isfinite(targets)
    error = np.zeros(predictions.shape, dtype=np.float64)
    np.subtract(predictions, targets, out=error, where=valid)
    total += error.sum(axis=1)
    squared += (error**2).sum(axis=1)
    count += valid.sum(axis=1)


def mask_extreme_heating_rates(targets):
    return np.where(np.abs(targets) > 99, np.nan, targets)


def finish_metrics(total, squared, count):
    if not np.any(count):
        raise ValueError("No finite test targets")
    mbe = np.full(total.shape, np.nan)
    mse = np.full(total.shape, np.nan)
    np.divide(total, count, out=mbe, where=count > 0)
    np.divide(squared, count, out=mse, where=count > 0)
    return mbe, np.sqrt(mse)


def make_model(checkpoint):
    if checkpoint["model_name"] == "fnn":
        return FNN(
            checkpoint["num_bands"],
            [*checkpoint.get("hidden_layers", [128, 128]), checkpoint["num_levels"]],
        )
    if checkpoint["model_name"] == "control_fnn":
        return ControlFNN(checkpoint["num_bands"], checkpoint["num_levels"])
    if checkpoint["model_name"] == "transformer":
        return TransformerModel(
            num_bands=checkpoint["num_bands"],
            num_levels=checkpoint["num_levels"],
        )
    raise ValueError(f"Unknown model {checkpoint['model_name']!r}")


def checkpoint_inputs(dataset, checkpoint, time_index):
    variable = checkpoint.get("input_variable", "toa_flux_lw")
    dimension = "gpoint" if variable == "gpoints" else "band"
    values = dataset[variable].isel(time=time_index).transpose(
        "latitude", "longitude", dimension
    ).values.reshape(-1, dataset.sizes[dimension])
    excluded_band = checkpoint.get("excluded_band")
    if excluded_band is not None:
        values = np.delete(values, excluded_band - 1, axis=1)
    if values.shape[1] != checkpoint["num_bands"]:
        raise ValueError(
            f"Checkpoint expects {checkpoint['num_bands']} inputs, "
            f"but {variable} provides {values.shape[1]}"
        )
    return values


def staged_time_slice(values, time_index, samples_per_time):
    start = time_index * samples_per_time
    return np.asarray(values[start : start + samples_per_time])


def cached_predictions(path, shape, sources):
    if not path.exists():
        return None
    predictions = np.load(path, mmap_mode="r")
    if (
        predictions.shape != shape
        or predictions.dtype != np.float32
        or path.stat().st_mtime < max(source.stat().st_mtime for source in sources)
    ):
        return None
    return predictions


def evaluate(
    dataset,
    climatology,
    model,
    checkpoint,
    batch_size,
    device,
    profile_longitude,
    staged_inputs=None,
    staged_targets=None,
    staged_predictions=None,
    write_predictions=False,
):
    nlat = dataset.sizes["latitude"]
    nlon = dataset.sizes["longitude"]
    nlevel = dataset.sizes["level"]
    shape = (nlat, nlevel)
    accumulators = {
        name: [np.zeros(shape, dtype=np.float64) for _ in range(3)]
        for name in ("climatology", "fnn", "climatology_masked", "fnn_masked")
    }
    months = dataset.time.dt.month.values
    hours = dataset.time.dt.hour.values
    unique_hours = np.unique(hours)
    profile_time_indices = [
        int(np.flatnonzero(hours == hour)[0]) for hour in unique_hours
    ]
    requested_latitudes = np.array([0, 15, 30, 45, 60, 75])
    latitude_indices = np.abs(
        dataset.latitude.values[:, None] - requested_latitudes
    ).argmin(axis=0)
    longitude_index = np.abs(
        dataset.longitude.values - profile_longitude
    ).argmin()
    profile_samples = []

    for time_index in tqdm(range(dataset.sizes["time"]), desc="Evaluating"):
        targets = (
            staged_time_slice(staged_targets, time_index, nlat * nlon).reshape(
                nlat, nlon, nlevel
            )
            if staged_targets is not None
            else dataset.htr_lw.isel(time=time_index)
            .transpose("latitude", "longitude", "level")
            .values
        )
        baseline = (
            climatology.sel(month=months[time_index], hr=hours[time_index])
            .transpose("latitude", "longitude", "level")
            .values
        )
        masked_targets = mask_extreme_heating_rates(targets)
        update_metrics(*accumulators["climatology"], baseline, targets)
        update_metrics(
            *accumulators["climatology_masked"],
            baseline,
            masked_targets,
        )

        if staged_predictions is not None and not write_predictions:
            predictions = staged_time_slice(
                staged_predictions, time_index, nlat * nlon
            ).reshape(nlat, nlon, nlevel)
        else:
            fluxes = (
                staged_time_slice(staged_inputs, time_index, nlat * nlon)
                if staged_inputs is not None
                else checkpoint_inputs(dataset, checkpoint, time_index)
            )
            predictions = np.full((len(fluxes), nlevel), np.nan, dtype=np.float32)
            valid_inputs = np.isfinite(fluxes).all(axis=1)
            valid_indices = np.flatnonzero(valid_inputs)
            for start in range(0, len(valid_indices), batch_size):
                indices = valid_indices[start : start + batch_size]
                normalized = (
                    (fluxes[indices] - checkpoint["flux_mean"])
                    / checkpoint["flux_std"]
                ).astype(np.float32)
                with torch.no_grad():
                    output = model(torch.from_numpy(normalized).to(device))
                predictions[indices] = output.squeeze(-1).cpu().numpy()
            predictions = (
                predictions * checkpoint["htr_std"] + checkpoint["htr_mean"]
            ).reshape(nlat, nlon, nlevel)
            if staged_predictions is not None:
                start = time_index * nlat * nlon
                staged_predictions[start : start + nlat * nlon] = predictions.reshape(
                    -1, nlevel
                )
        update_metrics(*accumulators["fnn"], predictions, targets)
        update_metrics(
            *accumulators["fnn_masked"], predictions, masked_targets
        )

        if time_index in profile_time_indices:
            profile_samples.append(
                {
                    "truth": targets[latitude_indices, longitude_index],
                    "climatology": baseline[latitude_indices, longitude_index],
                    "fnn": predictions[latitude_indices, longitude_index],
                    "time": dataset.time.values[time_index],
                }
            )

    metrics = {
        name: finish_metrics(*values) for name, values in accumulators.items()
    }
    profiles = {
        name: np.stack([sample[name] for sample in profile_samples])
        for name in ("truth", "climatology", "fnn")
    }
    profiles.update(
        {
            "latitude": dataset.latitude.values[latitude_indices],
            "longitude": dataset.longitude.values[longitude_index],
            "time": np.array([sample["time"] for sample in profile_samples]),
        }
    )
    return metrics, profiles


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
    profiles,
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
    dataset = dataset.assign_coords(
        profile=np.arange(len(profiles["latitude"])),
        profile_time=np.arange(len(profiles["time"])),
        profile_latitude=("profile", profiles["latitude"]),
        profile_timestamp=("profile_time", profiles["time"]),
    )
    dataset.attrs["profile_longitude"] = float(profiles["longitude"])
    dataset.attrs.update(
        {
            "train_year": train_year,
            "test_year": test_year,
            "absolute_heating_rate_mask_threshold": 99.0,
        }
    )
    for name in ("truth", "climatology", "fnn"):
        dataset[f"profile_{name}"] = (
            ("profile_time", "profile", "level"),
            profiles[name],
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
    checkpoint_name = args.checkpoint.stem if args.checkpoint else "default"
    results_dir = args.results_dir / checkpoint_name
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "zonal_metrics.nc"
    output = args.output or results_dir / "zonal_metrics.png"
    prediction_paths = {
        year: Path.home()
        / "links"
        / "scratch"
        / f"{checkpoint_name}_{year}_predictions.npy"
        for year in (args.train_year, args.test_year)
    }
    cache_complete = False
    if metrics_path.exists():
        with xr.open_dataset(metrics_path) as cached:
            cache_complete = all(
                f"profile_{name}" in cached
                for name in ("truth", "climatology", "fnn")
            ) and all(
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
                    cached.profile_truth.ndim == 3,
                    "split" in cached.coords,
                    set(cached.split.values) == {"train", "test"},
                    cached.attrs.get("train_year") == args.train_year,
                    cached.attrs.get("test_year") == args.test_year,
                    args.checkpoint is None
                    or all(path.exists() for path in prediction_paths.values()),
                )
            )

    if cache_complete and not args.recompute:
        print(f"Loading {metrics_path}")
    else:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when computing metrics")
        checkpoint = torch.load(
            args.checkpoint, map_location=args.device, weights_only=False
        )
        model = make_model(checkpoint).to(args.device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        staged = load_data(
            args.data_dir,
            args.train_year,
            args.test_year,
            checkpoint.get("input_variable", "toa_flux_lw"),
            checkpoint.get("excluded_band"),
        )

        split_metrics = {}
        profiles = None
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
                    prediction_shape = (
                        data.sizes["time"]
                        * data.sizes["latitude"]
                        * data.sizes["longitude"],
                        data.sizes["level"],
                    )
                    prediction_path = prediction_paths[year]
                    prediction_path.parent.mkdir(parents=True, exist_ok=True)
                    predictions = cached_predictions(
                        prediction_path, prediction_shape, (args.checkpoint, path)
                    )
                    write_predictions = predictions is None
                    temporary_prediction_path = None
                    if write_predictions:
                        temporary_prediction_path = prediction_path.with_name(
                            f".{prediction_path.name}.{os.getpid()}.tmp.npy"
                        )
                        predictions = np.lib.format.open_memmap(
                            temporary_prediction_path,
                            mode="w+",
                            dtype=np.float32,
                            shape=prediction_shape,
                        )
                    metrics, split_profiles = evaluate(
                        data,
                        aligned_climatology,
                        model,
                        checkpoint,
                        args.batch_size,
                        args.device,
                        args.profile_longitude,
                        staged[0 if split == "train" else 2],
                        staged[1 if split == "train" else 3],
                        predictions,
                        write_predictions,
                    )
                    if write_predictions:
                        predictions.flush()
                        del predictions
                        os.replace(temporary_prediction_path, prediction_path)
                        print(f"Saved {prediction_path}")
                    else:
                        print(f"Loading {prediction_path}")
                    split_metrics[split] = metrics
                    if split == "test":
                        profiles = split_profiles
                        latitude = data.latitude.values
                        level = data.level.values
        save_metrics(
            split_metrics,
            profiles,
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
