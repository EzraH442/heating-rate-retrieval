# python plot_heating_rate_profiles.py --checkpoint checkpoints/fnn_128x128_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


DATA_DIR = Path("data/preprocessed")
CLIMATOLOGY = Path("checkpoints/climatology.nc")
ERA5_DIR = Path("data/era5_6hr_2.5")


def load_era5_temperatures(era5_dir, latitude, longitude, timestamp):
    timestamp = np.datetime64(timestamp)
    year_month = np.datetime_as_string(timestamp, unit="M")
    selected = {}
    for variable in ("t", "skt", "t2m"):
        with xr.open_dataset(era5_dir / variable / f"{year_month}.nc") as dataset:
            if "valid_time" in dataset.dims:
                if "time" in dataset:
                    dataset = dataset.drop_vars("time")
                dataset = dataset.rename({"valid_time": "time"})
            if "pressure_level" in dataset.dims:
                dataset = dataset.rename({"pressure_level": "level"})
            time_index = dataset.indexes["time"].get_indexer([timestamp])[0]
            if time_index < 0:
                raise ValueError(f"{timestamp} is not present in the ERA5 data")
            latitude_index = abs(dataset.latitude.values - latitude).argmin()
            longitude_index = abs(dataset.longitude.values - longitude).argmin()
            selected[variable] = dataset[variable].isel(
                time=time_index,
                latitude=latitude_index,
                longitude=longitude_index,
            ).values
            if variable == "t":
                levels = dataset.level.values
    return levels, selected["t"], selected["skt"].item(), selected["t2m"].item()


def load_profile(checkpoint, latitude, longitude, timestamp):
    timestamp = np.datetime64(timestamp)
    year = int(np.datetime_as_string(timestamp, unit="Y"))
    data_path = DATA_DIR / f"data_{year}.nc"
    prediction_path = (
        Path.home()
        / "links"
        / "scratch"
        / f"{checkpoint.stem}_{year}_predictions.npy"
    )
    if not prediction_path.exists():
        raise FileNotFoundError(
            f"{prediction_path} does not exist; run plot_zonal_metrics.py first"
        )
    if prediction_path.stat().st_mtime < max(
        checkpoint.stat().st_mtime, data_path.stat().st_mtime
    ):
        raise ValueError(
            f"{prediction_path} is stale; rerun plot_zonal_metrics.py"
        )

    with xr.open_dataset(data_path) as data:
        time_index = data.indexes["time"].get_indexer([timestamp])[0]
        if time_index < 0:
            raise ValueError(f"{timestamp} is not present in {data_path}")
        latitude_index = abs(data.latitude.values - latitude).argmin()
        longitude_index = abs(data.longitude.values - longitude).argmin()
        nlat = data.sizes["latitude"]
        nlon = data.sizes["longitude"]
        predictions = np.load(prediction_path, mmap_mode="r")
        expected_shape = (
            data.sizes["time"] * nlat * nlon,
            data.sizes["level"],
        )
        if predictions.shape != expected_shape:
            raise ValueError(
                f"{prediction_path} has shape {predictions.shape}, expected {expected_shape}"
            )
        flat_index = (time_index * nlat + latitude_index) * nlon + longitude_index
        truth = data.htr_lw.isel(
            time=time_index,
            latitude=latitude_index,
            longitude=longitude_index,
        ).values
        level = data.level.values
        selected_latitude = float(data.latitude.values[latitude_index])
        selected_longitude = float(data.longitude.values[longitude_index])

    with xr.open_dataarray(CLIMATOLOGY) as climatology:
        baseline = climatology.sel(
            month=timestamp.astype("datetime64[M]").astype(int) % 12 + 1,
            hr=(timestamp - timestamp.astype("datetime64[D]"))
            .astype("timedelta64[h]")
            .astype(int),
            latitude=selected_latitude,
            longitude=selected_longitude,
            level=level,
        ).values
    return (
        level,
        truth,
        baseline,
        np.asarray(predictions[flat_index]),
        selected_latitude,
        selected_longitude,
    )


def main():
    parser = argparse.ArgumentParser(description="Plot one cached heating-rate profile.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--era5_dir", type=Path, default=ERA5_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    level, truth, baseline, prediction, latitude, longitude = load_profile(
        args.checkpoint, args.latitude, args.longitude, args.time
    )
    temperature_level, temperature, skin_temperature, temperature_2m = (
        load_era5_temperatures(
            args.era5_dir, latitude, longitude, args.time
        )
    )
    figure, axis = plt.subplots(figsize=(6, 8), constrained_layout=True)
    axis.plot(truth, level, label="Truth")
    axis.plot(baseline, level, label="Climatology")
    axis.plot(prediction, level, label="Model")
    axis.axvline(0, color="0.6", linewidth=0.8)
    axis.set(xlabel="Heating rate", ylabel="Pressure level (hPa)")
    axis.set_title(f"lat={latitude:g}°, lon={longitude:g}°\n{args.time}")
    axis.set_yscale("log")
    axis.set_ylim(1000, 1)
    axis.grid(alpha=0.3)
    temperature_axis = axis.twiny()
    temperature_axis.plot(
        temperature,
        temperature_level,
        color="green",
        label="ERA5 temperature",
    )
    surface_level = np.max(temperature_level)
    temperature_axis.scatter(
        skin_temperature,
        surface_level,
        color="green",
        marker="^",
        label="ERA5 skin temperature",
        zorder=3,
    )
    temperature_axis.scatter(
        temperature_2m,
        surface_level,
        color="green",
        marker="o",
        label="ERA5 2 m temperature",
        zorder=3,
    )
    temperature_axis.set_xlabel("Temperature (K)", color="green")
    temperature_axis.tick_params(axis="x", colors="green")
    temperature_axis.spines["top"].set_color("green")
    handles, labels = axis.get_legend_handles_labels()
    temperature_handles, temperature_labels = (
        temperature_axis.get_legend_handles_labels()
    )
    axis.legend(handles + temperature_handles, labels + temperature_labels)

    output = args.output or Path(
        f"heating_rate_profile_{args.checkpoint.stem}_{args.time.replace(':', '')}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
