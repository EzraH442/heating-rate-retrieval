# python plot_heating_rate_profiles.py --checkpoint checkpoints/fnn_128x128_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


DATA_DIR = Path("data/preprocessed")
CLIMATOLOGY = Path("checkpoints/climatology.nc")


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
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    level, truth, baseline, prediction, latitude, longitude = load_profile(
        args.checkpoint, args.latitude, args.longitude, args.time
    )
    figure, axis = plt.subplots(figsize=(6, 8), constrained_layout=True)
    axis.plot(truth, level, label="Truth")
    axis.plot(baseline, level, label="Climatology")
    axis.plot(prediction, level, label="Model")
    axis.set(xlabel="Heating rate", ylabel="Pressure level (hPa)")
    axis.set_title(f"lat={latitude:g}°, lon={longitude:g}°\n{args.time}")
    axis.set_yscale("log")
    axis.set_ylim(1000, 1)
    axis.grid(alpha=0.3)
    axis.legend()

    output = args.output or Path(
        f"heating_rate_profile_{args.checkpoint.stem}_{args.time.replace(':', '')}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
