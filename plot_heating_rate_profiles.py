# python plot_heating_rate_profiles.py results/zonal_metrics/<checkpoint>/zonal_metrics.nc

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def plot_profiles(path, output_dir):
    outputs = []
    with xr.open_dataset(path) as dataset:
        for time_index, timestamp in enumerate(dataset.profile_timestamp.values):
            figure, axes = plt.subplots(
                2,
                3,
                figsize=(13, 9),
                sharex=True,
                sharey=True,
                constrained_layout=True,
            )
            time = np.datetime_as_string(timestamp, unit="h")
            for profile_index, axis in enumerate(axes.flat):
                axis.plot(
                    dataset.profile_truth[time_index, profile_index],
                    dataset.level,
                    label="Truth",
                )
                axis.plot(
                    dataset.profile_climatology[time_index, profile_index],
                    dataset.level,
                    label="Climatology",
                )
                axis.plot(
                    dataset.profile_fnn[time_index, profile_index],
                    dataset.level,
                    label="Model",
                )
                axis.set_title(
                    f"lat={dataset.profile_latitude.values[profile_index]:g}°, "
                    f"lon={dataset.attrs['profile_longitude']:g}°\n{time}"
                )
                axis.grid(alpha=0.3)
            for axis in axes[:, 0]:
                axis.set_ylabel("Pressure level (hPa)")
            for axis in axes[-1]:
                axis.set_xlabel("Heating rate")
            axes[0, 0].set_yscale("log")
            axes[0, 0].set_ylim(1000, 1)
            axes[0, 0].legend()
            hour = np.datetime_as_string(timestamp, unit="h")[-2:]
            output = output_dir / f"heating_rate_profiles_{hour}UTC.png"
            figure.savefig(output, dpi=200)
            plt.close(figure)
            outputs.append(output)
    return outputs


def main():
    parser = argparse.ArgumentParser(
        description="Plot individual profiles cached by plot_zonal_metrics.py."
    )
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()

    if not args.metrics.exists():
        raise FileNotFoundError(args.metrics)
    output_dir = args.output_dir or args.metrics.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    for output in plot_profiles(args.metrics, output_dir):
        print(output)


if __name__ == "__main__":
    main()
