# python plot_model_profile_comparison.py \
#   --fnn_checkpoint checkpoints/fnn_128x128_best.pt \
#   --transformer_checkpoint checkpoints/transformer_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_gas_perturbation_sensitivity import (
    load_profile as load_rrtmg_profile,
    run_rrtmg_spectral,
)
from plot_heating_rate_profiles import load_era5_temperatures, load_profile
from plot_sensitivity import BAND_EDGES, coordinate_edges


def main():
    parser = argparse.ArgumentParser(
        description="Compare temperature and cached heating-rate predictions."
    )
    parser.add_argument("--fnn_checkpoint", type=Path, required=True)
    parser.add_argument("--transformer_checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument(
        "--era5_dir", type=Path, default=Path("data/era5_6hr_2.5")
    )
    parser.add_argument(
        "--upper_profile", type=Path, default=Path("data_qtqo3_123lvl.nc")
    )
    parser.add_argument("--rrtmg", type=Path, default=Path("rrtmg_lw"))
    parser.add_argument(
        "--output_dir", type=Path, default=Path("results/model_profile_comparison")
    )
    args = parser.parse_args()

    level, truth, climatology, fnn, latitude, longitude = load_profile(
        args.fnn_checkpoint, args.latitude, args.longitude, args.time
    )
    transformer_level, _, _, transformer, transformer_lat, transformer_lon = (
        load_profile(
            args.transformer_checkpoint, args.latitude, args.longitude, args.time
        )
    )
    if (
        not np.array_equal(level, transformer_level)
        or latitude != transformer_lat
        or longitude != transformer_lon
    ):
        raise ValueError("FNN and Transformer profiles use different grids")

    temperature_level, temperature, _, _ = load_era5_temperatures(
        args.era5_dir, latitude, longitude, args.time
    )
    rrtmg_profile = load_rrtmg_profile(
        args.era5_dir, args.time, latitude, longitude
    )
    spectral_heating_rate = run_rrtmg_spectral(
        rrtmg_profile,
        args.upper_profile,
        args.rrtmg,
    )[3]
    if spectral_heating_rate.shape[1] != len(level):
        raise ValueError("RRTMG spectral Htr uses different pressure levels")

    plt.rcParams.update({"font.size": 24})
    figure, axes = plt.subplots(
        1, 3, figsize=(18, 8), sharey=True, constrained_layout=True
    )
    axes[0].plot(temperature, temperature_level, color="green")
    axes[0].set_xlabel("Temperature [K]")
    axes[0].set_ylabel("Pressure level [hPa]")
    axes[0].set_title("ERA5 temperature")

    image = axes[1].pcolormesh(
        BAND_EDGES,
        coordinate_edges(level),
        spectral_heating_rate.T,
        shading="flat",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
    )
    axes[1].set_xlabel("Wavenumber [cm⁻¹]")
    axes[1].set_title("RRTMG spectral Htr")
    figure.colorbar(
        image, ax=axes[1], label="Htr [K day⁻¹]", extend="both"
    )

    axes[2].plot(fnn, level, label="FNN")
    axes[2].plot(transformer, level, label="Transformer")
    axes[2].plot(climatology, level, label="Climatology")
    axes[2].plot(truth, level, linestyle="--", color="black", label="RRTMG")
    axes[2].axvline(0, color="0.6", linewidth=0.8)
    axes[2].set_xlabel("Htr [K day⁻¹]")
    axes[2].set_title("Predicted Htr profiles")
    axes[2].legend()

    for axis in axes:
        axis.set_yscale("log")
        axis.set_ylim(1000, 1)
        axis.grid(alpha=0.3)
    figure.suptitle(f"lat={latitude:g}°, lon={longitude:g}°; {args.time}")

    timestamp = args.time.replace(":", "")
    output = args.output_dir / (
        f"{args.fnn_checkpoint.stem}_vs_{args.transformer_checkpoint.stem}_"
        f"{timestamp}_lat{latitude:+.2f}_lon{longitude:+.2f}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
