# python compare_co2_sensitivity.py --fnn_checkpoint checkpoints/fnn_128x128_best.pt \
#   --transformer_checkpoint checkpoints/transformer_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data_generation.rrtmg_lw_input import load_upper_profile
from models import model_from_checkpoint
from plot_gas_perturbation_sensitivity import (
    load_profile,
    predict,
    run_rrtmg_spectral,
)
from plot_sensitivity import BAND_EDGES, coordinate_edges


def default_output(fnn_checkpoint, transformer_checkpoint, timestamp, latitude, longitude):
    timestamp = str(timestamp).replace(":", "")
    return Path("results/co2_sensitivity_comparison") / (
        f"{fnn_checkpoint.stem}_vs_{transformer_checkpoint.stem}_{timestamp}_"
        f"lat{latitude:+.2f}_lon{longitude:+.2f}.png"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fnn_checkpoint", type=Path, required=True)
    parser.add_argument("--transformer_checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--input_dir", type=Path, default=Path("data/era5_6hr_2.5"))
    parser.add_argument("--upper_profile", type=Path, default=Path("data_qtqo3_123lvl.nc"))
    parser.add_argument("--rrtmg", type=Path, default=Path("rrtmg_lw"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 24})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoints = {
        "FNN": torch.load(
            args.fnn_checkpoint, map_location=device, weights_only=False
        ),
        "Transformer": torch.load(
            args.transformer_checkpoint, map_location=device, weights_only=False
        ),
    }
    if checkpoints["FNN"]["model_name"] != "fnn":
        raise ValueError("--fnn_checkpoint must contain an FNN")
    if checkpoints["Transformer"]["model_name"] != "transformer":
        raise ValueError("--transformer_checkpoint must contain a Transformer")
    if checkpoints["FNN"].get("input_variable", "toa_flux_lw") != checkpoints[
        "Transformer"
    ].get("input_variable", "toa_flux_lw"):
        raise ValueError("FNN and Transformer checkpoints must use the same input variable")
    models = {}
    for name, checkpoint in checkpoints.items():
        model = model_from_checkpoint(checkpoint).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        models[name] = model

    profile = load_profile(args.input_dir, args.time, args.latitude, args.longitude)
    baseline = run_rrtmg_spectral(profile, args.upper_profile, args.rrtmg)
    doubled_co2 = run_rrtmg_spectral(
        profile, args.upper_profile, args.rrtmg, co2_factor=2
    )
    changes = {
        name: predict(model, checkpoints[name], *doubled_co2[:2], device)
        - predict(model, checkpoints[name], *baseline[:2], device)
        for name, model in models.items()
    }
    rrtmg_change = doubled_co2[2] - baseline[2]
    spectral_change = doubled_co2[3] - baseline[3]
    levels = np.r_[
        profile.level.values, load_upper_profile(args.upper_profile)[0]
    ]
    if any(len(change) != len(levels) for change in changes.values()):
        raise ValueError("Checkpoint output levels do not match the profile levels")
    if spectral_change.shape != (16, len(levels)):
        raise ValueError("RRTMG spectral Htr does not match the profile levels")

    latitude = float(profile.latitude)
    longitude = float(profile.longitude)
    output = args.output or default_output(
        args.fnn_checkpoint,
        args.transformer_checkpoint,
        args.time,
        latitude,
        longitude,
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(16, 8), sharey=True, constrained_layout=True
    )
    limit = np.nanmax(np.abs(spectral_change)) or 1
    image = axes[0].pcolormesh(
        BAND_EDGES,
        coordinate_edges(levels),
        spectral_change.T,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        shading="flat",
    )
    axes[0].set(
        xlabel="Wavenumber [cm⁻¹]",
        ylabel="Pressure [hPa]",
        title="RRTMG spectral ΔHtr",
    )
    figure.colorbar(image, ax=axes[0], label="ΔHtr [K day⁻¹]")

    for name, change in changes.items():
        axes[1].plot(change, levels, label=name)
    axes[1].plot(rrtmg_change, levels, "--", color="black", label="RRTMG")
    axes[1].axvline(0, color="0.6", linewidth=0.8)
    axes[1].set(xlabel="ΔHtr for 2× CO₂ [K day⁻¹]", title="Profile change")
    for axis in axes:
        axis.set_yscale("log")
        axis.set_ylim(1000, 1)
        axis.grid(alpha=0.3)
    axes[1].legend()
    figure.suptitle(f"lat={latitude:g}°, lon={longitude:g}°; {args.time}")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
