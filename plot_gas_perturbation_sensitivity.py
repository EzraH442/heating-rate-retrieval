# python plot_gas_perturbation_sensitivity.py --checkpoint checkpoints/fnn_128x128_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr

from data_generation.rrtmg_lw_input import (
    RRTMG_LW_INPUT,
    load_upper_profile,
    patch_upper_layers,
)
from data_generation.rrtmg_output import (
    read_rrtmg_gpoint_output,
    read_rrtmg_output,
    read_rrtmg_spectral_output,
)
from data_generation.rrtmg_util import column_amounts, prepare_era5_profile
from models import model_from_checkpoint
from plot_sensitivity import BAND_EDGES


def load_profile(input_dir, timestamp, latitude, longitude):
    timestamp = np.datetime64(timestamp)
    month = np.datetime_as_string(timestamp, unit="M")
    datasets = []
    for variable in ("o3", "q", "t", "sp", "skt", "t2m"):
        datasets.append(xr.open_dataset(input_dir / variable / f"{month}.nc"))
    try:
        data = xr.merge(datasets)
        if "valid_time" in data.dims:
            if "time" in data:
                data = data.drop_vars("time")
            data = data.rename({"valid_time": "time"})
        if "pressure_level" in data.dims:
            data = data.rename({"pressure_level": "level"})
        if "expver" in data:
            data = data.drop_vars("expver")
        data = data.sortby("level", ascending=False)
        time_index = data.indexes["time"].get_indexer([timestamp])[0]
        if time_index < 0:
            raise ValueError(f"{timestamp} is not present in the ERA5 data")
        latitude_index = abs(data.latitude.values - latitude).argmin()
        longitude_index = abs(data.longitude.values - longitude).argmin()
        return data.isel(
            time=time_index,
            latitude=latitude_index,
            longitude=longitude_index,
        ).load()
    finally:
        for dataset in datasets:
            dataset.close()


def _run_rrtmg(
    profile,
    upper_profile_path,
    executable,
    co2_factor=1.0,
    h2o_factor=1.0,
    spectral=False,
):
    upper_profile_path = Path(upper_profile_path)
    executable = Path(executable)
    upper = load_upper_profile(upper_profile_path)
    pave, tave, p0, t0, p1, t1, mixing_ratios = prepare_era5_profile(
        profile, profile.sp.item(), profile.t2m.item()
    )
    pave, tave, p1, t1, mixing_ratios = patch_upper_layers(
        pave, tave, p1, t1, mixing_ratios, *upper
    )
    mixing_ratios[0] *= h2o_factor
    mixing_ratios[1] *= co2_factor
    wkl, wbroadl = column_amounts(np.r_[p0, p1], mixing_ratios)
    builder = RRTMG_LW_INPUT(
        cxid=f"lat={profile.latitude.item():.2f}, lon={profile.longitude.item():.2f}",
        iaer=0,
        iatm=0,
        ixsect=0,
        numangs=0,
        iout=99,
        idrv=0,
        imca=0,
        icld=0,
        tbound=profile.skt.item(),
        iemis=1,
        ireflect=0,
        semiss=np.array([0.98]),
    )
    builder.set_fields_rrtatm0(
        iform=0,
        nlayrs=len(pave),
        ixmols=7,
        nmol=7,
        pave=pave,
        tave=tave,
        pz0=p0,
        pz1=p1,
        tz0=t0,
        tz1=t1,
        wkl=wkl,
        wbroadl=wbroadl,
    )
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        with open(directory / "INPUT_RRTM", "wt") as stream:
            builder.write(stream)
        subprocess.run(
            [str(executable.resolve())],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        )
        with open(directory / "OUTPUT_RRTM") as stream:
            if spectral:
                bands, heating_rate, spectral_heating_rate = (
                    read_rrtmg_spectral_output(stream, len(pave), 16)
                )
            else:
                bands, heating_rate = read_rrtmg_output(stream, len(pave), 16)
        gpoint_path = directory / "OUTPUT_GPOINT"
        if gpoint_path.exists():
            with open(gpoint_path) as stream:
                gpoints = read_rrtmg_gpoint_output(stream).astype(np.float32)
        else:
            gpoints = None
    full_heating_rate = np.full(profile.sizes["level"] + len(upper[0]), np.nan)
    first_level = profile.sizes["level"] - (len(pave) - len(upper[0]))
    full_heating_rate[first_level : first_level + len(heating_rate)] = heating_rate
    result = bands.astype(np.float32), gpoints, full_heating_rate.astype(np.float32)
    if not spectral:
        return result
    full_spectral_heating_rate = np.full((16, len(full_heating_rate)), np.nan)
    full_spectral_heating_rate[
        :, first_level : first_level + len(heating_rate)
    ] = spectral_heating_rate
    return result + (full_spectral_heating_rate.astype(np.float32),)


def run_rrtmg(
    profile,
    upper_profile_path,
    executable,
    co2_factor=1.0,
    h2o_factor=1.0,
):
    return _run_rrtmg(
        profile, upper_profile_path, executable, co2_factor, h2o_factor
    )


def run_rrtmg_spectral(
    profile,
    upper_profile_path,
    executable,
    co2_factor=1.0,
    h2o_factor=1.0,
):
    return _run_rrtmg(
        profile,
        upper_profile_path,
        executable,
        co2_factor,
        h2o_factor,
        spectral=True,
    )


def predict(model, checkpoint, bands, gpoints, device):
    if checkpoint.get("input_variable") == "gpoints":
        if gpoints is None:
            raise FileNotFoundError(
                "RRTMG did not write OUTPUT_GPOINT; use the patched g-point executable"
            )
        fluxes = gpoints
    else:
        fluxes = bands
    included_indices = checkpoint.get(
        "included_indices", checkpoint.get("included_bands")
    )
    excluded_band = checkpoint.get("excluded_band")
    if included_indices is not None:
        fluxes = fluxes[included_indices]
    elif excluded_band is not None:
        fluxes = np.delete(fluxes, excluded_band - 1)
    normalized = (
        torch.as_tensor(fluxes, device=device)
        - torch.as_tensor(checkpoint["flux_mean"], device=device)
    ) / torch.as_tensor(checkpoint["flux_std"], device=device)
    with torch.no_grad():
        prediction = model(normalized.unsqueeze(0)).reshape(-1)
    return (
        prediction * torch.as_tensor(checkpoint["htr_std"], device=device)
        + torch.as_tensor(checkpoint["htr_mean"], device=device)
    ).cpu().numpy()


def default_output(checkpoint, timestamp, latitude, longitude):
    timestamp = str(timestamp).replace(":", "")
    return Path("results/gas_perturbation_sensitivity") / (
        f"{checkpoint.stem}_{timestamp}_lat{latitude:+.2f}_lon{longitude:+.2f}.png"
    )


def perturbation_outputs(output):
    return {
        gas: output.with_stem(f"{output.stem}_{gas}") for gas in ("co2", "h2o")
    }


def spectral_flux_outputs(output):
    return {
        gas: output.with_stem(f"{output.stem}_{gas}_spectral_flux")
        for gas in ("co2", "h2o")
    }


def spectral_flux_comparison_outputs(output):
    return {
        gas: output.with_stem(f"{output.stem}_{gas}_spectral_flux_comparison")
        for gas in ("co2", "h2o")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--input_dir", type=Path, default=Path("data/era5_6hr_2.5"))
    parser.add_argument("--upper_profile", type=Path, default=Path("data_qtqo3_123lvl.nc"))
    parser.add_argument("--rrtmg", type=Path, default=Path("rrtmg_lw"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    profile = load_profile(args.input_dir, args.time, args.latitude, args.longitude)
    baseline = run_rrtmg(profile, args.upper_profile, args.rrtmg)
    doubled_co2 = run_rrtmg(
        profile, args.upper_profile, args.rrtmg, co2_factor=2.0
    )
    increased_h2o = run_rrtmg(
        profile, args.upper_profile, args.rrtmg, h2o_factor=1.01
    )
    baseline_htr = predict(model, checkpoint, *baseline[:2], device)
    co2_change = predict(model, checkpoint, *doubled_co2[:2], device) - baseline_htr
    h2o_change = predict(model, checkpoint, *increased_h2o[:2], device) - baseline_htr
    rrtmg_co2_change = doubled_co2[2] - baseline[2]
    rrtmg_h2o_change = increased_h2o[2] - baseline[2]
    upper_levels = load_upper_profile(args.upper_profile)[0]
    levels = np.r_[profile.level.values, upper_levels]
    if len(levels) != len(baseline_htr):
        raise ValueError(
            f"Profile has {len(levels)} levels but checkpoint predicts {len(baseline_htr)}"
        )

    latitude = float(profile.latitude)
    longitude = float(profile.longitude)
    output = args.output or default_output(
        args.checkpoint, args.time, latitude, longitude
    )
    outputs = perturbation_outputs(output)
    flux_outputs = spectral_flux_outputs(output)
    comparison_outputs = spectral_flux_comparison_outputs(output)
    for gas, nn_change, rrtmg_change, perturbed_flux, title in (
        (
            "co2",
            co2_change,
            rrtmg_co2_change,
            doubled_co2[0],
            "2× CO₂",
        ),
        (
            "h2o",
            h2o_change,
            rrtmg_h2o_change,
            increased_h2o[0],
            "+1% H₂O",
        ),
    ):
        figure, axis = plt.subplots(figsize=(7, 8), constrained_layout=True)
        line = axis.plot(nn_change, levels, label="NN")[0]
        axis.plot(
            rrtmg_change,
            levels,
            "--",
            color=line.get_color(),
            label="RRTMG ground truth",
        )
        axis.axvline(0, color="0.6", linewidth=0.8)
        axis.set(
            xlabel=r"$\Delta$ Htr (°C/day)",
            ylabel="pressure (hPa)",
            title=f"{title}: lat={latitude:g}°, lon={longitude:g}°\n{args.time}",
        )
        axis.set_yscale("log")
        axis.set_ylim(1000, 1)
        axis.grid(alpha=0.3)
        axis.legend()
        outputs[gas].parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(outputs[gas], dpi=200)
        plt.close(figure)
        print(outputs[gas])

        figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
        axis.stairs(perturbed_flux - baseline[0], BAND_EDGES)
        axis.axhline(0, color="0.6", linewidth=0.8)
        axis.set(
            xlabel="Wavenumber (cm⁻¹)",
            ylabel=r"$\Delta$ R (W m⁻²)",
            title=f"{title}: lat={latitude:g}°, lon={longitude:g}°\n{args.time}",
        )
        axis.grid(alpha=0.3)
        figure.savefig(flux_outputs[gas], dpi=200)
        plt.close(figure)
        print(flux_outputs[gas])

        figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
        axis.stairs(baseline[0], BAND_EDGES, label="Original")
        axis.stairs(perturbed_flux, BAND_EDGES, label=title)
        axis.set(
            xlabel="Wavenumber (cm⁻¹)",
            ylabel=r"R (W m⁻²)",
            title=f"{title}: lat={latitude:g}°, lon={longitude:g}°\n{args.time}",
        )
        axis.grid(alpha=0.3)
        axis.legend()
        figure.savefig(comparison_outputs[gas], dpi=200)
        plt.close(figure)
        print(comparison_outputs[gas])


if __name__ == "__main__":
    main()
