# python plot_sensitivity.py --checkpoint checkpoints/fnn_128x128_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from matplotlib.colors import BoundaryNorm

from models import model_from_checkpoint


BAND_EDGES = np.array(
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
GPOINTS_PER_BAND = np.array(
    [10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2]
)
SENSITIVITY_LEVELS = np.array(
    [0, 0.5, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 400]
) * 1e-1
SENSITIVITY_BOUNDARIES = np.r_[
    -SENSITIVITY_LEVELS[:0:-1], SENSITIVITY_LEVELS
]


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


def gpoint_edges():
    pieces = [
        np.linspace(lower, upper, count + 1)[:-1]
        for lower, upper, count in zip(
            BAND_EDGES[:-1], BAND_EDGES[1:], GPOINTS_PER_BAND
        )
    ]
    return np.r_[np.concatenate(pieces), BAND_EDGES[-1]]


def spectral_grid(sensitivity, input_variable, excluded_band, included_indices=None):
    if input_variable == "gpoints" and included_indices is None:
        return gpoint_edges(), sensitivity
    if excluded_band is None and included_indices is None:
        return BAND_EDGES, sensitivity
    size = 140 if input_variable == "gpoints" else 16
    expanded = np.full((sensitivity.shape[0], size), np.nan)
    indices = (
        included_indices
        if included_indices is not None
        else np.flatnonzero(np.arange(16) != excluded_band - 1)
    )
    expanded[:, indices] = sensitivity
    return (gpoint_edges() if input_variable == "gpoints" else BAND_EDGES), expanded


def load_input(data_dir, checkpoint, latitude, longitude, timestamp):
    timestamp = np.datetime64(timestamp)
    year = int(np.datetime_as_string(timestamp, unit="Y"))
    path = data_dir / f"data_{year}.nc"
    with xr.open_dataset(path) as data:
        time_index = data.indexes["time"].get_indexer([timestamp])[0]
        if time_index < 0:
            raise ValueError(f"{timestamp} is not present in {path}")
        latitude_index = abs(data.latitude.values - latitude).argmin()
        longitude_index = abs(data.longitude.values - longitude).argmin()
        variable = checkpoint.get("input_variable", "toa_flux_lw")
        dimension = "gpoint" if variable == "gpoints" else "band"
        inputs = data[variable].isel(
            time=time_index,
            latitude=latitude_index,
            longitude=longitude_index,
        ).transpose(dimension).values
        included_indices = checkpoint.get(
            "included_indices", checkpoint.get("included_bands")
        )
        excluded_band = checkpoint.get("excluded_band")
        if included_indices is not None:
            inputs = inputs[included_indices]
        elif excluded_band is not None:
            inputs = np.delete(inputs, excluded_band - 1)
        return (
            inputs.astype(np.float32),
            data.level.values,
            float(data.latitude.values[latitude_index]),
            float(data.longitude.values[longitude_index]),
        )


def model_sensitivity(model, checkpoint, inputs, device):
    flux_mean = torch.as_tensor(checkpoint["flux_mean"], device=device)
    flux_std = torch.as_tensor(checkpoint["flux_std"], device=device)
    htr_mean = torch.as_tensor(checkpoint["htr_mean"], device=device)
    htr_std = torch.as_tensor(checkpoint["htr_std"], device=device)
    inputs = torch.as_tensor(inputs, device=device).requires_grad_(True)

    def predict(raw_inputs):
        normalized = (raw_inputs - flux_mean) / flux_std
        return (
            model(normalized.unsqueeze(0)).squeeze(0).squeeze(-1) * htr_std
            + htr_mean
        )

    return torch.autograd.functional.jacobian(predict, inputs).detach().cpu().numpy()


def default_output(checkpoint, timestamp, latitude, longitude):
    timestamp = str(timestamp).replace(":", "")
    return Path("results/sensitivity") / (
        f"{checkpoint.stem}_{timestamp}_lat{latitude:+.2f}_lon{longitude:+.2f}.png"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot model Htr sensitivity to TOA spectral fluxes."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/preprocessed"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 24})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    inputs, levels, latitude, longitude = load_input(
        args.data_dir,
        checkpoint,
        args.latitude,
        args.longitude,
        args.time,
    )
    if len(inputs) != checkpoint["num_bands"]:
        raise ValueError(
            f"Checkpoint expects {checkpoint['num_bands']} inputs, got {len(inputs)}"
        )
    sensitivity = model_sensitivity(model, checkpoint, inputs, device)
    edges, sensitivity = spectral_grid(
        sensitivity,
        checkpoint.get("input_variable", "toa_flux_lw"),
        checkpoint.get("excluded_band"),
        checkpoint.get("included_indices", checkpoint.get("included_bands")),
    )

    figure, axis = plt.subplots(figsize=(12, 8), constrained_layout=True)
    cmap = plt.get_cmap("RdBu_r")
    image = axis.pcolormesh(
        edges,
        coordinate_edges(levels),
        sensitivity,
        cmap=cmap,
        norm=BoundaryNorm(SENSITIVITY_BOUNDARIES, cmap.N, extend="both"),
        shading="flat",
    )
    axis.set(xlabel="Wavenumber [cm⁻¹]", ylabel="Pressure level [hPa]")
    axis.set_title(
        f"Htr sensitivity at lat={latitude:g}°, lon={longitude:g}°\n"
        f"{args.time}"
    )
    axis.set_yscale("log")
    axis.set_ylim(np.max(levels), np.min(levels))
    figure.colorbar(
        image,
        ax=axis,
        label="∂Htr/∂TOA flux [K day⁻¹ m² W⁻¹]",
        ticks=SENSITIVITY_BOUNDARIES,
        extend="both",
    )
    output = args.output or default_output(
        args.checkpoint, args.time, latitude, longitude
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
