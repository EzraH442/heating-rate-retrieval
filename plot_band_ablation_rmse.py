# python plot_band_ablation_rmse.py --device cuda

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
import xarray as xr
from tap import Tap
from tqdm import tqdm

from models import FNN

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
    batch_size: int = 8192
    device: Literal["cpu", "cuda"] = "cuda"
    output: Path = Path("band_ablation_rmse.png")


def load_model(path: Path, excluded_band: int | None, device: str):
    if not path.exists():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["model_name"] != "fnn":
        raise ValueError(f"Expected an FNN checkpoint, got {checkpoint['model_name']!r}")
    if checkpoint.get("input_variable", "toa_flux_lw") != "toa_flux_lw":
        raise ValueError(f"{path} was not trained on band fluxes")
    if checkpoint.get("excluded_band") != excluded_band:
        raise ValueError(
            f"{path} excludes {checkpoint.get('excluded_band')!r}, "
            f"expected {excluded_band!r}"
        )

    model = FNN(
        checkpoint["num_bands"],
        [*checkpoint.get("hidden_layers", [128, 128]), checkpoint["num_levels"]],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    normalization = {
        name: torch.as_tensor(checkpoint[name], device=device)
        for name in ("flux_mean", "flux_std", "htr_mean", "htr_std")
    }
    return model, normalization


def accumulate(squared_error, count, row, predictions, targets):
    valid = torch.isfinite(targets)
    errors = torch.where(valid, predictions - targets, 0)
    squared_error[row] += errors.square().sum(dim=0, dtype=torch.float64)
    count[row] += valid.sum(dim=0)


def extreme_profiles(targets, threshold=99):
    indices = np.flatnonzero(np.any(np.abs(targets) > threshold, axis=1))
    profiles = targets[indices]
    maxima = np.take_along_axis(
        profiles, np.nanargmax(np.abs(profiles), axis=1)[:, None], axis=1
    )[:, 0]
    return indices, maxima


def main():
    args = Parser().parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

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
    loaded = [
        load_model(path, None if index == 0 else index, args.device)
        for index, path in enumerate(checkpoint_paths)
    ]

    data_path = args.data_dir / f"data_{args.test_year}.nc"
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    with xr.open_dataset(data_path) as dataset:
        levels = dataset.level.values
        squared_error = torch.zeros(
            (17, len(levels)), dtype=torch.float64, device=args.device
        )
        count = torch.zeros(
            (17, len(levels)), dtype=torch.int64, device=args.device
        )
        nlon = dataset.sizes["longitude"]
        samples_per_time = dataset.sizes["latitude"] * nlon
        total_samples = dataset.sizes["time"] * samples_per_time
        extreme_records = []

        with torch.no_grad(), tqdm(
            total=total_samples, desc=f"validate {args.test_year}", unit="sample"
        ) as progress:
            for time_index in range(dataset.sizes["time"]):
                fluxes = dataset.toa_flux_lw.isel(time=time_index).transpose(
                    "latitude", "longitude", "band"
                ).values.reshape(-1, dataset.sizes["band"])
                targets = dataset.htr_lw.isel(time=time_index).transpose(
                    "latitude", "longitude", "level"
                ).values.reshape(-1, len(levels))
                extreme_indices, extreme_maxima = extreme_profiles(targets)
                extreme_records.extend(
                    (time_index, index, maximum)
                    for index, maximum in zip(extreme_indices, extreme_maxima)
                )

                for start in range(0, samples_per_time, args.batch_size):
                    end = start + args.batch_size
                    batch_fluxes = torch.as_tensor(
                        fluxes[start:end], dtype=torch.float32, device=args.device
                    )
                    batch_targets = torch.as_tensor(
                        targets[start:end], dtype=torch.float32, device=args.device
                    )
                    for row, (model, normalization) in enumerate(loaded):
                        model_fluxes = (
                            batch_fluxes
                            if row == 0
                            else torch.cat(
                                (batch_fluxes[:, : row - 1], batch_fluxes[:, row:]),
                                dim=1,
                            )
                        )
                        normalized = (
                            model_fluxes - normalization["flux_mean"]
                        ) / normalization["flux_std"]
                        predictions = model(normalized)
                        predictions = (
                            predictions * normalization["htr_std"]
                            + normalization["htr_mean"]
                        )
                        accumulate(
                            squared_error, count, row, predictions, batch_targets
                        )
                    progress.update(len(batch_fluxes))

    rmse = torch.sqrt(squared_error / count).cpu().numpy()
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
