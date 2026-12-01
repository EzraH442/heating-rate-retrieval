# python evaluate_model.py --checkpoint checkpoints/fnn_128x128_best.pt

import os
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from tap import Tap
from tqdm import tqdm

from models import model_from_checkpoint
from train import load_data


class Parser(Tap):
    checkpoint: Path
    data_dir: Path = Path("data/preprocessed")
    train_year: int = 2013
    test_year: int = 2014
    batch_size: int = 4096
    recompute: bool = False


def prediction_path(checkpoint, year):
    return (
        Path.home()
        / "links"
        / "scratch"
        / f"{checkpoint.stem}_{year}_predictions.npy"
    )


def prediction_shape(dataset):
    return (
        dataset.sizes["time"]
        * dataset.sizes["latitude"]
        * dataset.sizes["longitude"],
        dataset.sizes["level"],
    )


def cached_predictions(path, shape, sources):
    if not path.exists():
        return None
    predictions = np.load(path, mmap_mode="r")
    if (
        predictions.shape != shape
        or predictions.dtype != np.float32
        or path.stat().st_mtime_ns
        <= max(source.stat().st_mtime_ns for source in sources)
    ):
        return None
    return predictions


def mark_current(path, sources):
    timestamp = max(source.stat().st_mtime_ns for source in sources) + 1_000_000_000
    os.utime(path, ns=(timestamp, timestamp))


def load_predictions(checkpoint, data_path, shape):
    path = prediction_path(checkpoint, int(data_path.stem.removeprefix("data_")))
    predictions = cached_predictions(path, shape, (checkpoint, data_path))
    if predictions is None:
        raise FileNotFoundError(
            f"Missing or stale predictions at {path}; run evaluate_model.py first"
        )
    return predictions


def load_targets(data_path, shape):
    scratch = Path.home() / "links" / "scratch"
    year = data_path.stem.removeprefix("data_")
    paths = [scratch / f"{year}_htr_lw.npy", *scratch.glob(f"{year}_*_htr_lw.npy")]
    for path in paths:
        targets = cached_predictions(path, shape, (data_path,))
        if targets is not None:
            return targets

    path = paths[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    targets = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=shape
    )
    position = 0
    with xr.open_dataset(data_path) as dataset:
        for start in tqdm(
            range(0, dataset.sizes["time"], 16), desc=f"stage {year} targets"
        ):
            values = dataset.htr_lw.isel(time=slice(start, start + 16)).transpose(
                "time", "latitude", "longitude", "level"
            ).values.reshape(-1, shape[1])
            targets[position : position + len(values)] = values
            position += len(values)
    targets.flush()
    del targets
    os.replace(temporary, path)
    mark_current(path, (data_path,))
    return np.load(path, mmap_mode="r")


def evaluate_year(
    model,
    checkpoint,
    inputs,
    shape,
    batch_size,
    device,
    output,
    excluded_band=None,
    included_indices=None,
):
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp.npy")
    predictions = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=shape
    )
    flux_mean = torch.as_tensor(checkpoint["flux_mean"], device=device)
    flux_std = torch.as_tensor(checkpoint["flux_std"], device=device)
    htr_mean = torch.as_tensor(checkpoint["htr_mean"], device=device)
    htr_std = torch.as_tensor(checkpoint["htr_std"], device=device)
    with torch.no_grad():
        for start in tqdm(range(0, len(inputs), batch_size), desc=output.stem):
            end = min(start + batch_size, len(inputs))
            batch = np.asarray(inputs[start:end])
            if included_indices is not None:
                batch = batch[:, included_indices]
            elif excluded_band is not None:
                batch = np.delete(batch, excluded_band - 1, axis=1)
            valid = np.isfinite(batch).all(axis=1)
            result = np.full((len(batch), shape[1]), np.nan, dtype=np.float32)
            if valid.any():
                normalized = (
                    torch.as_tensor(batch[valid], device=device) - flux_mean
                ) / flux_std
                result[valid] = (
                    model(normalized).squeeze(-1) * htr_std + htr_mean
                ).cpu().numpy()
            predictions[start:end] = result
    predictions.flush()
    del predictions
    os.replace(temporary, output)


def main():
    args = Parser().parse_args()
    if args.train_year == args.test_year:
        raise ValueError("Training and testing years must differ")
    years = (args.train_year, args.test_year)
    data_paths = {year: args.data_dir / f"data_{year}.nc" for year in years}
    shapes = {}
    pending = []
    for year, data_path in data_paths.items():
        with xr.open_dataset(data_path) as dataset:
            shapes[year] = prediction_shape(dataset)
        output = prediction_path(args.checkpoint, year)
        if not args.recompute and cached_predictions(
            output, shapes[year], (args.checkpoint, data_path)
        ) is not None:
            print(f"Loading {output}")
        else:
            pending.append(year)
    if not pending:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    staged = load_data(
        args.data_dir,
        args.train_year,
        args.test_year,
        checkpoint.get("input_variable", "toa_flux_lw"),
    )

    staged_inputs = {args.train_year: staged[0], args.test_year: staged[2]}
    for year in pending:
        inputs = staged_inputs[year]
        data_path = data_paths[year]
        shape = shapes[year]
        output = prediction_path(args.checkpoint, year)
        output.parent.mkdir(parents=True, exist_ok=True)
        evaluate_year(
            model,
            checkpoint,
            inputs,
            shape,
            args.batch_size,
            device,
            output,
            checkpoint.get("excluded_band"),
            checkpoint.get("included_indices", checkpoint.get("included_bands")),
        )
        mark_current(output, (args.checkpoint, data_path))
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
