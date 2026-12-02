# Train on band fluxes:
# python train.py --model fnn --epochs 1 --train_year 2013 --test_year 2014
# python train.py --model transformer --epochs 1 --train_year 2013 --test_year 2014
# python train.py --model control_fnn --epochs 1 --train_year 2013 --test_year 2014
# python train.py --model cross_attention --epochs 1 --train_year 2013 --test_year 2014

# Train on g-points:
# python train.py --model fnn --input_variable gpoints --epochs 100 --train_year 2013 --test_year 2014
# python train.py --model transformer --input_variable gpoints --epochs 100 --train_year 2013 --test_year 2014
#
# Train both models without one band (example: band 5):
# ./train_without_band.sh 5 --epochs 100 --train_year 2013 --test_year 2014
#
# Train without bands centered above 2000 cm-1:
# python train.py --model fnn --max_wavenumber 2000 --epochs 100 --train_year 2013 --test_year 2014
# python train.py --model transformer --max_wavenumber 2000 --epochs 100 --train_year 2013 --test_year 2014
# python train.py --model fnn --input_variable gpoints --max_wavenumber 2000 --epochs 100 --train_year 2013 --test_year 2014
# python train.py --model transformer --input_variable gpoints --max_wavenumber 2000 --epochs 100 --train_year 2013 --test_year 2014
# Add --log_pressure_embeddings to either Transformer-family model command to use fixed log-pressure embeddings.
# Add --weight_decay 0.01 to train with AdamW regularization.

import os
from pathlib import Path
from typing import Literal

import numpy as np
from comet_ml import Experiment
import torch
import xarray as xr
from tap import Tap
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import CrossAttentionModel, ControlFNN, FNN, TransformerModel

BAND_EDGES = np.array(
    [10, 350, 500, 630, 700, 820, 980, 1080, 1180, 1390, 1480, 1800, 2080, 2250, 2380, 2600, 3250]
)
GPOINTS_PER_BAND = np.array(
    [10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2]
)


def spectral_centers(input_variable):
    if input_variable == "toa_flux_lw":
        return (BAND_EDGES[:-1] + BAND_EDGES[1:]) / 2
    return np.concatenate(
        [
            (edges[:-1] + edges[1:]) / 2
            for edges in (
                np.linspace(lower, upper, count + 1)
                for lower, upper, count in zip(
                    BAND_EDGES[:-1], BAND_EDGES[1:], GPOINTS_PER_BAND
                )
            )
        ]
    )


class Parser(Tap):
    data_dir: Path = Path("data/preprocessed")
    model: Literal["fnn", "control_fnn", "transformer", "cross_attention"] = "transformer"
    input_variable: Literal["toa_flux_lw", "gpoints"] = "toa_flux_lw"
    excluded_band: int | None = None
    max_wavenumber: float | None = None
    log_pressure_embeddings: bool = False
    epochs: int = 1
    batch_size: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    workers: int = 0
    seed: int = 0
    train_year: int = 2013
    test_year: int = 2014
    hidden_layers: list[int] = [128, 128]
    checkpoint_dir: Path = Path("checkpoints")
    resume: Path | None = None
    comet_project: str = "heating-rate-retrieval"


class RRTMGDataset(Dataset):
    def __init__(self, fluxes, heating_rates, flux_mean, flux_std, htr_mean, htr_std):
        self.fluxes = fluxes
        self.heating_rates = heating_rates
        self.flux_mean = torch.from_numpy(flux_mean)
        self.flux_std = torch.from_numpy(flux_std)
        self.htr_mean = torch.from_numpy(htr_mean)
        self.htr_std = torch.from_numpy(htr_std)

        invalid_targets = sum(
            np.count_nonzero(~np.isfinite(heating_rates[start : start + 8192]))
            for start in range(0, len(heating_rates), 8192)
        )
        print("invalid targets:", invalid_targets)
        print("invalid means:", np.flatnonzero(~np.isfinite(htr_mean)))
        print("invalid stds:", np.flatnonzero(~np.isfinite(htr_std)))


    def __len__(self):
        return len(self.fluxes)

    def __getitem__(self, index):
        fluxes = torch.from_numpy(self.fluxes[index])
        heating_rates = torch.from_numpy(self.heating_rates[index])
        return (
            (fluxes - self.flux_mean) / self.flux_std,
            (heating_rates - self.htr_mean) / self.htr_std,
        )


def load_data(
    data_dir: Path,
    train_year: int,
    test_year: int,
    input_variable: str = "toa_flux_lw",
    excluded_band: int | None = None,
    max_wavenumber: float | None = None,
):
    if train_year == test_year:
        raise ValueError("Training and testing years must differ")
    if excluded_band is not None and input_variable != "toa_flux_lw":
        raise ValueError("--excluded_band only applies to band fluxes")
    if excluded_band is not None and max_wavenumber is not None:
        raise ValueError("Use either --excluded_band or --max_wavenumber, not both")

    included_indices = None
    if max_wavenumber is not None:
        included_indices = np.flatnonzero(
            spectral_centers(input_variable) <= max_wavenumber
        )
        if not len(included_indices):
            raise ValueError("--max_wavenumber excludes every spectral input")

    input_dimension = "gpoint" if input_variable == "gpoints" else "band"

    def select_inputs(dataset):
        inputs = dataset[input_variable]
        if included_indices is not None:
            inputs = inputs.isel({input_dimension: included_indices})
        elif excluded_band is not None:
            if not 1 <= excluded_band <= dataset.sizes["band"]:
                raise ValueError(
                    f"Band {excluded_band} is outside 1-{dataset.sizes['band']}"
                )
            indices = np.delete(np.arange(dataset.sizes["band"]), excluded_band - 1)
            inputs = inputs.isel(band=indices)
        return inputs

    def load(year):
        year_path = data_dir / f"data_{year}.nc"
        paths = (
            [year_path]
            if year_path.exists()
            else sorted(data_dir.glob(f"*_{year}.nc"))
        )
        if not paths:
            raise FileNotFoundError(f"No preprocessed data found for {year} in {data_dir}")

        staging_dir = Path.home() / "links" / "scratch"
        staging_dir.mkdir(parents=True, exist_ok=True)
        if staging_dir:
            total_samples = 0
            input_size = level_size = None
            for path in paths:
                with xr.open_dataset(path) as dataset:
                    inputs = select_inputs(dataset)
                    input_size = input_size or inputs.sizes[input_dimension]
                    level_size = level_size or dataset.sizes["level"]
                    total_samples += (
                        dataset.sizes["time"]
                        * dataset.sizes["latitude"]
                        * dataset.sizes["longitude"]
                    )

            key = input_variable
            if excluded_band is not None:
                key += f"_without_band_{excluded_band}"
            elif max_wavenumber is not None:
                key += f"_max_wavenumber_{max_wavenumber:g}"
            input_path = staging_dir / f"{year}_{key}.npy"
            target_path = staging_dir / f"{year}_htr_lw.npy"
            expected_input_shape = (total_samples, input_size)
            expected_target_shape = (total_samples, level_size)
            source_mtime = max(path.stat().st_mtime_ns for path in paths)

            def current(path, shape):
                if not path.exists() or path.stat().st_mtime_ns <= source_mtime:
                    return None
                values = np.load(path, mmap_mode="r+")
                return values if values.shape == shape and values.dtype == np.float32 else None

            cached_inputs = current(input_path, expected_input_shape)
            cached_targets = current(target_path, expected_target_shape)
            if cached_inputs is not None and cached_targets is not None:
                return cached_inputs, cached_targets

            temporary_input = input_path.with_name(
                f".{input_path.name}.{os.getpid()}.tmp.npy"
            )
            temporary_target = target_path.with_name(
                f".{target_path.name}.{os.getpid()}.tmp.npy"
            )
            inputs = (
                np.lib.format.open_memmap(
                    temporary_input,
                    mode="w+",
                    dtype=np.float32,
                    shape=expected_input_shape,
                )
                if cached_inputs is None
                else None
            )
            targets = (
                np.lib.format.open_memmap(
                    temporary_target,
                    mode="w+",
                    dtype=np.float32,
                    shape=expected_target_shape,
                )
                if cached_targets is None
                else None
            )
            position = 0
            with tqdm(total=total_samples, desc=f"stage {year}", unit="sample") as progress:
                for path in paths:
                    with xr.open_dataset(path) as dataset:
                        source_inputs = select_inputs(dataset) if inputs is not None else None
                        for time_index in range(0, dataset.sizes["time"], 16):
                            time_slice = slice(time_index, time_index + 16)
                            batch_size = (
                                min(16, dataset.sizes["time"] - time_index)
                                * dataset.sizes["latitude"]
                                * dataset.sizes["longitude"]
                            )
                            end = position + batch_size
                            if inputs is not None:
                                inputs[position:end] = source_inputs.isel(
                                    time=time_slice
                                ).transpose(
                                    "time", "latitude", "longitude", input_dimension
                                ).values.reshape(-1, input_size)
                            if targets is not None:
                                targets[position:end] = dataset.htr_lw.isel(
                                    time=time_slice
                                ).transpose(
                                    "time", "latitude", "longitude", "level"
                                ).values.reshape(-1, level_size)
                            position = end
                            progress.update(batch_size)
            if inputs is not None:
                inputs.flush()
                del inputs
                input_path.with_suffix(".stats.npz").unlink(missing_ok=True)
                os.replace(temporary_input, input_path)
                timestamp = source_mtime + 1_000_000_000
                os.utime(input_path, ns=(timestamp, timestamp))
            if targets is not None:
                targets.flush()
                del targets
                target_path.with_suffix(".stats.npz").unlink(missing_ok=True)
                os.replace(temporary_target, target_path)
                timestamp = source_mtime + 1_000_000_000
                os.utime(target_path, ns=(timestamp, timestamp))
            return (
                np.load(input_path, mmap_mode="r+"),
                np.load(target_path, mmap_mode="r+"),
            )

    train_fluxes, train_htr = load(train_year)
    test_fluxes, test_htr = load(test_year)
    return train_fluxes, train_htr, test_fluxes, test_htr


def statistics(values):
    statistics_path = None
    if isinstance(values, np.memmap):
        statistics_path = Path(values.filename).with_suffix(".stats.npz")
        if statistics_path.exists():
            with np.load(statistics_path) as saved:
                if saved["mean"].shape == (values.shape[1],):
                    return saved["mean"], saved["std"]

    count = np.zeros(values.shape[1], dtype=np.int64)
    total = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, len(values), 8192):
        chunk = np.asarray(values[start : start + 8192], dtype=np.float64)
        count += np.sum(~np.isnan(chunk), axis=0)
        total += np.nansum(chunk, axis=0)
    mean = total / count

    squared_difference = np.zeros(values.shape[1], dtype=np.float64)
    for start in range(0, len(values), 8192):
        chunk = np.asarray(values[start : start + 8192], dtype=np.float64)
        squared_difference += np.nansum((chunk - mean) ** 2, axis=0)
    std = np.sqrt(squared_difference / count)
    mean = mean.astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    if statistics_path is not None:
        temporary = statistics_path.with_suffix(".tmp.npz")
        np.savez(temporary, mean=mean, std=std)
        os.replace(temporary, statistics_path)
    return mean, std


def make_model(
    name,
    num_bands,
    num_levels,
    hidden_layers,
    levels=None,
    log_pressure_embeddings=False,
):
    if name == "fnn":
        return FNN(num_bands, [*hidden_layers, num_levels])
    if name == "control_fnn":
        return ControlFNN(num_bands, num_levels)
    if name == "transformer":
        return TransformerModel(
            num_bands=num_bands,
            num_levels=num_levels,
            levels=levels,
            log_pressure_embeddings=log_pressure_embeddings,
        )
    if name == "cross_attention":
        return CrossAttentionModel(
            num_bands=num_bands,
            num_levels=num_levels,
            levels=levels,
            log_pressure_embeddings=log_pressure_embeddings,
        )
    raise ValueError(f"Unknown model {name!r}")


def save_checkpoint(path: Path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def make_optimizer(model, learning_rate, weight_decay):
    if weight_decay < 0:
        raise ValueError("--weight_decay must be non-negative")
    optimizer = torch.optim.AdamW if weight_decay else torch.optim.Adam
    return optimizer(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


def masked_mse(predictions, targets):
    valid = torch.isfinite(targets)
    if not valid.any():
        raise ValueError("Batch contains no finite heating-rate targets")
    return torch.mean((predictions[valid] - targets[valid]) ** 2)


def main():
    args = Parser().parse_args()
    if not args.hidden_layers or any(size <= 0 for size in args.hidden_layers):
        raise ValueError("--hidden_layers must contain positive integers")
    if args.excluded_band is not None and not 1 <= args.excluded_band <= 16:
        raise ValueError("--excluded_band must be between 1 and 16")
    if args.log_pressure_embeddings and args.model not in {
        "transformer",
        "cross_attention",
    }:
        raise ValueError("--log_pressure_embeddings requires a Transformer-family model")
    torch.manual_seed(args.seed)
    year_path = args.data_dir / f"data_{args.train_year}.nc"
    paths = [year_path] if year_path.exists() else sorted(
        args.data_dir.glob(f"*_{args.train_year}.nc")
    )
    if not paths:
        raise FileNotFoundError(
            f"No preprocessed data found for {args.train_year} in {args.data_dir}"
        )
    with xr.open_dataset(paths[0]) as dataset:
        levels = dataset.level.values
    train_fluxes, train_htr, test_fluxes, test_htr = load_data(
        args.data_dir,
        args.train_year,
        args.test_year,
        args.input_variable,
        args.excluded_band,
        args.max_wavenumber,
    )
    if not len(train_fluxes):
        raise ValueError("No training profiles found")
    # Axis 0 is the flattened (time, latitude, longitude) sample dimension.
    flux_mean, flux_std = statistics(train_fluxes)
    htr_mean, htr_std = statistics(train_htr)
    invalid_htr_levels = np.flatnonzero(
        ~np.isfinite(htr_mean) | ~np.isfinite(htr_std)
    )
    if invalid_htr_levels.size:
        raise ValueError(
            "Cannot normalize heating rates; non-finite training statistics at "
            f"levels {invalid_htr_levels.tolist()}"
        )

    train_data = RRTMGDataset(
        train_fluxes, train_htr, flux_mean, flux_std, htr_mean, htr_std
    )
    validation_data = RRTMGDataset(
        test_fluxes,
        test_htr,
        flux_mean,
        flux_std,
        htr_mean,
        htr_std,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_data, **loader_options)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(
        args.model,
        train_fluxes.shape[1],
        train_htr.shape[1],
        args.hidden_layers,
        levels,
        args.log_pressure_embeddings,
    ).to(device)
    if args.model == "control_fnn":
        args.hidden_layers = model.hidden_layers
    experiment = Experiment(project_name=args.comet_project, parse_args=False)
    parameters = args.as_dict()
    parameters["num_parameters"] = sum(
        parameter.numel() for parameter in model.parameters()
    )
    experiment.log_parameters(parameters)
    print(
        f"{args.model}: hidden_layers={getattr(model, 'hidden_layers', None)}, "
        f"parameters={parameters['num_parameters']}"
    )
    optimizer = make_optimizer(model, args.learning_rate, args.weight_decay)
    start_epoch = 0
    best_validation_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["model_name"] != args.model:
            raise ValueError(
                f"Checkpoint model is {checkpoint['model_name']!r}, not {args.model!r}"
            )
        if checkpoint.get("input_variable", "toa_flux_lw") != args.input_variable:
            raise ValueError(
                f"Checkpoint input is {checkpoint.get('input_variable', 'toa_flux_lw')!r}, "
                f"not {args.input_variable!r}"
            )
        if checkpoint.get("excluded_band") != args.excluded_band:
            raise ValueError(
                f"Checkpoint excluded band is {checkpoint.get('excluded_band')!r}, "
                f"not {args.excluded_band!r}"
            )
        if checkpoint.get("max_wavenumber") != args.max_wavenumber:
            raise ValueError(
                f"Checkpoint maximum wavenumber is {checkpoint.get('max_wavenumber')!r}, "
                f"not {args.max_wavenumber!r}"
            )
        if checkpoint.get("log_pressure_embeddings", False) != args.log_pressure_embeddings:
            raise ValueError("Checkpoint pressure embedding type does not match arguments")
        if checkpoint.get("weight_decay", 0.0) != args.weight_decay:
            raise ValueError("Checkpoint weight decay does not match arguments")
        if args.model == "fnn" and checkpoint.get("hidden_layers", [128, 128]) != args.hidden_layers:
            raise ValueError(
                f"Checkpoint hidden layers are {checkpoint.get('hidden_layers', [128, 128])}, "
                f"not {args.hidden_layers}"
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        best_validation_loss = checkpoint["best_validation_loss"]

    for epoch in range(start_epoch, args.epochs):
        model.train()
        training_loss = 0.0
        for inputs, targets in tqdm(
            train_loader, desc=f"epoch {epoch + 1}/{args.epochs} train", leave=False
        ):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(inputs).squeeze(-1)
            loss = masked_mse(predictions, targets)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(inputs)

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for inputs, targets in tqdm(
                validation_loader,
                desc=f"epoch {epoch + 1}/{args.epochs} validation",
                leave=False,
            ):
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                predictions = model(inputs).squeeze(-1)
                validation_loss += masked_mse(predictions, targets).item() * len(inputs)

        training_loss /= len(train_data)
        validation_loss /= len(validation_data)
        is_best = validation_loss < best_validation_loss
        best_validation_loss = min(best_validation_loss, validation_loss)
        state = {
            "epoch": epoch,
            "model_name": args.model,
            "input_variable": args.input_variable,
            "excluded_band": args.excluded_band,
            "max_wavenumber": args.max_wavenumber,
            "included_indices": (
                np.flatnonzero(
                    spectral_centers(args.input_variable) <= args.max_wavenumber
                ).tolist()
                if args.max_wavenumber is not None
                else None
            ),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_validation_loss": best_validation_loss,
            "flux_mean": flux_mean,
            "flux_std": flux_std,
            "htr_mean": htr_mean,
            "htr_std": htr_std,
            "num_bands": train_fluxes.shape[1],
            "num_levels": train_htr.shape[1],
            "levels": levels,
            "log_pressure_embeddings": args.log_pressure_embeddings,
            "weight_decay": args.weight_decay,
            "hidden_layers": (
                args.hidden_layers
                if args.model == "fnn"
                else getattr(model, "hidden_layers", None)
            ),
        }
        checkpoint_name = args.model
        if args.model in {"fnn", "control_fnn"}:
            checkpoint_name += "_" + "x".join(map(str, args.hidden_layers))
        if args.input_variable == "gpoints":
            checkpoint_name += "_gpoints"
        if args.excluded_band is not None:
            checkpoint_name += f"_without_band_{args.excluded_band}"
        elif args.max_wavenumber is not None:
            checkpoint_name += f"_max_wavenumber_{args.max_wavenumber:g}"
        if args.log_pressure_embeddings:
            checkpoint_name += "_log_pressure"
        if args.weight_decay:
            checkpoint_name += f"_weight_decay_{args.weight_decay:g}"
        save_checkpoint(args.checkpoint_dir / f"{checkpoint_name}_latest.pt", state)
        if is_best:
            save_checkpoint(args.checkpoint_dir / f"{checkpoint_name}_best.pt", state)

        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"train={training_loss:.6f} validation={validation_loss:.6f}"
        )
        experiment.log_metrics(
            {"train_loss": training_loss, "validation_loss": validation_loss},
            epoch=epoch + 1,
        )

    experiment.end()


if __name__ == "__main__":
    main()
