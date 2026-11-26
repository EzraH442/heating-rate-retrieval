from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tap import Tap


class Parser(Tap):
    data_dir: Path = Path("data/preprocessed")
    output: Path = Path("checkpoints/climatology.nc")
    train_year: int = 2013
    test_year: int = 2014


def open_year(data_dir: Path, year: int) -> xr.Dataset:
    path = data_dir / f"data_{year}.nc"
    if not path.exists():
        raise FileNotFoundError(path)
    return xr.open_dataset(path)


def fit_climatology(heating_rates: xr.DataArray) -> xr.DataArray:
    time = heating_rates.time
    month_hr = pd.MultiIndex.from_arrays(
        [time.dt.month.values, time.dt.hour.values], names=("month", "hr")
    )
    coordinates = xr.Coordinates.from_pandas_multiindex(month_hr, "month_hr")
    grouped = heating_rates.rename(time="month_hr").assign_coords(coordinates)
    climatology = grouped.groupby("month_hr").mean(skipna=True).unstack("month_hr")
    return climatology.transpose("latitude", "longitude", "month", "hr", "level")


def evaluate(climatology: xr.DataArray, targets: xr.DataArray) -> dict[str, float]:
    predictions = climatology.sel(
        month=xr.DataArray(targets.time.dt.month.values, dims="time"),
        hr=xr.DataArray(targets.time.dt.hour.values, dims="time"),
    )
    error = predictions - targets
    mse = float((error**2).mean(skipna=True).compute())
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(abs(error).mean(skipna=True).compute()),
    }


def main():
    args = Parser().parse_args()
    if args.train_year == args.test_year:
        raise ValueError("Training and testing years must differ")
    with open_year(args.data_dir, args.train_year) as train:
        climatology = fit_climatology(train.htr_lw).compute()

    with open_year(args.data_dir, args.test_year) as test:
        metrics = evaluate(climatology, test.htr_lw)

    climatology.name = "htr_lw"
    climatology.attrs["description"] = (
        "Mean training heating rate by latitude, longitude, month, and hour"
    )
    climatology.attrs.update({f"test_{name}": value for name, value in metrics.items()})
    climatology.attrs.update(
        {"train_year": args.train_year, "test_year": args.test_year}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    climatology.to_netcdf(args.output)

    print(args.output)
    print(" ".join(f"test_{name}={value:.6f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
