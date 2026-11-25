# python preprocessing.py --data_dir data/rrtmg --output_dir data/preprocessed`

from pathlib import Path

import xarray as xr
from tap import Tap


class Parser(Tap):
    data_dir: Path = Path('data/rrtmg')
    output_dir: Path = Path('data/preprocessed')


def input_files(data_dir: Path) -> dict[int, tuple[Path, Path, Path]]:
    years = {}
    prefix = "toa_flux_lw_"
    for flux_path in sorted(data_dir.rglob(f"{prefix}*.nc")):
        year_text = flux_path.stem.removeprefix(prefix)
        if not year_text.isdigit():
            continue

        year = int(year_text)
        htr_path = flux_path.with_name(f"htr_lw_{year}.nc")
        gpoint_path = flux_path.with_name(f"gpoints_{year}.nc")
        if htr_path.exists() and gpoint_path.exists():
            years[year] = (flux_path, htr_path, gpoint_path)
    return years


def preprocess_year(year, paths, output_dir):
    flux_path, htr_path, gpoint_path = paths
    with (
        xr.open_dataset(flux_path) as flux,
        xr.open_dataset(htr_path) as htr,
        xr.open_dataset(gpoint_path) as gpoints,
    ):
        dataset = xr.merge((flux, htr, gpoints), join="exact")
        dataset.attrs["year"] = year
        encoding = {
            name: {"zlib": True, "complevel": 4}
            for name in ("toa_flux_lw", "htr_lw", "gpoints")
        }
        dataset.to_netcdf(output_dir / f"data_{year}.nc", encoding=encoding)

    print(f"{year}: {dataset.sizes['time']} times")


def main():
    args = Parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for year, paths in input_files(args.data_dir).items():
        preprocess_year(year, paths, args.output_dir)


if __name__ == "__main__":
    main()
