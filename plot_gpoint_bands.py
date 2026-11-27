# python plot_gpoint_bands.py --output gpoint_bands.png

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

GPOINTS_PER_BAND = np.array(
    [10, 12, 16, 14, 16, 8, 12, 8, 12, 6, 8, 8, 4, 2, 2, 2]
)
BAND_EDGES = np.array(
    [10, 350, 500, 630, 700, 820, 980, 1080, 1180, 1390, 1480, 1800, 2080, 2250, 2380, 2600, 3250]
)


def gpoint_ranges(counts=GPOINTS_PER_BAND):
    ends = np.cumsum(counts)
    starts = ends - counts + 1
    return np.column_stack((starts, ends))


def main():
    parser = argparse.ArgumentParser(
        description="Plot the RRTMG-LW g-points belonging to each spectral band."
    )
    parser.add_argument("--output", type=Path, default=Path("gpoint_bands.png"))
    args = parser.parse_args()

    ranges = gpoint_ranges()
    colors = plt.get_cmap("tab20")(np.arange(16))
    figure, axis = plt.subplots(figsize=(12, 3), constrained_layout=True)
    for lower, upper, color in zip(BAND_EDGES[:-1], BAND_EDGES[1:], colors):
        axis.broken_barh(
            [(lower, upper - lower)],
            (0, 1),
            facecolors=color,
            edgecolors="black",
            linewidth=0.6,
        )
    gpoint_axis = axis.twiny()
    axis.set_yticks([])
    gpoint_axis.set_xticks(
        (BAND_EDGES[:-1] + BAND_EDGES[1:]) / 2,
        [f"g{start}–g{end}" for start, end in ranges],
        rotation=45,
        ha="left",
    )
    axis.set_xlim(BAND_EDGES[0], BAND_EDGES[-1])
    gpoint_axis.set_xlim(BAND_EDGES[0], BAND_EDGES[-1])
    axis.set_ylim(0, 1)
    axis.set_xticks(BAND_EDGES)
    axis.tick_params(axis="x", labelrotation=45)
    axis.set_xlabel("Wavenumber (cm⁻¹)")
    gpoint_axis.set_xlabel("G-point range")
    axis.set_title("RRTMG-LW 140 g-points grouped by spectral band")
    axis.grid(axis="x", alpha=0.2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
