# python plot_attention_maps.py --checkpoint checkpoints/transformer_best.pt \
#   --latitude 45 --longitude 0 --time 2014-07-01T12

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models import model_from_checkpoint
from plot_sensitivity import coordinate_edges, load_input, spectral_grid


def attention_maps(model, checkpoint, inputs, device):
    captured = {}
    handles = []

    def capture(name):
        def hook(module, args, kwargs):
            def argument(name, index):
                return kwargs[name] if name in kwargs else args[index]

            captured[name] = (
                argument("query", 0).detach(),
                argument("key", 1).detach(),
                argument("value", 2).detach(),
            )

        return hook

    modules = [("cross", model.cross_attn)] + [
        (f"vertical_{index + 1}", layer.self_attn)
        for index, layer in enumerate(getattr(model.vertical_transformer, "layers", []))
    ]
    for name, module in modules:
        handles.append(module.register_forward_pre_hook(capture(name), with_kwargs=True))

    normalized = (
        torch.as_tensor(inputs, device=device)
        - torch.as_tensor(checkpoint["flux_mean"], device=device)
    ) / torch.as_tensor(checkpoint["flux_std"], device=device)
    try:
        with torch.no_grad():
            model(normalized.unsqueeze(0))
    finally:
        for handle in handles:
            handle.remove()

    maps = {}
    with torch.no_grad():
        for name, module in modules:
            query, key, value = captured[name]
            _, weights = module(
                query,
                key,
                value,
                need_weights=True,
                average_attn_weights=False,
            )
            maps[name] = weights.squeeze(0).cpu().numpy()
    return maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--data_dir", type=Path, default=Path("data/preprocessed"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/attention_maps"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 24})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if checkpoint["model_name"] not in {
        "transformer",
        "cross_attention",
        "log_pressure_transformer",
    }:
        raise ValueError("Attention maps require an attention-model checkpoint")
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
    maps = attention_maps(model, checkpoint, inputs, device)

    timestamp = args.time.replace(":", "")
    stem = (
        f"{args.checkpoint.stem}_{timestamp}_lat{latitude:+.2f}_lon{longitude:+.2f}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cross_grids = [
        spectral_grid(
            values,
            checkpoint.get("input_variable", "toa_flux_lw"),
            checkpoint.get("excluded_band"),
            checkpoint.get("included_indices", checkpoint.get("included_bands")),
        )
        for values in maps["cross"]
    ]
    spectral_edges = cross_grids[0][0]
    cross_maps = [grid[1] for grid in cross_grids]
    vertical_maps = [maps[name] for name in maps if name.startswith("vertical_")]
    num_heads = len(cross_maps)
    if any(values.shape[0] != num_heads for values in vertical_maps):
        raise ValueError("Cross- and self-attention layers have different head counts")
    vmax = max(
        np.nanmax(values)
        for values in [*cross_maps, *(head for layer in vertical_maps for head in layer)]
    )
    figure, axes = plt.subplots(
        num_heads,
        1 + len(vertical_maps),
        figsize=(6 * (1 + len(vertical_maps)), 5 * num_heads),
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    pressure_edges = coordinate_edges(levels)
    axes[0, 0].set_title("Cross-Attention")
    for layer in range(len(vertical_maps)):
        axes[0, layer + 1].set_title(f"Self-Attention\nLayer {layer + 1}")
    for head in range(num_heads):
        cross_axis = axes[head, 0]
        image = cross_axis.pcolormesh(
            spectral_edges,
            pressure_edges,
            cross_maps[head],
            shading="flat",
            cmap="viridis",
            vmin=0,
            vmax=vmax,
        )
        cross_axis.set_ylabel("Query pressure [hPa]")
        cross_axis.annotate(
            f"Head {head + 1}",
            xy=(-0.38, 0.5),
            xycoords="axes fraction",
            ha="right",
            va="center",
            annotation_clip=False,
        )
        for layer, values in enumerate(vertical_maps):
            axis = axes[head, layer + 1]
            image = axis.pcolormesh(
                pressure_edges,
                pressure_edges,
                values[head],
                shading="flat",
                cmap="viridis",
                vmin=0,
                vmax=vmax,
            )
            axis.set_xscale("log")
            axis.set_xlim(1000, 1)
        for axis in axes[head]:
            axis.set_yscale("log")
            axis.set_ylim(1000, 1)
    axes[-1, 0].set_xlabel("Wavenumber [cm⁻¹]")
    for axis in axes[-1, 1:]:
        axis.set_xlabel("Key pressure [hPa]")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Attention weight")
    figure.suptitle(f"lat={latitude:g}, lon={longitude:g}, time={args.time}")
    output = args.output_dir / f"{stem}_attention_maps.png"
    figure.savefig(output, dpi=200)
    plt.close(figure)

    print(output)


if __name__ == "__main__":
    main()
