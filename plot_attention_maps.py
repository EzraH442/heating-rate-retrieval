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
    figure, axes = plt.subplots(
        1,
        len(cross_maps),
        figsize=(7 * len(cross_maps), 7),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    for head, (axis, values) in enumerate(zip(axes[0], cross_maps), start=1):
        image = axis.pcolormesh(
            spectral_edges,
            coordinate_edges(levels),
            values,
            shading="flat",
            cmap="viridis",
        )
        axis.set_title(f"Head {head}")
        axis.set_xlabel("Wavenumber [cm⁻¹]")
        axis.set_yscale("log")
        axis.set_ylim(1000, 1)
    axes[0, 0].set_ylabel("Query pressure [hPa]")
    figure.colorbar(image, ax=axes[0].tolist(), label="Attention weight")
    figure.suptitle(f"Cross-attention: {latitude:g}°, {longitude:g}° — {args.time}")
    cross_path = args.output_dir / f"{stem}_cross_attention.png"
    figure.savefig(cross_path, dpi=200)
    plt.close(figure)

    vertical_maps = [maps[name] for name in maps if name.startswith("vertical_")]
    if not vertical_maps:
        print(cross_path)
        return
    num_heads = vertical_maps[0].shape[0]
    figure, axes = plt.subplots(
        len(vertical_maps),
        num_heads,
        figsize=(7 * num_heads, 7 * len(vertical_maps)),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    pressure_edges = coordinate_edges(levels)
    for layer, values in enumerate(vertical_maps):
        for head, (axis, head_values) in enumerate(zip(axes[layer], values)):
            image = axis.pcolormesh(
                pressure_edges,
                pressure_edges,
                head_values,
                shading="flat",
                cmap="viridis",
            )
            axis.set_title(f"Layer {layer + 1}, head {head + 1}")
            axis.set_xlabel("Key pressure [hPa]")
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(1000, 1)
            axis.set_ylim(1000, 1)
        axes[layer, 0].set_ylabel("Query pressure [hPa]")
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Attention weight")
    figure.suptitle(f"Vertical self-attention: {latitude:g}°, {longitude:g}° — {args.time}")
    vertical_path = args.output_dir / f"{stem}_vertical_attention.png"
    figure.savefig(vertical_path, dpi=200)
    plt.close(figure)

    print(cross_path)
    print(vertical_path)


if __name__ == "__main__":
    main()
