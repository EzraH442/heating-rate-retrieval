import torch
from torch import nn


class FNN(nn.Module):
    def __init__(self, input_dim, hidden_dim_sizes):
        super().__init__()
        layers = []
        d = input_dim
        for size in hidden_dim_sizes:
            layers.extend([nn.Linear(d, size), nn.Tanh()])
            d = size

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TransformerModel(nn.Module):
    def __init__(
        self, num_bands=16, d_model=64, n_heads=4, num_levels=37, n_transformer_layers=2
    ):
        super().__init__()
        self.num_levels = num_levels
        self.num_bands = num_bands

        self.flux_embed = nn.Embedding(num_bands, d_model)
        self.flux_value = nn.Linear(1, d_model)
        self.level_embed = nn.Embedding(num_levels, d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model)

        if n_transformer_layers:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                batch_first=True,
                norm_first=True,
                dim_feedforward=128,
            )
            self.vertical_transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=n_transformer_layers
            )
        else:
            self.vertical_transformer = nn.Identity()

        # final output projection
        self.out_proj = nn.Linear(d_model, 1)

    def forward(self, fluxes):
        B = fluxes.shape[0]
        device = fluxes.device

        # flux embedding, each band is a "token"
        # (16) -> (16, d_model) -> (B, 16, d_model)
        flux_ids = torch.arange(self.num_bands, device=device)
        kv = self.flux_embed(flux_ids).unsqueeze(0) + self.flux_value(
            fluxes.unsqueeze(-1)
        )

        # pressure levels as query vectors
        # (37) -> (37, d_model) -> (B, 37, d_model)
        level_ids = torch.arange(self.num_levels, device=device)
        q = self.level_embed(level_ids).unsqueeze(0).expand(B, -1, -1)

        # x-attn flux profile with pressure level embeddings
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv, need_weights=False)
        x = self.norm_cross(q + attn_out)

        # self-attn over pressure levels
        x = self.vertical_transformer(x)  # (B, 37, d_model)

        # final map to final profile values
        predictions = self.out_proj(x)  # Shape: (B, 37, 1)

        return predictions


class CrossAttentionModel(TransformerModel):
    def __init__(self, num_bands=16, d_model=64, n_heads=4, num_levels=37):
        super().__init__(num_bands, d_model, n_heads, num_levels, n_transformer_layers=0)


class ControlFNN(FNN):
    def __init__(self, input_dim, num_levels):
        transformer = TransformerModel(num_bands=input_dim, num_levels=num_levels)
        target = sum(parameter.numel() for parameter in transformer.parameters())
        candidates = []
        for first in range(1, target // (input_dim + 1)):
            remaining = target - num_levels - (input_dim + 1) * first
            denominator = first + num_levels + 1
            if remaining > 0 and remaining % denominator == 0:
                candidates.append((first, remaining // denominator))
        if not candidates:
            raise ValueError(
                f"No two-layer FNN exactly matches {target} Transformer parameters"
            )

        hidden_layers = min(candidates, key=lambda sizes: abs(sizes[0] - sizes[1]))
        super().__init__(input_dim, [*hidden_layers, num_levels])
        self.hidden_layers = list(hidden_layers)
        assert sum(parameter.numel() for parameter in self.parameters()) == target


def model_from_checkpoint(checkpoint):
    if checkpoint["model_name"] == "fnn":
        return FNN(
            checkpoint["num_bands"],
            [*checkpoint.get("hidden_layers", [128, 128]), checkpoint["num_levels"]],
        )
    if checkpoint["model_name"] == "control_fnn":
        return ControlFNN(checkpoint["num_bands"], checkpoint["num_levels"])
    if checkpoint["model_name"] == "transformer":
        return TransformerModel(
            num_bands=checkpoint["num_bands"],
            num_levels=checkpoint["num_levels"],
        )
    if checkpoint["model_name"] == "cross_attention":
        return CrossAttentionModel(
            num_bands=checkpoint["num_bands"],
            num_levels=checkpoint["num_levels"],
        )
    raise ValueError(f"Unknown model {checkpoint['model_name']!r}")
