import torch
import torch.nn as nn

MODEL_SPECS = {
    "small": {
        "base_ch": 32,
        "resnet_layers": (2, 2, 2, 2),
        "hidden_dim": 256,
        "conformer_layers": 4,
        "conformer_heads": 4,
        "conformer_ff_mult": 4,
        "conv_kernel_size": 15,
        "dropout": 0.1,
    },
    "medium": {
        "base_ch": 48,
        "resnet_layers": (2, 2, 2, 2),
        "hidden_dim": 384,
        "conformer_layers": 6,
        "conformer_heads": 6,
        "conformer_ff_mult": 4,
        "conv_kernel_size": 15,
        "dropout": 0.1,
    },
    "large": {
        "base_ch": 64,
        "resnet_layers": (3, 4, 6, 3),
        "hidden_dim": 512,
        "conformer_layers": 8,
        "conformer_heads": 8,
        "conformer_ff_mult": 4,
        "conv_kernel_size": 17,
        "dropout": 0.1,
    },
}


class TFToTemporal(nn.Module):
    """
    (B,C,F,T) -> (B,T,D)
    """

    def __init__(self, in_ch: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_ch, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.mean(dim=2)      # (B,C,T)
        x = x.transpose(1, 2)  # (B,T,C)
        x = self.proj(x)
        x = self.norm(x)
        return x


class TemporalDownsample1D(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        stride: int = 5,
        padding: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels=dim,
                out_channels=dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)  # (B,D,T)
        x = self.net(x)
        x = x.transpose(1, 2)  # (B,T,D)
        return x
