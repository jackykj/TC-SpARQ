from __future__ import annotations

import torch
import torch.nn as nn


def _to_2d_stride(stride):
    if isinstance(stride, int):
        return (stride, stride)
    return tuple(stride)


class ResidualBlock2D(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride=(1, 1), dropout: float = 0.0):
        super().__init__()
        stride = _to_2d_stride(stride)

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != (1, 1) or in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.short = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.bn1(h)
        h = self.act(h)

        h = self.drop(h)

        h = self.conv2(h)
        h = self.bn2(h)

        out = self.act(h + self.short(x))
        return out


class FourStageResNet(nn.Module):
    """
    Input:  (B,C,F,T)
    Output: (B,Cout,F',T')
    """

    def __init__(
        self,
        in_ch: int = 5,
        base_ch: int = 32,
        layers=(2, 2, 2, 2),
        dropout: float = 0.0,
    ):
        super().__init__()

        # F downsample strongly, T downsample mildly
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=7, stride=(2, 1), padding=3, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=(2, 1), padding=1),
        )

        ch = base_ch
        self.layer1 = self._make_layer(ch, ch, layers[0], stride=(1, 1), dropout=dropout)

        self.layer2 = self._make_layer(ch, ch * 2, layers[1], stride=(2, 1), dropout=dropout)
        ch *= 2

        self.layer3 = self._make_layer(ch, ch * 2, layers[2], stride=(2, 1), dropout=dropout)
        ch *= 2

        # one mild time downsample here if you want slightly shorter T'
        self.layer4 = self._make_layer(ch, ch * 2, layers[3], stride=(2, 1), dropout=dropout)
        ch *= 2

        self.out_channels = ch

    def _make_layer(self, in_ch: int, out_ch: int, num_blocks: int, stride=(1, 1), dropout: float = 0.0):
        blocks = [ResidualBlock2D(in_ch, out_ch, stride=stride, dropout=dropout)]
        for _ in range(1, num_blocks):
            blocks.append(
                ResidualBlock2D(
                    out_ch,
                    out_ch,
                    stride=(1, 1),
                    dropout=dropout,
                )
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,C,F,T)
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x
