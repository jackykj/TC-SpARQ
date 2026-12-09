from __future__ import annotations

import torch
import torch.nn as nn


class TemporalContextHead(nn.Module):
    def __init__(
        self,
        dim: int,
        out_dim: int,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        pad = kernel_size // 2

        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim)

        self.dwconv = nn.Conv1d(
            dim, dim,
            kernel_size=kernel_size,
            padding=pad,
            groups=dim,
            bias=False,
        )
        self.pwconv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.out = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.in_proj(x)

        y = x.transpose(1, 2)  # (B,D,T)
        y = self.dwconv(y)
        y = self.pwconv(y)
        y = self.bn(y)
        y = self.act(y)
        y = self.drop(y)
        y = y.transpose(1, 2)

        return self.out(y)


class MLPHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialPredictionHeads(nn.Module):
    def __init__(
        self,
        dim: int,
        az_bins: int,
        el_bins: int,
        dist_bins: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.shared_norm = nn.LayerNorm(dim)

        self.activity_head = TemporalContextHead(dim, 1, kernel_size=9, dropout=dropout)
        self.az_head = MLPHead(dim, az_bins, dropout=dropout)
        self.el_head = MLPHead(dim, el_bins, dropout=dropout)
        self.dist_head = MLPHead(dim, dist_bins, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict:
        x = self.shared_norm(x)

        activity_logits = self.activity_head(x).squeeze(-1)
        traj_az_logits = self.az_head(x)
        traj_el_logits = self.el_head(x)
        traj_dist_logits = self.dist_head(x)

        return {
            "activity_logits": activity_logits,
            "traj_az_logits": traj_az_logits,
            "traj_el_logits": traj_el_logits,
            "traj_dist_logits": traj_dist_logits,
        }
