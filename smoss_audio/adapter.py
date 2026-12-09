from __future__ import annotations

from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn


class MinimalEventSpatialTokenAdapter(nn.Module):
    """Convert event-conditioned spatial memory into M spatial-only LLM tokens."""

    def __init__(
        self,
        spatial_dim: int,
        hidden_size: int,
        num_spatial_tokens: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.spatial_dim = int(spatial_dim)
        self.hidden_size = int(hidden_size)
        self.num_spatial_tokens = int(num_spatial_tokens)

        self.memory_norm = nn.LayerNorm(self.spatial_dim)
        self.queries = nn.Parameter(torch.randn(self.num_spatial_tokens, self.spatial_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.spatial_dim,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.out = nn.Sequential(
            nn.LayerNorm(self.spatial_dim),
            nn.Linear(self.spatial_dim, self.spatial_dim * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.spatial_dim * 2, self.hidden_size),
        )

    def forward(
        self,
        conditioned_memory: torch.Tensor,
        summary: Optional[torch.Tensor] = None,
        event_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if conditioned_memory.dim() != 4:
            raise ValueError(
                "conditioned_memory must have shape (B, K, T, D); "
                f"got {tuple(conditioned_memory.shape)}."
            )

        bsz, num_events, time_steps, dim = conditioned_memory.shape
        if dim != self.spatial_dim:
            raise ValueError(f"Expected spatial_dim={self.spatial_dim}, got {dim}.")

        memory = self.memory_norm(conditioned_memory).reshape(bsz * num_events, time_steps, dim)
        queries = self.queries.unsqueeze(0).expand(bsz * num_events, -1, -1)
        attended, _ = self.attn(queries, memory, memory, need_weights=False)
        embeds = self.out(attended).reshape(bsz, num_events, self.num_spatial_tokens, self.hidden_size)

        if event_mask is not None:
            mask = event_mask.to(device=embeds.device, dtype=embeds.dtype).view(bsz, num_events, 1, 1)
            embeds = embeds * mask

        flat = embeds.flatten(1, 2)
        debug = {
            "conditioned_memory_shape": tuple(conditioned_memory.shape),
            "event_spatial_embeds_shape": tuple(flat.shape),
            "event_spatial_embeds_norm": float(flat.detach().norm(dim=-1).mean().cpu()),
        }
        return flat, debug
