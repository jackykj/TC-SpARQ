from __future__ import annotations

import torch
import torch.nn as nn


class ConditionEncoder(nn.Module):
    """
    Unified condition encoder.

    Supports:
      - event_id: (B,)
      - text_cond: (B, D_text)

    Output:
      cond_vec: (B, D_model)
    """

    def __init__(
        self,
        dim: int,
        num_events: int | None = None,
        text_in_dim: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.has_id_branch = num_events is not None
        self.has_text_branch = text_in_dim is not None

        if self.has_id_branch:
            self.id_embedding = nn.Embedding(num_events, dim)
            self.id_proj = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.id_embedding = None
            self.id_proj = None

        if self.has_text_branch:
            self.text_proj = nn.Sequential(
                nn.LayerNorm(text_in_dim),
                nn.Linear(text_in_dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
            )
        else:
            self.text_proj = None

        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        event_id: torch.Tensor | None = None,
        text_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if text_cond is not None:
            if not self.has_text_branch:
                raise ValueError("ConditionEncoder was created without text branch.")
            out = self.text_proj(text_cond)
            return self.out_norm(out)

        if event_id is not None:
            if not self.has_id_branch:
                raise ValueError("ConditionEncoder was created without event-id branch.")
            out = self.id_embedding(event_id)
            out = self.id_proj(out)
            return self.out_norm(out)

        raise ValueError("Need either event_id or text_cond.")