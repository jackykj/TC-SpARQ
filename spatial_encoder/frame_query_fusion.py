from __future__ import annotations

import torch
import torch.nn as nn


class FrameQueryFusion(nn.Module):
    """Fuse the target-query embedding into every Conformer output frame."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.use_query_summary = False
        self.query_projection = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
        )

    def forward(
        self,
        memory: torch.Tensor,
        query_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        query_frames = self.query_projection(query_embedding).unsqueeze(1)
        query_frames = query_frames.expand(-1, memory.size(1), -1)
        summary = torch.zeros(
            memory.size(0),
            1,
            memory.size(-1),
            device=memory.device,
            dtype=memory.dtype,
        )
        fused = self.fusion(torch.cat([memory, query_frames], dim=-1))
        return fused, {
            "summary": summary,
            "query_frames": query_frames,
            # Legacy alias retained for evaluation compatibility.
            "cond_frame": query_frames,
            "masked_memory": memory,
            "use_text_gate": False,
            "use_global_summary": False,
            "use_film_fusion": False,
            "condition_in_reader_query": False,
            "reader_debug": {
                "reader_type": "none",
                "reader_equation": "frame-wise query fusion",
                "condition_in_reader_query": False,
                "use_text_gate": False,
                "use_global_summary": False,
                "use_film_fusion": False,
                "use_reader": False,
                "fusion_equation": "M_fused=Linear([M,C])",
                "target_gate": None,
                "masked_memory": memory,
            },
        }


def build_frame_query_fusion(
    name: str,
    dim: int,
    num_heads: int,
    dropout: float,
    *,
    use_text_gate: bool = False,
    use_global_summary: bool = False,
    use_film_fusion: bool = False,
    use_gate: bool | None = None,
    use_reader: bool = False,
    additive_variant: str | None = None,
    **_: object,
) -> FrameQueryFusion:
    del num_heads
    effective_gate = use_text_gate if use_gate is None else use_gate
    unsupported = {
        "global summary": use_global_summary,
        "text gate": effective_gate,
        "FiLM fusion": use_film_fusion,
        "memory reader": use_reader,
    }
    enabled = [key for key, value in unsupported.items() if value]
    if enabled:
        raise ValueError(
            "The slim snapshot only supports the final no-reader condition fusion; "
            f"disable: {', '.join(enabled)}"
        )
    variant = additive_variant or name
    if variant not in {"simple_condition", "simple_summary"}:
        raise ValueError(f"Unsupported condition_variant in the slim snapshot: {variant!r}")
    return FrameQueryFusion(dim, dropout)
