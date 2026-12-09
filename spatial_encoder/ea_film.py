from __future__ import annotations

import torch
import torch.nn as nn


class EvidenceAwareFiLM(nn.Module):
    """EA-FiLM: joint = query + audio evidence + query * audio evidence."""

    CONDITION_MODES = ("full_interaction",)

    def __init__(
        self,
        *,
        query_dim: int,
        channels: int,
        condition_mode: str = "full_interaction",
        normalize_audio_evidence: bool = True,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.condition_mode = str(condition_mode)
        self.normalize_audio_evidence = bool(normalize_audio_evidence)
        if self.condition_mode not in self.CONDITION_MODES:
            raise ValueError(
                f"EA-FiLM condition_mode must be one of {self.CONDITION_MODES}, "
                f"got {self.condition_mode!r}"
            )
        self.query_projection = nn.Linear(query_dim, channels)
        self.query_norm = nn.LayerNorm(channels)
        if self.normalize_audio_evidence:
            self.evidence_norm = nn.LayerNorm(channels)
        self.joint_norm = nn.LayerNorm(channels)
        self.modulation = nn.Linear(channels, channels * 2)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def compute_modulation(
        self,
        x: torch.Tensor,
        query: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"EA-FiLM expects (B,C,F,T), got {tuple(x.shape)}")
        if x.size(1) != self.channels:
            raise ValueError(f"EA-FiLM expected {self.channels} channels, got {x.size(1)}")
        audio_evidence = x.mean(dim=(-2, -1))
        evidence = (
            self.evidence_norm(audio_evidence)
            if self.normalize_audio_evidence
            else audio_evidence
        )
        query_feature = self.query_norm(self.query_projection(query))
        joint = self.joint_norm(query_feature + evidence + query_feature * evidence)
        gamma, beta = self.modulation(joint).chunk(2, dim=-1)
        return audio_evidence, gamma, beta

    def forward(
        self,
        x: torch.Tensor,
        query: torch.Tensor,
        *,
        return_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        audio_evidence, gamma, beta = self.compute_modulation(x, query)
        output = (
            (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) * x
            + beta.unsqueeze(-1).unsqueeze(-1)
        )
        if not return_debug:
            return output
        return output, {
            "audio_evidence": audio_evidence,
            "gamma": gamma,
            "beta": beta,
        }
