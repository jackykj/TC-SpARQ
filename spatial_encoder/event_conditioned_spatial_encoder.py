from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping

import torch
import torch.nn as nn

from .condition import ConditionEncoder
from .temporal import (
    MODEL_SPECS,
    TFToTemporal,
    TemporalDownsample1D,
)

from .conformer import ConformerEncoder
from .ea_film import EvidenceAwareFiLM
from .frame_query_fusion import build_frame_query_fusion
from .frontend import build_frontend
from .resnet2d import FourStageResNet
from .spatial_prediction_heads import SpatialPredictionHeads


class EventConditionedSpatialEncoder(nn.Module):
    """Frame-wise EA-FiLM spatial encoder described in the paper."""

    SUPPORTED_CONDITIONING = {"ea_film"}
    LEGACY_CONDITIONING_NAMES = {
        "mixture_aware_film": "ea_film",
    }
    LEGACY_STATE_PREFIXES = (
        ("condition_module.", "frame_query_fusion."),
        ("condition.", "query_encoder."),
        ("learned_null_condition", "learned_null_query"),
        ("resnet_ma_film.", "ea_film."),
        ("heads.", "prediction_heads."),
    )
    LEGACY_STATE_COMPONENTS = (
        (".text_projection.", ".query_projection."),
        (".text_norm.", ".query_norm."),
        (".mixture_norm.", ".evidence_norm."),
        (".fusion_norm.", ".joint_norm."),
        (".to_gamma_beta.", ".modulation."),
        (".cond_proj.", ".query_projection."),
        (".concat_fusion.", ".fusion."),
    )

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        data_cfg, model_cfg = cfg["data"], cfg["model"]
        spec = MODEL_SPECS[model_cfg.get("size", "small")]
        dim = int(spec["hidden_dim"])
        dropout = float(spec["dropout"])
        heads = int(spec["conformer_heads"])

        self.query_fusion_variant = str(model_cfg["condition_variant"])
        self.null_query_mode = str(
            model_cfg.get("null_condition_mode", "learned_null")
        )
        if self.null_query_mode not in {"learned_null", "zero_text_cond"}:
            raise ValueError(f"Unsupported null-query mode: {self.null_query_mode!r}")

        self.sample_rate = int(data_cfg["sample_rate"])
        self.label_fps = int(data_cfg["render"]["label_fps"])
        self.segment_seconds = float(data_cfg["segment_seconds"])
        self.out_len = int(round(self.label_fps * self.segment_seconds))
        self.frontend = build_frontend(cfg)
        self.resnet = FourStageResNet(
            in_ch=int(model_cfg.get("in_channels", 5)),
            base_ch=int(spec["base_ch"]),
            layers=tuple(spec["resnet_layers"]),
            dropout=dropout,
        )
        self.tf_to_temporal = TFToTemporal(
            in_ch=self.resnet.out_channels,
            out_dim=dim,
        )
        temporal_cfg = model_cfg.get("temporal_down", {})
        self.temporal_down = TemporalDownsample1D(
            dim=dim,
            kernel_size=int(temporal_cfg.get("kernel_size", 5)),
            stride=int(temporal_cfg.get("stride", 5)),
            padding=int(temporal_cfg.get("padding", 2)),
            dropout=float(temporal_cfg.get("dropout", 0.1)),
        )
        self.conformer = ConformerEncoder(
            dim=dim,
            num_layers=int(spec["conformer_layers"]),
            num_heads=heads,
            ff_mult=int(spec["conformer_ff_mult"]),
            conv_kernel_size=int(spec["conv_kernel_size"]),
            dropout=dropout,
        )
        self.query_encoder = ConditionEncoder(
            dim=dim,
            num_events=model_cfg.get("num_events"),
            text_in_dim=model_cfg.get("text_condition_dim"),
            dropout=dropout,
        )
        self.learned_null_query = nn.Parameter(torch.zeros(dim))

        structure = dict(cfg.get("conditioning_structure", {}))
        raw_conditioning = str(structure.get("type", "none"))
        self.conditioning_type = self.LEGACY_CONDITIONING_NAMES.get(
            raw_conditioning,
            raw_conditioning,
        )
        if self.conditioning_type not in self.SUPPORTED_CONDITIONING:
            raise ValueError(
                "The slim snapshot supports conditioning type in "
                f"{sorted(self.SUPPORTED_CONDITIONING)}, got "
                f"{self.conditioning_type!r}"
            )

        expected_blocks = int(
            structure.get("expected_conformer_blocks", len(self.conformer.layers))
        )
        if len(self.conformer.layers) != expected_blocks or expected_blocks != 4:
            raise ValueError(
                "The final EA-FiLM-S34 protocol requires exactly four "
                f"Conformer blocks, got {len(self.conformer.layers)}"
            )
        if structure.get("conformer_adapter_blocks") or bool(
            structure.get("conformer_conditioning", False)
        ):
            raise ValueError("EA-FiLM-S34 does not condition the Conformer blocks")

        self.ea_film_stages = tuple(
            int(stage) for stage in structure.get("resnet_adapter_stages", [])
        )
        if self.ea_film_stages != (3, 4):
            raise ValueError("The released MA-FiLM-S34 requires ResNet stages 3 and 4")
        self.ea_film_mode = structure.get("film_condition_mode", "full_interaction")
        if self.ea_film_mode != "full_interaction":
            raise ValueError("The released model requires full query-audio interaction")
        self.normalize_audio_evidence = bool(
            structure.get(
                "normalize_audio_evidence",
                structure.get("normalize_mixture_summary", True),
            )
        )
        if self.conditioning_type == "ea_film":
            self._validate_ea_film_structure(structure)

        stage_channels = {
            1: int(spec["base_ch"]),
            2: int(spec["base_ch"]) * 2,
            3: int(spec["base_ch"]) * 4,
            4: int(spec["base_ch"]) * 8,
        }
        self.ea_film = nn.ModuleDict({
            str(stage): EvidenceAwareFiLM(
                query_dim=dim, channels=stage_channels[stage],
                condition_mode=self.ea_film_mode, normalize_audio_evidence=self.normalize_audio_evidence,
            )
            for stage in self.ea_film_stages
        })

        fusion_cfg = {
            **cfg.get("condition_module", {}),
            **cfg.get("condition_modules", {}),
        }
        use_query_summary = bool(
            structure.get(
                "use_condition_summary",
                fusion_cfg.get("use_global_summary", False),
            )
        )
        self.frame_query_fusion = build_frame_query_fusion(
            self.query_fusion_variant,
            dim,
            heads,
            dropout,
            use_text_gate=bool(fusion_cfg.get("use_text_gate", False)),
            use_global_summary=use_query_summary,
            use_film_fusion=bool(fusion_cfg.get("use_film_fusion", False)),
            use_gate=bool(fusion_cfg.get("use_gate", False)),
            use_reader=bool(fusion_cfg.get("use_reader", False)),
            additive_variant=str(
                cfg.get("condition_encoder_variant", self.query_fusion_variant)
            ),
        )

        bins = data_cfg["bins"]
        self.prediction_heads = SpatialPredictionHeads(
            dim=dim,
            az_bins=int(bins["azimuth"]["num_bins"]),
            el_bins=int(bins["elevation"]["num_bins"]),
            dist_bins=int(bins["distance"]["num_bins"]),
            dropout=dropout,
        )

    def _validate_ea_film_structure(self, structure: dict[str, Any]) -> None:
        has_audio_evidence = bool(
            structure.get("use_audio_evidence", structure.get("mixture_aware", False))
        )
        if not has_audio_evidence:
            raise ValueError("EA-FiLM requires pooled audio evidence")
        evidence_pooling = str(
            structure.get(
                "audio_evidence_pooling",
                structure.get("mixture_pooling", ""),
            )
        )
        if evidence_pooling != "mean":
            raise ValueError("EA-FiLM requires mean audio-evidence pooling")
        if self.ea_film_mode not in EvidenceAwareFiLM.CONDITION_MODES:
            raise ValueError(
                "EA-FiLM mode must be in "
                f"{EvidenceAwareFiLM.CONDITION_MODES}, got {self.ea_film_mode!r}"
            )
        uses_interaction = bool(
            structure.get(
                "use_query_audio_interaction",
                structure.get("use_query_mixture_product", False),
            )
        )
        if self.ea_film_mode == "full_interaction" and not uses_interaction:
            raise ValueError(
                "Full EA-FiLM requires the query-audio interaction term"
            )
        if bool(structure.get("use_condition_summary", False)):
            raise ValueError("EA-FiLM does not use a condition summary")

    @classmethod
    def _map_legacy_state_key(cls, key: str) -> str:
        mapped = key
        for old, new in cls.LEGACY_STATE_PREFIXES:
            if mapped == old or mapped.startswith(old):
                mapped = new + mapped[len(old):]
                break
        for old, new in cls.LEGACY_STATE_COMPONENTS:
            mapped = mapped.replace(old, new)
        return mapped

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
    ):
        """Load either paper-named weights or legacy production checkpoint keys."""
        remapped = OrderedDict()
        for key, value in state_dict.items():
            mapped = self._map_legacy_state_key(key)
            if mapped in remapped:
                raise ValueError(f"Duplicate checkpoint key after remapping: {mapped}")
            remapped[mapped] = value
        return super().load_state_dict(remapped, strict=strict)

    def _apply_null_query(
        self,
        query_embedding: torch.Tensor,
        use_null_condition=None,
    ) -> torch.Tensor:
        if use_null_condition is None:
            return query_embedding
        mask = torch.as_tensor(
            use_null_condition,
            device=query_embedding.device,
            dtype=torch.bool,
        ).view(-1)
        if mask.numel() != query_embedding.size(0):
            raise ValueError(
                f"Null-query mask must have batch size {query_embedding.size(0)}, "
                f"got {mask.numel()}"
            )
        if not mask.any():
            return query_embedding
        output = query_embedding.clone()
        if self.null_query_mode == "learned_null":
            output[mask] = self.learned_null_query.to(
                dtype=query_embedding.dtype
            ).unsqueeze(0)
        else:
            output[mask] = 0.0
        return output

    def _forward_resnet_with_ea_film(
        self,
        features: torch.Tensor,
        query_embedding: torch.Tensor,
    ) -> torch.Tensor:
        features = self.resnet.stem(features)
        for stage in range(1, 5):
            features = getattr(self.resnet, f"layer{stage}")(features)
            key = str(stage)
            if key in self.ea_film:
                features = self.ea_film[key](features, query_embedding)
        return features

    def forward(
        self,
        wave: torch.Tensor,
        event_id=None,
        text_cond=None,
        use_null_condition=None,
    ):
        query_embedding = self.query_encoder(
            event_id=event_id,
            text_cond=text_cond,
        )
        query_embedding = self._apply_null_query(
            query_embedding,
            use_null_condition=use_null_condition,
        )
        features = self._forward_resnet_with_ea_film(self.frontend(wave), query_embedding)
        memory = self.conformer(
            self.temporal_down(self.tf_to_temporal(features))
        )
        memory, extra = self.frame_query_fusion(memory, query_embedding)
        output = self.prediction_heads(memory)
        output.update(
            {
                "event_conditioned_memory": memory,
                "query_embedding": query_embedding,
                # Legacy output aliases retained for evaluation compatibility.
                "memory": memory,
                "cond_vec": query_embedding,
            }
        )
        output.update(
            {
                key: value
                for key, value in extra.items()
                if key
                in {
                    "summary",
                    "target_gate",
                    "masked_memory",
                    "query_frames",
                    "cond_frame",
                }
            }
        )
        return output
