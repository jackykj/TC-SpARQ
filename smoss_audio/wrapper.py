from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torchaudio


try:
    import yaml
except ImportError:
    yaml = None

from spatial_encoder.text_condition_clap import CLAPTextConditioner
from spatial_encoder.event_conditioned_spatial_encoder import (
    EventConditionedSpatialEncoder,
)


def load_cfg(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        if path.suffix == ".json":
            return json.load(f)
        if yaml is None:
            raise RuntimeError("yaml is required to load text-gated encoder config")
        return yaml.safe_load(f) or {}


def _tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    x = tensor.detach().float()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "mean": float(x.mean().cpu()) if x.numel() else 0.0,
        "std": float(x.std(unbiased=False).cpu()) if x.numel() else 0.0,
        "max_abs": float(x.abs().max().cpu()) if x.numel() else 0.0,
        "l2_norm": float(torch.linalg.vector_norm(x).cpu()) if x.numel() else 0.0,
    }


def _validate_ea_film_s34(
    cfg: dict[str, Any],
    model: EventConditionedSpatialEncoder,
) -> dict[str, Any]:
    structure = cfg.get("conditioning_structure", {})
    clap_cfg = cfg.get("model", {}).get("clap", {})
    checks = {
        "structure_type": model.conditioning_type == "ea_film",
        "film_stages": tuple(model.ea_film.keys()) == ("3", "4"),
        "full_interaction": model.ea_film_mode == "full_interaction",
        "query_audio_interaction": model.ea_film_mode == "full_interaction",
        "no_condition_summary": not bool(structure.get("use_condition_summary", False))
        and not bool(model.frame_query_fusion.use_query_summary),
        "no_conformer_conditioning": not bool(
            structure.get("conformer_conditioning", False)
        ),
        "four_conformer_blocks": len(model.conformer.layers) == 4,
        "frozen_clap_config": bool(clap_cfg.get("frozen", False)),
    }
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise RuntimeError(f"EA-FiLM-S34 structure audit failed: {failures}")
    return checks


class EventConditionedSpatialEncoderWrapper(nn.Module):
    def __init__(
        self,
        spatial_cfg: str,
        spatial_ckpt: str,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        freeze: bool = True,
        require_smoss_backbone: bool = False,
    ):
        super().__init__()
        cfg_path = Path(spatial_cfg).resolve()
        ckpt_path = Path(spatial_ckpt).resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Spatial encoder config not found: {cfg_path}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Spatial encoder checkpoint not found: {ckpt_path}")
        self.cfg_path = str(cfg_path)
        self.ckpt_path = str(ckpt_path)
        self.cfg = load_cfg(cfg_path)
        self.encoder_name = "ea_film_s34"
        self.device_obj = torch.device(device)
        self.dtype = dtype
        self._forward_path_verified = False
        self.forward_path_calls: list[str] = []

        self.encoder = EventConditionedSpatialEncoder(self.cfg)
        if require_smoss_backbone and not self.encoder.normalize_audio_evidence:
            raise ValueError("The released SMOSS adapter requires the normalized SMOSS backbone configuration.")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        result = self.encoder.load_state_dict(ckpt["model"], strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                "Event-conditioned spatial encoder checkpoint did not strict-load: "
                f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
            )
        self.encoder.load_state_dict(ckpt["model"], strict=True)
        self.structure_audit = (
            _validate_ea_film_s34(self.cfg, self.encoder)
            if self.encoder.conditioning_type == "ea_film"
            else {}
        )
        self.encoder.to(self.device_obj, dtype=torch.float32)
        self.encoder.eval()

        clap_cfg = self.cfg.get("model", {}).get("clap", {})
        self.text_conditioner = CLAPTextConditioner(
            pretrained_name=clap_cfg.get("pretrained_name", "laion/clap-htsat-unfused"),
            normalize=bool(clap_cfg.get("normalize_text", True)),
            device=str(self.device_obj),
        )
        self.text_conditioner.eval()
        if any(parameter.requires_grad for parameter in self.text_conditioner.parameters()):
            raise RuntimeError("CLAP text conditioner must remain frozen")

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

        self.sample_rate = int(self.cfg["data"]["sample_rate"])
        self.segment_seconds = float(self.cfg["data"]["segment_seconds"])
        self.expected_num_samples = int(round(self.sample_rate * self.segment_seconds))
        self.spatial_dim = int(
            self.encoder.query_encoder.out_norm.normalized_shape[0]
        )

    def _forward_encoder(
        self,
        batch_wave: torch.Tensor,
        text_cond: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        hooks = []
        calls: list[str] = []
        if self.encoder.conditioning_type == "ea_film" and not self._forward_path_verified:
            for stage, module in self.encoder.ea_film.items():
                hooks.append(module.register_forward_hook(
                    lambda _module, _inputs, _output, stage=stage: calls.append(stage)
                ))
        try:
            out = self.encoder(batch_wave, text_cond=text_cond)
        finally:
            for hook in hooks:
                hook.remove()
        if hooks:
            if calls != ["3", "4"]:
                raise RuntimeError(
                    f"EA-FiLM-S34 forward path expected Stage 3/4 calls, got {calls}"
                )
            self.forward_path_calls = calls
            self._forward_path_verified = True
            print(
                "EA-FiLM-S34 forward path verified: "
                "ea_film stages=3,4; query_summary=false; "
                "conformer_conditioning=false",
                flush=True,
            )
        return out

    def load_wave(self, audio_path: str) -> torch.Tensor:
        try:
            wave, sr = torchaudio.load(audio_path)
        except Exception:
            import soundfile as sf
            data, sr = sf.read(audio_path, always_2d=True, dtype="float32")
            wave = torch.from_numpy(data.T)
        if sr != self.sample_rate:
            wave = torchaudio.functional.resample(wave, sr, self.sample_rate)
        if wave.size(0) == 1:
            wave = wave.repeat(2, 1)
        elif wave.size(0) > 2:
            wave = wave[:2]
        if wave.size(-1) < self.expected_num_samples:
            wave = torch.nn.functional.pad(wave, (0, self.expected_num_samples - wave.size(-1)))
        elif wave.size(-1) > self.expected_num_samples:
            wave = wave[:, : self.expected_num_samples]
        return wave

    def _pad_waves(self, waves: List[torch.Tensor]) -> torch.Tensor:
        out = torch.zeros(len(waves), 2, self.expected_num_samples, dtype=torch.float32)
        for i, w in enumerate(waves):
            n = min(w.shape[-1], self.expected_num_samples)
            out[i, :, :n] = w[:, :n].to(torch.float32)
        return out

    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        with torch.no_grad():
            if hasattr(self.text_conditioner, "encode_texts"):
                return self.text_conditioner.encode_texts(texts).to(self.device_obj, dtype=torch.float32)
            return self.text_conditioner(texts).to(self.device_obj, dtype=torch.float32)

    def encode_events(
        self,
        wave: Optional[torch.Tensor],
        event_names_per_sample: List[List[str]],
        audio_paths: Optional[List[str]] = None,
        *,
        zero_audio: bool = False,
        zero_query: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if wave is None:
            if audio_paths is None:
                raise ValueError("Either wave or audio_paths must be provided.")
            wave = self._pad_waves([self.load_wave(p) for p in audio_paths])
        if wave.dim() == 2:
            wave = wave.unsqueeze(0)
        if wave.size(1) == 1:
            wave = wave.repeat(1, 2, 1)
        if zero_audio:
            wave = torch.zeros_like(wave)

        batch_size = len(event_names_per_sample)
        if wave.size(0) != batch_size:
            raise ValueError(f"wave batch={wave.size(0)} but event batch={batch_size}.")
        max_events = max((len(x) for x in event_names_per_sample), default=0)
        if max_events <= 0:
            raise ValueError("encode_events needs at least one event name.")

        flat_waves: List[torch.Tensor] = []
        flat_texts: List[str] = []
        flat_index: List[tuple[int, int]] = []
        for b, names in enumerate(event_names_per_sample):
            for k, name in enumerate(names):
                flat_waves.append(wave[b])
                flat_texts.append(f"a sound of {name}")
                flat_index.append((b, k))

        batch_wave = torch.stack(flat_waves, dim=0).to(self.device_obj, dtype=torch.float32)
        text_cond = self._encode_texts(flat_texts)
        zero_query_debug = {"enabled": bool(zero_query), "event_texts": list(flat_texts), "before_zero": _tensor_stats(text_cond)}
        if zero_query:
            text_cond = torch.zeros_like(text_cond)
        zero_query_debug["after_zero"] = _tensor_stats(text_cond)
        with torch.no_grad():
            out = self._forward_encoder(batch_wave, text_cond)

        memory = out["event_conditioned_memory"]
        summary = out["summary"]
        query_embedding = out["query_embedding"]
        if summary.dim() == 2:
            summary = summary.unsqueeze(1)
        _, time_steps, dim = memory.shape
        event_conditioned_memory = memory.new_zeros(
            batch_size,
            max_events,
            time_steps,
            dim,
        )
        summary_out = summary.new_zeros(batch_size, max_events, summary.shape[1], summary.shape[2])
        query_out = query_embedding.new_zeros(
            batch_size,
            max_events,
            query_embedding.shape[-1],
        )
        event_mask = torch.zeros(batch_size, max_events, device=self.device_obj, dtype=torch.bool)
        for i, (b, k) in enumerate(flat_index):
            event_conditioned_memory[b, k] = memory[i]
            summary_out[b, k] = summary[i]
            query_out[b, k] = query_embedding[i]
            event_mask[b, k] = True
        excluded = {
            "event_conditioned_memory",
            "query_embedding",
            "memory",
            "summary",
            "cond_vec",
        }
        heads = {key: value for key, value in out.items() if key not in excluded}
        return {
            "event_conditioned_memory": event_conditioned_memory.to(dtype=self.dtype),
            "summary": summary_out.to(dtype=self.dtype),
            "query_embedding": query_out.to(dtype=self.dtype),
            "heads": heads,
            "event_mask": event_mask,
            "encoder_input_wave_max_abs": float(batch_wave.detach().abs().max().cpu()),
            "zero_query_debug": zero_query_debug,
            "memory_stats": _tensor_stats(memory),
            "summary_stats": _tensor_stats(summary),
            "encoder_name": self.encoder_name,
            "encoder_config_path": self.cfg_path,
            "encoder_checkpoint_path": self.ckpt_path,
            "forward_path_calls": list(self.forward_path_calls),
        }
