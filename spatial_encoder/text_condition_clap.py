from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from transformers import AutoTokenizer, ClapModel


class CLAPTextConditioner(nn.Module):
    """
    Frozen CLAP text encoder.

    Input:
      texts: list[str] of length B

    Output:
      text_cond: (B, D_text)
    """

    def __init__(
        self,
        pretrained_name: str = "laion/clap-htsat-unfused",
        normalize: bool = True,
        device: str | None = None,
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
        self.model = ClapModel.from_pretrained(pretrained_name)

        self.normalize = bool(normalize)
        self._target_device = torch.device(device) if device is not None else None

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        if self._target_device is not None:
            self.model.to(self._target_device)

    @property
    def device(self) -> torch.device:
        if self._target_device is not None:
            return self._target_device
        return next(self.model.parameters()).device

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)

        dev = None
        if len(args) > 0 and isinstance(args[0], (str, torch.device)):
            dev = torch.device(args[0])
        elif "device" in kwargs and kwargs["device"] is not None:
            dev = torch.device(kwargs["device"])

        if dev is not None:
            self._target_device = dev
            self.model.to(dev)

        return out

    def _extract_text_tensor(self, outputs) -> torch.Tensor:
        """
        Robust to transformers version differences.
        Expected final shape: (B, D_text)
        """
        if isinstance(outputs, torch.Tensor):
            return outputs

        if hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
            return outputs.text_embeds

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output

        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state[:, 0, :]

        raise TypeError(
            f"Unsupported CLAP text output type: {type(outputs)} "
            f"with attributes: {dir(outputs)}"
        )

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        if len(texts) == 0:
            raise ValueError("encode_texts received empty texts list")

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        batch = {
            k: v.to(self.device, non_blocking=True)
            if torch.is_tensor(v) else v
            for k, v in batch.items()
        }

        outputs = self.model.get_text_features(**batch)
        feats = self._extract_text_tensor(outputs)

        if self.normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        return feats

    def forward(self, texts: List[str]) -> torch.Tensor:
        return self.encode_texts(texts)