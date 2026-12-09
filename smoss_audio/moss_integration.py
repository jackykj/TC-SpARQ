"""SMOSS adapter for a separately installed, unmodified pinned MOSS-Audio checkout."""
from contextlib import ExitStack

import torch
from torch.nn import functional as F
from src.modeling_moss_audio import MossAudioModel as UpstreamMoss


def load_audio(path, sample_rate):
    import torchaudio
    import soundfile
    try:
        channels, rate = torchaudio.load(path)
    except Exception:
        pcm, rate = soundfile.read(path, dtype="float32", always_2d=True)
        channels = torch.as_tensor(pcm).mT
    mono = channels if channels.shape[0] == 1 else channels.mean(0, keepdim=True)
    if rate != sample_rate:
        mono = torchaudio.functional.resample(mono, rate, sample_rate)
    return mono[0].cpu().numpy()


def pack_audio(projection, counts):
    # The upstream forward expects one contiguous stream, not padded clip rows.
    if projection.ndim != 3 or projection.shape[0] != len(counts) or (counts > projection.shape[1]).any():
        raise ValueError("Projected audio does not cover the marked tokens")
    valid = torch.arange(projection.shape[1], device=projection.device) < counts.to(projection.device)[:, None]
    return projection[valid].unsqueeze(0)


class SpatialMoss(UpstreamMoss):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None,
                                      inputs_embeds=None, cache_position=None, **kwargs):
        prepared = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, attention_mask=attention_mask,
            inputs_embeds=inputs_embeds, cache_position=cache_position, **kwargs)
        if cache_position is None or int(cache_position[0]) == 0:
            for k in ("event_spatial_embeds", "event_spatial_input_mask"):
                if k in kwargs:
                    prepared[k] = kwargs[k]
        return prepared

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None,
                event_spatial_embeds=None, event_spatial_input_mask=None, audio_data=None,
                audio_input_mask=None, audio_data_seqlens=None, **kwargs):
        if event_spatial_embeds is not None:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            mask = event_spatial_input_mask
            if mask is None:
                vocab_id = getattr(self.config, "event_spatial_token_id", None)
                if vocab_id is None:
                    vocab_id = getattr(self.config.language_config, "event_spatial_token_id", None)
                if vocab_id is None or input_ids is None:
                    raise ValueError("Spatial slots require a mask or a configured token ID")
                mask = input_ids.eq(vocab_id)
            mask = mask.to(device=inputs_embeds.device, dtype=torch.bool)
            v = event_spatial_embeds
            if v.ndim not in (3, 4) or mask.shape != inputs_embeds.shape[:2] or (
                v.shape[0] != mask.shape[0] or v.shape[-1] != inputs_embeds.shape[-1]
            ):
                raise ValueError("Spatial embeddings and token positions do not align")
            v = v.reshape(v.shape[0], -1, v.shape[-1])
            if not (mask.sum(1) == v.shape[1]).all():
                raise ValueError("Expected one set of spatial slots per sample")
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[mask] = v.to(inputs_embeds).flatten(0, 1)
        with ExitStack() as handles:
            if audio_data is not None:
                if audio_input_mask is None:
                    raise ValueError("Audio slots are required")
                counts = audio_input_mask.sum(dim=1)
                for projector in (self.audio_adapter, *self.deepstack_audio_merger_list):
                    h = projector.register_forward_hook(lambda module, args, out: pack_audio(out, counts))
                    handles.callback(h.remove)
            output = super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                     inputs_embeds=inputs_embeds, audio_data=audio_data,
                                     audio_input_mask=audio_input_mask, audio_data_seqlens=audio_data_seqlens,
                                     **kwargs)
        if labels is None:
            return output
        logits = output[0]
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                               labels[:, 1:].to(logits.device).reshape(-1),
                               ignore_index=self.config.ignore_index)
        if isinstance(output, tuple):
            return (loss, *output)
        return type(output)(loss=loss, **dict(output))
