from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
import torch
from torch import nn
from .moss_integration import SpatialMoss as MossAudioModel, load_audio
from .qa import AUDIO_TOKEN_ID,EVENT_SPATIAL_TOKEN,build_spatial_prompt
def resize_moss_embeddings(model, vocab_size: int):
    old_embed = model.get_input_embeddings()
    old_rows, dim = old_embed.weight.shape
    if int(vocab_size) > old_rows:
        new_embed = nn.Embedding(int(vocab_size), dim, device=old_embed.weight.device, dtype=old_embed.weight.dtype)
        new_embed.weight.data[:old_rows].copy_(old_embed.weight.data)
        new_embed.weight.data[old_rows:].normal_(mean=0.0, std=float(old_embed.weight.data.std().cpu()))
        model.set_input_embeddings(new_embed)

    old_head = model.get_output_embeddings()
    old_rows, dim = old_head.weight.shape
    if int(vocab_size) > old_rows:
        new_head = nn.Linear(dim, int(vocab_size), bias=False, device=old_head.weight.device, dtype=old_head.weight.dtype)
        new_head.weight.data[:old_rows].copy_(old_head.weight.data)
        new_head.weight.data[old_rows:].zero_()
        model.set_output_embeddings(new_head)

    model.config.vocab_size = int(vocab_size)
    model.config.language_config.vocab_size = int(vocab_size)


def load_model(args, tokenizer, event_token_id, device, dtype):
    model = MossAudioModel.from_pretrained(args.model_path, trust_remote_code=True, dtype=dtype)
    resize_moss_embeddings(model, len(tokenizer))
    model.config.event_spatial_token_id = int(event_token_id)
    lora_dir = Path(args.adapter_checkpoint_dir) / "lora_adapter"
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Missing selected SMOSS LoRA adapter: {lora_dir}")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(lora_dir))
    model.to(device)
    model.eval()
    return model


def resolve_audio_path(sample, audio_root: str, audio_subdir: Optional[str] = None) -> str:
    audio_path = sample.get("audio_path") or sample.get("audio")
    if audio_subdir:
        audio_path = os.path.join("audio", audio_subdir, os.path.basename(str(audio_path)))
    return os.path.join(audio_root, str(audio_path))


def build_eval_inputs(sample, main_audio_sample, slots, processor, tokenizer, audio_root, audio_subdir, num_spatial_tokens):
    prompt = build_spatial_prompt(sample, slots["event_names"], num_spatial_tokens)
    audio_path = resolve_audio_path(main_audio_sample, audio_root, audio_subdir)
    audio_np = load_audio(audio_path, sample_rate=processor.config.mel_sr)
    enc = processor(text=prompt, audios=[audio_np], return_tensors="pt")
    enc["audio_input_mask"] = enc["input_ids"] == AUDIO_TOKEN_ID
    enc["event_spatial_input_mask"] = enc["input_ids"] == tokenizer.convert_tokens_to_ids(EVENT_SPATIAL_TOKEN)
    return enc, audio_path, prompt
