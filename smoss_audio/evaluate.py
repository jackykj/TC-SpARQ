"""Greedy evaluation on prepared TC-SpARQ or external diagnostic manifests."""
import argparse
import json
from pathlib import Path

import torch
from src.processing_moss_audio import MossAudioProcessor
from .adapter import MinimalEventSpatialTokenAdapter
from .inference import build_eval_inputs, load_model
from .qa import answer_letter, ensure_event_token, load_jsonl, parse_first_letter, select_event_slots_minimal
from .wrapper import EventConditionedSpatialEncoderWrapper


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('model_path', 'adapter_checkpoint_dir', 'spatial_cfg', 'spatial_ckpt',
                 'qa_jsonl', 'audio_root', 'output_jsonl'):
        p.add_argument('--' + flag, required=True)
    p.add_argument('--control', choices=('real', 'zero_audio', 'zero_spatial', 'choice_permutation', 'zero_query'), default='real')
    p.add_argument('--max_samples', type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    ckpt = Path(a.adapter_checkpoint_dir)
    if not (ckpt/'lora_adapter'/'adapter_config.json').is_file():
        p.error('A trained QA checkpoint with a LoRA adapter is required.')
    processor = MossAudioProcessor.from_pretrained(a.model_path, trust_remote_code=True, enable_time_marker=True)
    tok = processor.tokenizer
    token = ensure_event_token(tok)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = load_model(a, tok, token, a.device, torch.bfloat16)
    spatial = EventConditionedSpatialEncoderWrapper(a.spatial_cfg, a.spatial_ckpt, device=a.device,
                                                    require_smoss_backbone=True)
    adapter = MinimalEventSpatialTokenAdapter(spatial_dim=spatial.spatial_dim, hidden_size=model.get_input_embeddings().embedding_dim, num_spatial_tokens=4).to(a.device).eval()
    adapter.load_state_dict(torch.load(ckpt/'minimal_event_spatial_adapter.pt', map_location='cpu', weights_only=True))
    rows = load_jsonl(a.qa_jsonl, a.max_samples)
    if not rows:
        p.error('Empty manifest.')
    if a.control == 'choice_permutation' and any(r.get('control_type') != 'choice_permutation' for r in rows):
        p.error('Expected the frozen choice-permutation manifest with its remapped gold.')
    dest = Path(a.output_jsonl)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as f:
        for r in rows:
            slots = select_event_slots_minimal(r, max_events=1)
            enc, path, _ = build_eval_inputs(r, r, slots, processor, tok, a.audio_root, None, 4)
            if a.control == 'zero_audio' and torch.count_nonzero(spatial.load_wave(path)):
                raise ValueError('Use the frozen zero-audio manifest and its audio root for this control.')
            v = spatial.encode_events(None, [slots['event_names']], [path], zero_audio=a.control=='zero_audio', zero_query=a.control=='zero_query')
            embeds, _ = adapter(v['event_conditioned_memory'], summary=v['summary'], event_mask=v['event_mask'])
            x = {k: t.to(a.device) if torch.is_tensor(t) else t for k,t in enc.items()}
            x['audio_data'] = x['audio_data'].to(torch.bfloat16)
            x['event_spatial_embeds'] = (torch.zeros_like(embeds) if a.control=='zero_spatial' else embeds).to(torch.bfloat16)
            ids = model.generate(**x, max_new_tokens=8, do_sample=False, num_beams=1, use_cache=True)
            text = processor.decode(ids[0,x['input_ids'].size(1):], skip_special_tokens=True)
            pred = parse_first_letter(text, len(r['choices']))
            f.write(json.dumps(dict(qa_id=r['qa_id'], generation=text, pred=pred, gold=answer_letter(r),
                                    choices=r['choices'],control=a.control))+'\n')

if __name__ == '__main__':
    main()
