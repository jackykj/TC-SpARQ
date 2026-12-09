from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
try:
    import yaml
except ImportError:
    yaml = None

from .moss_integration import SpatialMoss as MossAudioModel, load_audio
from src.processing_moss_audio import MossAudioProcessor
from smoss_audio.qa import (
    EVENT_SPATIAL_TOKEN,
    build_train_features,
    ensure_event_token,
    load_jsonl,
    pad_batch,
)
from smoss_audio.adapter import (
    MinimalEventSpatialTokenAdapter as EventSpatialAdapter,
)
from .wrapper import (
    EventConditionedSpatialEncoderWrapper,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--qa_jsonl", required=True)
    p.add_argument("--dev_jsonl", required=True)
    p.add_argument("--audio_root", required=True)
    p.add_argument("--spatial_cfg", required=True)
    p.add_argument("--spatial_ckpt", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--max_train_samples", type=int)
    p.add_argument("--max_eval_samples", type=int)
    p.add_argument("--max_steps", type=int)
    p.add_argument("--eval_every", type=int)
    p.add_argument("--save_every", type=int)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", choices=["constant", "linear"], default="constant")
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument("--torch_dtype", choices=["bf16", "fp16", "fp32"], default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--max_events", type=int, default=1)
    p.add_argument("--num_spatial_tokens", type=int, default=4)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_target", choices=["qv"], default="qv")
    p.add_argument("--resume_checkpoint_dir", default=None)
    return p.parse_args()


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            return json.load(f)
        if yaml is None:
            return {}
        return yaml.safe_load(f) or {}


def dtype_from_name(name: str | None):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32 if name == "fp32" else "auto"


class SpatialQADataset(Dataset):
    def __init__(
        self,
        rows,
        audio_root,
        processor,
        tokenizer,
        max_events,
        num_spatial_tokens,
    ):
        self.rows = rows
        self.audio_root = audio_root
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_events = max_events
        self.num_spatial_tokens = num_spatial_tokens

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        sample = dict(self.rows[idx])
        audio_path = os.path.join(self.audio_root, sample["audio_path"])
        audio_np = load_audio(audio_path, sample_rate=self.processor.config.mel_sr)
        item = build_train_features(
            sample,
            self.tokenizer,
            self.processor,
            audio_np,
            self.max_events,
            self.num_spatial_tokens,
        )
        item["sample"] = sample
        item["audio_path_abs"] = audio_path
        return item


def freeze_moss_base(model):
    for p in model.parameters():
        p.requires_grad = False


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


def add_lora(model, rank: int, alpha: int, target_mode: str):
    from peft import LoraConfig, get_peft_model

    if target_mode != "qv":
        raise ValueError("The final SMOSS-Audio configuration trains q/v LoRA only")
    target = r"language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"
    return get_peft_model(
        model,
        LoraConfig(
            r=int(rank),
            lora_alpha=int(alpha),
            target_modules=target,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
        ),
    )


def save_checkpoint(
    out_dir,
    step,
    model,
    adapter,
    tokenizer,
    args,
    cfg,
    tag: str | None = None,
):
    save_name = str(tag) if tag else f"step_{step:06d}"
    save_dir = Path(out_dir) / "checkpoints" / save_name
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), save_dir / "minimal_event_spatial_adapter.pt")
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(save_dir / "lora_adapter")
    tokenizer.save_pretrained(save_dir / "tokenizer")
    with open(save_dir / "config.yaml", "w", encoding="utf-8") as f:
        if yaml is not None:
            yaml.safe_dump({"args": vars(args), "config": cfg}, f, sort_keys=False)
        else:
            json.dump({"args": vars(args), "config": cfg}, f, indent=2)
    with open(save_dir / "event_spatial_token_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "token": EVENT_SPATIAL_TOKEN,
                "token_id": tokenizer.convert_tokens_to_ids(EVENT_SPATIAL_TOKEN),
                "num_spatial_tokens_per_event": args.num_spatial_tokens,
                "max_events": args.max_events,
            },
            f,
            indent=2,
        )
    torch.save({"step": step}, save_dir / "training_state.pt")
    print(f"checkpoint saved: {save_dir}", flush=True)
    return save_dir


def load_resume_step(checkpoint_dir: str | None) -> int:
    if not checkpoint_dir:
        return 0
    state_path = Path(checkpoint_dir) / "training_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = torch.load(state_path, map_location="cpu")
    return int(state.get("step", 0))


def read_best_dev_loss(metrics_path: Path) -> float:
    best = float("inf")
    if not metrics_path.is_file():
        return best
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("loss_total") is not None:
                best = min(best, float(rec["loss_total"]))
    return best


def move_batch(batch, device, model_dtype):
    for key in ["input_ids", "labels", "attention_mask", "audio_input_mask", "event_spatial_input_mask"]:
        batch[key] = batch[key].to(device)
    batch["audio_data"] = batch["audio_data"].to(device, dtype=model_dtype)
    batch["audio_data_seqlens"] = batch["audio_data_seqlens"].to(device)
    return batch


def trainable_param_count(params):
    return sum(p.numel() for p in params if p.requires_grad)


def write_model_metadata(
    output_dir: str,
    *,
    cfg: dict[str, Any],
    model: nn.Module,
    spatial: EventConditionedSpatialEncoderWrapper,
    adapter: nn.Module,
) -> None:
    moss_total = sum(p.numel() for p in model.parameters())
    moss_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_total = sum(p.numel() for p in spatial.encoder.parameters())
    encoder_trainable = sum(p.numel() for p in spatial.encoder.parameters() if p.requires_grad)
    clap_total = sum(p.numel() for p in spatial.text_conditioner.parameters())
    clap_trainable = sum(
        p.numel() for p in spatial.text_conditioner.parameters() if p.requires_grad
    )
    adapter_total = sum(p.numel() for p in adapter.parameters())
    adapter_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    time_markers_enabled = bool(cfg.get("model", {}).get("enable_time_marker", False))
    metadata = {
        "model_variant": (
            "SMOSS-Audio with EA-FiLM Spatial Encoder"
            + (" w/ Time Markers" if time_markers_enabled else "")
        ),
        "spatial_encoder": spatial.encoder_name,
        "encoder_config_path": spatial.cfg_path,
        "encoder_checkpoint_path": spatial.ckpt_path,
        "encoder_total_params": encoder_total,
        "encoder_trainable_params": encoder_trainable,
        "clap_total_params": clap_total,
        "clap_trainable_params": clap_trainable,
        "spatial_adapter_params": adapter_total,
        "spatial_adapter_trainable_params": adapter_trainable,
        "moss_total_params": moss_total,
        "moss_trainable_params": moss_trainable,
        "smoss_total_params": moss_total + encoder_total + clap_total + adapter_total,
        "smoss_trainable_params": (
            moss_trainable + encoder_trainable + clap_trainable + adapter_trainable
        ),
        "choice_rand_enabled": False,
        "time_markers_enabled": time_markers_enabled,
        "spatial_dim": spatial.spatial_dim,
        "extra_projection_added": False,
        "structure_audit": spatial.structure_audit,
        "config_spatial_encoder": cfg.get("spatial_encoder", {}),
    }
    path = Path(output_dir) / "model_metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"model_metadata={path}", flush=True)


@torch.no_grad()
def run_dev_eval(
    *,
    model,
    adapter,
    spatial,
    loader,
    tokenizer,
    device,
):
    model.eval()
    adapter.eval()
    spatial.eval()
    sums: Dict[str, float] = defaultdict(float)
    count = 0
    for items in loader:
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for item in items:
            groups.setdefault(len(item["slots"]["event_names"]), []).append(item)
        for group_items in groups.values():
            batch = pad_batch(group_items, tokenizer.pad_token_id)
            batch = move_batch(batch, device, next(model.parameters()).dtype)
            spatial_out = spatial.encode_events(
                wave=None,
                event_names_per_sample=[
                    item["slots"]["event_names"] for item in group_items
                ],
                audio_paths=[item["audio_path_abs"] for item in group_items],
            )
            event_embeds, _ = adapter(
                spatial_out["event_conditioned_memory"],
                summary=spatial_out["summary"],
                event_mask=spatial_out["event_mask"],
            )
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                audio_data=batch["audio_data"],
                audio_data_seqlens=batch["audio_data_seqlens"],
                audio_input_mask=batch["audio_input_mask"],
                event_spatial_embeds=event_embeds,
                event_spatial_input_mask=batch["event_spatial_input_mask"],
            )
            loss = outputs.loss
            sums["loss_total"] += float(loss.detach().cpu())
            sums["loss_qa"] += float(loss.detach().cpu())
            count += 1

    model.train()
    adapter.train()
    spatial.eval()
    metrics = {k: v / max(1, count) for k, v in sums.items()}
    metrics["num_batches"] = count
    return metrics


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    args.max_events = int(cfg.get("model", {}).get("max_events", args.max_events))
    args.num_spatial_tokens = int(cfg.get("model", {}).get("num_spatial_tokens_per_event", args.num_spatial_tokens))
    model_cfg = cfg.get("model", {})
    opt_cfg = cfg.get("optimization", {})
    loss_cfg = cfg.get("loss", {})
    spatial_control_cfg = cfg.get("spatial_control", {})
    args.max_steps = int(args.max_steps or opt_cfg.get("max_steps", 1000))
    eval_every = int(args.eval_every or opt_cfg.get("eval_every", 0) or 0)
    save_every = int(args.save_every or opt_cfg.get("save_every", 0) or 0)
    max_eval_samples = args.max_eval_samples
    if max_eval_samples is None:
        max_eval_samples = opt_cfg.get("max_eval_samples")
    max_eval_samples = int(max_eval_samples) if max_eval_samples is not None else None
    if float(loss_cfg.get("lambda_qa", 1.0)) != 1.0:
        raise ValueError("The final SMOSS-Audio run uses lambda_qa=1.0")
    if float(loss_cfg.get("lambda_coord", 0.0)) != 0.0:
        raise ValueError("The final SMOSS-Audio run does not use coordinate loss")
    if bool(cfg.get("choice_randomization", {}).get("train_enabled", False)):
        raise ValueError("The final EA-FiLM run disables ChoiceRand training")
    if bool(model_cfg.get("train_spatial_encoder", False)) or bool(
        model_cfg.get("train_spatial_readout", False)
    ):
        raise ValueError("The final SMOSS-Audio run keeps the spatial encoder frozen")
    if spatial_control_cfg.get("train_zero_query", False):
        raise ValueError("The released SMOSS-Audio recipe requires the target query")
    if bool(spatial_control_cfg.get("scene_level_memory", False)):
        raise ValueError("Scene-level memory is not part of the final SMOSS-Audio model")
    enable_time_marker = bool(model_cfg.get("enable_time_marker", False))

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = dtype_from_name(args.torch_dtype or cfg.get("optimization", {}).get("dtype"))
    print(f"method={model_cfg.get('method', 'ecst_minimal')}", flush=True)
    spatial_cfg = cfg.get("spatial_encoder", {})
    expected_cfg = Path(args.spatial_cfg).resolve()
    expected_ckpt = Path(args.spatial_ckpt).resolve()
    print("spatial_encoder.type=ea_film", flush=True)
    print(f"spatial_encoder.config={expected_cfg}", flush=True)
    print(f"spatial_encoder.checkpoint={expected_ckpt}", flush=True)
    print("spatial_encoder.freeze=true", flush=True)
    print("choice_randomization.train_enabled=false", flush=True)
    print(f"moss_audio.enable_time_marker={enable_time_marker}", flush=True)

    processor = MossAudioProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        enable_time_marker=enable_time_marker,
    )
    tokenizer = processor.tokenizer
    event_token_id = ensure_event_token(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = MossAudioModel.from_pretrained(args.model_path, trust_remote_code=True, dtype=dtype)
    resize_moss_embeddings(model, len(tokenizer))
    model.config.event_spatial_token_id = int(event_token_id)
    freeze_moss_base(model)
    if args.resume_checkpoint_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            str(Path(args.resume_checkpoint_dir) / "lora_adapter"),
            is_trainable=True,
        )
        print(f"resume_lora_adapter={Path(args.resume_checkpoint_dir) / 'lora_adapter'}", flush=True)
    else:
        model = add_lora(model, args.lora_rank, args.lora_alpha, args.lora_target)
    model.to(device)
    model.train()

    spatial = EventConditionedSpatialEncoderWrapper(
        args.spatial_cfg,
        args.spatial_ckpt,
        device=device,
        dtype=torch.float32,
        freeze=True,
        require_smoss_backbone=True,
    )
    adapter = EventSpatialAdapter(
        spatial_dim=spatial.spatial_dim,
        hidden_size=model.get_input_embeddings().embedding_dim,
        num_spatial_tokens=args.num_spatial_tokens,
    ).to(device)
    if args.resume_checkpoint_dir:
        adapter_path = Path(args.resume_checkpoint_dir) / "minimal_event_spatial_adapter.pt"
        adapter.load_state_dict(torch.load(adapter_path, map_location="cpu"), strict=True)
        print(f"resume_event_spatial_adapter={adapter_path}", flush=True)
    adapter.train()
    write_model_metadata(
        args.output_dir,
        cfg=cfg,
        model=model,
        spatial=spatial,
        adapter=adapter,
    )

    lora_params = [p for p in model.parameters() if p.requires_grad]
    adapter_params = [p for p in adapter.parameters() if p.requires_grad]
    param_groups = []
    if lora_params:
        param_groups.append({"params": lora_params, "lr": float(opt_cfg.get("learning_rate_lora", args.learning_rate)), "name": "lora"})
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": float(opt_cfg.get("learning_rate_event_spatial_adapter", args.learning_rate)), "name": "event_spatial_adapter"})
    optimizer = torch.optim.AdamW(param_groups)
    total_scheduler_steps = args.total_steps or args.max_steps
    def lr_lambda(step):
        if args.lr_scheduler != "linear":
            return 1.0
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return min(step / args.warmup_steps, 1.0)
        return max(0.0, 1.0 - (step - args.warmup_steps) / (total_scheduler_steps - args.warmup_steps))

    if args.lr_scheduler == "linear":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lr_lambda,
        )
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    params = lora_params + adapter_params
    print("trainable param groups:", flush=True)
    for group in param_groups:
        print(
            f"  {group['name']}: params={trainable_param_count(group['params'])} lr={group['lr']}",
            flush=True,
        )
    print(f"trainable params: {trainable_param_count(params)}", flush=True)

    rows = load_jsonl(args.qa_jsonl, args.max_train_samples)
    should_prepare_dev = eval_every > 0 and args.max_steps >= eval_every
    dev_rows = load_jsonl(args.dev_jsonl, max_eval_samples) if should_prepare_dev else []
    ds = SpatialQADataset(
        rows,
        args.audio_root,
        processor,
        tokenizer,
        args.max_events,
        args.num_spatial_tokens,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda x: x)
    dev_ds = SpatialQADataset(
        dev_rows,
        args.audio_root,
        processor,
        tokenizer,
        args.max_events,
        args.num_spatial_tokens,
    )
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda x: x) if should_prepare_dev else None
    print(
        f"train_examples={len(ds)} dev_examples={len(dev_ds)} "
        f"eval_every={eval_every} save_every={save_every} max_steps={args.max_steps}",
        flush=True,
    )

    metrics_path = Path(args.output_dir) / "dev_metrics.jsonl"
    global_step = load_resume_step(args.resume_checkpoint_dir)
    best_dev_loss = read_best_dev_loss(metrics_path)
    if global_step > 0:
        for group in optimizer.param_groups:
            group["lr"] = float(group.get("initial_lr", group["lr"])) * float(lr_lambda(global_step))
        print(f"resume_checkpoint_dir={args.resume_checkpoint_dir} resume_step={global_step} best_dev_loss={best_dev_loss}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    while global_step < args.max_steps:
        for items in loader:
            groups: Dict[int, List[Dict[str, Any]]] = {}
            for item in items:
                groups.setdefault(len(item["slots"]["event_names"]), []).append(item)
            log_sums: Dict[str, float] = defaultdict(float)
            log_count = 0
            for group_items in groups.values():
                batch = pad_batch(group_items, tokenizer.pad_token_id)
                batch = move_batch(batch, device, next(model.parameters()).dtype)
                spatial_out = spatial.encode_events(
                    wave=None,
                    event_names_per_sample=[
                        item["slots"]["event_names"] for item in group_items
                    ],
                    audio_paths=[item["audio_path_abs"] for item in group_items],
                )
                event_embeds, _ = adapter(
                    spatial_out["event_conditioned_memory"],
                    summary=spatial_out["summary"],
                    event_mask=spatial_out["event_mask"],
                )
                placeholder_count = int(batch["event_spatial_input_mask"].sum().item())
                first_sample = group_items[0].get("sample", {})
                print(
                    f"selected_event_names examples={batch['slots'][0]['event_names']} "
                    f"selected_source_ids examples={batch['slots'][0]['source_ids']} "
                    f"dataset_source examples={first_sample.get('dataset_source')} "
                    f"task_group examples={first_sample.get('task_group')} "
                    f"question_type examples={first_sample.get('question_type')} "
                    f"slot_order_reason={batch['slots'][0]['slot_order_reason']} "
                    f"fallback_used={batch['slots'][0]['fallback_used']} "
                    f"num_interferers examples={batch['slots'][0].get('num_interferers')} "
                    f"event_spatial_embeds shape={tuple(event_embeds.shape)} "
                    f"EVENT_SPATIAL placeholder count={placeholder_count}",
                    flush=True,
                )
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    audio_data=batch["audio_data"],
                    audio_data_seqlens=batch["audio_data_seqlens"],
                    audio_input_mask=batch["audio_input_mask"],
                    event_spatial_embeds=event_embeds,
                    event_spatial_input_mask=batch["event_spatial_input_mask"],
                )
                loss_qa = outputs.loss
                loss = loss_qa / max(1, args.grad_accum_steps)
                loss.backward()
                log_sums["loss_total"] += float(loss_qa.detach().cpu())
                log_sums["loss_qa"] += float(loss_qa.detach().cpu())
                log_count += 1

            global_step += 1
            if global_step % args.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, float(opt_cfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            log = {k: v / max(1, log_count) for k, v in log_sums.items()}
            print(
                " ".join(
                    [
                        f"step={global_step}",
                        f"loss_total={log.get('loss_total', 0.0):.6f}",
                        f"loss_qa={log.get('loss_qa', 0.0):.6f}",
                    ]
                ),
                flush=True,
            )
            if save_every > 0 and global_step % save_every == 0:
                save_checkpoint(
                    args.output_dir,
                    global_step,
                    model,
                    adapter,
                    tokenizer,
                    args,
                    cfg,
                )
            if dev_loader is not None and eval_every > 0 and global_step % eval_every == 0:
                dev_log = run_dev_eval(
                    model=model,
                    adapter=adapter,
                    spatial=spatial,
                    loader=dev_loader,
                    tokenizer=tokenizer,
                    device=device,
                )
                record = {"step": global_step, **dev_log}
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, sort_keys=True) + "\n")
                print(
                    " ".join(
                        [
                            f"dev_step={global_step}",
                            f"dev_loss_total={dev_log.get('loss_total', 0.0):.6f}",
                            f"dev_loss_qa={dev_log.get('loss_qa', 0.0):.6f}",
                            f"dev_batches={int(dev_log.get('num_batches', 0))}",
                        ]
                    ),
                    flush=True,
                )
                if dev_log.get("loss_total", float("inf")) < best_dev_loss:
                    best_dev_loss = float(dev_log["loss_total"])
                    save_checkpoint(
                        args.output_dir,
                        global_step,
                        model,
                        adapter,
                        tokenizer,
                        args,
                        cfg,
                        tag="best_dev",
                    )
                    print(f"best_dev updated: step={global_step} dev_loss_total={best_dev_loss:.6f}", flush=True)
            if global_step >= args.max_steps:
                break

    save_checkpoint(args.output_dir, global_step, model, adapter, tokenizer, args, cfg)
    save_checkpoint(
        args.output_dir,
        global_step,
        model,
        adapter,
        tokenizer,
        args,
        cfg,
        tag="final",
    )


if __name__ == "__main__":
    main()
