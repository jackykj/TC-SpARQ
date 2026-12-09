from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

EVENT_SPATIAL_TOKEN = "<|EVENT_SPATIAL|>"
IGNORE_INDEX = -100
SYSTEM_IDS = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198]
USER_AUDIO_START_IDS = [151644, 872, 198, 151669]
AUDIO_END_NL_IDS = [151670, 198]
TURN_BOUNDARY_IDS = [151645, 198, 151644, 77091, 198]
AUDIO_TOKEN_ID = 151654
CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit is not None and len(out) >= int(limit):
                    break
    return out


def _parse_lalm_conversation(row: Dict[str, Any]) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    conversations = row.get("conversations") or []
    human = next((x for x in conversations if x.get("from") == "human"), None)
    assistant = next((x for x in conversations if x.get("from") == "gpt"), None)
    if human:
        text = str(human.get("value") or "").replace("<audio>", "").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        choice_re = re.compile(r"^([A-H])\.\s*(.+)$")
        question_lines: List[str] = []
        choices: List[str] = []
        for line in lines:
            match = choice_re.match(line)
            if match:
                choices.append(match.group(2).strip())
            else:
                question_lines.append(line)
        if question_lines and "question" not in row:
            parsed["question"] = " ".join(question_lines)
        if choices and "choices" not in row:
            parsed["choices"] = choices
    if assistant and "answer_letter" not in row:
        parsed["answer_letter"] = str(assistant.get("value") or "").strip().upper()[:1]
    return parsed


def _candidate_rich_manifest(path: str) -> Optional[Path]:
    p = Path(path)
    if not p.name.endswith("_lalm.jsonl"):
        return None
    rich = p.with_name(p.name.replace("_lalm.jsonl", ".jsonl"))
    return rich if rich.exists() else None


def _merge_lalm_with_rich(path: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rich_path = _candidate_rich_manifest(path)
    rich_by_id: Dict[str, Dict[str, Any]] = {}
    if rich_path is not None:
        for item in _read_jsonl(str(rich_path), None):
            qid = item.get("qa_id") or item.get("id")
            if qid:
                rich_by_id[str(qid)] = item

    merged: List[Dict[str, Any]] = []
    for row in rows:
        qid = row.get("qa_id") or row.get("id")
        base = dict(rich_by_id.get(str(qid), {}))
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        base.update(metadata)
        base.update(_parse_lalm_conversation(row))
        for key, value in row.items():
            if key not in {"metadata"}:
                base[key] = value
        if "audio_path" not in base and row.get("audio"):
            base["audio_path"] = row["audio"]
        if "qa_id" not in base and qid:
            base["qa_id"] = qid
        merged.append(base)
    return merged


def load_jsonl(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = _read_jsonl(path, limit)
    if rows and ("conversations" in rows[0] or Path(path).name.endswith("_lalm.jsonl")):
        rows = _merge_lalm_with_rich(path, rows)
    return rows


def answer_letter(sample: Dict[str, Any]) -> str:
    if sample.get("answer_letter"):
        return str(sample["answer_letter"]).strip().upper()[:1]
    if sample.get("answer_idx") is not None:
        return chr(ord("A") + int(sample["answer_idx"]))
    ans = str(sample.get("answer", "")).strip()
    choices = sample.get("choices") or []
    for i, choice in enumerate(choices):
        if ans == str(choice).strip():
            return chr(ord("A") + i)
    raise ValueError(f"Cannot derive answer letter for qa_id={sample.get('qa_id')}")


def _label_name(sample: Dict[str, Any], source_id: Optional[str]) -> Optional[str]:
    if not source_id:
        return None
    meta = sample.get("label_metadata") or {}
    item = meta.get(source_id) or {}
    return item.get("label_name")


def num_interferers(sample: Dict[str, Any]) -> Optional[int]:
    for obj in [sample, sample.get("control") or {}, sample.get("eval_tags") or {}]:
        if isinstance(obj, dict) and obj.get("num_interferers") is not None:
            return int(obj["num_interferers"])
    interferers = sample.get("interferer_source_ids")
    if isinstance(interferers, list):
        return len(interferers)
    return None


def _queried_events(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [x for x in (sample.get("queried_events") or []) if isinstance(x, dict)]


def _event_for_source(sample: Dict[str, Any], source_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not source_id:
        return None
    for ev in _queried_events(sample):
        if ev.get("source_id") == source_id and ev.get("present", True):
            return ev
    name = _label_name(sample, source_id)
    if name:
        return {"name": name, "source_id": source_id, "present": True}
    return None


def select_event_slots_minimal(sample: Dict[str, Any], max_events: int = 2) -> Dict[str, Any]:
    task = str(sample.get("task") or "")
    qtype = str(sample.get("question_type") or "")
    selected: List[Dict[str, Any]] = []
    reason = ""
    fallback = False
    is_two_source = task.startswith("two_source") or qtype.startswith("two_source")

    if is_two_source:
        present = [ev for ev in _queried_events(sample) if ev.get("present", True)]
        if len(present) >= 2:
            selected = present
            reason = "two_source_queried_events_order"
        else:
            for sid in sample.get("source_ids") or []:
                ev = _event_for_source(sample, sid)
                if ev is not None:
                    selected.append(ev)
            if len(selected) >= 2:
                reason = "two_source_source_ids_order"
            else:
                selected = []

    target_source_id = sample.get("target_source_id") or (sample.get("control") or {}).get("target_source_id")
    if not selected and target_source_id:
        ev = _event_for_source(sample, target_source_id)
        if ev is not None:
            selected = [ev]
            reason = "target_source_id"

    if not selected and (task.startswith("single") or "single_" in qtype):
        ev = _event_for_source(sample, target_source_id)
        if ev is not None:
            selected = [ev]
            reason = "target_source_id"
        else:
            fallback = True

    if not selected and (task.startswith("two_source") or str(sample.get("reference_source_id"))):
        for sid in [target_source_id, sample.get("reference_source_id")]:
            ev = _event_for_source(sample, sid)
            if ev is not None:
                selected.append(ev)
        if selected:
            reason = "target_reference_source_ids"

    if not selected:
        present = [ev for ev in _queried_events(sample) if ev.get("present", True)]
        if present:
            selected = present
            reason = "queried_events_order"
            fallback = True

    if not selected:
        fallback = True
        for sid in sample.get("source_ids") or []:
            name = _label_name(sample, sid)
            if name:
                selected.append({"name": name, "source_id": sid, "present": True})
        reason = "source_ids_label_metadata"

    if not selected:
        raise ValueError(f"No event slots found for qa_id={sample.get('qa_id')}")

    selected = selected[: int(max_events)]
    return {
        "event_names": [str(ev.get("name") or _label_name(sample, ev.get("source_id")) or "unknown event") for ev in selected],
        "source_ids": [ev.get("source_id") for ev in selected],
        "slot_order_reason": reason,
        "fallback_used": bool(fallback),
        "num_interferers": num_interferers(sample),
    }


def build_spatial_prompt(sample: Dict[str, Any], event_names: List[str], num_tokens: int = 4) -> str:
    choices = sample.get("choices") or []
    choice_lines = "\n".join(f"{chr(ord('A') + i)}. {choice}" for i, choice in enumerate(choices))
    token_line = " ".join([EVENT_SPATIAL_TOKEN] * int(num_tokens))
    if len(event_names) == 1:
        header = "The following hidden spatial tokens describe the spatial state of the named sound event."
        event_block = f"Event: {event_names[0]}\n{token_line}"
    else:
        header = "The following hidden spatial tokens describe the spatial states of the named sound events."
        event_block = "\n\n".join(
            f"Event {i + 1}: {name}\n{token_line}" for i, name in enumerate(event_names)
        )
    return (
        f"{header}\n\n{event_block}\n\n"
        f"Question: {sample.get('question', '')}\n"
        f"Choices:\n{choice_lines}\n"
        "Answer with the letter only."
    )


def ensure_event_token(tokenizer) -> int:
    # MOSS reserves audio ids outside the base tokenizer vocab. Keep this new
    # token above those ids so it cannot collide with <|audio_bos|>/<|audio_eos|>.
    reserve = []
    if len(tokenizer) <= 151669:
        reserve.append("<|audio_bos|>")
    if len(tokenizer) + len(reserve) <= 151670:
        reserve.append("<|audio_eos|>")
    if reserve:
        tokenizer.add_special_tokens({"additional_special_tokens": reserve})

    token_id = tokenizer.convert_tokens_to_ids(EVENT_SPATIAL_TOKEN)
    if token_id is None or token_id == tokenizer.unk_token_id or int(token_id) <= 151670:
        tokenizer.add_special_tokens({"additional_special_tokens": [EVENT_SPATIAL_TOKEN]})
        token_id = tokenizer.convert_tokens_to_ids(EVENT_SPATIAL_TOKEN)
    return int(token_id)


def build_train_features(sample, tokenizer, processor, audio_np, max_events, num_spatial_tokens):
    slots = select_event_slots_minimal(sample, max_events=max_events)
    prompt = build_spatial_prompt(sample, slots["event_names"], num_spatial_tokens)
    enc = processor(text=prompt, audios=[audio_np], return_tensors="pt")
    ans_ids = tokenizer.encode(answer_letter(sample), add_special_tokens=False)
    input_ids = torch.cat(
        [
            enc["input_ids"][0],
            torch.tensor(ans_ids + [151645], dtype=torch.long),
        ],
        dim=0,
    )
    labels = torch.cat(
        [
            torch.full_like(enc["input_ids"][0], IGNORE_INDEX),
            torch.tensor(ans_ids + [151645], dtype=torch.long),
        ],
        dim=0,
    )
    attention_mask = torch.ones_like(input_ids)
    audio_mask = input_ids == AUDIO_TOKEN_ID
    event_token_id = tokenizer.convert_tokens_to_ids(EVENT_SPATIAL_TOKEN)
    event_mask = input_ids == int(event_token_id)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "audio_data": enc["audio_data"][0],
        "audio_data_seqlens": enc["audio_data_seqlens"][0],
        "audio_input_mask": audio_mask,
        "event_spatial_input_mask": event_mask,
        "slots": slots,
        "prompt": prompt,
    }


def pad_batch(items: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    max_len = max(int(x["input_ids"].numel()) for x in items)
    max_mel = max(int(x["audio_data"].shape[-1]) for x in items)
    batch = {
        "input_ids": torch.full((len(items), max_len), int(pad_token_id), dtype=torch.long),
        "labels": torch.full((len(items), max_len), IGNORE_INDEX, dtype=torch.long),
        "attention_mask": torch.zeros(len(items), max_len, dtype=torch.long),
        "audio_data": torch.zeros(len(items), items[0]["audio_data"].shape[0], max_mel, dtype=items[0]["audio_data"].dtype),
        "audio_data_seqlens": torch.stack([x["audio_data_seqlens"] for x in items]),
        "audio_input_mask": torch.zeros(len(items), max_len, dtype=torch.bool),
        "event_spatial_input_mask": torch.zeros(len(items), max_len, dtype=torch.bool),
        "slots": [x["slots"] for x in items],
        "prompts": [x["prompt"] for x in items],
    }
    for i, item in enumerate(items):
        n = item["input_ids"].numel()
        m = item["audio_data"].shape[-1]
        batch["input_ids"][i, :n] = item["input_ids"]
        batch["labels"][i, :n] = item["labels"]
        batch["attention_mask"][i, :n] = item["attention_mask"]
        batch["audio_data"][i, :, :m] = item["audio_data"]
        batch["audio_input_mask"][i, :n] = item["audio_input_mask"]
        batch["event_spatial_input_mask"][i, :n] = item["event_spatial_input_mask"]
    return batch


def parse_first_letter(text: str, num_choices: int) -> Optional[str]:
    valid = {chr(ord("A") + i) for i in range(int(num_choices))}
    for match in re.finditer(r"[A-H]", str(text).upper()):
        if match.group(0) in valid:
            return match.group(0)
    return None
