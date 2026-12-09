import re, json
from pathlib import Path
from typing import Any
CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
STATIC_TASKS = ["left_right", "front_back", "direction_4way", "direction_8way", "distance", "elevation"]
DYNAMIC_TASKS = [
    "motion_detection", "horizontal_motion", "depth_motion",
    "elevation_motion", "onset_location", "offset_location",
]


NOT_GIVEN = "not present in the audio"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_letter(text: str, n: int) -> str | None:
    valid = set(CHOICE_LETTERS[: int(n)])
    for m in re.finditer(r"[A-Z]", str(text).upper()):
        if m.group(0) in valid:
            return m.group(0)
    return None
