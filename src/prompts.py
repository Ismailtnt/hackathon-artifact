import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "train.jsonl"


@lru_cache(maxsize=1)
def official_prompt():
    with TRAIN.open(encoding="utf-8") as stream:
        content = json.loads(next(stream))["messages"][0]["content"]
    return re.sub(r"Today's date is \d{4}-\d{2}-\d{2}\.?\s*$", "", content).strip()


def messages_for(turns, today, examples=(), expected_field=None):
    system = official_prompt() + f"\nToday's date is {today}."
    if examples:
        system += (
            "\nThe examples below are separate conversations with their own dates. "
            "Never reuse their values.\n" + json.dumps(examples, ensure_ascii=False)
        )
    if expected_field:
        system += f"\nThe assistant's last question requested {expected_field}."
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n".join(turns)}]
