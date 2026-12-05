import argparse
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

from src.prompts import ROOT
from src.schemas import Declaration

SIZES = (250, 500, 1000, 2500)


def read_train(path):
    path = Path(path)
    if path.name != "train.jsonl":
        raise ValueError("Supply the official train.jsonl, never dev.")
    rows = []
    identifiers = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identifier = row["id"]
            if identifier in identifiers:
                raise ValueError("Duplicate training ID.")
            identifiers.add(identifier)
            date.fromisoformat(row["today"])
            messages = row["messages"]
            if [entry["role"] for entry in messages] != ["system", "user", "assistant"]:
                raise ValueError("Unexpected conversation roles.")
            if any(not isinstance(entry["content"], str) or not entry["content"] for entry in messages):
                raise ValueError("Missing message content.")
            if row["today"] not in messages[0]["content"]:
                raise ValueError("System message is missing its reference date.")
            Declaration.model_validate_json(messages[2]["content"])
            rows.append(row)
    if not rows:
        raise ValueError("Training input is empty.")
    return rows


def labels(row):
    answer = json.loads(row["messages"][2]["content"])
    return [
        ("language", row["style"]), ("incident", answer["fields"]["incident_type"] or "none"),
        ("status", answer["status"]), *(("hard_case", tag) for tag in sorted(set(row["tags"]))),
    ]


def select(rows, count, seed=42):
    if not 1 <= count <= len(rows):
        raise ValueError("Sample size exceeds available train examples.")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    groups = [labels(row) for row in shuffled]
    distribution = Counter(tag for group in groups for tag in group)
    chosen = Counter()
    order = []
    available = list(range(len(shuffled)))
    if count == len(rows):
        return shuffled
    for step in range(count):
        def priority(index):
            return sum(max(0, (step + 1) / len(rows) - chosen[tag] / distribution[tag])
                       for tag in groups[index]) / len(groups[index])
        index = max(available, key=priority)
        available.remove(index)
        chosen.update(groups[index])
        order.append(shuffled[index])
    return order


def encode(row, tokenizer):
    messages = row["messages"]
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prompt)] != prompt:
        raise ValueError("Qwen prompt tokens are not an exact prefix of the completed conversation.")
    try:
        end = full.index(tokenizer.eos_token_id, len(prompt)) + 1
    except ValueError:
        raise ValueError("No Qwen assistant EOS in training sequence.") from None
    ids = full[:end]
    if end <= len(prompt) + 1:
        raise ValueError("Assistant completion has no tokens.")
    target = ids[len(prompt):]
    response = tokenizer.decode(target[:-1], skip_special_tokens=False)
    if response != messages[-1]["content"]:
        raise ValueError("Supervised tokens do not decode to the exact assistant response.")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prompt) + target}


def prepare(rows, tokenizer, max_length, drop_overlength=False):
    records = []
    lengths = []
    for row in rows:
        record = encode(row, tokenizer)
        length = len(record["input_ids"])
        lengths.append(length)
        if length <= max_length:
            records.append(record)
    stats = {"selected": len(rows), "usable": len(records), "overlength": len(rows) - len(records),
             "min_tokens": min(lengths), "max_tokens": max(lengths),
             "p95_tokens": sorted(lengths)[int(0.95 * (len(lengths) - 1))]}
    if not records or (stats["overlength"] and not drop_overlength):
        raise ValueError(f"Sequence limit cannot accommodate the dataset: {stats}. "
                         "Increase the limit or explicitly pass --drop-overlength.")
    return records, stats


def report(rows):
    result = {"examples": len(rows), "valid_json": len(rows),
              "roles": ["system", "user", "assistant"]}
    for category in ("language", "incident", "status", "hard_case"):
        result[category] = dict(sorted(Counter(
            value for row in rows for name, value in labels(row) if name == category
        ).items()))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--size", type=int, choices=SIZES, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = read_train(args.train)
    selected = select(rows, args.size, args.seed)
    analysis = {"train": report(rows), "selection": report(selected)}
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        _, analysis["tokens"] = prepare(selected, tokenizer, args.max_seq_length, drop_overlength=True)
    output = json.dumps(analysis, indent=2, ensure_ascii=False)
    if args.output:
        if (ROOT / "data") in args.output.resolve().parents or args.output.resolve() == args.train.resolve():
            parser.error("Choose a report path outside the official data directory.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
