import json
from pathlib import Path

import pytest

from src.prompts import ROOT
from training.prepare_dataset import encode, prepare, read_train, report, select
from training.train import collate


class FakeTokenizer:
    eos_token_id = 100000

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        if add_generation_prompt:
            return [1, 2, 3, 4]
        return [1, 2, 3, 4, *map(ord, messages[-1]["content"]), self.eos_token_id, 10]

    def decode(self, ids, *, skip_special_tokens):
        return "".join(map(chr, ids))


@pytest.fixture(scope="module")
def rows():
    return read_train(ROOT / "data" / "train.jsonl")


def test_train_distribution_and_selection(rows):
    assert report(rows)["valid_json"] == 2500
    first = select(rows, 250)
    assert first == select(rows, 250)
    assert len({row["id"] for row in first}) == 250
    assert report(first)["language"].keys() == report(rows)["language"].keys()
    assert report(first)["incident"].keys() == report(rows)["incident"].keys()
    assert report(first)["status"].keys() == report(rows)["status"].keys()
    with pytest.raises(ValueError, match="never dev"):
        read_train(Path("data/dev.jsonl"))


def test_only_assistant_and_eos_are_supervised(rows):
    record = encode(rows[0], FakeTokenizer())
    assert record["labels"][:4] == [-100] * 4
    assert record["labels"][4:] == record["input_ids"][4:]
    assert record["labels"][-1] == FakeTokenizer.eos_token_id
    assert json.loads(FakeTokenizer().decode(record["labels"][4:-1], skip_special_tokens=False))
    smaller = min(rows[:10], key=lambda row: len(row["messages"][-1]["content"]))
    other = encode(smaller, FakeTokenizer())
    batch = collate([record, other], 0, list)
    assert all(label == -100 for mask, label in zip(batch["attention_mask"][1], batch["labels"][1]) if not mask)
    with pytest.raises(ValueError, match="Sequence limit"):
        prepare([rows[0]], FakeTokenizer(), 5)


def test_official_tokenizer_when_available(rows):
    tokenizer_dir = ROOT / "cache" / "qwen-tokenizer"
    if not (tokenizer_dir / "tokenizer.json").is_file():
        pytest.skip("Qwen tokenizer files are optional for the Windows test suite.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    records, stats = prepare(rows, tokenizer, 1024, drop_overlength=True)
    assert stats["selected"] == 2500
    for sample in records:
        supervised = [token for token in sample["labels"] if token != -100]
        assert supervised[-1] == tokenizer.eos_token_id
        assert "fields" in json.loads(tokenizer.decode(supervised[:-1], skip_special_tokens=False))
