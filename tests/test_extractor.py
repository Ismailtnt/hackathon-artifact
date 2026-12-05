from pathlib import Path

import pytest

from scripts.run_evaluation import select_subset
from scripts.run_inference import read_rows, run, write_rows
from src.config import Settings
from src.extractor import Extractor
from src.llm import LLMError, LocalLLM, Metrics, parse_json


class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, messages, validate):
        self.calls.append(messages)
        return validate({"status": "needs_clarification", "fields": {"incident_type": "lost_card"},
                         "missing": ["cin"], "reply": "Votre CIN ?"}), Metrics(12)


def test_parser():
    assert parse_json("```json\n{\"a\":1}\n```") == {"a": 1}
    assert parse_json('Answer: {"a":{"b":1}}') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        parse_json("{} {}")
    with pytest.raises(ValueError):
        parse_json("")


def test_resume_and_gold_not_sent(tmp_path):
    source = tmp_path / "input.jsonl"
    pred = tmp_path / "pred.jsonl"
    write_rows(source, [{"id": "1", "today": "2026-12-05", "user_turns": ["Carte perdue"],
                         "gold": {"secret": "gold marker"}}])
    client = FakeClient()
    extract = Extractor(client)
    assert run(source, pred, extract) == (1, 1)
    assert run(source, pred, extract) == (1, 1)
    assert len(client.calls) == 1
    assert "gold marker" not in str(client.calls)
    assert len(read_rows(pred)[0]["fields"]) == 8


def test_subset_reproducible():
    rows = read_rows(Path("data/dev.jsonl"))
    subset = select_subset(rows)
    assert subset == select_subset(rows)
    assert len({row["id"] for row in subset}) == 20
    assert {row["style"] for row in subset} == {row["style"] for row in rows}



def test_local_adapter_identity_and_missing_artifacts(tmp_path):
    from scripts.run_inference import make_extractor

    with pytest.raises(ValueError, match="explicit"):
        make_extractor("hybrid", tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(LLMError, match="incomplete"):
        LocalLLM(Settings(str(tmp_path), str(adapter)))
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"first")
    first = LocalLLM(Settings(str(tmp_path), str(adapter)))
    weights.write_bytes(b"second")
    second = LocalLLM(Settings(str(tmp_path), str(adapter)))
    assert first.identity != second.identity


def test_hybrid_invalid_json_fallback_is_measured():
    from src.postprocessor import postprocess

    class InvalidClient:
        def generate(self, messages, validate):
            return None, Metrics(12, valid_json=False)

    result, metrics = Extractor(InvalidClient(), postprocess).extract(
        ["J’ai perdu ma carte hier."], "2026-12-05"
    )
    assert result.fields.incident_type == "lost_card"
    assert metrics.valid_json is False
