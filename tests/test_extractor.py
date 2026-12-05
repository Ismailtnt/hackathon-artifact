from pathlib import Path

import pytest

from scripts.run_evaluation import select_subset
from scripts.run_inference import read_rows, run, write_rows
from src.config import Settings
from src.extractor import Extractor
from src.llm import DeepSeek, LLMError, Metrics, parse_json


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


def test_litellm_transport_mock_and_retry(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    calls = []

    def completion(**options):
        calls.append(options)
        content = "" if len(calls) == 1 else (
            '{"status":"needs_clarification","fields":{"incident_type":"lost_card"},'
            '"missing":["cin"],"reply":"Quel est votre CIN ?"}'
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=8, completion_tokens=3))

    monkeypatch.setattr(litellm, "completion", completion)
    model = Extractor(DeepSeek(Settings(api_key="artificial-key", api_base="https://example.invalid")))
    result, metrics = model.extract(["J’ai perdu ma carte."], "2026-12-05")
    assert result.fields.incident_type == "lost_card"
    assert (metrics.attempts, metrics.prompt_tokens, metrics.completion_tokens) == (2, 16, 6)
    assert calls[0]["api_base"] == "https://example.invalid"
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    with pytest.raises(LLMError, match="missing"):
        Extractor(DeepSeek(Settings())).extract(["J’ai perdu ma carte."], "2026-12-05")
