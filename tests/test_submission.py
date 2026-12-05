import pytest

from scripts.run_inference import run, write_rows
from scripts.validate_submission import validate
from src.offline import OfflineExtractor


def test_submission_and_checkpoint_identity(tmp_path):
    source, output = tmp_path / "test.jsonl", tmp_path / "predictions.jsonl"
    case = {"id": "example", "user_turns": ["J’ai perdu ma carte hier."], "today": "2026-12-05"}
    write_rows(source, [case])
    extractor = OfflineExtractor()
    assert run(source, output, extractor, run_id="offline") == (1, 1)
    assert validate(source, output) == 1
    assert run(source, output, extractor, run_id="offline") == (1, 1)
    case["user_turns"] = ["Mon virement n’est pas arrivé."]
    write_rows(source, [case])
    with pytest.raises(ValueError, match="Checkpoint belongs"):
        run(source, output, extractor, run_id="offline")


def test_rejects_missing_predictions(tmp_path):
    source, output = tmp_path / "test.jsonl", tmp_path / "predictions.jsonl"
    write_rows(source, [{"id": "1"}, {"id": "2"}])
    write_rows(output, [{"id": "1"}])
    with pytest.raises(ValueError, match="IDs must match"):
        validate(source, output)
