import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import ROOT
from src.retrieval import ExampleRetriever, training_examples


class TestEncoder:
    """Deterministic test vectors; not a substitute for semantic embeddings."""
    def encode(self, texts, **kwargs):
        return np.array([[1., 0.] if "carte" in text else [0., 1.] for text in texts])


class RetrievalTests(unittest.TestCase):
    def test_persistence_search_prompt_and_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "train.jsonl"
            rows = [dict(id=f"train_{i}", today="2026-09-13", style="french",
                         messages=[{"role": "user", "content": text},
                                   {"role": "assistant", "content": json.dumps({"status": status})}])
                    for i, (text, status) in enumerate([
                        ("carte perdue", "needs_clarification"), ("bonjour", "out_of_scope")])]
            source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            db = Path(folder) / "db"
            retriever = ExampleRetriever(db, encoder=TestEncoder(), train_path=source)
            self.assertEqual(retriever.build(source), 2)
            reopened = ExampleRetriever(db, encoder=TestEncoder(), train_path=source)
            self.assertEqual(reopened.search("ma carte", k=1)[0]["id"], "train_0")
            self.assertEqual(reopened.search("bonjour", k=1)[0]["id"], "train_1")
            messages = reopened.messages("ma carte", "2026-12-05", k=1)
            self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
            self.assertIn("2026-09-13", messages[1]["content"])
            self.assertIn("2026-12-05", messages[0]["content"])
            self.assertIn("2026-12-05", messages[-1]["content"])
            source.write_text(json.dumps(rows[0]), encoding="utf-8")
            self.assertEqual(reopened.build(source), 1)
            block = reopened.examples_block("ma carte", k=1)
            self.assertIn("carte perdue", block)
            with self.assertRaises(ValueError):
                ExampleRetriever(db, model_name="different", encoder=TestEncoder())

    def test_auto_build_on_first_search(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "train.jsonl"
            source.write_text(json.dumps(dict(id="train_0", today="2026-09-13", style="french",
                messages=[{"role": "user", "content": "carte perdue"},
                          {"role": "assistant", "content": "{}"}])), encoding="utf-8")
            r = ExampleRetriever(Path(folder) / "db", encoder=TestEncoder(), train_path=source)
            self.assertEqual(r.search("ma carte")[0]["id"], "train_0")

    def test_training_data_and_leakage_guard(self):
        self.assertEqual(len(list(training_examples(ROOT / "data" / "train.jsonl"))), 2500)
        with self.assertRaises(ValueError):
            list(training_examples(ROOT / "data" / "dev.jsonl"))


if __name__ == "__main__":
    unittest.main()
