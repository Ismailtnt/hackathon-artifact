import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from data.banking_schema import FIELDS, normalize_field
from scripts.run_inference import by_id, read_rows


def analyze(gold, predictions, metrics):
    by_field = defaultdict(lambda: {"total": 0, "correct": 0, "invented": 0})
    if gold.keys() != predictions.keys():
        raise ValueError("Prediction IDs differ from gold.")
    for identifier, row in gold.items():
        expected = row["gold"]["fields"]
        predicted = predictions[identifier]["fields"]
        for field in FIELDS:
            target = normalize_field(field, expected.get(field))
            proposed = normalize_field(field, predicted.get(field))
            for group in (f"field/{field}", f"style/{row.get('style')}/{field}"):
                stats = by_field[group]
                stats["total"] += target is not None
                stats["correct"] += target is not None and proposed == target
                stats["invented"] += target is None and proposed is not None
    table = pd.DataFrame.from_dict(by_field, orient="index").sort_index()
    if table.empty:
        raise ValueError("No examples to analyze.")
    table["accuracy"] = table.correct / table.total.replace(0, float("nan"))
    latency = pd.Series([row["latency_ms"] for row in metrics if row["id"] in gold], dtype=float)
    attempts = pd.Series([row["attempts"] for row in metrics if row["id"] in gold], dtype=int)
    generations = [row for row in metrics if row["id"] in gold and row.get("prompt_tokens") is not None]
    return {
        "by_field_and_style": json.loads(table.to_json(orient="index")),
        "latency_ms": {"n": int(len(latency)), "median": float(latency.median()) if len(latency) else None,
                       "p95": float(latency.quantile(0.95)) if len(latency) else None},
        "attempts": int(attempts.sum()),
        "model_generations": len(generations),
        "invalid_model_json": sum(not row.get("valid_json", True) for row in generations),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    gold = by_id(read_rows(args.gold))
    pred = by_id(read_rows(args.predictions))
    metrics_path = args.predictions.with_suffix(".metrics.jsonl")
    print(json.dumps(analyze(gold, pred, read_rows(metrics_path) if metrics_path.exists() else []),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
