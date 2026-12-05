import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from pathlib import Path

from src.config import Settings
from src.extractor import Extractor
from src.llm import DeepSeek, LLMError
from src.schemas import Declaration, InputRow


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp")
    with staging.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(staging, path)


def by_id(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate example IDs.")
    return result


def run(source, output, extractor, workers=1, resume=True):
    if not 1 <= workers <= 16:
        raise ValueError("Concurrency must be between 1 and 16.")
    source, output = Path(source), Path(output)
    metrics_path = output.with_suffix(".metrics.jsonl")
    if (output.resolve() == metrics_path.resolve()
            or any(p.resolve().parent == (Path(__file__).resolve().parents[1] / "data")
                   for p in (output, metrics_path))
            or source.resolve() in {output.resolve(), metrics_path.resolve()}):
        raise ValueError("Choose output paths outside the official data directory.")
    examples = [InputRow.model_validate(row) for row in by_id(read_rows(source)).values()]
    if not examples:
        raise ValueError("Input contains no examples.")
    for example in examples:
        date.fromisoformat(example.today)
    ids = {example.id for example in examples}
    if not resume and (output.exists() or metrics_path.exists()):
        raise ValueError("Choose a new output file for a fresh run.")
    predictions = by_id(read_rows(output)) if output.exists() else {}
    metrics = by_id(read_rows(metrics_path)) if metrics_path.exists() else {}
    if not (predictions.keys() | metrics.keys()) <= ids:
        raise ValueError("Checkpoint IDs do not belong to the input.")
    for row in predictions.values():
        Declaration.model_validate({key: value for key, value in row.items() if key != "id"})

    def predict(example):
        try:
            result, stats = extractor.extract(example.user_turns, example.today)
        except LLMError:
            return example.id, None, None
        return example.id, result, stats

    pending = [example for example in examples if example.id not in predictions]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for identifier, result, stats in pool.map(predict, pending):
            if result is None:
                continue
            metrics[identifier] = {"id": identifier, **asdict(stats)}
            write_rows(metrics_path, metrics.values())
            predictions[identifier] = {"id": identifier, **result.model_dump()}
            write_rows(output, predictions.values())
    return len(predictions), len(examples)


def make_extractor(mode):
    from src.config import Settings

    if mode == "offline":
        from src.offline import OfflineExtractor
        return OfflineExtractor()
    client = DeepSeek(Settings.from_env())
    if mode == "baseline":
        return Extractor(client)
    from src.postprocessor import postprocess
    if mode == "hybrid":
        return Extractor(client, postprocess)
    from src.retriever import Retriever
    return Extractor(client, postprocess, Retriever())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions.jsonl"))
    parser.add_argument("--mode", choices=("baseline", "hybrid", "tfidf", "offline"),
                        default="baseline")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--allow-official-data", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.mode != "offline" and not (args.allow_paid and args.allow_official_data):
        parser.error("Confirm paid calls and organizer authorization for this endpoint.")
    if args.mode != "offline" and not Settings.from_env().api_key:
        parser.error("DeepSeek API key is missing.")
    complete, total = run(args.input, args.output, make_extractor(args.mode),
                          args.workers, not args.fresh)
    print(f"Predictions saved: {complete}/{total}")
    return int(complete != total)


if __name__ == "__main__":
    raise SystemExit(main())
