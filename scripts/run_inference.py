import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from hashlib import sha256
from pathlib import Path

from src.config import Settings
from src.extractor import Extractor
from src.llm import LLMError, LocalLLM
from src.prompts import ROOT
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


def checkpoint_signature(examples, extractor, run_id):
    digest = sha256()
    settings = getattr(getattr(extractor, "client", None), "settings", None)
    config = asdict(settings) if settings else {}
    identity = getattr(getattr(extractor, "client", None), "identity", None)
    payload = [run_id, type(extractor).__name__, config, identity, [item.model_dump() for item in examples]]
    digest.update(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for path in sorted((ROOT / "src").rglob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def run(source, output, extractor, workers=1, resume=True, run_id=None, batch_size=1):
    if not 1 <= workers <= 16:
        raise ValueError("Concurrency must be between 1 and 16.")
    if not 1 <= batch_size <= 8 or (batch_size > 1 and not hasattr(extractor, "extract_batch")):
        raise ValueError("GPU batch size must be between 1 and 8; the rules mode uses batches of one.")
    source, output = Path(source), Path(output)
    metrics_path = output.with_suffix(".metrics.jsonl")
    checkpoint = output.with_suffix(".checkpoint.json")
    destinations = {p.resolve() for p in (output, metrics_path, checkpoint)}
    if (len(destinations) != 3 or any((ROOT / "data") in p.parents for p in destinations)
            or source.resolve() in destinations):
        raise ValueError("Choose output paths outside the official data directory.")
    examples = [InputRow.model_validate(row) for row in by_id(read_rows(source)).values()]
    if not examples:
        raise ValueError("Input contains no examples.")
    for example in examples:
        date.fromisoformat(example.today)
    ids = {example.id for example in examples}
    if not resume and any(path.exists() for path in (output, metrics_path, checkpoint)):
        raise ValueError("Choose a new output file for a fresh run.")
    fingerprint = {"signature": checkpoint_signature(examples, extractor, run_id)}
    if checkpoint.exists():
        if read_rows(checkpoint) != [fingerprint]:
            raise ValueError("Checkpoint belongs to another input, configuration or code version.")
    elif output.exists() or metrics_path.exists():
        raise ValueError("Existing files lack checkpoint metadata. Choose a new output path.")
    else:
        write_rows(checkpoint, [fingerprint])
    predictions = by_id(read_rows(output)) if output.exists() else {}
    metrics = by_id(read_rows(metrics_path)) if metrics_path.exists() else {}
    if not (predictions.keys() | metrics.keys()) <= ids:
        raise ValueError("Checkpoint IDs do not belong to the input.")
    for row in predictions.values():
        Declaration.model_validate({key: value for key, value in row.items() if key != "id"})

    def predict(example):
        try:
            result, stats = extractor.extract(example.user_turns, example.today)
        except LLMError as error:
            print(str(error))
            return example.id, None, None
        return example.id, result, stats

    def save(identifier, result, stats):
        if result is not None:
            metrics[identifier] = {"id": identifier, **asdict(stats)}
            write_rows(metrics_path, metrics.values())
            predictions[identifier] = {"id": identifier, **result.model_dump()}
            write_rows(output, predictions.values())

    pending = [example for example in examples if example.id not in predictions]
    if batch_size > 1:
        for offset in range(0, len(pending), batch_size):
            chunk = pending[offset:offset + batch_size]
            try:
                outcomes = extractor.extract_batch([(row.user_turns, row.today) for row in chunk])
            except LLMError as error:
                print(str(error))
                break
            for row, outcome in zip(chunk, outcomes):
                if outcome is not None:
                    save(row.id, *outcome)
    elif workers == 1:
        for example in pending:
            save(*predict(example))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for outcome in pool.map(predict, pending):
                save(*outcome)
    return len(predictions), len(examples)


MODES = ("base", "finetuned", "hybrid", "offline")


def make_extractor(mode, model_dir=None, adapter=None, max_new_tokens=384):
    if mode == "offline":
        from src.offline import OfflineExtractor
        return OfflineExtractor()
    if not model_dir:
        raise ValueError("Supply --model-dir for local Qwen inference.")
    if mode not in MODES or (mode != "base" and not adapter):
        raise ValueError("The fine-tuned mode requires an explicit --adapter.")
    client = LocalLLM(Settings(str(model_dir), str(adapter) if mode != "base" else None, max_new_tokens))
    if mode == "hybrid":
        from src.postprocessor import postprocess
        return Extractor(client, postprocess)
    return Extractor(client)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions.jsonl"))
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.mode != "offline" and args.workers != 1:
        parser.error("Use --batch-size for GPU inference, with one worker.")
    try:
        extractor = make_extractor(args.mode, args.model_dir, args.adapter, args.max_new_tokens)
        complete, total = run(args.input, args.output, extractor, args.workers,
                              not args.fresh, args.mode, args.batch_size)
    except (ValueError, LLMError) as error:
        parser.error(str(error))
    print(f"Predictions saved: {complete}/{total}")
    return int(complete != total)


if __name__ == "__main__":
    raise SystemExit(main())
