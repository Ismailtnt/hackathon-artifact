import argparse
import json
from pathlib import Path

from scripts.analyze_errors import analyze
from scripts.run_evaluation import evaluate, select_subset
from scripts.run_inference import by_id, make_extractor, read_rows, run, write_rows
from src.config import Settings
from src.prompts import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=["baseline", "hybrid", "tfidf", "offline"],
                        default=["offline"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--allow-official-data", action="store_true")
    args = parser.parse_args()
    if any(mode != "offline" for mode in args.modes):
        if not (args.allow_paid and args.allow_official_data):
            parser.error("Confirm paid calls and organizer authorization for this endpoint.")
        if not Settings.from_env().api_key:
            parser.error("DeepSeek API key is missing.")
    source = ROOT / "data" / "dev.jsonl"
    sample = "dev250" if args.full else "dev20"
    rows = read_rows(source)
    if not args.full:
        rows = select_subset(rows)
        source = ROOT / "results" / "samples" / f"{sample}.jsonl"
        write_rows(source, rows)
    failed = False
    for mode in dict.fromkeys(args.modes):
        folder = ROOT / "results" / mode
        predictions = folder / f"{sample}.jsonl"
        count, total = run(source, predictions, make_extractor(mode), args.workers)
        if count != total:
            failed = True
            print(f"{mode}: {count}/{total}. Checkpoint retained.")
            continue
        report = folder / f"{sample}.json"
        print(f"Evaluation: {mode}", flush=True)
        evaluate(source, predictions, report)
        detail = analyze(by_id(rows), by_id(read_rows(predictions)),
                         read_rows(predictions.with_suffix(".metrics.jsonl")))
        (folder / f"{sample}.analysis.json").write_text(
            json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(detail["latency_ms"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
