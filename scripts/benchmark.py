import argparse
import json
from pathlib import Path

from scripts.analyze_errors import analyze
from scripts.run_evaluation import evaluate, select_subset
from scripts.run_inference import MODES, by_id, make_extractor, read_rows, run, write_rows
from src.prompts import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=MODES,
                        default=["offline"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()
    if any(mode != "offline" for mode in args.modes) and (not args.model_dir or args.workers != 1):
        parser.error("Use --model-dir and one worker for local Qwen.")
    if {"finetuned", "hybrid"} & set(args.modes) and not args.adapter:
        parser.error("Specify a fine-tuned --adapter for these modes.")
    source = ROOT / "data" / "dev.jsonl"
    output_root = args.output_dir.resolve()
    data_root = ROOT / "data"
    if output_root == data_root or data_root in output_root.parents:
        parser.error("Choose a benchmark folder outside the official data directory.")
    sample = "dev250" if args.full else "dev20"
    rows = read_rows(source)
    if not args.full:
        rows = select_subset(rows)
        source = output_root / "samples" / f"{sample}.jsonl"
        write_rows(source, rows)
    failed = False
    for mode in dict.fromkeys(args.modes):
        folder = output_root / mode
        predictions = folder / f"{sample}.jsonl"
        count, total = run(source, predictions,
                           make_extractor(mode, args.model_dir, args.adapter, args.max_new_tokens),
                           args.workers, run_id=mode, batch_size=1 if mode == "offline" else args.batch_size)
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
