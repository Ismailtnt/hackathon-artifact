import argparse
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from scripts.run_inference import by_id, read_rows, write_rows
from src.prompts import ROOT


def select_subset(rows, size=20, seed=42):
    if not 1 <= size <= len(rows):
        raise ValueError("Subset size is outside the dataset.")
    remaining = list(rows)
    random.Random(seed).shuffle(remaining)
    selected = []
    seen = Counter()

    def labels(row):
        yield "style", row.get("style")
        yield "status", row["gold"]["status"]
        yield "incident", row["gold"]["fields"]["incident_type"]
        yield from (("tag", tag) for tag in set(row.get("tags", [])))

    for _ in range(size):
        index = max(range(len(remaining)),
                    key=lambda i: sum(1 / (1 + seen[tag]) ** 2
                                      for tag in sorted(labels(remaining[i]), key=str)))
        choice = remaining.pop(index)
        selected.append(choice)
        seen.update(labels(choice))
    return selected


def evaluate(gold, predictions, report=None):
    if by_id(read_rows(gold)).keys() != by_id(read_rows(predictions)).keys():
        raise ValueError("Gold and predictions must have exactly the same unique IDs.")
    cmd = [sys.executable, str(ROOT / "data" / "evaluate.py"),
           "--gold", str(gold), "--pred", str(predictions)]
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--json", str(report)])
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=ROOT / "data" / "dev.jsonl", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--subset-output", type=Path)
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.subset_output:
        root = ROOT / "data"
        if args.subset_output.resolve().parent == root or args.gold.resolve() == args.subset_output.resolve():
            parser.error("Write subsets outside the official data directory.")
        write_rows(args.subset_output, select_subset(read_rows(args.gold), args.size, args.seed))
    if args.predictions:
        if args.report and (args.report.resolve().parent == ROOT / "data"
                            or args.report.resolve() in {args.gold.resolve(), args.predictions.resolve()}):
            parser.error("Choose a separate output file outside the official data directory.")
        evaluate(args.subset_output or args.gold, args.predictions, args.report)
    elif not args.subset_output:
        parser.error("Specify --predictions or --subset-output.")


if __name__ == "__main__":
    main()
