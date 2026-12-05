import argparse
from dataclasses import asdict
from pathlib import Path

from scripts.run_inference import make_extractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    extractor = make_extractor("finetuned" if args.adapter else "base", args.model_dir, args.adapter)
    result, metrics = extractor.extract(["Bonjour, j’ai perdu ma carte hier."], "2026-12-05")
    if not metrics.valid_json or result.fields.incident_type != "lost_card":
        raise SystemExit("Qwen did not return valid expected output for the synthetic smoke case.")
    print(result.model_dump_json())
    print(asdict(metrics))
    if args.adapter:
        print(f"Active PEFT adapter: {args.adapter.name} · {extractor.client.identity[-1][1]}")


if __name__ == "__main__":
    main()
