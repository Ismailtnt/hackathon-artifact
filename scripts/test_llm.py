import argparse
from dataclasses import asdict

from src.config import Settings
from src.extractor import Extractor
from src.llm import DeepSeek


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-paid", action="store_true", required=True)
    parser.parse_args()
    result, metrics = Extractor(DeepSeek(Settings.from_env())).extract(
        ["Bonjour, j’ai perdu ma carte hier."], "2026-12-05"
    )
    if result.fields.incident_type != "lost_card":
        raise SystemExit("Unexpected incident on the synthetic smoke test.")
    print(result.model_dump_json())
    print(asdict(metrics))


if __name__ == "__main__":
    main()
