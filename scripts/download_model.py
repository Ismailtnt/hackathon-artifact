import argparse
from pathlib import Path

MODEL = "Qwen/Qwen2.5-3B-Instruct"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-only", action="store_true")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    tokenizer = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "special_tokens_map.json", "chat_template.jinja"]
    files = tokenizer if args.tokenizer_only else [
        *tokenizer, "config.json", "generation_config.json", "*.safetensors",
        "*.safetensors.index.json"
    ]
    print(snapshot_download(repo_id=MODEL, local_dir=args.output, allow_patterns=files))


if __name__ == "__main__":
    main()
