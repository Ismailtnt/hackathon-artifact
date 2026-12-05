"""Smallest test of the LLM key: python3 scripts/ask.py [--json] "message" """
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import LLMController  # noqa: E402

SYSTEM = "You are a helpful Moroccan bank assistant; you understand Darija, French and English."

p = argparse.ArgumentParser()
p.add_argument("message")
p.add_argument("--json", action="store_true", help="JSON mode, print the parsed dict")
a = p.parse_args()

llm = LLMController(verbose=True)
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": a.message}]
if a.json:
    print(json.dumps(llm.chat_json(msgs), ensure_ascii=False, indent=2))
else:
    print(llm.chat(msgs))
