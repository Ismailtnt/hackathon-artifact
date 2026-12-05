"""Smallest test of the LLM key.

python3 scripts/ask.py "message"          -> plain-text answer
python3 scripts/ask.py --json "message"   -> JSON mode, prints only the "reply" field
python3 scripts/ask.py --json --raw "..." -> JSON mode, prints the whole parsed dict
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import LLMController  # noqa: E402

SYSTEM = ("You are a helpful Moroccan bank assistant; you understand Darija, French and English "
          "and reply in the customer's language. Never ask for a full card number, PIN or CVV.")
JSON_FORMAT = ' Answer in JSON with exactly this shape: {"reply": "<your answer to the customer>"}'

p = argparse.ArgumentParser()
p.add_argument("message")
p.add_argument("--json", action="store_true", help="use JSON mode, print the reply text")
p.add_argument("--raw", action="store_true", help="with --json: print the whole parsed dict")
a = p.parse_args()

llm = LLMController(verbose=True)
if a.json:
    msgs = [{"role": "system", "content": SYSTEM + JSON_FORMAT},
            {"role": "user", "content": a.message}]
    obj = llm.chat_json(msgs)
    print(json.dumps(obj, ensure_ascii=False, indent=2) if a.raw else obj.get("reply", obj))
else:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": a.message}]
    print(llm.chat(msgs))
