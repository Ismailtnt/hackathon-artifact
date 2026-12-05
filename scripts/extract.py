"""Level 1 batch extraction with few-shot retrieval, scored by data/evaluate.py.

python3 scripts/extract.py --input dev20.jsonl --out pred20.jsonl            # 3 retrieved examples
python3 scripts/extract.py --input dev20.jsonl --out pred20_k0.jsonl --k 0   # no retrieval
python3 data/evaluate.py --gold dev20.jsonl --pred pred20.jsonl
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import retrieval  # noqa: E402
from src.llm import LLMController  # noqa: E402

FIELDS = ["full_name", "cin", "phone", "incident_type", "incident_date",
          "amount_mad", "card_last4", "city"]

p = argparse.ArgumentParser()
p.add_argument("--input", required=True, help="dev-format jsonl (id, today, user_turns)")
p.add_argument("--out", required=True)
p.add_argument("--k", type=int, default=3, help="retrieved examples, 0 = none")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--no-cache", action="store_true")
p.add_argument("-v", "--verbose", action="store_true")
a = p.parse_args()

llm = LLMController(cache=not a.no_cache, verbose=a.verbose)
retriever = retrieval.get_retriever() if a.k > 0 else None
rows = [json.loads(line) for line in open(a.input, encoding="utf-8") if line.strip()]


def predict(row):
    question = "\n".join(row["user_turns"])
    if retriever:
        messages = retriever.messages(question, row["today"], k=a.k)
    else:
        messages = [{"role": "system",
                     "content": retrieval.system_prompt(row["today"], with_examples=False)},
                    {"role": "user", "content": question}]
    try:
        out = llm.chat_json(messages)
    except Exception as e:  # one failure must not lose the whole run
        print(f"[extract] {row['id']}: {type(e).__name__}: {e}", file=sys.stderr)
        out = {"status": "needs_clarification", "fields": {}, "missing": []}
    fields = out.get("fields") or {}
    return {"id": row["id"], "status": out.get("status"),
            "fields": {f: fields.get(f) for f in FIELDS},
            "missing": out.get("missing") or [], "reply": out.get("reply", "")}


if retriever:  # load the model / build the index once, before the threads start
    retriever.search("init", k=1)
with ThreadPoolExecutor(a.workers) as ex:
    preds = list(ex.map(predict, rows))
with open(a.out, "w", encoding="utf-8") as f:
    for pred in preds:
        f.write(json.dumps(pred, ensure_ascii=False) + "\n")
print(f"wrote {len(preds)} predictions to {a.out} "
      f"(prompt tokens {llm.prompt_tokens}, completion tokens {llm.completion_tokens})",
      file=sys.stderr)
