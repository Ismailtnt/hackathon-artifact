"""Level 1 batch extraction (same prompt format as train.jsonl), scored by data/evaluate.py.

python3 scripts/extract.py --input dev20.jsonl --out pred20.jsonl
python3 data/evaluate.py --gold dev20.jsonl --pred pred20.jsonl
python3 scripts/extract.py --input test.jsonl --out predictions.jsonl   # hidden test set
Add --rag 3 for retrieved few-shot examples (needs requirements-rag.txt).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.extraction import extract  # noqa: E402
from src.llm import LLMController  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--input", required=True, help="dev/test-format jsonl (id, today, user_turns)")
p.add_argument("--out", required=True)
p.add_argument("--rag", type=int, default=0, metavar="K", help="retrieved examples, default 0")
p.add_argument("--workers", type=int, default=8)
p.add_argument("--no-cache", action="store_true")
p.add_argument("-v", "--verbose", action="store_true")
a = p.parse_args()

llm = LLMController(cache=not a.no_cache, verbose=a.verbose)
retriever = None
if a.rag > 0:
    from src.retrieval import get_retriever
    retriever = get_retriever()
    retriever.search("init", k=1)  # load the model / build the index before the threads start
rows = [json.loads(line) for line in open(a.input, encoding="utf-8") if line.strip()]


def predict(row):
    out = extract(llm, row["user_turns"], row["today"], retriever, a.rag)
    return {"id": row["id"], **out}


with ThreadPoolExecutor(a.workers) as ex:
    preds = list(ex.map(predict, rows))
with open(a.out, "w", encoding="utf-8") as f:
    for pred in preds:
        f.write(json.dumps(pred, ensure_ascii=False) + "\n")
print(f"wrote {len(preds)} predictions to {a.out} with {llm.model} "
      f"(prompt tokens {llm.prompt_tokens}, completion tokens {llm.completion_tokens})",
      file=sys.stderr)
