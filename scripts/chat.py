"""Talk to the Level 3 agent (with bank tools).

python3 scripts/chat.py                       -> interactive chat (Ctrl-D or 'exit' to quit)
python3 scripts/chat.py "Salam, tsr9at ..."   -> one message, prints the answer
Every message triggers a similarity search over train.jsonl; the 3 closest examples are
shown to the model for that turn (--k N to change, --no-rag to disable).
Tool calls are printed to stderr and written to actions_log.jsonl.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.level3 import agent  # noqa: E402
from src.llm import LLMController  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("message", nargs="?")
p.add_argument("--today", help="YYYY-MM-DD, default: real date")
p.add_argument("-q", "--quiet", action="store_true", help="hide token usage and tool calls")
p.add_argument("--k", type=int, default=3, help="retrieved examples per message (default 3)")
p.add_argument("--no-rag", action="store_true", help="disable few-shot retrieval")
p.add_argument("--show-examples", action="store_true", help="print retrieved example ids")
a = p.parse_args()

llm = LLMController(verbose=not a.quiet)
history = agent.new_conversation(a.today)
retriever = None
if not a.no_rag:
    from src.retrieval import get_retriever
    retriever = get_retriever()
    if a.show_examples:
        _block = retriever.examples_block
        def _logged(q, k=3):
            for ex in retriever.search(q, k=k):
                print(f"[rag] {ex['id']} sim={ex['similarity']:.3f} {ex['question'][:70]!r}",
                      file=sys.stderr)
            return _block(q, k=k)
        retriever.examples_block = _logged

if a.message:
    answer, _ = agent.respond(llm, history, a.message, retriever, a.k)
    print(answer)
    sys.exit()

while True:
    try:
        msg = input("you> ").strip()
    except EOFError:
        break
    if msg.lower() in ("exit", "quit"):
        break
    if msg:
        answer, history = agent.respond(llm, history, msg, retriever, a.k)
        print(f"bot> {answer}\n")
