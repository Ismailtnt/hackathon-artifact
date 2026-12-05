"""Talk to the Level 3 agent (with bank tools).

python3 scripts/chat.py                       -> interactive chat (Ctrl-D or 'exit' to quit)
python3 scripts/chat.py "Salam, tsr9at ..."   -> one message, prints the answer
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
a = p.parse_args()

llm = LLMController(verbose=not a.quiet)
history = agent.new_conversation(a.today)

if a.message:
    answer, _ = agent.respond(llm, history, a.message)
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
        answer, history = agent.respond(llm, history, msg)
        print(f"bot> {answer}\n")
