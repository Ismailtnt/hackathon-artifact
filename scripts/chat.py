"""Talk to the Level 2/3 agent with the bank tools.

python3 scripts/chat.py                       -> interactive chat (Ctrl-D or 'exit' to quit)
python3 scripts/chat.py "Salam, tsr9at ..."   -> one message, prints the answer

--mode pipeline (default): the model only extracts the JSON (what the fine-tuned Qwen was
    trained for) and code applies the bank rules and calls the tools.
--mode tools: native function calling, the model decides the tool calls (DeepSeek).
Tool calls are written to actions_log.jsonl. Delete it before the demo (or use --fresh-log).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import tools  # noqa: E402
from src.llm import LLMController  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("message", nargs="?")
p.add_argument("--mode", choices=["pipeline", "tools"], default=os.getenv("AGENT_MODE", "pipeline"))
p.add_argument("--today", help="YYYY-MM-DD, default: real date")
p.add_argument("-q", "--quiet", action="store_true", help="hide token usage and tool calls")
p.add_argument("--debug", action="store_true", help="pipeline: print the extraction and declaration")
p.add_argument("--fresh-log", action="store_true", help="delete actions_log.jsonl first")
p.add_argument("--rag", type=int, default=0, metavar="K",
               help="add K retrieved train examples (needs requirements-rag.txt), default 0")
a = p.parse_args()

if a.fresh_log and os.path.exists(tools.bank_tools.LOG_PATH):
    os.remove(tools.bank_tools.LOG_PATH)
llm = LLMController(verbose=not a.quiet)
retriever = None
if a.rag > 0:
    from src.retrieval import get_retriever
    retriever = get_retriever()
if not a.quiet:
    print(f"[chat] mode={a.mode} model={llm.model} log={tools.bank_tools.LOG_PATH}", file=sys.stderr)

if a.mode == "pipeline":
    from src.level3 import pipeline
    state = pipeline.new_state(a.today)

    def reply(msg):
        answer = pipeline.step(llm, state, msg, retriever, a.rag)
        if a.debug:
            print("[debug] extraction:", json.dumps(state["last_extraction"], ensure_ascii=False),
                  file=sys.stderr)
            print("[debug] declaration:", json.dumps(state["decl"], ensure_ascii=False),
                  f"verified={state['verified']} blocked={state['blocked']} "
                  f"ticket={state['ticket']} escalated={state['escalated']}", file=sys.stderr)
        return answer
else:
    from src.level3 import agent
    history = agent.new_conversation(a.today)

    def reply(msg):
        global history
        answer, history = agent.respond(llm, history, msg, retriever, a.rag or 3)
        return answer

if a.message:
    print(reply(a.message))
    sys.exit()
while True:
    try:
        msg = input("you> ").strip()
    except EOFError:
        break
    if msg.lower() in ("exit", "quit"):
        break
    if msg:
        print(f"bot> {reply(msg)}\n")
