# Darija banking incident agent

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env && chmod 600 .env   # put DEEPSEEK_API_KEY in .env
python3 scripts/ask.py "Bonjour, test"   # checks the key
python3 -m src.retrieval build           # embeds data/train.jsonl once (downloads the model)
```

## Layout

| Path | What |
|---|---|
| `src/config.py` | loads `.env` (`DEEPSEEK_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`) |
| `src/llm.py` | `LLMController`: `chat`, `chat_json`, `chat_tools` (retries, cache, thread-safe) |
| `src/retrieval.py` | few-shot retrieval: the 3 train examples most similar to the customer's message |
| `src/tools.py` | loads `data/bank_tools.py` for function calling |
| `src/level3/agent.py` | conversational agent with bank tools + retrieved examples on every turn |
| `scripts/chat.py` | talk to the agent (`--k N`, `--no-rag`, `--show-examples`) |
| `scripts/extract.py` | Level 1 batch extraction on a dev-format file, for `data/evaluate.py` |

## Few-shot retrieval

Every customer message triggers a similarity search: it is embedded with
`intfloat/multilingual-e5-small` and the 3 closest of the 2,500 train customer messages
are retrieved from a persistent local Chroma database (`cache/examples/`), together with
their gold JSON answer, language style and reference date. Dev data is never indexed.

- **Level 1** (`scripts/extract.py`): prompt = dataset system prompt + 3 (question, gold
  answer) pairs + the new question. Each example keeps its own reference date.
- **Level 3** (`scripts/chat.py`): the 3 examples are added as a system message for that turn
  only (not stored in history). The search uses everything the customer said so far, so a
  bare follow-up like "BJ482910" still finds examples about the right incident.

The index is built automatically on first use if `cache/examples/` is empty.

```bash
python3 -m src.retrieval search "Salam, la carte dyali tser9at lbare7" --k 3
python3 -m src.retrieval prompt "J'ai perdu ma carte hier" --today 2026-12-05
```

Measure whether retrieval helps before trusting it (Darija/Arabizi quality of E5 is not guaranteed):

```bash
head -n 50 data/dev.jsonl > dev50.jsonl
python3 scripts/extract.py --input dev50.jsonl --out pred_k3.jsonl          # 3 examples
python3 scripts/extract.py --input dev50.jsonl --out pred_k0.jsonl --k 0    # none
python3 data/evaluate.py --gold dev50.jsonl --pred pred_k3.jsonl
python3 data/evaluate.py --gold dev50.jsonl --pred pred_k0.jsonl
```

To try another embedding model use `--model intfloat/multilingual-e5-base --db cache/e5-base`;
never mix embeddings from different models in one database.

Tests (fake vectors, no model download): `python3 -m unittest -v tests.test_retrieval`
