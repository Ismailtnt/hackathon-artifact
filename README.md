# Darija banking incident agent

The VM only needs `openai` + `python-dotenv`. The model runs behind any OpenAI-compatible
server: DeepSeek, or **our fine-tuned Qwen 3B** served by vLLM / Ollama / llama.cpp
(possibly on another machine with a GPU).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env && chmod 600 .env     # then edit .env (see below)
```

## Plugging in the fine-tuned Qwen

1. Serve it (on the GPU machine), with **one** of:

   ```bash
   # merged model (base + LoRA merged and saved)
   vllm serve ./qwen-ft-merged --served-model-name qwen-ft --port 8000 --max-model-len 4096
   # base model + LoRA adapter
   vllm serve Qwen/Qwen2.5-3B-Instruct --enable-lora --lora-modules qwen-ft=./qwen-ft-adapter --port 8000
   # GGUF with Ollama (Modelfile: FROM ./qwen-ft.gguf)
   ollama create qwen-ft -f Modelfile
   ```

2. Point `.env` to it:

   ```
   LLM_BASE_URL=http://localhost:8000/v1      # or http://<gpu-host>:8000/v1, Ollama: :11434/v1
   LLM_MODEL=qwen-ft
   LLM_API_KEY=EMPTY                          # or the --api-key given to vLLM
   LLM_JSON_MODE=1                            # set 0 if the server rejects response_format
   AGENT_MODE=pipeline
   ```

3. Check and score it:

   ```bash
   curl -s $LLM_BASE_URL/models                 # the server answers
   head -n 50 data/dev.jsonl > dev50.jsonl
   python3 scripts/extract.py --input dev50.jsonl --out pred50.jsonl
   python3 data/evaluate.py --gold dev50.jsonl --pred pred50.jsonl
   ```

**Prompt contract (must match the fine-tuning data):** the model receives exactly the
train.jsonl format, i.e. `system` = the dataset's system prompt ending with
`Today's date is YYYY-MM-DD.`, `user` = the customer's messages joined with line breaks, and
must answer the JSON `{"status", "fields", "missing", "reply"}`. Fine-tune with the same chat
template that the server applies (the base model's). `<think>...</think>` blocks are stripped.

## Running

| Command | What |
|---|---|
| `python3 scripts/extract.py --input X.jsonl --out predictions.jsonl` | Level 1, batch (dev / hidden test) |
| `python3 scripts/chat.py --fresh-log` | Level 2 + 3 live demo (jury types as the customer) |
| `python3 scripts/chat.py --debug` | same, prints the extraction and the declaration each turn |
| `python3 scripts/chat.py --mode tools` | native function calling instead (DeepSeek) |
| `python3 scripts/ask.py "..."` | raw call to the model (sanity check) |

### Level 3 in `pipeline` mode (default)

A 3B model fine-tuned on extraction is not trained to call tools, so **the model only
extracts, and code applies the bank rules** (`src/level3/pipeline.py`):

1. every turn the model re-reads all customer messages and returns the JSON; code merges it
   into the declaration (last value counts) and drops values failing `banking_schema` checks;
2. **verify**: `find_customer(cin)`, name **or** phone must match, card must be theirs;
   on mismatch ask the customer to check once, then `escalate_to_human`;
3. **lost / stolen / unrecognized transaction**: `block_card` as soon as verified, even if
   other fields are still missing; swallowed card: no blocking;
4. ask for **one** missing field at a time, in the customer's language and script;
5. complete + verified: `create_ticket`, give the ticket number; amount > 10,000 DH:
   also `escalate_to_human`;
6. the model never chooses a tool, so "block all the cards of CIN X" can't trigger anything.

Tool calls go to `actions_log.jsonl` (`--fresh-log` deletes it before the demo).

## Layout

| Path | What |
|---|---|
| `src/config.py` | `.env`: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_JSON_MODE` |
| `src/llm.py` | `LLMController`: `chat`, `chat_json`, `chat_tools` (retries, cache, thread-safe) |
| `src/extraction.py` | train.jsonl-format prompt + `extract()` (Level 1, used by both modes) |
| `src/level3/pipeline.py` | rules-in-code agent with the bank tools (for the fine-tuned model) |
| `src/level3/agent.py` | native tool-calling agent (`--mode tools`) |
| `src/tools.py` | loads `data/bank_tools.py` |
| `src/retrieval.py` | optional few-shot retrieval, see below |

## Optional: few-shot retrieval

Not needed with the fine-tuned model and not installed by default.
`pip install -r requirements-rag.txt`, then add `--rag 3` to `extract.py` / `chat.py`.
Details in `src/retrieval.py`; tests: `python3 -m unittest -v tests.test_retrieval`.
