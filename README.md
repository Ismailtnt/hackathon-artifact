# Darija banking incident agent

Question embeddings and few-shot retrieval use `intfloat/multilingual-e5-small`
and a persistent local Chroma vector database. The multilingual model is a
starting baseline for Arabic/French; Darija and Arabizi quality must be measured
on dev before treating retrieval as reliable. See the
[model card](https://huggingface.co/intfloat/multilingual-e5-small).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python retrieval.py build
python retrieval.py search "Salam, la carte dyali tser9at lbare7" --k 4
python retrieval.py prompt "Salam, la carte dyali tser9at lbare7" --today 2026-12-05 --k 4
```

The first build downloads the model; subsequent use runs locally. Vectors and
example payloads are saved in `cache/examples/`. Only the 2,500 training customer
messages are embedded, using E5's `passage: ` prefix. Search uses `query: ` and
cosine similarity. Expected answers, language style, and reference dates are
stored alongside each question. Dev data is never indexed. Rebuilding upserts
existing IDs and removes examples no longer present in the input file.

Use the resulting messages directly with your LLM's chat API:

```python
from retrieval import ExampleRetriever

retriever = ExampleRetriever()
messages = retriever.messages(
    "J'ai perdu ma carte hier", today="2026-12-05", k=4
)
# Pass messages to your chosen chat model, then validate its JSON output.
```

Each demonstration includes its own reference date so relative-date answers stay
meaningful. The final question uses the supplied `today`. Retrieval scores are
similarity scores, not confidence probabilities. Optional `--style french`,
`--style arabic`, or `--style arabizi` restricts the candidate examples. No LLM
provider or API key is required until you send the assembled prompt to an LLM.
For model experiments, use `--model intfloat/multilingual-e5-base` with a separate
`--db cache/e5-base` directory; never mix embeddings from different models.

Run integration checks with `python -m unittest -v test_retrieval.py`. These use
test vectors to check Chroma persistence and prompt assembly without downloading
a model; they do not measure semantic retrieval quality. Compare dev extraction
scores with and without retrieved examples using `data/evaluate.py` before
choosing the final model and number of examples.
