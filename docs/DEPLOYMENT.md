# Installation Windows et Linux

## Développement Windows

```powershell
uv sync --locked --python 3.11
uv run --locked pytest -q
uv run --locked python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Le groupe `tokenizer` permet de tester le tokenizer officiel sans télécharger les poids Qwen.

```powershell
uv sync --locked --python 3.11 --group tokenizer
uv run --locked --group tokenizer python -m scripts.download_model --tokenizer-only --output cache/qwen-tokenizer
uv run --locked --group tokenizer pytest -q
```

## Entraînement et démonstration Linux

Le [guide Artefact](QLORA_SERVER.md) contient les commandes de transfert, d’installation CUDA, de smoke test, d’entraînement et d’évaluation.

```bash
export HF_HUB_OFFLINE=1
export QWEN_MODEL_DIR="$PWD/artifacts/qwen-base"
export QWEN_ADAPTER_DIR="$PWD/artifacts/qlora-final/adapter"
uv run --locked --group gpu python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Depuis Windows, si le serveur Streamlit reste sur sa boucle locale, ouvrir un tunnel `ssh -L 8501:127.0.0.1:8501 UTILISATEUR@HOTE` puis accéder à `http://127.0.0.1:8501`.

Les secrets, environnements virtuels, caches, poids, journaux et résultats sont ignorés par Git. Le transfert par archive utilise une liste de chemins suivis et s’appuie sur les données déjà déposées par Artefact.
