# Installation locale · Windows et Linux

Prérequis : uv et Python 3.10 ou 3.11. Lancer les commandes à la racine du dépôt.

## Windows · PowerShell

```powershell
uv sync --locked --python 3.11
uv run --locked pytest -q
uv run --locked python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Pour configurer DeepSeek après autorisation, copier le modèle d’environnement si le fichier local est absent.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

## Linux · shell

```sh
uv sync --locked --python 3.11
uv run --locked pytest -q
uv run --locked python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

```sh
test -f .env || cp .env.example .env
```

La démo hors ligne fonctionne sans clé. Pour DeepSeek, renseigner `DEEPSEEK_API_KEY`, `LITELLM_MODEL` et `DEEPSEEK_API_BASE` si les organisateurs fournissent une URL dédiée. `LLM_TIMEOUT`, `LLM_RETRIES`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS` et `LLM_DISABLE_THINKING` règlent le transport et la génération. Régler `LLM_DISABLE_THINKING=false` pour un endpoint qui refuse le paramètre de pensée. [Mode de pensée DeepSeek](https://api-docs.deepseek.com/guides/thinking_mode/) · [Fournisseur DeepSeek dans LiteLLM](https://docs.litellm.ai/docs/providers/deepseek)

Une fois la clé et les autorisations disponibles, vérifier d’abord le transport sur le cas artificiel.

```sh
uv run --locked python -m scripts.test_llm --allow-paid
```

Les benchmarks avec données officielles demandent en plus `--allow-official-data`. Les résultats, clés et journaux restent locaux. L’interface utilise directement Python et écoute sur la boucle locale dans ces commandes.
