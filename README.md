# Darija Banking Incident Agent

L’agent traite les incidents de carte et de virement en français, darija arabe et arabizi. Le modèle cible est **Qwen2.5-3B-Instruct avec un adaptateur QLoRA**, entraîné puis chargé sur le GPU Linux Artefact. [Brief et règles de la banque simulée](data/README.md)

- **Niveau 1** · Extraction JSON, validation Pydantic, contrôle de provenance et génération de prédictions avec reprise.
- **Niveau 2** · LangGraph conserve la déclaration, prend en compte les corrections et pose une question à la fois.
- **Niveau 3** · Python applique les règles de vérification, blocage, ticket et escalade dans la banque simulée.

## Développement sous Windows

```powershell
uv sync --locked --python 3.11
uv run --locked pytest -q
uv run --locked python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

L’interface Windows utilise les règles locales pour le développement tant que les chemins Qwen sont absents. Sous Linux, la démonstration finale utilise les deux chemins locaux suivants.

```bash
export HF_HUB_OFFLINE=1
export QWEN_MODEL_DIR="$PWD/artifacts/qwen-base"
export QWEN_ADAPTER_DIR="$PWD/artifacts/qlora-final/adapter"
uv run --locked --group gpu python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Entraînement et test caché

Suivre le [guide de transfert et d’entraînement](docs/QLORA_SERVER.md) pour vérifier CUDA, télécharger les poids sur Artefact et exécuter le smoke test. Une fois l’adaptateur entraîné, lancer la soumission depuis le serveur.

```bash
export HF_HUB_OFFLINE=1
uv run --locked --group gpu python -m scripts.run_inference --input chemin/test.jsonl --output predictions.jsonl --mode hybrid --model-dir artifacts/qwen-base --adapter artifacts/qlora-final/adapter
uv run --locked --group gpu python -m scripts.validate_submission --input chemin/test.jsonl --predictions predictions.jsonl
```

La reprise exige le même fichier d’entrée, le même adaptateur et le même code. Le mode `hybrid` exige explicitement un adaptateur local.

- [Architecture](docs/ARCHITECTURE.md)
- [Évaluation](docs/EVALUATION.md)
- [Démonstration](docs/DEMO_SCENARIOS.md)
- [Installation](docs/DEPLOYMENT.md)
- [Rapport et suivi](docs/FINAL_REPORT.md) · [Sprints](docs/SPRINTS.md)
