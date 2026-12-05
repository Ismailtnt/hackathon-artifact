# Darija Banking Incident Agent

Assistant de déclaration d’incidents de carte et de virement en français, darija arabe et arabizi. Le [brief officiel](data/README.md) décrit les formats, le score et les règles de la banque simulée.

| Niveau | Fonctionnalité |
| --- | --- |
| 1 · Comprendre | Extraction des huit champs, validation Pydantic, normalisation et prédictions JSONL avec reprise. |
| 2 · Converser | Graphe LangGraph avec mémoire par conversation, correction et clarification ciblée. |
| 3 · Agir | Vérification Python, blocage selon le type d’incident, ticket et escalade dans la banque simulée. |

## Démarrer avec uv

Depuis la racine du dépôt, sous Windows ou Linux.

```sh
uv sync --locked --python 3.11
uv run --locked pytest -q
uv run --locked python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

L’application démarre en mode local, sans clé. Choisir un scénario dans la barre latérale. Le [guide de déploiement](docs/DEPLOYMENT.md) décrit la configuration DeepSeek et les commandes propres à chaque système.

## Générer et vérifier une soumission

Remplacer `chemin/test.jsonl` par le fichier reçu. Le format d’entrée attend `id`, `today` et `user_turns`. Pour reprendre une exécution interrompue, relancer la même commande avec le même fichier de sortie.

```sh
uv run --locked python -m scripts.run_inference --input chemin/test.jsonl --output predictions.jsonl --mode offline
uv run --locked python -m scripts.validate_submission --input chemin/test.jsonl --predictions predictions.jsonl
```

## Reproduire l’évaluation

```sh
uv run --locked python -m scripts.benchmark --output-dir results/final
uv run --locked python -m scripts.benchmark --full --output-dir results/final
```

Le score officiel local est de **87,03/100 sur 250 cas dev**. Les prédictions, métriques de travail, clés et journaux sont ignorés par Git. Les modes DeepSeek nécessitent un endpoint autorisé, une clé et une autorisation explicite pour les appels payants.

- [Architecture](docs/ARCHITECTURE.md)
- [Évaluation](docs/EVALUATION.md)
- [Scénarios de démonstration](docs/DEMO_SCENARIOS.md)
- [Rapport final](docs/FINAL_REPORT.md)
- [Suivi des sprints](docs/SPRINTS.md)
