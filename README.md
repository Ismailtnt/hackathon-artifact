# Darija banking incident agent

Le [brief du hackathon](data/README.md) décrit les trois niveaux et les règles de la banque simulée.

## Sprint 0 · Installation locale

Depuis la racine du dépôt, avec Python 3.11 et PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Renseignez `DEEPSEEK_API_KEY` dans `.env` pour les futurs appels à DeepSeek. Le modèle configuré par défaut est `deepseek/deepseek-flash`. Git ignore `.env` et les traces locales dans `data/actions_log.jsonl`. [Documentation DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/) · [Configuration LiteLLM](https://docs.litellm.ai/docs/providers/deepseek)

## Vérification hors ligne

L’évaluateur officiel peut être testé sans clé API sur les 250 exemples de développement, avec un fichier de prédictions vide.

```powershell
$sprint0Predictions = New-TemporaryFile
try {
    .\.venv\Scripts\python.exe data/evaluate.py --gold data/dev.jsonl --pred $sprint0Predictions.FullName
} finally {
    Remove-Item -LiteralPath $sprint0Predictions.FullName
}
```

Avec un fichier vide, l’évaluateur doit afficher `20.0 / 100` et `250` prédictions manquantes.

Le Sprint 1 ajoutera l’extraction DeepSeek via LiteLLM et la validation Pydantic. Le Sprint 2 ajoutera la conversation LangGraph dans Streamlit et les actions sur la banque simulée. FastAPI pourra être ajouté si une interface HTTP indépendante devient nécessaire.
