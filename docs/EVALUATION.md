# Évaluation

Le benchmark utilise l’évaluateur officiel `data/evaluate.py`. Les 20 cas sont sélectionnés à partir de `dev` avec la graine 42 et couvrent langues, statuts, incidents et cas difficiles. Le prompt reçoit seulement la date de référence et les tours utilisateur.

```bash
export HF_HUB_OFFLINE=1
uv run --locked --group gpu python -m scripts.benchmark --modes base finetuned hybrid --model-dir artifacts/qwen-base --adapter artifacts/qlora-final/adapter --output-dir results/qlora
uv run --locked --group gpu python -m scripts.benchmark --modes hybrid --full --model-dir artifacts/qwen-base --adapter artifacts/qlora-final/adapter --output-dir results/qlora
```

| Variante | 20 cas dev | 250 cas dev |
| --- | --- | --- |
| Qwen base | En attente du GPU | En attente du GPU |
| Qwen avec adaptateur | En attente de l’adaptateur | En attente de l’adaptateur |
| Qwen avec adaptateur et validation hybride | En attente de l’adaptateur | En attente de l’adaptateur |

| Contrôle par règles | Cas dev | Score | Champs exacts | Hallucinations | Statut exact | F1 manquants |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Avant le passage QLoRA | 250 | 87,03 | 87,74 % | 0 % | 79,20 % | 78,32 % |
| Après mise à jour des règles | 250 | 91,43 | 89,70 % | 0 % | 87,60 % | 89,60 % |

Les rapports de contrôle sont sous `results/qlora/final-control/`. La mesure locale de la dernière version est de 0,75 ms en médiane et de 1,25 ms au p95. Les scores QLoRA seront produits par l’exécution serveur. Le test caché est évalué une fois fourni.

Le fichier `training_report.json` de l’entraînement consigne les paramètres entraînables, le nombre d’exemples, les étapes, le temps, la mémoire, l’adaptateur et l’historique de loss. La vue technique de Streamlit affiche la courbe lorsque ce rapport correspond à l’adaptateur chargé. `scripts.analyze_errors` calcule les erreurs par champ et par style ainsi que les latences à partir des métriques locales.
