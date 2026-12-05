# Évaluation

Les mesures proviennent de l’évaluateur fourni dans `data/evaluate.py`. Le sous-ensemble de 20 cas utilise la graine 42 et favorise la couverture des styles, statuts, incidents et cas difficiles. Les réponses de référence servent à sélectionner et noter les cas. Seuls `today` et `user_turns` alimentent l’extracteur évalué.

| Version mesurée | Cas | Score /100 | Champs exacts | Hallucinations | Statut exact | F1 manquants | Exact match | Médiane / p95 extraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hors ligne initiale | 20 | 72,40 | 62,04 % | 0,00 % | 65,00 % | 73,68 % | 45,00 % | 0,63 / 1,89 ms |
| Hors ligne initiale | 250 | 74,51 | 67,48 % | 0,00 % | 64,00 % | 72,73 % | 55,20 % | 0,65 / 1,11 ms |
| Hors ligne finale | 20 | 83,91 | 86,11 % | 0,00 % | 75,00 % | 69,57 % | 55,00 % | 0,48 / 1,36 ms |
| Hors ligne finale | 250 | 87,03 | 87,74 % | 0,00 % | 79,20 % | 78,32 % | 68,40 % | 0,62 / 1,22 ms |

La latence mesure l’extraction locale. Sur l’ensemble des 250 cas, l’exactitude des champs est de 95,0 % en arabe, 64,9 % en arabizi et 97,9 % en français. Les montants ont l’exactitude la plus basse parmi les champs (66 %). L’exact match des cas à montants en toutes lettres est de 14,3 % et celui des dates absolues de 37,0 %. Sur 20 cas, la hausse de précision des champs s’accompagne d’une baisse du F1 des champs manquants. Le taux d’hallucination de 0 % est une mesure sur ces échantillons.

Les résultats initiaux sont sous `results/offline/`. Les résultats finaux sont sous `results/final/offline/`. Les fichiers `.analysis.json` contiennent les mesures par champ et par langue. Ces répertoires sont ignorés par Git.

```sh
uv run --locked python -m scripts.benchmark --output-dir results/final
uv run --locked python -m scripts.benchmark --full --output-dir results/final
uv run --locked python -m scripts.analyze_errors --gold data/dev.jsonl --predictions results/final/offline/dev250.jsonl
```

V0 (DeepSeek zero-shot), V1 (DeepSeek hybride) et V2 (TF-IDF + hybride) attendent l’autorisation d’appel payant et la confirmation que l’endpoint peut recevoir les données officielles. Le test de transport automatisé simule la réponse du fournisseur au point d’appel LiteLLM. E5 et le retrieval combiné restent non évalués. Le test caché reste à fournir.
