# Rapport final · Adaptation QLoRA

Le code d’entraînement, d’inférence et de démonstration est prêt pour Linux Artefact. La validation sur Tesla T4 et les scores Qwen restent en attente de l’exécution serveur.

## Mesures locales

| Contrôle | Résultat |
| --- | --- |
| Conversations train valides | 2 500 avec les rôles system, user et assistant |
| Langues train | 1 264 arabe, 604 arabizi, 632 français |
| Statuts train | 1 470 complets, 948 à clarifier, 82 hors périmètre |
| Longueur avec le tokenizer officiel | 539 à 719 tokens, p95 de 682, aucune exclusion à 1 024 |
| Masquage de la loss | Exactitude de la réponse assistant testée sur les 2 500 conversations |
| Smoke API CPU | Étape TRL et sauvegarde/rechargement PEFT sur un petit Qwen synthétique, modification des logits confirmée |
| Tests du projet | 30 réussis sous Python 3.11 et Python 3.10 |
| Contrôle par règles sur dev | 91,43/100 sur 250 cas, 250 prédictions contrôlées |

Les mesures du mode par règles servent au contrôle de régression. L’arabizi (65,1 % d’exactitude des champs) et les montants (71 % toutes langues confondues) restent les cas les plus difficiles dans ce mode.

## Hyperparamètres du run serveur

Qwen2.5-3B-Instruct est chargé en 4 bits NF4 avec double quantification, calcul FP16 et BF16 désactivé. LoRA utilise (r=16), alpha 32 et dropout 0,05. Le taux d’apprentissage est de 0,0002, le batch de 1, l’accumulation de 8 et la longueur maximale de 1 024 tokens. Le gradient checkpointing est activé. L’optimiseur initial est paged AdamW 8-bit, la graine est 42 et la sauvegarde intervient toutes les 25 étapes. Le smoke utilise une accumulation réduite à deux micro-batches.

La durée du fine-tuning 3B, la mémoire T4, le nombre réel de paramètres entraînables, les exemples effectivement utilisés, la loss, le checkpoint retenu et les scores avant/après seront renseignés à partir de `training_report.json` et des rapports du benchmark. Le smoke CPU n’entraîne pas les poids publics Qwen.

- [Transfert, entraînement et benchmark Artefact](QLORA_SERVER.md)
- [Architecture](ARCHITECTURE.md)
- [Mesures et reproductibilité](EVALUATION.md)
- [Démonstration](DEMO_SCENARIOS.md)
- [Suivi des sprints](SPRINTS.md)
