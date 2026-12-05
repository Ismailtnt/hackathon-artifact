# Suivi de l’adaptation QLoRA

Le Sprint 0 reste dans l’historique Git. Cette série adapte le code déjà livré à la nouvelle obligation de modèle entraîné localement.

| Sprint | Validation locale | Validation restante |
| --- | --- | --- |
| 1 | Dataset officiel, masquage avec le vrai tokenizer, configuration T4, archive d’entraînement et smoke CPU de l’API TRL/PEFT | Smoke QLoRA sur la Tesla T4 |
| 2 | Chargement local, sélection et empreinte PEFT, génération bornée, batch et reprise | Génération sur GPU avec les poids Qwen et l’adaptateur entraîné |
| 3 | Validation hybride, provenance, normalisations et évaluateur officiel en mode de contrôle | Comparaison des trois variantes Qwen |
| 4 | Tests multi-tours, corrections et isolation LangGraph | Démonstration complète avec les poids entraînés |
| 5 | Tests d’actions simulées, provenance, protection contre l’injection et idempotence | Démonstration complète avec les poids entraînés |
| 6 | Streamlit, scénarios, état modèle et erreur explicite si l’adaptateur manque | Métriques et courbe du run Artefact |
| 7 | Scripts de transfert et de soumission, contrôles Python 3.10 et 3.11, documentation | Rapport GPU, choix final du checkpoint, score officiel Qwen et test caché |
