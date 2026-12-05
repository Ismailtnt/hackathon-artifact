# Suivi des sprints

| Sprint | État | Vérification et limites |
| --- | --- | --- |
| 0 | Validé | Installation locale et contrôle de l’évaluateur officiel. |
| 1 | Partiel | Extraction JSON et pipeline hors ligne. Appel DeepSeek en attente d’autorisation payante et baseline 20 cas en attente de confirmation de l’endpoint pour les données officielles. |
| 2 | Partiel | Normalisation, validation métier, contrôle de provenance et extracteur local testés. Comparaison de la baseline et de la version hybride conditionnée par l’accès DeepSeek. |
| 3 | Partiel | Index TF-IDF de 2 500 exemples train, benchmark et analyse d’erreurs. Comparaison V0–V2 conditionnée par l’accès DeepSeek. E5 reste hors du périmètre évalué. |
| 4 | Validé hors ligne | LangGraph, mémoire isolée, clarification unique, corrections et refus des instructions injectées. Suite de 9 tests réussie. |
| 5 | Validé hors ligne | Vérification, blocage urgent, ticket, seuil de 10 000 DH, escalade et idempotence. Suite de 17 tests et journaux temporaires. |
| 6 | Validé hors ligne | Sept scénarios traversent le graphe et les outils simulés. Test du chat Streamlit réussi et serveur local contrôlé par HTTP 200. Suite de 19 tests réussie. |
| 7 | Partiel | 22 tests réussis sous Python 3.10 et 3.11. Score officiel de 87,03/100 hors ligne, 250 prédictions contrôlées et guides livrés. Validation DeepSeek en attente d’autorisation. |
