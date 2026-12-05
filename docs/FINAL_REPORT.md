# Rapport final · 5 décembre 2026

Le niveau 1 obtient **87,03/100 sur 250 cas** avec l’extracteur local. Les niveaux 2 et 3 ont été exercés de bout en bout sur la banque simulée. Les sept scénarios intégrés passent et le serveur Streamlit a répondu HTTP 200 sur son endpoint de contrôle local.

| Contrôle | Résultat |
| --- | --- |
| Tests Python 3.11 | 22 réussis en 13,80 s |
| Tests Python 3.10.22 | 22 réussis en 11,30 s |
| Fichier de soumission de contrôle | 250 lignes conformes pour les 250 identifiants dev |
| Index few-shot | 2 500 exemples train, 44 435 caractéristiques |
| DeepSeek réel et comparaison V0–V2 | Clé détectée localement. En attente d’autorisation d’appel payant et d’autorisation de transmettre les données officielles |
| Test caché | Jeu de données non fourni |

Le transport DeepSeek a été testé avec une réponse simulée et une reprise après réponse vide. La stratégie locale a été améliorée à partir du vocabulaire des incidents observé sur `train`. Le suivi par sprint détaille les critères locaux et ceux qui restent en attente.

Le plus grand écart par langue concerne l’arabizi. Les montants exprimés en toutes lettres et les dates absolues restent des cas difficiles. L’état conversationnel et l’idempotence vivent dans le processus local. La simulation n’est pas un service bancaire de production.

- [Architecture](ARCHITECTURE.md)
- [Scores et reproductibilité](EVALUATION.md)
- [Démonstration](DEMO_SCENARIOS.md)
- [Installation Windows et Linux](DEPLOYMENT.md)
- [Suivi des sprints](SPRINTS.md)
