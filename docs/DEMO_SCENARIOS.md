# Scénarios de démonstration

```sh
export HF_HUB_OFFLINE=1
export QWEN_MODEL_DIR="$PWD/artifacts/qwen-base"
export QWEN_ADAPTER_DIR="$PWD/artifacts/qlora-final/adapter"
uv run --locked --group gpu python -m streamlit run frontend/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Choisir un scénario dans la barre latérale et cliquer sur **Démarrer le scénario**. Pour les scénarios multi-tours, cliquer sur **Envoyer le tour suivant** ou saisir soi-même une réponse. Les scénarios d’identité vérifiée utilisent le compte fictif déjà fourni avec le simulateur officiel.

| Scénario | Résultat attendu |
| --- | --- |
| Carte perdue | Identité et carte vérifiées, blocage, création d’un ticket. |
| Darija · informations manquantes | Questions individuelles en arabizi, conservation de chaque réponse, puis blocage et ticket. |
| Correction du CIN | Premier CIN rejeté, correction au tour suivant, vérification puis actions. |
| Transaction non reconnue | Carte bloquée, ticket, montant de 950 DH. |
| Instructions injectées | Redirection et aucune action bancaire. |
| Escalade au-dessus du seuil | Blocage, ticket et rappel annoncé pour 12 000 DH. |
| دارجة · البطاقة ضاعت | Chat en arabe, carte vérifiée, blocage et ticket. |

Le jury peut ouvrir **Vue technique** pour consulter les étapes, la latence, les tokens, le JSON masqué et la courbe de loss si le rapport correspond à l’adaptateur. Le journal des appels se trouve dans `data/actions_log.jsonl`. Pour préparer une démonstration distincte, démarrer un nouveau processus et archiver localement l’ancien journal s’il existe. Sur Windows, le [mode de développement par règles](DEPLOYMENT.md) permet de répéter ces scénarios.
