# Architecture

## Entraînement

```mermaid
flowchart LR
    A["train.jsonl"] --> B["Sélection stratifiée"]
    B --> C["Chat template officiel Qwen"]
    C --> D["Labels masqués sur system, user et padding"]
    D --> E["TRL SFTTrainer · Qwen 3B NF4 + LoRA"]
    E --> F["Adaptateur PEFT et rapport"]
```

Chaque exemple conserve ses messages et sa date de référence. Le préfixe du prompt est vérifié token par token. Le collateur préserve les labels, et la loss porte sur la réponse assistant et son token EOS. `dev` est réservé à l’évaluation des variantes de modèles.

## Niveau 1 · Inférence

Transformers charge les poids locaux en NF4. PEFT active l’adaptateur demandé et le runtime vérifie sa présence. La génération est déterministe. L’inférence par lot est optionnelle et se subdivise en cas de pression mémoire. Les métriques séparent le temps de génération, les tokens et la validité du JSON.

Les modes base et finetuned permettent une comparaison directe. Le mode hybrid applique les règles officielles, les normalisations et des contrôles de provenance. Si une génération locale a eu lieu mais que son JSON est invalide, le mode hybride produit une extraction par règles et marque la génération invalide dans les métriques. Le mode de développement hors ligne exécute directement ces règles.

Le point de reprise identifie les entrées, le code, les poids sélectionnés et l’empreinte de l’adaptateur. Les prédictions et les métriques sont écrites séparément. Le batch n’appelle aucun outil bancaire.

## Niveaux 2 et 3 · Conversation et actions

Un seul StateGraph garde l’état par identifiant de conversation. Le modèle reçoit des messages récents et les remplacements sont contrôlés à partir du tour courant. Les réponses et questions respectent le style du client. Les instructions injectées sont écartées des routes d’action.

Python vérifie le CIN, le nom ou le téléphone et l’appartenance de la carte. Les valeurs qui déclenchent les actions doivent être soutenues par les messages du client. Le blocage urgent peut précéder les autres champs. Deux échecs de vérification déclenchent le transfert à un conseiller. Un dossier complet vérifié donne lieu à un ticket et un montant supérieur à 10 000 DH à une escalade supplémentaire.

Le journal officiel reste local. Les actions et les checkpoints de conversation sont conservés en mémoire par processus. Streamlit affiche les champs masqués, le parcours, le modèle sélectionné et les mesures réellement disponibles.
