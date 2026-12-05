# Architecture

## Niveau 1 · Extraction

```mermaid
flowchart LR
    A["JSONL · id, today, user_turns"] --> B{"Mode"}
    B --> C["Extraction locale"]
    B --> D["LiteLLM → endpoint DeepSeek"]
    T["Train uniquement · TF-IDF"] --> D
    D --> E["JSON et schéma Pydantic"]
    E --> F["Validation et contrôle de provenance"]
    C --> F
    F --> G["Prédictions JSONL et métriques locales"]
```

Le mode baseline utilise le prompt officiel et la validation du contrat JSON. Les modes hybrid et tfidf appliquent ensuite la normalisation et les contrôles de provenance. Le mode tfidf ajoute trois démonstrations au maximum par défaut, avec leur propre date de référence. Le mode offline utilise des expressions régulières, les alias officiels et des règles calendaires. La configuration par défaut de la démo utilise ce dernier mode.

Le point de reprise identifie les entrées, la configuration du mode et le code. Les prédictions et les métriques sont écrites dans des fichiers distincts. Seules les lignes réussies sont reprises. La vérification de soumission contrôle la cardinalité, les identifiants et le contrat métier.

## Niveaux 2 et 3 · Conversation et actions

```mermaid
flowchart LR
    A["Chat Streamlit"] --> B["Préparer le tour"]
    B --> C["Extraire, valider et fusionner"]
    C -->|Incident recevable| D["Politique bancaire Python"]
    C -->|Autre route| E["Réponse"]
    D --> E
    E --> A
```

Un seul StateGraph garde l’état par identifiant de conversation. Les corrections explicites remplacent les valeurs précédentes. La logique de fusion conserve les valeurs valides déjà renseignées et choisit la première clarification requise.

La politique Python vérifie le CIN par l’outil officiel, puis le nom ou le téléphone et, pour une carte, son appartenance au client. Un contrôle de provenance exige une mention reconnaissable de l’incident et du suffixe de carte. Le système bloque une carte perdue, volée ou associée à une transaction non reconnue dès que les données de vérification sont suffisantes. Après une première vérification négative, il demande une confirmation. Un nouvel échec déclenche l’escalade. Il crée un ticket pour un dossier complet vérifié et sollicite un conseiller au-delà de 10 000 DH.

Les actions sont mémorisées par conversation. Chaque conversation représente une déclaration et une nouvelle déclaration démarre une nouvelle conversation. Les contrôles d’idempotence et la simulation utilisent la mémoire du processus. Un redémarrage réinitialise cette mémoire. Le journal officiel demeure local. Le modèle ne reçoit aucun accès aux outils bancaires.
