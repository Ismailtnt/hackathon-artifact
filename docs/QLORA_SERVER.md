# Entraîner Qwen sur le serveur Artefact

## Transfert depuis Windows

Depuis la racine du dépôt, remplacer `UTILISATEUR@HOTE` par l’accès SSH fourni. Le serveur doit déjà disposer du dossier officiel `data/`.

```powershell
git archive --format=zip --output="$env:TEMP/artefact-qlora.zip" HEAD pyproject.toml uv.lock configs training scripts src frontend docs README.md
ssh UTILISATEUR@HOTE "mkdir -p ~/artefact"
scp "$env:TEMP/artefact-qlora.zip" UTILISATEUR@HOTE:~/artefact/
```

## Installation et smoke test sur Linux

```bash
cd ~/artefact
unzip -o artefact-qlora.zip
test -r data/train.jsonl
uv sync --locked --python 3.11 --group gpu
uv run --locked --group gpu python -m scripts.check_gpu
uv run --locked --group gpu python -m scripts.download_model --output artifacts/qwen-base
uv run --locked --group gpu python -m training.prepare_dataset --tokenizer artifacts/qwen-base --output results/qlora/train-analysis.json
HF_HUB_OFFLINE=1 uv run --locked --group gpu python -m training.train --model-dir artifacts/qwen-base --output artifacts/qlora-smoke --smoke
```

Le smoke réalise trois étapes sur un échantillon de 250 exemples, avec accumulation de deux micro-batches. Consulter `artifacts/qlora-smoke/training_report.json` pour la durée, le temps par étape, la loss et la mémoire. Le téléchargement récupère les poids publics depuis Hugging Face. L’entraînement et l’inférence ouvrent les poids en local.

## Fine-tuning avec budget

```bash
HF_HUB_OFFLINE=1 uv run --locked --group gpu python -m training.train --model-dir artifacts/qwen-base --output artifacts/qlora-final --size 2500 --epochs 1 --budget-minutes 20
```

Le budget est contrôlé à la fin d’une étape d’optimiseur. Fixer un budget inférieur au temps disponible pour laisser le temps à la sauvegarde. Un adaptateur de secours est écrit après la première étape dans `adapter-step-1/`. Les checkpoints sont écrits toutes les 25 étapes et à la fin d’un arrêt par budget. L’adaptateur final est dans `artifacts/qlora-final/adapter/`. Pour reprendre, ajouter `--resume artifacts/qlora-final/checkpoint-N` en conservant le même dossier de sortie, le même échantillon et les paramètres d’optimisation.

En cas de manque de VRAM, relancer dans un nouveau dossier avec `--max-seq-length 768`, puis éventuellement `--max-seq-length 512 --drop-overlength`. Le pipeline compte et signale les exclusions et aucune réponse n’est tronquée. Le rapport local observait un maximum de 719 tokens. Si l’optimiseur 8-bit échoue pour une raison de compatibilité, utiliser `--optimizer adamw_torch`.

La configuration cible PyTorch CUDA 12.6 sous Linux x86-64. Le diagnostic vérifie les signatures installées et effectue une opération NF4 sur le GPU. [TRL SFTTrainer 0.23.1](https://huggingface.co/docs/trl/v0.23.1/sft_trainer) · [BitsAndBytes 0.47.0](https://huggingface.co/docs/bitsandbytes/v0.47.0/installation)

## Inférence et benchmark sur le serveur

Après transfert du code applicatif, tester l’adaptateur sur un message artificiel, puis comparer les trois variantes sur les mêmes 20 cas.

```bash
export HF_HUB_OFFLINE=1
uv run --locked --group gpu python -m scripts.test_llm --model-dir artifacts/qwen-base --adapter artifacts/qlora-final/adapter
uv run --locked --group gpu python -m scripts.benchmark --modes base finetuned hybrid --model-dir artifacts/qwen-base --adapter artifacts/qlora-final/adapter --output-dir results/qlora
```
