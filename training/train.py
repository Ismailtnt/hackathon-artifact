import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import yaml

from src.prompts import ROOT
from training.prepare_dataset import SIZES, prepare, read_train, select


def collate(records, pad_token_id, tensor):
    width = max(len(record["input_ids"]) for record in records)
    return {
        key: tensor([record[key] + [pad] * (width - len(record[key])) for record in records])
        for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100))
    }


def parser():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=ROOT / "configs" / "qlora.yaml")
    cli.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--size", type=int, choices=SIZES, default=2500)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--max-steps", type=int)
    cli.add_argument("--epochs", type=float)
    cli.add_argument("--budget-minutes", type=float)
    cli.add_argument("--max-seq-length", type=int)
    cli.add_argument("--gradient-accumulation", type=int)
    cli.add_argument("--optimizer", choices=("paged_adamw_8bit", "adamw_torch"))
    cli.add_argument("--drop-overlength", action="store_true")
    cli.add_argument("--resume", type=Path)
    return cli


def run(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["bf16"] or cfg["compute_dtype"] != "float16":
        raise ValueError("The T4 configuration requires FP16 and bf16=false.")
    destination = args.output.resolve()
    train_path = args.train.resolve()
    if ((ROOT / "data") in destination.parents or destination == ROOT / "data"
            or destination == train_path.parent or destination == args.model_dir.resolve()):
        raise ValueError("Choose a dedicated model output directory.")
    for option in (args.budget_minutes, args.max_steps, args.epochs, args.max_seq_length,
                   args.gradient_accumulation):
        if option is not None and option <= 0:
            raise ValueError("Training overrides must be strictly positive.")
    if args.resume:
        if (args.resume.resolve().parent != destination
                or not (args.resume / "trainer_state.json").is_file()):
            raise ValueError("Use a valid checkpoint directory inside --output.")
    elif destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose a fresh output directory or specify --resume.")
    if not args.model_dir.is_dir():
        raise ValueError("Download the model locally before training.")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (7, 5):
        raise SystemExit("A T4-class CUDA GPU is required. Run scripts.check_gpu first.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Use one CUDA process.")
    set_seed(cfg["seed"])
    length = args.max_seq_length or cfg["max_seq_length"]
    accumulation = args.gradient_accumulation or (2 if args.smoke else cfg["gradient_accumulation"])
    optimizer = args.optimizer or cfg["optimizer"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, padding_side="right")
    rows = select(read_train(train_path), 250 if args.smoke else args.size, cfg["seed"])
    examples, preparation = prepare(rows, tokenizer, length, args.drop_overlength)
    dataset_hash = hashlib.sha256(json.dumps(examples, separators=(",", ":")).encode()).hexdigest()
    setup = {"model": cfg["model"], "model_dir": str(args.model_dir.resolve()),
             "dataset_sha256": dataset_hash, "max_seq_length": length, "accumulation": accumulation,
             "optimizer": optimizer, "config": cfg}
    manifest = destination / "training_setup.json"
    if args.resume and (not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != setup):
        raise ValueError("Checkpoint training configuration differs from this run.")
    destination.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(setup, indent=2), encoding="utf-8")
    print(json.dumps(preparation), flush=True)

    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=cfg["quant_type"],
                               bnb_4bit_use_double_quant=cfg["double_quant"],
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, device_map={"": 0}, quantization_config=config,
        torch_dtype=torch.float16, attn_implementation="sdpa", use_safetensors=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    ))
    trainable, total = model.get_nb_trainable_parameters()
    model.print_trainable_parameters()

    class Budget(TrainerCallback):
        def on_train_begin(self, trainer_args, state, control, **kwargs):
            self.start = perf_counter()
            self.initial_step = state.global_step

        def on_step_end(self, trainer_args, state, control, **kwargs):
            if state.global_step == 1:
                early = destination / "adapter-step-1"
                kwargs["model"].save_pretrained(early)
                tokenizer.save_pretrained(early)
            if args.budget_minutes and perf_counter() - self.start >= args.budget_minutes * 60:
                control.should_save = True
                control.should_training_stop = True
            return control

    budget = Budget()
    training_args = SFTConfig(
        output_dir=str(destination), num_train_epochs=args.epochs or cfg["epochs"],
        max_steps=args.max_steps or (3 if args.smoke else -1),
        per_device_train_batch_size=cfg["batch_size"], gradient_accumulation_steps=accumulation,
        max_length=None, packing=False, dataset_kwargs={"skip_prepare_dataset": True},
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim=optimizer,
        learning_rate=cfg["learning_rate"], fp16=True, bf16=False,
        logging_steps=1, save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=3,
        report_to="none", seed=cfg["seed"], data_seed=cfg["seed"], remove_unused_columns=False,
    )
    trainer = SFTTrainer(
        model=model, args=training_args, train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer,
        data_collator=lambda records: collate(records, tokenizer.pad_token_id, torch.tensor),
        callbacks=[budget],
    )
    torch.cuda.reset_peak_memory_stats()
    outcome = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.state.global_step < 1:
        raise RuntimeError("No optimizer step completed. No final adapter was saved.")
    adapter = destination / "adapter"
    trainer.save_model(str(adapter))
    duration = perf_counter() - budget.start
    steps = trainer.state.global_step - budget.initial_step
    report = {
        **preparation, "trainable_parameters": trainable, "total_parameters": total,
        "duration_seconds": duration, "steps_this_run": steps, "global_step": trainer.state.global_step,
        "seconds_per_step": duration / steps if steps else None,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "train_loss": outcome.training_loss, "loss_history": trainer.state.log_history,
        "adapter": str(adapter),
    }
    (destination / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "loss_history"}, indent=2))


def main():
    args = parser().parse_args()
    try:
        run(args)
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        raise SystemExit("OOM: preserve checkpoints. For a new run use a fresh --output, "
                         "--max-seq-length 768 --drop-overlength, then 512 if needed. "
                         "For optimizer incompatibility use --optimizer adamw_torch.") from None


if __name__ == "__main__":
    main()
