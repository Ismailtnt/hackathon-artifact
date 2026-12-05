import inspect
import json
from importlib.metadata import version

PACKAGES = ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "bitsandbytes")


def main():
    import torch
    from peft import LoraConfig
    from transformers import BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    checks = {
        SFTConfig: {"dataset_kwargs", "max_length", "optim", "fp16", "bf16"},
        SFTTrainer: {"processing_class", "data_collator", "train_dataset"},
        LoraConfig: {"r", "target_modules", "lora_alpha"},
        BitsAndBytesConfig: {"load_in_4bit", "bnb_4bit_compute_dtype", "bnb_4bit_quant_type"},
    }
    for function, keys in checks.items():
        if keys - inspect.signature(function).parameters.keys():
            raise SystemExit(f"Incompatible signature: {function.__name__}")
    status = {"versions": {name: version(name) for name in PACKAGES}, "cuda_build": torch.version.cuda}
    if not torch.cuda.is_available():
        print(json.dumps(status, indent=2))
        raise SystemExit("CUDA is unavailable.")
    props = torch.cuda.get_device_properties(0)
    status.update(device=props.name, compute_capability=list(torch.cuda.get_device_capability(0)),
                  vram_gib=round(props.total_memory / 2**30, 2), bf16=torch.cuda.is_bf16_supported())
    import bitsandbytes as bnb
    weights = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    packed, quant_state = bnb.functional.quantize_4bit(weights, quant_type="nf4", compress_statistics=True)
    restored = bnb.functional.dequantize_4bit(packed, quant_state)
    assert restored.shape == weights.shape and torch.isfinite(restored).all()
    status["nf4_smoke"] = True
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
