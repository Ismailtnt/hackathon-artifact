import json
import time
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import RLock

from src.config import Settings


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Metrics:
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    attempts: int = 1
    batch_size: int = 1
    valid_json: bool = True


def parse_json(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model response.")
    candidate = content.strip()
    if candidate.startswith("```") and candidate.endswith("```"):
        candidate = candidate.split("\n", 1)[-1][:-3].strip()
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        objects = []
        offset = 0
        while (start := candidate.find("{", offset)) >= 0:
            try:
                obj, end = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                offset = start + 1
                continue
            objects.append(obj)
            offset = end
        if len(objects) != 1:
            raise ValueError("Expected one JSON object.") from None
        data = objects[0]
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data



def artifact_identity(settings):
    model_dir = Path(settings.model_dir)
    files = [model_dir / "config.json", *sorted(model_dir.glob("*.safetensors"))]
    fingerprint = [(file.name, file.stat().st_size, file.stat().st_mtime_ns)
                   for file in files if file.is_file()]
    if settings.adapter:
        adapter = Path(settings.adapter)
        digest = sha256()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            file = adapter / name
            if not file.is_file():
                raise LLMError("The requested PEFT adapter is incomplete.")
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
        fingerprint.append(("adapter_sha256", digest.hexdigest()))
    return tuple(fingerprint)


@lru_cache(maxsize=1)
def load_runtime(model_dir, adapter, identity):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise LLMError("CUDA is unavailable. Use the Linux GPU environment for Qwen.")
    if not Path(model_dir, "config.json").is_file():
        raise LLMError("The local Qwen model directory is incomplete.")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, device_map={"": 0},
        torch_dtype=torch.float16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, adapter_name="banking",
                                         local_files_only=True, is_trainable=False)
        model.set_adapter("banking")
        if "banking" not in model.active_adapters or not any(
                ".banking." in name for name, _ in model.named_parameters() if "lora_" in name):
            raise LLMError("The requested PEFT adapter is not active.")
    model.eval()
    return torch, model, tokenizer


_GENERATION_LOCK = RLock()
_RUNTIME_KEY = None


class LocalLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.identity = artifact_identity(settings)

    def generate(self, messages, validate):
        result = self.generate_many([messages], validate)[0]
        if result is None:
            raise LLMError("Qwen returned no valid declaration.")
        return result

    def generate_many(self, conversations, validate):
        global _RUNTIME_KEY
        if not conversations:
            return []
        with _GENERATION_LOCK:
            key = (self.settings.model_dir, self.settings.adapter, self.identity)
            if _RUNTIME_KEY is not None and _RUNTIME_KEY != key:
                import gc

                load_runtime.cache_clear()
                gc.collect()
            try:
                torch, model, tokenizer = load_runtime(*key)
            except ImportError:
                raise LLMError("Install the Linux CUDA environment with uv sync --group gpu.") from None
            _RUNTIME_KEY = key
            started = time.perf_counter()
            lengths = [len(tokenizer.apply_chat_template(conversation, tokenize=True,
                                                        add_generation_prompt=True))
                       for conversation in conversations]
            if max(lengths) > self.settings.max_input_tokens:
                if len(conversations) > 1:
                    return [self.generate_many([conversation], validate)[0]
                            for conversation in conversations]
                return [None]
            inputs = tokenizer.apply_chat_template(
                conversations, tokenize=True, add_generation_prompt=True, padding=True,
                return_tensors="pt", return_dict=True,
            ).to(model.device)
            try:
                with torch.inference_mode():
                    sequences = model.generate(
                        **inputs, do_sample=False, num_beams=1, use_cache=True,
                        max_new_tokens=self.settings.max_new_tokens, temperature=None, top_p=None,
                        top_k=None, pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                torch.cuda.synchronize()
            except torch.OutOfMemoryError:
                sequences = None
            if sequences is None:
                del inputs
                torch.cuda.empty_cache()
                if len(conversations) > 1:
                    middle = len(conversations) // 2
                    return (self.generate_many(conversations[:middle], validate)
                            + self.generate_many(conversations[middle:], validate))
                raise LLMError("CUDA ran out of memory. Reduce the input or generation limit.")
            elapsed = (time.perf_counter() - started) * 1000
            completions = sequences[:, inputs["input_ids"].shape[1]:]
            outcomes = []
            for tokens, input_length in zip(completions.tolist(), lengths):
                end = tokens.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in tokens else len(tokens)
                response = tokenizer.decode(tokens[:end], skip_special_tokens=True)
                try:
                    result = validate(parse_json(response))
                except ValueError:
                    result = None
                outcomes.append((result, Metrics(elapsed, input_length, end,
                                                 batch_size=len(conversations), valid_json=result is not None)))
            return outcomes
