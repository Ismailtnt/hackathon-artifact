import json
import time
from dataclasses import dataclass
from os import environ

from src.config import Settings


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class Metrics:
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    attempts: int = 1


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


class DeepSeek:
    def __init__(self, settings: Settings):
        self.settings = settings

    def generate(self, messages, validate):
        settings = self.settings
        if not settings.api_key:
            raise LLMError("DeepSeek API key is missing.")
        environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        options = {
            "model": settings.model, "api_key": settings.api_key, "messages": messages,
            "timeout": settings.timeout, "num_retries": 0,
            "temperature": settings.temperature, "max_tokens": settings.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if settings.api_base:
            options["api_base"] = settings.api_base
        if settings.disable_thinking:
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        start = time.perf_counter()
        prompt_tokens = completion_tokens = None
        for attempt in range(1, settings.retries + 2):
            try:
                response = litellm.completion(**options)
                usage = getattr(response, "usage", None)
                if usage:
                    for kind in ("prompt_tokens", "completion_tokens"):
                        count = getattr(usage, kind, None)
                        if count is not None:
                            if kind == "prompt_tokens":
                                prompt_tokens = (prompt_tokens or 0) + count
                            else:
                                completion_tokens = (completion_tokens or 0) + count
                result = validate(parse_json(response.choices[0].message.content))
                return result, Metrics(
                    (time.perf_counter() - start) * 1000, prompt_tokens, completion_tokens, attempt
                )
            except (litellm.AuthenticationError, litellm.PermissionDeniedError,
                    litellm.BadRequestError) as error:
                raise LLMError(f"DeepSeek rejected the request ({type(error).__name__}).") from None
            except (litellm.APIError, ValueError, IndexError, AttributeError) as error:
                if attempt > settings.retries:
                    raise LLMError(f"DeepSeek response unavailable ({type(error).__name__}).") from None
                time.sleep(0.4 * 2 ** (attempt - 1))
