from dataclasses import dataclass, field
from os import environ

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    model: str = "deepseek/deepseek-flash"
    api_base: str | None = None
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 25
    retries: int = 1
    temperature: float = 0
    max_tokens: int = 700
    disable_thinking: bool = True

    def __post_init__(self):
        if not 0 <= self.retries <= 4 or self.timeout <= 0 or self.max_tokens <= 0:
            raise ValueError("Invalid LLM retry, timeout or token configuration.")

    @classmethod
    def from_env(cls):
        load_dotenv()
        return cls(
            model=environ.get("LITELLM_MODEL", cls.model),
            api_base=environ.get("DEEPSEEK_API_BASE") or None,
            api_key=environ.get("DEEPSEEK_API_KEY") or None,
            timeout=float(environ.get("LLM_TIMEOUT", cls.timeout)),
            retries=int(environ.get("LLM_RETRIES", cls.retries)),
            temperature=float(environ.get("LLM_TEMPERATURE", cls.temperature)),
            max_tokens=int(environ.get("LLM_MAX_TOKENS", cls.max_tokens)),
            disable_thinking=environ.get("LLM_DISABLE_THINKING", "true").lower() == "true",
        )
