from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model_dir: str
    adapter: str | None = None
    max_new_tokens: int = 384
    max_input_tokens: int = 2048

    def __post_init__(self):
        if self.max_new_tokens < 1 or self.max_input_tokens < 1:
            raise ValueError("Token limits must be positive.")
        object.__setattr__(self, "model_dir", str(Path(self.model_dir).resolve()))
        if self.adapter:
            object.__setattr__(self, "adapter", str(Path(self.adapter).resolve()))
