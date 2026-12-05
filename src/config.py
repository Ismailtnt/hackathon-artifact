"""Loads .env from the repo root and exposes the LLM settings.

Works with any OpenAI-compatible server: DeepSeek, or your fine-tuned Qwen served by
vLLM / Ollama / llama.cpp (see README).
"""
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()
# LLM_API_KEY for any server; DEEPSEEK_API_KEY kept for backward compatibility.
API_KEY = (os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or "").strip()
# Set LLM_JSON_MODE=0 if your server rejects response_format={"type": "json_object"}.
JSON_MODE = os.getenv("LLM_JSON_MODE", "1").strip().lower() not in ("0", "false", "no")

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def is_local():
    return (urlparse(BASE_URL).hostname or "") in _LOCAL_HOSTS


def require_key():
    if API_KEY:
        return API_KEY
    if is_local():
        return "EMPTY"  # vLLM / Ollama / llama.cpp accept any key
    raise SystemExit(
        f"No API key for {BASE_URL}.\n"
        f"  cp {ROOT / '.env.example'} {ROOT / '.env'}\n"
        f"  # set LLM_API_KEY (or DEEPSEEK_API_KEY) in .env, then: chmod 600 {ROOT / '.env'}\n"
        f"  # for a self-hosted model without auth, set LLM_API_KEY=EMPTY")
