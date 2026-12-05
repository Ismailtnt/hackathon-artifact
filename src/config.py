"""Loads .env from the repo root and exposes the LLM settings."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()


def require_key():
    if not API_KEY:
        raise SystemExit(
            "DEEPSEEK_API_KEY is missing.\n"
            f"  cp {ROOT / '.env.example'} {ROOT / '.env'}\n"
            f"  # put your key in .env, then: chmod 600 {ROOT / '.env'}"
        )
    return API_KEY
