"""LLMController: one OpenAI-compatible client (DeepSeek) with retries, JSON mode, disk cache
and a tool-calling loop."""
import hashlib
import json
import random
import re
import sys
import threading
import time
from pathlib import Path

import openai
from openai import OpenAI

from src import config

RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text):
    """Qwen3-style models may prepend <think>...</think>; it is never part of the answer."""
    return _THINK.sub("", text or "").strip()


def first_json_object(text):
    """Parse the first {...} object in text (tolerates ```json fences / surrounding prose)."""
    text = strip_think(text)
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in answer: {text[:200]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("first JSON value is not an object")
    return obj


class LLMController:
    def __init__(self, model=None, cache=False, cache_dir=None, verbose=False, tries=4, timeout=60):
        self.model = model or config.MODEL
        self.client = OpenAI(api_key=config.require_key(), base_url=config.BASE_URL,
                             timeout=timeout, max_retries=0)  # our own backoff below
        self.cache_dir = Path(cache_dir or config.ROOT / "cache") if cache else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.tries = tries
        self._lock = threading.Lock()  # guards stderr logging + usage counters
        self.prompt_tokens = 0
        self.completion_tokens = 0

    # ---- cache ---------------------------------------------------------------
    def _key(self, messages, json_mode, temperature, max_tokens):
        blob = json.dumps([self.model, messages, json_mode, temperature, max_tokens],
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key):
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))["answer"]
            except (ValueError, KeyError):
                return None
        return None

    def _cache_put(self, key, answer):
        if not self.cache_dir:
            return
        p = self.cache_dir / f"{key}.json"
        tmp = p.with_suffix(f".{threading.get_ident()}.tmp")  # atomic write, safe across threads
        tmp.write_text(json.dumps({"model": self.model, "answer": answer}, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(p)

    # ---- calls ---------------------------------------------------------------
    def _log_usage(self, usage):
        if usage is None:
            return
        with self._lock:
            self.prompt_tokens += usage.prompt_tokens or 0
            self.completion_tokens += usage.completion_tokens or 0
            if self.verbose:
                print(f"[llm] {self.model} prompt={usage.prompt_tokens} "
                      f"completion={usage.completion_tokens} "
                      f"(total prompt={self.prompt_tokens} completion={self.completion_tokens})",
                      file=sys.stderr)

    def _call(self, messages, json_mode, temperature, max_tokens):
        kw = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode and config.JSON_MODE:
            kw["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kw)
        self._log_usage(resp.usage)
        return strip_think(resp.choices[0].message.content)

    def _with_retries(self, fn, retry_on=RETRYABLE):
        for attempt in range(self.tries):
            try:
                return fn()
            except retry_on as e:
                if attempt == self.tries - 1:
                    raise
                wait = 2 ** attempt + random.random()
                if self.verbose:
                    with self._lock:
                        print(f"[llm] {type(e).__name__}: {e} -> retry in {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)

    def chat(self, messages, json_mode=False, temperature=0, max_tokens=800):
        key = self._key(messages, json_mode, temperature, max_tokens)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        answer = self._with_retries(lambda: self._call(messages, json_mode, temperature, max_tokens))
        self._cache_put(key, answer)
        return answer

    def chat_json(self, messages, **kw):
        messages = [dict(m) for m in messages]
        # DeepSeek JSON mode requires the word "json" somewhere in the prompt.
        if not any("json" in str(m.get("content", "")).lower() for m in messages):
            for m in reversed(messages):
                if m["role"] == "user":
                    m["content"] = f"{m['content']}\n\nAnswer in JSON."
                    break
        kw["json_mode"] = True
        key = self._key(messages, True, kw.get("temperature", 0), kw.get("max_tokens", 800))

        def attempt():
            answer = self.chat(messages, **kw)
            try:
                return first_json_object(answer)
            except ValueError:
                if self.cache_dir:  # don't keep a bad answer cached, so the retry hits the API
                    (self.cache_dir / f"{key}.json").unlink(missing_ok=True)
                raise

        # network/rate-limit retries happen inside chat(); here we retry only bad JSON
        return self._with_retries(attempt, retry_on=(ValueError,))

    # ---- tool calling --------------------------------------------------------
    def _call_tools(self, messages, tools, temperature, max_tokens, tool_choice="auto"):
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice=tool_choice,
            temperature=temperature, max_tokens=max_tokens)
        self._log_usage(resp.usage)
        return resp.choices[0].message

    def _run_tool(self, call, functions):
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
        except ValueError:
            result = {"error": "arguments are not valid JSON"}
        else:
            fn = functions.get(name)
            if fn is None:
                result = {"error": f"unknown tool {name!r}"}
            else:
                try:
                    result = fn(**args)
                except Exception as e:  # a bad call must not kill the conversation
                    result = {"error": f"{type(e).__name__}: {e}"}
        if self.verbose:
            with self._lock:
                print(f"[tool] {name}({call.function.arguments}) -> "
                      f"{json.dumps(result, ensure_ascii=False)}", file=sys.stderr)
        return result

    def chat_tools(self, messages, tools, functions, max_steps=8, temperature=0, max_tokens=800):
        """Let the model call tools until it gives a text answer.

        tools:     OpenAI-format specs [{"type": "function", "function": {...}}]
        functions: {name: callable(**args) -> JSON-serialisable result}
        Returns (answer, messages); messages is the input plus the assistant tool calls,
        tool results and final answer, so it can be reused as history for the next turn.
        No disk cache here: tools have side effects (blocking a card, opening a ticket).
        """
        messages = [dict(m) for m in messages]
        for step in range(max_steps + 1):
            # after max_steps tool rounds, force a text answer
            choice = "auto" if step < max_steps else "none"
            msg = self._with_retries(
                lambda: self._call_tools(messages, tools, temperature, max_tokens, choice))
            if not msg.tool_calls:
                answer = strip_think(msg.content)
                messages.append({"role": "assistant", "content": answer})
                return answer, messages
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls]})
            for c in msg.tool_calls:
                result = self._run_tool(c, functions)
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
