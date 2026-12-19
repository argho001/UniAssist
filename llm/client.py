from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


class LLMError(RuntimeError):
    """Raised when no LLM provider succeeds."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    cached: bool = False


class DiskCache:
    """Simple SQLite key-value cache so identical prompts never trigger redundant LLM calls."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def get(self, key: str) -> LLMResponse | None:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute(
                "SELECT provider, model, response FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if not row:
            return None
        return LLMResponse(text=row[2], provider=row[0], model=row[1], cached=True)

    def set(self, key: str, provider: str, model: str, response: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (cache_key, provider, model, response, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, provider, model, response, time.time()),
            )


class LLMClient:
    """Pluggable LLM client: Groq primary, Gemini fallback, temp 0, 429 backoff, disk cache."""

    def __init__(self, llm_cfg: dict[str, Any], cache_path: Path) -> None:
        self.provider = str(llm_cfg.get("provider", "groq")).lower()
        self.fallback_provider = str(llm_cfg.get("fallback_provider", "gemini")).lower()
        self.temperature = float(llm_cfg.get("temperature", 0.0))
        self.max_tokens = int(llm_cfg.get("max_tokens", 512))
        self.timeout_seconds = float(llm_cfg.get("timeout_seconds", 30))
        self.max_retries = int(llm_cfg.get("max_retries", 4))
        self.backoff_base = float(llm_cfg.get("backoff_base_seconds", 1.5))

        groq_cfg = llm_cfg.get("groq", {})
        self.groq_model = groq_cfg.get("model", "qwen/qwen3.8-27b")
        self.groq_fallback_models = list(
            groq_cfg.get("fallback_models", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
        )
        self.groq_base_url = groq_cfg.get("base_url", "https://api.groq.com/openai/v1").rstrip("/")

        gemini_cfg = llm_cfg.get("gemini", {})
        self.gemini_model = gemini_cfg.get("model", "gemini-2.0-flash")
        self.gemini_base_url = gemini_cfg.get(
            "base_url", "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")

        self.cache = DiskCache(cache_path)

    def _cache_key(self, provider: str, model: str, messages: list[dict[str, str]]) -> str:
        payload = json.dumps(
            {
                "provider": provider,
                "model": model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": messages,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_with_retry(self, fn) -> str:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except httpx.HTTPStatusError as e:
                last_err = e
                if e.response.status_code == 429 and attempt < self.max_retries:
                    should_retry = e.response.headers.get("x-should-retry", "").lower()
                    retry_after = e.response.headers.get("retry-after")
                    retry_secs = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else None
                    )
                    # Don't hang the user when daily quota (RPD) is exhausted
                    if should_retry == "false" or (retry_secs is not None and retry_secs > 30):
                        raise
                    wait = retry_secs if retry_secs is not None else self.backoff_base * (2 ** attempt)
                    time.sleep(min(wait, 10.0))
                    continue
                raise
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base * (2 ** attempt))
                    continue
                raise
        raise LLMError(str(last_err))

    def _groq_model_chain(self) -> list[str]:
        seen: list[str] = []
        for m in [self.groq_model, *self.groq_fallback_models]:
            if m and m not in seen:
                seen.append(m)
        return seen

    def _call_groq(self, messages: list[dict[str, str]]) -> LLMResponse:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set.")

        url = f"{self.groq_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for model_name in self._groq_model_chain():
            key = self._cache_key("groq", model_name, messages)
            cached = self.cache.get(key)
            if cached:
                return cached

            body: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if "gpt-oss" in model_name.lower():
                body["reasoning_effort"] = "low"

            def _do() -> str:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                    return (data["choices"][0]["message"].get("content") or "").strip()

            try:
                text = self._call_with_retry(_do)
                self.cache.set(key, "groq", model_name, text)
                return LLMResponse(text=text, provider="groq", model=model_name, cached=False)
            except Exception as exc:
                last_err = exc
                continue
        raise LLMError(str(last_err))

    def _call_gemini(self, messages: list[dict[str, str]]) -> LLMResponse:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")

        key = self._cache_key("gemini", self.gemini_model, messages)
        cached = self.cache.get(key)
        if cached:
            return cached

        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"{self.gemini_base_url}/models/{self.gemini_model}:generateContent"
        params = {"key": api_key}

        def _do() -> str:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, params=params, json=body)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    raise LLMError("Gemini returned no candidates.")
                parts = candidates[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts).strip()

        text = self._call_with_retry(_do)
        self.cache.set(key, "gemini", self.gemini_model, text)
        return LLMResponse(text=text, provider="gemini", model=self.gemini_model, cached=False)

    def _invoke(self, provider: str, messages: list[dict[str, str]]) -> LLMResponse:
        if provider == "groq":
            return self._call_groq(messages)
        if provider == "gemini":
            return self._call_gemini(messages)
        raise LLMError(f"Unsupported LLM provider: {provider}")

    def generate(self, messages: list[dict[str, str]]) -> LLMResponse:
        errors: list[str] = []
        providers = [self.provider]
        if self.fallback_provider and self.fallback_provider not in ("none", self.provider):
            providers.append(self.fallback_provider)

        for p in providers:
            try:
                return self._invoke(p, messages)
            except Exception as exc:
                errors.append(f"{p}: {exc}")

        raise LLMError("All LLM providers failed -> " + " | ".join(errors))

    def _gemini_chat_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Call Gemini generateContent with native function calling, returning OpenAI-style message."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")

        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        call_id_to_name: dict[str, str] = {}

        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                system_parts.append(str(m.get("content") or ""))
                continue

            if role == "user":
                contents.append({"role": "user", "parts": [{"text": str(m.get("content") or "")}]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if m.get("_gemini_parts"):
                    parts = m["_gemini_parts"]
                else:
                    if m.get("content"):
                        parts.append({"text": str(m["content"])})
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function", {})
                        name = fn.get("name", "")
                        if tc.get("id"):
                            call_id_to_name[tc["id"]] = name
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError:
                            args = {}
                        parts.append({"functionCall": {"name": name, "args": args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                tc_id = m.get("tool_call_id", "")
                fn_name = call_id_to_name.get(tc_id, "search_university_kb")
                try:
                    payload = json.loads(m.get("content") or "{}")
                except json.JSONDecodeError:
                    payload = {"result": str(m.get("content") or "")}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": fn_name,
                                    "response": payload,
                                }
                            }
                        ],
                    }
                )

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        if tools:
            decls = []
            for t in tools:
                if t.get("type") == "function" and t.get("function"):
                    decls.append(
                        {
                            "name": t["function"]["name"],
                            "description": t["function"].get("description", ""),
                            "parameters": t["function"].get("parameters", {"type": "object"}),
                        }
                    )
            if decls:
                body["tools"] = [{"functionDeclarations": decls}]

        url = f"{self.gemini_base_url}/models/{self.gemini_model}:generateContent"

        def _do() -> dict[str, Any]:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, params={"key": api_key}, json=body)
                resp.raise_for_status()
                return resp.json()

        data = self._call_with_retry(_do)
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMError("Gemini returned no candidates.")
        raw_parts = candidates[0].get("content", {}).get("parts", [])

        text_chunks: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for idx, p in enumerate(raw_parts):
            if "text" in p and p["text"] is not None:
                text_chunks.append(str(p["text"]))
            if "functionCall" in p:
                fc = p["functionCall"]
                tc_id = f"gemini_fc_{idx}_{fc.get('name', 'tool')}"
                tool_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                )

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_chunks).strip(),
        }
        if tool_calls:
            msg["tool_calls"] = tool_calls
            msg["_gemini_parts"] = raw_parts
        return msg, "gemini", self.gemini_model

    def generate_chat_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Call primary provider (Gemini/Groq) with native tool calling and automatic fallback."""
        providers = [self.provider]
        if self.fallback_provider and self.fallback_provider not in ("none", self.provider):
            providers.append(self.fallback_provider)

        errors: list[str] = []
        for p in providers:
            try:
                if p == "gemini":
                    return self._gemini_chat_turn(messages, tools=tools)
                if p == "groq":
                    # Strip Gemini-specific private keys before sending to Groq
                    clean_msgs = [
                        {k: v for k, v in m.items() if k != "_gemini_parts"} for m in messages
                    ]
                    return self._groq_chat_turn(clean_msgs, tools=tools)
            except Exception as exc:
                errors.append(f"{p}: {exc}")
                continue
        raise LLMError("All LLM providers failed -> " + " | ".join(errors))

    def _groq_chat_turn(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Call Groq with optional native tool calling and automatic model fallback."""
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set.")

        url = f"{self.groq_base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for model_name in self._groq_model_chain():
            body: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if "gpt-oss" in model_name.lower():
                body["reasoning_effort"] = "low"
            if tools:
                body["tools"] = tools
                body["tool_choice"] = "auto"

            def _do() -> dict[str, Any]:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=body)
                    resp.raise_for_status()
                    return resp.json()["choices"][0]["message"]

            try:
                msg = self._call_with_retry(_do)
                return msg, "groq", model_name
            except Exception as exc:
                last_err = exc
                continue
        raise LLMError(str(last_err))

    def has_any_key(self) -> bool:
        return bool(os.getenv("GROQ_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip())
