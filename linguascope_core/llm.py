"""
Minimal LLM client shared by translation and the writing assistant.

Two wire formats cover almost every provider without extra packages:

* ``openai``    - any OpenAI-compatible /chat/completions endpoint:
                  OpenAI, Groq, Together, OpenRouter, LM Studio, vLLM, Gemini's
                  OpenAI-compatible endpoint ...  (set LLM_BASE_URL)
* ``ollama``    - same wire format, local server, no key (http://localhost:11434/v1)
* ``anthropic`` - Anthropic Messages API (anthropic-version 2026-10-21, which
                  does not accept ``temperature``; variation comes from the prompt).

Errors are raised as ProviderError with the provider's own message so the UI
can show exactly what went wrong (bad key, unknown model, rate limit ...).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Optional

from .config import Settings, get_settings
from .errors import BackendUnavailable, ProviderError
from .logs import get_logger

log = get_logger("llm")

ANTHROPIC_VERSION = "2026-10-21"


class LLMClient:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.settings.llm_configured

    @property
    def label(self) -> str:
        s = self.settings
        return f"{s.llm_provider}:{s.llm_model}" if self.available else "not configured"

    def describe_unavailable(self) -> str:
        s = self.settings
        if s.llm_provider in ("", "none"):
            return "No LLM configured (set LLM_PROVIDER, LLM_MODEL and LLM_API_KEY in .env)."
        if s.offline and s.llm_provider != "ollama":
            return "LINGUASCOPE_OFFLINE=1 disables hosted LLMs (use LLM_PROVIDER=ollama for a local one)."
        if not s.llm_model:
            return f"LLM_PROVIDER={s.llm_provider} but LLM_MODEL is empty."
        return f"LLM_PROVIDER={s.llm_provider} but no API key was found (LLM_API_KEY)."

    # ------------------------------------------------------------------
    def complete(self, system: str, user: str, *, temperature: Optional[float] = None,
                 max_tokens: int = 1024, seed: Optional[int] = None) -> str:
        """Return the model's text reply. Raises BackendUnavailable / ProviderError."""
        if not self.available:
            raise BackendUnavailable(self.describe_unavailable())
        provider = self.settings.llm_provider
        started = time.perf_counter()
        try:
            if provider == "anthropic":
                text = self._anthropic(system, user, max_tokens)
            else:
                text = self._openai(system, user, temperature, max_tokens, seed)
        finally:
            log.info("llm.call", provider=provider, model=self.settings.llm_model,
                     latency_ms=int((time.perf_counter() - started) * 1000))
        text = (text or "").strip()
        if not text:
            raise ProviderError("The language model returned an empty answer.", provider=provider)
        return text

    # ------------------------------------------------------------------
    def _post(self, url: str, body: dict, headers: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=self.settings.llm_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:600]
            try:
                parsed = json.loads(detail)
                err = parsed.get("error", parsed)
                detail = err.get("message", detail) if isinstance(err, dict) else str(err)
            except Exception:
                pass
            raise ProviderError(f"LLM request failed ({exc.code}): {detail}",
                                provider=self.settings.llm_provider, status=exc.code) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Could not reach the LLM at {url}: {exc.reason}",
                                provider=self.settings.llm_provider) from exc
        except TimeoutError as exc:
            raise ProviderError(f"The LLM did not answer within {self.settings.llm_timeout:.0f}s.",
                                provider=self.settings.llm_provider) from exc

    def _openai(self, system, user, temperature, max_tokens, seed) -> str:
        s = self.settings
        url = f"{s.llm_base_url}/chat/completions"
        headers = {"authorization": f"Bearer {s.llm_api_key}"} if s.llm_api_key else {}
        body = {
            "model": s.llm_model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = int(seed)
        try:
            payload = self._post(url, body, headers)
        except ProviderError as exc:
            # Some newer models reject optional sampling parameters; retry once without them.
            msg = str(exc).lower()
            if exc.status == 400 and any(k in msg for k in ("temperature", "seed", "max_tokens")):
                body.pop("temperature", None)
                body.pop("seed", None)
                if "max_tokens" in msg:
                    body["max_completion_tokens"] = body.pop("max_tokens")
                payload = self._post(url, body, headers)
            else:
                raise
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected LLM response: {str(payload)[:200]}",
                                provider=s.llm_provider) from exc

    def _anthropic(self, system, user, max_tokens) -> str:
        s = self.settings
        url = f"{s.llm_base_url or 'https://api.anthropic.com'}/v1/messages"
        headers = {"x-api-key": s.llm_api_key, "anthropic-version": ANTHROPIC_VERSION}
        body = {
            "model": s.llm_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        payload = self._post(url, body, headers)
        if payload.get("stop_reason") == "refusal":
            raise ProviderError("The model declined this request.", provider="anthropic")
        blocks = payload.get("content") or []
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def _reset_singletons():
    global _client
    _client = None
