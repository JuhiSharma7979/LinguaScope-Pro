"""
Runtime configuration.

Values come from environment variables, optionally loaded from a ``.env``
file in the project root (no python-dotenv needed; it is used if installed).
See ``.env.example`` for every option.

Settings are read once and cached because they are configuration, not
results.  Call ``reload_settings()`` after changing the environment (tests do).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TRANSLATION_ORDER = ("memory", "llm", "hf", "argos", "google", "gloss")
_TRUE = {"1", "true", "yes", "on"}


def _load_env_file(path: Path) -> None:
    """Minimal KEY=VALUE loader. Existing environment variables win."""
    if not path.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(path, override=False)
        return
    except Exception:
        pass
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value.find(value[0], 1) > 0:
            value = value[1:value.find(value[0], 1)]          # quoted: ignore anything after the closing quote
        else:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key, value)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in _TRUE


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = _env(name)
    if not raw:
        return default
    return tuple(p.strip().lower() for p in raw.split(",") if p.strip())


@dataclass(frozen=True)
class Settings:
    # --- LLM (shared by translation, writing assistant, optional sentiment) ---
    llm_provider: str = "none"            # none | openai | anthropic | ollama
    llm_api_key: str = ""
    llm_model: str = ""
    llm_base_url: str = ""
    llm_timeout: float = 45.0

    # --- translation ---
    translation_providers: tuple[str, ...] = DEFAULT_TRANSLATION_ORDER
    memory_min_similarity: float = 0.92   # TM answer accepted before neural engines
    memory_fallback_similarity: float = 0.55
    hf_translation_model: str = "facebook/nllb-200-distilled-600M"
    hf_device: str = "cpu"
    offline: bool = False                 # True disables every online provider

    # --- sentiment ---
    sentiment_backend: str = "rules"      # rules | hf | ensemble
    hf_sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

    # --- writing assistant ---
    writing_backend: str = "auto"         # auto | local | llm

    # --- logging ---
    log_level: str = "INFO"
    log_format: str = "text"              # text | json

    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def llm_configured(self) -> bool:
        if self.llm_provider in ("", "none"):
            return False
        if self.offline and self.llm_provider != "ollama":
            return False
        if self.llm_provider == "ollama":
            return bool(self.llm_model)
        return bool(self.llm_api_key and self.llm_model)

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **kw)


def _resolve_api_key(provider: str) -> str:
    key = _env("LLM_API_KEY")
    if key:
        return key
    if provider == "anthropic":
        return _env("ANTHROPIC_API_KEY")
    if provider == "openai":
        return _env("OPENAI_API_KEY") or _env("GROQ_API_KEY")
    return ""


def _build_settings() -> Settings:
    env_file = Path(_env("LINGUASCOPE_ENV_FILE") or PROJECT_ROOT / ".env")
    _load_env_file(env_file)

    provider = _env("LLM_PROVIDER", "none").lower() or "none"
    base_url = _env("LLM_BASE_URL")
    if not base_url:
        base_url = {
            "openai": "https://api.openai.com/v1",
            "ollama": "http://localhost:11434/v1",
            "anthropic": "https://api.anthropic.com",
        }.get(provider, "")
    model = _env("LLM_MODEL")
    if not model and provider == "anthropic":
        model = "claude-haiku-5-5"

    return Settings(
        llm_provider=provider,
        llm_api_key=_resolve_api_key(provider),
        llm_model=model,
        llm_base_url=base_url.rstrip("/"),
        llm_timeout=_env_float("LLM_TIMEOUT", 45.0),
        translation_providers=_env_list("TRANSLATION_PROVIDERS", DEFAULT_TRANSLATION_ORDER),
        memory_min_similarity=_env_float("TRANSLATION_MEMORY_MIN_SIMILARITY", 0.92),
        memory_fallback_similarity=_env_float("TRANSLATION_MEMORY_FALLBACK_SIMILARITY", 0.55),
        hf_translation_model=_env("HF_TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M"),
        hf_device=_env("HF_DEVICE", "cpu"),
        offline=_env_bool("LINGUASCOPE_OFFLINE", False),
        sentiment_backend=_env("SENTIMENT_BACKEND", "rules").lower(),
        hf_sentiment_model=_env("HF_SENTIMENT_MODEL",
                                "cardiffnlp/twitter-xlm-roberta-base-sentiment"),
        writing_backend=_env("WRITING_BACKEND", "auto").lower(),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
        log_format=_env("LOG_FORMAT", "text").lower(),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return _build_settings()


def reload_settings() -> Settings:
    """Re-read the environment (used by tests and after editing .env)."""
    get_settings.cache_clear()
    from . import llm, sentiment, translation, writing  # reset dependent singletons

    for module in (llm, translation, sentiment, writing):
        reset = getattr(module, "_reset_singletons", None)
        if reset:
            reset()
    return get_settings()
