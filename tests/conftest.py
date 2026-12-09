"""Shared fixtures. Tests never call real LLMs or online translators: those are faked."""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Make tests independent of a developer's own .env, and never call online services
os.environ.setdefault("LINGUASCOPE_ENV_FILE", os.path.join(ROOT, "tests", "no_such.env"))
os.environ["LINGUASCOPE_OFFLINE"] = "1"
for _var in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
             "WRITING_BACKEND", "SENTIMENT_BACKEND", "TRANSLATION_PROVIDERS"):
    os.environ.pop(_var, None)


class FakeEngine:
    """A translation engine that records calls and returns '<tgt>text'."""

    def __init__(self, name="hf", granularity="sentence", fail=None, unsupported=()):
        from linguascope_core.config import get_settings
        from linguascope_core.translation import Provider

        class _P(Provider):
            pass

        self.provider = _P(get_settings())
        self.provider.name = name
        self.provider.granularity = granularity
        self.calls = []
        outer = self

        def status():
            return True, "fake"

        def supports(src, tgt):
            return (False, f"fake does not do {tgt}") if tgt in unsupported else (True, "")

        def translate_batch(texts, src, tgt, hint=""):
            outer.calls.append({"texts": list(texts), "src": src, "tgt": tgt, "hint": hint})
            if fail:
                from linguascope_core.errors import ProviderError

                raise ProviderError(fail, provider=name)
            return [f"<{tgt}>{t}" for t in texts]

        self.provider.status = status
        self.provider.supports = supports
        self.provider.translate_batch = translate_batch


@pytest.fixture
def fake_engine():
    return FakeEngine


class FakeLLM:
    """Stands in for LLMClient: available, records prompts, returns scripted replies."""

    def __init__(self, replies=None, fail=None):
        self.replies = list(replies or [])
        self.fail = fail
        self.calls = []
        self.available = True
        self.label = "fake:model"

    def describe_unavailable(self):
        return "fake"

    def complete(self, system, user, *, temperature=None, max_tokens=1024, seed=None):
        self.calls.append({"system": system, "user": user, "temperature": temperature, "seed": seed})
        if self.fail:
            from linguascope_core.errors import ProviderError

            raise ProviderError(self.fail, provider="fake")
        if self.replies:
            return self.replies.pop(0)
        return f"LLM reply #{len(self.calls)}"


@pytest.fixture
def fake_llm():
    return FakeLLM
