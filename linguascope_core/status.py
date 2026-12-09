"""What is configured and usable right now (shown in the UI sidebar, /status and `cli status`)."""

from __future__ import annotations

from . import __version__
from .config import get_settings


def system_status() -> dict:
    s = get_settings()
    from .lid_service import get_lid_service
    from .llm import get_llm_client
    from .translation import get_translation_service

    lid = get_lid_service()
    llm = get_llm_client()
    tr = get_translation_service()
    providers = tr.provider_status()
    engines = [p["name"] for p in providers if p["available"] and p["name"] not in ("memory", "gloss")]
    writing = s.writing_backend if s.writing_backend != "auto" else ("llm" if llm.available else "local")
    return {
        "version": __version__,
        "offline_mode": s.offline,
        "language_id": {"available": lid.model_available, "error": lid.model_error,
                        "detail": "106-label SVM + code-switch analyzer" if lid.model_available
                        else "fallback: script + langdetect"},
        "llm": {"configured": llm.available, "label": llm.label,
                "detail": "ready" if llm.available else llm.describe_unavailable()},
        "translation": {"providers": providers, "full_sentence_engines": engines,
                        "ready": bool(engines),
                        "detail": (f"full-sentence engines: {', '.join(engines)}" if engines else
                                   "only translation memory + gloss (install an engine for unseen sentences)")},
        "sentiment": {"backend": s.sentiment_backend},
        "writing": {"backend": writing, "requested": s.writing_backend},
    }
