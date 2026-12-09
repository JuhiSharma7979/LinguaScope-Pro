"""
linguascope_core - the service layer of LinguaScope Pro.

Every user-facing surface (Streamlit UI, CLI, HTTP API) talks to these
services and nothing else:

    from linguascope_core import (
        get_lid_service, get_translation_service, get_message_service,
        get_sentiment_service, get_writing_service, system_status,
    )

The services are plain Python objects with typed Pydantic inputs/outputs,
no Streamlit imports, and no hidden output caching.
"""

from __future__ import annotations

__version__ = "3.0.0"

from .config import Settings, get_settings, reload_settings  # noqa: E402,F401
from .errors import (  # noqa: E402,F401
    BackendUnavailable,
    InputError,
    LinguaScopeError,
    ProviderError,
)


def get_lid_service():
    from .lid_service import get_lid_service as _get

    return _get()


def get_translation_service():
    from .translation import get_translation_service as _get

    return _get()


def get_message_service():
    from .message_service import get_message_service as _get

    return _get()


def get_sentiment_service():
    from .sentiment import get_sentiment_service as _get

    return _get()


def get_writing_service():
    from .writing import get_writing_service as _get

    return _get()


def system_status() -> dict:
    """One dictionary describing which backends are configured and usable."""
    from .status import system_status as _status

    return _status()
