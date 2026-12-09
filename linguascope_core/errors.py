"""Exception hierarchy shared by every service.

UI, CLI and API layers catch ``LinguaScopeError`` and show ``str(exc)`` to the
user, so messages are written for people, not for log files.
"""

from __future__ import annotations


class LinguaScopeError(Exception):
    """Base class for all service errors."""

    code = "error"


class InputError(LinguaScopeError, ValueError):
    """The request itself is invalid (empty text, unknown mode ...).

    Also a ValueError so pre-existing callers that catch ValueError keep working.
    """

    code = "invalid_input"


class BackendUnavailable(LinguaScopeError):
    """A backend (model, package, API key) is not installed or not configured."""

    code = "backend_unavailable"


class ProviderError(LinguaScopeError):
    """A configured backend was called and failed (HTTP error, timeout, bad output)."""

    code = "provider_error"

    def __init__(self, message: str, *, provider: str = "", status: int | None = None):
        super().__init__(message)
        self.provider = provider
        self.status = status
