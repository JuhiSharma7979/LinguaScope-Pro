"""
Message Intelligence (compatibility module).

The implementation now lives in ``linguascope_core.message_service`` (service
layer) and ``linguascope_core.otp`` (verification-code engine). This module keeps
the original import path and function names working:

    from message_intel import analyze_message, extract_entities, extract_otp
"""

from linguascope_core.message_service import (  # noqa: F401
    ACTION_CUES,
    AMOUNT_RE,
    DATE_PATTERNS,
    EMAIL_RE,
    INTENT_RULES,
    PHONE_RE,
    REPLY_TEMPLATES,
    TIME_PATTERNS,
    URGENT_WORDS,
    URL_RE,
    analyze_message,
    classify_category,
    classify_intent,
    detect_message_language,
    detect_sender,
    detect_urgency,
    extract_action_items,
    extract_entities,
    get_message_service,
    suggest_replies,
)
from linguascope_core.otp import extract_otp, extract_references  # noqa: F401
