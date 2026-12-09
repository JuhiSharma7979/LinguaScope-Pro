"""
Daily Writing Assistant - template helpers (original API, kept for compatibility).

The full assistant (Rewrite, Polish, Summarize, Expand, Reply Draft,
Email/Message Generator with tone, length, language, custom instructions and
"Regenerate variation") lives in ``linguascope_core.writing``:

    from writing_assistant import WritingRequest, get_writing_service
    get_writing_service().generate(WritingRequest(text="...", mode="rewrite", tone="polite"))
"""


import re


EMAIL_TEMPLATES = {
    "Email to a teacher": {
        "subject": "Request for Academic Assistance",
        "greeting": "Respected Sir/Madam,",
        "closing": "Thank you for your time and consideration.",
    },
    "Internship application": {
        "subject": "Application for Internship Opportunity",
        "greeting": "Dear Hiring Team,",
        "closing": "Thank you for considering my application. I look forward to hearing from you.",
    },
    "Leave application": {
        "subject": "Request for Leave",
        "greeting": "Respected Sir/Madam,",
        "closing": "I kindly request your approval. Thank you for your understanding.",
    },
    "General professional email": {
        "subject": "Regarding Your Request",
        "greeting": "Dear Sir/Madam,",
        "closing": "Thank you for your time. I look forward to your response.",
    },
}


def clean_draft(text):
    """Remove repeated spaces and normalize line breaks."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def create_email(
    purpose,
    recipient,
    key_details,
    sender_name="Your Name",
):
    """Create a structured email draft from user-provided details."""
    if purpose not in EMAIL_TEMPLATES:
        raise ValueError("Please select a valid email type.")

    recipient = clean_draft(recipient)
    key_details = clean_draft(key_details)
    sender_name = clean_draft(sender_name)

    if not recipient:
        recipient = "Sir/Madam"

    if not key_details:
        raise ValueError("Please enter the details of your email.")

    template = EMAIL_TEMPLATES[purpose]

    body = (
        f"Subject: {template['subject']}\n\n"
        f"{template['greeting']}\n\n"
        f"I am writing to you regarding {recipient}.\n\n"
        f"{key_details}\n\n"
        f"{template['closing']}\n\n"
        f"Regards,\n{sender_name or 'Your Name'}"
    )

    return body


def improve_tone(text, tone="Professional"):
    """
    Apply simple phrase substitutions to make a draft more polite,
    friendly, direct, or concise.

    This is rule-based editing, not full AI paraphrasing.
    """
    text = clean_draft(text)

    if not text:
        raise ValueError("Please enter text to improve.")

    substitutions = {
        "Polite": [
            (r"\bI want\b", "I would like"),
            (r"\bGive me\b", "Could you please provide me"),
            (r"\bTell me\b", "Could you please let me know"),
            (r"\bSend me\b", "Could you please send me"),
            (r"\bDo this\b", "Could you please do this"),
            (r"\bI need\b", "I would appreciate"),
        ],
        "Professional": [
            (r"\bhey\b", "Hello"),
            (r"\bhi\b", "Hello"),
            (r"\bASAP\b", "as soon as possible"),
            (r"\bcan't\b", "cannot"),
            (r"\bdon't\b", "do not"),
            (r"\bthanks\b", "Thank you"),
            (r"\bI wanna\b", "I would like to"),
            (r"\bgonna\b", "going to"),
        ],
        "Friendly": [
            (r"\bDear Sir/Madam\b", "Hello"),
            (r"\bI request you to\b", "Could you please"),
            (r"\bI would be grateful\b", "I would really appreciate"),
        ],
        "Concise": [
            (r"\bI am writing to inform you that\b", "Please note that"),
            (r"\bDue to the fact that\b", "Because"),
            (r"\bat this point in time\b", "now"),
            (r"\bin order to\b", "to"),
            (r"\bfor the purpose of\b", "for"),
            (r"\bI would like to ask if\b", "Could you"),
        ],
    }

    if tone not in substitutions:
        raise ValueError("Please select a supported tone.")

    improved = text

    for pattern, replacement in substitutions[tone]:
        improved = re.sub(
            pattern,
            replacement,
            improved,
            flags=re.IGNORECASE,
        )

    if tone in ("Polite", "Professional") and not improved.endswith(
        (".", "!", "?", ":")
    ):
        improved += "."

    return improved


def check_writing(text):
    """
    Provide basic rule-based writing suggestions.
    These checks do not replace a full grammar checker.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    suggestions = []
    cleaned = text.strip()

    if not cleaned:
        return ["Please enter some text to review."]

    if re.search(r"[ \t]{2,}", text):
        suggestions.append(
            "There are repeated spaces. Consider using single spaces."
        )

    if re.search(r"[!?.,]{2,}", cleaned):
        suggestions.append(
            "Check repeated punctuation such as '!!!' or '...'."
        )

    if cleaned and cleaned[0].islower() and cleaned[0].isalpha():
        suggestions.append(
            "Consider capitalizing the first letter of the text."
        )

    if cleaned and cleaned[-1] not in ".!?":
        suggestions.append(
            "Consider adding a full stop, question mark, or exclamation mark at the end."
        )

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    for sentence in sentences:
        words = sentence.split()
        if len(words) == 1 and words[0].isalpha():
            suggestions.append(
                f"'{words[0]}' may be a sentence fragment. Check whether it needs more words."
            )

    repeated_words = re.findall(
        r"\b([A-Za-z]+)\s+\1\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if repeated_words:
        suggestions.append(
            "Repeated word detected: "
            + ", ".join(sorted(set(repeated_words), key=str.lower))
            + "."
        )

    if len(cleaned.split()) > 150:
        suggestions.append(
            "This text is fairly long. Consider splitting it into shorter paragraphs."
        )

    if not suggestions:
        suggestions.append(
            "No issues were detected by the basic checks. "
            "This does not guarantee that the text is grammatically correct."
        )

    return suggestions


# New service layer (re-exported for convenience).
from linguascope_core.schemas import WritingRequest, WritingResult  # noqa: E402,F401
from linguascope_core.writing import MODES, TONES, WritingService, get_writing_service  # noqa: E402,F401
