"""Typed inputs and outputs of every service (Pydantic v2).

All results can be turned into plain JSON with ``.model_dump()``; the HTTP API
and CLI do exactly that, so the schemas below ARE the public API contract.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ============================================================
# Language identification
# ============================================================


class LanguageInfo(BaseModel):
    code: str = Field(description="Project label: 'fra', 'hin', 'hin_rom', 'hinglish', 'und' ...")
    name: str
    confidence: Optional[float] = None
    reliable: bool = False
    script: str = "Unknown"
    is_code_mixed: bool = False
    mix_pattern: Optional[str] = None
    languages: list[tuple[str, float]] = Field(default_factory=list,
                                               description="(language name, share of words)")
    top3: list[tuple[str, float]] = Field(default_factory=list)
    method: str = ""


# ============================================================
# Translation
# ============================================================

TranslationStatus = Literal["ok", "partial", "failed", "unsupported", "identity"]


class TranslationRequest(BaseModel):
    text: str
    source: str = "auto"
    target: str = "eng"
    providers: Optional[list[str]] = Field(
        default=None, description="Restrict / reorder providers for this call only.")
    memory_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="Minimum translation-memory similarity for THIS call (never global).")
    allow_gloss: bool = True

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Please enter some text to translate.")
        return v


class TranslationAttempt(BaseModel):
    provider: str
    status: Literal["ok", "failed", "skipped", "unsupported", "low_confidence"]
    detail: str = ""
    latency_ms: Optional[int] = None


class TranslationResult(BaseModel):
    text: Optional[str]
    status: TranslationStatus
    message: str = ""
    source: str
    source_name: str
    target: str
    target_name: str
    provider: Optional[str] = None
    method: str = ""
    confidence: Optional[float] = None
    detected: Optional[LanguageInfo] = None
    is_code_mixed: bool = False
    prepared_source: Optional[str] = Field(
        default=None, description="What was actually sent to the engine (e.g. Hinglish -> Devanagari).")
    segments: int = 0
    attempts: list[TranslationAttempt] = Field(default_factory=list)
    latency_ms: int = 0

    def legacy(self) -> dict:
        """Dictionary in the shape returned by the original translator.translate()."""
        out = self.model_dump()
        out["note"] = self.message if self.status != "ok" else ""
        return out


# ============================================================
# Message intelligence
# ============================================================


class OTPMatch(BaseModel):
    code: str = Field(description="The code exactly as it must be typed (separators removed).")
    display: str = Field(description="The code as it appears in the message.")
    confidence: float
    kind: Literal["numeric", "split", "prefixed", "alphanumeric"]
    reasons: list[str] = Field(default_factory=list)
    service: Optional[str] = None
    validity: Optional[str] = None


class OTPResult(BaseModel):
    codes: list[OTPMatch] = Field(default_factory=list)
    primary: Optional[str] = None
    is_otp_message: bool = False
    service: Optional[str] = None
    validity: Optional[str] = None
    do_not_share_warning: bool = False
    rejected: list[dict] = Field(default_factory=list,
                                 description="Numbers that were considered and why they were rejected.")


class SenderInfo(BaseModel):
    name: Optional[str] = None
    sender_id: Optional[str] = None
    category: str = "Unknown"
    evidence: list[str] = Field(default_factory=list)


class RiskInfo(BaseModel):
    score: int = 0
    level: str = "Looks safe"
    reasons: list[dict] = Field(default_factory=list)
    links: list[dict] = Field(default_factory=list)
    advice: list[str] = Field(default_factory=list)


class ActionItem(BaseModel):
    task: str
    due: str = "Not specified"
    priority: Literal["High", "Medium", "Low"] = "Medium"


class MessageAnalysis(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    language: dict
    language_detail: Optional[LanguageInfo] = None
    otp: OTPResult
    facts: dict
    references: list[dict] = Field(default_factory=list)
    sender: SenderInfo
    category: str
    intent: str
    urgency: dict
    actions: list[ActionItem]
    sentiment: Optional[str] = None
    sentiment_detail: Optional[dict] = None
    risk: RiskInfo
    replies: list[dict]
    summary: str = ""
    word_count: int
    reading_seconds: int


# ============================================================
# Sentiment
# ============================================================

SentimentLabel = Literal["Positive", "Neutral", "Negative", "Mixed"]


class SentimentSignal(BaseModel):
    phrase: str
    weight: float = Field(description="Signed contribution to the final score.")
    effect: str = Field(default="", description="Why it counted: negated, intensified, after 'but' ...")


class SentimentResult(BaseModel):
    label: SentimentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=-1.0, le=1.0, description="Compound polarity, -1 (negative) to +1.")
    positive: float = 0.0
    negative: float = 0.0
    signals: list[SentimentSignal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    language: str = "English"
    method: str = "LinguaScope compositional lexicon"

    def legacy(self) -> dict:
        out = self.model_dump()
        out["sentiment"] = self.label
        return out


# ============================================================
# Writing assistant
# ============================================================

WritingMode = Literal["rewrite", "polish", "summarize", "expand", "reply", "email"]
Tone = Literal["neutral", "professional", "friendly", "polite", "formal", "casual",
               "confident", "empathetic", "concise"]
Length = Literal["short", "medium", "long"]


class WritingRequest(BaseModel):
    text: str
    mode: WritingMode = "rewrite"
    tone: Tone = "professional"
    length: Length = "medium"
    target_language: str = "English"
    custom_instructions: str = ""
    recipient: str = ""
    sender_name: str = ""
    variation_seed: Optional[int] = None
    request_id: Optional[str] = None
    avoid: list[str] = Field(default_factory=list,
                             description="Earlier outputs a regeneration must differ from.")
    backend: Optional[Literal["auto", "local", "llm"]] = None

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Please enter some text first.")
        return v

    @field_validator("mode", "tone", "length", mode="before")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


class WritingResult(BaseModel):
    output: str
    subject: Optional[str] = None
    mode: WritingMode
    tone: Tone
    length: Length
    target_language: str
    backend: str
    request_id: str
    variation_seed: int
    fingerprint: str = Field(description="Hash of every input that shaped this result.")
    changes: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list,
                                description="Problems the user must see (failed translation, LLM fallback ...).")
    latency_ms: int = 0
    english_output: Optional[str] = Field(
        default=None, description="Pre-translation text when a target language was requested.")
