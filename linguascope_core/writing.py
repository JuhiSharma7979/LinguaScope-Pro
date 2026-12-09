"""
Daily Writing Assistant service.

    svc = get_writing_service()
    r1 = svc.generate(WritingRequest(text="hey send me the notes asap", mode="rewrite", tone="polite"))
    r2 = svc.generate(WritingRequest(..., variation_seed=r1.variation_seed + 1, avoid=[r1.output]))

Guarantees (the original page violated all three):
  * Fresh every time - there is NO output cache. Each call computes a new result
    from (text, mode, tone, length, target_language, custom_instructions,
    recipient, sender_name, variation_seed); ``fingerprint`` hashes exactly these.
  * Real variations - a different ``variation_seed`` selects different phrasings,
    openers, closers and structures; outputs listed in ``avoid`` are never
    returned again (the service tries further seeds, or says it ran out).
  * Errors are raised, never hidden - a failing LLM raises ProviderError when the
    LLM backend was requested explicitly; in "auto" mode the offline result is
    returned WITH a warning that names the LLM error. Nothing old is reused.

Backends: "local" (offline engine in writing_engine.py) or "llm" (any provider
configured in .env). "auto" uses the LLM when configured, else local.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from typing import Optional

from . import writing_engine as E
from .config import Settings, get_settings
from .errors import BackendUnavailable, InputError, LinguaScopeError, ProviderError
from .logs import get_logger
from .schemas import WritingRequest, WritingResult

log = get_logger("writing")

MODES = {
    "rewrite": "Rewrite",
    "polish": "Polish / Grammar",
    "summarize": "Summarize",
    "expand": "Expand",
    "reply": "Reply Draft",
    "email": "Email / Message Generator",
}
TONES = ["professional", "friendly", "polite", "formal", "casual", "confident", "empathetic", "concise", "neutral"]
LENGTHS = ["short", "medium", "long"]

_MODE_PROMPTS = {
    "rewrite": "Rewrite the user's text in the requested tone, keeping its meaning and every fact.",
    "polish": "Correct grammar, spelling, punctuation and awkward phrasing with minimal changes to meaning and voice.",
    "summarize": "Summarise the user's text, keeping the key facts, decisions, dates and action items.",
    "expand": "Expand the user's notes into fuller, well-structured prose without inventing facts; "
              "add only natural connective context.",
    "reply": "Write a reply to the message the user received. Respond to its actual content (questions, "
             "requests, dates, amounts).",
    "email": "Write a complete email/message from the user's key points: a subject line, a greeting, a "
             "clear body and a sign-off.",
}
_LENGTH_GUIDE = {"short": "short (1-3 sentences)", "medium": "medium (one or two short paragraphs)",
                 "long": "detailed (several paragraphs)"}


def fingerprint(req: WritingRequest, seed: int) -> str:
    payload = {
        "text": req.text, "mode": req.mode, "tone": req.tone, "length": req.length,
        "target_language": req.target_language.strip().lower(), "custom": req.custom_instructions.strip(),
        "recipient": req.recipient.strip(), "sender": req.sender_name.strip(), "seed": seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


# ============================================================
# Custom instructions (offline subset)
# ============================================================


def parse_instructions(text: str) -> tuple[dict, list[str]]:
    out: dict = {}
    applied: list[str] = []
    if not text or not text.strip():
        return out, applied
    low = text.lower()
    if re.search(r"\bbullet|\bas (?:a )?list\b|\bin points\b|\bpoint[- ]wise\b", low):
        out["bullets"] = True
        applied.append("bullet points")
    m = re.search(r"\b(?:under|max(?:imum)?(?: of)?|less than|at most|within|no more than|in)\s+(\d{1,4})\s+words\b", low)
    if m:
        out["max_words"] = int(m.group(1))
        applied.append(f"at most {m.group(1)} words")
    m = re.search(r"\b(?:sign(?:ed)?(?:\s+off)?(?:\s+as)?|from|my name is|name\s*:)\s+([A-Z][\w.]*(?:\s+[A-Z][\w.]*)?)", text)
    if m:
        out["sender"] = m.group(1)
        applied.append(f"signed as {m.group(1)}")
    if re.search(r"\b(?:no|without|skip)\s+(?:a\s+)?greeting\b", low):
        out["no_greeting"] = True
        applied.append("no greeting")
    if re.search(r"\b(?:no|without|skip)\s+(?:a\s+)?(?:sign[- ]?off|signature|closing)\b", low):
        out["no_signoff"] = True
        applied.append("no sign-off")
    if re.search(r"\bno\s+emojis?\b|\bwithout\s+emojis?\b", low):
        out["emoji"] = False
        applied.append("no emoji")
    elif re.search(r"\bemojis?\b", low):
        out["emoji"] = True
        applied.append("add emoji")
    for stance, pat in (("decline", r"\b(?:decline|refuse|say no|can'?t make it|cannot make it|not able to)\b"),
                        ("accept", r"\b(?:accept|agree|say yes|confirm|i'?ll be there|count me in)\b"),
                        ("reschedule", r"\b(?:reschedule|another time|postpone|shift (?:it|the))\b"),
                        ("extension", r"\b(?:more time|extension|extend)\b"),
                        ("details", r"\b(?:ask (?:for )?(?:more )?details|clarif|ask a question|more info)\b"),
                        ("thanks", r"\b(?:thank them|say thanks|express gratitude)\b")):
        if re.search(pat, low):
            out["stance"] = stance
            applied.append(f"reply stance: {stance}")
            break
    for m in re.finditer(r"\b(?:mention|include|add|say|tell (?:them|him|her))\s+(?:that\s+)?(.+?)(?:[.;\n]|$)", text, re.I):
        phrase = m.group(1).strip()
        if phrase and not re.match(r"^(?:a\s+)?(?:emojis?|greeting|sign|bullet)", phrase, re.I):
            out.setdefault("mentions", []).append(phrase)
            applied.append(f"mention “{phrase}”")
    if re.search(r"\bmore formal\b", low):
        out["tone"] = "formal"
        applied.append("more formal")
    elif re.search(r"\b(?:more casual|less formal)\b", low):
        out["tone"] = "casual"
        applied.append("more casual")
    if re.search(r"\bshorter\b|\bbrief\b", low):
        out["length"] = "short"
        applied.append("shorter")
    elif re.search(r"\blonger\b|\bmore detail", low):
        out["length"] = "long"
        applied.append("longer")
    return out, applied


def _mention_sentence(phrase: str) -> str:
    p = phrase.strip().rstrip(".")
    p = re.sub(r"^(?:that\s+)", "", p, flags=re.I)
    p = re.sub(r"\bmy\b", "my", p)
    if re.match(r"^(?:i|we|you|they|he|she|it|the|my|our|this|please)\b", p, re.I):
        return E.ensure_end_punct(E.cap_first(p))
    return E.ensure_end_punct("Also, " + p[0].lower() + p[1:])


# ============================================================
# Local engine per mode
# ============================================================


class LocalWriter:
    def run(self, req: WritingRequest, seed: int, opts: dict) -> tuple[str, Optional[str], list, list]:
        rng = random.Random(f"{seed}|{req.mode}|{req.tone}|{req.length}")
        tone = opts.get("tone", req.tone)
        length = opts.get("length", req.length)
        changes: list[str] = []
        notes: list[str] = []
        fn = getattr(self, f"_{req.mode}")
        out, subject = fn(req, tone, length, rng, seed, changes, notes, opts)
        out = self._post(out, tone, opts, rng, seed, notes, req.mode)
        return out, subject, changes, notes

    # ------------------------------------------------------------------
    def _polish(self, req, tone, length, rng, seed, changes, notes, opts):
        out = E.polish(req.text, changes)
        if seed:
            smooth_changes: list[str] = []
            out = E.apply_tone(out, tone if tone != "concise" else "professional", rng, seed, smooth_changes)
            if smooth_changes:
                changes += smooth_changes
                notes.append("Variation: wording also smoothed in the selected tone.")
        if not changes:
            notes.append("No problems found by the offline checks.")
        return out, None

    def _rewrite(self, req, tone, length, rng, seed, changes, notes, opts):
        base = E.polish(req.text, changes, keep_shorthand=(tone == "casual"))
        body = E.apply_tone(base, tone, rng, seed, changes)
        sents = E.split_sentences(body)
        if length == "short" and len(sents) > 2:
            summary, _ = E.summarize(body, "short", rng, 0)
            body = summary if len(summary) < len(body) else body
            notes.append("Shortened to the key sentence(s).")
        parts = []
        greet = re.match(r"^((?:Dear|Respected|Good day|Hello|Hi there|Hiya|Hi|Hey)\b[^,.!?]{0,30},)\s*", body)
        if greet:                               # greeting first, then the opener, then the message
            parts.append(greet.group(1) + ("\n\n" if length != "short" else ""))
            body = E.cap_first(body[greet.end():])
        opener = E._pick(E.OPENERS.get(tone, [""]), rng, seed) if length != "short" else ""
        if tone == "empathetic" and length != "short" and not opener:
            opener = E.OPENERS["empathetic"][0]
        if opener and not self._overlaps(opener, body):
            parts.append(opener)
        parts.append(body)
        if length == "long":
            purpose = E.detect_purpose(req.text)
            extra = E.ELABORATIONS.get(purpose, E.ELABORATIONS["general"])
            pick = extra[:] if seed == 0 else rng.sample(extra, len(extra))
            parts.append(pick[0])
        closer = E._pick(E.CLOSERS.get(tone, [""]), rng, seed) if length != "short" else ""
        if closer and not re.search(r"\bthank|\bappreciat|\bcheers\b", body, re.I) and not self._overlaps(closer, body):
            parts.append(closer)
        return " ".join(p for p in parts if p).replace("\n\n ", "\n\n").strip(), None

    def _summarize(self, req, tone, length, rng, seed, changes, notes, opts):
        clean = E.polish(req.text, [])
        out, n = E.summarize(clean, length, rng, seed)
        notes += n
        return out, None

    def _expand(self, req, tone, length, rng, seed, changes, notes, opts):
        purpose = E.detect_purpose(req.text)
        sents = E.points_to_sentences(E.polish(req.text, changes), purpose)
        body = E.apply_tone(" ".join(sents), tone, rng, seed, changes)
        n_extra = {"short": 1, "medium": 2, "long": 4}[length]
        extra = E.ELABORATIONS.get(purpose, E.ELABORATIONS["general"])
        extra = extra[:] if seed == 0 else rng.sample(extra, len(extra))
        opener = E._pick([o for o in E.OPENERS.get(tone, [""]) if o] or [""], rng, seed)
        parts = [opener] if opener and length != "short" else []
        parts.append(body)
        parts += [e for e in extra[:n_extra] if not self._overlaps(e, body)]
        closer = E._pick([c for c in E.CLOSERS.get(tone, [""]) if c] or [""], rng, seed)
        if length == "long" and closer:
            parts.append(closer)
        notes.append(f"Expanded as a '{purpose.replace('_', ' ')}' message (offline templates; "
                     "an LLM backend writes richer expansions).")
        sep = "\n\n" if length == "long" else " "
        if length == "long" and len(parts) > 2:
            return parts[0] + " " + parts[1] + sep + " ".join(parts[2:]), None
        return " ".join(p for p in parts if p), None

    def _reply(self, req, tone, length, rng, seed, changes, notes, opts):
        from .message_service import detect_sender, extract_entities, get_message_service

        incoming = req.text
        analysis = get_message_service().analyze(incoming)
        intent = analysis.intent
        facts = extract_entities(incoming)
        stance = opts.get("stance")
        bank = _REPLY_BANK.get(intent, _REPLY_BANK["General message"])
        if stance and stance in bank:
            choices = bank[stance]
        else:
            first = next(iter(bank))
            choices = bank[first] if seed == 0 else bank[list(bank)[rng.randrange(len(bank))]]
        main = E._pick(choices, rng, seed)
        when = " ".join(facts["dates"][:1] + facts["times"][:1]).strip()
        main = main.format(when=f" {when}" if when else "", amount=f" of {facts['amounts'][0]}" if facts["amounts"] else "",
                           by=f" by {facts['dates'][0]}" if facts["dates"] else "")
        main = re.sub(r"\s{2,}", " ", main).replace(" .", ".")
        if analysis.otp.codes:
            notes.append("The message is an automated verification code: no reply is needed, and never share the code.")
        ack = ""
        if length != "short":
            ack_opts = _ACKS.get(intent, _ACKS["General message"])
            ack = E._pick(ack_opts, rng, seed)
        if analysis.sentiment == "Negative" and length != "short":
            ack = "I'm sorry to hear about this. " + ack if ack else "I'm sorry to hear about this."
        body = " ".join(p for p in (ack, main) if p)
        body = E.apply_tone(body, tone, rng, seed, changes)
        for phrase in opts.get("mentions", []):
            body += " " + _mention_sentence(phrase)
        if length == "long":
            body += " " + E._pick([c for c in E.CLOSERS.get(tone, [""]) if c] or ["Thank you."], rng, seed)
        recipient = req.recipient or (detect_sender(incoming).name or "")
        if recipient and re.fullmatch(r"[A-Z]{2}-[A-Z0-9]{5,9}", recipient):
            recipient = ""
        if length == "short" or opts.get("no_greeting"):
            text = body
        else:
            text = E.greeting(recipient.split()[0] if recipient and tone in ("friendly", "casual") else recipient,
                              tone, rng, seed) + "\n\n" + body
        if length != "short" and not opts.get("no_signoff"):
            sender = opts.get("sender") or req.sender_name
            if sender:
                text += "\n\n" + E._pick(E.SIGNOFFS.get(tone, ["Regards,"]), rng, seed) + "\n" + sender
        opts["_mentions_done"] = True
        notes.append(f"Replying to: {intent.lower()}" + (f" (stance: {stance})" if stance else "") + ".")
        return text, None

    def _email(self, req, tone, length, rng, seed, changes, notes, opts):
        text = req.text
        purpose = E.detect_purpose(text)
        topic = E.topic_of(text)
        subject = E._pick(E.SUBJECTS.get(purpose, E.SUBJECTS["general"]), rng, seed).format(topic=topic)
        sents = E.points_to_sentences(E.polish(text, changes), purpose)
        opening = E._pick(E.PURPOSE_OPENINGS.get(purpose, E.PURPOSE_OPENINGS["general"]), rng, seed)
        # fold "I need leave for 3 days" into "I am writing to request leave for 3 days"
        key = E._PURPOSE_KEYWORD.get(purpose)
        if key and sents and re.search(key, sents[0], re.I) and re.match(r"^I (?:need|want|would like|request|am requesting)\b", sents[0]):
            tail = re.split(key, sents[0], maxsplit=1, flags=re.I)[1].strip().rstrip(".")
            opening = f"{opening} {tail}".strip()
            sents = sents[1:]
        body = E.apply_tone(" ".join(sents), tone, rng, seed, changes) if sents else ""
        first3 = lambda x: " ".join(E.words(x.lower())[:3])  # noqa: E731
        if body and first3(body) == first3(opening):
            opening = ""                    # the user's own first sentence already opens the email
        if purpose == "general":
            opening = f"{opening} {topic.lower()}."
        else:
            opening = E.ensure_end_punct(opening)
        paragraphs = []
        if not opening:
            paragraphs.append(body)
        elif not body:
            paragraphs.append(E.ensure_end_punct(opening))
        elif not self._overlaps(opening, body, 0.4):
            paragraphs.append(opening + " " + body if length == "short" else opening)
            if length != "short":
                paragraphs.append(body)
        else:
            paragraphs.append(body)
        for phrase in opts.get("mentions", []):
            paragraphs[-1] += " " + _mention_sentence(phrase)
        opts["_mentions_done"] = True
        n_extra = {"short": 0, "medium": 1, "long": 3}[length]
        extra = E.ELABORATIONS.get(purpose, E.ELABORATIONS["general"])
        extra = extra[:] if seed == 0 else rng.sample(extra, len(extra))
        extra = [e for e in extra if not self._overlaps(e, body)][:n_extra]
        if extra:
            paragraphs.append(" ".join(extra))
        closer = E._pick([c for c in E.CLOSERS.get(tone, [""]) if c] or ["Thank you."], rng, seed)
        if length != "short":
            paragraphs.append(closer)
        parts = []
        if not opts.get("no_greeting"):
            parts.append(E.greeting(req.recipient, tone, rng, seed))
        parts += paragraphs
        if not opts.get("no_signoff"):
            sender = opts.get("sender") or req.sender_name or "[Your Name]"
            parts.append(E._pick(E.SIGNOFFS.get(tone, ["Regards,"]), rng, seed) + "\n" + sender)
        if not (req.sender_name or opts.get("sender")) and not opts.get("no_signoff"):
            notes.append("Add your name in 'Your name' to fill the sign-off.")
        return "\n\n".join(parts), subject

    # ------------------------------------------------------------------
    @staticmethod
    def _overlaps(a: str, b: str, thr: float = 0.6) -> bool:
        wa = {w.lower() for w in E.words(a) if w.lower() not in E.STOPWORDS}
        wb = {w.lower() for w in E.words(b) if w.lower() not in E.STOPWORDS}
        return bool(wa) and len(wa & wb) / len(wa) >= thr

    @staticmethod
    def _post(out: str, tone: str, opts: dict, rng, seed, notes, mode) -> str:
        if opts.get("mentions") and not opts.get("_mentions_done"):
            out = out.rstrip() + " " + " ".join(_mention_sentence(p) for p in opts["mentions"])
        if opts.get("bullets") and mode not in ("email", "reply"):
            sents = E.split_sentences(re.sub(r"^(?:Key points:|TL;DR:)\s*", "", out))
            sents = [re.sub(r"^-\s*", "", s) for s in sents]
            out = "\n".join(f"- {s}" for s in sents if s.strip())
        if opts.get("emoji") is True:
            emoji = E._pick({"friendly": ["😊", "🙌", "👍", "✨"], "casual": ["😄", "🙌", "👍", "🔥"],
                             "empathetic": ["🙏", "💙", "🤝", "🙂"]}.get(tone, ["🙂", "👍", "🙏", "✨"]), rng, seed)
            out = out.rstrip() + " " + emoji
        elif opts.get("emoji") is False:
            out = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]️?", "", out).strip()
        if opts.get("max_words") and E.word_count(out) > opts["max_words"]:
            sents = E.split_sentences(out)
            kept, total = [], 0
            for s in sents:
                n = E.word_count(s)
                if kept and total + n > opts["max_words"]:
                    break
                kept.append(s)
                total += n
            out = " ".join(kept)
            if E.word_count(out) > opts["max_words"]:
                out = " ".join(out.split()[: opts["max_words"]]).rstrip(",;:") + "..."
            notes.append(f"Trimmed to {opts['max_words']} words.")
        return out.strip()


_ACKS = {
    "Meeting or appointment": ["Thanks for letting me know about the meeting.", "Thanks for setting this up.",
                               "Thank you for the meeting details.", "Got it, thanks for the heads-up."],
    "Payment or bill": ["Thank you for the reminder.", "Thanks for sending the details.",
                        "Noted, thanks for the reminder.", "Thank you for letting me know."],
    "Deadline or submission": ["Thank you for the reminder.", "Thanks for the update on the deadline.",
                               "Noted, thanks.", "Thank you for letting me know."],
    "Invitation": ["Thank you so much for the invitation!", "Thanks for thinking of me!",
                   "What a lovely invitation, thank you!", "Thanks a lot for inviting me."],
    "Thanks": ["You're most welcome!", "It was my pleasure.", "Happy I could help!", "Anytime!"],
    "Apology": ["Thank you for letting me know.", "I appreciate the apology.", "Thanks for the message.",
                "No worries at all."],
    "Delivery or travel": ["Thanks for the update.", "Thank you for the information.", "Noted, thanks.",
                           "Thanks for keeping me posted."],
    "Question": ["Thanks for your question.", "Good question!", "Thanks for asking.", "Thanks for reaching out."],
    "General message": ["Thanks for your message.", "Thank you for reaching out.", "Thanks for the update.",
                        "Good to hear from you."],
}
_REPLY_BANK = {
    "Meeting or appointment": {
        "accept": ["I can attend{when}. See you then.", "That works for me{when}. Looking forward to it.",
                   "Confirmed, I'll be there{when}.", "Sounds good, I'll join{when}."],
        "reschedule": ["Unfortunately the proposed time doesn't work for me. Could we move it to later in the day or tomorrow?",
                       "Would it be possible to reschedule? I'm free later today or tomorrow morning.",
                       "Could we find another slot? I have a conflict at that time.",
                       "I can't make that time. Could you suggest another slot?"],
        "decline": ["Unfortunately I won't be able to attend. Please share the notes afterwards.",
                    "I'm afraid I can't join this one. Could you keep me posted?",
                    "Sorry, I have a prior commitment and can't attend.",
                    "I won't be able to make it, but I'd appreciate a quick summary."],
        "details": ["Could you please share the agenda and the meeting link or venue?",
                    "Could you share what we'll be covering so I can prepare?",
                    "Is there anything I should prepare beforehand?",
                    "Could you confirm the venue and duration?"],
    },
    "Payment or bill": {
        "accept": ["I will complete the payment{amount}{by}.", "I'll make the payment{amount} shortly.",
                   "Payment{amount} will be done{by}.", "I'll clear the dues{amount}{by}."],
        "extension": ["Could I have a few more days to complete the payment{amount}?",
                      "Would it be possible to extend the due date by a few days?",
                      "May I request a short extension for this payment?",
                      "Could the payment be split or slightly delayed?"],
        "details": ["Could you share the exact amount and payment details again?",
                    "Could you send the invoice and the account details?",
                    "Which payment methods are accepted?",
                    "Could you confirm the amount due and the last date?"],
    },
    "Deadline or submission": {
        "accept": ["I will submit it{by}.", "I'm on track and will submit it{by}.",
                   "It will be submitted{by}.", "I'll make sure it's in{by}."],
        "extension": ["Would it be possible to get a short extension?",
                      "Could I please have a couple of extra days to finish it properly?",
                      "May I request a brief extension for the submission?",
                      "Is there any flexibility on the deadline?"],
        "details": ["Could you please confirm the format and where to submit it?",
                    "Could you share the submission guidelines?",
                    "Is there a word or page limit I should follow?",
                    "Should it be submitted online or as a hard copy?"],
    },
    "Invitation": {
        "accept": ["I would love to come!", "Count me in, I'll be there!", "I'd be delighted to join.",
                   "I'll definitely be there."],
        "decline": ["Unfortunately I can't make it, but I hope it goes wonderfully.",
                    "I'm so sorry I'll miss it. Have a fantastic time!",
                    "I won't be able to come this time, but thank you for thinking of me.",
                    "Sadly I have a prior commitment. Hope it's a great one!"],
        "details": ["Could you share the time and venue?", "What time should I arrive?",
                    "Is there anything I should bring?", "Could you send the location?"],
    },
    "Thanks": {"thanks": ["Happy to help anytime.", "Glad it worked out!", "Anytime, let me know if you need anything else.",
                          "It was a pleasure."]},
    "Apology": {"accept": ["No worries at all, these things happen.", "It's completely fine.",
                           "Don't worry about it.", "All good, let's move forward."]},
    "Delivery or travel": {"accept": ["I'll keep an eye out.", "Thanks, I'll be available to receive it.",
                                      "Great, I'll check the status later.", "Noted."],
                           "details": ["Could you share the tracking details?", "When can I expect it?",
                                       "Could you share the latest status?", "Is there a delivery window?"]},
    "Question": {"details": ["Let me check and get back to you shortly.", "I'll look into it and reply soon.",
                             "Could you share a bit more detail so I can answer properly?",
                             "Give me a little time and I'll get back to you."]},
    "General message": {"accept": ["I have noted it.", "Noted, I'll take care of it.", "Got it, I'll follow up.",
                                   "Understood."],
                        "details": ["Could you share a bit more detail?", "Could you clarify what you need from me?",
                                    "What would be the next step?", "Is there anything else I should know?"]},
}
for _k in ("Transaction alert", "Security alert", "Promotion or offer", "Verification code (OTP)"):
    _REPLY_BANK[_k] = {"accept": ["No reply is needed for this automated message."]}


# ============================================================
# Service
# ============================================================


class WritingService:
    MAX_VARIATION_TRIES = 8

    def __init__(self, settings: Optional[Settings] = None, llm_client=None, translation_service=None):
        self.settings = settings or get_settings()
        self._llm = llm_client
        self._translation = translation_service
        self.local = LocalWriter()

    @property
    def llm(self):
        if self._llm is None:
            from .llm import LLMClient

            self._llm = LLMClient(self.settings)
        return self._llm

    def backend_for(self, req: WritingRequest) -> str:
        choice = (req.backend or self.settings.writing_backend or "auto").lower()
        if choice == "auto":
            return "llm" if self.llm.available else "local"
        return choice

    # ------------------------------------------------------------------
    def generate(self, req: WritingRequest | dict | None = None, **kwargs) -> WritingResult:
        started = time.perf_counter()
        if req is None:
            req = kwargs
        if isinstance(req, dict):
            try:
                req = WritingRequest(**req)
            except Exception as exc:
                raise InputError(_first_error(exc)) from exc
        if req.mode not in MODES:
            raise InputError(f"Unknown mode {req.mode!r}. Choose one of: {', '.join(MODES)}.")
        seed0 = int(req.variation_seed or 0)
        request_id = req.request_id or uuid.uuid4().hex[:12]
        backend = self.backend_for(req)
        warnings: list[str] = []
        avoid = {_norm(a) for a in req.avoid if a and a.strip()}

        if backend == "llm":
            if not self.llm.available:
                raise BackendUnavailable(self.llm.describe_unavailable())
            try:
                out, subject, seed, changes, notes = self._run_llm(req, seed0, avoid)
                english = None
            except LinguaScopeError as exc:
                explicit = (req.backend or self.settings.writing_backend) == "llm"
                log.warning("writing.llm_failed", error=str(exc), explicit=explicit)
                if explicit:
                    raise
                warnings.append(f"The LLM failed ({exc}). This result comes from the offline engine instead.")
                backend = "local"
        if backend == "local":
            out, subject, seed, changes, notes = self._run_local(req, seed0, avoid)
            english = None
            if not _is_english(req.target_language):
                english = out
                out, subject, warn = self._translate(out, subject, req.target_language)
                if warn:
                    warnings.append(warn)
                    english = None
        elif backend not in ("llm", "local"):
            raise InputError(f"Unknown writing backend {backend!r} (use auto, local or llm).")

        result = WritingResult(
            output=out, subject=subject, mode=req.mode, tone=req.tone, length=req.length,
            target_language=req.target_language, backend=backend if backend == "local" else f"llm:{self.llm.label}",
            request_id=request_id, variation_seed=seed, fingerprint=fingerprint(req, seed),
            changes=list(dict.fromkeys(changes))[:25], notes=notes, warnings=warnings,
            latency_ms=int((time.perf_counter() - started) * 1000), english_output=english,
        )
        log.info("writing.generated", mode=req.mode, tone=req.tone, backend=result.backend,
                 seed=seed, request_id=request_id, fingerprint=result.fingerprint, latency_ms=result.latency_ms)
        return result

    # ------------------------------------------------------------------
    def _run_local(self, req, seed0, avoid):
        opts, applied = parse_instructions(req.custom_instructions)
        last = None
        for k in range(self.MAX_VARIATION_TRIES):
            seed = seed0 + k
            out, subject, changes, notes = self.local.run(req, seed, dict(opts))
            last = (out, subject, seed, changes, notes)
            if _norm(out) not in avoid and (not subject or _norm(f"{subject} {out}") not in avoid):
                break
        else:
            out, subject, seed, changes, notes = last
            notes.append("The offline engine has no further distinct wording for this input and tone; "
                         "try another tone or length, or configure an LLM for unlimited variations.")
        if req.custom_instructions.strip():
            if applied:
                notes.append("Instructions applied: " + "; ".join(applied) + ".")
            else:
                notes.append("The offline engine could not interpret these instructions; an LLM backend "
                             "follows free-form instructions.")
        if seed != seed0:
            notes.append(f"Variation #{seed} (earlier wording skipped).")
        return out, subject, seed, changes, notes

    def _run_llm(self, req, seed0, avoid):
        system = (f"You are LinguaScope's writing assistant. {_MODE_PROMPTS[req.mode]} "
                  f"Tone: {req.tone}. Length: {_LENGTH_GUIDE[req.length]}. "
                  f"Write the final text in {req.target_language}. Keep names, numbers and dates exact. "
                  "Output only the final text with no preamble, notes or quotation marks.")
        if req.mode == "email":
            system += " Start with one line 'Subject: ...', then a blank line, then the email."
        lines = [f"TEXT:\n{req.text}"]
        if req.recipient:
            lines.append(f"Recipient: {req.recipient}")
        if req.sender_name:
            lines.append(f"Sender name (for the sign-off): {req.sender_name}")
        if req.custom_instructions.strip():
            lines.append(f"Extra instructions: {req.custom_instructions.strip()}")
        if req.avoid:
            lines.append("This is a REGENERATION. Use clearly different wording and structure from these earlier "
                         "versions:\n---\n" + "\n---\n".join(a[:1500] for a in req.avoid[-3:]))
        seed = seed0
        out = subject = None
        for attempt in range(2):
            temperature = 0.3 if seed == 0 else min(1.0, 0.75 + 0.05 * (seed % 5))
            reply = self.llm.complete(system, "\n\n".join(lines) + (f"\n\n(variation #{seed})" if seed else ""),
                                      temperature=temperature, max_tokens=1500, seed=seed)
            out, subject = _split_subject(reply) if req.mode == "email" else (reply.strip(), None)
            if _norm(out) not in avoid:
                break
            seed += 1
        notes = []
        if _norm(out) in avoid:
            notes.append("The model returned the same text again; try another tone or add instructions.")
        return out, subject, seed, [], notes

    def _translate(self, text: str, subject: Optional[str], target: str):
        try:
            svc = self._translation
            if svc is None:
                from .translation import get_translation_service

                svc = get_translation_service()
            res = svc.translate(text, source="eng", target=target, allow_gloss=False)
            if res.status not in ("ok", "identity") or not res.text:
                return text, subject, (f"Could not translate into {target}: {res.message} "
                                       "The English version is shown.")
            subj = subject
            if subject:
                sr = svc.translate(subject, source="eng", target=target, allow_gloss=False)
                subj = sr.text if sr.status in ("ok", "identity") and sr.text else subject
            return res.text, subj, None
        except LinguaScopeError as exc:
            return text, subject, f"Could not translate into {target}: {exc} The English version is shown."


def _is_english(lang: str) -> bool:
    return (lang or "english").strip().lower() in ("english", "en", "eng", "")


def _split_subject(reply: str) -> tuple[str, Optional[str]]:
    m = re.match(r"\s*(?:\*\*)?subject(?:\*\*)?\s*:\s*(.+?)\s*\n+(.*)", reply, re.I | re.S)
    if m:
        return m.group(2).strip(), m.group(1).strip().strip("*")
    return reply.strip(), None


def _first_error(exc: Exception) -> str:
    try:
        return exc.errors()[0]["msg"].replace("Value error, ", "")  # type: ignore[attr-defined]
    except Exception:
        return str(exc)


_service: Optional[WritingService] = None


def get_writing_service() -> WritingService:
    global _service
    if _service is None:
        _service = WritingService()
    return _service


def _reset_singletons():
    global _service
    _service = None
