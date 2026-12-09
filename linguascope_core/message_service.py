"""
Message Intelligence service.

Turns any SMS, WhatsApp message, email or notice into structured information:

    language        LinguaScope LID (Hinglish-aware)
    otp             verification codes with confidence + reasons (see otp.py)
    facts           dates, times, amounts, phones, emails, links
    references      order IDs, transaction refs, PNR, tracking numbers
    sender/category who sent it and what kind of message it is
    intent/urgency  purpose of the message and how time-sensitive it is
    actions         what the reader has to do, with due hints and priority
    sentiment       tone (any language the sentiment lexicons cover)
    risk            Scam Shield score, reasons and advice
    replies         ready-to-send replies filled with the message's own facts

The original public functions (extract_entities, detect_urgency, ...) are kept
with the same names and return shapes; ``message_intel.py`` re-exports them.
"""

from __future__ import annotations

import re
from typing import Optional

from .logs import get_logger
from .otp import extract_otp, extract_references, normalise_digits
from .schemas import ActionItem, MessageAnalysis, RiskInfo, SenderInfo

log = get_logger("message")

# ============================================================
# Language
# ============================================================


def detect_message_language(text) -> dict:
    """Return {"language": str, "method": str} (legacy shape)."""
    if not isinstance(text, str) or not text.strip():
        return {"language": "Unknown", "method": "No text"}
    from .lid_service import get_lid_service

    try:
        info = get_lid_service().detect(text)
    except Exception:
        return {"language": "Unknown", "method": "Unavailable"}
    name = info.name
    if info.code in ("hinglish", "hin_rom"):
        name = "Hinglish (Hindi in Latin script)"
    elif info.code == "hin":
        name = "Hindi"
    return {"language": name, "method": info.method, "code": info.code,
            "confidence": info.confidence, "reliable": info.reliable}


# ============================================================
# Entity extraction
# ============================================================

MONTHS = (
    "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    "aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+|"
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|co|io|xyz|top|click|club|"
    r"info|me|ly|gl|link|app)(?:/[^\s<>\"']*)?",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"(?<![\w/])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)|\+\d{1,3}[\s-]?\d{6,12}|"
                      r"\b1800[\s-]?\d{3}[\s-]?\d{3,4}\b")
AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|€|£|usd)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:lakh|lac|crore|k|cr))?|"
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:rupees|dollars|euros|rs\b|/-)",
    re.IGNORECASE,
)

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\b(?:,?\s+\d{{4}})?",
    rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?",
    r"\b(?:today|tonight|tomorrow|day after tomorrow|this weekend|"
    r"next week|end of the day|eod)\b",
    rf"\b(?:next |this )?(?:{WEEKDAYS})\b",
    r"\b(?:aaj|kal|parso)\b",
    r"आज|कल|परसों|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार",
]
TIME_PATTERNS = [
    r"\b\d{1,2}(?::\d{2})?\s?(?:am|pm|a\.m\.|p\.m\.)",
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    r"\b\d{1,2}\s?(?:o'clock|baje)\b",
]


def _unique(items):
    seen, result = set(), []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


def extract_entities(text) -> dict:
    """Return the key facts found in a message (legacy shape + 'codes' from the OTP engine)."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    text_n = normalise_digits(text)
    emails = EMAIL_RE.findall(text_n)
    without_emails = EMAIL_RE.sub(" ", text_n)
    urls = [u.rstrip(".,;)") for u in URL_RE.findall(without_emails)]
    without_urls = URL_RE.sub(" ", without_emails)

    phones = [re.sub(r"\s+", " ", p) for p in PHONE_RE.findall(without_urls)]
    dates, times = [], []
    for pattern in DATE_PATTERNS:
        dates += [m.group(0) for m in re.finditer(pattern, without_urls, re.IGNORECASE)]
    for pattern in TIME_PATTERNS:
        times += [m.group(0) for m in re.finditer(pattern, without_urls, re.IGNORECASE)]
    otp = extract_otp(text_n)
    return {
        "dates": _unique(dates),
        "times": _unique(times),
        "amounts": _unique(AMOUNT_RE.findall(without_urls)),
        "phones": _unique(phones),
        "emails": _unique(emails),
        "links": _unique(urls),
        "codes": [c.code for c in otp.codes],
    }


# ============================================================
# Urgency, intent, action items
# ============================================================

URGENT_WORDS = {
    "urgent": 3, "asap": 3, "immediately": 3, "right now": 3, "turant": 3,
    "emergency": 3, "final notice": 3, "last date": 2, "last chance": 2,
    "deadline": 2, "due": 2, "expires": 2, "expiring": 2, "overdue": 3,
    "today": 1, "tonight": 1, "tomorrow": 1, "by eod": 2, "jaldi": 2,
    "abhi": 1, "hurry": 2, "must": 1, "important": 1, "reminder": 1,
    "तुरंत": 3, "जल्दी": 2, "अभी": 1, "आज": 1, "कल": 1, "अंतिम": 2,
}


def _has_word(word, lowered):
    """Whole-word match for ASCII words, substring match for other scripts."""
    if word.isascii():
        return re.search(rf"\b{re.escape(word)}\b", lowered) is not None
    return word in lowered


def detect_urgency(text) -> dict:
    """Return {"level": Low|Medium|High, "score": int, "signals": [..]}."""
    lowered = str(text).lower()
    score, signals = 0, []
    for word, weight in URGENT_WORDS.items():
        if _has_word(word, lowered):
            score += weight
            signals.append(word)
    if "!" in str(text):
        score += min(str(text).count("!"), 2)
    level = "High" if score >= 5 else "Medium" if score >= 2 else "Low"
    return {"level": level, "score": score, "signals": signals}


INTENT_RULES = {
    "Payment or bill": ["pay", "payment", "invoice", "bill", "fees", "fee", "due", "rent", "emi", "paise", "paisa", "फीस", "शुल्क", "भुगतान", "बिल"],
    "Meeting or appointment": ["meeting", "meet", "call", "appointment", "schedule", "reschedule", "interview", "class", "lecture", "बैठक", "मीटिंग"],
    "Deadline or submission": ["submit", "submission", "deadline", "assignment", "project", "report", "last date", "जमा"],
    "Invitation": ["invite", "invitation", "party", "join us", "celebrate", "function", "wedding"],
    "Thanks": ["thank", "thanks", "grateful", "appreciate"],
    "Apology": ["sorry", "apologize", "apologise", "my bad"],
    "Delivery or travel": ["delivery", "delivered", "order", "parcel", "package", "ticket", "flight", "train", "pnr", "shipped", "out for delivery"],
    "Transaction alert": ["debited", "credited", "transaction", "txn", "spent", "withdrawn", "avl bal", "available balance"],
    "Security alert": ["new device", "logged in", "new login", "sign-in", "password changed", "suspicious activity", "unrecognised", "unrecognized"],
    "Promotion or offer": ["offer", "discount", "% off", "sale", "coupon", "cashback", "deal", "voucher", "flat"],
}


def classify_intent(text) -> str:
    """Return the most likely purpose of the message (ties go to the earliest mention)."""
    lowered = str(text).lower()
    best, best_key = None, None
    for intent, words in INTENT_RULES.items():
        positions = []
        for word in words:
            if _has_word(word, lowered) or (not word[0].isalnum() and word in lowered):
                match = re.search(re.escape(word), lowered)
                positions.append(match.start() if match else len(lowered))
        if positions:
            key = (len(positions), -min(positions))
            if best_key is None or key > best_key:
                best, best_key = intent, key
    if best:
        return best
    if "?" in str(text):
        return "Question"
    return "General message"


ACTION_CUES = re.compile(
    r"\b(please|kindly|need to|needs to|must|should|have to|remember to|"
    r"don't forget|do not forget|make sure|ensure|submit|send|share|pay|"
    r"call|reply|confirm|complete|bring|book|schedule|reminder|fill|"
    r"upload|attend|carry|karo|bhejo|bhej do|bhejna|batao|dena|karna|kripya)\b|"
    r"कृपया|करें|करो|जमा|भेजें|भेजो|ज़रूर|जरूर",
    re.IGNORECASE,
)
_NOT_AN_ACTION = re.compile(r"\b(?:do\s*n[o']?t|never)\s+share\b|share\s+na\b|साझा\s+न", re.I)


def _sentences(text):
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def extract_action_items(text) -> list[dict]:
    """Return sentences that ask the reader to do something, with due hints."""
    items = []
    for sentence in _sentences(str(text)):
        if not ACTION_CUES.search(sentence) or _NOT_AN_ACTION.search(sentence):
            continue
        facts = extract_entities(sentence)
        due = ", ".join((facts["dates"] + facts["times"])[:2]) or "Not specified"
        items.append({"task": sentence.rstrip(), "due": due})
    return items


# ============================================================
# Sender and category
# ============================================================

_SENDER_IDS = {
    "HDFCBK": ("HDFC Bank", "Banking & Finance"), "SBIINB": ("State Bank of India", "Banking & Finance"),
    "SBIPSG": ("State Bank of India", "Banking & Finance"), "ICICIB": ("ICICI Bank", "Banking & Finance"),
    "AXISBK": ("Axis Bank", "Banking & Finance"), "KOTAKB": ("Kotak Bank", "Banking & Finance"),
    "PAYTMB": ("Paytm", "Banking & Finance"), "PHONPE": ("PhonePe", "Banking & Finance"),
    "AMAZON": ("Amazon", "Shopping & Delivery"), "FLPKRT": ("Flipkart", "Shopping & Delivery"),
    "MYNTRA": ("Myntra", "Shopping & Delivery"), "SWIGGY": ("Swiggy", "Food & Delivery"),
    "ZOMATO": ("Zomato", "Food & Delivery"), "AIRTEL": ("Airtel", "Telecom & Utilities"),
    "JIOINF": ("Jio", "Telecom & Utilities"), "VIINFO": ("Vi", "Telecom & Utilities"),
    "IRCTCI": ("IRCTC", "Travel & Transport"), "UBERIN": ("Uber", "Travel & Transport"),
    "OLACAB": ("Ola", "Travel & Transport"), "UIDAI": ("UIDAI (Aadhaar)", "Government & Official"),
}
_BRANDS = {
    "amazon": ("Amazon", "Shopping & Delivery"), "flipkart": ("Flipkart", "Shopping & Delivery"),
    "myntra": ("Myntra", "Shopping & Delivery"), "meesho": ("Meesho", "Shopping & Delivery"),
    "swiggy": ("Swiggy", "Food & Delivery"), "zomato": ("Zomato", "Food & Delivery"),
    "blinkit": ("Blinkit", "Food & Delivery"), "zepto": ("Zepto", "Food & Delivery"),
    "uber": ("Uber", "Travel & Transport"), "ola": ("Ola", "Travel & Transport"),
    "irctc": ("IRCTC", "Travel & Transport"), "indigo": ("IndiGo", "Travel & Transport"),
    "makemytrip": ("MakeMyTrip", "Travel & Transport"), "hdfc": ("HDFC Bank", "Banking & Finance"),
    "sbi": ("State Bank of India", "Banking & Finance"), "icici": ("ICICI Bank", "Banking & Finance"),
    "axis bank": ("Axis Bank", "Banking & Finance"), "kotak": ("Kotak Bank", "Banking & Finance"),
    "paytm": ("Paytm", "Banking & Finance"), "phonepe": ("PhonePe", "Banking & Finance"),
    "google pay": ("Google Pay", "Banking & Finance"), "gpay": ("Google Pay", "Banking & Finance"),
    "airtel": ("Airtel", "Telecom & Utilities"), "jio": ("Jio", "Telecom & Utilities"),
    "google": ("Google", "Technology & Accounts"), "microsoft": ("Microsoft", "Technology & Accounts"),
    "apple": ("Apple", "Technology & Accounts"), "instagram": ("Instagram", "Social & Personal"),
    "whatsapp": ("WhatsApp", "Social & Personal"), "facebook": ("Facebook", "Social & Personal"),
    "linkedin": ("LinkedIn", "Work & Professional"), "github": ("GitHub", "Technology & Accounts"),
    "netflix": ("Netflix", "Entertainment"), "uidai": ("UIDAI (Aadhaar)", "Government & Official"),
    "income tax": ("Income Tax Dept.", "Government & Official"), "epfo": ("EPFO", "Government & Official"),
}
_CATEGORY_WORDS = {
    "Banking & Finance": ["account", "a/c", "debited", "credited", "upi", "neft", "imps", "emi", "loan",
                          "credit card", "debit card", "balance", "bank", "txn", "transaction", "kyc"],
    "Shopping & Delivery": ["order", "delivered", "shipped", "out for delivery", "package", "parcel",
                            "refund", "return", "courier", "tracking"],
    "Food & Delivery": ["restaurant", "food", "delivery partner", "your meal", "khana"],
    "Travel & Transport": ["pnr", "train", "flight", "boarding", "booking", "cab", "ride", "bus", "gate",
                           "platform", "check-in", "departure"],
    "Telecom & Utilities": ["recharge", "data", "plan", "validity", "electricity", "gas", "water bill",
                            "broadband", "postpaid", "prepaid"],
    "Government & Official": ["aadhaar", "aadhar", "pan card", "income tax", "passport", "gov.in",
                              "municipal", "challan", "e-challan"],
    "Education": ["assignment", "exam", "class", "lecture", "semester", "college", "university",
                  "professor", "submission", "result", "attendance", "syllabus", "hostel", "students"],
    "Work & Professional": ["meeting", "client", "project", "deadline", "report", "team", "standup",
                            "interview", "manager", "deliverable", "sprint", "offer letter"],
    "Healthcare": ["appointment", "doctor", "hospital", "prescription", "lab report", "clinic", "medicine"],
    "Promotions & Offers": ["offer", "sale", "discount", "% off", "coupon", "cashback", "deal", "free",
                            "limited time", "voucher", "shop now"],
    "Social & Personal": ["bhai", "yaar", "mom", "dad", "love", "party", "dinner", "birthday", "miss you",
                          "hey", "bro", "dost", "ghar"],
}


def detect_sender(text: str) -> SenderInfo:
    evidence = []
    name = sender_id = None
    category = None
    m = re.search(r"\b(?:[A-Z]{2})-([A-Z0-9]{5,9})(?:-[A-Z])?\b", text)
    if m:
        sender_id = m.group(0)
        mapped = _SENDER_IDS.get(m.group(1))
        name, category = mapped if mapped else (m.group(1), None)
        evidence.append(f"SMS sender ID {sender_id}")
    if not name:
        m = re.search(r"^\s*from:\s*([^<\n]+?)\s*(?:<[^>]+>)?\s*$", text, re.I | re.M)
        if m:
            name = m.group(1).strip()
            evidence.append("email 'From:' header")
    lowered = text.lower()
    if not name:
        # the brand the message opens with ("HDFC Bank: ...") beats merchants mentioned later
        hits = []
        for key, (brand, cat) in _BRANDS.items():
            m = re.search(rf"(?<![\w.]){re.escape(key)}(?![\w])", lowered)
            if m:
                hits.append((m.start(), brand, cat))
        if hits:
            pos, brand, cat = min(hits)
            name, category = brand, cat
            evidence.append(("message opens with " if pos < 15 else "mentions ") + brand)
    if not name:
        m = re.search(r"(?:regards|thanks|thank you|cheers|best|sincerely)[,!]?\s*\n+\s*([A-Z][\w .'-]{1,40})\s*$",
                      text.strip(), re.I)
        if m:
            name = m.group(1).strip()
            evidence.append("email signature")
        else:
            m = re.search(r"[-–—]\s*(?:Team\s+)?([A-Z][\w&.'-]{1,30}(?:\s+[A-Z][\w&.'-]+)?)\s*$", text.strip())
            if m:
                name = m.group(1).strip()
                evidence.append("sign-off")
    return SenderInfo(name=name, sender_id=sender_id, category=category or "Unknown", evidence=evidence)


def classify_category(text: str, sender: SenderInfo, has_otp: bool, intent: str) -> str:
    if has_otp:
        return "Authentication (OTP)"
    if intent == "Security alert":
        return "Security alert"
    lowered = text.lower()
    scores = {cat: sum(1 for w in words if _has_word(w, lowered) or (not w[0].isalnum() and w in lowered))
              for cat, words in _CATEGORY_WORDS.items()}
    if sender.category != "Unknown":
        scores[sender.category] = scores.get(sender.category, 0) + 2
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General"


# ============================================================
# Replies
# ============================================================

REPLY_TEMPLATES = {
    "Meeting or appointment": [
        ("Confirm", "Thank you for the update. I can attend{when}. See you then."),
        ("Ask to reschedule", "Thanks for letting me know. Could we shift this to another time? I am free later in the day or tomorrow."),
        ("Ask for details", "Thanks. Could you please share the venue or link and the agenda?"),
    ],
    "Payment or bill": [
        ("Acknowledge", "Noted, thank you. I will complete the payment{amount}{by}."),
        ("Ask for details", "Could you please share the exact amount and the payment details again?"),
        ("Request time", "Thanks for the reminder. May I have a couple of extra days to complete this payment?"),
    ],
    "Deadline or submission": [
        ("Acknowledge", "Understood. I will submit it{by}."),
        ("Ask for clarity", "Thanks. Could you please confirm the format and where I should submit it?"),
        ("Request extension", "Thank you for the reminder. Would it be possible to get a short extension?"),
    ],
    "Invitation": [
        ("Accept", "Thank you so much for the invitation. I would love to come!"),
        ("Decline politely", "Thank you for inviting me. Unfortunately I cannot make it, but I hope it goes wonderfully."),
        ("Maybe", "Thanks for the invite! I will confirm as soon as I check my schedule."),
    ],
    "Thanks": [
        ("Warm", "You are most welcome! Happy to help anytime."),
        ("Short", "No problem at all!"),
    ],
    "Apology": [
        ("Reassure", "No worries at all, it happens. Thanks for letting me know."),
        ("Move on", "It is okay. Let us sort it out together."),
    ],
    "Delivery or travel": [
        ("Acknowledge", "Thanks for the update. I will keep an eye out."),
        ("Ask for status", "Could you please share the latest status or tracking details?"),
    ],
    "Transaction alert": [
        ("Not me", "I did not make this transaction. Please block my card/account and raise a dispute."),
        ("Noted", "No reply needed if you made this transaction. If not, call the number on the back of your card."),
    ],
    "Security alert": [
        ("Not me", "This was not me. Change your password now from the official app and log out of other devices."),
    ],
    "Promotion or offer": [
        ("Ignore", "No reply needed. Promotional message."),
    ],
    "Question": [
        ("Will check", "Good question. Let me check and get back to you shortly."),
        ("Ask for details", "Could you share a little more detail so I can answer properly?"),
    ],
    "General message": [
        ("Acknowledge", "Thanks for your message. I have noted it."),
        ("Ask for details", "Thanks for reaching out. Could you share a bit more detail?"),
    ],
}


def suggest_replies(intent, sentiment=None, facts: Optional[dict] = None) -> list[dict]:
    """Return a list of {"label", "reply"} suggestions, filled with dates/amounts when known."""
    facts = facts or {}
    dates, times, amounts = facts.get("dates", []), facts.get("times", []), facts.get("amounts", [])
    when_parts = [p for p in (dates[:1] + times[:1])]
    fill = {
        "when": (" on " if dates and not dates[0].lower().startswith(("today", "tomorrow", "tonight", "this", "next"))
                 else " ") + " at ".join(when_parts) if when_parts else " at the proposed time",
        "amount": f" of {amounts[0]}" if amounts else "",
        "by": f" by {dates[0]}" if dates else " before the deadline" if intent == "Deadline or submission"
        else " before the due date",
    }
    templates = REPLY_TEMPLATES.get(intent, REPLY_TEMPLATES["General message"])
    replies = []
    for label, reply in templates:
        try:
            reply = reply.format(**fill)
        except (KeyError, IndexError):
            pass
        replies.append({"label": label, "reply": re.sub(r"\s{2,}", " ", reply)})
    if sentiment == "Negative":
        replies.insert(0, {
            "label": "Empathetic",
            "reply": "I am sorry for the trouble. Thank you for telling me, and I will do my best to sort this out quickly.",
        })
    return replies


# ============================================================
# Full analysis
# ============================================================


def _priority(due: str, urgency: str) -> str:
    low = due.lower()
    if urgency == "High" or any(w in low for w in ("today", "tonight", "asap", "eod", "आज", "aaj")):
        return "High"
    if urgency == "Medium" or any(w in low for w in ("tomorrow", "kal", "कल")):
        return "Medium"
    return "Low" if due == "Not specified" else "Medium"


def _summary(category, intent, otp, facts, actions, sender) -> str:
    who = f" from {sender.name}" if sender.name else ""
    if otp.primary:
        extra = f", valid {otp.validity}" if otp.validity else ""
        svc = f" for {otp.service}" if otp.service else who
        return f"Verification code {otp.primary}{svc}{extra}. Never share it."
    bits = []
    if facts["amounts"]:
        bits.append(facts["amounts"][0])
    if facts["dates"] or facts["times"]:
        bits.append("due " + " ".join((facts["dates"][:1] + facts["times"][:1])))
    head = f"{intent}{who}"
    if actions:
        task = actions[0].task
        return f"{head}: {task[:110]}{'...' if len(task) > 110 else ''}"
    return head + (f" ({', '.join(bits)})" if bits else "") + "."


class MessageService:
    def analyze(self, text) -> MessageAnalysis:
        if not isinstance(text, str):
            raise TypeError("Text must be a string.")
        if not text.strip():
            from .errors import InputError

            raise InputError("Please paste a message first.")
        language = detect_message_language(text)
        facts = extract_entities(text)
        otp = extract_otp(text)
        urgency = detect_urgency(text)
        intent = classify_intent(text)
        if otp.codes:
            intent = "Verification code (OTP)"
            if otp.validity:
                urgency["signals"].append(f"code valid {otp.validity}")
                urgency["score"] += 2
                urgency["level"] = "High" if urgency["score"] >= 5 else "Medium"
        sender = detect_sender(text)
        category = classify_category(text, sender, bool(otp.codes), intent)

        actions = [ActionItem(task=a["task"], due=a["due"], priority=_priority(a["due"], urgency["level"]))
                   for a in extract_action_items(text)]
        if otp.primary:
            svc = f" on {otp.service}" if otp.service else ""
            valid = f" (valid {otp.validity})" if otp.validity else ""
            actions.insert(0, ActionItem(task=f"Enter code {otp.primary}{svc} only if you requested it{valid}. "
                                              "Never share it with anyone.",
                                         due=otp.validity or "Now", priority="High"))

        sentiment, sentiment_detail = None, None
        try:
            from .sentiment import get_sentiment_service

            s = get_sentiment_service().analyze(text)
            sentiment_detail = s.model_dump()
            sentiment = s.label if s.confidence >= 0.55 else "Neutral"
        except Exception as exc:  # sentiment is optional for message analysis
            log.warning("message.sentiment_failed", error=str(exc))

        try:
            from scam_shield import check_message

            r = check_message(text)
            risk = RiskInfo(score=r["score"], level=r["level"], reasons=r["reasons"],
                            links=r["links"], advice=r["advice"])
        except Exception as exc:
            log.warning("message.risk_failed", error=str(exc))
            risk = RiskInfo(level="Unknown", advice=["Risk check unavailable."])
        if otp.codes and risk.score >= 20:
            risk.advice.insert(0, "This message contains a code AND scam signals: never read the code out "
                                  "to a caller or type it on a link from this message.")

        if otp.codes:
            replies = [{"label": "No reply needed",
                        "reply": "Automated verification code. Do not reply, and do not share the code with anyone."}]
        else:
            replies = suggest_replies(intent, sentiment, facts)
        words = len(re.findall(r"\w+", text))
        result = MessageAnalysis(
            language=language, otp=otp, facts=facts, references=extract_references(text),
            sender=sender, category=category, intent=intent, urgency=urgency, actions=actions,
            sentiment=sentiment, sentiment_detail=sentiment_detail, risk=risk, replies=replies,
            summary=_summary(category, intent, otp, facts, actions, sender),
            word_count=words, reading_seconds=max(1, round(words / 200 * 60)),
        )
        log.info("message.analyzed", category=category, intent=intent, otp=bool(otp.codes), risk=risk.level)
        return result


_service: Optional[MessageService] = None


def get_message_service() -> MessageService:
    global _service
    if _service is None:
        _service = MessageService()
    return _service


def analyze_message(text) -> dict:
    """Legacy entry point: the full analysis as a plain dictionary."""
    res = get_message_service().analyze(text)
    out = res.model_dump()
    out["actions"] = [{"task": a.task, "due": a.due, "priority": a.priority} for a in res.actions]
    return out
