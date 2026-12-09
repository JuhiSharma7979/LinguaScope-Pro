"""
OTP / verification-code extraction that does not confuse codes with money,
years, phone numbers, order IDs or tracking numbers.

Approach: find every token that COULD be a code, then score it from its context.

Candidates
    numeric       482910                         4-8 digits, not part of a bigger number
    split         482 910 / 55-21-90             2-3 groups, 4-8 digits in total
    prefixed      G-482910, FB-12345             letters + hyphen + digits (Google, Facebook ...)
    alphanumeric  AB12CD, X7K9P2                 letters AND digits, only with a code keyword

Positive evidence
    "OTP is 482910", "OTP: 482910", "482910 is your verification code",
    "use 482910 to log in", same sentence as a code keyword, "do not share",
    "valid for 10 minutes", typical 6-digit length ...  in 8 languages incl. Hinglish/Hindi.
Negative evidence
    currency before it (Rs, ₹, INR, $), units after it (min, GB, %, km),
    reference labels (order, txn, ref, PNR, A/C, card ending, #), phone labels
    (call, helpline, toll free), years (in 2026, FY 2025), dates, promo codes.

Every accepted code comes with a confidence (0-1) and the reasons behind it;
every rejected number is listed with the reason it was rejected.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Optional

from .schemas import OTPMatch, OTPResult

# ------------------------------------------------------------------
# Keyword lexicons
# ------------------------------------------------------------------
STRONG_KW = (
    r"o\.?t\.?p|one[\s-]?time[\s-]?(?:password|passcode|pass\s?code|pin|code)|"
    r"verification\s+code|verify\s+code|verification\s+pin|security\s+code|"
    r"auth(?:entication)?\s+code|log\s?-?in\s+code|sign[\s-]?in\s+code|passcode|"
    r"confirmation\s+code|access\s+code|2fa\s+code|two[\s-]factor\s+code|activation\s+code|"
    r"ओटीपी|ओ\.टी\.पी|सत्यापन\s+कोड|वन\s+टाइम\s+पासवर्ड|ওটিপি|"
    r"c[oó]digo(?:\s+de\s+(?:verificaci[oó]n|verifica[cç][aã]o|seguridad|seguran[cç]a|acceso|acesso|confirmaci[oó]n))?|"
    r"code\s+de\s+(?:v[ée]rification|confirmation|s[ée]curit[ée])|"
    r"(?:best[äa]tigungs|verifizierungs|sicherheits)code|codice(?:\s+di\s+verifica)?|"
    r"kode\s+(?:verifikasi|otp)"
)
WEAK_KW = r"code|pin|token|password|kod|कोड|पिन"
_STRONG = re.compile(rf"(?<![\w])(?:{STRONG_KW})(?![\w])", re.I)
_WEAK = re.compile(rf"(?<![\w])(?:{WEAK_KW})(?![\w])", re.I)

_GENUINE_CUES = re.compile(
    r"do\s*n[o']?t\s+share|never\s+share|don'?t\s+share|not\s+to\s+share|valid\s+(?:for|till|until|upto)|"
    r"expires?\s+in|share\s+na\s+kar|kisi\s+ke\s+saath|किसी\s+के\s+साथ|साझा\s+न|मान्य|"
    r"no\s+lo\s+compartas|ne\s+le\s+partagez|nicht\s+weiter",
    re.I)
_PROMO = re.compile(r"\b(?:off|discount|coupon|promo|cashback|offer|voucher|deal|sale|save|flat|"
                    r"extra|free\s+delivery|apply|applicable|redeem|checkout|shop|order\s+now)\b|%", re.I)

# ------------------------------------------------------------------
# Candidate patterns
# ------------------------------------------------------------------
_NUMERIC = re.compile(r"(?<![\w@#/.,:₹$€£\-])(?<!\d[ \-])(\d{4,8})(?![\w%/@])(?![.,:]\d)(?![ \-]\d)")
_SPLIT = re.compile(r"(?<![\w\-#/.])(\d{2,4})([ \-])(\d{2,4})(?:\2(\d{2,4}))?(?![\w\-/])")
_PREFIXED = re.compile(r"(?<![\w\-])([A-Za-z]{1,4})-(\d{4,8})(?![\w\-])")
_ALNUM = re.compile(r"(?<![\w\-#/@.])([A-Za-z0-9]{4,10})(?![\w\-@])")

# ------------------------------------------------------------------
# Context patterns (applied to the text right before / after a candidate)
# ------------------------------------------------------------------
_CONNECT = r"(?:\s|[:=\-–—]|\bis\b|\bwas\b|\bhai\b|है|\bes\b|\best\b|\bist\b|\bé\b|\bno\.?\b|\bnumber\b|\bcode\b|\bthe\b|\byour\b|\bka\b|\bki\b|\bke\b|\bhe\b)*"
_BEFORE_DIRECT_STRONG = re.compile(rf"(?:{STRONG_KW}){_CONNECT}$", re.I)
_BEFORE_LOOSE_STRONG = re.compile(rf"(?:{STRONG_KW})[^\n.]{{0,45}}?(?:\bis\b|:|=|-|\bhai\b|है|\bes\b|\best\b|\bist\b)\s*$", re.I)
_BEFORE_DIRECT_WEAK = re.compile(rf"(?:{WEAK_KW}){_CONNECT}$", re.I)
_AFTER_IS_CODE = re.compile(rf"^\s*(?:is|as|hai|है|es|est|ist|é|será)\b[^\n]{{0,45}}?(?:{STRONG_KW}|\bcode\b|\bpin\b|कोड)", re.I)
_BEFORE_USE = re.compile(r"\b(?:use|enter|type|input|apply|use\s+code|enter\s+code|dalein|daale|डालें)\s*[:\-]?\s*$", re.I)
_AFTER_PURPOSE = re.compile(r"^\s*(?:to|for|as)\s+(?:verify|log\s?-?in|sign\s?-?in|complete|confirm|authenti|reset|access|"
                            r"activate|proceed|continue|your|the|otp|verification|login|authoriz|validate)", re.I)

_CURRENCY_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr\b|\$|\busd\b|€|£|\beur\b|\bamt\.?|\bamount(?:\s+of)?|\bbal(?:ance)?\b(?:\s+is)?|"
                              r"\bdebited\b(?:\s+(?:by|with|for))?|\bcredited\b(?:\s+(?:by|with))?|\bpaid\b|\bworth\b|\bprice\b|\bfee\b)\W{0,3}$", re.I)
_UNIT_AFTER = re.compile(r"^\s*(?:%|percent|/-|mins?\b|minutes?\b|hrs?\b|hours?\b|secs?\b|seconds?\b|days?\b|"
                         r"gb\b|mb\b|kb\b|km\b|kg\b|g\b|ml\b|rs\b|inr\b|rupees?\b|dollars?\b|points?\b|pts\b|"
                         r"items?\b|units?\b|calories\b|steps\b|users?\b|views?\b|likes?\b|followers?\b|people\b|"
                         r"students?\b|rooms?\b|sq\.?\s?ft\b|ft\b|m\b|cm\b|mm\b)", re.I)
_REF_BEFORE = re.compile(
    r"(?:\bref(?:erence)?|\btxn|\btransaction|\border|\bord|\binvoice|\binv|\bbill|\breceipt|\bticket|\bpnr|\bawb|"
    r"\btracking|\btrack|\bshipment|\bconsignment|\bpolicy|\baccount|\ba/c|\bacct|\bcard|\bending(?:\s+with)?|"
    r"\bid|\bcustomer\s+id|\bemp(?:loyee)?\s+id|\broll\s+no|\breg(?:istration)?|\bbooking|\bcase|\bcomplaint|"
    r"\brequest|\butr|\brrn|\bimps|\bneft|\bupi|\bvpa|\bflight|\btrain|\bseat|\bcoach|\bplatform|\broom|\bflat|"
    r"\bhouse|\bplot|\bpin\s?code|\bpincode|\bzip|\bpostal|\bversion|\bv|\bmodel|\bserial|\bbatch|\bitem|\bsku|\bx{2,}|\*{2,})"
    r"(?:\s*(?:no\.?|number|num|id|#|code))?\s*[:#.\-]?\s*$", re.I)
_PHONE_BEFORE = re.compile(r"(?:\bcall|\bcontact|\bhelpline|\btoll[\s-]?free|\bcustomer\s+care|\bph(?:one)?|\bmob(?:ile)?|"
                           r"\bwhatsapp|\bsms|\bdial|\btel|\bfax|\bext)\.?\s*(?:us|me|on|at|to|no\.?|number)?\s*[:\-]?\s*(?:\+?\d{1,3}[\s-]?)?$", re.I)
_YEAR_BEFORE = re.compile(r"(?:\bin|\bsince|\bof|\byear|\byr|\bfy|©|\bcopyright|\bbatch|\bclass\s+of|\bsession|\bsem(?:ester)?|"
                          r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?|\d{1,2}(?:st|nd|rd|th)?)\s*,?\s*$", re.I)
_MASKED = re.compile(r"^[xX*]+\d+$|^\d+[xX*]+$")
_VALIDITY = re.compile(
    r"(?:valid|expires?|expiring|expiry|validity)\s*(?:only\s+)?(?:for|in|within|till|until|upto|up\s+to|:)?\s*"
    r"(?:the\s+next\s+)?(\d{1,3}\s*(?:sec(?:ond)?s?|min(?:ute)?s?|mins|hours?|hrs?)|\d{1,2}:\d{2}\s*(?:am|pm)?)"
    r"|(\d{1,3})\s*(?:मिनट|minute\s+tak|min\s+tak)", re.I)
_SERVICE_PATTERNS = [
    re.compile(r"(?:otp|code|password|pin)\s+(?:for|to|on)\s+(?:your\s+)?(?:login\s+(?:to|on)\s+)?([A-Z][\w&'.]*(?:\s+[A-Z][\w&'.]*)?)"),
    re.compile(r"(?:verify|log\s?-?in\s+to|sign\s?-?in\s+to|access|activate)\s+(?:your\s+)?([A-Z][\w&'.]*(?:\s+[A-Z][\w&'.]*)?)"),
    re.compile(r"^\s*(?:<#>\s*)?([A-Z][\w&'.]*(?:\s+[A-Z][\w&'.]*)?)\s*[:\-]\s", re.M),
    re.compile(r"[-–—]\s*(?:Team\s+)?([A-Z][\w&'.]+)\s*$"),
]
_SERVICE_STOP = {"Your", "The", "Dear", "Hi", "Hello", "Use", "Enter", "OTP", "Code", "Do", "Never", "This",
                 "Account", "Login", "Verification", "Please", "Valid", "Note", "Alert", "Txn", "Do not",
                 "Aapka", "Apna", "Kripya", "Customer", "User", "Thanks", "Team"}


def normalise_digits(text: str) -> str:
    """Convert any Unicode decimal digits (Devanagari ०-९, Bengali ...) to ASCII."""
    out = []
    for ch in text:
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = max(text.rfind("\n", 0, start), max((m.end() - 1 for m in re.finditer(r"[.!?।]\s", text[:start])), default=-1))
    right_nl = text.find("\n", end)
    m = re.search(r"[.!?।](?:\s|$)", text[end:])
    right = min(x for x in (right_nl if right_nl >= 0 else len(text), end + m.start() + 1 if m else len(text)))
    return left + 1, right


def _is_date_like(parts: list[str]) -> bool:
    nums = [int(p) for p in parts]
    if len(parts) == 3:
        d, m, y = nums
        if (1 <= d <= 31 and 1 <= m <= 12) or (1 <= nums[1] <= 12 and 1 <= nums[2] <= 31 and len(parts[0]) == 4):
            return True
        if len(parts[2]) == 4 and 1900 <= nums[2] <= 2100:
            return True
    if len(parts) == 2 and len(parts[0]) <= 2 and len(parts[1]) == 4 and 1900 <= nums[1] <= 2100:
        return True
    return False


class _Cand:
    __slots__ = ("start", "end", "display", "code", "kind", "score", "reasons", "rejections")

    def __init__(self, start, end, display, code, kind):
        self.start, self.end, self.display, self.code, self.kind = start, end, display, code, kind
        self.score, self.reasons, self.rejections = 0.0, [], []

    def add(self, points: float, why: str):
        self.score += points
        (self.reasons if points > 0 else self.rejections).append(why)


def _candidates(text: str) -> list[_Cand]:
    found: list[_Cand] = []
    taken: list[tuple[int, int]] = []

    def free(s, e):
        return all(e <= a or s >= b for a, b in taken)

    for m in _PREFIXED.finditer(text):
        c = _Cand(m.start(), m.end(), m.group(0), m.group(2), "prefixed")
        c.add(1.2, f"service-style prefix '{m.group(1)}-'")
        found.append(c)
        taken.append((m.start(), m.end()))
    for m in _SPLIT.finditer(text):
        parts = [p for p in (m.group(1), m.group(3), m.group(4)) if p]
        digits = "".join(parts)
        if not 4 <= len(digits) <= 8 or not free(m.start(), m.end()):
            continue
        c = _Cand(m.start(), m.end(), m.group(0), digits, "split")
        if _is_date_like(parts):
            c.add(-6, "looks like a date")
        found.append(c)
        taken.append((m.start(), m.end()))
    for m in _NUMERIC.finditer(text):
        if not free(m.start(), m.end()):
            continue
        found.append(_Cand(m.start(), m.end(), m.group(1), m.group(1), "numeric"))
        taken.append((m.start(), m.end()))
    for m in _ALNUM.finditer(text):
        tok = m.group(1)
        if not free(m.start(), m.end()) or tok.isdigit() or tok.isalpha():
            continue
        if not (re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok)):
            continue
        c = _Cand(m.start(), m.end(), tok, tok, "alphanumeric")
        if _MASKED.match(tok):
            c.add(-8, "masked account/card number")
        if re.fullmatch(r"\d+(?:st|nd|rd|th|am|pm|gb|mb|kg|km|k|m|x|hrs?|mins?|s|pcs)", tok, re.I):
            c.add(-8, "number with a unit or suffix")
        if not tok.isupper() and not tok.isdigit() and not re.fullmatch(r"[a-z0-9]+", tok):
            c.add(-0.5, "mixed case")
        found.append(c)
        taken.append((m.start(), m.end()))
    return sorted(found, key=lambda c: c.start)


def _score(c: _Cand, text: str, has_strong: bool, has_genuine: bool, promo: bool) -> None:
    before = text[max(0, c.start - 60):c.start]
    after = text[c.end:c.end + 70]
    s0, s1 = _sentence_bounds(text, c.start, c.end)
    sentence = text[s0:s1]
    direct = False

    if _BEFORE_DIRECT_STRONG.search(before):
        c.add(4.2, "directly after an OTP/verification keyword")
        direct = True
    elif _BEFORE_LOOSE_STRONG.search(before):
        c.add(3.4, "after 'OTP ... is'")
        direct = True
    if _AFTER_IS_CODE.search(after):
        c.add(4.2, "followed by 'is your ... code'")
        direct = True
    if not direct and _BEFORE_DIRECT_WEAK.search(before):
        c.add(2.6, "directly after 'code'/'PIN'")
        direct = True
    if _BEFORE_USE.search(before) and _AFTER_PURPOSE.search(after):
        c.add(2.6, "'enter <code> to verify/confirm' instruction")
        direct = True
    elif _BEFORE_USE.search(before) and has_strong:
        c.add(1.6, "'use/enter <code>' instruction")
        direct = True
    if _AFTER_PURPOSE.search(after) and (has_strong or _WEAK.search(sentence)):
        c.add(1.0, "followed by 'to verify/log in'")

    if not direct:
        kw = _STRONG.search(sentence)
        if kw:
            dist = min(abs(kw.start() + s0 - c.start), abs(kw.end() + s0 - c.end))
            c.add(2.2 if dist <= 60 else 1.4, f"same sentence as '{kw.group(0)}'")
        elif _WEAK.search(sentence):
            c.add(0.8, "same sentence as 'code'")
        elif has_strong:
            c.add(0.8, "message mentions an OTP")
    if has_genuine:
        c.add(0.6, "message has OTP-style wording ('do not share', 'valid for')")
    c.add({6: 0.7, 4: 0.3, 5: 0.3, 8: 0.2, 7: 0.1}.get(len(c.code), 0.0), f"{len(c.code)}-character code")

    # ---- negative evidence -------------------------------------------
    if _CURRENCY_BEFORE.search(before):
        c.add(-7, "preceded by a currency/amount word")
    if _UNIT_AFTER.search(after):
        c.add(-6, "followed by a unit")
    if re.match(r"^\s*(?:\.\d|,\d{2,3}\b)", after):
        c.add(-6, "part of a larger number")
    ref = _REF_BEFORE.search(before)
    if ref and not _BEFORE_DIRECT_STRONG.search(before):
        c.add(-6, f"labelled as a reference ('{ref.group(0).strip()}')")
    if _PHONE_BEFORE.search(before):
        c.add(-6, "labelled as a phone number")
    if c.kind == "numeric" and len(c.code) == 4 and 1900 <= int(c.code) <= 2100:
        if _YEAR_BEFORE.search(before) or re.match(r"^\s*[-–/]\s*\d", after):
            c.add(-6, "looks like a year")
        elif not direct:
            c.add(-1.6, "could be a year")
    if re.match(r"^\s*[:.]\s*\d{2}\b", after) or re.match(r"^\s*(?:am|pm|a\.m\.|p\.m\.)\b", after, re.I):
        c.add(-6, "looks like a time")
    if promo and c.kind in ("alphanumeric", "numeric") and not has_strong:
        c.add(-5, "promo/coupon wording")
    if c.kind == "alphanumeric" and not direct:
        c.add(-3, "letters+digits without a code keyword")
    if c.kind == "split" and not direct and not _STRONG.search(sentence):
        c.add(-2.5, "spaced digits without a code keyword")


def _confidence(score: float) -> float:
    return round(1.0 / (1.0 + math.exp(-1.3 * (score - 2.0))), 3)


def _validity(text: str) -> Optional[str]:
    m = _VALIDITY.search(text)
    if not m:
        return None
    if m.group(1):
        v = re.sub(r"\s+", " ", m.group(1)).strip()
        v = re.sub(r"\bmins?\b", "minutes", v, flags=re.I)
        v = re.sub(r"\bhrs?\b", "hours", v, flags=re.I)
        v = re.sub(r"\bsecs?\b", "seconds", v, flags=re.I)
        if re.fullmatch(r"1 minutes", v):
            v = "1 minute"
        return v
    return f"{m.group(2)} minutes"


def _service(text: str) -> Optional[str]:
    for pat in _SERVICE_PATTERNS:
        for m in pat.finditer(text):
            name = m.group(1).strip(" .'")
            first = name.split()[0]
            if first in _SERVICE_STOP or name in _SERVICE_STOP or len(name) < 2:
                continue
            if re.fullmatch(r"[A-Z0-9-]{4,10}", name) and re.search(r"\d", name):
                continue
            return name
    return None


def extract_otp(text: str, threshold: float = 0.5) -> OTPResult:
    """Find verification codes in ``text``. Returns an OTPResult (possibly empty)."""
    if not isinstance(text, str) or not text.strip():
        return OTPResult()
    norm = normalise_digits(unicodedata.normalize("NFKC", text))
    has_strong = bool(_STRONG.search(norm))
    has_genuine = bool(_GENUINE_CUES.search(norm))
    promo = bool(_PROMO.search(norm))
    validity = _validity(norm)
    service = _service(norm)

    accepted: list[OTPMatch] = []
    rejected: list[dict] = []
    seen = set()
    for c in _candidates(norm):
        _score(c, norm, has_strong, has_genuine, promo)
        conf = _confidence(c.score)
        if conf >= threshold and c.code not in seen:
            seen.add(c.code)
            accepted.append(OTPMatch(code=c.code, display=c.display, confidence=conf, kind=c.kind,
                                     reasons=c.reasons[:4], service=service, validity=validity))
        else:
            rejected.append({"value": c.display, "confidence": conf,
                             "reason": "; ".join(c.rejections[:2]) or "no code keyword nearby"})
    accepted.sort(key=lambda m: -m.confidence)
    return OTPResult(
        codes=accepted,
        primary=accepted[0].code if accepted else None,
        is_otp_message=bool(accepted) or (has_strong and has_genuine),
        service=service if (accepted or has_strong) else None,
        validity=validity if (accepted or has_strong) else None,
        do_not_share_warning=bool(re.search(r"do\s*n[o']?t\s+share|never\s+share|share\s+na|साझा\s+न|"
                                            r"no\s+lo\s+compartas|ne\s+le\s+partagez", norm, re.I)),
        rejected=rejected,
    )


# ------------------------------------------------------------------
# Reference numbers (order IDs, transaction refs, PNR, tracking)
# ------------------------------------------------------------------
_REFERENCE_PATTERNS = [
    ("Order ID", re.compile(r"\border\s*(?:id|no\.?|number)?\s*[:#\-]?\s*#?\s*([A-Z0-9][A-Z0-9\-]{4,24})", re.I)),
    ("Transaction ref", re.compile(r"\b(?:txn|transaction|ref(?:erence)?|utr|rrn|upi\s+ref)\s*(?:id|no\.?|number)?\s*[:#\-]?\s*([A-Z0-9]{6,24})\b", re.I)),
    ("PNR", re.compile(r"\bpnr\s*(?:no\.?|number|status)?\s*[:#\-]?\s*(\d{10}|[A-Z0-9]{6})\b", re.I)),
    ("Tracking number", re.compile(r"\b(?:tracking|awb|consignment|shipment)\s*(?:id|no\.?|number)?\s*[:#\-]?\s*([A-Z0-9]{8,30})\b", re.I)),
    ("Account (masked)", re.compile(r"\b(?:a/c|acct|account|card)\s*(?:no\.?|number|ending(?:\s+(?:with|in))?)?\s*[:\-]?\s*((?:[xX*]{2,}\d{3,6})|(?:\d{4}))\b", re.I)),
    ("Reference", re.compile(r"(?<![\w&])#([A-Z0-9\-]{4,20})\b", re.I)),
]


def extract_references(text: str) -> list[dict]:
    norm = normalise_digits(text)
    out, seen = [], set()
    for kind, pat in _REFERENCE_PATTERNS:
        for m in pat.finditer(norm):
            val = m.group(1)
            if not re.search(r"\d", val) or val in seen:
                continue
            seen.add(val)
            out.append({"type": kind, "value": val})
    return out
