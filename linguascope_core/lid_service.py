"""
Language identification service.

Wraps the project's own trained assets - ``lid_model.py`` (106-label linear
SVM), ``codemix.py`` (word-level code-switch analyzer) and ``hinglish.py``
(romanised Hindi tagger) - behind one typed call:

    get_lid_service().detect("Kal meeting 5 baje hai")  -> LanguageInfo(code='hinglish', ...)

If the trained model cannot be loaded (missing file, incompatible
scikit-learn) the service degrades to script + word-clue detection and says
so in ``method`` instead of crashing.
"""

from __future__ import annotations

import re
import threading
from typing import Optional

from . import langcodes
from .errors import InputError
from .logs import get_logger
from .schemas import LanguageInfo

log = get_logger("lid")

_SCRIPT_RANGES = [
    ("Latin", 0x0041, 0x024F), ("Greek", 0x0370, 0x03FF), ("Cyrillic", 0x0400, 0x052F),
    ("Armenian", 0x0530, 0x058F), ("Hebrew", 0x0590, 0x05FF), ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF), ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF), ("Oriya", 0x0B00, 0x0B7F), ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F), ("Kannada", 0x0C80, 0x0CFF), ("Malayalam", 0x0D00, 0x0D7F),
    ("Sinhala", 0x0D80, 0x0DFF), ("Thai", 0x0E00, 0x0E7F), ("Georgian", 0x10A0, 0x10FF),
    ("Hangul", 0x1100, 0x11FF), ("Ethiopic", 0x1200, 0x137F), ("Khmer", 0x1780, 0x17FF),
    ("Hiragana", 0x3040, 0x309F), ("Katakana", 0x30A0, 0x30FF), ("Han", 0x4E00, 0x9FFF),
    ("Hangul", 0xAC00, 0xD7AF),
]

# Script -> label when the script alone is decisive (fallback path only).
_SCRIPT_LABEL = {
    "Devanagari": "hin", "Bengali": "ben", "Tamil": "tam", "Telugu": "tel", "Greek": "ell",
    "Thai": "tha", "Hangul": "kor", "Hiragana": "jpn", "Katakana": "jpn", "Han": "zho",
    "Gujarati": "guj", "Gurmukhi": "pan", "Kannada": "kan", "Malayalam": "mal",
    "Oriya": "ory", "Sinhala": "sin", "Armenian": "hye", "Georgian": "kat",
    "Ethiopic": "amh", "Khmer": "khm", "Hebrew": "heb", "Arabic": "ara", "Cyrillic": "rus",
}

_HINGLISH_CLUES = {
    "kya", "hai", "hain", "nahi", "nahin", "nhi", "mera", "meri", "mujhe", "aap", "tum",
    "hum", "kal", "aaj", "abhi", "bhai", "yaar", "jaldi", "kab", "kahan", "kaise", "kyun",
    "lekin", "aur", "bahut", "bohot", "accha", "acha", "theek", "thik", "karo", "kar",
    "karna", "bhej", "bhejo", "hoga", "hogi", "raha", "rahi", "wala", "wali", "ko", "ka",
    "ki", "ke", "se", "mat", "kuch", "tha", "thi", "batao", "chahiye", "kaam", "paisa",
}

_LANGDETECT_TO_LABEL = {
    "en": "eng", "fr": "fra", "es": "spa", "de": "deu", "it": "ita", "pt": "por", "nl": "nld",
    "hi": "hin", "ru": "rus", "ja": "jpn", "ko": "kor", "ar": "ara", "bn": "ben", "ta": "tam",
    "te": "tel", "tr": "tur", "id": "msa", "sv": "swe", "pl": "pol", "uk": "ukr", "vi": "vie",
    "zh-cn": "zho", "zh-tw": "zho", "fa": "pes", "ur": "urd", "el": "ell", "he": "heb",
    "da": "dan", "fi": "fin", "no": "nor", "cs": "ces", "ro": "ron", "hu": "hun",
}


def detect_script(text: str) -> str:
    counts: dict[str, int] = {}
    for ch in str(text):
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for name, lo, hi in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    return max(counts, key=counts.get) if counts else "Unknown"


class LIDService:
    def __init__(self):
        self._lock = threading.Lock()
        self._model_error: Optional[str] = None
        self._model_ok: Optional[bool] = None

    # ------------------------------------------------------------------
    @property
    def model_available(self) -> bool:
        if self._model_ok is None:
            with self._lock:
                if self._model_ok is None:
                    try:
                        from linguascope import get_analyzer, load_model

                        load_model()
                        get_analyzer()
                        self._model_ok = True
                    except Exception as exc:  # missing file, sklearn mismatch ...
                        self._model_ok = False
                        self._model_error = f"{type(exc).__name__}: {exc}"
                        log.warning("lid.model_unavailable", error=self._model_error)
        return bool(self._model_ok)

    @property
    def model_error(self) -> Optional[str]:
        return self._model_error

    # ------------------------------------------------------------------
    def detect(self, text: str, assurance: str = "standard") -> LanguageInfo:
        if not isinstance(text, str):
            raise InputError("Text must be a string.")
        if not text.strip():
            raise InputError("Please enter some text.")
        script = detect_script(text)
        if self.model_available:
            try:
                return self._detect_model(text, assurance, script)
            except ValueError:
                raise
            except Exception as exc:
                log.warning("lid.model_failed", error=str(exc))
        return self._detect_fallback(text, script)

    def _detect_model(self, text: str, assurance: str, script: str) -> LanguageInfo:
        from linguascope import analyze_text

        res = analyze_text(text, assurance)
        mix = res["code_mixed"]
        code, name = str(res["code"]), res["language"]
        if mix["is_code_mixed"] and "Hinglish" in mix["pattern"]:
            code, name = "hinglish", "Hinglish (Hindi + English)"
        elif mix.get("dominant") == "hin_rom" and not mix["is_code_mixed"]:
            code, name = "hin_rom", "Hindi (romanised)"
        reliable = bool(res["reliable"]) or code in ("hinglish", "hin_rom")
        return LanguageInfo(
            code=code, name=name, confidence=float(res["confidence"]), reliable=reliable,
            script=script, is_code_mixed=bool(mix["is_code_mixed"]),
            mix_pattern=mix["pattern"] if mix["is_code_mixed"] else None,
            languages=[(str(n), float(s)) for n, s in mix["languages"]],
            top3=[(str(n), float(p)) for n, p in res["top3"]],
            method="LinguaScope SVM + code-switch analyzer",
        )

    def _detect_fallback(self, text: str, script: str) -> LanguageInfo:
        words = re.findall(r"[a-zA-Z']+", text.lower())
        if script == "Latin" and words:
            hits = [w for w in words if w in _HINGLISH_CLUES]
            if len(set(hits)) >= 2 and len(hits) / len(words) >= 0.25:
                mixed = len(hits) / len(words) < 0.8
                code = "hinglish" if mixed else "hin_rom"
                return LanguageInfo(code=code, name=langcodes.name_of(code), confidence=None,
                                    reliable=False, script=script, is_code_mixed=mixed,
                                    mix_pattern="Hindi-English (Hinglish)" if mixed else None,
                                    method="fallback: Hinglish word clues")
        if script in _SCRIPT_LABEL and script not in ("Cyrillic", "Arabic"):
            lab = _SCRIPT_LABEL[script]
            return LanguageInfo(code=lab, name=langcodes.name_of(lab), confidence=None,
                                reliable=script not in ("Devanagari",), script=script,
                                method=f"fallback: {script} script")
        try:
            from langdetect import DetectorFactory, detect_langs

            DetectorFactory.seed = 0
            best = detect_langs(text)[0]
            lab = _LANGDETECT_TO_LABEL.get(best.lang, best.lang)
            return LanguageInfo(code=lab, name=langcodes.name_of(lab), confidence=float(best.prob),
                                reliable=best.prob >= 0.9 and len(text) >= 15, script=script,
                                method="fallback: langdetect")
        except Exception:
            pass
        lab = _SCRIPT_LABEL.get(script, "und")
        return LanguageInfo(code=lab, name=langcodes.name_of(lab) if lab != "und" else "Unknown",
                            confidence=None, reliable=False, script=script,
                            method="fallback: script only")

    # ------------------------------------------------------------------
    def word_tags(self, text: str) -> list[tuple[str, Optional[str]]]:
        """[(token, label)] from the code-switch analyzer; label None for punctuation."""
        if self.model_available:
            try:
                from linguascope import _ANALYZER_LOCK, get_analyzer

                with _ANALYZER_LOCK:
                    tags = get_analyzer().tag(text)
                return [(t, (str(l) if l else None)) for t, l in tags]
            except Exception as exc:
                log.warning("lid.tag_failed", error=str(exc))
        out = []
        for tok in re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text):
            if not re.match(r"\w", tok) or tok.isdigit():
                out.append((tok, None))
            elif re.search(r"[ऀ-ॿ]", tok):
                out.append((tok, "hin"))
            else:
                out.append((tok, "hin_rom" if tok.lower() in _HINGLISH_CLUES else "eng"))
        return out


_service: Optional[LIDService] = None


def get_lid_service() -> LIDService:
    global _service
    if _service is None:
        _service = LIDService()
    return _service
