"""
Romanised Hindi -> Devanagari, word by word, for code-mixed (Hinglish) input.

Neural MT engines such as NLLB-200, Marian and Argos know Hindi only in
Devanagari, so "Kal meeting 5 baje hai" is prepared as "कल meeting 5 बजे है"
before translation: words the code-switch analyzer tags as romanised Hindi are
converted, English words are left untouched (NMT handles English loanwords in
Hindi well).  LLM providers skip this step - they read Hinglish natively.

Lookup order per word:
  1. a hand-checked map of ~250 very common Hinglish words,
  2. a lexicon learned from the project's own Hindi sentences
     (every Devanagari word is romanised the way people type on phones and the
     most frequent spelling wins),
  3. rule-based ITRANS transliteration as a last resort.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter, defaultdict
from typing import Iterable, Optional

from .config import PROJECT_ROOT
from .logs import get_logger

log = get_logger("hinglish")

CORE = {
    "hai": "है", "hain": "हैं", "ho": "हो", "hoga": "होगा", "hogi": "होगी", "honge": "होंगे",
    "tha": "था", "thi": "थी", "the": "थे", "nahi": "नहीं", "nahin": "नहीं", "nhi": "नहीं",
    "na": "ना", "mat": "मत", "kya": "क्या", "kyun": "क्यों", "kyu": "क्यों", "kyon": "क्यों",
    "kyunki": "क्योंकि", "kyonki": "क्योंकि", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी",
    "kab": "कब", "kahan": "कहाँ", "kaha": "कहा", "kaun": "कौन", "kitna": "कितना",
    "kitne": "कितने", "kitni": "कितनी", "main": "मैं", "mai": "मैं", "mein": "में", "me": "में",
    "mujhe": "मुझे", "mujhko": "मुझको", "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
    "tum": "तुम", "tumhe": "तुम्हें", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी", "tu": "तू",
    "tera": "तेरा", "teri": "तेरी", "aap": "आप", "aapko": "आपको", "aapka": "आपका",
    "aapki": "आपकी", "aapke": "आपके", "hum": "हम", "humein": "हमें", "hame": "हमें",
    "hamara": "हमारा", "hamari": "हमारी", "yeh": "यह", "ye": "ये", "woh": "वह", "wo": "वो",
    "voh": "वह", "isko": "इसको", "usko": "उसको", "unko": "उनको", "inko": "इनको", "ko": "को",
    "ka": "का", "ki": "की", "ke": "के", "se": "से", "par": "पर", "pe": "पे", "aur": "और",
    "ya": "या", "lekin": "लेकिन", "magar": "मगर", "agar": "अगर", "toh": "तो", "to": "तो",
    "bhi": "भी", "hi": "ही", "abhi": "अभी", "kal": "कल", "aaj": "आज", "parso": "परसों",
    "ab": "अब", "phir": "फिर", "fir": "फिर", "baad": "बाद", "pehle": "पहले", "jaldi": "जल्दी",
    "der": "देर", "bahut": "बहुत", "bohot": "बहुत", "bahot": "बहुत", "bohut": "बहुत",
    "zyada": "ज़्यादा", "jyada": "ज़्यादा", "kam": "कम", "thoda": "थोड़ा", "thodi": "थोड़ी",
    "sab": "सब", "sabko": "सबको", "kuch": "कुछ", "kuchh": "कुछ", "koi": "कोई", "kisi": "किसी",
    "karo": "करो", "kar": "कर", "karna": "करना", "kiya": "किया", "karte": "करते",
    "karenge": "करेंगे", "kare": "करे", "karein": "करें", "karunga": "करूँगा", "karungi": "करूँगी",
    "aana": "आना", "ana": "आना", "aao": "आओ", "aaya": "आया", "aayi": "आई", "aaye": "आए",
    "aate": "आते", "jao": "जाओ", "jana": "जाना", "jaana": "जाना", "jaate": "जाते",
    "gaya": "गया", "gayi": "गई", "gaye": "गए", "chalo": "चलो", "chal": "चल", "raha": "रहा",
    "rahi": "रही", "rahe": "रहे", "milte": "मिलते", "milna": "मिलना", "mil": "मिल",
    "milega": "मिलेगा", "dena": "देना", "do": "दो", "de": "दे", "dedo": "दे दो", "lena": "लेना",
    "le": "ले", "lo": "लो", "bolo": "बोलो", "bol": "बोल", "bata": "बता", "batao": "बताओ",
    "batana": "बताना", "dekho": "देखो", "dekh": "देख", "suno": "सुनो", "sun": "सुन",
    "samajh": "समझ", "pata": "पता", "theek": "ठीक", "thik": "ठीक", "accha": "अच्छा",
    "acha": "अच्छा", "achha": "अच्छा", "acchi": "अच्छी", "achhi": "अच्छी", "acche": "अच्छे",
    "sahi": "सही", "galat": "ग़लत", "yaar": "यार", "bhai": "भाई", "behen": "बहन",
    "dost": "दोस्त", "ghar": "घर", "paisa": "पैसा", "paise": "पैसे", "kaam": "काम",
    "log": "लोग", "din": "दिन", "raat": "रात", "subah": "सुबह", "shaam": "शाम",
    "khana": "खाना", "khaana": "खाना", "chai": "चाय", "pani": "पानी", "paani": "पानी",
    "bas": "बस", "bilkul": "बिल्कुल", "zaroor": "ज़रूर", "jaroor": "ज़रूर", "shukriya": "शुक्रिया",
    "dhanyavad": "धन्यवाद", "namaste": "नमस्ते", "sirf": "सिर्फ़", "wala": "वाला", "wali": "वाली",
    "wale": "वाले", "sath": "साथ", "saath": "साथ", "liye": "लिए", "lie": "लिए",
    "wahan": "वहाँ", "yahan": "यहाँ", "idhar": "इधर", "udhar": "उधर", "isliye": "इसलिए",
    "chahiye": "चाहिए", "sakta": "सकता", "sakti": "सकती", "sakte": "सकते", "padega": "पड़ेगा",
    "lagta": "लगता", "lagti": "लगती", "laga": "लगा", "hua": "हुआ", "hui": "हुई", "hue": "हुए",
    "wapas": "वापस", "bahar": "बाहर", "andar": "अंदर", "baje": "बजे", "tak": "तक",
    "bhej": "भेज", "bhejo": "भेजो", "bhejna": "भेजना", "bhejdo": "भेज दो", "kitab": "किताब",
    "padhai": "पढ़ाई", "padhna": "पढ़ना", "khush": "ख़ुश", "dukhi": "दुखी", "pyaar": "प्यार",
    "pyar": "प्यार", "mast": "मस्त", "badhiya": "बढ़िया", "bekar": "बेकार", "bekaar": "बेकार",
    "bakwas": "बकवास", "ghatiya": "घटिया", "mazaa": "मज़ा", "maza": "मज़ा", "gussa": "ग़ुस्सा",
    "pareshan": "परेशान", "thak": "थक", "thaka": "थका", "neend": "नींद", "bola": "बोला",
    "socha": "सोचा", "matlab": "मतलब", "samay": "समय", "waqt": "वक़्त", "jab": "जब",
    "tab": "तब", "apna": "अपना", "apni": "अपनी", "apne": "अपने", "kisko": "किसको",
    "bhool": "भूल", "yaad": "याद", "khatam": "ख़त्म", "shuru": "शुरू", "haan": "हाँ",
    "ha": "हाँ", "nai": "नहीं", "kripya": "कृपया", "turant": "तुरंत", "zara": "ज़रा",
    "jara": "ज़रा", "humko": "हमको", "tumko": "तुमको", "unka": "उनका", "uska": "उसका",
    "uski": "उसकी", "iska": "इसका", "iski": "इसकी", "aapse": "आपसे", "mujhse": "मुझसे",
    "kidhar": "किधर", "aise": "ऐसे", "waise": "वैसे", "kabhi": "कभी", "hamesha": "हमेशा",
    "sabse": "सबसे", "ekdum": "एकदम", "kaafi": "काफ़ी", "kafi": "काफ़ी", "pakka": "पक्का",
    "sach": "सच", "jhooth": "झूठ", "baat": "बात", "baatein": "बातें", "bachche": "बच्चे",
    "mummy": "मम्मी", "papa": "पापा", "beta": "बेटा", "beti": "बेटी", "chaliye": "चलिए",
    "dijiye": "दीजिए", "kijiye": "कीजिए", "boliye": "बोलिए", "rakho": "रखो", "rakh": "रख",
    "khol": "खोल", "band": "बंद", "jaldi se": "जल्दी से", "milenge": "मिलेंगे",
}

_ROMAN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# CORE words that are also everyday English words: only converted when the
# code-switch analyzer itself tagged them as romanised Hindi.
ENGLISH_HOMOGRAPHS = {
    "the", "to", "do", "me", "main", "hi", "ho", "log", "sun", "band", "mat", "bas", "le", "lo",
    "ha", "na", "de", "par", "din", "mil", "tab", "jab", "kar", "so", "ye", "bata", "ban", "mail",
    "dost", "tak", "pata", "kam", "chal", "raha", "bus", "ab", "hum", "lie", "wale", "beta", "ki",
    "ka", "ke", "se", "ko", "ya", "aa", "us", "is", "in", "an", "on", "or", "he", "we", "be",
}
_LEXICON_PATH = PROJECT_ROOT / "outputs" / "hinglish_deva_lexicon.json"


def _casual(word: str) -> str:
    try:
        from hinglish import casualise

        return casualise(word)
    except Exception:
        w = word.lower().replace("aa", "a").replace("ee", "i").replace("oo", "u")
        if len(w) > 3 and w.endswith("a") and w[-2] not in "aeiou":
            w = w[:-1]
        return w


class HinglishTransliterator:
    def __init__(self):
        self._lexicon: Optional[dict[str, str]] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def _load_lexicon(self) -> dict[str, str]:
        if self._lexicon is not None:
            return self._lexicon
        with self._lock:
            if self._lexicon is not None:
                return self._lexicon
            lex: dict[str, str] = {}
            if _LEXICON_PATH.is_file():
                try:
                    lex = json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))
                except Exception:
                    lex = {}
            if not lex:
                lex = self._build_lexicon()
                try:
                    _LEXICON_PATH.parent.mkdir(parents=True, exist_ok=True)
                    _LEXICON_PATH.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
                except OSError:
                    pass  # read-only deployment: keep it in memory
            self._lexicon = lex
            return lex

    @staticmethod
    def _build_lexicon() -> dict[str, str]:
        path = PROJECT_ROOT / "data" / "language_dataset.csv"
        if not path.is_file():
            return {}
        try:
            import pandas as pd

            from hinglish import devanagari_to_roman
        except Exception as exc:
            log.warning("hinglish.lexicon_unavailable", error=str(exc))
            return {}
        df = pd.read_csv(path, usecols=["text", "label"])
        freq: Counter = Counter()
        for sentence in df.loc[df.label == "hin", "text"]:
            freq.update(re.findall(r"[ऀ-ॣ०-ॿ]+", str(sentence)))
        by_roman: dict[str, Counter] = defaultdict(Counter)
        for word, count in freq.items():
            try:
                by_roman[devanagari_to_roman(word)][word] += count
            except Exception:
                continue
        lex = {roman: c.most_common(1)[0][0] for roman, c in by_roman.items() if roman}
        log.info("hinglish.lexicon_built", entries=len(lex))
        return lex

    # ------------------------------------------------------------------
    def word(self, word: str) -> tuple[str, str]:
        """Return (devanagari, source) for one romanised Hindi word."""
        low = word.lower()
        if low in CORE:
            return CORE[low], "core"
        lex = self._load_lexicon()
        key = _casual(low)
        if key in lex:
            return lex[key], "lexicon"
        return self._itrans(low), "itrans"

    @staticmethod
    def _itrans(word: str) -> str:
        try:
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate
        except Exception:
            return word
        w = word
        if len(w) > 2 and w.endswith("a") and w[-2] not in "aeiou":
            w = w[:-1] + "A"            # a written final 'a' is long in Hindi typing
        w = w.replace("ee", "I").replace("oo", "U").replace("aa", "A")
        try:
            return transliterate(w, sanscript.ITRANS, sanscript.DEVANAGARI)
        except Exception:
            return word

    # ------------------------------------------------------------------
    def convert(self, text: str, tags: Iterable[tuple[str, Optional[str]]]) -> tuple[str, dict]:
        """Rebuild ``text`` with every word tagged 'hin_rom' written in Devanagari.

        ``tags`` is the code-switch analyzer output [(token, label)].  Spacing and
        punctuation of the original text are preserved exactly.
        """
        stats: Counter = Counter()
        out, pos = [], 0
        for tok, lab in tags:
            idx = text.find(tok, pos)
            if idx < 0:
                continue
            low = tok.lower()
            is_hindi = lab == "hin_rom" or (lab == "eng" and low in CORE and low not in ENGLISH_HOMOGRAPHS)
            if is_hindi and _ROMAN_WORD.fullmatch(tok):
                deva, src = self.word(tok)
                stats[src] += 1
                out.append(text[pos:idx])
                out.append(deva)
            else:
                out.append(text[pos:idx + len(tok)])
            pos = idx + len(tok)
        out.append(text[pos:])
        info = {"converted": sum(stats.values()), **dict(stats)}
        return "".join(out), info


_instance: Optional[HinglishTransliterator] = None


def get_transliterator() -> HinglishTransliterator:
    global _instance
    if _instance is None:
        _instance = HinglishTransliterator()
    return _instance
