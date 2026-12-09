"""
One table that maps the project's language labels to every engine's codes.

    label  -> project label used by the LID model ('fra', 'hin', 'zho' ...)
    iso1   -> ISO 639-1 / Google / Argos code ('fr', 'hi', 'zh-CN')
    nllb   -> NLLB-200 code ('fra_Latn', 'hin_Deva')
    marian -> code used in Helsinki-NLP/opus-mt-{src}-{tgt} model names

Labels that the LID model cannot detect but engines can translate INTO
(Gujarati, Punjabi, ...) are included with ``detectable=False``.
'hinglish' / 'hin_rom' are pseudo-labels for romanised Hindi and code-mixed text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Lang:
    label: str
    name: str
    iso1: Optional[str] = None
    nllb: Optional[str] = None
    marian: Optional[str] = None
    detectable: bool = True


_ROWS = [
    # label, name, iso1, nllb, marian
    ("eng", "English", "en", "eng_Latn", "en"),
    ("afr", "Afrikaans", "af", "afr_Latn", "af"),
    ("amh", "Amharic", "am", "amh_Ethi", "am"),
    ("ara", "Arabic", "ar", "arb_Arab", "ar"),
    ("ast", "Asturian", None, "ast_Latn", None),
    ("awa", "Awadhi", None, "awa_Deva", None),
    ("aze", "Azerbaijani", "az", "azj_Latn", "az"),
    ("bel", "Belarusian", "be", "bel_Cyrl", "be"),
    ("ben", "Bengali", "bn", "ben_Beng", "bn"),
    ("ber", "Berber / Kabyle", None, "kab_Latn", "ber"),
    ("bho", "Bhojpuri", None, "bho_Deva", None),
    ("bre", "Breton", None, None, "br"),
    ("bul", "Bulgarian", "bg", "bul_Cyrl", "bg"),
    ("cat", "Catalan", "ca", "cat_Latn", "ca"),
    ("ceb", "Cebuano", "ceb", "ceb_Latn", "ceb"),
    ("ces", "Czech", "cs", "ces_Latn", "cs"),
    ("cym", "Welsh", "cy", "cym_Latn", "cy"),
    ("dan", "Danish", "da", "dan_Latn", "da"),
    ("deu", "German", "de", "deu_Latn", "de"),
    ("ell", "Greek", "el", "ell_Grek", "el"),
    ("epo", "Esperanto", "eo", "epo_Latn", "eo"),
    ("est", "Estonian", "et", "est_Latn", "et"),
    ("eus", "Basque", "eu", "eus_Latn", "eu"),
    ("fao", "Faroese", None, "fao_Latn", "fo"),
    ("fin", "Finnish", "fi", "fin_Latn", "fi"),
    ("fra", "French", "fr", "fra_Latn", "fr"),
    ("fry", "Western Frisian", "fy", None, "fy"),
    ("gla", "Scottish Gaelic", "gd", "gla_Latn", "gd"),
    ("gle", "Irish", "ga", "gle_Latn", "ga"),
    ("glg", "Galician", "gl", "glg_Latn", "gl"),
    ("hbs", "Serbo-Croatian", "hr", "hrv_Latn", "sh"),
    ("heb", "Hebrew", "iw", "heb_Hebr", "he"),
    ("hin", "Hindi", "hi", "hin_Deva", "hi"),
    ("hun", "Hungarian", "hu", "hun_Latn", "hu"),
    ("hye", "Armenian", "hy", "hye_Armn", "hy"),
    ("isl", "Icelandic", "is", "isl_Latn", "is"),
    ("ita", "Italian", "it", "ita_Latn", "it"),
    ("jav", "Javanese", "jw", "jav_Latn", "jv"),
    ("jpn", "Japanese", "ja", "jpn_Jpan", "ja"),
    ("kat", "Georgian", "ka", "kat_Geor", "ka"),
    ("kaz", "Kazakh", "kk", "kaz_Cyrl", "kk"),
    ("khm", "Khmer", "km", "khm_Khmr", "km"),
    ("kor", "Korean", "ko", "kor_Hang", "ko"),
    ("kur", "Kurdish", "ku", "kmr_Latn", "ku"),
    ("lat", "Latin", "la", None, "la"),
    ("lit", "Lithuanian", "lt", "lit_Latn", "lt"),
    ("lvs", "Latvian", "lv", "lvs_Latn", "lv"),
    ("mag", "Magahi", None, "mag_Deva", None),
    ("mai", "Maithili", None, "mai_Deva", None),
    ("mal", "Malayalam", "ml", "mal_Mlym", "ml"),
    ("mar", "Marathi", "mr", "mar_Deva", "mr"),
    ("mkd", "Macedonian", "mk", "mkd_Cyrl", "mk"),
    ("mon", "Mongolian", "mn", "khk_Cyrl", "mn"),
    ("msa", "Malay / Indonesian", "ms", "zsm_Latn", "ms"),
    ("nld", "Dutch", "nl", "nld_Latn", "nl"),
    ("nor", "Norwegian", "no", "nob_Latn", "no"),
    ("oci", "Occitan", "oc", "oci_Latn", "oc"),
    ("pes", "Persian", "fa", "pes_Arab", "fa"),
    ("pol", "Polish", "pl", "pol_Latn", "pl"),
    ("por", "Portuguese", "pt", "por_Latn", "pt"),
    ("ron", "Romanian", "ro", "ron_Latn", "ro"),
    ("rus", "Russian", "ru", "rus_Cyrl", "ru"),
    ("slk", "Slovak", "sk", "slk_Latn", "sk"),
    ("slv", "Slovenian", "sl", "slv_Latn", "sl"),
    ("spa", "Spanish", "es", "spa_Latn", "es"),
    ("sqi", "Albanian", "sq", "als_Latn", "sq"),
    ("swe", "Swedish", "sv", "swe_Latn", "sv"),
    ("swh", "Swahili", "sw", "swh_Latn", "sw"),
    ("tam", "Tamil", "ta", "tam_Taml", "ta"),
    ("tat", "Tatar", "tt", "tat_Cyrl", "tt"),
    ("tel", "Telugu", "te", "tel_Telu", "te"),
    ("tgl", "Tagalog", "tl", "tgl_Latn", "tl"),
    ("tha", "Thai", "th", "tha_Thai", "th"),
    ("tuk", "Turkmen", "tk", "tuk_Latn", "tk"),
    ("tur", "Turkish", "tr", "tur_Latn", "tr"),
    ("uig", "Uyghur", "ug", "uig_Arab", "ug"),
    ("ukr", "Ukrainian", "uk", "ukr_Cyrl", "uk"),
    ("urd", "Urdu", "ur", "urd_Arab", "ur"),
    ("uzb", "Uzbek", "uz", "uzn_Latn", "uz"),
    ("vie", "Vietnamese", "vi", "vie_Latn", "vi"),
    ("war", "Waray", None, "war_Latn", "war"),
    ("xho", "Xhosa", "xh", "xho_Latn", "xh"),
    ("yid", "Yiddish", "yi", "ydd_Hebr", "yi"),
    ("zho", "Chinese (Simplified)", "zh-CN", "zho_Hans", "zh"),
]

# Translation targets the LID model does not detect, but engines support.
_TARGET_ONLY = [
    ("guj", "Gujarati", "gu", "guj_Gujr", "gu"),
    ("pan", "Punjabi", "pa", "pan_Guru", "pa"),
    ("kan", "Kannada", "kn", "kan_Knda", "kn"),
    ("ory", "Odia", "or", "ory_Orya", None),
    ("asm", "Assamese", "as", "asm_Beng", None),
    ("npi", "Nepali", "ne", "npi_Deva", None),
    ("sin", "Sinhala", "si", "sin_Sinh", None),
]

LANGS: dict[str, Lang] = {}
for _r in _ROWS:
    LANGS[_r[0]] = Lang(*_r)
for _r in _TARGET_ONLY:
    LANGS[_r[0]] = Lang(*_r, detectable=False)

# Pseudo-labels for romanised Hindi.  Engines receive Devanagari Hindi instead
# (see translation.prepare_source) except LLMs, which read Hinglish natively.
LANGS["hin_rom"] = Lang("hin_rom", "Hindi (romanised)", "hi", "hin_Deva", "hi", True)
LANGS["hinglish"] = Lang("hinglish", "Hinglish (Hindi + English)", "hi", "hin_Deva", "hi", True)

# Sub-language codes that the LID model merges into one label.
_ALIASES = {
    "bos": "hbs", "hrv": "hbs", "srp": "hbs", "ind": "msa", "zsm": "msa", "max": "msa",
    "nob": "nor", "nno": "nor", "kab": "ber", "arz": "ara", "arq": "ara",
    "cmn": "zho", "wuu": "zho", "yue": "zho", "chinese": "zho", "mandarin": "zho",
    "he": "heb", "jv": "jav", "zh": "zho", "fil": "tgl", "filipino": "tgl",
    "indonesian": "msa", "malay": "msa", "norwegian": "nor", "farsi": "pes",
    "auto": "auto", "detect": "auto", "detect automatically": "auto",
}


def resolve(value: Optional[str]) -> Optional[str]:
    """Accept a label, ISO-1 code, NLLB code or display name and return the label.

    Returns 'auto' for automatic detection and None when nothing matches.
    """
    if value is None:
        return None
    key = str(value).strip()
    if not key:
        return None
    low = key.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    if low in LANGS:
        return low
    for lab, lang in LANGS.items():
        if lang.name.lower() == low or (lang.iso1 and lang.iso1.lower() == low) \
                or (lang.nllb and lang.nllb.lower() == low):
            return lab
    try:  # names from the original languages.py (e.g. "Serbo-Croatian (Bosnian/...)")
        from languages import name_to_label

        lab = name_to_label(key)
        if lab:
            return lab
    except Exception:
        pass
    for lab, lang in LANGS.items():  # loose prefix match: "chinese" -> "Chinese (Simplified)"
        if lang.name.lower().startswith(low):
            return lab
    return None


def name_of(label: Optional[str]) -> str:
    if not label:
        return "Unknown"
    if label in LANGS:
        return LANGS[label].name
    try:
        from languages import display_name

        return display_name(label)
    except Exception:
        return label


def get(label: str) -> Optional[Lang]:
    return LANGS.get(label)


def target_choices() -> list[tuple[str, str]]:
    """(label, name) pairs for UI drop-downs, English first, then alphabetical."""
    items = [(lab, lang.name) for lab, lang in LANGS.items() if lab not in ("hin_rom",)]
    items.sort(key=lambda x: (x[0] != "eng", x[1]))
    return items


def is_hindi_like(label: Optional[str]) -> bool:
    return label in ("hin", "hin_rom", "hinglish")
