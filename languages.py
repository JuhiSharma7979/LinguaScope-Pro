"""
Language metadata for LinguaScope Pro.

* CODE_INFO      : ISO 639-3 code -> (display name, language family)
* LABEL_GROUPS   : near-identical written varieties that are merged into ONE
                   label.  Every merge is listed in the report (Table 5) so the
                   policy is transparent and can be switched off by editing
                   this dictionary and re-running ``python train.py``.
* display_name() : label -> human readable name used by the app.
"""

CODE_INFO = {
    "afr": ("Afrikaans", "Indo-European (Germanic)"),
    "amh": ("Amharic", "Afro-Asiatic (Semitic)"),
    "ang": ("Old English", "Indo-European (Germanic)"),
    "ara": ("Arabic", "Afro-Asiatic (Semitic)"),
    "arq": ("Algerian Arabic", "Afro-Asiatic (Semitic)"),
    "arz": ("Egyptian Arabic", "Afro-Asiatic (Semitic)"),
    "ast": ("Asturian", "Indo-European (Romance)"),
    "awa": ("Awadhi", "Indo-European (Indo-Aryan)"),
    "aze": ("Azerbaijani", "Turkic"),
    "bel": ("Belarusian", "Indo-European (Slavic)"),
    "bho": ("Bhojpuri", "Indo-European (Indo-Aryan)"),
    "ben": ("Bengali", "Indo-European (Indo-Aryan)"),
    "ber": ("Berber", "Afro-Asiatic (Berber)"),
    "bos": ("Bosnian", "Indo-European (Slavic)"),
    "bre": ("Breton", "Indo-European (Celtic)"),
    "bul": ("Bulgarian", "Indo-European (Slavic)"),
    "cat": ("Catalan", "Indo-European (Romance)"),
    "cbk": ("Chavacano", "Creole (Spanish-based)"),
    "ceb": ("Cebuano", "Austronesian"),
    "ces": ("Czech", "Indo-European (Slavic)"),
    "cha": ("Chamorro", "Austronesian"),
    "cmn": ("Mandarin Chinese", "Sino-Tibetan"),
    "cor": ("Cornish", "Indo-European (Celtic)"),
    "csb": ("Kashubian", "Indo-European (Slavic)"),
    "cym": ("Welsh", "Indo-European (Celtic)"),
    "dan": ("Danish", "Indo-European (Germanic)"),
    "deu": ("German", "Indo-European (Germanic)"),
    "dsb": ("Lower Sorbian", "Indo-European (Slavic)"),
    "dtp": ("Central Dusun", "Austronesian"),
    "ell": ("Greek", "Indo-European (Hellenic)"),
    "eng": ("English", "Indo-European (Germanic)"),
    "epo": ("Esperanto", "Constructed"),
    "est": ("Estonian", "Uralic"),
    "eus": ("Basque", "Language isolate"),
    "fao": ("Faroese", "Indo-European (Germanic)"),
    "fin": ("Finnish", "Uralic"),
    "fra": ("French", "Indo-European (Romance)"),
    "fry": ("Western Frisian", "Indo-European (Germanic)"),
    "gla": ("Scottish Gaelic", "Indo-European (Celtic)"),
    "gle": ("Irish", "Indo-European (Celtic)"),
    "glg": ("Galician", "Indo-European (Romance)"),
    "gsw": ("Swiss German", "Indo-European (Germanic)"),
    "heb": ("Hebrew", "Afro-Asiatic (Semitic)"),
    "hin": ("Hindi", "Indo-European (Indo-Aryan)"),
    "hrv": ("Croatian", "Indo-European (Slavic)"),
    "hsb": ("Upper Sorbian", "Indo-European (Slavic)"),
    "hun": ("Hungarian", "Uralic"),
    "hye": ("Armenian", "Indo-European (Armenian)"),
    "ido": ("Ido", "Constructed"),
    "ile": ("Interlingue", "Constructed"),
    "ina": ("Interlingua", "Constructed"),
    "ind": ("Indonesian", "Austronesian"),
    "isl": ("Icelandic", "Indo-European (Germanic)"),
    "ita": ("Italian", "Indo-European (Romance)"),
    "jav": ("Javanese", "Austronesian"),
    "jpn": ("Japanese", "Japonic"),
    "kab": ("Kabyle", "Afro-Asiatic (Berber)"),
    "kat": ("Georgian", "Kartvelian"),
    "kaz": ("Kazakh", "Turkic"),
    "khm": ("Khmer", "Austroasiatic"),
    "kor": ("Korean", "Koreanic"),
    "kur": ("Kurdish", "Indo-European (Iranian)"),
    "kzj": ("Coastal Kadazan", "Austronesian"),
    "lat": ("Latin", "Indo-European (Italic)"),
    "lfn": ("Lingua Franca Nova", "Constructed"),
    "lit": ("Lithuanian", "Indo-European (Baltic)"),
    "lvs": ("Latvian", "Indo-European (Baltic)"),
    "mag": ("Magahi", "Indo-European (Indo-Aryan)"),
    "mai": ("Maithili", "Indo-European (Indo-Aryan)"),
    "mal": ("Malayalam", "Dravidian"),
    "mar": ("Marathi", "Indo-European (Indo-Aryan)"),
    "max": ("North Moluccan Malay", "Austronesian"),
    "mhr": ("Eastern Mari", "Uralic"),
    "mkd": ("Macedonian", "Indo-European (Slavic)"),
    "mon": ("Mongolian", "Mongolic"),
    "nds": ("Low German", "Indo-European (Germanic)"),
    "nld": ("Dutch", "Indo-European (Germanic)"),
    "nno": ("Norwegian Nynorsk", "Indo-European (Germanic)"),
    "nob": ("Norwegian Bokmal", "Indo-European (Germanic)"),
    "nov": ("Novial", "Constructed"),
    "oci": ("Occitan", "Indo-European (Romance)"),
    "orv": ("Old East Slavic", "Indo-European (Slavic)"),
    "pam": ("Kapampangan", "Austronesian"),
    "pes": ("Persian", "Indo-European (Iranian)"),
    "pms": ("Piedmontese", "Indo-European (Romance)"),
    "pol": ("Polish", "Indo-European (Slavic)"),
    "por": ("Portuguese", "Indo-European (Romance)"),
    "ron": ("Romanian", "Indo-European (Romance)"),
    "rus": ("Russian", "Indo-European (Slavic)"),
    "slk": ("Slovak", "Indo-European (Slavic)"),
    "slv": ("Slovenian", "Indo-European (Slavic)"),
    "spa": ("Spanish", "Indo-European (Romance)"),
    "sqi": ("Albanian", "Indo-European (Albanian)"),
    "srp": ("Serbian", "Indo-European (Slavic)"),
    "swe": ("Swedish", "Indo-European (Germanic)"),
    "swg": ("Swabian", "Indo-European (Germanic)"),
    "swh": ("Swahili", "Niger-Congo (Bantu)"),
    "tam": ("Tamil", "Dravidian"),
    "tat": ("Tatar", "Turkic"),
    "tel": ("Telugu", "Dravidian"),
    "tgl": ("Tagalog", "Austronesian"),
    "tha": ("Thai", "Kra-Dai"),
    "tuk": ("Turkmen", "Turkic"),
    "tur": ("Turkish", "Turkic"),
    "tzl": ("Talossan", "Constructed"),
    "uig": ("Uyghur", "Turkic"),
    "ukr": ("Ukrainian", "Indo-European (Slavic)"),
    "urd": ("Urdu", "Indo-European (Indo-Aryan)"),
    "uzb": ("Uzbek", "Turkic"),
    "vie": ("Vietnamese", "Austroasiatic"),
    "war": ("Waray", "Austronesian"),
    "wuu": ("Wu Chinese", "Sino-Tibetan"),
    "xho": ("Xhosa", "Niger-Congo (Bantu)"),
    "yid": ("Yiddish", "Indo-European (Germanic)"),
    "yue": ("Cantonese", "Sino-Tibetan"),
    "zsm": ("Malay", "Austronesian"),
}

# Written varieties that cannot be told apart reliably from a short sentence
# are merged into one label.  This is the same practice used by fastText-LID
# (e.g. Serbo-Croatian) and by WiLI.  "label" -> (display name, member codes).
LABEL_GROUPS = {
    "hbs": ("Serbo-Croatian (Bosnian/Croatian/Serbian)", ("bos", "hrv", "srp")),
    "msa": ("Malay / Indonesian", ("ind", "zsm", "max")),
    "nor": ("Norwegian (Bokmal/Nynorsk)", ("nob", "nno")),
    "ber": ("Berber / Kabyle (Amazigh)", ("ber", "kab")),
    "ara": ("Arabic (Standard/Egyptian/Algerian)", ("ara", "arz", "arq")),
    "zho": ("Chinese (Mandarin/Wu/Cantonese)", ("cmn", "wuu", "yue")),
}

CODE_TO_LABEL = {}
for _label, (_name, _members) in LABEL_GROUPS.items():
    for _code in _members:
        CODE_TO_LABEL[_code] = _label


def label_of(code):
    """Return the training label for an ISO 639-3 code."""
    return CODE_TO_LABEL.get(code, code)


def display_name(label):
    """Human readable language name for a label."""
    if label in LABEL_GROUPS:
        return LABEL_GROUPS[label][0]
    if label in CODE_INFO:
        return CODE_INFO[label][0]
    return label


def family_of(label):
    if label in LABEL_GROUPS:
        members = LABEL_GROUPS[label][1]
        return CODE_INFO[members[0]][1]
    return CODE_INFO.get(label, ("", "Unknown"))[1]


def name_to_label(name):
    """Reverse lookup: display name (any case) -> label."""
    key = str(name).strip().lower()
    for code, (nm, _) in CODE_INFO.items():
        if nm.lower() == key:
            return label_of(code)
    for label, (nm, _) in LABEL_GROUPS.items():
        if nm.lower() == key:
            return label
    return None
