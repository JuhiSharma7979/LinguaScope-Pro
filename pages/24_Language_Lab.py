# ============================================================
# LinguaScope - Language Lab (detection, statistics, scripts, comparison)
# Formerly app.py
# ============================================================

import re
import unicodedata
from collections import Counter

import streamlit as st
import pandas as pd
import numpy as np


try:
    from langdetect import detect, detect_langs, DetectorFactory
    DetectorFactory.seed = 42
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as tfidf_similarity
    TFIDF_AVAILABLE = True
except ImportError:
    TFIDF_AVAILABLE = False


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

from ui import setup_page  # noqa: E402

setup_page("Language Lab")


# ============================================================
# 2. LANGUAGE NAMES
# ============================================================

LANGUAGE_NAMES = {
    "en": "English",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "hi": "Hindi",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "ar": "Arabic",
    "bn": "Bengali",
    "ur": "Urdu",
    "tr": "Turkish",
    "el": "Greek",
    "pl": "Polish",
    "sv": "Swedish",
    "id": "Indonesian",
    "th": "Thai",
    "vi": "Vietnamese",
    "he": "Hebrew",
    "fa": "Persian",
    "sw": "Swahili",
}

SUPPORTED_LANGUAGES = [
    "English",
    "Spanish",
    "French",
    "German",
    "Italian",
    "Portuguese",
    "Dutch",
    "Hindi",
]


# ============================================================
# 3. GREETING DICTIONARY
# ============================================================

GREETING_DICTIONARY = {
    "English": [
        "hello", "hi", "hey", "good morning", "good evening",
        "good afternoon", "how are you",
    ],
    "French": [
        "bonjour", "salut", "bonsoir", "merci", "au revoir",
    ],
    "Spanish": [
        "hola", "buenos dias", "buenas tardes", "buenas noches",
        "gracias", "adios",
    ],
    "Italian": [
        "ciao", "buongiorno", "buonasera", "grazie", "arrivederci",
    ],
    "German": [
        "hallo", "guten morgen", "guten tag", "guten abend",
        "danke", "auf wiedersehen",
    ],
    "Portuguese": [
        "ola", "olá", "bom dia", "boa tarde", "boa noite",
        "obrigado", "obrigada", "tchau",
    ],
    "Russian": [
        "privet", "привет", "здравствуйте", "спасибо", "до свидания",
    ],
    "Japanese": [
        "こんにちは", "おはよう", "こんばんは", "ありがとう",
    ],
    "Korean": [
        "안녕하세요", "안녕", "감사합니다",
    ],
    "Chinese": [
        "你好", "您好", "谢谢", "再见",
    ],
    "Arabic": [
        "مرحبا", "السلام عليكم", "شكرا",
    ],
    "Hindi": [
        "namaste", "नमस्ते", "नमस्कार", "धन्यवाद",
    ],
    "Bengali": [
        "নমস্কার", "হ্যালো", "ধন্যবাদ",
    ],
    "Urdu": [
        "السلام علیکم", "سلام", "شکریہ",
    ],
    "Turkish": [
        "merhaba", "selam", "teşekkürler",
    ],
    "Greek": [
        "γειά", "γεια σου", "ευχαριστώ",
    ],
    "Dutch": [
        "hallo", "goedemorgen", "dank je",
    ],
    "Polish": [
        "cześć", "dzień dobry", "dziękuję",
    ],
    "Swedish": [
        "hej", "god morgon", "tack",
    ],
    "Indonesian": [
        "halo", "selamat pagi", "terima kasih",
    ],
    "Thai": [
        "สวัสดี", "ขอบคุณ",
    ],
    "Vietnamese": [
        "xin chào", "cảm ơn",
    ],
    "Hebrew": [
        "שלום", "תודה",
    ],
    "Persian": [
        "سلام", "ممنون",
    ],
    "Swahili": [
        "jambo", "habari", "asante",
    ],
}


# ============================================================
# 4. CODE-MIXED WORD DICTIONARIES
# ============================================================
# These word lists are clues for identifying code-switching.
# They are not a complete dictionary of any language.

CODE_MIXED_WORDS = {
    "English": {
        "let's", "lets", "go", "to", "buy", "some", "for", "the",
        "party", "i", "need", "before", "guests", "arrive", "later",
        "tonight", "i'm", "im", "a", "bit", "busy", "right", "now",
        "don't", "dont", "worry", "everything", "will", "be", "fine",
        "carpet", "this", "is", "my", "you", "are", "we", "they",
        "have", "and", "but", "today", "weather", "beautiful",
        "please", "call", "good", "morning", "hello", "supermarket",
        "to", "arrive", "guests", "need", "vacuum", "clean", "cleaning",
        "can", "could", "would", "should", "where", "when", "what",
        "why", "how", "the", "a", "an", "in", "on", "at", "with",
        "from", "is", "am", "was", "were", "it", "very", "much",
        "for", "your", "our", "their", "because", "fine", "beautiful",
    },
    "Spanish": {
        "supermercado", "frutas", "vacunar", "puedes", "llamarme",
        "hola", "gracias", "adios", "adiós", "por", "favor", "buenos",
        "dias", "días", "buenas", "noches", "estoy", "tengo", "quiero",
        "necesito", "comprar", "comida", "agua", "casa", "amigo",
        "amiga", "fiesta", "pero", "porque", "mañana", "hoy", "mucho",
        "muy", "el", "ella", "puedo", "llamar", "está", "esta", "para",
        "mercado", "tienda", "perro", "gato", "comer", "beber", "usted",
        "ustedes", "nosotros", "ellos", "ellas", "qué", "que", "cómo",
        "como", "dónde", "donde", "porqué", "ahora", "tarde", "noche",
        "cielo", "azul", "hermoso", "bonito", "su", "mi", "tu", "es",
        "son", "un", "una", "los", "las", "del", "al", "con", "sin",
        "hace", "tiempo", "lluvia", "sol", "suh", "llámame",
    },
    "Hindi": {
        "mat", "lo", "hai", "hain", "ho", "nahi", "nahin", "kya",
        "ka", "ki", "ke", "mein", "mera", "meri", "mere", "aaj",
        "kal", "accha", "achha", "bahut", "suno", "karo", "kar",
        "raha", "rahi", "rhe", "tum", "aap", "hum", "yaar", "chalo",
        "theek", "thik", "kyun", "kaise", "matlab", "wala", "wali",
        "wale", "acha", "nahi", "mujhe", "tumhe", "tera", "teri",
        "tere", "iska", "uska", "kuch", "sab", "abhi", "ghar",
        "paani", "pani", "khana", "accha", "sahi", "bahut", "aur",
        "mausam", "sundar", "suhana", "dost", "karna", "jao", "aao",
    },
}


# ============================================================
# 5. TEXT CLEANING AND TOKENIZATION
# ============================================================

def normalize_text(text):
    """Normalize text for matching while preserving the original text elsewhere."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    return text.lower().strip()


def tokenize_words(text):
    """Split text into words, including accented and non-English letters."""
    return re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", normalize_text(text), flags=re.UNICODE)


def clean_text(text):
    """Remove extra spaces and normalize line breaks."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ============================================================
# 6. GREETING DETECTION
# ============================================================

def find_greetings_in_text(text):
    """Find known greeting phrases anywhere in the input."""
    normalized = normalize_text(text)
    matches = []

    for language, greetings in GREETING_DICTIONARY.items():
        for greeting in greetings:
            greeting_normalized = normalize_text(greeting)

            if not greeting_normalized:
                continue

            # For alphabetic greetings, require word boundaries.
            if re.fullmatch(r"[a-zA-ZÀ-ÿ\s']+", greeting_normalized):
                pattern = r"(?<!\w)" + re.escape(greeting_normalized) + r"(?!\w)"
                if re.search(pattern, normalized, flags=re.IGNORECASE):
                    matches.append({
                        "language": language,
                        "matched_text": greeting,
                        "type": "Known greeting",
                    })
            else:
                if greeting_normalized in normalized:
                    matches.append({
                        "language": language,
                        "matched_text": greeting,
                        "type": "Known greeting",
                    })

    # Remove duplicate language/phrase matches.
    unique_matches = []
    seen = set()

    for item in matches:
        key = (item["language"], item["matched_text"])
        if key not in seen:
            seen.add(key)
            unique_matches.append(item)

    return unique_matches


# ============================================================
# 7. CODE-MIXED LANGUAGE DETECTION
# ============================================================

def detect_code_mixed_languages(text):
    """
    Identify likely English, Spanish, and Hindi words in one sentence.

    This is a word-clue heuristic. It helps identify code-switching,
    but cannot perfectly determine a word's language from spelling alone.
    """
    normalized = normalize_text(text)
    tokens = tokenize_words(text)
    token_set = set(tokens)

    matched_words = {}
    counts = {}

    for language, vocabulary in CODE_MIXED_WORDS.items():
        matched = sorted(token_set.intersection(vocabulary))
        matched_words[language] = matched
        counts[language] = len(matched)

    detected_languages = []

    # English needs several clues, since short words like "a", "to",
    # and "is" can also appear in other languages or names.
    english_clues = matched_words["English"]
    if len(english_clues) >= 2:
        detected_languages.append("English")

    # Spanish clue words are often distinctive, such as supermercado,
    # frutas, puedes, llamarme, fiesta, and mañana.
    distinctive_spanish = {
        "supermercado", "frutas", "vacunar", "puedes", "llamarme",
        "hola", "gracias", "adios", "adiós", "necesito", "comprar",
        "comida", "amigo", "amiga", "fiesta", "mañana", "hoy",
        "muy", "estoy", "tengo", "quiero", "buenos", "buenas",
        "días", "dias", "noches", "llámame", "llamar", "cielo",
        "azul", "hermoso", "bonito", "dónde", "donde", "puedo",
    }

    spanish_hits = set(matched_words["Spanish"]).intersection(distinctive_spanish)

    if len(spanish_hits) >= 1:
        detected_languages.append("Spanish")
    elif ("¿" in text or "¡" in text) and counts["Spanish"] >= 1:
        detected_languages.append("Spanish")

    # Hindi romanization uses many short words. Require multiple clues,
    # except the common phrase "mat lo".
    hindi_clues = set(matched_words["Hindi"])
    if len(hindi_clues) >= 2 or {"mat", "lo"}.issubset(token_set):
        detected_languages.append("Hindi")

    # Return a useful record of clues for the interface.
    evidence = []
    for language in ["English", "Spanish", "Hindi"]:
        if language in detected_languages:
            evidence.append({
                "Language": language,
                "Matched words": ", ".join(matched_words[language]),
                "Number of distinct clues": len(matched_words[language]),
            })

    return {
        "languages": detected_languages,
        "matched_words": matched_words,
        "evidence": evidence,
        "token_count": len(tokens),
        "normalized_text": normalized,
    }


# ============================================================
# 8. SCRIPT DETECTION
# ============================================================

def detect_script_details(text):
    """Count the scripts used in the input text."""
    script_counts = Counter()

    for character in text:
        if character.isspace() or not character.isalpha():
            continue

        name = unicodedata.name(character, "UNKNOWN")

        if "LATIN" in name:
            script_counts["Latin"] += 1
        elif "DEVANAGARI" in name:
            script_counts["Devanagari"] += 1
        elif "CYRILLIC" in name:
            script_counts["Cyrillic"] += 1
        elif "ARABIC" in name:
            script_counts["Arabic"] += 1
        elif "HIRAGANA" in name or "KATAKANA" in name:
            script_counts["Japanese Kana"] += 1
        elif "HANGUL" in name:
            script_counts["Hangul"] += 1
        elif "CJK" in name or "IDEOGRAPH" in name:
            script_counts["Chinese/Japanese Han"] += 1
        elif "BENGALI" in name:
            script_counts["Bengali"] += 1
        elif "GREEK" in name:
            script_counts["Greek"] += 1
        elif "HEBREW" in name:
            script_counts["Hebrew"] += 1
        elif "THAI" in name:
            script_counts["Thai"] += 1
        else:
            script_counts["Other"] += 1

    total = sum(script_counts.values())
    rows = []

    for script, count in script_counts.most_common():
        percentage = (count / total * 100) if total else 0
        rows.append({
            "Script": script,
            "Character count": count,
            "Percentage": round(percentage, 2),
        })

    return rows


# ============================================================
# 9. GENERAL LANGUAGE DETECTION
# ============================================================

def detect_language_details(text):
    """
    Detect one or more likely languages.

    Detection order:
    1. Recognize known greetings.
    2. Look for English/Spanish/Hindi code-mixing clues.
    3. Fall back to langdetect for a general language guess.

    The mixed-language heuristic is not a calibrated probability.
    """
    original_text = clean_text(text)

    if not original_text:
        return {
            "label": "No text entered",
            "languages": [],
            "method": "No input",
            "confidence": None,
            "evidence": [],
            "details": "Enter some text to detect its language.",
        }

    greeting_matches = find_greetings_in_text(original_text)
    greeting_languages = list(dict.fromkeys(
        item["language"] for item in greeting_matches
    ))

    mixed_result = detect_code_mixed_languages(original_text)
    mixed_languages = mixed_result["languages"]

    # Combine greeting detections and code-mixed word clues.
    combined_languages = list(dict.fromkeys(greeting_languages + mixed_languages))

    # When several languages are clearly represented, report them all.
    if len(combined_languages) >= 2:
        label = "Mixed: " + " + ".join(combined_languages)

        evidence = list(mixed_result["evidence"])
        for item in greeting_matches:
            evidence.append({
                "Language": item["language"],
                "Matched words": item["matched_text"],
                "Number of distinct clues": 1,
            })

        return {
            "label": label,
            "languages": combined_languages,
            "method": "Greeting dictionary + code-mixed word clues",
            "confidence": None,
            "evidence": evidence,
            "details": (
                "More than one language has been identified from known "
                "greetings or language-specific word clues. This is a "
                "heuristic result, not a calibrated confidence score."
            ),
        }

    # If we recognize one or more greetings, use that information.
    if len(greeting_languages) == 1:
        language = greeting_languages[0]

        # A single greeting does not necessarily mean the whole sentence
        # is in that language. Keep this label when there is no other clue.
        return {
            "label": language,
            "languages": [language],
            "method": "Known greeting dictionary",
            "confidence": None,
            "evidence": [{
                "Language": item["language"],
                "Matched words": item["matched_text"],
                "Number of distinct clues": 1,
            } for item in greeting_matches],
            "details": (
                "A known greeting or phrase was found. Longer text may "
                "contain additional languages that are not in the dictionary."
            ),
        }

    # PRIMARY detector: the LinguaScope Pro model (100+ languages) with
    # word-level code-switch analysis. Falls through to the older detectors
    # only if the trained model is not available.
    try:
        from linguascope import analyze_text
        scoped = analyze_text(original_text)
        mix = scoped["code_mixed"]
        if mix["is_code_mixed"]:
            names = [n for n, share in mix["languages"] if share >= 0.10]
            label = "Mixed: " + " + ".join(names) if names else scoped["language"]
            langs = names
            detail = ("Word-level analysis found more than one language in this "
                      "text (" + mix["pattern"] + ").")
        else:
            label = scoped["language"]
            langs = [scoped["language"]]
            detail = ("The LinguaScope model identified one dominant language. "
                      "Top alternatives: " + ", ".join(
                          f"{n} ({p:.0%})" for n, p in scoped["top3"][1:]) + ".")
            if not scoped.get("reliable", True):
                label = "Not sure - best guess: " + scoped["language"]
                detail = ("The confidence is below the reliability threshold, so this is only a "
                          "best guess. Most likely: " + ", ".join(
                              f"{n} ({p:.0%})" for n, p in scoped["top3"]) +
                          ". Add more text for a firmer answer.")
        return {
            "label": label,
            "languages": langs,
            "method": "LinguaScope Pro model",
            "confidence": scoped["confidence"],
            "evidence": [{"Language": n, "Share of words": f"{s:.0%}"}
                         for n, s in mix["languages"]],
            "details": detail,
        }
    except Exception:
        pass

    # A single code-mixed clue language is not enough to call it mixed.
    # Use the general detector as the fallback for full sentences.
    if LANGDETECT_AVAILABLE:
        try:
            detected_code = detect(original_text)
            detected_language = LANGUAGE_NAMES.get(
                detected_code,
                detected_code.upper(),
            )

            try:
                probability_list = detect_langs(original_text)
                top_confidence = (
                    round(probability_list[0].prob, 3)
                    if probability_list else None
                )
            except Exception:
                top_confidence = None

            # If the heuristic found one language and langdetect found
            # another, report both only if there are actual distinctive clues.
            if (
                len(mixed_languages) == 1
                and mixed_languages[0] != detected_language
                and len(mixed_result["matched_words"].get(mixed_languages[0], [])) >= 2
            ):
                languages = [detected_language, mixed_languages[0]]
                return {
                    "label": "Possible mixed: " + " + ".join(dict.fromkeys(languages)),
                    "languages": list(dict.fromkeys(languages)),
                    "method": "langdetect + word clues",
                    "confidence": top_confidence,
                    "evidence": mixed_result["evidence"],
                    "details": (
                        "The general detector and word clues suggest more "
                        "than one language. Review the matched words because "
                        "short or ambiguous words can cause false matches."
                    ),
                }

            return {
                "label": detected_language,
                "languages": [detected_language],
                "method": "langdetect",
                "confidence": top_confidence,
                "evidence": mixed_result["evidence"],
                "details": (
                    "A general language detector selected the most likely "
                    "language for the complete text. It may miss code-switching "
                    "inside a sentence."
                ),
            }

        except Exception as error:
            return {
                "label": "Unable to identify language",
                "languages": [],
                "method": "Detection error",
                "confidence": None,
                "evidence": mixed_result["evidence"],
                "details": str(error),
            }

    # If langdetect is not installed, still return any single-language clue.
    if len(mixed_languages) == 1:
        language = mixed_languages[0]
        return {
            "label": language + " (word clues)",
            "languages": [language],
            "method": "Code-mixed word clues",
            "confidence": None,
            "evidence": mixed_result["evidence"],
            "details": (
                "Only word clues were used. Install langdetect for an "
                "additional general-language fallback."
            ),
        }

    return {
        "label": "Language not confidently identified",
        "languages": [],
        "method": "No strong clues",
        "confidence": None,
        "evidence": [],
        "details": (
            "Try entering a longer sentence. Very short text and names "
            "may not contain enough information for reliable detection."
        ),
    }


# ============================================================
# 10. MULTIPLE-LANGUAGE INPUT DETECTION
# ============================================================

def detect_multiple_languages(text):
    """
    Detect known language clues in a full input and, where possible,
    show separate lines as individual segments.
    """
    result = detect_language_details(text)

    lines = [
        line.strip()
        for line in clean_text(text).splitlines()
        if line.strip()
    ]

    segment_rows = []

    for line in lines:
        segment_result = detect_language_details(line)
        segment_rows.append({
            "Text segment": line,
            "Detected language(s)": segment_result["label"],
            "Detection method": segment_result["method"],
        })

    return result, segment_rows


# ============================================================
# 11. TEXT STATISTICS
# ============================================================

def get_text_statistics(text):
    """Calculate basic text statistics."""
    cleaned = clean_text(text)
    words = tokenize_words(cleaned)
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?。！？])\s+", cleaned)
        if sentence.strip()
    ]

    characters_without_spaces = len(re.sub(r"\s", "", cleaned))
    unique_words = set(words)

    return {
        "Characters": len(cleaned),
        "Characters without spaces": characters_without_spaces,
        "Words": len(words),
        "Unique words": len(unique_words),
        "Sentences": len(sentences),
        "Paragraphs": len([p for p in cleaned.split("\n") if p.strip()]),
        "Average word length": (
            round(sum(len(word) for word in words) / len(words), 2)
            if words else 0
        ),
    }


def get_word_frequency(text):
    words = tokenize_words(text)
    counts = Counter(words)

    return pd.DataFrame(
        counts.most_common(20),
        columns=["Word", "Frequency"],
    )


# ============================================================
# 12. SEMANTIC COMPARISON MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_semantic_model():
    """
    Load the multilingual sentence-embedding model only when it is needed.

    The heavy sentence-transformers package is imported lazily here, rather
    than when LinguaScope starts. Streamlit then keeps the loaded model in
    memory so later comparisons do not reload it.
    """
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )
    except Exception:
        return None


def compare_meaning(text1, text2):
    """
    Compare two texts semantically where possible.

    The multilingual embedding model is preferred. If unavailable,
    TF-IDF provides a lexical similarity fallback, which is weaker
    for comparing translations across languages.
    """
    text1 = clean_text(text1)
    text2 = clean_text(text2)

    if not text1 or not text2:
        return {
            "score": None,
            "method": "No input",
            "explanation": "Enter both texts before comparing.",
        }

    if normalize_text(text1) == normalize_text(text2):
        return {
            "score": 1.0,
            "method": "Exact text match",
            "explanation": "The two texts are identical after normalization.",
        }

    # Map known greetings to a shared meaning where possible.
    greeting_matches_1 = find_greetings_in_text(text1)
    greeting_matches_2 = find_greetings_in_text(text2)

    greeting_language_sets_1 = {
        item["language"] for item in greeting_matches_1
    }
    greeting_language_sets_2 = {
        item["language"] for item in greeting_matches_2
    }

    greeting_groups = [
        {"hello", "hi", "hey", "bonjour", "salut", "hola", "ciao",
         "hallo", "olá", "ola", "привет", "こんにちは", "안녕하세요",
         "你好", "namaste", "नमस्ते"},
    ]

    normalized_1 = normalize_text(text1)
    normalized_2 = normalize_text(text2)

    for group in greeting_groups:
        if (
            any(word in normalized_1 for word in group)
            and any(word in normalized_2 for word in group)
        ):
            return {
                "score": 1.0,
                "method": "Known greeting meaning match",
                "explanation": (
                    "Both texts contain a recognized greeting from a "
                    "shared greeting group. This is a dictionary-based "
                    "match, not a general semantic evaluation."
                ),
            }

    model = load_semantic_model()

    if model is not None:
        try:
            embeddings = model.encode(
                [text1, text2],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            score = float(np.dot(embeddings[0], embeddings[1]))
            score = max(0.0, min(1.0, score))

            return {
                "score": score,
                "method": "Multilingual sentence embeddings",
                "explanation": (
                    "The model compares sentence representations and can "
                    "compare related text across supported languages. "
                    "The score is a similarity estimate, not a guarantee "
                    "that the sentences mean exactly the same thing."
                ),
            }
        except Exception:
            pass

    if TFIDF_AVAILABLE:
        try:
            vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                strip_accents="unicode",
            )
            vectors = vectorizer.fit_transform([text1, text2])
            score = float(tfidf_similarity(vectors[0], vectors[1])[0][0])
            score = max(0.0, min(1.0, score))

            return {
                "score": score,
                "method": "Character TF-IDF fallback",
                "explanation": (
                    "The semantic embedding model was unavailable. "
                    "This fallback mainly measures text-pattern similarity "
                    "and may give a low score to translations with the "
                    "same meaning but different words."
                ),
            }
        except Exception:
            pass

    return {
        "score": None,
        "method": "Comparison unavailable",
        "explanation": (
            "Install scikit-learn or sentence-transformers to enable "
            "text comparison."
        ),
    }


# ============================================================
# 13. SPLIT TEXT INTO COMPARISON SEGMENTS
# ============================================================

def expand_comparison_inputs(text):
    """
    Split separate lines into separate text samples.
    For a single line containing several known greetings, split out
    recognized greeting phrases for a more useful comparison table.
    """
    lines = [
        line.strip()
        for line in clean_text(text).splitlines()
        if line.strip()
    ]

    if len(lines) > 1:
        return lines

    if not lines:
        return []

    single_line = lines[0]
    greeting_matches = find_greetings_in_text(single_line)

    # Only expand a line if multiple different greeting languages appear.
    languages = list(dict.fromkeys(
        item["language"] for item in greeting_matches
    ))

    if len(languages) >= 2:
        phrases = []
        for item in greeting_matches:
            phrase = item["matched_text"]
            if phrase not in phrases:
                phrases.append(phrase)
        return phrases

    return [single_line]


def compare_all_sentences(text):
    """Create pairwise semantic comparison results for supplied lines."""
    samples = expand_comparison_inputs(text)

    if len(samples) < 2:
        return samples, pd.DataFrame()

    rows = []

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            result = compare_meaning(samples[i], samples[j])
            rows.append({
                "Text 1": samples[i],
                "Text 2": samples[j],
                "Similarity": (
                    round(result["score"], 4)
                    if result["score"] is not None else None
                ),
                "Method": result["method"],
            })

    return samples, pd.DataFrame(rows)


# ============================================================
# 14. STREAMLIT USER INTERFACE
# ============================================================

st.title("Language Lab", anchor=False)
st.markdown('<p class="ls-lede">Detect languages line by line, inspect scripts, count text statistics '
            'and compare the meaning of two sentences.</p>', unsafe_allow_html=True)

page = st.segmented_control(
    "Section",
    ["Language Detection", "Text Statistics", "Mixed-Script Analysis", "Text Comparison", "Model Information"],
    default="Language Detection",
    key="lab_section",
) or "Language Detection"

# ============================================================
# 16. LANGUAGE DETECTION PAGE
# ============================================================

if page == "Language Detection":
    st.header(" Language Detection")

    st.write(
        "Enter a sentence, a paragraph, a greeting list, or a sentence "
        "that combines multiple languages."
    )

    default_text = (
        "Let's go to the supermercado to buy some frutas for the party."
    )

    input_text = st.text_area(
        "Enter your text",
        value=default_text,
        height=150,
        key="language_detection_input",
        placeholder="Type or paste text here...",
    )

    if st.button("Detect Language", type="primary"):
        if not input_text.strip():
            st.warning("Please enter some text first.")
        else:
            result, segment_rows = detect_multiple_languages(input_text)

            st.subheader("Detection Result")
            st.markdown(f"**Detected language(s):** {result['label']}")
            st.markdown(f"**Detection method:** {result['method']}")

            if result["confidence"] is not None:
                st.markdown(
                    f"**General detector confidence:** "
                    f"{result['confidence']:.3f}"
                )

            st.write(result["details"])

            if result["evidence"]:
                st.subheader("Language clues found")
                evidence_df = pd.DataFrame(result["evidence"])
                st.dataframe(
                    evidence_df,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info(
                    "No specific English, Spanish, or Hindi word clues "
                    "were found. The general detector was used where available."
                )

            if segment_rows:
                st.subheader("Line-by-line detection")
                st.dataframe(
                    pd.DataFrame(segment_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            st.subheader("How to interpret this result")
            st.write(
                """
                - A **Mixed** label means clues for multiple languages were found.
                - The matched words show which clues triggered the result.
                - Short words can occur in more than one language.
                - A language detector can miss code-switching, especially when
                  the sentence contains only a few words from each language.
                """
            )


# ============================================================
# 17. TEXT STATISTICS PAGE
# ============================================================

elif page == "Text Statistics":
    st.header(" Text Statistics")

    statistics_text = st.text_area(
        "Enter text to analyze",
        height=200,
        placeholder="Paste a paragraph here...",
        key="statistics_input",
    )

    if st.button("Analyze Text", type="primary"):
        if not statistics_text.strip():
            st.warning("Please enter some text first.")
        else:
            stats = get_text_statistics(statistics_text)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Words", stats["Words"])
            col2.metric("Characters", stats["Characters"])
            col3.metric("Sentences", stats["Sentences"])
            col4.metric("Unique words", stats["Unique words"])

            st.subheader("Full Statistics")
            stats_df = pd.DataFrame(
                [{"Statistic": key, "Value": value}
                 for key, value in stats.items()]
            )
            st.dataframe(
                stats_df,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Most Frequent Words")
            frequency_df = get_word_frequency(statistics_text)

            if not frequency_df.empty:
                st.bar_chart(
                    frequency_df.set_index("Word")["Frequency"]
                )
                st.dataframe(
                    frequency_df,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No words were found in the supplied text.")


# ============================================================
# 18. MIXED-SCRIPT ANALYSIS PAGE
# ============================================================

elif page == "Mixed-Script Analysis":
    st.header(" Mixed-Script Analysis")

    st.write(
        "This tool counts the writing systems used in the text. "
        "Script identification is different from language identification: "
        "multiple languages can use the same script."
    )

    script_text = st.text_area(
        "Enter text",
        height=180,
        placeholder=(
            "Example: Hello नमस्ते Привет مرحبا こんにちは 안녕하세요 你好"
        ),
        key="script_analysis_input",
    )

    if st.button("Analyze Scripts", type="primary"):
        if not script_text.strip():
            st.warning("Please enter some text first.")
        else:
            rows = detect_script_details(script_text)

            if rows:
                script_df = pd.DataFrame(rows)

                st.subheader("Script Distribution")
                st.dataframe(
                    script_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.bar_chart(
                    script_df.set_index("Script")["Character count"]
                )

                st.download_button(
                    "Download Script Analysis CSV",
                    data=script_df.to_csv(index=False).encode("utf-8"),
                    file_name="linguascope_script_analysis.csv",
                    mime="text/csv",
                )
            else:
                st.info("No alphabetic characters were found.")


# ============================================================
# 19. TEXT COMPARISON PAGE
# ============================================================

elif page == "Text Comparison":
    st.header(" Text Comparison")

    st.write(
        """
        Compare the meaning of two text samples. For cross-language
        comparisons, the multilingual sentence-embedding model is preferred.
        If that model cannot be loaded, the app uses a weaker character
        TF-IDF fallback when available.
        """
    )

    comparison_mode = st.radio(
        "Comparison mode",
        [
            "Compare two texts",
            "Compare multiple lines pairwise",
        ],
        horizontal=True,
    )

    if comparison_mode == "Compare two texts":
        col1, col2 = st.columns(2)

        with col1:
            text1 = st.text_area(
                "Text 1",
                height=150,
                placeholder="Example: The sky is very blue today.",
                key="comparison_text_1",
            )

        with col2:
            text2 = st.text_area(
                "Text 2",
                height=150,
                placeholder="Example: El cielo está muy azul hoy.",
                key="comparison_text_2",
            )

        if st.button("Compare Meaning", type="primary"):
            if not text1.strip() or not text2.strip():
                st.warning("Please enter both texts.")
            else:
                result = compare_meaning(text1, text2)

                st.subheader("Comparison Result")

                if result["score"] is not None:
                    score_percent = result["score"] * 100
                    st.metric(
                        "Similarity score",
                        f"{score_percent:.2f}%",
                    )
                    st.progress(
                        max(0.0, min(1.0, result["score"]))
                    )
                else:
                    st.warning("A similarity score could not be calculated.")

                st.markdown(f"**Method:** {result['method']}")
                st.write(result["explanation"])

                st.caption(
                    "A high similarity score does not prove that two "
                    "sentences have exactly the same meaning. Review the "
                    "sentences in context."
                )

    else:
        multi_text = st.text_area(
            "Enter one text sample per line",
            height=220,
            placeholder=(
                "The sky is very blue today.\n"
                "El cielo está muy azul hoy.\n"
                "Le ciel est très bleu aujourd'hui."
            ),
            key="multi_comparison_input",
        )

        if st.button("Compare All Pairs", type="primary"):
            if not multi_text.strip():
                st.warning("Please enter at least two text samples.")
            else:
                with st.spinner(
                    "Loading the multilingual comparison model for the first time..."
                ):
                    samples, pairwise_df = compare_all_sentences(multi_text)

                if len(samples) < 2:
                    st.warning(
                        "Please provide at least two lines or multiple "
                        "recognized greetings in one line."
                    )
                elif pairwise_df.empty:
                    st.warning("No pairwise comparisons could be generated.")
                else:
                    st.subheader("Text Samples")
                    for index, sample in enumerate(samples, start=1):
                        st.write(f"**Text {index}:** {sample}")

                    st.subheader("Pairwise Similarity Results")
                    st.dataframe(
                        pairwise_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.download_button(
                        "Download Comparison Results CSV",
                        data=pairwise_df.to_csv(index=False).encode("utf-8"),
                        file_name="linguascope_text_comparisons.csv",
                        mime="text/csv",
                    )


# ============================================================
# 20. MODEL INFORMATION PAGE
# ============================================================

elif page == "Model Information":
    st.header("How detection works", anchor=False)
    st.markdown(
        """
**Language identification.** A linear SVM trained on 125,391 sentences in 106 language labels
(hashed character 1-5-grams + word unigrams, TF-IDF, temperature-calibrated softmax). Accuracy on
12,545 held-out sentences: 97.6%. Every answer has a `reliable` flag; below the validated confidence
threshold the app shows "not sure" and its top guesses.

**Code-switching.** Each word is scored by the same model restricted to the sentence's likely
languages, then smoothed with a Viterbi pass that penalises switching. Romanised Hindi is tagged by a
dedicated Hinglish tagger trained on real Hinglish-TOP queries. Supervised taggers handle
Turkish-German and Frisian-Dutch.

**Fallbacks.** Known greetings and word clues are checked first for very short text; `langdetect` is
used only if the trained model cannot be loaded.

**Text comparison.** `paraphrase-multilingual-MiniLM-L12-v2` sentence embeddings when installed,
otherwise character TF-IDF (surface similarity only).
"""
    )
    st.warning(
        "Short texts (10 characters or fewer) are right about 93% of the time. Romanised Hindi has no single "
        "spelling, and test sentences come from the same collections as the training data.",
        icon=":material/info:",
    )
