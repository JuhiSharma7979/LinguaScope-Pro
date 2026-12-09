
import re
import unicodedata


def clean(text):
    """Normalize text for basic text analysis."""
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def detect_script(text):
    """Identify the dominant supported writing system."""
    ranges = {
        "Latin": (0x0041, 0x024F),
        "Greek": (0x0370, 0x03FF),
        "Cyrillic": (0x0400, 0x052F),
        "Arabic": (0x0600, 0x06FF),
        "Devanagari": (0x0900, 0x097F),
        "Bengali": (0x0980, 0x09FF),
        "Tamil": (0x0B80, 0x0BFF),
        "Telugu": (0x0C00, 0x0C7F),
        "Thai": (0x0E00, 0x0E7F),
        "Hiragana": (0x3040, 0x309F),
        "Katakana": (0x30A0, 0x30FF),
        "Han": (0x4E00, 0x9FFF),
        "Hangul": (0xAC00, 0xD7AF),
    }

    counts = {}

    for char in str(text):
        if not char.isalpha():
            continue

        code = ord(char)

        for name, (start, end) in ranges.items():
            if start <= code <= end:
                counts[name] = counts.get(name, 0) + 1
                break

    if not counts:
        return "Unknown"

    return max(counts, key=counts.get)


def split_by_script(text):
    """Group consecutive words by detected writing system."""
    words = str(text).split()

    if not words:
        return []

    groups = []
    current_group = [words[0]]
    current_script = detect_script(words[0])

    for word in words[1:]:
        script = detect_script(word)

        if script == current_script:
            current_group.append(word)
        else:
            groups.append(" ".join(current_group))
            current_group = [word]
            current_script = script

    groups.append(" ".join(current_group))
    return groups


def get_character_statistics(text):
    """Return basic character and word statistics."""
    text = str(text)

    return {
        "Characters": len(text),
        "Characters without spaces": len(
            re.sub(r"\s", "", text)
        ),
        "Words": len(text.split()),
        "Sentences": len(
            [s for s in re.split(r"[.!?]+", text) if s.strip()]
        ),
        "Unique characters": len(set(text)),
    }


def unicode_character_info(char):
    """Return Unicode details for a character."""
    return {
        "character": char,
        "code_point": f"U+{ord(char):04X}",
        "name": unicodedata.name(char, "UNKNOWN"),
    }