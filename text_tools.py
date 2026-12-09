
import re
from collections import Counter


STOP_WORDS = set("""
a an the and or but if then else for of to in on at by with from
as is am are was were be been being do does did have has had
i me my we our you your he she it they them this that these those
what which who whom when where why how not no so very can could
will would should may might must also just than too more most
some any all each every much many such into about over after before
up down out off again further once here there
""".split())


def split_sentences(text):
    """Split text into sentences using common sentence-ending marks."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = text.strip()
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def tokenize_words(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-zA-Z0-9']+\b", text.lower())


def clean_text(text):
    """
    Clean copied text by joining line breaks and removing
    repeated spaces while preserving paragraph breaks.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Repair words split by a hyphen at a line break.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    # Normalize Windows and Unix line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Reduce excessive spaces on each line.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Preserve paragraph breaks but remove excessive blank lines.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def extract_keywords(text, top_n=10):
    """
    Extract frequent meaningful words from text.

    This is a simple frequency-based baseline, not a semantic
    keyword model.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    words = tokenize_words(text)
    useful_words = [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
        and not word.isdigit()
    ]

    counts = Counter(useful_words)
    return counts.most_common(top_n)


def summarize_text(text, sentence_count=3):
    """
    Create an extractive summary by selecting the most relevant
    sentences according to word frequency, then restoring their
    original order.

    The function selects existing sentences; it does not generate
    new sentences.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if (
        not isinstance(sentence_count, int)
        or isinstance(sentence_count, bool)
        or sentence_count < 1
    ):
        raise ValueError("sentence_count must be a positive integer.")

    sentences = split_sentences(text)

    if not sentences:
        return ""

    if len(sentences) <= sentence_count:
        return " ".join(sentences)

    all_words = [
        word
        for sentence in sentences
        for word in tokenize_words(sentence)
        if word not in STOP_WORDS and len(word) > 1
    ]

    if not all_words:
        return " ".join(sentences[:sentence_count])

    frequencies = Counter(all_words)
    maximum_frequency = max(frequencies.values())

    # Normalize word frequencies.
    normalized_frequencies = {
        word: count / maximum_frequency
        for word, count in frequencies.items()
    }

    sentence_scores = []

    for index, sentence in enumerate(sentences):
        words = [
            word for word in tokenize_words(sentence)
            if word not in STOP_WORDS and len(word) > 1
        ]

        if not words:
            score = 0.0
        else:
            score = sum(
                normalized_frequencies.get(word, 0.0)
                for word in words
            ) / len(words)

        sentence_scores.append((index, score))

    # Select the highest-scoring sentences.
    selected = sorted(
        sentence_scores,
        key=lambda item: item[1],
        reverse=True,
    )[:sentence_count]

    # Restore the original order of the selected sentences.
    selected_indices = sorted(index for index, _ in selected)

    return " ".join(sentences[index] for index in selected_indices)


def get_text_metrics(text):
    """Return basic text statistics."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    words = tokenize_words(text)
    sentences = split_sentences(text)
    paragraphs = [
        paragraph for paragraph in re.split(r"\n\s*\n", text.strip())
        if paragraph.strip()
    ]

    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "paragraphs": len(paragraphs),
    }