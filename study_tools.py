
import re
from collections import Counter


STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or",
    "but", "to", "of", "in", "on", "for", "with", "by", "as",
    "at", "from", "it", "this", "that", "these", "those", "be",
    "been", "being", "has", "have", "had", "do", "does", "did",
    "not", "we", "they", "he", "she", "you", "i", "their", "our",
    "can", "will", "which", "what", "when", "where", "who", "how",
    "into", "than", "then", "also", "such", "its", "if", "because"
}


def split_sentences(text):
    """Split text into simple sentences."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]


def extract_vocabulary(text, limit=15):
    """Extract frequently used meaningful words from text."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())

    useful_words = [
        word for word in words
        if len(word) > 3 and word not in STOP_WORDS
    ]

    return Counter(useful_words).most_common(limit)


def make_flashcards(text):
    """
    Create flashcards from lines formatted as:
    Term: Definition

    If no such lines exist, use the sentences as simple revision cards.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    cards = []

    for line in text.splitlines():
        if ":" in line:
            term, definition = line.split(":", 1)
            term = term.strip(" -•\t")
            definition = definition.strip()

            if term and definition:
                cards.append({
                    "question": f"What is {term}?",
                    "answer": definition
                })

    if cards:
        return cards

    sentences = split_sentences(text)

    for sentence in sentences:
        words = re.findall(r"\b[A-Za-z]{4,}\b", sentence)
        if words:
            cards.append({
                "question": "Explain this key idea in your own words.",
                "answer": sentence
            })

    return cards


def make_quiz(text, question_limit=5):
    """
    Create fill-in-the-blank questions from notes.
    Correct answers are meaningful words already present in the notes.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if (
        not isinstance(question_limit, int)
        or isinstance(question_limit, bool)
        or question_limit < 1
    ):
        raise ValueError("Question limit must be a positive integer.")

    vocabulary = extract_vocabulary(text, limit=100)
    important_words = {word for word, _ in vocabulary}
    questions = []

    for sentence in split_sentences(text):
        words = re.findall(r"\b[A-Za-z][A-Za-z'-]*\b", sentence)

        candidates = [
            word for word in words
            if word.lower() in important_words
        ]

        if not candidates:
            continue

        answer = max(candidates, key=len)
        blank_sentence = re.sub(
            rf"\b{re.escape(answer)}\b",
            "________",
            sentence,
            count=1,
            flags=re.IGNORECASE
        )

        questions.append({
            "question": f"Fill in the blank: {blank_sentence}",
            "answer": answer
        })

        if len(questions) >= question_limit:
            break

    return questions