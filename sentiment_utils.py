"""
LinguaScope sentiment analysis (compatibility module).

``analyze_sentiment`` now runs the compositional engine in
``linguascope_core.sentiment``: negation (incl. Hinglish "accha nahi tha"),
intensifiers, contrast clauses ("good at first, terrible now"), sarcasm cues,
emoji, slang and code-mixed text, with a Positive / Neutral / Negative / Mixed
label, a confidence and the phrases that drove the decision.

``build_sentiment_model`` (the original 70-sentence TF-IDF + Logistic
Regression baseline) is kept for comparison and backward compatibility; it is
no longer used to make predictions.
"""

import re
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ============================================================
# TRAINING DATA
# ============================================================

POSITIVE_EXAMPLES = [
    "I love this",
    "I really like this",
    "This is amazing",
    "This is wonderful",
    "This is excellent",
    "This is fantastic",
    "I am happy",
    "I feel great",
    "I enjoyed this",
    "This is very good",
    "What a beautiful experience",
    "I am satisfied",
    "I really enjoyed the project",
    "The result is excellent",
    "This works perfectly",
    "I like this application",
    "This is helpful",
    "I am pleased",
    "Great job",
    "Well done",
    "This is impressive",
    "I am excited",
    "I appreciate this",
    "This made me happy",
    "I love learning this",
    "The experience was good",
    "Everything is working well",
    "I am very satisfied",
    "This is useful",
    "I feel positive",
    "I am grateful",
    "The project is great",
    "The solution is perfect",
    "This is enjoyable",
    "I like the result",
]


NEGATIVE_EXAMPLES = [
    "I hate this",
    "I really dislike this",
    "This is terrible",
    "This is awful",
    "This is bad",
    "This is horrible",
    "I am unhappy",
    "I feel terrible",
    "I did not enjoy this",
    "This is disappointing",
    "I am dissatisfied",
    "This does not work",
    "This is useless",
    "I am frustrated",
    "I am angry",
    "This is annoying",
    "I regret this",
    "The result is poor",
    "This experience was bad",
    "I don't like this",
    "I does not like this",
    "I dislike this",
    "This is boring",
    "This is confusing",
    "I am disappointed",
    "Nothing works",
    "This failed",
    "The project is bad",
    "The solution is terrible",
    "I feel negative",
    "This is not helpful",
    "I don't want this",
    "I am not satisfied",
    "The result is disappointing",
    "This experience is awful",
]


@lru_cache(maxsize=1)
def build_sentiment_model():

    texts = (
        POSITIVE_EXAMPLES +
        NEGATIVE_EXAMPLES
    )

    labels = (
        ["positive"] * len(POSITIVE_EXAMPLES) +
        ["negative"] * len(NEGATIVE_EXAMPLES)
    )

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(texts, labels)

    return model


# ============================================================
# PUBLIC API (backed by the service layer)
# ============================================================

def analyze_sentiment(text, model=None):
    """
    Return a dict with at least {"sentiment", "confidence", "method"} plus
    "label", "score", "signals", "notes" and "language".

    ``model`` is accepted for backward compatibility and ignored.
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        raise ValueError("Please enter some text.")
    from linguascope_core.sentiment import get_sentiment_service

    return get_sentiment_service().analyze(text).legacy()


def detect_explicit_sentiment(text):
    """Return "Positive" / "Negative" when the text is clearly one of them, else None."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")
    if not text.strip():
        return None
    from linguascope_core.sentiment import RuleSentimentEngine

    res = RuleSentimentEngine().analyze(text)
    if res.label in ("Positive", "Negative") and res.confidence >= 0.6:
        return res.label
    return None
