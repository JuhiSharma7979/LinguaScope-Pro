"""Sentiment on random, negated, contrastive, sarcastic and code-mixed text."""

import csv

import pytest

from linguascope_core.config import get_settings
from linguascope_core.sentiment import RuleSentimentEngine, SentimentService, get_sentiment_service

ENGINE = RuleSentimentEngine()

CASES = [
    ('The movie was good at first, but terrible now.', 'Negative'),
    ('good at first, terrible now', 'Negative'),
    ('Not bad at all!', 'Positive'),
    ("I'm not unhappy with it", 'Positive'),
    ('Yeah great, another Monday meeting. Just what I needed.', 'Negative'),
    ('The package arrived on Tuesday.', 'Neutral'),
    ('khana bahut accha tha yaar', 'Positive'),
    ('bekar service, never again', 'Negative'),
    ('This phone is lit fr', 'Positive'),
    ('meh', ('Neutral', 'Negative')),
    ('I absolutely love the camera but the battery is awful', 'Mixed'),
    ("It's okay I guess", 'Neutral'),
    ('The weather is', 'Neutral'),
    ('worst experience ever', 'Negative'),
    ('not good', 'Negative'),
    ("I can't recommend it enough", 'Positive'),
    ('service accha nahi tha', 'Negative'),
    ('movie ekdum bakwas thi, paisa barbaad', 'Negative'),
    ('paisa vasool movie, maza aa gaya 🔥', 'Positive'),
    ('खाना बहुत अच्छा था', 'Positive'),
    ('खाना अच्छा नहीं था', 'Negative'),
    ('I love how the app crashes every single time I open it', 'Negative'),
    ('Wow, the app crashed again. Great job guys.', 'Negative'),
    ('I used to love this app', 'Negative'),
    ('Although the delivery was late, the food was excellent', 'Positive'),
    ('The food was okay but the service was terrible', 'Negative'),
    ('Is this phone any good?', 'Neutral'),
    ('If it were cheaper it would be perfect', ('Neutral', 'Positive')),
    ("I don't hate it", ('Neutral', 'Positive')),
    ('Absolutely LOVED it!!!', 'Positive'),
    ('sooo goood 😍', 'Positive'),
    ('Battery life is great, screen is gorgeous, but the speakers are terrible and it overheats', 'Mixed'),
    ('The meeting is at 5 pm in room 204.', 'Neutral'),
    ('Thanks a lot for your help, really appreciate it!', 'Positive'),
    ('ugh, stuck in traffic for 2 hours 😡', 'Negative'),
    ('Me encanta este restaurante', 'Positive'),
    ("C'est nul, je suis déçu", 'Negative'),
    ('Kal ka exam bahut tough tha, mood off hai', 'Negative'),
    ('Delivery was fast and the product works perfectly. Highly recommend!', 'Positive'),
    ('It stopped working after a week. Waste of money.', 'Negative'),
    ('Oh great, I passed the exam!', 'Positive'),
    ('no problem at all, happy to help', 'Positive'),
    ('Nothing works and customer care is useless', 'Negative'),
    ("It's fine.", ('Neutral', 'Positive')),
    ('lol this is so cringe', 'Negative'),
    ('hotel was clean and staff friendly, but wifi was slow', ('Positive', 'Mixed')),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_label(text, expected):
    allowed = expected if isinstance(expected, tuple) else (expected,)
    res = ENGINE.analyze(text)
    assert res.label in allowed, (res.label, res.signals, res.notes)


def test_output_contract():
    res = get_sentiment_service().analyze("I absolutely love the camera but the battery is awful")
    assert res.label in ("Positive", "Neutral", "Negative", "Mixed")
    assert 0.0 <= res.confidence <= 1.0 and -1.0 <= res.score <= 1.0
    assert res.signals and all(s.phrase for s in res.signals)
    assert any("but" in n for n in res.notes)


def test_negation_is_explained():
    res = ENGINE.analyze("service accha nahi tha")
    assert any("negated by 'nahi'" in s.effect for s in res.signals)


def test_contrast_and_sarcasm_notes():
    assert any("temporal" in n for n in ENGINE.analyze("good at first, terrible now").notes)
    assert any("sarcasm" in n.lower() for n in ENGINE.analyze("Yeah great, another Monday meeting.").notes)


def test_neutral_text_has_no_strong_confidence():
    res = ENGINE.analyze("The package arrived on Tuesday.")
    assert res.label == "Neutral" and res.confidence < 0.75


def test_strong_polar_text_is_confident():
    assert ENGINE.analyze("Absolutely terrible customer service, never again!!!").confidence >= 0.9


def test_repeated_calls_are_independent():
    texts = ["I love it", "I hate it", "It is a chair", "I love it"]
    labels = [ENGINE.analyze(t).label for t in texts]
    assert labels == ["Positive", "Negative", "Neutral", "Positive"]


def _accuracy(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return sum(ENGINE.analyze(r["text"]).label == r["label"] for r in rows) / len(rows)


def test_dev_set_accuracy():
    assert _accuracy("data/sentiment_dev.csv") >= 0.9


def test_heldout_accuracy_does_not_regress():
    # 50 unseen everyday sentences, scored once before any tuning: 70%.
    assert _accuracy("data/sentiment_heldout.csv") >= 0.68


def test_llm_backend_overrides_label_and_keeps_explanations(fake_llm):
    llm = fake_llm(replies=['{"label": "Negative", "confidence": 0.91, "phrases": ["got soaked"], '
                            '"reason": "The parcel was damaged by rain."}'])
    svc = SentimentService(get_settings().with_overrides(sentiment_backend="llm"), llm_client=llm)
    res = svc.analyze("The parcel was left in the rain and everything got soaked.")
    assert res.label == "Negative" and res.confidence == 0.91
    assert "LLM" in res.method and any(s.phrase == "got soaked" for s in res.signals)


def test_llm_backend_failure_falls_back_with_a_visible_note(fake_llm):
    svc = SentimentService(get_settings().with_overrides(sentiment_backend="llm"),
                           llm_client=fake_llm(fail="quota exceeded"))
    res = svc.analyze("I love this phone")
    assert res.label == "Positive" and any("quota exceeded" in n for n in res.notes)


def test_input_validation():
    with pytest.raises(ValueError):
        get_sentiment_service().analyze("   ")
    with pytest.raises(TypeError):
        get_sentiment_service().analyze(42)
