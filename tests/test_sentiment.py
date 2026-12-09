
import pytest

from sentiment_utils import (
    analyze_sentiment,
    build_sentiment_model,
    detect_explicit_sentiment,
)


@pytest.fixture(scope="module")
def model():
    return build_sentiment_model()


@pytest.mark.parametrize(
    "text",
    [
        "I does not like this",
        "I don't like this product",
        "I hate this product",
        "I am not happy with this",
        "I do not recommend it",
    ],
)
def test_negative_sentences(text, model):
    result = analyze_sentiment(text, model=model)
    assert result["sentiment"] == "Negative"


@pytest.mark.parametrize(
    "text",
    [
        "I really like this",
        "I love this product",
        "This is wonderful",
        "The food was delicious",
    ],
)
def test_positive_sentences(text, model):
    result = analyze_sentiment(text, model=model)
    assert result["sentiment"] == "Positive"


def test_confidence_is_between_zero_and_one(model):
    result = analyze_sentiment("I love this product", model=model)

    assert 0.0 <= result["confidence"] <= 1.0


def test_empty_text_raises_error():
    with pytest.raises(ValueError):
        analyze_sentiment("   ")


def test_non_string_input_raises_error():
    with pytest.raises(TypeError):
        analyze_sentiment(123)


def test_explicit_negation():
    assert detect_explicit_sentiment("I don't like this") == "Negative"