import pytest

from message_intel import (
    analyze_message,
    classify_intent,
    detect_message_language,
    detect_urgency,
    extract_action_items,
    extract_entities,
    suggest_replies,
)

NOTICE = (
    "Hi all, please submit the DBMS assignment by 12 Oct 2026 at 5 pm. "
    "Fee of Rs. 1,500 is due tomorrow. Contact 9876543210 or exam@college.edu.in."
)


def test_extracts_dates_times_amounts_contacts():
    facts = extract_entities(NOTICE)
    assert "12 Oct 2026" in facts["dates"]
    assert "tomorrow" in facts["dates"]
    assert "5 pm" in facts["times"]
    assert "Rs. 1,500" in facts["amounts"]
    assert "9876543210" in facts["phones"]
    assert "exam@college.edu.in" in facts["emails"]


def test_email_is_not_reported_as_link():
    assert extract_entities("write to a@b.com")["links"] == []


def test_extracts_otp_code():
    assert extract_entities("Your OTP is 482913")["codes"] == ["482913"]


def test_hinglish_detected():
    result = detect_message_language("Bhai kal ka meeting kab hai? Mujhe jaldi batao")
    assert result["language"].startswith("Hinglish")


def test_hindi_detected_by_script():
    assert detect_message_language("कृपया कल तक फीस जमा करें।")["language"] == "Hindi"


def test_english_detected():
    assert detect_message_language("Please send me the notes from yesterday's lecture.")["language"] == "English"


def test_empty_language():
    assert detect_message_language("   ")["language"] == "Unknown"


def test_urgency_levels():
    assert detect_urgency("URGENT! Pay immediately, final notice!")["level"] == "High"
    assert detect_urgency("Let's catch up sometime")["level"] == "Low"


def test_intent_classification():
    assert classify_intent("Please submit the assignment") == "Deadline or submission"
    assert classify_intent("Meeting at 5 pm tomorrow") == "Meeting or appointment"
    assert classify_intent("hello") == "General message"
    assert classify_intent("Are you free?") == "Question"


def test_action_items_have_due_hint():
    items = extract_action_items(NOTICE)
    assert items and items[0]["due"] != "Not specified"


def test_hindi_action_item():
    assert extract_action_items("कृपया कल तक फीस जमा करें।")


def test_replies_add_empathy_for_negative():
    replies = suggest_replies("General message", sentiment="Negative")
    assert replies[0]["label"] == "Empathetic"


def test_full_analysis_structure():
    result = analyze_message(NOTICE)
    for key in ("language", "facts", "urgency", "intent", "actions", "replies", "reading_seconds"):
        assert key in result
    assert result["replies"]


def test_analyze_validates_input():
    with pytest.raises(ValueError):
        analyze_message("  ")
    with pytest.raises(TypeError):
        analyze_message(5)
