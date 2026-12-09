
from utils import (
    clean,
    detect_script,
    split_by_script,
    get_character_statistics,
    unicode_character_info,
)


def test_clean():
    assert clean("  Hello   WORLD ") == "hello world"


def test_detect_latin():
    assert detect_script("hello") == "Latin"


def test_detect_devanagari():
    assert detect_script("नमस्ते") == "Devanagari"


def test_detect_unknown():
    assert detect_script("12345") == "Unknown"


def test_split_by_script():
    result = split_by_script("hello नमस्ते")
    assert result == ["hello", "नमस्ते"]


def test_character_statistics():
    result = get_character_statistics("Hello world.")
    assert result["Words"] == 2
    assert result["Characters"] == 12
    assert result["Sentences"] == 1


def test_unicode_character_info():
    result = unicode_character_info("A")
    assert result["code_point"] == "U+0041"
    assert result["name"] == "LATIN CAPITAL LETTER A"