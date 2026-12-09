"""Sentence translation: routing, auto-detection, Hinglish, formatting, fallbacks, status."""

import json
import sys
import types

import pandas as pd
import pytest

from linguascope_core import langcodes
from linguascope_core.config import get_settings
from linguascope_core.errors import InputError
from linguascope_core.translation import Document, GoogleProvider, HFProvider, LLMProvider, TranslationService


def service(*engines):
    return TranslationService(providers={e.provider.name: e.provider for e in engines})


# ---------------------------------------------------------------- real offline memory, many languages
@pytest.mark.parametrize("label", ["fra", "spa", "deu", "hin", "jpn", "rus", "tam"])
def test_known_sentences_translate_exactly_from_memory(label):
    par = pd.read_csv("data/parallel_corpus.csv")
    row = par[(par.label == label) & (par.split == "train")].iloc[3]
    res = TranslationService(providers={}).translate(row.src, source=label, target="eng")
    assert res.status == "ok" and res.provider == "memory"
    assert res.text == row.eng and res.confidence >= 0.99


def test_english_to_other_language_from_memory():
    par = pd.read_csv("data/parallel_corpus.csv")
    row = par[(par.label == "deu") & (par.split == "train")].iloc[5]
    res = TranslationService(providers={}).translate(row.eng, source="eng", target="German")
    assert res.text == row.src


# ---------------------------------------------------------------- engines and routing
def test_unseen_sentence_goes_to_engine_with_auto_detected_source(fake_engine):
    eng = fake_engine("hf")
    res = service(eng).translate("Je voudrais réserver une table pour deux personnes ce soir.", target="English")
    assert res.status == "ok" and res.provider == "hf"
    assert res.detected.code == "fra" and res.source == "fra"
    assert eng.calls[0]["src"] == "fra" and eng.calls[0]["tgt"] == "eng"
    assert res.text.startswith("<eng>")


@pytest.mark.parametrize("target,label", [("Hindi", "hin"), ("fr", "fra"), ("Japanese", "jpn"),
                                          ("tam", "tam"), ("Gujarati", "guj"), ("es", "spa")])
def test_targets_resolve_by_name_code_or_label(fake_engine, target, label):
    eng = fake_engine("hf")
    res = service(eng).translate("I am going to the market tomorrow with my sister.", source="eng", target=target)
    assert res.target == label and eng.calls[0]["tgt"] == label


def test_layout_is_preserved_line_by_line(fake_engine):
    text = "Hello team,\n\n- Submit the report by Friday.\n- Call me if needed!\n\n  1. Bring your ID card.\nhttps://example.com/x\n42"
    res = service(fake_engine("hf")).translate(text, source="eng", target="fra")
    lines = res.text.split("\n")
    assert len(lines) == len(text.split("\n"))
    assert lines[1] == "" and lines[4] == ""
    assert lines[2].startswith("- <fra>") and lines[5].startswith("  1. <fra>")
    assert lines[6] == "https://example.com/x" and lines[7] == "42"


def test_multi_sentence_lines_are_split_and_rejoined(fake_engine):
    eng = fake_engine("hf")
    res = service(eng).translate("It is late. We should go home now!", source="eng", target="deu")
    assert eng.calls[0]["texts"] == ["It is late.", "We should go home now!"]
    assert res.text == "<deu>It is late. <deu>We should go home now!"


def test_cjk_targets_join_sentences_without_spaces(fake_engine):
    res = service(fake_engine("hf")).translate("It is late. We should go.", source="eng", target="jpn")
    assert res.text == "<jpn>It is late.<jpn>We should go."


def test_failing_engine_falls_through_to_next_and_is_reported(fake_engine):
    broken, good = fake_engine("llm", fail="HTTP 401 bad key"), fake_engine("hf")
    res = service(broken, good).translate("The weather is lovely today.", source="eng", target="spa",
                                          providers=["llm", "hf"])
    assert res.status == "ok" and res.provider == "hf"
    failed = [a for a in res.attempts if a.status == "failed"]
    assert failed and "401" in failed[0].detail


def test_all_engines_failing_returns_failed_with_reasons(fake_engine):
    res = service(fake_engine("hf", fail="model download blocked")).translate(
        "A completely new sentence about quantum gardening.", source="eng", target="fra", providers=["hf"])
    assert res.status == "failed" and res.text is None
    assert "model download blocked" in res.message


def test_unsupported_pair_is_reported_clearly(fake_engine):
    res = service(fake_engine("hf", unsupported=("lat",))).translate(
        "Where is the library?", source="eng", target="Latin", providers=["hf"])
    assert res.status == "unsupported" and res.text is None
    assert "not supported" in res.message


def test_no_engine_installed_gives_setup_hint():
    res = TranslationService(providers={}).translate("Quantum gardening needs patience and sunlight.",
                                                     source="eng", target="fra")
    assert res.status in ("failed", "partial")
    assert "deep-translator" in res.message or "closest known sentence" in res.message


def test_same_language_is_identity():
    res = TranslationService(providers={}).translate("Where is the nearest bus stop?", target="English")
    assert res.status == "identity" and res.text == "Where is the nearest bus stop?"


def test_word_gloss_is_labelled_partial():
    res = TranslationService(providers={}).translate("Le chat mange une pomme rouge dans le jardin vert",
                                                     source="fra", target="eng", providers=["gloss"])
    assert res.status == "partial" and "gloss" in res.method.lower()


def test_successful_results_are_cached_but_failures_are_not(fake_engine):
    eng = fake_engine("hf")
    svc = service(eng)
    svc.translate("Cache me if you can, please.", source="eng", target="ita")
    svc.translate("Cache me if you can, please.", source="eng", target="ita")
    assert len(eng.calls) == 1
    bad = fake_engine("hf", fail="boom")
    svc2 = service(bad)
    for _ in range(2):
        svc2.translate("Never cached sentence here.", source="eng", target="ita", providers=["hf"])
    assert len(bad.calls) == 2


def test_memory_threshold_is_per_call_not_global(fake_engine):
    svc = service(fake_engine("hf"))
    svc.translate("Hello there friend.", source="eng", target="fra", memory_threshold=0.5)
    assert svc.settings.memory_min_similarity == get_settings().memory_min_similarity


def test_input_validation():
    with pytest.raises(InputError):
        TranslationService(providers={}).translate("   ", target="fra")
    with pytest.raises(InputError):
        TranslationService(providers={}).translate("Hello", target="Klingonese")


# ---------------------------------------------------------------- Hinglish / code-mixed
def test_hinglish_is_detected_and_converted_to_devanagari_for_nmt(fake_engine):
    eng = fake_engine("hf")
    res = service(eng).translate("Kal meeting 5 baje hai, please time pe aana", target="English")
    assert res.source == "hinglish" and res.is_code_mixed
    sent = eng.calls[0]
    assert sent["src"] == "hin"
    joined = " ".join(sent["texts"])
    assert "कल" in joined and "बजे" in joined and "है" in joined
    assert "meeting" in joined and "please" in joined           # English words left as they are
    assert "Hinglish" in res.message


def test_hinglish_goes_to_llm_unchanged_with_a_hint(fake_engine):
    llm = fake_engine("llm", granularity="line")
    res = service(llm).translate("Bhai mujhe kal tak notes bhej do", target="English", providers=["llm"])
    assert res.status == "ok"
    assert llm.calls[0]["src"] == "hinglish"
    assert llm.calls[0]["texts"] == ["Bhai mujhe kal tak notes bhej do"]
    assert "Hinglish" in llm.calls[0]["hint"]


def test_hinglish_to_hindi_without_llm_is_transliteration_partial(fake_engine):
    res = service(fake_engine("hf")).translate("Bhai mujhe kal tak notes bhej do", target="Hindi")
    assert res.status in ("partial", "ok")
    assert "मुझे" in res.text and "notes" in res.text


# ---------------------------------------------------------------- real provider classes with faked backends
def test_llm_provider_parses_json_array(fake_llm):
    llm = fake_llm(replies=['```json\n["Bonjour à tous", "Merci !"]\n```'])
    prov = LLMProvider(get_settings(), client=llm)
    out = prov.translate_batch(["Hello everyone", "Thanks!"], "eng", "fra")
    assert out == ["Bonjour à tous", "Merci !"]
    payload = json.loads(llm.calls[0]["user"])
    assert payload["target_language"] == "French" and payload["segments"] == ["Hello everyone", "Thanks!"]


def test_llm_provider_rejects_wrong_segment_count(fake_llm):
    from linguascope_core.errors import ProviderError

    prov = LLMProvider(get_settings(), client=fake_llm(replies=['["only one"]']))
    with pytest.raises(ProviderError):
        prov.translate_batch(["a b", "c d"], "eng", "fra")


def test_hf_provider_uses_nllb_codes(monkeypatch):
    prov = HFProvider(get_settings())
    seen = {}

    class Tok:
        src_lang = None

        def convert_tokens_to_ids(self, code):
            seen["tgt"] = code
            return 7

    tok = Tok()
    monkeypatch.setattr(prov, "status", lambda: (True, "fake"))
    monkeypatch.setattr(prov, "_load_nllb", lambda: (tok, object()))
    monkeypatch.setattr(HFProvider, "_generate", staticmethod(
        lambda t, m, texts, **gen: seen.update(src=t.src_lang, bos=gen["forced_bos_token_id"]) or ["ok"] * len(texts)))
    assert prov.translate_batch(["नमस्ते"], "hin", "fra") == ["ok"]
    assert seen == {"src": "hin_Deva", "tgt": "fra_Latn", "bos": 7}


def test_google_provider_uses_iso_codes(monkeypatch):
    import importlib.machinery

    calls = {}

    class GT:
        def __init__(self, source, target):
            calls.update(source=source, target=target)

        def translate(self, text):
            return "hola " + text

    mod = types.ModuleType("deep_translator")
    mod.__spec__ = importlib.machinery.ModuleSpec("deep_translator", None)
    mod.GoogleTranslator = GT
    monkeypatch.setitem(sys.modules, "deep_translator", mod)
    prov = GoogleProvider(get_settings().with_overrides(offline=False))
    assert prov.status()[0]
    assert prov.translate_batch(["hello"], "eng", "spa") == ["hola hello"]
    assert calls == {"source": "en", "target": "es"}
    assert GoogleProvider(get_settings().with_overrides(offline=True)).status()[0] is False


def test_document_roundtrip_without_translation():
    text = "  - point one.\n\n2) Second point! Third?\nplain"
    doc = Document(text)
    out, missing = doc.assemble({}, "fra")
    assert out == text and missing == doc.unit_count


def test_langcodes_resolution():
    assert langcodes.resolve("Detect automatically") == "auto"
    assert langcodes.resolve("hi") == "hin" and langcodes.resolve("zh-CN") == "zho"
    assert langcodes.resolve("Hinglish (Hindi + English)") == "hinglish"
    assert langcodes.resolve("nonsense-language") is None
