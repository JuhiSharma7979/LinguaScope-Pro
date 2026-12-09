"""Writing assistant: every mode, fresh results on every run, real variations, visible errors."""

import os

import pytest
from streamlit.testing.v1 import AppTest

from linguascope_core.config import get_settings
from linguascope_core.errors import BackendUnavailable, InputError, ProviderError
from linguascope_core.schemas import WritingRequest
from linguascope_core.writing import WritingService, fingerprint, parse_instructions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = get_settings().with_overrides(writing_backend="local")


@pytest.fixture
def svc():
    return WritingService(LOCAL)


# ---------------------------------------------------------------- no stale / repeated outputs
def test_consecutive_runs_with_different_inputs_give_different_outputs(svc):
    inputs = ["hey send me the notes asap", "i cant attend the class tomorow, im sick",
              "can you review my resume before friday", "thx for the help yesterday"]
    outputs = [svc.generate(text=t, mode="rewrite", tone="polite").output for t in inputs]
    assert len(set(outputs)) == len(outputs)
    assert "notes" in outputs[0] and "tomorrow" in outputs[1] and "resume" in outputs[2]


def test_switching_mode_tone_length_changes_the_result(svc):
    text = "i cant come to the meeting tomorow, my laptop is broke. can you send me the notes"
    seen = set()
    for kw in ({"mode": "rewrite", "tone": "professional"}, {"mode": "rewrite", "tone": "friendly"},
               {"mode": "polish"}, {"mode": "expand", "length": "long"}, {"mode": "rewrite", "length": "short"}):
        seen.add(svc.generate(text=text, **kw).output)
    assert len(seen) == 5


def test_regenerate_gives_genuinely_distinct_variations(svc):
    text = "i cant come to the meeting tomorow, my laptop is broke. can you send me the notes"
    seen, seed = [], 0
    for _ in range(4):
        r = svc.generate(WritingRequest(text=text, mode="rewrite", tone="professional",
                                        variation_seed=seed, avoid=list(seen)))
        assert r.output not in seen
        seen.append(r.output)
        seed = r.variation_seed + 1
    assert len(set(seen)) == 4


def test_same_request_is_reproducible_but_recomputed(fake_llm):
    llm = fake_llm(replies=["one", "two"])
    s = WritingService(get_settings().with_overrides(writing_backend="llm"), llm_client=llm)
    a = s.generate(text="hello there", mode="rewrite")
    b = s.generate(text="hello there", mode="rewrite")
    assert len(llm.calls) == 2                      # no hidden cache: the backend ran twice
    assert a.fingerprint == b.fingerprint and a.request_id != b.request_id


def test_fingerprint_covers_every_input():
    base = WritingRequest(text="hi", mode="rewrite")
    fps = {fingerprint(base, 0), fingerprint(base, 1)}
    for change in ({"text": "hello"}, {"mode": "polish"}, {"tone": "casual"}, {"length": "long"},
                   {"target_language": "Hindi"}, {"custom_instructions": "use bullets"},
                   {"recipient": "Ravi"}, {"sender_name": "Prisha"}):
        fps.add(fingerprint(base.model_copy(update=change), 0))
    assert len(fps) == 10


# ---------------------------------------------------------------- modes
def test_polish_fixes_common_errors(svc):
    r = svc.generate(text="their going to recieve a email about teh results. he dont know it yet", mode="polish")
    out = r.output
    assert "They're going to receive an email about the results." in out
    assert "He doesn't know it yet." in out
    assert any("Spelling" in c for c in r.changes)


def test_rewrite_tones(svc):
    polite = svc.generate(text="give me the report now", mode="rewrite", tone="polite").output
    assert polite.lower().startswith(("could you", "please", "would you", "kindly")) and polite.endswith(("?", "."))
    confident = svc.generate(text="I think we should maybe try to launch next week", mode="rewrite",
                             tone="confident", length="short").output
    assert "maybe" not in confident and "I think" not in confident and "will launch" in confident


def test_summarize_is_shorter(svc):
    text = ("The quarterly review showed revenue grew 12% while costs stayed flat. The team shipped three major "
            "features, including the new checkout flow. Customer complaints dropped by a third after the support "
            "revamp. However, hiring is behind plan and two senior roles remain open. Leadership decided to pause "
            "the Europe launch until Q3. Everyone must submit their goals for next quarter by Friday.")
    short = svc.generate(text=text, mode="summarize", length="short").output
    medium = svc.generate(text=text, mode="summarize", length="medium").output
    assert len(short) < len(medium) < len(text)


def test_expand_turns_notes_into_sentences(svc):
    out = svc.generate(text="meeting tomorrow 5pm about project demo", mode="expand").output
    assert "schedule a meeting tomorrow at 5 pm about the project demo" in out
    assert len(out.split()) > 15


def test_reply_uses_the_messages_facts_and_stance(svc):
    r = svc.generate(text="Reminder: your electricity bill of ₹2,340 is due on 15 Oct.", mode="reply", length="short")
    assert "₹2,340" in r.output and "15 Oct" in r.output
    r2 = svc.generate(text="Hi Prisha, can we meet tomorrow at 5 pm? - Rahul", mode="reply", tone="friendly",
                      sender_name="Prisha", custom_instructions="reschedule, mention that I have a lab till 6")
    assert r2.output.startswith("Hi Rahul") and "lab till 6" in r2.output and r2.output.endswith("Prisha")


def test_email_has_subject_greeting_body_and_signoff(svc):
    r = svc.generate(text="- need leave for 3 days from 12 Dec\n- sister's wedding", mode="email", tone="formal",
                     recipient="Professor Sharma", sender_name="Prisha Raj")
    assert r.subject and "Leave" in r.subject
    assert r.output.startswith("Dear Professor Sharma,")
    assert "leave for 3 days from 12 Dec" in r.output and "my sister's wedding" in r.output
    assert r.output.rstrip().endswith("Prisha Raj")


def test_custom_instructions_offline(svc):
    opts, applied = parse_instructions("use bullet points, sign off as Prisha, under 40 words, no emoji")
    assert opts["bullets"] and opts["sender"] == "Prisha" and opts["max_words"] == 40 and opts["emoji"] is False
    r = svc.generate(text="We shipped the beta. Feedback is positive. Next sprint starts Monday.",
                     mode="rewrite", custom_instructions="use bullet points")
    assert r.output.count("\n- ") >= 1 or r.output.startswith("- ")
    assert any("Instructions applied" in n for n in r.notes)


# ---------------------------------------------------------------- errors are visible, never stale
def test_invalid_input_raises(svc):
    with pytest.raises(InputError):
        svc.generate(text="   ", mode="rewrite")
    with pytest.raises(InputError):
        svc.generate(text="hello", mode="poem")


def test_explicit_llm_without_configuration_raises():
    s = WritingService(get_settings().with_overrides(writing_backend="llm", llm_provider="none"))
    with pytest.raises(BackendUnavailable):
        s.generate(text="hello", mode="rewrite")


def test_explicit_llm_failure_raises_provider_error(fake_llm):
    s = WritingService(get_settings().with_overrides(writing_backend="llm"), llm_client=fake_llm(fail="429 rate limit"))
    with pytest.raises(ProviderError, match="429"):
        s.generate(text="hello", mode="rewrite")


def test_auto_llm_failure_uses_offline_engine_with_warning(fake_llm):
    s = WritingService(get_settings().with_overrides(writing_backend="auto"), llm_client=fake_llm(fail="timeout"))
    r = s.generate(text="hey send me the notes", mode="rewrite")
    assert r.backend == "local" and r.output and any("timeout" in w for w in r.warnings)


def test_failed_translation_is_reported_not_hidden(svc):
    r = svc.generate(text="hey send me the notes asap", mode="rewrite", target_language="French")
    if r.warnings:                      # no translation engine in this environment
        assert "French" in r.warnings[0] and r.english_output is None
    else:
        assert r.english_output


def test_target_language_uses_translation_service(fake_engine):
    from linguascope_core.translation import TranslationService

    eng = fake_engine("hf")
    s = WritingService(LOCAL, translation_service=TranslationService(providers={"hf": eng.provider}))
    r = s.generate(text="hey send me the notes asap", mode="rewrite", target_language="Hindi")
    assert r.output.startswith("<hin>") and r.english_output and not r.warnings


# ---------------------------------------------------------------- LLM backend prompt
def test_llm_prompt_carries_every_control(fake_llm):
    llm = fake_llm(replies=["Subject: Leave request\n\nDear Sir,\nPlease grant leave.\nPrisha"])
    s = WritingService(get_settings().with_overrides(writing_backend="llm"), llm_client=llm)
    r = s.generate(WritingRequest(text="need leave", mode="email", tone="formal", length="short",
                                  target_language="Hindi", custom_instructions="mention exams",
                                  recipient="Principal", sender_name="Prisha", avoid=["old version"],
                                  variation_seed=2))
    call = llm.calls[0]
    assert "formal" in call["system"] and "Hindi" in call["system"] and "short" in call["system"]
    assert "mention exams" in call["user"] and "Principal" in call["user"] and "old version" in call["user"]
    assert call["seed"] == 2 and call["temperature"] > 0.5
    assert r.subject == "Leave request" and r.output.startswith("Dear Sir")


# ---------------------------------------------------------------- Streamlit regression: the original bug
PAGE = os.path.join(ROOT, "pages", "11_Daily_Writing_Assistant.py")


def _output(app):
    return app.code[0].value


def _generate(app, text):
    app.text_area(key="wa_text_rewrite").set_value(text).run()
    app.button(key="wa_generate").click().run()
    assert not app.exception, [e.value for e in app.exception]


def test_page_shows_a_new_result_for_new_input():
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    _generate(app, "hey give me the notes asap")
    first = _output(app)
    _generate(app, "I want a refund for my broken phone")
    second = _output(app)
    assert first != second
    assert "notes" in first and "refund" in second and "notes" not in second


def test_page_regenerate_produces_a_different_version():
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    _generate(app, "i cant come to the meeting tomorow, can you send me the notes")
    first = _output(app)
    app.button(key="wa_regenerate").click().run()
    assert _output(app) != first


def test_page_error_clears_the_previous_result():
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    _generate(app, "hey give me the notes asap")
    assert app.code
    app.text_area(key="wa_text_rewrite").set_value("   ").run()
    app.button(key="wa_generate").click().run()
    assert not app.code                  # old draft is gone
    assert app.error and "text" in app.error[0].value.lower()


def test_smart_text_toolkit_summary_is_never_stale():
    path = os.path.join(ROOT, "pages", "10_Smart_Text_Toolkit.py")
    app = AppTest.from_file(path, default_timeout=60).run()
    a = "Cats sleep a lot. Cats like milk. Cats chase mice at night. Dogs are loyal."
    b = "Rockets need fuel. Rockets reach orbit quickly. Engineers test rockets often. Space is cold."
    app.text_area[0].set_value(a).run()
    app.button(key="generate_summary").click().run()
    first = [t.value for t in app.text_area if t.label == "Your summary"][0]
    app.text_area[0].set_value(b).run()
    app.button(key="generate_summary").click().run()
    second = [t.value for t in app.text_area if t.label == "Your summary"][0]
    assert "Cats" in first and "Rockets" in second and first != second
