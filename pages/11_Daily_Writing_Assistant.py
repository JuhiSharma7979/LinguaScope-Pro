"""
Daily Writing Assistant.

State rules that fix the old "same output every time" bug:
  * the output widget's key includes the result's request_id, so every new result
    creates a new widget (Streamlit ignores value= for a key it has seen before);
  * on any error the previous result is removed before the error is shown;
  * the result remembers the inputs it was made from, and says so when they change.
"""

import hashlib
import json

import streamlit as st

from linguascope_core import langcodes
from linguascope_core.errors import LinguaScopeError
from linguascope_core.schemas import WritingRequest
from linguascope_core.writing import MODES, TONES, get_writing_service
from ui import page_header, setup_page, show_error

setup_page("Writing Assistant")
page_header("Writing Assistant",
            "Rewrite, polish, summarize or expand any text, draft a reply to a message, or turn a few notes "
            "into a complete email. Press Regenerate for a different version.")

svc = get_writing_service()
MODE_HELP = {
    "rewrite": "Your text, in the tone and length you pick.",
    "polish": "Fixes spelling, grammar, punctuation and capitalisation; keeps your wording.",
    "summarize": "The key points of a longer text.",
    "expand": "Turns short notes into fuller sentences.",
    "reply": "Paste a message you received and get a reply to it.",
    "email": "Write your key points and get a full email with subject, greeting and sign-off.",
}
PLACEHOLDERS = {
    "rewrite": "hey sir give me the assignment details asap thanks",
    "polish": "i recieved you're email yesterday, me and him will come to the the meeting tomorow",
    "summarize": "Paste an article, notice or long message...",
    "expand": "meeting tomorrow 5pm about project demo",
    "reply": "Hi Prisha, can we meet tomorrow at 5 pm to discuss the project demo? - Rahul",
    "email": "- need leave for 3 days from 12 Dec\n- sister's wedding\n- will finish pending assignment before leaving",
}

mode = st.segmented_control("What do you want to do?", list(MODES), default="rewrite",
                            format_func=lambda m: MODES[m], key="wa_mode") or "rewrite"
st.caption(MODE_HELP[mode])

left, right = st.columns([3, 2], gap="large")
with left:
    text = st.text_area("Your text" if mode != "reply" else "Message you received", key=f"wa_text_{mode}",
                        height=200, placeholder=PLACEHOLDERS[mode])
    instructions = st.text_input("Extra instructions (optional)", key="wa_instr",
                                 placeholder="e.g. decline politely, mention I'm free after 6, use bullet points")
with right:
    tone = st.selectbox("Tone", TONES, index=0, format_func=str.capitalize, key="wa_tone")
    length = st.segmented_control("Length", ["short", "medium", "long"], default="medium",
                                  format_func=str.capitalize, key="wa_length") or "medium"
    lang_names = [n for _, n in langcodes.target_choices() if n != "Hinglish (Hindi + English)"]
    language = st.selectbox("Write in", lang_names, index=lang_names.index("English"), key="wa_lang")
    recipient = sender = ""
    if mode in ("email", "reply"):
        recipient = st.text_input("To", key="wa_to", placeholder="Professor Sharma")
        sender = st.text_input("Your name", key="wa_from", placeholder="Prisha")

inputs = {"text": text, "mode": mode, "tone": tone, "length": length, "target_language": language,
          "custom_instructions": instructions, "recipient": recipient, "sender_name": sender}
signature = hashlib.sha1(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
result = st.session_state.get("wa_result")
same_inputs = bool(result) and st.session_state.get("wa_sig") == signature

b1, b2, _ = st.columns([1, 1, 3])
generate = b1.button("Generate", type="primary", key="wa_generate", use_container_width=True)
regenerate = b2.button("Regenerate", key="wa_regenerate", use_container_width=True, disabled=not same_inputs,
                       help="A different version of the same request.")


def run(seed: int, avoid: list[str]):
    st.session_state.pop("wa_result", None)      # never leave an old result on screen
    st.session_state.pop("wa_error", None)
    try:
        with st.spinner("Writing..."):
            res = svc.generate(WritingRequest(**inputs, variation_seed=seed, avoid=avoid))
    except (LinguaScopeError, ValueError) as exc:
        st.session_state["wa_error"] = str(exc)
        return
    st.session_state["wa_result"] = res.model_dump()
    st.session_state["wa_sig"] = signature
    history = st.session_state.setdefault("wa_versions", {})
    history.setdefault(signature, [])
    if res.output not in history[signature]:
        history[signature].append(res.output)


if generate:
    run(0, [])
    st.rerun()          # redraw so "Regenerate" is enabled for the new result straight away
elif regenerate and same_inputs:
    seen = st.session_state.get("wa_versions", {}).get(signature, [])
    run(int(result["variation_seed"]) + 1, list(seen))
    st.rerun()

if st.session_state.get("wa_error"):
    show_error(st.session_state["wa_error"])

result = st.session_state.get("wa_result")
if result:
    if st.session_state.get("wa_sig") != signature:
        st.info("Your inputs changed since this result was written. Press Generate to update it.",
                icon=":material/edit_note:")
    for warning in result["warnings"]:
        st.warning(warning, icon=":material/warning:")
    with st.container(border=True, key="wa_out"):
        out = result["output"]
        full = (f"Subject: {result['subject']}\n\n" if result.get("subject") else "") + out
        st.code(full, language=None, wrap_lines=True)
        n_versions = len(st.session_state.get("wa_versions", {}).get(st.session_state.get("wa_sig"), []))
        st.caption(f"Version {n_versions} of this request. Engine: {result['backend']}. "
                   f"{result['latency_ms']} ms.")
        st.download_button("Download", data=full, file_name=f"linguascope_{result['mode']}.txt",
                           key=f"wa_dl_{result['request_id']}")
    with st.expander("Edit before copying"):
        # keyed by request_id: a new result always gets a new widget, so it can never show an older text
        st.text_area("Edit", value=full, height=max(140, min(460, 28 * full.count("\n") + 140)),
                     key=f"wa_edit_{result['request_id']}", label_visibility="collapsed")
    for note in result["notes"]:
        st.caption(note)
    if result["changes"]:
        with st.expander(f"What changed ({len(result['changes'])})"):
            for c in result["changes"]:
                st.write("- " + c)
    if result.get("english_output"):
        with st.expander("English version"):
            st.write(result["english_output"])

st.divider()
st.caption("Without an LLM, the offline engine uses grammar rules, tone phrase banks and templates. "
           "Set LLM_PROVIDER in .env (OpenAI-compatible, Ollama or Anthropic) for free-form rewriting "
           "and instructions.")
