import hashlib
import json
import streamlit as st

from linguascope_core import langcodes
from linguascope_core.errors import LinguaScopeError
from linguascope_core.translation import get_translation_service
from ui import page_header, setup_page, show_error, status_badge

setup_page("Translator")
page_header("Translator",
            "Translate whole sentences between 90+ languages. The source language is detected for you, "
            "and Hindi-English mixed text (Hinglish) is understood as such.")

svc = get_translation_service()
choices = langcodes.target_choices()
names = [n for _, n in choices]
label_of = {n: lab for lab, n in choices}

EXAMPLES = {
    "Hinglish": "Kal meeting 5 baje hai, please time pe aana.",
    "French": "Où est la gare la plus proche ?",
    "Note with a list": "Hi team,\n\n- Submit the report by Friday.\n- Bring your ID card.\n\nThanks!",
    "Hindi": "मुझे कल सुबह दिल्ली जाना है।",
}

picked = st.pills("Try an example", list(EXAMPLES), key="tr_example")
if picked and st.session_state.get("tr_example_loaded") != picked:
    st.session_state["tr_text"] = EXAMPLES[picked]
    st.session_state["tr_example_loaded"] = picked

left, right = st.columns([1, 1], gap="large")
with left:
    src_name = st.selectbox("From", ["Detect automatically"] + [n for n in names if n != "Hinglish (Hindi + English)"]
                            + ["Hinglish (Hindi + English)"], key="tr_src")
    text = st.text_area("Text", key="tr_text", height=220,
                        placeholder="Type or paste a sentence, a message or a short note...")
with right:
    default_target = names.index("Hindi") if "Hindi" in names else 0
    tgt_name = st.selectbox("Into", names, index=default_target, key="tr_tgt")
    with st.expander("Engine options"):
        order = st.multiselect(
            "Engines to use, in order", ["memory", "llm", "hf", "argos", "google", "gloss"],
            default=list(svc.settings.translation_providers), key="tr_providers",
            help="memory = known sentences, llm = your configured LLM, hf = NLLB/Marian (offline), "
                 "argos = Argos (offline), google = deep-translator (online), gloss = word-by-word fallback")
        thr = st.slider("Accept translation-memory matches from", 0.5, 1.0,
                        float(svc.settings.memory_min_similarity), 0.01, key="tr_thr",
                        help="Applies to this request only.")
    go = st.button("Translate", type="primary", key="tr_go", use_container_width=True)

inputs = {"text": text, "src": src_name, "tgt": tgt_name, "order": order, "thr": thr}
signature = hashlib.sha1(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

if go:
    st.session_state.pop("tr_result", None)
    st.session_state.pop("tr_error", None)
    if not text.strip():
        st.session_state["tr_error"] = "Type some text to translate."
    elif not order:
        st.session_state["tr_error"] = "Choose at least one engine in Engine options."
    else:
        try:
            with st.spinner("Translating..."):
                res = svc.translate(text, source="auto" if src_name == "Detect automatically" else label_of[src_name],
                                    target=label_of[tgt_name], providers=order, memory_threshold=thr)
            st.session_state["tr_result"] = res.model_dump()
            st.session_state["tr_sig"] = signature
        except (LinguaScopeError, ValueError) as exc:
            st.session_state["tr_error"] = str(exc)

if st.session_state.get("tr_error"):
    show_error(st.session_state["tr_error"])

res = st.session_state.get("tr_result")
if res:
    if st.session_state.get("tr_sig") != signature:
        st.caption("This is the result for your previous input. Press Translate to update it.")
    with st.container(border=True, key="tr_out"):
        top = st.columns([3, 1])
        with top[0]:
            status_badge(res["status"])
        if res["text"]:
            st.code(res["text"], language=None, wrap_lines=True)
        else:
            st.markdown('<div class="ls-answer ls-muted">No translation</div>', unsafe_allow_html=True)
        if res["status"] in ("partial", "failed", "unsupported"):
            st.warning(res["message"], icon=":material/info:")
        else:
            st.caption(res["message"])

    det = res.get("detected")
    cols = st.columns(4)
    cols[0].metric("Source", det["name"] if det else res["source_name"])
    cols[1].metric("Engine", res.get("provider") or "none")
    conf = res.get("confidence")
    cols[2].metric("Match score", "n/a" if conf is None else f"{conf:.0%}",
                   help="Only translation memory and gloss produce a score; neural engines do not.")
    cols[3].metric("Time", f"{res['latency_ms']} ms")
    if res.get("prepared_source") and res["prepared_source"] != text:
        st.caption("Hinglish was prepared for the engine as: " + res["prepared_source"])
    with st.expander("How this was translated"):
        if det:
            st.write(f"Detected **{det['name']}** ({det['method']})"
                     + (f", code-mixed: {det['mix_pattern']}" if det.get("is_code_mixed") else ""))
        st.dataframe([{"Engine": a["provider"], "Result": a["status"], "Detail": a["detail"],
                       "Time (ms)": a["latency_ms"]} for a in res["attempts"]],
                     hide_index=True, use_container_width=True)

st.divider()
with st.expander("Engines on this computer"):
    st.dataframe([{"Engine": p["title"], "Ready": "yes" if p["available"] else "no", "Detail": p["detail"]}
                  for p in svc.provider_status()], hide_index=True, use_container_width=True)
    st.caption("Out of the box only the translation memory (known sentences) is offline-ready. "
               "For any new sentence: `pip install deep-translator` (online, no key), "
               "`pip install -r requirements-ml.txt` (offline NLLB-200), or set an LLM in `.env`.")
