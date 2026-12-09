import streamlit as st

from navigation import SECTIONS
from ui import ribbon_legend, script_ribbon, setup_page

setup_page("Home")

EXAMPLES = [
    "Aaj office nahi aa paunga, feeling unwell",
    "Bhai mujhe kal tak notes bhej do",
]


@st.cache_data(show_spinner=False, max_entries=64)
def tag(sentence: str):
    """Word-level language tags. Cached by the sentence itself, so it can never go stale."""
    from linguascope_core.lid_service import get_lid_service

    return get_lid_service().word_tags(sentence)


sentence = st.session_state.get("home_sentence") or EXAMPLES[0]
tokens = tag(sentence)
st.markdown(script_ribbon(tokens), unsafe_allow_html=True)
st.markdown(ribbon_legend([lab for _, lab in tokens if lab]), unsafe_allow_html=True)
st.markdown('<p class="ls-lede">Every word above is underlined with the language the model gave it. '
            "LinguaScope reads text the way people actually write: mixed, casual and in more than one "
            "script.</p>", unsafe_allow_html=True)

with st.form("home_try", border=False):
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    typed = c1.text_input("Try your own sentence", placeholder="Yaar ye movie ka climax was totally unexpected",
                          key="home_input")
    if c2.form_submit_button("Show languages", use_container_width=True) and typed.strip():
        st.session_state["home_sentence"] = typed.strip()
        st.rerun()

st.divider()
st.subheader("Start here", anchor=False)


def link(path, title, icon, desc):
    try:
        st.page_link(path, label=title, icon=f":material/{icon}:")
    except Exception:          # page opened on its own, outside the navigation
        st.markdown(f"**{title}**")
    st.markdown(f'<div class="ls-tool-desc">{desc}</div>', unsafe_allow_html=True)


with st.container(key="ls_tools"):
    cols = st.columns(2, gap="large")
    for i, (path, title, icon, desc) in enumerate(SECTIONS["Everyday"][:4]):
        with cols[i % 2]:
            link(path, title, icon, desc)

try:
    from linguascope_core import system_status

    status = system_status()
    engines = status["translation"]["full_sentence_engines"]
    if not engines:
        st.info("Translation of new sentences needs one engine: `pip install deep-translator` (online), "
                "`pip install -r requirements-ml.txt` (offline NLLB) or an LLM in `.env`. Everything else "
                "works offline already.", icon=":material/translate:")
except Exception:
    pass

st.divider()
st.subheader("Everything else", anchor=False)
rest = [(s, p) for s, pages in SECTIONS.items() for p in pages if p not in SECTIONS["Everyday"][:4]]
groups = {}
for section, page in rest:
    groups.setdefault(section, []).append(page)
gcols = st.columns(len(groups), gap="large")
for col, (section, pages) in zip(gcols, groups.items()):
    with col:
        st.markdown(f"**{section}**")
        for path, title, icon, _ in pages:
            try:
                st.page_link(path, label=title, icon=f":material/{icon}:")
            except Exception:
                st.write(title)
