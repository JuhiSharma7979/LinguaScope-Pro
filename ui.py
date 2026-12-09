"""
Shared look and feel for LinguaScope pages.

Palette and fonts live in .streamlit/config.toml (light + dark). This module adds
the few things the theme cannot express, plus small helpers every page uses:

    setup_page(title)                 page config + theme CSS (safe under st.navigation)
    page_header(title, lede)          serif title + one-line description
    script_ribbon(tokens)             a sentence with each word underlined by its language
    output_box(label, text, ...)      result box that can NEVER show a stale earlier result
    show_error(exc)                   readable error, no stack trace
    hero / card / pill / chips        kept for the older pages (restyled)
"""

from __future__ import annotations

import hashlib
from html import escape

import streamlit as st

_CSS = """
<style>
:root {
  --ls-indigo: #3D4BA8;
  --ls-indigo-soft: rgba(61, 75, 168, .09);
  --ls-indigo-line: rgba(61, 75, 168, .28);
  --ls-marigold: #E3A13B;
  --ls-other: rgba(128, 132, 160, .55);
}
/* page header */
.ls-lede { font-size: 1.1rem; max-width: 64ch; opacity: .78; margin: -.35rem 0 1.25rem 0; line-height: 1.5; }

/* the script ribbon: words underlined by language (home page + analyzers) */
.ls-ribbon { font-family: "Tiro Devanagari Hindi", serif; font-size: clamp(1.9rem, 4.6vw, 3.4rem);
             line-height: 1.45; margin: .3rem 0 .4rem 0; max-width: 22ch; }
.ls-ribbon.ls-small { font-size: 1.55rem; max-width: none; }
.ls-w { display: inline-block; margin-right: .3em; padding-bottom: .02em;
        background-image: linear-gradient(var(--c), var(--c)); background-repeat: no-repeat;
        background-position: 0 100%; background-size: 0% .12em;
        animation: ls-underline .45s ease-out forwards; animation-delay: calc(var(--i) * 85ms + 150ms); }
.ls-p { display: inline-block; margin-right: .3em; opacity: .55; }
.ls-p.ls-punct { margin-left: -.3em; }
@keyframes ls-underline { to { background-size: 100% .12em; } }
@media (prefers-reduced-motion: reduce) { .ls-w { animation: none; background-size: 100% .12em; } }
.ls-legend { display: flex; gap: 1.1rem; flex-wrap: wrap; font-size: .92rem; opacity: .85; margin-bottom: 1.6rem; }
.ls-legend span::before { content: ""; display: inline-block; width: 1.4rem; height: .2rem; margin-right: .4rem;
                          vertical-align: middle; background: var(--c); border-radius: 2px; }

/* answers */
.ls-answer { font-size: 1.3rem; line-height: 1.6; white-space: pre-wrap; overflow-wrap: anywhere; }
.ls-answer.ls-muted { opacity: .55; font-size: 1.05rem; }
.ls-sent-positive, .ls-sent-negative, .ls-sent-neutral, .ls-sent-mixed {
  font-family: "Tiro Devanagari Hindi", serif; font-size: 2.2rem; line-height: 1.2; margin: .1rem 0 .6rem 0; }
.ls-sent-positive { color: #2E7D5B; } .ls-sent-negative { color: #B8403A; }
.ls-sent-mixed { color: #C9801C; } .ls-sent-neutral { opacity: .8; }
.ls-otp { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 2.3rem;
          letter-spacing: .16em; font-weight: 600; line-height: 1.2; }
.ls-meta { font-size: .9rem; opacity: .72; }

/* copyable results: st.code restyled as prose inside result containers */
.st-key-tr_out [data-testid="stCode"] pre, .st-key-wa_out [data-testid="stCode"] pre,
.st-key-otp_box [data-testid="stCode"] pre { background: transparent !important; padding-left: 0 !important; }
.st-key-tr_out [data-testid="stCode"] code, .st-key-wa_out [data-testid="stCode"] code {
  font-family: "Mukta", sans-serif !important; font-size: 1.25rem !important; line-height: 1.6 !important;
  white-space: pre-wrap !important; color: inherit !important; }
.st-key-otp_box [data-testid="stCode"] code { font-size: 2.3rem !important; letter-spacing: .16em;
  font-weight: 600; color: inherit !important; }

/* sentiment signals */
.ls-sig { display: grid; grid-template-columns: 9rem 1fr; gap: .2rem .8rem; align-items: center;
          font-size: .95rem; margin: .15rem 0; }
.ls-bar { height: .5rem; border-radius: 99px; }
.ls-bar.pos { background: var(--ls-indigo); }
.ls-bar.neg { background: #B8403A; }
.ls-sig small { grid-column: 2; opacity: .65; margin-top: -.2rem; }

/* chips + pills (older pages use these too) */
.ls-chip { display: inline-block; padding: .08rem .62rem; margin: .12rem .3rem .12rem 0; border-radius: 999px;
           border: 1px solid var(--ls-indigo-line); background: var(--ls-indigo-soft); font-size: .9rem; }
.ls-pill { display: inline-block; padding: .1rem .7rem; border-radius: 999px; font-weight: 600;
           font-size: .85rem; margin-right: .4rem; border: 1px solid transparent; }
.ls-low  { background: rgba(46, 125, 91, .12); color: #2E7D5B; border-color: rgba(46, 125, 91, .3); }
.ls-mid  { background: rgba(227, 161, 59, .16); color: #9A5F0C; border-color: rgba(227, 161, 59, .45); }
.ls-high { background: rgba(184, 64, 58, .12); color: #B8403A; border-color: rgba(184, 64, 58, .35); }

/* legacy hero/card restyled: no gradient banners, no drop shadows */
.ls-hero { padding: .2rem 0 1rem 0; margin-bottom: .6rem; }
.ls-hero h1 { margin: 0 0 .35rem 0; }
.ls-hero p { margin: 0; font-size: 1.08rem; opacity: .78; max-width: 64ch; }
.ls-card { border: 1px solid var(--ls-indigo-line); border-radius: .55rem; padding: .9rem 1rem; height: 100%; }
.ls-card h4 { margin: 0 0 .3rem 0; padding: 0; font-size: 1.1rem; }
.ls-card p { margin: 0; opacity: .82; font-size: .95rem; }

/* tool list on the home page: name first, description quieter */
.st-key-ls_tools [data-testid="stPageLink"] p { font-size: 1.2rem; font-weight: 600; }
.ls-tool-desc { padding-left: 2.15rem; opacity: .72; font-size: .97rem; max-width: 52ch; line-height: 1.45;
                margin: -.75rem 0 1.4rem 0; }
</style>
"""

LANG_COLORS = {"hin": "#3D4BA8", "hin_rom": "#3D4BA8", "eng": "#E3A13B"}


def inject_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


def setup_page(title: str, icon: str = ":material/translate:", layout: str = "wide"):
    """set_page_config that also works when the page runs inside st.navigation."""
    try:
        st.set_page_config(page_title=f"{title} | LinguaScope", page_icon=icon, layout=layout)
    except Exception:
        pass
    inject_theme()


def page_header(title: str, lede: str = ""):
    st.title(title, anchor=False)
    if lede:
        st.markdown(f'<p class="ls-lede">{escape(lede)}</p>', unsafe_allow_html=True)


def script_ribbon(tokens, small: bool = False) -> str:
    """HTML for [(token, label)] with each word underlined in its language colour."""
    parts, i = [], 0
    for tok, lab in tokens:
        if not lab:
            punct = "" if any(ch.isalnum() for ch in tok) else " ls-punct"
            parts.append(f'<span class="ls-p{punct}">{escape(tok)}</span>')
            continue
        color = LANG_COLORS.get(str(lab), "var(--ls-other)")
        parts.append(f'<span class="ls-w" style="--c:{color};--i:{i}">{escape(tok)}</span>')
        i += 1
    return f'<div class="ls-ribbon{" ls-small" if small else ""}">{"".join(parts)}</div>'


def ribbon_legend(labels) -> str:
    names = {"hin": "Hindi", "hin_rom": "Hindi (romanised)", "eng": "English"}
    seen = []
    for lab in labels:
        name = names.get(str(lab))
        if name is None:
            try:
                from languages import display_name

                name = display_name(str(lab))
            except Exception:
                name = str(lab)
        if (name, lab) not in seen:
            seen.append((name, lab))
    spans = "".join(f'<span style="--c:{LANG_COLORS.get(str(lab), "var(--ls-other)")}">{escape(n)}</span>'
                    for n, lab in seen)
    return f'<div class="ls-legend">{spans}</div>'


def output_box(label: str, text: str, *, key_prefix: str, height: int = 220, filename: str = "linguascope.txt"):
    """Editable result box. The widget key is derived from the text itself, so a new
    result always creates a new widget (Streamlit ignores ``value=`` for an existing key,
    which is what made the old pages keep showing the FIRST result)."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    st.text_area(label, value=text, height=height, key=f"{key_prefix}_{digest}")
    st.download_button("Download", data=text, file_name=filename, mime="text/plain",
                       key=f"{key_prefix}_dl_{digest}")


def show_error(exc) -> None:
    msg = str(exc) or type(exc).__name__
    st.error(msg, icon=":material/error:")


def status_badge(status: str) -> None:
    color = {"ok": "green", "identity": "gray", "partial": "orange", "failed": "red",
             "unsupported": "red"}.get(status, "gray")
    label = {"ok": "Translated", "identity": "Same language", "partial": "Partial",
             "failed": "Not translated", "unsupported": "Pair not supported"}.get(status, status)
    st.badge(label, color=color)


# ------------------------------------------------------------------
# Legacy helpers (older pages)
# ------------------------------------------------------------------

def hero(title, subtitle):
    st.markdown(
        f'<div class="ls-hero"><h1>{escape(str(title).strip())}</h1><p>{escape(str(subtitle))}</p></div>',
        unsafe_allow_html=True,
    )


def card(title, text):
    return f'<div class="ls-card"><h4>{escape(str(title).strip())}</h4><p>{escape(str(text))}</p></div>'


def pill(label, level):
    css = {"low": "ls-low", "mid": "ls-mid", "high": "ls-high"}[level]
    return f'<span class="ls-pill {css}">{escape(str(label))}</span>'


def chips(items):
    return "".join(f'<span class="ls-chip">{escape(str(i))}</span>' for i in items) or "None found"


def sidebar_status():
    """Compact 'what is switched on' panel for the sidebar."""
    try:
        from linguascope_core import system_status

        s = system_status()
    except Exception as exc:  # pragma: no cover - never break navigation
        st.sidebar.caption(f"Status unavailable: {exc}")
        return
    with st.sidebar.expander("Engines", icon=":material/tune:"):
        st.markdown(f"**Language ID** {'ready' if s['language_id']['available'] else 'fallback mode'}")
        engines = s["translation"]["full_sentence_engines"]
        st.markdown("**Translation** " + (", ".join(engines) if engines else "memory only"))
        st.markdown(f"**LLM** {s['llm']['label']}")
        st.markdown(f"**Writing** {s['writing']['backend']}   \n**Sentiment** {s['sentiment']['backend']}")
        if not engines:
            st.caption("Add an engine for new sentences: `pip install deep-translator`, "
                       "`pip install -r requirements-ml.txt`, or set an LLM in `.env`.")
