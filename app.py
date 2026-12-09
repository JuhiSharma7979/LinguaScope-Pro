"""
LinguaScope Pro - Streamlit entry point.

    streamlit run app.py

This file only sets up navigation; every page lives in pages/ and talks to the
service layer in linguascope_core/. The page structure is defined in navigation.py.
"""

import streamlit as st

from navigation import HOME, SECTIONS
from ui import inject_theme, sidebar_status

st.set_page_config(page_title="LinguaScope Pro", page_icon=":material/translate:", layout="wide",
                   initial_sidebar_state="expanded")
inject_theme()


def _page(path, title, icon, default=False):
    slug = path.split("/")[-1].removesuffix(".py").split("_", 1)[-1].lower().replace("_", "-")
    return st.Page(path, title=title, icon=f":material/{icon}:", default=default, url_path=slug)


nav = {"": [_page(*HOME, default=True)]}
for section, pages in SECTIONS.items():
    nav[section] = [_page(path, title, icon) for path, title, icon, _ in pages]

current = st.navigation(nav, position="sidebar")
sidebar_status()
current.run()
