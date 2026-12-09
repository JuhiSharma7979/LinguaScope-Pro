"""
Centralized model caching for LinguaScope.

The purpose of this file is to prevent expensive ML/NLP models
from being loaded repeatedly.
"""

import streamlit as st


# ============================================================
# LANGUAGE CLASSIFIER
# ============================================================

@st.cache_resource(show_spinner=False)
def get_language_classifier():
    """
    Load the language classifier only once.

    Streamlit keeps the trained model in memory and reuses it
    across reruns.
    """

    from linguascope import build_classifier

    return build_classifier()


# ============================================================
# SEMANTIC MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def get_semantic_model():
    """
    Load the multilingual semantic model only when it is needed.

    This is intentionally NOT loaded when the application starts.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2"
    )


# ============================================================
# SENTIMENT MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def get_sentiment_model():
    """
    Load the sentiment model only once.
    """

    from sentiment_utils import build_sentiment_model

    return build_sentiment_model()


# ============================================================
# CACHE CLEARING
# ============================================================

def clear_model_cache():
    """
    Clear cached resources.

    Useful when developing or retraining models.
    """

    st.cache_resource.clear()