#!/usr/bin/env bash
# LinguaScope Pro - install and start the app (Python 3.11+)
set -e
python -m pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
streamlit run app.py
