@echo off
REM LinguaScope Pro - install and start the app (Python 3.11+)
python -m pip install -r requirements.txt
if not exist .env copy .env.example .env
streamlit run app.py
