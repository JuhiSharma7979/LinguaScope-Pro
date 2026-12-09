# Changelog

## 3.0.0 - Advanced LinguaScope Pro

### Bugs found and fixed

| # | Where | Symptom | Root cause | Fix |
|---|---|---|---|---|
| 1 | Language Converter | Almost every new sentence came back empty ("below threshold"), e.g. *"Where is the railway station?" -> French* | The "translator" was a nearest-neighbour lookup over 88k stored sentences; anything not already in the corpus scored ~0.3 similarity and was rejected | New provider pipeline (`linguascope_core/translation.py`): translation memory only for near-exact matches, then LLM / NLLB-Marian / Argos / Google engines, then clearly-labelled fallbacks. Every result has `status`, `message` and per-engine `attempts` |
| 2 | Language Converter | Hinglish input ("Kal meeting 5 baje hai") was "translated" by returning it unchanged | Auto-detect used the sentence-level model only, which labels Hinglish as English, so source == target | Auto-detect now uses the code-switch analyzer; Hinglish is routed as `hinglish` and romanised Hindi words are converted to Devanagari for NMT engines (`hinglish_translit.py`) |
| 3 | Language Converter | Moving the "match quality" slider changed results for every other user and for the API | The page mutated the shared singleton: `get_translator().threshold = ...` | Threshold is a per-request argument (`memory_threshold`), never global state |
| 4 | Message Intelligence | Missed codes such as "482910 is your verification code", "G-482910", "55-21-90", "AB12CD", Hindi "ओटीपी ४८२९१३"; returned the amount "2500" as the OTP | One regex `(otp|code|pin|cvv)\D{0,15}(\d{3,8})` that only looked forward from a keyword | Scored candidate engine (`otp.py`): numeric / split / prefixed / alphanumeric codes, keyword context in 8 languages incl. Hinglish & Hindi, Unicode digits, and negative evidence for amounts, years, dates, times, phone numbers, order / txn / PNR / tracking IDs and promo codes. Each code has a confidence and reasons; rejected numbers are listed with why |
| 5 | Scam Shield | Genuine OTP SMS ("Do not share your OTP with anyone") scored 40 = *Suspicious* | The "asks you to share your OTP" rule matched the warning itself | Negation-aware matching for that rule (English + Hinglish "share na karein") |
| 6 | Message Intelligence | Sender of "HDFC Bank: OTP ... at FLIPKART" shown as Flipkart | Brand lookup used dictionary order, not position in the message | Earliest mention / leading "Brand:" wins; SMS sender IDs (VM-HDFCBK) and email headers/signatures supported |
| 7 | Sentiment | "good at first, terrible now" -> Negative only by luck; "Not bad at all!" -> Negative; "worst experience ever" -> Positive; "I can't recommend it enough" -> Positive by luck; "The package arrived on Tuesday." -> Positive; sarcasm -> Positive | 70-sentence bag-of-words logistic regression plus first-match regexes; binary output only | Compositional engine (`sentiment.py`): negation incl. Hinglish post-negation ("accha nahi tha"), intensifiers, contrast/concession clauses, temporal contrast, sarcasm cues, emoji, slang, Hinglish & Hindi lexicons on top of VADER; labels Positive / Neutral / Negative / Mixed with calibrated confidence and the phrases that decided it |
| 8 | Writing Assistant | Output box kept showing the FIRST result after new inputs | `st.text_area(value=..., key="improved_message_output")`: Streamlit ignores `value` once a key exists in session state | Result widgets are keyed by `request_id` / content hash; regression tests reproduce the old bug |
| 9 | Writing Assistant | After an error, the previous draft stayed on screen under the warning | Result was only overwritten on success | Old result is removed before every run; the error is shown alone |
| 10 | Writing Assistant | "Regenerate" not possible; the same input always produced identical text | Fixed phrase substitution, no variation mechanism | `variation_seed` + `avoid` list; offline engine picks different phrasings/openers/closers/structures, LLM gets the earlier versions to avoid; fingerprint of all inputs on every result |
| 11 | Smart Text Toolkit | Summary / cleaned text stuck on the first result (same pattern as #8) | Same keyed-widget bug | `ui.output_box()` keys widgets by content |
| 12 | Language ID (threading) | Possible wrong code-mix decision under concurrent Streamlit sessions | The cached `CodeMixAnalyzer` stores per-call flags (`_last_hinglish`, `_last_pair`) on itself | Calls into the shared analyzer are serialised with a lock |
| 13 | Language Lab (old app.py) | "Model Information" said detection used greetings + langdetect; home showed "Languages in model: 8" | Stale copy | Corrected text (106-label SVM + code-switch analyzer) |
| 14 | Packaging | `pyproject.toml` allowed Python 3.10 | scikit-learn 1.8 (required to load the saved models) has no 3.10 wheels | `requires-python = ">=3.11"` |
| 15 | Translator copy | "100+ languages" for translation | 106 labels can be *detected*, 92 are translation targets | Copy says "90+" |

Known and left as is (research code, changing it would change the published numbers): `codemix.TOKEN`
uses `\w+`, which splits Devanagari words at vowel signs (e.g. "अच्छा" -> "अच" + "छ"). The new
sentiment tokenizer includes the Indic combining-mark ranges.

### Added

* `linguascope_core/` service layer: `config` (.env), `logs` (structured text/JSON logging),
  `errors`, `schemas` (Pydantic contracts), `llm` (OpenAI-compatible, Ollama, Anthropic), `lid_service`,
  `translation`, `hinglish_translit`, `langcodes`, `otp`, `message_service`, `sentiment`,
  `sentiment_lexicon`, `writing`, `writing_engine`, `status`.
* Writing modes: Rewrite, Polish / Grammar, Summarize, Expand, Reply Draft, Email / Message Generator;
  9 tones, 3 lengths, output language, custom instructions (offline subset or full via LLM), Regenerate.
* Sentiment backends: `rules` (default), `hf` / `ensemble` (multilingual transformer), `llm`.
* API: `/status`, `/languages`, `/translate`, `/message`, `/otp`, `/sentiment`, `/write`; optional
  FastAPI app with docs at `/docs` sharing the same handler; `X-Request-ID` on every response.
* CLI: `translate`, `otp`, `message`, `sentiment`, `write --variations N`, `status`.
* UI: `st.navigation` with grouped sections, new Home with live word-level language ribbon, rebuilt
  Translator / Message Intelligence / Sentiment / Writing pages, Language Lab, light + dark theme,
  bundled fonts (Mukta, Tiro Devanagari Hindi; SIL OFL) so the app looks right offline, engine status panel.
* `scripts/smoke_translate.py` (live check of your engines), `scripts/install_argos.py`.
* 205 new tests (405 total), including Streamlit regression tests for the stale-output bug.

### Files changed

Modified: `app.py`, `api_server.py`, `linguascope.py`, `linguascope_cli.py`, `message_intel.py`
(now a compatibility re-export), `scam_shield.py`, `sentiment_utils.py` (compatibility + original
baseline kept), `writing_assistant.py` (original helpers kept + re-exports), `ui.py`,
`pages/9, 10, 11, 19, 21`, `.streamlit/config.toml`, `requirements.txt`, `pyproject.toml`, `run.sh`,
`run.bat`, `.gitignore`, `README.md`.

New: `linguascope_core/*`, `navigation.py`, `pages/0_Home.py`, `pages/24_Language_Lab.py` (from the
old `app.py`), `requirements-ml.txt`, `.env.example`, `scripts/*`, `static/fonts/*`,
`data/lexicons/*` (VADER, MIT), `data/sentiment_dev.csv`, `data/sentiment_heldout.csv`,
`tests/conftest.py`, `tests/test_translation_service.py`, `tests/test_otp.py`,
`tests/test_message_service.py`, `tests/test_sentiment_engine.py`, `tests/test_writing_service.py`,
`tests/test_api_cli_v2.py`, `CHANGELOG.md`.

Unchanged: the trained models in `outputs/`, `lid_model.py`, `codemix.py`, `codemix_models.py`,
`hinglish.py`, `hinglish_benchmark.py`, `evaluate.py`, all datasets and the research pipeline.
