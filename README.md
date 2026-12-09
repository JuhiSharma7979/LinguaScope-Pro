# LinguaScope Pro 3.0

A multilingual everyday assistant built on a research-grade language-identification model.
It reads text the way people in India actually write it: mixed, casual and in more than one script.

| Tool | What it does |
|---|---|
| **Translator** | Whole sentences between 90+ languages. Detects the source (incl. Hinglish), keeps line breaks and lists, and tells you which engine answered and why. |
| **Message Intelligence** | Finds OTP / verification codes without mistaking amounts, years or order IDs for them; extracts dates, amounts, references, sender, category, tasks, a scam score and replies. |
| **Writing Assistant** | Rewrite, Polish / Grammar, Summarize, Expand, Reply Draft, Email Generator; 9 tones, 3 lengths, any output language, custom instructions and **Regenerate** for a different version. |
| **Sentiment** | Positive / Neutral / Negative / Mixed with confidence and the phrases that decided it. Handles negation, "but" clauses, "good at first, terrible now", sarcasm, slang, emoji and Hinglish. |
| Language Lab, Code-Switch Analyzer, Scam Shield, ... | The original research and daily-life tools (20 more pages). |

The language-ID research (125k sentences, 106 labels, 97.6% accuracy, code-switch models, model
comparison, paper) is unchanged and documented in **[RESEARCH.md](RESEARCH.md)**.
Everything that changed in 3.0, and every bug that was fixed, is in **[CHANGELOG.md](CHANGELOG.md)**.

## Quick start

Python **3.11+** (the saved models need scikit-learn 1.8).

    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env                                   # optional settings
    streamlit run app.py

That's enough for every feature. Translation of *new* sentences uses Google through
`deep-translator` (online, no key) out of the box. For other engines:

| You want | Do this |
|---|---|
| Fully offline translation (NLLB-200, 200 languages) | `pip install -r requirements-ml.txt` (first use downloads the model) |
| Best Hinglish handling + LLM writing | In `.env`: `LLM_PROVIDER=openai` / `anthropic` / `ollama`, `LLM_MODEL=...`, `LLM_API_KEY=...` |
| Free local LLM | Install [Ollama](https://ollama.com), `ollama pull llama3.2`, then `LLM_PROVIDER=ollama`, `LLM_MODEL=llama3.2` |
| Small offline engine | `pip install argostranslate && python scripts/install_argos.py en hi` |
| No network calls at all | `LINGUASCOPE_OFFLINE=1` |

Check what is active: `python linguascope_cli.py status` (also in the app sidebar under *Engines*),
and see real translations from your engines with `python scripts/smoke_translate.py`.

## Use it without the UI

    python linguascope_cli.py translate --target Hindi "Where is the railway station?"
    python linguascope_cli.py translate --target English "Kal meeting 5 baje hai, please time pe aana"
    python linguascope_cli.py otp "Use G-482910 to verify your Google account"
    python linguascope_cli.py message "HDFC Bank: OTP is 663201 for txn of INR 1,250.00. Valid till 10:42."
    python linguascope_cli.py sentiment "service accha nahi tha, but staff was polite"
    python linguascope_cli.py write --mode email --tone formal --to "Prof. Sharma" --from Prisha \
        --variations 2 "need leave for 3 days from 12 Dec, sister's wedding"
    python linguascope_cli.py detect "Bonjour tout le monde"          # original commands still work

    python api_server.py --port 8000             # standard library server, zero extra installs
    python api_server.py --port 8000 --fastapi   # same routes with interactive docs at /docs

    curl -X POST localhost:8000/translate -d '{"text": "Bhai mujhe kal tak notes bhej do", "target": "English"}'
    curl -X POST localhost:8000/otp       -d '{"text": "482910 is your Amazon verification code"}'
    curl -X POST localhost:8000/write     -d '{"text": "send me the notes asap", "mode": "rewrite", "tone": "polite"}'

From Python:

    from linguascope_core import get_translation_service, get_message_service, get_writing_service
    get_translation_service().translate("Où est la gare ?", target="Hindi").text
    get_message_service().analyze("Your code is 482910").otp.primary
    get_writing_service().generate(text="hey send notes asap", mode="rewrite", tone="polite").output

## Architecture

    Streamlit pages (pages/, app.py)   CLI (linguascope_cli.py)   HTTP API (api_server.py)
                 \                           |                          /
                  +------------  linguascope_core (service layer)  ---+
                  |  translation   message_service + otp   sentiment   writing   lid_service
                  |  config (.env)  schemas (Pydantic)  llm client  logs  status
                  +--------------------------------------------------------------
                  |  research assets, unchanged: lid_model.py (106-label SVM), codemix.py,
                  |  hinglish.py, translator.py (translation memory), outputs/*.joblib

* Pages, CLI and API never contain NLP logic; they call services with typed requests and get typed
  results (`linguascope_core/schemas.py`), so all three behave identically.
* No output caching anywhere. Only models, settings and *successful* translations of identical
  segments are cached; failures never are.
* Every backend failure is surfaced: translation results list each engine attempt, the writing
  assistant raises or shows a warning naming the error, the API maps errors to 400/502/503.
* Old import paths still work (`message_intel`, `sentiment_utils`, `writing_assistant`,
  `linguascope.translate_text`).

### How the hard parts work

* **Hinglish translation.** The code-switch analyzer tags each word. For NLLB / Marian / Argos /
  Google, romanised Hindi words are rewritten in Devanagari (hand-checked map, then a lexicon learned
  from the project's Hindi corpus, then ITRANS) and English words are kept:
  *"Kal meeting 5 baje hai, please time pe aana" → "कल meeting 5 बजे है, please time पे आना"*.
  LLMs get the original text and a note that it is Hinglish.
* **OTP extraction.** Every number or code-like token is a candidate, scored by context: "OTP is X",
  "X is your verification code", "use X to log in", same sentence as a keyword (8 languages incl. Hindi),
  "do not share" / "valid for"; minus amounts (₹, Rs, INR), units, dates, times, years, phone and
  reference labels (order, txn, PNR, A/C, card ending, #) and promo wording. You see the reasons for
  the chosen code and for every rejected number.
* **Sentiment.** A compositional lexicon model: VADER's 7,500 rated words plus curated English slang,
  Hinglish and Hindi lists; English pre-negation and Hinglish post-negation; boosters; "but" and
  "although" clause weights; earlier-vs-now contrast; sarcasm cues; a Mixed label when strong praise and
  criticism coexist. Confidence is mapped from evidence and was fitted to observed accuracy.
* **Fresh writing results.** Every result carries `request_id`, `variation_seed` and a `fingerprint`
  of all inputs. Regenerate sends the next seed plus the earlier versions to avoid; the offline engine
  picks different phrasings, openers, closers and formats, an LLM gets the earlier drafts in its prompt.

## Measured quality (be honest about these)

| What | Result | Notes |
|---|---|---|
| Language ID (106 labels, held-out) | 97.6% accuracy | unchanged, see RESEARCH.md |
| OTP extraction | 57 / 57 test messages | 32 author-written messages with codes + 25 with look-alike numbers (amounts, years, IDs, phones); not a public benchmark |
| Sentiment, offline engine, 50 unseen everyday sentences | **70%** (4 classes) | scored once, before tuning; 94% accurate when it reports ≥ 90% confidence |
| Sentiment, development sentences | 96% (dev set), 46/46 (unit cases) | these guided the rules, so they are optimistic |
| Translation engines (NLLB, Marian, Argos, Google, LLM) | not measured here | the build machine had no access to model downloads or online APIs; the code paths are unit-tested with fakes. Run `scripts/smoke_translate.py` on your machine |

The offline sentiment engine misses sentiment that is only implied ("my parcel got soaked"); set
`SENTIMENT_BACKEND=hf` (multilingual transformer, needs `requirements-ml.txt`) or `=llm` for such text.

## Tests

    python -m pytest tests -q          # 405 tests, ~20 s, no network needed

They cover translation routing, auto-detection, Hinglish preparation, layout preservation,
unsupported pairs and engine failures (engines faked); OTP formats and look-alikes; sentiment on
random, negated, sarcastic, mixed and code-mixed text plus the held-out benchmark; every writing mode,
regeneration, fingerprints, error visibility and **Streamlit regression tests that reproduce the old
"stuck on the first output" bug**; API (both servers), CLI, LLM wire formats (OpenAI-compatible and
Anthropic), `.env` parsing and the original 200 research and page tests.

## Configuration

All settings are environment variables, usually set in `.env` (see `.env.example` for the full list):
`LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, `TRANSLATION_PROVIDERS`,
`HF_TRANSLATION_MODEL`, `HF_DEVICE`, `TRANSLATION_MEMORY_MIN_SIMILARITY`, `LINGUASCOPE_OFFLINE`,
`SENTIMENT_BACKEND`, `WRITING_BACKEND`, `LOG_LEVEL`, `LOG_FORMAT` (`json` for servers).

## Folders

    linguascope_core/   service layer (new)              pages/        Streamlit pages
    app.py              navigation entry point           navigation.py page list and sections
    tests/              405 tests                        scripts/      smoke test, Argos installer
    data/               datasets, sentiment sets, VADER  outputs/      trained models and results
    static/fonts/       bundled fonts (offline UI)       paper/        LaTeX / PDF / Word paper

## Licences

Code: as in the original project. Bundled data: VADER lexicon (MIT, `data/lexicons/LICENSE_VADER.txt`),
Mukta and Tiro Devanagari Hindi fonts (SIL Open Font License, `static/fonts/OFL_*.txt`). Corpus
licences are listed in RESEARCH.md; Bhojpuri/Magahi/Maithili data are CC BY-NC-SA (non-commercial).
