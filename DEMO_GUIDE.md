# Demo guide (about 6 minutes)

Start with `streamlit run app.py`. Optional but impressive: configure an LLM in `.env` first.

## 1. Home (30 s)
The sentence at the top is tagged live by the model: each word is underlined with its language.
Type your own Hinglish sentence in "Try your own sentence" and press "Show languages".

## 2. Message Intelligence (1.5 min) - the main attraction
* "Bank OTP": the code is found (99%), the amount Rs 1,250 and "card ending 4432" are not, and
  "Numbers that were not treated as codes, and why" explains each rejection.
* "Scam": risk score, the exact reasons, and the warning that the message asks for an OTP.
* "Hindi": Devanagari digits (४८२९१३) still give the code.

## 3. Translator (1 min)
Pick "Hinglish" and translate into English. "How this was translated" shows the source was
recognised as Hinglish and what was sent to the engine (romanised Hindi converted to Devanagari).
Try "Note with a list" to show that bullets and blank lines survive.

## 4. Sentiment (1 min)
Click "The movie was good at first, but terrible now." and the sarcastic Monday-meeting example.
Point at "What decided it": weights, negation, "but" clause, sarcasm flip.

## 5. Writing Assistant (1.5 min)
Rewrite "hey sir give me the assignment details asap thanks" in Polite tone, then press Regenerate
twice: three different versions. Switch to Email, add a recipient and your name.

## 6. Engineering (30 s)
`python -m pytest tests -q` (405 tests) and `python linguascope_cli.py status`.
Mention the honest numbers in README.md (sentiment 70% on unseen sentences, translation engines
verified on your machine with `scripts/smoke_translate.py`).

## Likely questions
- Why rules for sentiment instead of a transformer? Offline, fast and explainable; the transformer and
  LLM backends are one setting away (`SENTIMENT_BACKEND`), and the rules still provide the explanation.
- How do you avoid false OTPs? Every candidate is scored by context, with negative evidence for
  amounts, years, phone numbers and reference IDs; each decision has a reason.
- How does Hinglish translation work? Word-level language tags, romanised Hindi to Devanagari, then a
  neural engine; LLMs read Hinglish directly.
