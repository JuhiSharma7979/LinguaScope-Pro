"""
Live translation smoke test - run this on YOUR machine after installing an engine.

    python scripts/smoke_translate.py                 # uses whatever engines are configured
    python scripts/smoke_translate.py --provider hf   # force one engine (llm, hf, argos, google)

It translates a fixed set of sentences (including Hinglish and a multi-line note)
and prints the engine, status and timing for each, so you can see real output
from the configured backends. Exit code 1 if any sentence fails.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CASES = [
    ("I am going to the market tomorrow with my sister.", "Hindi"),
    ("Where is the nearest railway station?", "French"),
    ("Kal meeting 5 baje hai, please time pe aana", "English"),
    ("Bhai mujhe kal tak notes bhej do", "English"),
    ("Je voudrais réserver une table pour deux personnes.", "English"),
    ("मुझे कल सुबह दिल्ली जाना है।", "English"),
    ("Hi team,\n\n- Submit the report by Friday.\n- Bring your ID card.\n\nThanks!", "Spanish"),
    ("The weather is lovely today, let's go for a walk.", "Japanese"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", action="append", help="restrict to these engines")
    args = ap.parse_args()
    from linguascope_core import system_status
    from linguascope_core.translation import get_translation_service

    st = system_status()
    print("Engines ready:", ", ".join(st["translation"]["full_sentence_engines"]) or "NONE")
    if not st["translation"]["full_sentence_engines"]:
        print("Install one first: pip install deep-translator | pip install -r requirements-ml.txt | set LLM_* in .env")
    svc = get_translation_service()
    failures = 0
    for text, target in CASES:
        providers = (["memory"] + args.provider) if args.provider else None
        r = svc.translate(text, target=target, providers=providers)
        ok = r.status in ("ok", "identity")
        failures += not ok
        print("=" * 72)
        print(f"[{r.status.upper()}] {r.source_name} -> {r.target_name} via {r.provider} ({r.latency_ms} ms)")
        print("IN :", text.replace("\n", "\n     "))
        if r.prepared_source and r.prepared_source != text:
            print("PREP:", r.prepared_source)
        print("OUT:", (r.text or "-").replace("\n", "\n     "))
        if not ok:
            print("WHY:", r.message)
    print("=" * 72)
    print(f"{len(CASES) - failures}/{len(CASES)} translated")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
