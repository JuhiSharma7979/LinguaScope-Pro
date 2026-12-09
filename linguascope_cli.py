"""
Command-line use of LinguaScope Pro.

    python linguascope_cli.py detect "Bonjour tout le monde"
    python linguascope_cli.py detect --assurance high "Hola"
    python linguascope_cli.py analyze "Kal meeting 5 baje hai, please time pe aana"
    python linguascope_cli.py translate --target Hindi "Where is the railway station?"
    python linguascope_cli.py translate --target English "Kal meeting 5 baje hai"        (Hinglish auto-detected)
    python linguascope_cli.py otp "482910 is your Amazon verification code"
    python linguascope_cli.py message "Reminder: electricity bill of Rs 2,340 due 15 Oct"
    python linguascope_cli.py sentiment "good at first, terrible now"
    python linguascope_cli.py write --mode rewrite --tone polite "give me the notes asap"
    python linguascope_cli.py write --mode email --to "Prof. Sharma" --from Prisha --variations 3 "need leave for 3 days"
    python linguascope_cli.py status
    echo "Guten Morgen" | python linguascope_cli.py detect
    python linguascope_cli.py languages
Add --json for machine-readable output.
"""
import argparse
import json
import sys


def _text(args):
    if getattr(args, "text", None):
        return " ".join(args.text)
    data = sys.stdin.read().strip()
    if not data:
        raise SystemExit("Give some text as an argument or on standard input.")
    return data


def _dump(obj):
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def build_parser():
    ap = argparse.ArgumentParser(description="LinguaScope Pro")
    ap.add_argument("-v", "--verbose", action="store_true", help="show service logs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("detect", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("text", nargs="*")
        p.add_argument("--assurance", default="standard", choices=["standard", "high", "maximum"])
        p.add_argument("--json", action="store_true")
    p = sub.add_parser("translate", help="sentence translation (auto-detects the source, Hinglish-aware)")
    p.add_argument("text", nargs="*")
    p.add_argument("--target", default="English")
    p.add_argument("--source", default="auto")
    p.add_argument("--provider", action="append", dest="providers",
                   help="restrict/reorder engines: memory, llm, hf, argos, google, gloss (repeatable)")
    p.add_argument("--offline-only", action="store_true", help="translation memory + gloss only")
    p.add_argument("--json", action="store_true")
    for name, helptext in (("otp", "extract verification codes"), ("message", "full message intelligence"),
                           ("sentiment", "sentiment with confidence and signals")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("text", nargs="*")
        p.add_argument("--json", action="store_true")
    p = sub.add_parser("write", help="daily writing assistant")
    p.add_argument("text", nargs="*")
    p.add_argument("--mode", default="rewrite", choices=["rewrite", "polish", "summarize", "expand", "reply", "email"])
    p.add_argument("--tone", default="professional")
    p.add_argument("--length", default="medium", choices=["short", "medium", "long"])
    p.add_argument("--lang", default="English", help="output language")
    p.add_argument("--instructions", default="")
    p.add_argument("--to", default="", help="recipient (email/reply)")
    p.add_argument("--from", dest="sender", default="", help="your name for the sign-off")
    p.add_argument("--seed", type=int, default=0, help="variation seed")
    p.add_argument("--variations", type=int, default=1, help="print N distinct variations")
    p.add_argument("--backend", choices=["auto", "local", "llm"], default=None)
    p.add_argument("--json", action="store_true")
    sub.add_parser("status", help="show configured backends")
    sub.add_parser("languages")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    from linguascope_core.logs import configure_logging

    configure_logging(level="INFO" if args.verbose else "WARNING")
    try:
        return _run(args)
    except ValueError as exc:            # InputError is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        from linguascope_core.errors import LinguaScopeError

        if isinstance(exc, LinguaScopeError):
            print(f"error: {exc}", file=sys.stderr)
            return 3
        raise


def _run(args):
    if args.cmd == "languages":
        from languages import CODE_INFO, LABEL_GROUPS, display_name
        labels = sorted({*(c for c in CODE_INFO if c not in
                           {m for _, ms in LABEL_GROUPS.values() for m in ms}), *LABEL_GROUPS})
        print("\n".join(display_name(l) for l in labels))
        return 0
    if args.cmd == "status":
        from linguascope_core import system_status

        st = system_status()
        print(f"LinguaScope Pro {st['version']}" + ("  (offline mode)" if st["offline_mode"] else ""))
        print(f"  Language ID : {'ok' if st['language_id']['available'] else 'FALLBACK'} - {st['language_id']['detail']}")
        print(f"  LLM         : {st['llm']['label']} - {st['llm']['detail']}")
        print(f"  Translation : {st['translation']['detail']}")
        for p in st["translation"]["providers"]:
            print(f"      {'+' if p['available'] else '-'} {p['name']:7s} {p['detail']}")
        print(f"  Sentiment   : {st['sentiment']['backend']}")
        print(f"  Writing     : {st['writing']['backend']} (requested: {st['writing']['requested']})")
        return 0

    text = _text(args)
    if args.cmd == "detect":
        from linguascope import detect_language
        r = detect_language(text, args.assurance)
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        elif r["reliable"]:
            print(f"{r['language']} ({r['confidence']:.1%})")
        else:
            guesses = ", ".join(f"{n} ({p:.0%})" for n, p in r["top3"])
            print(f"Not sure at '{args.assurance}' assurance. Most likely: {guesses}")
    elif args.cmd == "analyze":
        from linguascope import analyze_text
        r = analyze_text(text, args.assurance)
        mix = r["code_mixed"]
        r["code_mixed"] = {k: v for k, v in mix.items() if k != "tokens"} | {
            "tokens": [(t, l) for t, l in mix["tokens"] if l]}
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=2, default=str))
        else:
            print(f"Language : {r['language']} ({r['confidence']:.1%}, {'reliable' if r['reliable'] else 'not sure'})")
            print(f"Code-mixed: {'yes - ' + mix['pattern'] if mix['is_code_mixed'] else 'no'}")
            print("Words    : " + " ".join(f"{t}/{l}" for t, l in r["code_mixed"]["tokens"]))
    elif args.cmd == "translate":
        from linguascope_core.translation import get_translation_service
        providers = ["memory", "gloss"] if args.offline_only else args.providers
        r = get_translation_service().translate(text, source=args.source, target=args.target, providers=providers)
        if args.json:
            _dump(r)
        else:
            if r.detected:
                print(f"[source: {r.detected.name}{' (code-mixed)' if r.is_code_mixed else ''}]", file=sys.stderr)
            print(r.text if r.text else f"({r.status}) {r.message}")
            if r.text:
                print(f"[{r.status} | {r.method}] {r.message}", file=sys.stderr)
            return 0 if r.text else 1
    elif args.cmd == "otp":
        from linguascope_core.otp import extract_otp
        r = extract_otp(text)
        if args.json:
            _dump(r)
        elif not r.codes:
            print("No verification code found.")
            return 1
        else:
            for c in r.codes:
                extra = ", ".join(x for x in (c.service and f"for {c.service}", c.validity and f"valid {c.validity}") if x)
                print(f"{c.code}  ({c.confidence:.0%}{', ' + extra if extra else ''})  - {'; '.join(c.reasons[:2])}")
    elif args.cmd == "message":
        from linguascope_core.message_service import get_message_service
        r = get_message_service().analyze(text)
        if args.json:
            _dump(r)
        else:
            print(r.summary)
            print(f"  Category : {r.category}   Intent: {r.intent}   Urgency: {r.urgency['level']}")
            print(f"  Language : {r.language['language']}   Sender: {r.sender.name or '-'}   Risk: {r.risk.level} ({r.risk.score})")
            if r.otp.codes:
                print(f"  OTP      : {', '.join(c.code for c in r.otp.codes)}")
            for a in r.actions:
                print(f"  [{a.priority}] {a.task}  (due: {a.due})")
    elif args.cmd == "sentiment":
        from linguascope_core.sentiment import get_sentiment_service
        r = get_sentiment_service().analyze(text)
        if args.json:
            _dump(r)
        else:
            print(f"{r.label} ({r.confidence:.0%}, score {r.score:+.2f})")
            for s in r.signals[:5]:
                print(f"  {s.weight:+.2f}  {s.phrase}" + (f"   [{s.effect}]" if s.effect else ""))
            for n in r.notes:
                print(f"  note: {n}")
    elif args.cmd == "write":
        from linguascope_core.schemas import WritingRequest
        from linguascope_core.writing import get_writing_service
        svc, seen, results = get_writing_service(), [], []
        seed = args.seed
        for _ in range(max(1, args.variations)):
            req = WritingRequest(text=text, mode=args.mode, tone=args.tone, length=args.length,
                                 target_language=args.lang, custom_instructions=args.instructions,
                                 recipient=args.to, sender_name=args.sender, variation_seed=seed,
                                 avoid=list(seen), backend=args.backend)
            r = svc.generate(req)
            results.append(r)
            seen.append(r.output)
            seed = r.variation_seed + 1
        if args.json:
            _dump([r.model_dump() for r in results] if len(results) > 1 else results[0])
        else:
            for i, r in enumerate(results, 1):
                if len(results) > 1:
                    print(f"===== Variation {i} (seed {r.variation_seed}) =====")
                if r.subject:
                    print(f"Subject: {r.subject}\n")
                print(r.output)
                for w in r.warnings:
                    print(f"WARNING: {w}", file=sys.stderr)
                print(f"[{r.backend} | fingerprint {r.fingerprint}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
