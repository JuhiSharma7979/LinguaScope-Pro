"""
Sentence translation service.

Pipeline for every request
--------------------------
1. Resolve the target language; detect the source when it is "auto"
   (LinguaScope SVM + code-switch analyzer, so Hinglish is recognised).
2. Split the text into lines and sentences while remembering indentation,
   list markers ("- ", "1. "), blank lines and spacing, so the output keeps
   the original layout.  Lines without words (numbers, URLs, emoji) are copied.
3. Translation memory first: a line that matches a known sentence from the
   88k-pair parallel corpus at >= TRANSLATION_MEMORY_MIN_SIMILARITY is answered
   from memory (exact, instant, offline).
4. The remaining text goes to the first working engine, in the configured order
   (default: llm, hf, argos, google). Each engine is tried in turn; failures are
   recorded, never swallowed.
       llm     any OpenAI-compatible endpoint, Ollama or Anthropic (best for Hinglish)
       hf      Hugging Face NLLB-200 or Marian (offline after one download)
       argos   Argos Translate (offline, small CTranslate2 models)
       google  deep-translator's Google endpoint (online, no key)
5. Code-mixed Hinglish: non-LLM engines receive the text with romanised Hindi
   words converted to Devanagari ("Kal meeting 5 baje hai" -> "कल meeting 5 बजे है");
   LLMs receive the original plus a note that it is Hinglish.
6. Last resorts, clearly labelled as ``partial``: the translation of the
   closest known sentence, or a word-by-word gloss into English.

Every result carries ``status`` (ok / partial / failed / unsupported / identity),
a human ``message`` and the list of ``attempts`` with timings, so the UI can say
exactly what happened instead of returning nothing.
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

from . import langcodes
from .config import Settings, get_settings
from .errors import BackendUnavailable, InputError, ProviderError
from .logs import get_logger
from .schemas import LanguageInfo, TranslationAttempt, TranslationRequest, TranslationResult

log = get_logger("translation")

ENGINE_TITLES = {
    "memory": "Translation memory (offline)",
    "llm": "LLM",
    "hf": "Hugging Face NMT (offline)",
    "argos": "Argos Translate (offline)",
    "google": "Google via deep-translator (online)",
    "gloss": "Word gloss (not a full translation)",
}
NO_SPACE_TARGETS = {"jpn", "zho", "tha", "khm"}


# ============================================================
# Formatting-preserving segmentation
# ============================================================

_MARKER = re.compile(r"^(\s*(?:(?:[-*•▪◦‣>]|\(?\d{1,3}[.)]|[A-Za-z][.)])\s+)?)")
_SENT_SPLIT = re.compile(r"(?<=[.!?।。！？])(\s+)")
_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_ONLY_URL = re.compile(r"^(?:https?://|www\.)\S+$|^[\w.+-]+@[\w-]+(?:\.[\w-]+)+$", re.I)


@dataclass
class _Line:
    prefix: str
    body: str
    suffix: str
    translate: bool
    sentences: list[str] = field(default_factory=list)
    seps: list[str] = field(default_factory=list)


class Document:
    """A text split into translatable units that can be reassembled exactly."""

    def __init__(self, text: str):
        self.text = text
        self.lines: list[_Line] = []
        for raw in text.split("\n"):
            m = _MARKER.match(raw)
            prefix = m.group(1) if m else ""
            rest = raw[len(prefix):]
            body = rest.rstrip()
            suffix = rest[len(body):]
            translate = bool(body) and bool(_HAS_LETTER.search(body)) and not _ONLY_URL.match(body)
            line = _Line(prefix, body, suffix, translate)
            if translate:
                parts = _SENT_SPLIT.split(body)
                line.sentences = [p for i, p in enumerate(parts) if i % 2 == 0]
                line.seps = [p for i, p in enumerate(parts) if i % 2 == 1]
            self.lines.append(line)

    def line_units(self) -> list[tuple[tuple, str]]:
        return [(("L", i), ln.body) for i, ln in enumerate(self.lines) if ln.translate]

    def sentence_units(self, line_ids: Optional[set] = None) -> list[tuple[tuple, str]]:
        out = []
        for i, ln in enumerate(self.lines):
            if ln.translate and (line_ids is None or i in line_ids):
                out += [(("S", i, j), s) for j, s in enumerate(ln.sentences) if s.strip()]
        return out

    @property
    def unit_count(self) -> int:
        return sum(1 for ln in self.lines if ln.translate)

    def assemble(self, done: dict, target: str) -> tuple[str, int]:
        """Return (text, number_of_untranslated_lines)."""
        missing = 0
        out_lines = []
        for i, ln in enumerate(self.lines):
            if not ln.translate:
                out_lines.append(ln.prefix + ln.body + ln.suffix)
                continue
            if ("L", i) in done:
                out_lines.append(ln.prefix + done[("L", i)] + ln.suffix)
                continue
            pieces, ok = [], True
            for j, s in enumerate(ln.sentences):
                if ("S", i, j) in done:
                    pieces.append(done[("S", i, j)])
                else:
                    pieces.append(s)
                    ok = ok and not s.strip()
                if j < len(ln.seps):
                    sep = ln.seps[j]
                    pieces.append("" if target in NO_SPACE_TARGETS and not sep.strip("\n ") else sep)
            if not ok:
                missing += 1
            out_lines.append(ln.prefix + "".join(pieces) + ln.suffix)
        return "\n".join(out_lines), missing


# ============================================================
# Providers
# ============================================================


class Provider:
    name = "base"
    granularity = "sentence"     # "sentence" or "line"
    online = False

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def title(self) -> str:
        return ENGINE_TITLES.get(self.name, self.name)

    @property
    def cache_id(self) -> str:
        return self.name

    def status(self) -> tuple[bool, str]:
        return True, "ready"

    def supports(self, src: str, tgt: str) -> tuple[bool, str]:
        return True, ""

    def translate_batch(self, texts: list[str], src: str, tgt: str, hint: str = "") -> list[str]:
        raise NotImplementedError


def _missing(*modules: str) -> list[str]:
    return [m for m in modules if importlib.util.find_spec(m) is None]


class HFProvider(Provider):
    """Hugging Face seq2seq models: NLLB-200 (one model, 200 languages) or Marian per pair."""

    name = "hf"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self.model_name = settings.hf_translation_model
        self._nllb = None
        self._marian: "OrderedDict[str, tuple]" = OrderedDict()
        self._lock = threading.Lock()

    @property
    def is_nllb(self) -> bool:
        return "nllb" in self.model_name.lower()

    @property
    def title(self) -> str:
        return f"Hugging Face {self.model_name.split('/')[-1] if self.is_nllb else 'Marian opus-mt'} (offline)"

    @property
    def cache_id(self) -> str:
        return f"hf:{self.model_name}"

    def status(self):
        missing = _missing("transformers", "torch")
        if missing:
            return False, (f"not installed ({', '.join(missing)}); "
                           "pip install -r requirements-ml.txt")
        return True, f"ready ({self.model_name})"

    def supports(self, src, tgt):
        a, b = langcodes.get(src), langcodes.get(tgt)
        key = "nllb" if self.is_nllb else "marian"
        for lab, lang in ((src, a), (tgt, b)):
            if lang is None or getattr(lang, key) is None:
                return False, f"{langcodes.name_of(lab)} is not covered by {self.title}"
        return True, ""

    def _device(self):
        dev = self.settings.hf_device.lower()
        if dev in ("cuda", "gpu", "0"):
            return 0
        return -1

    def _load_nllb(self):
        if self._nllb is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            if self._device() == 0:
                model = model.to("cuda")
            model.eval()
            self._nllb = (tok, model)
        return self._nllb

    def _load_marian(self, s: str, t: str):
        name = f"Helsinki-NLP/opus-mt-{s}-{t}"
        if name not in self._marian:
            from transformers import MarianMTModel, MarianTokenizer

            self._marian[name] = (MarianTokenizer.from_pretrained(name),
                                  MarianMTModel.from_pretrained(name).eval())
            while len(self._marian) > 4:
                self._marian.popitem(last=False)
        return self._marian[name]

    @staticmethod
    def _generate(tok, model, texts, **gen):
        import torch

        out = []
        for i in range(0, len(texts), 8):
            batch = texts[i:i + 8]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=400)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            longest = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                ids = model.generate(**enc, num_beams=4, max_new_tokens=min(512, longest * 2 + 16), **gen)
            out += tok.batch_decode(ids, skip_special_tokens=True)
        return out

    def translate_batch(self, texts, src, tgt, hint=""):
        ok, why = self.status()
        if not ok:
            raise BackendUnavailable(why)
        try:
            with self._lock:
                if self.is_nllb:
                    tok, model = self._load_nllb()
                    tok.src_lang = langcodes.get(src).nllb
                    bos = tok.convert_tokens_to_ids(langcodes.get(tgt).nllb)
                    return self._generate(tok, model, texts, forced_bos_token_id=bos)
                s, t = langcodes.get(src).marian, langcodes.get(tgt).marian
                try:
                    tok, model = self._load_marian(s, t)
                    return self._generate(tok, model, texts)
                except OSError:
                    if "en" in (s, t):
                        raise
                    tok, model = self._load_marian(s, "en")       # pivot through English
                    mid = self._generate(tok, model, texts)
                    tok, model = self._load_marian("en", t)
                    return self._generate(tok, model, mid)
        except (BackendUnavailable, ProviderError):
            raise
        except Exception as exc:
            raise ProviderError(f"{self.title} failed: {type(exc).__name__}: {exc}", provider=self.name) from exc


class LLMProvider(Provider):
    name = "llm"
    granularity = "line"

    def __init__(self, settings: Settings, client=None):
        super().__init__(settings)
        self._client = client
        self.online = settings.llm_provider != "ollama"

    @property
    def client(self):
        if self._client is None:
            from .llm import LLMClient

            self._client = LLMClient(self.settings)
        return self._client

    @property
    def title(self) -> str:
        return f"LLM ({self.client.label})"

    @property
    def cache_id(self) -> str:
        return f"llm:{self.settings.llm_provider}:{self.settings.llm_model}"

    def status(self):
        if not self.client.available:
            return False, self.client.describe_unavailable()
        return True, f"ready ({self.client.label})"

    def supports(self, src, tgt):
        return True, ""

    @staticmethod
    def _lang_desc(label: str) -> str:
        if label == "hinglish":
            return "Hinglish (Hindi and English mixed in one sentence, Hindi written in Latin letters)"
        if label == "hin_rom":
            return "Hindi written in Latin letters (romanised Hindi)"
        return langcodes.name_of(label)

    def translate_batch(self, texts, src, tgt, hint=""):
        system = (
            "You are a professional translator. Translate each segment faithfully and naturally. "
            "Keep names, numbers, URLs, emails, emojis and placeholders unchanged. Do not add "
            "explanations, notes, quotes or romanisation. Return ONLY a JSON array of strings, one "
            "translated string per input segment, in the same order."
        )
        if tgt == "hinglish":
            system += " Write the output in natural Hinglish using Latin letters, the way Indians text."
        payload = {
            "source_language": self._lang_desc(src),
            "target_language": self._lang_desc(tgt),
            "note": hint or None,
            "segments": texts,
        }
        reply = self.client.complete(system, json.dumps(payload, ensure_ascii=False),
                                     temperature=0.2, max_tokens=min(4000, 200 + 3 * sum(map(len, texts))))
        parsed = _parse_json_list(reply)
        if parsed is not None and len(parsed) == len(texts):
            return [str(x) for x in parsed]
        if len(texts) == 1:
            return [_strip_wrappers(reply)]
        raise ProviderError(
            f"The LLM returned {('%d segments' % len(parsed)) if parsed else 'unparseable output'} "
            f"for {len(texts)} input segments.", provider=self.name)


def _parse_json_list(reply: str):
    text = reply.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


def _strip_wrappers(reply: str) -> str:
    text = re.sub(r"^```\w*\s*|\s*```$", "", reply.strip())
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'“”":
        text = text[1:-1]
    data = _parse_json_list(text)
    if data and len(data) == 1:
        return str(data[0])
    return text.strip()


class ArgosProvider(Provider):
    name = "argos"

    def status(self):
        if _missing("argostranslate"):
            return False, "not installed (pip install argostranslate)"
        try:
            import argostranslate.package as ap

            if not ap.get_installed_packages():
                return False, "no language packages installed (python scripts/install_argos.py en hi)"
        except Exception as exc:
            return False, f"unusable: {exc}"
        return True, "ready"

    def _pair(self, src, tgt):
        import argostranslate.translate as at

        s, t = langcodes.get(src).iso1, langcodes.get(tgt).iso1
        langs = {lang.code: lang for lang in at.get_installed_languages()}
        a, b = langs.get((s or "").split("-")[0]), langs.get((t or "").split("-")[0])
        return a.get_translation(b) if a and b else None

    def supports(self, src, tgt):
        try:
            if self._pair(src, tgt) is None:
                return False, f"no installed Argos package for {langcodes.name_of(src)} -> {langcodes.name_of(tgt)}"
        except Exception as exc:
            return False, str(exc)
        return True, ""

    def translate_batch(self, texts, src, tgt, hint=""):
        try:
            tr = self._pair(src, tgt)
            return [tr.translate(t) for t in texts]
        except Exception as exc:
            raise ProviderError(f"Argos failed: {exc}", provider=self.name) from exc


class GoogleProvider(Provider):
    name = "google"
    online = True

    def status(self):
        if self.settings.offline:
            return False, "disabled by LINGUASCOPE_OFFLINE"
        if _missing("deep_translator"):
            return False, "not installed (pip install deep-translator)"
        return True, "ready (needs internet)"

    def supports(self, src, tgt):
        a, b = langcodes.get(src), langcodes.get(tgt)
        if not a or not a.iso1:
            return False, f"{langcodes.name_of(src)} has no Google code"
        if not b or not b.iso1 or tgt in ("hinglish", "hin_rom"):
            return False, f"{langcodes.name_of(tgt)} is not a Google target"
        return True, ""

    def translate_batch(self, texts, src, tgt, hint=""):
        try:
            from deep_translator import GoogleTranslator

            gt = GoogleTranslator(source=langcodes.get(src).iso1, target=langcodes.get(tgt).iso1)
            out = [gt.translate(t) for t in texts]
        except Exception as exc:
            raise ProviderError(f"Google (deep-translator) failed: {type(exc).__name__}: {exc}",
                                provider=self.name) from exc
        if any(o is None for o in out):
            raise ProviderError("Google returned an empty translation.", provider=self.name)
        return out


# ============================================================
# Translation memory (the project's original offline engine)
# ============================================================


class TranslationMemory:
    """Nearest-neighbour lookup over data/parallel_corpus.csv (lazy, thread-safe)."""

    def __init__(self):
        self._tm = None
        self._lock = threading.Lock()
        self.error: Optional[str] = None

    def _get(self):
        if self._tm is None:
            with self._lock:
                if self._tm is None:
                    from translator import Translator

                    self._tm = Translator()
        return self._tm

    def available(self) -> bool:
        try:
            self._get()
            return True
        except Exception as exc:
            self.error = str(exc)
            return False

    def supports(self, src, tgt) -> bool:
        if not self.available():
            return False
        tm = self._get()
        return tm.supports(src) and tm.supports(tgt)

    def lookup(self, text: str, src: str, tgt: str) -> tuple[Optional[str], float, Optional[str]]:
        """Return (translation, similarity, matched_source_sentence)."""
        tm = self._get()
        if src == tgt:
            return text, 1.0, text
        if src == "eng":
            idx = tm._eng(tgt)
            i, sim = idx.query(text)[0]
            return idx.answers[i], sim, idx.sentences[i]
        idx = tm._src(src)
        i, s1 = idx.query(text)[0]
        english, matched = idx.answers[i], idx.sentences[i]
        if tgt == "eng":
            return english, s1, matched
        out, s2 = tm.from_english(english, tgt)
        return out, s1 * s2, matched

    def gloss(self, text: str, src: str) -> Optional[dict]:
        if not self.supports(src, "eng"):
            return None
        return self._get().gloss(text, src)


# ============================================================
# Service
# ============================================================


class TranslationService:
    def __init__(self, settings: Optional[Settings] = None, providers: Optional[dict] = None,
                 memory: Optional[TranslationMemory] = None):
        self.settings = settings or get_settings()
        self.memory = memory or TranslationMemory()
        self.providers: dict[str, Provider] = providers if providers is not None else {
            "llm": LLMProvider(self.settings),
            "hf": HFProvider(self.settings),
            "argos": ArgosProvider(self.settings),
            "google": GoogleProvider(self.settings),
        }
        self._cache: "OrderedDict[tuple, str]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_size = 4096

    # ------------------------------------------------------------------
    def provider_status(self) -> list[dict]:
        rows = [{"name": "memory", "title": ENGINE_TITLES["memory"],
                 "available": self.memory.available(),
                 "detail": "88k aligned sentence pairs" if self.memory.available() else (self.memory.error or "missing")}]
        for name in self.settings.translation_providers:
            if name in self.providers:
                ok, why = self.providers[name].status()
                rows.append({"name": name, "title": self.providers[name].title, "available": ok, "detail": why})
        rows.append({"name": "gloss", "title": ENGINE_TITLES["gloss"], "available": self.memory.available(),
                     "detail": "last resort, into English only"})
        return rows

    def engines_ready(self) -> list[str]:
        return [r["name"] for r in self.provider_status()
                if r["available"] and r["name"] not in ("memory", "gloss")]

    def clear_cache(self):
        with self._cache_lock:
            self._cache.clear()

    # ------------------------------------------------------------------
    def translate(self, text: str | TranslationRequest | None = None, *, source: str = "auto",
                  target: str = "eng", providers: Optional[list[str]] = None,
                  memory_threshold: Optional[float] = None, allow_gloss: bool = True) -> TranslationResult:
        started = time.perf_counter()
        if isinstance(text, TranslationRequest):
            req = text
        else:
            try:
                req = TranslationRequest(text=text if isinstance(text, str) else "", source=source or "auto",
                                         target=target, providers=providers,
                                         memory_threshold=memory_threshold, allow_gloss=allow_gloss)
            except Exception as exc:
                raise InputError("Please enter some text to translate.") from exc

        tgt = langcodes.resolve(req.target)
        if not tgt or tgt == "auto":
            raise InputError(f"Unknown target language: {req.target!r}")

        detected: Optional[LanguageInfo] = None
        src = langcodes.resolve(req.source) if req.source else "auto"
        notes = []
        if src is None:
            raise InputError(f"Unknown source language: {req.source!r}")
        if src == "auto":
            from .lid_service import get_lid_service

            detected = get_lid_service().detect(req.text)
            src = detected.code
            if src == "und":
                return self._result(req, None, "failed", "Could not detect the source language. "
                                    "Please choose it manually.", src, tgt, detected, started)
            if not detected.reliable:
                notes.append(f"Source detected as {detected.name} with low confidence; "
                             "pick the source language manually if this is wrong.")

        result = self._translate(req, src, tgt, detected, notes)
        result.latency_ms = int((time.perf_counter() - started) * 1000)
        log.info("translation.done", source=src, target=tgt, status=result.status,
                 provider=result.provider, latency_ms=result.latency_ms, chars=len(req.text))
        return result

    # ------------------------------------------------------------------
    def _result(self, req, text, status, message, src, tgt, detected, started=None, **kw) -> TranslationResult:
        res = TranslationResult(
            text=text, status=status, message=message, source=src, source_name=langcodes.name_of(src),
            target=tgt, target_name=langcodes.name_of(tgt), detected=detected,
            is_code_mixed=bool(detected and detected.is_code_mixed) or src == "hinglish", **kw)
        if started is not None:
            res.latency_ms = int((time.perf_counter() - started) * 1000)
        return res

    def _order(self, req) -> list[str]:
        order = [p.lower() for p in (req.providers or self.settings.translation_providers)]
        return [p for p in dict.fromkeys(order)]

    def _translate(self, req, src, tgt, detected, notes) -> TranslationResult:
        text = req.text
        attempts: list[TranslationAttempt] = []
        order = self._order(req)
        same = src == tgt or (src in ("hin_rom", "hinglish") and tgt == src)
        if same:
            return self._result(req, text, "identity",
                                f"The text is already in {langcodes.name_of(tgt)}.", src, tgt, detected)

        code_mixed = src in ("hinglish", "hin_rom")
        prepared, prep_info = None, {}
        engine_src = src
        if code_mixed:
            from .hinglish_translit import get_transliterator
            from .lid_service import get_lid_service

            prepared, prep_info = get_transliterator().convert(text, get_lid_service().word_tags(text))
            engine_src = "hin"
            if tgt == "hin" and src == "hin_rom":
                return self._result(req, prepared, "ok", "Romanised Hindi converted to Devanagari.",
                                    src, tgt, detected, provider="transliteration",
                                    method="Hinglish lexicon + ITRANS", prepared_source=prepared,
                                    segments=Document(text).unit_count)

        doc_original = Document(text)
        doc_engine = Document(prepared) if prepared else doc_original
        done: dict = {}
        used: list[str] = []
        confidence: Optional[float] = None
        threshold = req.memory_threshold if req.memory_threshold is not None else self.settings.memory_min_similarity
        near_matches: dict = {}

        # ---- 1. translation memory -------------------------------------
        if "memory" in order and not code_mixed:
            if self.memory.supports(src, tgt):
                t0 = time.perf_counter()
                sims = []
                for key, body in doc_original.line_units():
                    out, sim, matched = self.memory.lookup(body, src, tgt)
                    if out is not None and sim >= threshold:
                        done[key] = out
                        sims.append(sim)
                    elif out is not None:
                        near_matches[key] = (out, sim, matched)
                ms = int((time.perf_counter() - t0) * 1000)
                if sims:
                    used.append("memory")
                    confidence = min(sims)
                    attempts.append(TranslationAttempt(provider="memory", status="ok", latency_ms=ms,
                                                       detail=f"{len(sims)} line(s) matched (similarity >= {threshold:.2f})"))
                else:
                    best = max((v[1] for v in near_matches.values()), default=0.0)
                    attempts.append(TranslationAttempt(provider="memory", status="low_confidence", latency_ms=ms,
                                                       detail=f"closest known sentence {best:.0%} similar (needs {threshold:.0%})"))
            else:
                attempts.append(TranslationAttempt(provider="memory", status="unsupported",
                                                   detail=self.memory.error or "pair not in the parallel corpus"))

        # ---- 2. engines ---------------------------------------------------
        pending = {k[1] for k, _ in doc_original.line_units() if k not in done}
        any_available = False
        if pending:
            for name in order:
                if name in ("memory", "gloss") or name not in self.providers:
                    continue
                prov = self.providers[name]
                ok, why = prov.status()
                if not ok:
                    attempts.append(TranslationAttempt(provider=name, status="skipped", detail=why))
                    continue
                any_available = True
                p_src = src if (code_mixed and name == "llm") else engine_src
                if code_mixed and tgt == "hin" and name != "llm":
                    attempts.append(TranslationAttempt(provider=name, status="unsupported",
                                                       detail="Hinglish \u2192 Hindi needs an LLM; showing transliteration"))
                    continue
                sup, why = prov.supports(p_src, tgt)
                if not sup:
                    attempts.append(TranslationAttempt(provider=name, status="unsupported", detail=why))
                    continue
                doc = doc_original if (name == "llm" or not code_mixed) else doc_engine
                units = ([u for u in doc.line_units() if u[0][1] in pending] if prov.granularity == "line"
                         else doc.sentence_units(pending))
                hint = ("Code-mixed Hindi-English (Hinglish) input." if code_mixed and name == "llm" else "")
                t0 = time.perf_counter()
                try:
                    outs = self._run_cached(prov, [u[1] for u in units], p_src, tgt, hint)
                except (ProviderError, BackendUnavailable) as exc:
                    attempts.append(TranslationAttempt(provider=name, status="failed", detail=str(exc),
                                                       latency_ms=int((time.perf_counter() - t0) * 1000)))
                    log.warning("translation.provider_failed", provider=name, error=str(exc))
                    continue
                for (key, _), out in zip(units, outs):
                    done[key] = out.strip()
                attempts.append(TranslationAttempt(provider=name, status="ok", detail=prov.title,
                                                   latency_ms=int((time.perf_counter() - t0) * 1000)))
                used.append(name)
                confidence = None          # neural engines give no calibrated score
                pending = set()
                break

        # ---- 3. clearly-labelled last resorts ----------------------------
        status, message = "ok", ""
        method_parts = [self._title(u) for u in used]
        if pending:
            fallback_thr = min(self.settings.memory_fallback_similarity,
                               req.memory_threshold if req.memory_threshold is not None else 1.0)
            near_used = []
            for key, (out, sim, matched) in near_matches.items():
                if key[1] in pending and sim >= fallback_thr:
                    done[key] = out
                    near_used.append((matched, sim))
                    pending.discard(key[1])
            if near_used:
                used.append("memory")
                confidence = min(s for _, s in near_used)
                method_parts.append("closest known sentence")
                status = "partial"
                m, s = near_used[0]
                message = (f"No engine translated this, so the translation of the closest known sentence "
                           f"is shown (“{m}”, {s:.0%} similar). It may not match your text exactly.")
        if pending and req.allow_gloss and "gloss" in order and tgt == "eng" and not code_mixed:
            glossed = 0
            for i in sorted(pending):
                g = self.memory.gloss(doc_original.lines[i].body, src)
                if g and g.get("text"):
                    done[("L", i)] = g["text"]
                    glossed += 1
                    confidence = g.get("confidence")
            if glossed:
                pending -= {i for i in list(pending) if ("L", i) in done}
                used.append("gloss")
                method_parts.append("word gloss")
                attempts.append(TranslationAttempt(provider="gloss", status="ok",
                                                   detail=f"{glossed} line(s) glossed word by word"))
                status = "partial"
                message = ("No full-sentence engine is available, so this is a word-by-word gloss "
                           "(unknown words in [brackets]). " + _setup_hint())

        doc = doc_original
        out_text, missing = doc.assemble(done, tgt)
        segments = doc_original.unit_count

        if not used and code_mixed and tgt == "hin" and prepared:
            return self._result(req, prepared, "partial",
                                "Romanised Hindi words were converted to Devanagari; English words were kept "
                                "(configure an LLM for a full Hindi rewrite).", src, tgt, detected,
                                provider="transliteration", method="Hinglish lexicon + ITRANS",
                                attempts=attempts, prepared_source=prepared, segments=segments)
        if not used:
            unsupported_only = any_available and all(a.status in ("unsupported", "skipped", "low_confidence")
                                                     for a in attempts)
            failed = [a for a in attempts if a.status == "failed"]
            if failed:
                msg = "Translation failed: " + "; ".join(f"{a.provider}: {a.detail}" for a in failed)
                st = "failed"
            elif unsupported_only:
                msg = (f"{langcodes.name_of(src)} → {langcodes.name_of(tgt)} is not supported by the "
                       f"available engines.")
                st = "unsupported"
            else:
                msg = "No translation engine is available for unseen sentences. " + _setup_hint()
                st = "failed"
            if notes:
                msg += " " + " ".join(notes)
            return self._result(req, None, st, msg, src, tgt, detected, attempts=attempts,
                                prepared_source=prepared, segments=segments,
                                method=" + ".join(method_parts) or "none")

        if missing:
            status = "partial"
            message = (message + " " if message else "") + \
                f"{missing} of {segments} line(s) could not be translated and are shown unchanged."
        if status == "ok":
            message = f"Translated with {' + '.join(method_parts)}."
            if code_mixed:
                message += " Input recognised as Hinglish (code-mixed)."
        if notes:
            message += " " + " ".join(notes)
        return self._result(req, out_text, status, message.strip(), src, tgt, detected,
                            provider=used[0] if len(set(used)) == 1 else "+".join(dict.fromkeys(used)),
                            method=" + ".join(dict.fromkeys(method_parts)), confidence=confidence,
                            attempts=attempts, prepared_source=prepared, segments=segments)

    def _title(self, name):
        if name in self.providers:
            return self.providers[name].title
        return ENGINE_TITLES.get(name, name)

    # ------------------------------------------------------------------
    def _run_cached(self, prov: Provider, texts: list[str], src: str, tgt: str, hint: str) -> list[str]:
        """Translate, reusing earlier SUCCESSFUL results for identical segments only."""
        keys = [(prov.cache_id, src, tgt, t) for t in texts]
        with self._cache_lock:
            cached = {k: self._cache[k] for k in keys if k in self._cache}
        todo = [t for k, t in zip(keys, texts) if k not in cached]
        fresh: dict = {}
        if todo:
            outs = prov.translate_batch(todo, src, tgt, hint=hint)
            if len(outs) != len(todo):
                raise ProviderError(f"{prov.title} returned {len(outs)} results for {len(todo)} inputs.",
                                    provider=prov.name)
            if any(not (o or "").strip() for o in outs):
                raise ProviderError(f"{prov.title} returned an empty translation.", provider=prov.name)
            fresh = {(prov.cache_id, src, tgt, t): o for t, o in zip(todo, outs)}
            with self._cache_lock:
                self._cache.update(fresh)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return [cached.get(k) or fresh[k] for k in keys]


def _setup_hint() -> str:
    return ("Enable a full-sentence engine: pip install deep-translator (online), "
            "pip install -r requirements-ml.txt (offline NLLB), or set LLM_PROVIDER in .env.")


_service: Optional[TranslationService] = None
_service_lock = threading.Lock()


def get_translation_service() -> TranslationService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = TranslationService()
    return _service


def _reset_singletons():
    global _service
    _service = None
