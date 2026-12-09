"""
LinguaScope Pro HTTP API.

Two ways to run the SAME routes (one shared handler, no duplicated logic):

    python api_server.py --port 8000              # standard library only, zero extra installs
    python api_server.py --port 8000 --fastapi    # FastAPI + uvicorn, interactive docs at /docs
    uvicorn api_server:app --port 8000            # same as above

Routes
    GET  /health                          liveness
    GET  /status                          which backends are configured / usable
    GET  /languages                       translation target languages
    POST /detect     {text, assurance}    language identification (legacy shape)
    POST /analyze    {text, assurance}    language + word-level code-switching (legacy shape)
    POST /translate  {text, source?, target, providers?, memory_threshold?}
    POST /message    {text}               message intelligence (OTP, facts, sender, risk ...)
    POST /otp        {text}               verification codes only
    POST /sentiment  {text}               sentiment with confidence and signals
    POST /write      {text, mode, tone, length, target_language, custom_instructions,
                      recipient, sender_name, variation_seed, avoid, backend}

Errors: 400 invalid input, 404 unknown route, 502 a provider failed,
503 a backend is not configured, 500 anything unexpected. Every response
carries an X-Request-ID header that also appears in the logs.
"""

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

from linguascope_core.errors import BackendUnavailable, InputError, LinguaScopeError, ProviderError
from linguascope_core.logs import get_logger

log = get_logger("api")


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "model_dump"):
        return _clean(obj.model_dump())
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _text(payload) -> str:
    text = (payload or {}).get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise InputError("'text' must be a non-empty string")
    return text


# ------------------------------------------------------------------
# Route implementations (shared by both servers)
# ------------------------------------------------------------------

def r_detect(p):
    from linguascope import detect_language

    return detect_language(_text(p), p.get("assurance", "standard"))


def r_analyze(p):
    from linguascope import analyze_text

    r = analyze_text(_text(p), p.get("assurance", "standard"))
    r["code_mixed"]["tokens"] = [(t, l) for t, l in r["code_mixed"]["tokens"]]
    return r


def r_translate(p):
    from linguascope_core.translation import get_translation_service

    return get_translation_service().translate(
        _text(p), source=p.get("source") or "auto", target=p.get("target", "English"),
        providers=p.get("providers"), memory_threshold=p.get("memory_threshold"),
        allow_gloss=p.get("allow_gloss", True))


def r_message(p):
    from linguascope_core.message_service import get_message_service

    return get_message_service().analyze(_text(p))


def r_otp(p):
    from linguascope_core.otp import extract_otp

    return extract_otp(_text(p))


def r_sentiment(p):
    from linguascope_core.sentiment import get_sentiment_service

    return get_sentiment_service().analyze(_text(p))


def r_write(p):
    from linguascope_core.schemas import WritingRequest
    from linguascope_core.writing import get_writing_service

    _text(p)
    try:
        req = WritingRequest(**{k: v for k, v in p.items() if k in WritingRequest.model_fields})
    except Exception as exc:
        raise InputError(str(exc).splitlines()[-1] if str(exc) else "invalid request") from exc
    return get_writing_service().generate(req)


POST_ROUTES = {
    "/detect": r_detect, "/analyze": r_analyze, "/translate": r_translate, "/message": r_message,
    "/otp": r_otp, "/sentiment": r_sentiment, "/write": r_write,
}


def r_status():
    from linguascope_core import system_status

    return system_status()


def r_languages():
    from linguascope_core.langcodes import target_choices

    return {"languages": [{"code": c, "name": n} for c, n in target_choices()]}


GET_ROUTES = {"/health": lambda: {"status": "ok"}, "/status": r_status, "/languages": r_languages}


def handle(path, payload):
    """POST dispatcher -> (status_code, json_body)."""
    fn = POST_ROUTES.get(path)
    if fn is None:
        return 404, {"error": "unknown endpoint"}
    try:
        return 200, _clean(fn(payload or {}))
    except (InputError, ValueError, TypeError) as exc:
        return 400, {"error": str(exc)}
    except BackendUnavailable as exc:
        return 503, {"error": str(exc), "code": exc.code}
    except ProviderError as exc:
        return 502, {"error": str(exc), "code": exc.code, "provider": exc.provider}
    except LinguaScopeError as exc:
        return 500, {"error": str(exc), "code": exc.code}
    except Exception as exc:  # never leak a stack trace to clients
        log.error("api.unhandled", path=path, error=repr(exc), exc_info=True)
        return 500, {"error": f"internal error: {type(exc).__name__}"}


def handle_get(path):
    fn = GET_ROUTES.get(path.split("?")[0])
    if fn is None:
        return 404, {"error": "unknown endpoint"}
    try:
        return 200, _clean(fn())
    except Exception as exc:
        log.error("api.unhandled", path=path, error=repr(exc), exc_info=True)
        return 500, {"error": f"internal error: {type(exc).__name__}"}


# ------------------------------------------------------------------
# Standard-library server
# ------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, request_id):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(data)

    def _finish(self, code, body, rid, started):
        self._send(code, body, rid)
        log.info("api.request", method=self.command, path=self.path, status=code, request_id=rid,
                 latency_ms=int((time.perf_counter() - started) * 1000))

    def do_GET(self):
        started, rid = time.perf_counter(), self.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        self._finish(*handle_get(self.path), rid, started)

    def do_POST(self):
        started, rid = time.perf_counter(), self.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError
        except Exception:
            return self._finish(400, {"error": "body must be a JSON object"}, rid, started)
        self._finish(*handle(self.path, payload), rid, started)

    def log_message(self, *a):
        pass


# ------------------------------------------------------------------
# FastAPI app (optional dependency)
# ------------------------------------------------------------------

def create_app():
    from typing import Optional

    from fastapi import Body, FastAPI
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    from linguascope_core import __version__
    from linguascope_core.schemas import WritingRequest

    api = FastAPI(title="LinguaScope Pro API", version=__version__,
                  description="Language ID, Hinglish-aware translation, message intelligence, "
                              "sentiment and writing assistance.")

    class TextIn(BaseModel):
        text: str
        assurance: str = "standard"

    class TranslateIn(BaseModel):
        text: str
        source: Optional[str] = "auto"
        target: str = "English"
        providers: Optional[list[str]] = None
        memory_threshold: Optional[float] = None
        allow_gloss: bool = True

    def respond(path, payload):
        code, body = handle(path, payload)
        return JSONResponse(body, status_code=code)

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/status")
    def status():
        return JSONResponse(*reversed(handle_get("/status")))

    @api.get("/languages")
    def languages():
        return JSONResponse(*reversed(handle_get("/languages")))

    for route in ("/detect", "/analyze", "/message", "/otp", "/sentiment"):
        def make(path):
            def endpoint(body: TextIn):
                return respond(path, body.model_dump())
            endpoint.__name__ = path.strip("/")
            return endpoint
        api.post(route)(make(route))

    @api.post("/translate")
    def translate(body: TranslateIn):
        return respond("/translate", body.model_dump())

    @api.post("/write")
    def write(body: dict = Body(..., examples=[WritingRequest(text="hey send me the notes asap").model_dump()])):
        return respond("/write", body)

    return api


try:  # `uvicorn api_server:app`
    app = create_app()
except Exception:  # fastapi not installed: the stdlib server still works
    app = None


def main(argv=None):
    ap = argparse.ArgumentParser(description="LinguaScope Pro API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fastapi", action="store_true", help="serve with FastAPI/uvicorn (docs at /docs)")
    a = ap.parse_args(argv)
    if a.fastapi:
        import uvicorn

        if app is None:
            raise SystemExit("FastAPI is not installed: pip install fastapi uvicorn")
        print(f"LinguaScope API (FastAPI) on http://{a.host}:{a.port}  docs: /docs")
        uvicorn.run(app, host=a.host, port=a.port)
        return
    print(f"LinguaScope API on http://{a.host}:{a.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

__all__ = ["Handler", "HTTPServer", "app", "create_app", "handle", "handle_get", "main"]
