"""HTTP API (stdlib + FastAPI), CLI, LLM client wire formats, LID service and config."""

import io
import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

import api_server
import linguascope_cli
from linguascope_core import config as cfg
from linguascope_core.errors import ProviderError
from linguascope_core.llm import ANTHROPIC_VERSION, LLMClient


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), api_server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read()), r.headers.get("X-Request-ID")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers.get("X-Request-ID")


def test_status_and_languages(server):
    code, body, rid = call(server, "/status")
    assert code == 200 and rid
    assert body["language_id"]["available"] and "providers" in body["translation"]
    code, body, _ = call(server, "/languages")
    assert code == 200 and len(body["languages"]) >= 90


def test_otp_message_sentiment_write_endpoints(server):
    code, body, _ = call(server, "/otp", {"text": "482910 is your Amazon verification code"})
    assert code == 200 and body["primary"] == "482910"
    code, body, _ = call(server, "/message", {"text": "Paytm: 902341 is your login OTP. Valid for 10 mins."})
    assert code == 200 and body["otp"]["primary"] == "902341" and body["category"] == "Authentication (OTP)"
    code, body, _ = call(server, "/sentiment", {"text": "good at first, terrible now"})
    assert code == 200 and body["label"] == "Negative" and body["signals"]
    code, body, _ = call(server, "/write", {"text": "hey send me the notes asap", "mode": "rewrite",
                                            "tone": "polite", "backend": "local"})
    assert code == 200 and body["output"] and body["fingerprint"]


def test_translate_endpoint_reports_status(server):
    code, body, _ = call(server, "/translate", {"text": "Bonjour", "target": "English", "providers": ["memory"]})
    assert code == 200 and body["status"] in ("ok", "partial", "failed") and "attempts" in body


def test_api_errors(server):
    assert call(server, "/write", {"text": "", "mode": "rewrite"})[0] == 400
    assert call(server, "/write", {"text": "hi", "mode": "poem"})[0] == 400
    assert call(server, "/write", {"text": "hi", "backend": "llm"})[0] == 503      # no LLM configured
    assert call(server, "/translate", {"text": "hi", "target": "Klingon"})[0] == 400
    assert call(server, "/nope", {"text": "x"})[0] == 404


def test_fastapi_app_matches_stdlib_routes():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    client = TestClient(api_server.create_app())
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/otp", json={"text": "Your code is 482910"})
    assert r.status_code == 200 and r.json()["primary"] == "482910"
    assert client.post("/write", json={"text": "", "mode": "rewrite"}).status_code == 400


def test_cli_commands(capsys):
    assert linguascope_cli.main(["otp", "Use", "G-482910", "to", "verify", "your", "Google", "account"]) == 0
    assert "482910" in capsys.readouterr().out
    assert linguascope_cli.main(["sentiment", "--json", "I", "love", "this"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "Positive"
    assert linguascope_cli.main(["write", "--backend", "local", "--variations", "3", "--mode", "rewrite",
                                 "i", "cant", "come", "tomorow,", "send", "me", "the", "notes"]) == 0
    out = capsys.readouterr().out
    versions = [v.strip() for v in out.split("=====") if v.strip() and not v.strip().startswith("Variation")]
    assert len(versions) == 3 and len(set(versions)) == 3
    assert linguascope_cli.main(["message", "Rs 500 debited from A/c XX1234"]) == 0
    assert linguascope_cli.main(["status"]) == 0
    assert "Translation" in capsys.readouterr().out
    assert linguascope_cli.main(["write", "--backend", "llm", "hello"]) == 3        # clear error, not a crash


# ---------------------------------------------------------------- LLM client wire formats
class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_openai_compatible_request(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        return _Resp(json.dumps({"choices": [{"message": {"content": "Bonjour"}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    s = cfg.Settings(llm_provider="openai", llm_api_key="sk-test", llm_model="some-model",
                     llm_base_url="https://api.example.com/v1")
    assert LLMClient(s).complete("sys", "hello", temperature=0.4, seed=3) == "Bonjour"
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sk-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert seen["body"]["temperature"] == 0.4 and seen["body"]["seed"] == 3


def test_anthropic_request_has_version_header_and_no_temperature(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        return _Resp(json.dumps({"content": [{"type": "text", "text": "Hola"}], "stop_reason": "end_turn"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    s = cfg.Settings(llm_provider="anthropic", llm_api_key="key", llm_model="claude-haiku-5-5",
                     llm_base_url="https://api.anthropic.com")
    assert LLMClient(s).complete("sys", "hello", temperature=0.9) == "Hola"
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["Anthropic-version"] == ANTHROPIC_VERSION
    assert seen["headers"]["X-api-key"] == "key"
    assert "temperature" not in seen["body"] and seen["body"]["system"] == "sys"


def test_llm_http_error_is_a_readable_provider_error(monkeypatch):
    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {},
                                     io.BytesIO(b'{"error": {"message": "invalid x-api-key"}}'))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    s = cfg.Settings(llm_provider="openai", llm_api_key="bad", llm_model="m", llm_base_url="https://x/v1")
    with pytest.raises(ProviderError, match="401.*invalid x-api-key"):
        LLMClient(s).complete("s", "u")


def test_llm_configuration_rules():
    assert not cfg.Settings().llm_configured
    assert cfg.Settings(llm_provider="ollama", llm_model="llama3.2").llm_configured
    assert not cfg.Settings(llm_provider="openai", llm_model="m").llm_configured          # no key
    assert not cfg.Settings(llm_provider="openai", llm_model="m", llm_api_key="k", offline=True).llm_configured


def test_env_file_loader(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nLLM_PROVIDER=ollama\nLLM_MODEL="llama3.2"  # inline\nexport LOG_LEVEL=debug\n')
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LOG_LEVEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LINGUASCOPE_ENV_FILE", str(env))
    try:
        s = cfg.reload_settings()
        assert s.llm_provider == "ollama" and s.llm_model == "llama3.2" and s.log_level == "DEBUG"
        assert s.llm_base_url == "http://localhost:11434/v1" and s.llm_configured
    finally:
        for k in ("LLM_PROVIDER", "LLM_MODEL", "LOG_LEVEL"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("LINGUASCOPE_ENV_FILE", "tests/no_such.env")
        cfg.reload_settings()


# ---------------------------------------------------------------- language identification service
@pytest.mark.parametrize("text,code", [
    ("Je voudrais un café, s'il vous plaît.", "fra"),
    ("Kal meeting 5 baje hai, please time pe aana", "hinglish"),
    ("khana bahut accha tha yaar", "hin_rom"),
    ("मुझे आज बाज़ार जाना है।", "hin"),
    ("Where is the nearest railway station?", "eng"),
])
def test_lid_service(text, code):
    from linguascope_core.lid_service import get_lid_service

    info = get_lid_service().detect(text)
    assert info.code == code and info.method


def test_lid_fallback_without_model():
    from linguascope_core.lid_service import LIDService

    svc = LIDService()
    svc._model_ok, svc._model_error = False, "simulated missing model"
    assert svc.detect("Bhai mujhe kal tak notes bhej do yaar").code in ("hinglish", "hin_rom")
    assert svc.detect("नमस्ते दुनिया").code == "hin"
    assert "fallback" in svc.detect("Bonjour tout le monde, comment allez-vous aujourd'hui ?").method
