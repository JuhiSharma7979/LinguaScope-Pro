import json
import threading
import urllib.request
from http.server import HTTPServer

import pytest

import api_server
import linguascope_cli
from linguascope import detect_language


def test_assurance_levels_are_ordered():
    std = detect_language("Bonjour tout le monde, comment allez-vous ?", "standard")
    assert std["reliable"] and std["language"] == "French"
    assert detect_language("Hola", "maximum")["reliable"] is False
    with pytest.raises(ValueError):
        detect_language("Hello", "extreme")


def test_cli_detect_and_json(capsys):
    assert linguascope_cli.main(["detect", "Guten", "Morgen,", "wie", "geht", "es", "dir", "heute?"]) == 0
    assert "German" in capsys.readouterr().out
    linguascope_cli.main(["detect", "--json", "Where is the railway station please?"])
    assert json.loads(capsys.readouterr().out)["language"] == "English"


def test_cli_languages_lists_many(capsys):
    linguascope_cli.main(["languages"])
    names = capsys.readouterr().out.split("\n")
    assert len(names) >= 100 and "Bhojpuri" in names


def test_api_endpoints():
    srv = HTTPServer(("127.0.0.1", 0), api_server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert json.loads(urllib.request.urlopen(base + "/health").read())["status"] == "ok"
    code, body = post("/detect", {"text": "Where is the railway station please?"})
    assert code == 200 and body["language"] == "English" and body["reliable"]
    code, body = post("/analyze", {"text": "Kal meeting 5 baje hai, please time pe aana"})
    assert code == 200 and body["code_mixed"]["is_code_mixed"]
    assert post("/detect", {"text": ""})[0] == 400
    assert post("/detect", {"text": "Hi", "assurance": "x"})[0] == 400
    srv.shutdown()
