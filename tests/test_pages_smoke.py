"""Launch every Streamlit page headlessly and make sure none crashes."""

import glob
import os

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [os.path.join(ROOT, "app.py")] + sorted(glob.glob(os.path.join(ROOT, "pages", "*.py")))


@pytest.mark.parametrize("path", FILES, ids=[os.path.basename(f) for f in FILES])
def test_page_runs_without_exception(path):
    app = AppTest.from_file(path, default_timeout=60).run()
    assert not app.exception, [e.value for e in app.exception]


def _click_first_primary(path, text_area_value):
    app = AppTest.from_file(path, default_timeout=60).run()
    app.text_area[0].set_value(text_area_value).run()
    next(b for b in app.button if b.label in ("Analyze message", "Check message")).click().run()
    return app


def test_message_intelligence_interaction():
    path = os.path.join(ROOT, "pages", "19_Message_Intelligence.py")
    app = _click_first_primary(path, "Please pay Rs. 500 by 5 pm tomorrow. Call 9876543210.")
    assert not app.exception
    assert any("Language" in m.label for m in app.metric)


def test_scam_shield_interaction():
    path = os.path.join(ROOT, "pages", "20_Scam_Shield.py")
    app = _click_first_primary(path, "URGENT your account is blocked, share OTP now http://sbi-kyc.xyz")
    assert not app.exception
    assert any(m.label == "Risk score" for m in app.metric)
