import pytest

from scam_shield import analyze_link, check_message, risk_level

BANK_SCAM = (
    "URGENT! Your SBI account will be blocked today. Complete KYC now: "
    "http://sbi-kyc-update123.xyz/login and share OTP to verify."
)
LOTTERY = (
    "Congratulations! You won a lottery of Rs 25,00,000. Pay Rs 2,000 "
    "processing fee to claim. Do not tell anyone."
)


def test_bank_scam_is_flagged():
    result = check_message(BANK_SCAM)
    assert result["level"] == "Likely scam"
    assert result["score"] >= 50
    assert any(r["rule"] == "secret_request" for r in result["reasons"])


def test_lottery_scam_is_flagged():
    assert check_message(LOTTERY)["level"] == "Likely scam"


def test_normal_message_is_safe():
    result = check_message("Hey, are we still meeting at 6 pm for dinner?")
    assert result["level"] == "Looks safe"
    assert result["score"] == 0


def test_official_link_not_flagged():
    result = analyze_link("https://www.amazon.in/orders")
    assert result["flags"] == []


def test_lookalike_brand_link_flagged():
    result = analyze_link("http://hdfc-bank-login.top")
    assert any("not the official" in f for f in result["flags"])


def test_shortener_and_ip_links():
    assert analyze_link("bit.ly/abc")["points"] > 0
    assert any("IP address" in f for f in analyze_link("http://192.168.4.5/login")["flags"])


def test_score_is_capped():
    assert check_message(BANK_SCAM + " " + LOTTERY + " install anydesk now")["score"] <= 100


def test_risk_levels():
    assert risk_level(0) == "Looks safe"
    assert risk_level(30) == "Suspicious"
    assert risk_level(80) == "Likely scam"


def test_remote_access_advice_first():
    result = check_message("Please install AnyDesk so we can fix your account")
    assert "Do not install" in result["advice"][0]


def test_input_validation():
    with pytest.raises(ValueError):
        check_message("")
    with pytest.raises(TypeError):
        check_message(None)
