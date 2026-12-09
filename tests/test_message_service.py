"""Structured message analysis: OTP, sender, category, actions, risk, replies."""

from linguascope_core.message_service import analyze_message, detect_sender, get_message_service


def test_otp_message_is_fully_structured():
    r = get_message_service().analyze(
        "HDFC Bank: OTP is 663201 for txn of INR 1,250.00 at FLIPKART on card ending 4432. "
        "Valid till 10:42. Do not share.")
    assert r.otp.primary == "663201"
    assert r.category == "Authentication (OTP)" and r.intent == "Verification code (OTP)"
    assert r.sender.name == "HDFC Bank"
    assert r.risk.level == "Looks safe"                     # genuine OTP warning is not a scam signal
    assert r.actions[0].priority == "High" and "663201" in r.actions[0].task
    assert r.replies[0]["label"] == "No reply needed"
    assert "663201" in r.summary
    assert "1,250" not in [c.code for c in r.otp.codes]


def test_scam_with_otp_request_is_flagged():
    r = get_message_service().analyze(
        "URGENT! Your SBI account will be blocked today. Complete KYC now: http://sbi-kyc-update123.xyz/login "
        "and share the OTP you receive to verify.")
    assert r.risk.level == "Likely scam" and r.risk.score >= 50
    assert any(x["rule"] == "secret_request" for x in r.risk.reasons)


def test_genuine_otp_with_do_not_share_is_not_suspicious():
    for text in ("482910 is your Amazon OTP. Do not share your OTP with anyone.",
                 "Aapka OTP 839201 hai. OTP kisi ke saath share na karein."):
        assert get_message_service().analyze(text).risk.score == 0


def test_college_notice_actions_and_facts():
    r = analyze_message("Hi all, please submit the DBMS assignment by 12 Oct 2026 at 5 pm. "
                        "Fee of Rs. 1,500 is due tomorrow. Contact 9876543210 or exam@college.edu.in.")
    assert r["category"] == "Education"
    assert r["otp"]["codes"] == []
    assert r["facts"]["amounts"] == ["Rs. 1,500"]
    assert any("submit" in a["task"].lower() for a in r["actions"])
    assert "by 12 Oct 2026" in " ".join(x["reply"] for x in r["replies"])


def test_sender_detection_variants():
    assert detect_sender("VM-HDFCBK: Rs 500 debited").name == "HDFC Bank"
    assert detect_sender("From: Priya Mehta <priya@x.com>\nHi").name == "Priya Mehta"
    assert detect_sender("Please review the draft.\n\nRegards,\nAnand Kumar").name == "Anand Kumar"


def test_hinglish_message_language_and_sentiment():
    r = get_message_service().analyze("Bhai kal ka meeting kab hai? Mujhe jaldi batao, paisa bhejna hai.")
    assert r.language["language"].startswith("Hinglish")
    assert r.sentiment_detail is not None


def test_transaction_alert_intent_and_reply():
    r = get_message_service().analyze("Rs 2,500 debited from A/c XX4432 on 05-11-26 at AMAZON. Avl bal Rs 18,230.55")
    assert r.intent == "Transaction alert" and r.category == "Banking & Finance"
    assert r.otp.codes == []
