"""OTP extraction on real-world SMS formats, and numbers that must NOT be read as codes."""

import pytest

from linguascope_core.otp import extract_otp, extract_references

POSITIVE = [
    ('Your code is 482910', ['482910']),
    ('482910 is your verification code for Amazon. Do not share it with anyone.', ['482910']),
    ('OTP: 7391. Valid for 10 min.', ['7391']),
    ('Use G-482910 to verify your Google account', ['482910']),
    ('Your one time password is 55-21-90', ['552190']),
    ('Aapka OTP 839201 hai. Kisi ke saath share na karein.', ['839201']),
    ('Dear customer, use 572839 as OTP for txn of Rs 2500.00 at Amazon on 12/11/2026. Not you? Call 18001234', ['572839']),
    ('Verification code\n\n384756\n\nThis code expires in 5 minutes.', ['384756']),
    ('Code: AB12CD to login to Instagram', ['AB12CD']),
    ('आपका ओटीपी 482913 है', ['482913']),
    ('आपका ओटीपी ४८२९१३ है। इसे किसी के साथ साझा न करें।', ['482913']),
    ('<#> 123456 is your Swiggy OTP. Please do not share it with anyone. abcDEF123xy', ['123456']),
    ("Your WhatsApp code: 482-910\nYou can also tap on this link to verify your phone: v.whatsapp.com/482910\nDon't share this code with others", ['482910']),
    ('FB-56231 is your Facebook confirmation code', ['56231']),
    ('Your OTP for order #8812734 is 4417. Valid for 15 minutes.', ['4417']),
    ('Paytm: 902341 is your login OTP. Valid for 10 mins. Never share OTP with anyone. -Paytm', ['902341']),
    ('HDFC Bank: OTP is 663201 for txn of INR 1,250.00 at FLIPKART on card ending 4432. Valid till 10:42. Do not share.', ['663201']),
    ('Tu código de verificación es 738201', ['738201']),
    ('Votre code de vérification est 551209', ['551209']),
    ('Ihr Bestätigungscode lautet 662013', ['662013']),
    ('Bhai OTP aaya hai 4829, jaldi bata', ['4829']),
    ('Your login code is\n739 104', ['739104']),
    ('Enter 8821 to confirm your Uber account', ['8821']),
    ("Your Microsoft account security code is 9031. If you didn't request it, ignore this.", ['9031']),
    ('Your Amazon OTP is 2024. Do not share it.', ['2024']),
    ('Login OTP 445566 for Zomato. Valid for 5 minutes.\nOrder ID: 5512089', ['445566']),
    ('OTP for login: 123456. OTP for payment: 654321', ['123456', '654321']),
    ('Use verification code K9X2P7 to sign in to Notion', ['K9X2P7']),
    ('Your OTP is 482910. Do not share your OTP with anyone.', ['482910']),
    ('Hi Prisha,\n\nYour one-time passcode is:\n\n   583 920\n\nIt expires in 10 minutes.\n\nThanks,\nThe Notion Team', ['583920']),
    ('Your verification code is 48 29 10', ['482910']),
    ('Use code 771204 to log in to your Zerodha account', ['771204']),
]

NEGATIVE = [
    'Your Swiggy order #4829103 is out for delivery',
    'Your account balance is Rs 4,82,910 as on 2026',
    'Paid Rs 48291 via UPI ref 482910293847',
    'Tracking number 1Z999AA10123456784, your parcel ships 2026',
    'Meeting moved to 1530 hrs on 12-11-2026, room 4012',
    'Rs. 2500 debited from A/c XX4432 on 05-11-26. Avl bal Rs 18,230.55',
    'Call our helpline 1800 425 3800 for support',
    'Your PNR 4521987630 is confirmed. Train 12951 departs at 16:55 from platform 3',
    'Get FLAT200 off on your next order! Use code SAVE2024 at checkout.',
    'Happy new year 2026! Wishing you joy.',
    'Your electricity bill of ₹2,340 is due on 15 Oct. Pay before 6 pm.',
    'Flight AI 2041 delayed to 2130. Gate 14.',
    'Your pincode 800001 is serviceable for delivery',
    'The meeting has 1200 attendees and costs $5000',
    'Download 2500 MB free data with your Jio plan',
    'Hi, I scored 9450 points in the game today!',
    'Order 7741902 delivered. Rate your experience.',
    'Dear user, your complaint no. 552190 has been registered.',
    'Batch of 2024 reunion on Saturday at 6 pm',
    'Your Aadhaar linked mobile 98765 43210 was updated',
    'Hey, my new number is 98765 43210, save it',
    'Reminder: class at 0930 tomorrow in room 204',
    'Your Jio recharge of Rs 299 is successful. Validity 28 days. Data 1.5 GB/day.',
    'Use code FLAT200 at checkout to get 20% off on orders above Rs 999',
    'Invoice INV-20261123 for Rs 4,500 has been generated',
]



@pytest.mark.parametrize("message,expected", POSITIVE)
def test_finds_the_code(message, expected):
    result = extract_otp(message)
    assert sorted(c.code for c in result.codes) == sorted(expected), result.rejected
    assert result.primary in expected
    assert all(0.5 <= c.confidence <= 1 for c in result.codes)
    assert result.codes[0].reasons


@pytest.mark.parametrize("message", NEGATIVE)
def test_ignores_amounts_years_ids_and_phone_numbers(message):
    result = extract_otp(message)
    assert result.codes == [], [(c.code, c.reasons) for c in result.codes]


def test_amount_inside_otp_message_is_rejected_with_a_reason():
    msg = "Dear customer, use 572839 as OTP for txn of Rs 2500.00 at Amazon on 12/11/2026. Not you? Call 18001234"
    result = extract_otp(msg)
    assert [c.code for c in result.codes] == ["572839"]
    reasons = {r["value"]: r["reason"] for r in result.rejected}
    assert "phone" in reasons.get("18001234", "")


def test_service_validity_and_warning_are_extracted():
    r = extract_otp("Paytm: 902341 is your login OTP. Valid for 10 mins. Never share OTP with anyone. -Paytm")
    assert r.primary == "902341" and r.service == "Paytm"
    assert r.validity == "10 minutes" and r.do_not_share_warning


def test_prefixed_code_keeps_display_form():
    r = extract_otp("Use G-482910 to verify your Google account")
    assert r.codes[0].code == "482910" and r.codes[0].display == "G-482910" and r.codes[0].kind == "prefixed"


def test_devanagari_digits_are_normalised():
    assert extract_otp("आपका ओटीपी ४८२९१३ है").primary == "482913"


def test_references_are_extracted_separately():
    refs = extract_references("Your Swiggy order #4829103 is out for delivery. Paid via UPI ref 482910293847. PNR 4521987630")
    kinds = {r["type"]: r["value"] for r in refs}
    assert kinds["Order ID"] == "4829103"
    assert kinds["Transaction ref"] == "482910293847"
    assert kinds["PNR"] == "4521987630"


def test_empty_and_non_string_input():
    assert extract_otp("").codes == []
    assert extract_otp(None).codes == []
