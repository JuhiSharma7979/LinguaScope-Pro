import streamlit as st

from scam_shield import check_message
from ui import hero, inject_theme, pill

st.set_page_config(page_title="Scam Shield | LinguaScope", page_icon="️", layout="wide")
inject_theme()

hero(
    "️ Scam Shield",
    "Check a suspicious SMS, WhatsApp message or email. See exactly why it looks safe or risky.",
)

EXAMPLES = {
    "Fake bank KYC": (
        "URGENT! Your SBI account will be blocked today. Complete KYC now: "
        "http://sbi-kyc-update123.xyz/login and share OTP to verify."
    ),
    "Lottery scam": (
        "Congratulations! You won a lottery of Rs 25,00,000. Pay Rs 2,000 "
        "processing fee to claim. Do not tell anyone. bit.ly/claim-now"
    ),
    "Fake job offer": (
        "Work from home! Earn Rs 5000 daily with simple like and earn tasks. "
        "Pay Rs 500 registration fee to start."
    ),
    "Genuine message": (
        "Hey, are we still meeting at 6 pm for dinner? I'll book the table "
        "at the usual place."
    ),
}

choice = st.radio("Try an example", ["Write my own"] + list(EXAMPLES), index=1, horizontal=True)
message = st.text_area("Suspicious message", value=EXAMPLES.get(choice, ""), height=140,
                       key=f"scam_{choice}", placeholder="Paste the message here...")

if st.button("Check message", type="primary"):
    try:
        result = check_message(message)
    except (TypeError, ValueError) as error:
        st.warning(str(error))
        st.stop()

    level = result["level"]
    css = {"Looks safe": "low", "Suspicious": "mid", "Likely scam": "high"}[level]

    left, right = st.columns([1, 2])
    with left:
        st.metric("Risk score", f"{result['score']} / 100")
        st.progress(result["score"] / 100)
        st.markdown(pill(level, css), unsafe_allow_html=True)
    with right:
        st.subheader("Why this score?")
        if result["reasons"]:
            for item in result["reasons"]:
                st.markdown(f"- **+{item['points']}**  {item['reason']}")
        else:
            st.success("No common scam patterns were found in the text.")

    if result["links"]:
        st.subheader(" Link check")
        for link in result["links"]:
            st.markdown(f"`{link['url']}`")
            if link["flags"]:
                for flag in link["flags"]:
                    st.markdown(f"- {flag}")
            else:
                st.caption("No obvious problems found with this link.")

    st.subheader("What you should do")
    for tip in result["advice"]:
        st.markdown(f"- {tip}")

st.divider()
st.caption(
    "Scam Shield is a screening aid based on common fraud patterns, not a guarantee. "
    "Always verify through the official app, website or helpline."
)
