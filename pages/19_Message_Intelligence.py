import streamlit as st

from linguascope_core.errors import LinguaScopeError
from linguascope_core.message_service import get_message_service
from ui import chips, page_header, pill, setup_page, show_error

setup_page("Message Intelligence")
page_header("Message Intelligence",
            "Paste any SMS, WhatsApp message, email or notice. Get the verification code, deadlines, "
            "amounts, what you need to do, a scam check and ready replies.")

EXAMPLES = {
    "Bank OTP": ("HDFC Bank: 663201 is the OTP for txn of INR 1,250.00 at FLIPKART on card ending 4432. "
                 "Valid till 10:42. Do not share it with anyone."),
    "College notice": ("Hi all, please submit the DBMS assignment by 12 Oct 2026 at 5 pm. "
                       "Fee of Rs. 1,500 is due tomorrow. Contact 9876543210 or exam@college.edu.in for doubts."),
    "Hinglish chat": "Bhai kal ka meeting kab hai? Mujhe jaldi batao, paisa bhejna hai.",
    "Scam": ("URGENT! Your SBI account will be blocked today. Complete KYC now: "
             "http://sbi-kyc-update123.xyz/login and share the OTP you receive to verify."),
    "Hindi": "आपका ओटीपी ४८२९१३ है। इसे किसी के साथ साझा न करें।",
    "Delivery": "Your Swiggy order #4829103 is out for delivery. Paid Rs 482 via UPI ref 482910293847.",
}

choice = st.radio("Try an example", ["Write my own"] + list(EXAMPLES), index=1, horizontal=True)
message = st.text_area("Message", value=EXAMPLES.get(choice, ""), height=150, key=f"msg_{choice}",
                       placeholder="Paste a WhatsApp message, SMS, email or notice here...")

if st.button("Analyze message", type="primary"):
    st.session_state.pop("mi_result", None)
    try:
        st.session_state["mi_result"] = get_message_service().analyze(message).model_dump()
        st.session_state["mi_input"] = message
    except (LinguaScopeError, TypeError, ValueError) as exc:
        show_error(exc)

r = st.session_state.get("mi_result")
if r and st.session_state.get("mi_input") == message:
    urgency = r["urgency"]["level"]
    risk = r["risk"]
    risk_css = "high" if risk["score"] >= 50 else "mid" if risk["score"] >= 20 else "low"
    st.markdown(
        pill(f"Urgency: {urgency}", {"Low": "low", "Medium": "mid", "High": "high"}[urgency])
        + pill(f"Scam check: {risk['level']} ({risk['score']})", risk_css)
        + pill(r["category"], "low")
        + (pill(f"Tone: {r['sentiment']}", "high" if r["sentiment"] == "Negative" else "low")
           if r["sentiment"] and r["sentiment"] != "Neutral" else ""),
        unsafe_allow_html=True)
    st.subheader(r["summary"], anchor=False)

    otp = r["otp"]
    if otp["codes"]:
        with st.container(border=True, key="otp_box"):
            c1, c2 = st.columns([2, 3])
            with c1:
                best = otp["codes"][0]
                st.code(best["code"], language=None)
                if best["display"] != best["code"]:
                    st.caption(f"Shown in the message as {best['display']}")
            with c2:
                service = f" for {otp['service']}" if otp["service"] else ""
                st.markdown(f"**Verification code**{service}")
                bits = [f"Confidence {best['confidence']:.0%}"]
                if otp["validity"]:
                    bits.append(f"valid {otp['validity']}")
                st.caption(", ".join(bits))
                st.caption("Why: " + "; ".join(best["reasons"][:3]))
                if len(otp["codes"]) > 1:
                    st.caption("Other codes: " + ", ".join(c["code"] for c in otp["codes"][1:]))
                if risk["score"] >= 20:
                    st.error("This message also shows scam signals. Do not share or type this code anywhere "
                             "the message points you to.", icon=":material/gpp_bad:")
                else:
                    st.info("Only enter it if you requested it. Never read it out to anyone.",
                            icon=":material/lock:")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Language", r["language"]["language"])
    m2.metric("Sender", r["sender"]["name"] or "Unknown")
    m3.metric("Intent", r["intent"])
    m4.metric("Reading time", f"{r['reading_seconds']} sec")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### What to do")
        if r["actions"]:
            st.dataframe([{"Priority": a["priority"], "Task": a["task"], "Due": a["due"]} for a in r["actions"]],
                         hide_index=True, use_container_width=True)
        else:
            st.caption("Nothing to do: no requests or tasks in this message.")
        st.markdown("#### Key facts")
        facts = r["facts"]
        for label, key in (("Dates", "dates"), ("Times", "times"), ("Amounts", "amounts"),
                           ("Phone numbers", "phones"), ("Emails", "emails"), ("Links", "links")):
            if facts[key]:
                st.markdown(f"**{label}** " + chips(facts[key]), unsafe_allow_html=True)
        if r["references"]:
            st.markdown("**References** " + chips(f"{x['type']}: {x['value']}" for x in r["references"]),
                        unsafe_allow_html=True)
        if not any(facts[k] for k in ("dates", "times", "amounts", "phones", "emails", "links")) and not r["references"]:
            st.caption("No dates, amounts or contacts found.")
    with right:
        st.markdown("#### Replies")
        for s in r["replies"]:
            st.markdown(f"**{s['label']}**")
            st.code(s["reply"], language=None, wrap_lines=True)

    with st.expander("Scam check details", icon=":material/shield:"):
        if risk["reasons"]:
            for reason in risk["reasons"]:
                st.write(f"+{reason['points']}  {reason['reason']}")
        else:
            st.write("No scam patterns found.")
        for link in risk["links"]:
            if link["flags"]:
                st.write(f"Link {link['url']}: " + " ".join(link["flags"]))
        st.markdown("**Advice**")
        for tip in risk["advice"]:
            st.write("- " + tip)
    if otp["rejected"]:
        with st.expander("Numbers that were not treated as codes, and why"):
            st.dataframe([{"Number": x["value"], "Reason": x["reason"]} for x in otp["rejected"]],
                         hide_index=True, use_container_width=True)
    if r["urgency"]["signals"]:
        st.caption("Urgency signals: " + ", ".join(r["urgency"]["signals"]))
elif r:
    st.caption("The message changed. Press Analyze message to update the result.")

st.divider()
st.caption("Runs offline: rules, the LinguaScope language model, the OTP engine and Scam Shield. "
           "It is a screening aid; check with the official app or website when in doubt.")
