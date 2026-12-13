"""BantayText: AI-Powered Scam Text Detector and Safety Advisor for Taglish and Bisaya Messages."""
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from services import ml_service
from services.analyzer import analyze_message, verdict_from_score
from services.gemini_service import DEFAULT_MODEL

st.set_page_config(page_title="BantayText", page_icon="🛡️", layout="centered")

SAMPLES = {
    "Fake GCash": "ALERT: Ang GCash account mo ay LIMITED na. I-verify agad sa gcash-verify-ph.xyz/login at ilagay ang OTP o ma-block permanently within 24 hrs.",
    "Raffle (Bisaya)": "Nakadaog ka ug PHP 50,000 sa Smart Mega Raffle! Pagbayad lang ug PHP 500 processing fee aron madawat ang premyo. Pindota: bit.ly/claim50k",
    "Job offer": "HIRING! Work from home, PHP 3,000 DAILY, like lang sa videos. Magdeposit lang ng PHP 1,000 for activation. Message us sa Telegram.",
    "Fake delivery": "J&T Express: Hindi ma-deliver ang parcel mo. I-update ang address at magbayad ng PHP 35 sa jnt-redelivery-ph.top",
    "Safe message": "Ma, nasa terminal na ako. Susunod ako sa Colon, may bibilhin lang ako. Kita tayo mamaya.",
}
INBOX_PATH = Path(__file__).resolve().parent / "data" / "test_messages.csv"
COLORS = {"Safe": "green", "Suspicious": "orange", "Scam": "red"}
ICONS = {"Safe": "✅", "Suspicious": "⚠️", "Scam": "🚨"}


def get_secret(name: str, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


@st.cache_resource
def load_model():
    return ml_service.train_model()


model = load_model()
api_key = get_secret("GEMINI_API_KEY")
model_name = get_secret("GEMINI_MODEL", DEFAULT_MODEL)

if "history" not in st.session_state:
    st.session_state.history = []
if "text" not in st.session_state:
    st.session_state.text = ""

st.title("🛡️ BantayText")
st.caption("AI Scam Text Detector and Safety Advisor for Taglish and Bisaya messages")

with st.sidebar:
    st.header("Settings")
    language = st.radio("Language ng explanation", ["Taglish", "English", "Bisaya"])
    st.markdown("---")
    st.markdown("**Paano gamitin**\n1. I-paste ang text message\n2. I-click ang *Analyze*\n3. Basahin ang verdict at payo")
    st.markdown("---")
    st.info("Huwag mag-paste ng personal na info (OTP, password, buong account number).")
    if not api_key:
        st.warning("Walang Gemini API key. ML-only mode muna.")

tab_manual, tab_auto = st.tabs(["🔍 Manual check", "📥 Auto-detect inbox (simulation)"])

with tab_manual:
    st.subheader("Sample messages")
    cols = st.columns(len(SAMPLES))
    for col, (name, msg) in zip(cols, SAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state.text = msg

    text = st.text_area("I-paste ang suspicious na message dito:", key="text", height=140, max_chars=1000)

    if st.button("🔍 Analyze", type="primary", width="stretch"):
        if not text.strip():
            st.warning("Maglagay muna ng message.")
        else:
            with st.spinner("Sinusuri ang message..."):
                res = analyze_message(text.strip(), model, api_key, language, model_name)
            if "error" in res:
                st.error(f"Hindi nakonekta sa Gemini, ML result ang ipinapakita. ({res['error'][:150]})")

            color = COLORS[res["verdict"]]
            st.markdown(f"## {ICONS[res['verdict']]} :{color}[{res['verdict'].upper()}]")
            c1, c2, c3 = st.columns(3)
            c1.metric("Risk score", f"{res['risk_score']}/100")
            c2.metric("Scam type", res["scam_type"])
            c3.metric("ML second opinion", f"{res['ml']['scam_probability']}%")
            st.progress(res["risk_score"] / 100)

            st.markdown(f"**Explanation:** {res['explanation']}")
            if res["red_flags"]:
                st.markdown("**Red flags:**")
                for flag in res["red_flags"]:
                    st.markdown(f"- 🚩 {flag}")
            st.success(f"**Gagawin mo:** {res['advice']}")
            if res.get("agreement") is True:
                st.caption("Parehong nagkasundo ang Gemini at ML model.")
            elif res.get("agreement") is False:
                st.caption("Magkaiba ang resulta ng Gemini at ML. Mag-ingat pa rin.")
            st.caption(f"Source: {res['source']}")

            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Message": text.strip()[:60] + ("..." if len(text.strip()) > 60 else ""),
                "Verdict": res["verdict"],
                "Risk": res["risk_score"],
                "Type": res["scam_type"],
            })

    st.markdown("---")
    st.subheader("📊 History at Dashboard")
    if st.session_state.history:
        hist = pd.DataFrame(st.session_state.history)
        st.dataframe(hist, width="stretch", hide_index=True)
        scams = hist[hist["Type"] != "None"]
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.pie(hist, names="Verdict", title="Verdicts",
                                   color="Verdict", color_discrete_map=COLORS), width="stretch")
        with right:
            if not scams.empty:
                st.plotly_chart(px.pie(scams, names="Type", title="Scam types"), width="stretch")
            else:
                st.caption("Wala pang scam na na-detect.")
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("Wala pang history. Mag-analyze ng message para lumabas dito.")


def render_card(item: dict):
    """One 'notification' card in the simulated inbox."""
    with st.container(border=True):
        top, right = st.columns([4, 1])
        top.markdown(f"**{ICONS[item['verdict']]} :{COLORS[item['verdict']]}[{item['verdict'].upper()}]**"
                     f"  ·  {item['time']}  ·  _Unknown sender_")
        right.markdown(f"**{item['risk']}%** risk")
        st.write(item["message"])
        if item["verdict"] != "Safe":
            st.caption(f"Posibleng uri: {item['type']}. Huwag mag-click ng link o magbigay ng OTP.")


def load_inbox_pool() -> pd.DataFrame:
    return pd.read_csv(INBOX_PATH)


with tab_auto:
    st.subheader("📥 Auto-detect inbox (simulation)")
    st.info("**SIMULATION ito.** Ipinapakita nito kung paano gagana ang awtomatikong detection kapag may "
            "dumating na mensahe. Hindi pa nito nababasa ang totoong SMS o chat sa phone mo. "
            "Ang mga mensahe ay galing sa test set na hindi pa nakikita ng model.")
    c1, c2 = st.columns(2)
    n_msgs = c1.slider("Ilang mensahe ang darating", 3, 12, 8)
    delay = c2.slider("Segundo bawat mensahe", 0.0, 3.0, 1.2, 0.1)

    if "inbox" not in st.session_state:
        st.session_state.inbox = []

    if st.button("▶️ Simulan ang auto-scan", type="primary", width="stretch"):
        pool = load_inbox_pool().sample(n=n_msgs).reset_index(drop=True)
        st.session_state.inbox = []
        feed = st.empty()
        progress = st.progress(0.0, text="Naghihintay ng mga mensahe...")
        for i, row in pool.iterrows():
            time.sleep(delay)
            ml = ml_service.predict(model, row["message"])
            verdict = verdict_from_score(ml["scam_probability"])
            st.session_state.inbox.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": row["message"],
                "verdict": verdict,
                "risk": ml["scam_probability"],
                "type": ml["category"],
            })
            if verdict == "Scam":
                st.toast("🚨 Posibleng SCAM ang bagong mensahe!", icon="🚨")
            with feed.container():
                for item in reversed(st.session_state.inbox):
                    render_card(item)
            progress.progress((i + 1) / len(pool), text=f"Nasuri na: {i + 1}/{len(pool)}")
        progress.empty()
    else:
        for item in reversed(st.session_state.inbox):
            render_card(item)

    if st.session_state.inbox:
        inbox = pd.DataFrame(st.session_state.inbox)
        counts = inbox["verdict"].value_counts()
        st.markdown("---")
        a, b, c = st.columns(3)
        a.metric("🚨 Scam", int(counts.get("Scam", 0)))
        b.metric("⚠️ Suspicious", int(counts.get("Suspicious", 0)))
        c.metric("✅ Safe", int(counts.get("Safe", 0)))
        st.caption("Ang awtomatikong scan ay gumagamit ng local ML model (mabilis, walang internet at "
                   "walang Gemini quota). Para sa mas malalim na paliwanag, gamitin ang tab na Manual check.")
