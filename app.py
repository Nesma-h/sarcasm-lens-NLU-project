"""Sarcasm Lens: Streamlit app for the Arabic sarcasm project (ArSarcasm-v2).

Run locally:  streamlit run app.py
Put this file in the NLU_PR folder, next to results/ and models/.
"""
import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Sarcasm Lens", page_icon="🎭", layout="centered")

BURGUNDY, ORANGE, SAND = "#7B1D38", "#F28A2E", "#E0A06B"
MODEL_COLORS = {"Dummy": "#D3BFA3", "BiLSTM + TF-IDF": SAND, "MARBERTv2": BURGUNDY}
DIALECTS = {"egypt": "Egyptian", "msa": "Modern Standard", "levant": "Levantine", "gulf": "Gulf"}
EXAMPLES = ["أنا مبسوطة جداً بالامتحان ☺️ والله ما شاء الله", "الحكومة قالت الاسعار هتنزل 🙄🙄"]

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;500;600&display=swap');
.stApp{font-family:'Readex Pro',sans-serif;background:#FAF4EA;color:#3A2216}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:820px;padding-top:2.2rem}
.hero h1{font-size:2rem;line-height:1.25;font-weight:600;letter-spacing:-.02em;margin:0 0 .5rem;padding:0}
.hero p{color:#86695A;margin:0 0 1.2rem;max-width:48ch}
.stTabs [data-baseweb="tab"]{font-weight:500;color:#86695A}
.stTabs [aria-selected="true"]{color:#7B1D38}
.stTabs [data-baseweb="tab-highlight"]{background:#7B1D38}
.stTextArea [data-baseweb="textarea"],.stTextArea [data-baseweb="base-input"]{background:#FFFDF9;border-radius:20px;border:0}
.stTextArea textarea{font-size:1.05rem;line-height:1.8;unicode-bidi:plaintext}
.stButton>button{border-radius:999px;border:0;background:#EBDFCB;color:#3A2216;font-weight:500;padding:.45rem 1.2rem}
.stButton>button:hover{background:#E0A06B;color:#3A2216}
.stButton>button[kind="primary"]{background:#7B1D38;color:#FFFDF9}
.stButton>button[kind="primary"]:hover{background:#5F1429;color:#FFFDF9}
.vcard,.card,.item{background:#FFFDF9;border-radius:24px;padding:18px 20px;margin-bottom:12px}
.vname{font-weight:600;margin-bottom:8px}
.pill{display:inline-block;font-weight:600;padding:4px 14px;border-radius:999px;font-size:.95rem}
.pill.sar{background:#F3D9D4;color:#7B1D38}.pill.non{background:#EBDAC3;color:#6F4A2B}
.track{height:12px;background:#EBDFCB;border-radius:999px;overflow:hidden;margin:12px 0 6px}
.fillb{height:100%;border-radius:999px;background:#7B1D38}
.sub{color:#86695A;font-size:.85rem}
.bar{margin-bottom:14px}.bar .top{display:flex;justify-content:space-between;font-weight:500;margin-bottom:5px}
.dia{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.pair{display:flex;align-items:flex-end;gap:10px;height:110px;margin-top:10px}
.col{flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center;height:100%;font-size:.8rem;font-weight:500}
.col i{display:block;width:100%;border-radius:8px 8px 0 0;margin-top:4px}
.item p{margin:0 0 10px;font-size:1rem;line-height:1.8;unicode-bidi:plaintext}
.tag{display:inline-block;font-size:.78rem;font-weight:600;padding:2px 10px;border-radius:999px;margin-right:6px}
.tag.good{background:#EBDAC3;color:#6F4A2B}.tag.bad{background:#F3D9D4;color:#7B1D38}
</style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- model loading
def cfg(name, default):
    """Read a setting from an environment variable, then Streamlit secrets, then the default."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource(show_spinner="Loading the BiLSTM…")
def get_bilstm():
    try:
        from models_lib import BiLSTMEnsemble
        return BiLSTMEnsemble(cfg("BILSTM_PATH", str(ROOT / "models" / "bilstm"))), None
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner="Loading MARBERTv2 (the first time takes a while)…")
def get_marbert():
    try:
        from models_lib import Marbert
        return Marbert(cfg("MARBERT_PATH", str(ROOT / "models" / "marbert"))), None
    except Exception as e:
        return None, str(e)


def verdict_card(name, prob, label, cutoff):
    cls, word = ("sar", "Sarcastic") if label else ("non", "Not sarcastic")
    return (
        f'<div class="vcard"><div class="vname">{name}</div><div class="pill {cls}">{word}</div>'
        f'<div class="track"><div class="fillb" style="width:{prob * 100:.0f}%"></div></div>'
        f'<div class="sub">{prob * 100:.0f}% sarcastic, decision cutoff {cutoff:.2f}</div></div>'
    )


# ---------------------------------------------------------------- page
st.markdown(
    '<div class="hero"><h1>Can a model tell when an Arabic tweet is joking?</h1>'
    "<p>Type a tweet and see what the BiLSTM and MARBERTv2 from this project say, "
    "then look at how they scored on the test set.</p></div>",
    unsafe_allow_html=True,
)
tab_try, tab_res, tab_tw = st.tabs(["Check a tweet", "Results", "Test tweets"])

# ---- tab 1: live prediction
with tab_try:
    if "tweet" not in st.session_state:
        st.session_state.tweet = ""

    def set_example(text):
        st.session_state.tweet = text

    st.text_area("Tweet", key="tweet", height=110, label_visibility="collapsed",
                 placeholder="Type or paste an Arabic tweet")
    cols = st.columns([1, 1, 1.4])
    for i, ex in enumerate(EXAMPLES):
        cols[i].button(f"Try example {i + 1}", key=f"ex{i}", on_click=set_example, args=(ex,))
    go = cols[2].button("Check tweet", type="primary")

    if go:
        text = st.session_state.tweet.strip()
        if not text:
            st.info("Type or paste an Arabic tweet first.")
        else:
            outputs = []
            for name, loader in (("BiLSTM + TF-IDF", get_bilstm), ("MARBERTv2", get_marbert)):
                model, err = loader()
                if model is None:
                    st.warning(f"{name} isn’t available yet. {err}")
                    continue
                prob, label = model.predict(text)
                outputs.append((name, prob, label, model.threshold))
            if outputs:
                for name, prob, label, cutoff in outputs:
                    st.markdown(verdict_card(name, prob, label, cutoff), unsafe_allow_html=True)
                if len(outputs) == 2 and outputs[0][2] != outputs[1][2]:
                    st.caption("The two models disagree on this one.")

# ---- tab 2: results
with tab_res:
    f_models, f_dia = ROOT / "results" / "final_results.csv", ROOT / "results" / "error_by_dialect.csv"
    if not f_models.exists():
        st.info("results/final_results.csv not found. Run notebook 05 first.")
    else:
        models = pd.read_csv(f_models)
        labels = {"F1_sarcastic": "F1", "precision_sarcastic": "Precision", "recall_sarcastic": "Recall",
                  "macro_F1": "Macro F1", "accuracy": "Accuracy"}
        metric = st.radio("Metric", list(labels), format_func=labels.get, horizontal=True,
                          label_visibility="collapsed")
        bars = "".join(
            f'<div class="bar"><div class="top"><span>{html.escape(r.model)}</span><span>{r[metric] * 100:.1f}%</span></div>'
            f'<div class="track" style="margin:0"><div class="fillb" style="width:{r[metric] * 100}%;'
            f'background:{MODEL_COLORS.get(r.model, SAND)}"></div></div></div>'
            for _, r in models.iterrows()
        )
        st.markdown(f'<div class="card">{bars}</div>', unsafe_allow_html=True)
        st.caption("Only 27% of test tweets are sarcastic, so a model that always says no still gets 73% accuracy.")

        if f_dia.exists():
            dia = pd.read_csv(f_dia).dropna(subset=["F1"])
            cards = ""
            for d, title in DIALECTS.items():
                part = dia[dia.dialect == d]
                if part.empty:
                    continue
                cols_html = "".join(
                    f'<div class="col">{r.F1:.2f}<i style="height:{r.F1 * 100:.0f}px;background:{MODEL_COLORS.get(r.model, SAND)}"></i></div>'
                    for _, r in part.iterrows()
                )
                n = int(part.n.iloc[0])
                cards += f'<div class="card"><b>{title}</b><div class="sub">{n} tweets</div><div class="pair">{cols_html}</div></div>'
            st.markdown("**F1 on sarcastic tweets by dialect** (sand = BiLSTM, burgundy = MARBERTv2)")
            st.markdown(f'<div class="dia">{cards}</div>', unsafe_allow_html=True)

# ---- tab 3: test tweets
@st.cache_data
def load_tweets():
    base = pd.read_csv(ROOT / "results" / "test_predictions_baselines.csv", encoding="utf-8-sig")
    bert = pd.read_csv(ROOT / "results" / "marbertv2_test_predictions.csv")
    base["pred_marbert"] = bert["pred_marbertv2"].values
    base["tweet"] = (base.tweet.str.replace(r"https?://\S+", "", regex=True)
                     .str.replace(r"\s+", " ", regex=True).str.strip())
    return base[base.tweet.str.len() > 0]


with tab_tw:
    try:
        df = load_tweets()
    except FileNotFoundError:
        st.info("Copy test_predictions_baselines.csv and marbertv2_test_predictions.csv into results/.")
    else:
        c1, c2 = st.columns(2)
        dsel = c1.selectbox("Dialect", ["All"] + list(DIALECTS), format_func=lambda k: DIALECTS.get(k, k))
        osel = c2.selectbox("Outcome", ["All", "Only MARBERTv2 got it right", "Both got it right",
                                        "Only the BiLSTM got it right", "Both got it wrong"])
        l_ok, m_ok = df.pred_lstm == df.label, df.pred_marbert == df.label
        mask = {"All": l_ok | ~l_ok, "Only MARBERTv2 got it right": m_ok & ~l_ok, "Both got it right": m_ok & l_ok,
                "Only the BiLSTM got it right": l_ok & ~m_ok, "Both got it wrong": ~l_ok & ~m_ok}[osel]
        if dsel != "All":
            mask &= df.dialect == dsel
        view = df[mask]
        key = (dsel, osel)
        if st.session_state.get("fk") != key:
            st.session_state.fk, st.session_state.n = key, 12
        st.caption(f"{len(view)} tweets")
        if view.empty:
            st.info("No tweets match these filters. Try a different dialect or outcome.")
        for _, r in view.head(st.session_state.n).iterrows():
            tag = lambda ok, name: f'<span class="tag {"good" if ok else "bad"}">{name}: {"right" if ok else "missed"}</span>'
            truth = '<span class="tag bad">Sarcastic</span>' if r.label else '<span class="tag good">Not sarcastic</span>'
            st.markdown(
                f'<div class="item"><p dir="auto">{html.escape(r.tweet)}</p>{truth}'
                f'{tag(r.pred_lstm == r.label, "BiLSTM")}{tag(r.pred_marbert == r.label, "MARBERTv2")}</div>',
                unsafe_allow_html=True,
            )
        if len(view) > st.session_state.n:
            if st.button("Show more"):
                st.session_state.n += 12
                st.rerun()
