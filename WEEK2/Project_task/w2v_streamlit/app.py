"""Word2Vec Studio - animated, visualization-rich Streamlit dashboard."""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.w2v_utils import (
    train_word2vec, load_glove, analogy, tokenize,
    get_offline_glove, find_glove_file,
)
from utils.viz_utils import embedding_scatter
from utils.spam_utils import load_spam, split_data, run_comparison, find_spam_csv

# ===========================================================================
# 0. PAGE CONFIG
# ===========================================================================
st.set_page_config(
    page_title="Word2Vec Studio",
    page_icon="W",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===========================================================================
# 1. BOOTSTRAP + GLOBAL ANIMATED CSS
# ===========================================================================
BOOTSTRAP_CDN = """
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
"""

CUSTOM_CSS = """
<style>
:root {
  --accent: #7c5cff;
  --accent-2: #22d3ee;
  --accent-3: #f472b6;
  --bg-0: #0b1020;
  --bg-1: #111a33;
  --surface: rgba(255,255,255,0.045);
  --surface-2: rgba(255,255,255,0.075);
  --border: rgba(255,255,255,0.10);
  --text: #eef2ff;
  --text-dim: #a7b0c8;
  --success: #34d399;
  --warn: #fbbf24;
  --danger: #f87171;
  --radius: 16px;
  --radius-sm: 10px;
  --shadow: 0 12px 32px rgba(0,0,0,0.4);
  --font-body: 'Inter', system-ui, sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, monospace;
  --font-display: 'Space Grotesk', 'Inter', sans-serif;
}

@keyframes bgShift {
  0%   { background-position: 0% 50%;   }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%;   }
}
html, body, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1200px 600px at 10% -10%, #7c5cff33, transparent 60%),
    radial-gradient(900px 500px at 110% 10%, #22d3ee26, transparent 55%),
    radial-gradient(800px 500px at 50% 120%, #f472b61a, transparent 60%),
    linear-gradient(180deg, var(--bg-0), var(--bg-1));
  background-size: 200% 200%, 200% 200%, 200% 200%, 100% 100%;
  animation: bgShift 24s ease infinite;
  color: var(--text) !important;
  font-family: var(--font-body) !important;
}

[data-testid="stAppViewContainer"]::before {
  content: "";
  position: fixed; inset: 0;
  background-image:
    radial-gradient(circle, #7c5cff55 1px, transparent 1px),
    radial-gradient(circle, #22d3ee33 1px, transparent 1px);
  background-size: 48px 48px, 80px 80px;
  background-position: 0 0, 24px 24px;
  opacity: 0.30;
  pointer-events: none;
  animation: drift 40s linear infinite;
}
@keyframes drift {
  from { background-position: 0 0, 24px 24px; }
  to   { background-position: 480px 480px, 504px 504px; }
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--bg-1) 0%, var(--bg-0) 100%) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebar"] .stRadio > label {
  display: block; padding: 11px 14px; margin: 5px 0;
  border-radius: var(--radius-sm);
  border: 1px solid transparent;
  transition: all .22s cubic-bezier(.2,.8,.2,1);
  cursor: pointer; font-weight: 600; font-size: 13.5px;
  position: relative; overflow: hidden;
}
[data-testid="stSidebar"] .stRadio > label::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, var(--accent), var(--accent-2));
  transform: scaleY(0); transform-origin: center;
  transition: transform .25s ease;
}
[data-testid="stSidebar"] .stRadio > label:hover {
  background: var(--surface-2); border-color: var(--border);
  transform: translateX(3px);
}
[data-testid="stSidebar"] .stRadio > label:hover::before { transform: scaleY(1); }
[data-testid="stSidebar"] .stRadio > label[data-checked="true"] {
  background: linear-gradient(90deg, #7c5cff40, #22d3ee22);
  border-color: #7c5cff88;
  box-shadow: 0 0 0 1px #7c5cff55 inset, 0 6px 18px #7c5cff33;
}
[data-testid="stSidebar"] .stRadio > label[data-checked="true"]::before { transform: scaleY(1); }

h1, h2, h3, h4, h5 {
  font-family: var(--font-display) !important;
  letter-spacing: -0.025em; color: var(--text) !important;
}
h1 { font-weight: 800 !important; }
h2 { font-weight: 700 !important; }

@keyframes heroIn {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: translateY(0); }
}
.hero {
  position: relative; padding: 28px 32px; margin: 6px 0 20px 0;
  border-radius: var(--radius);
  background: linear-gradient(135deg, #7c5cff33, #22d3ee1f 45%, #f472b622);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  overflow: hidden;
  animation: heroIn .6s cubic-bezier(.2,.8,.2,1) both;
}
.hero::after {
  content: ""; position: absolute; inset: 0;
  background: radial-gradient(500px 220px at 90% -20%, rgba(255,255,255,.12), transparent 60%);
  pointer-events: none;
}
.hero::before {
  content: ""; position: absolute; left: -40%; top: -40%; width: 80%; height: 180%;
  background: linear-gradient(120deg, transparent, rgba(255,255,255,.08), transparent);
  transform: rotate(18deg); animation: sheen 6s ease-in-out infinite;
}
@keyframes sheen { 0%, 100% { left: -40%; } 50% { left: 120%; } }
.hero-eyebrow {
  font-size: 11px; font-weight: 700; letter-spacing: .16em;
  text-transform: uppercase; color: var(--accent-2); margin-bottom: 6px;
}
.hero-title {
  font-size: 34px; font-weight: 800; line-height: 1.1;
  font-family: var(--font-display); margin: 0 0 8px 0;
  background: linear-gradient(90deg, #ffffff, #22d3ee 60%, #f472b6);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub { font-size: 15px; color: var(--text-dim); max-width: 760px; margin: 0; }
.hero-badges { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.hero-badges .badge {
  font-size: 11px; font-weight: 700; padding: 6px 11px; border-radius: 999px;
  background: rgba(255,255,255,.08); border: 1px solid var(--border);
  backdrop-filter: blur(8px); transition: all .2s ease;
}
.hero-badges .badge:hover {
  background: #7c5cff44; border-color: #7c5cff; transform: translateY(-1px);
}

@keyframes cardIn {
  from { opacity: 0; transform: translateY(10px) scale(.98); }
  to   { opacity: 1; transform: translateY(0) scale(1); }
}
.glass-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 18px 20px; margin: 12px 0;
  box-shadow: var(--shadow); backdrop-filter: blur(12px);
  animation: cardIn .5s cubic-bezier(.2,.8,.2,1) both;
  transition: border-color .2s ease, transform .2s ease;
  position: relative; overflow: hidden;
}
.glass-card::after {
  content: ""; position: absolute; inset: 0;
  background: radial-gradient(200px 100px at 100% 0%, #7c5cff22, transparent 60%);
  opacity: 0; transition: opacity .3s ease; pointer-events: none;
}
.glass-card:hover { border-color: #7c5cff88; transform: translateY(-2px); }
.glass-card:hover::after { opacity: 1; }

@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 0 #7c5cff55; }
  50%      { box-shadow: 0 0 0 8px #7c5cff00; }
}
.metric-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 14px; margin: 14px 0 20px 0;
}
.metric-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 15px 18px;
  position: relative; overflow: hidden;
  transition: transform .2s cubic-bezier(.2,.8,.2,1), border-color .2s ease;
  animation: cardIn .55s cubic-bezier(.2,.8,.2,1) both;
}
.metric-card:nth-child(1) { animation-delay: .05s; }
.metric-card:nth-child(2) { animation-delay: .10s; }
.metric-card:nth-child(3) { animation-delay: .15s; }
.metric-card:nth-child(4) { animation-delay: .20s; }
.metric-card:hover { transform: translateY(-3px); border-color: #7c5cff99; }
.metric-card::before {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--accent-3));
  background-size: 200% 100%; animation: bgShift 4s ease infinite;
}
.metric-card::after {
  content: ""; position: absolute; right: -20px; bottom: -20px; width: 70px; height: 70px;
  border-radius: 50%; background: radial-gradient(circle, #7c5cff33, transparent 70%);
  opacity: .6; pointer-events: none;
}
.metric-label {
  font-size: 11px; letter-spacing: .12em; text-transform: uppercase;
  color: var(--text-dim); font-weight: 700;
}
.metric-value {
  font-size: 25px; font-weight: 800; margin-top: 4px;
  font-family: var(--font-mono); color: var(--text);
  word-break: break-word;
}
.metric-sub { font-size: 12px; color: var(--text-dim); margin-top: 2px; }

.section-title {
  display: flex; align-items: center; gap: 10px; margin: 22px 0 10px 0;
}
.section-title .dot {
  width: 10px; height: 10px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
  box-shadow: 0 0 14px var(--accent);
  animation: pulseGlow 2s ease-in-out infinite;
}
.section-title .txt { font-size: 19px; font-weight: 700; font-family: var(--font-display); }
.section-title .hint {
  font-size: 12px; color: var(--text-dim); margin-left: auto;
  font-family: var(--font-mono);
  background: var(--surface); border: 1px solid var(--border);
  padding: 3px 9px; border-radius: 999px;
}

.stButton > button {
  background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
  color: #0b1020 !important; border: none !important;
  border-radius: 999px !important; padding: 10px 24px !important;
  font-weight: 700 !important; letter-spacing: .01em;
  box-shadow: 0 8px 22px #7c5cff55;
  transition: transform .16s ease, box-shadow .16s ease, filter .16s ease !important;
  position: relative; overflow: hidden;
}
.stButton > button::after {
  content: ""; position: absolute; top: 0; left: -100%; width: 100%; height: 100%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.4), transparent);
  transition: left .5s ease;
}
.stButton > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 28px #22d3ee66;
  filter: brightness(1.05);
}
.stButton > button:hover::after { left: 100%; }
.stButton > button:active { transform: translateY(0); }

.stTextInput input, .stTextArea textarea, .stSelectbox > div, .stNumberInput input {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text) !important;
  transition: border-color .2s ease, box-shadow .2s ease;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px #7c5cff33 !important;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 6px;
}
.stTabs [data-baseweb="tab"] {
  background: var(--surface); border-radius: 999px;
  padding: 7px 18px; border: 1px solid var(--border);
  font-weight: 700; font-size: 13px; transition: all .2s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  background: var(--surface-2); border-color: var(--accent);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
  color: #0b1020 !important; border-color: transparent !important;
  box-shadow: 0 6px 18px #7c5cff55;
}

.stProgress > div > div > div > div {
  background: linear-gradient(90deg, var(--accent), var(--accent-2)) !important;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: hidden;
}
.stAlert {
  border-radius: var(--radius-sm) !important;
  border: 1px solid var(--border) !important;
  background: var(--surface) !important; color: var(--text) !important;
}
.stCodeBlock, code, pre {
  font-family: var(--font-mono) !important;
  background: #0a0f1f !important; color: #c7d2fe !important;
  border-radius: var(--radius-sm) !important;
  border: 1px solid var(--border) !important;
}
[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  background: var(--surface) !important;
}

.cmp-table {
  width: 100%; border-collapse: separate; border-spacing: 0;
  border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden;
  font-size: 13.5px;
}
.cmp-table th {
  background: linear-gradient(90deg, #7c5cff44, #22d3ee22);
  color: var(--text); font-weight: 700; padding: 12px 14px;
  text-align: left; border-bottom: 1px solid var(--border);
}
.cmp-table td {
  padding: 11px 14px; border-bottom: 1px solid rgba(255,255,255,.06);
  color: var(--text-dim);
}
.cmp-table tr:last-child td { border-bottom: none; }
.cmp-table td:first-child { color: var(--text); font-weight: 600; }
.cmp-table tr:hover td { background: #7c5cff14; }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 800; }
.pill-win  { background: rgba(52,211,153,.18); color: #34d399; }
.pill-lose { background: rgba(248,113,113,.18); color: #f87171; }
.pill-mid  { background: rgba(251,191,36,.18); color: #fbbf24; }

.leaderboard { display: flex; flex-direction: column; gap: 8px; margin: 10px 0 20px 0; }
.lb-row {
  display: grid; grid-template-columns: 40px 1fr auto auto;
  align-items: center; gap: 12px;
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius-sm); padding: 10px 14px;
  transition: transform .2s ease, border-color .2s ease;
  animation: cardIn .4s ease both;
}
.lb-row:hover { transform: translateX(4px); border-color: #7c5cff88; }
.lb-rank {
  width: 32px; height: 32px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 13px; font-family: var(--font-mono);
  background: linear-gradient(135deg, var(--accent), var(--accent-2));
  color: #0b1020;
}
.lb-rank.gold   { background: linear-gradient(135deg, #ffd700, #ffb300); }
.lb-rank.silver { background: linear-gradient(135deg, #e5e7eb, #9ca3af); }
.lb-rank.bronze { background: linear-gradient(135deg, #cd7f32, #a0522d); }
.lb-name { font-weight: 700; }
.lb-metric { font-family: var(--font-mono); color: var(--accent-2); font-weight: 700; }
.lb-bar { height: 6px; border-radius: 999px; background: var(--surface-2);
          overflow: hidden; min-width: 120px; }
.lb-bar > div {
  height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, var(--accent), var(--accent-2));
  transition: width .8s cubic-bezier(.2,.8,.2,1);
}

.block-container { padding-top: 1.2rem !important; padding-bottom: 2rem !important; }
</style>
"""

st.markdown(BOOTSTRAP_CDN + CUSTOM_CSS, unsafe_allow_html=True)


# ===========================================================================
# 2. UI HELPERS
# ===========================================================================
def hero(title, subtitle, eyebrow="NLP - WEEK 2", badges=None):
    b = ""
    if badges:
        b = '<div class="hero-badges">' + "".join(
            f'<span class="badge">{x}</span>' for x in badges
        ) + "</div>"
    st.markdown(
        f'<div class="hero"><div class="hero-eyebrow">{eyebrow}</div>'
        f'<div class="hero-title">{title}</div>'
        f'<p class="hero-sub">{subtitle}</p>{b}</div>',
        unsafe_allow_html=True,
    )


def section(title, hint=""):
    h = f'<div class="hint">{hint}</div>' if hint else ""
    st.markdown(
        f'<div class="section-title"><span class="dot"></span>'
        f'<span class="txt">{title}</span>{h}</div>',
        unsafe_allow_html=True,
    )


def metrics(items):
    cards = "".join(
        f'<div class="metric-card"><div class="metric-label">{a}</div>'
        f'<div class="metric-value">{b}</div><div class="metric-sub">{c}</div></div>'
        for a, b, c in items
    )
    st.markdown(f'<div class="metric-strip">{cards}</div>', unsafe_allow_html=True)


def glass(html):
    st.markdown(f'<div class="glass-card">{html}</div>', unsafe_allow_html=True)


def leaderboard(rows):
    html = '<div class="leaderboard">'
    for i, (name, val) in enumerate(rows):
        cls = ["gold", "silver", "bronze"][i] if i < 3 else ""
        width = min(100, int(val * 100))
        html += (
            f'<div class="lb-row">'
            f'<div class="lb-rank {cls}">#{i+1}</div>'
            f'<div class="lb-name">{name}</div>'
            f'<div class="lb-metric">{val:.4f}</div>'
            f'<div class="lb-bar"><div style="width:{width}%"></div></div>'
            f'</div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def style_fig(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Inter, sans-serif", color="#eef2ff"),
        legend=dict(font=dict(color="#eef2ff")),
        xaxis=dict(gridcolor="rgba(255,255,255,.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,.08)"),
    )
    return fig


def make_pca_2d(vectors):
    return PCA(n_components=2, random_state=42).fit_transform(vectors)


def make_tsne_2d(vectors):
    n = vectors.shape[0]
    perplexity = max(2, min(30, n - 1))
    return TSNE(
        n_components=2, perplexity=perplexity, random_state=42, init="pca"
    ).fit_transform(vectors)


def make_tsne_3d(vectors):
    n = vectors.shape[0]
    perplexity = max(2, min(30, n - 1))
    return TSNE(
        n_components=3, perplexity=perplexity, random_state=42, init="pca"
    ).fit_transform(vectors)


def scatter_2d_plot(words, coords, groups, title):
    df = pd.DataFrame({
        "x": coords[:, 0], "y": coords[:, 1],
        "word": words, "group": groups,
    })
    fig = px.scatter(
        df, x="x", y="y", text="word", color="group",
        title=title, height=560,
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(size=11, line=dict(width=1, color="#0b1020")),
    )
    fig.update_layout(showlegend=True)
    return style_fig(fig)


def scatter_3d_plot(words, coords, groups, title):
    df = pd.DataFrame({
        "x": coords[:, 0], "y": coords[:, 1], "z": coords[:, 2],
        "word": words, "group": groups,
    })
    fig = px.scatter_3d(
        df, x="x", y="y", z="z", text="word", color="group",
        title=title, height=640,
    )
    fig.update_traces(
        marker=dict(size=6, line=dict(width=1, color="#0b1020")),
        textposition="top center",
    )
    fig.update_layout(
        scene=dict(
            xaxis=dict(gridcolor="rgba(255,255,255,.1)", color="#a7b0c8"),
            yaxis=dict(gridcolor="rgba(255,255,255,.1)", color="#a7b0c8"),
            zaxis=dict(gridcolor="rgba(255,255,255,.1)", color="#a7b0c8"),
        ),
    )
    return style_fig(fig)


# ===========================================================================
# 3. CACHED LOADERS & CORPUS
# ===========================================================================
SMALL_CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "a quick brown dog jumps over the lazy fox",
    "the king and the queen walked in the garden",
    "a man and a woman talked near the palace",
    "the prince and princess lived in the castle",
    "the cat sat on the mat",
    "the dog chased the cat around the yard",
    "a man is a king when he behaves wisely",
    "a woman is a queen when she rules kindly",
    "the fox and the dog are both quick animals",
    "the sun rises in the east and sets in the west",
    "the moon is bright at night",
    "rain fell on the roof of the old house",
]

GLOVE_PATH = find_glove_file()


@st.cache_resource(show_spinner="Loading local GloVe vectors...")
def load_full_glove(path_str: str):
    return load_glove(path_str, limit=None)


@st.cache_resource
def get_offline_model():
    return get_offline_glove()


@st.cache_resource
def get_small_w2v(vector_size=100, window=5, sg=1, epochs=50):
    sents = [tokenize(s) for s in SMALL_CORPUS]
    return train_word2vec(sents, vector_size=vector_size, window=window,
                          min_count=1, sg=sg, epochs=epochs)


# ===========================================================================
# 4. SIDEBAR
# ===========================================================================
st.sidebar.markdown(
    '<div style="padding:8px 4px 14px 4px;">'
    '<div style="font-size:11px;letter-spacing:.18em;text-transform:uppercase;'
    'color:#22d3ee;font-weight:800;">Word2Vec</div>'
    '<div style="font-size:22px;font-weight:800;line-height:1.1;'
    'font-family:Space Grotesk,Inter,sans-serif;'
    'background:linear-gradient(90deg,#fff,#22d3ee);'
    '-webkit-background-clip:text;background-clip:text;'
    '-webkit-text-fill-color:transparent;">Studio</div></div>',
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigate",
    [
        "1. Train Word2Vec (Small Corpus)",
        "2. Pre-trained GloVe",
        "3. Visualize Embeddings",
        "4. Spam Detection: TF-IDF vs Word2Vec",
        "5. Word Similarity & Analogies",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"<div style='font-size:12px;line-height:1.8;color:#a7b0c8;'>"
    f"<b style='color:#eef2ff;'>Local assets</b><br>"
    f"GloVe: <code style='color:#22d3ee;'>{GLOVE_PATH.name if GLOVE_PATH else 'not found'}</code>"
    f"</div>",
    unsafe_allow_html=True,
)

# ===========================================================================
# 5. PAGE 1 - TRAIN WORD2VEC
# ===========================================================================
if page.startswith("1."):
    hero(
        "Train Word2Vec on Small Corpus",
        "Build a Skip-gram or CBOW model with Gensim, inspect vocabulary, query nearest neighbours, and view embeddings.",
        badges=["Gensim", "Skip-gram", "CBOW", "PCA", "t-SNE"],
    )
    tabs = st.tabs(["Train & Explore", "Nearest Words Chart", "PCA 2-D", "t-SNE 2-D"])

    with tabs[0]:
        section("Hyper-parameters", "vector_size - window - sg - epochs")
        c1, c2, c3, c4 = st.columns(4)
        vector_size = c1.slider("vector_size", 10, 300, 100, step=10)
        window = c2.slider("window", 2, 10, 5)
        sg = c3.selectbox("sg (1 = Skip-gram, 0 = CBOW)", [1, 0])
        epochs = c4.slider("epochs", 5, 200, 50, step=5)

        with st.expander("Show training corpus"):
            st.code("\n".join(SMALL_CORPUS), language="text")

        if st.button("Train Word2Vec"):
            sents = [tokenize(s) for s in SMALL_CORPUS]
            bar = st.progress(0, text="Preparing corpus...")
            time.sleep(0.15)
            bar.progress(20, text="Building vocabulary...")
            model = train_word2vec(
                sents, vector_size=vector_size, window=window,
                min_count=1, sg=sg, epochs=epochs,
            )
            bar.progress(100, text="Done")
            st.session_state["small_w2v"] = model

        if "small_w2v" not in st.session_state:
            st.session_state["small_w2v"] = get_small_w2v()

        m = st.session_state["small_w2v"]
        metrics([
            ("Sentences", len(SMALL_CORPUS), "training corpus"),
            ("Vocabulary", len(m.wv), "unique tokens"),
            ("Dimension", m.vector_size, "vector size"),
            ("Architecture", "Skip-gram" if sg else "CBOW", f"sg = {sg}"),
        ])

        section("Explore Nearest Words", "most_similar()")
        word = st.selectbox("Choose a word", m.wv.index_to_key, key="p1_word")
        neighbors = m.wv.most_similar(word, topn=8)
        st.dataframe(
            pd.DataFrame(neighbors, columns=["word", "similarity"]).style.format(
                {"similarity": "{:.4f}"}
            ),
            use_container_width=True,
        )

    with tabs[1]:
        m = st.session_state.get("small_w2v") or get_small_w2v()
        section("Nearest Neighbours Bar Chart", "top-10")
        word = st.selectbox("Word for the chart", m.wv.index_to_key, key="p1_chart")
        neighbors = pd.DataFrame(m.wv.most_similar(word, topn=10), columns=["word", "similarity"])
        fig = px.bar(
            neighbors, x="similarity", y="word", orientation="h",
            color="similarity",
            color_continuous_scale=[[0, "#f472b6"], [1, "#7c5cff"]],
            title=f"Nearest neighbours of '{word}'",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with tabs[2]:
        m = st.session_state.get("small_w2v") or get_small_w2v()
        section("Small Corpus Embeddings - PCA 2-D", "PCA")
        words = [w for w in ["king", "queen", "man", "woman", "prince", "princess",
                             "dog", "cat", "fox", "quick"] if w in m.wv]
        if len(words) >= 3:
            vectors = np.vstack([m.wv[w] for w in words])
            coords = make_pca_2d(vectors)
            groups = [
                "royal" if w in {"king", "queen", "prince", "princess"}
                else "animal" if w in {"dog", "cat", "fox"}
                else "other" for w in words
            ]
            st.plotly_chart(
                scatter_2d_plot(words, coords, groups, "Word Embeddings (PCA 2-D)"),
                use_container_width=True,
            )

    with tabs[3]:
        m = st.session_state.get("small_w2v") or get_small_w2v()
        section("Small Corpus Embeddings - t-SNE 2-D", "t-SNE")
        words = [w for w in ["king", "queen", "man", "woman", "prince", "princess",
                             "dog", "cat", "fox", "quick"] if w in m.wv]
        if len(words) >= 3:
            vectors = np.vstack([m.wv[w] for w in words])
            coords = make_tsne_2d(vectors)
            groups = [
                "royal" if w in {"king", "queen", "prince", "princess"}
                else "animal" if w in {"dog", "cat", "fox"}
                else "other" for w in words
            ]
            st.plotly_chart(
                scatter_2d_plot(words, coords, groups, "Word Embeddings (t-SNE 2-D)"),
                use_container_width=True,
            )


# ===========================================================================
# 6. PAGE 2 - GLOVE
# ===========================================================================
elif page.startswith("2."):
    hero(
        "Pre-trained GloVe (100-D)",
        "Explore nearest words, cosine similarity, and pairwise heatmaps using your local 331 MB GloVe file.",
        badges=["GloVe 6B", "100-D", "Cosine", "Heatmap"],
    )

    if GLOVE_PATH is None:
        st.warning("Local glove.6B.100d.txt not found. Using built-in 16-D model.")
        kv = get_offline_model()
        model_label = "Built-in 16-D fallback"
    else:
        kv = load_full_glove(str(GLOVE_PATH))
        model_label = f"{GLOVE_PATH.name}"

    metrics([
        ("Vocabulary", f"{len(kv.index_to_key):,}", "words loaded"),
        ("Dimension", kv.vector_size, "dense floats"),
        ("Source", model_label, "loaded from disk"),
    ])

    tabs = st.tabs(["Explore Word", "Similarity Bar Chart", "Similarity Heatmap"])

    with tabs[0]:
        section("Nearest Words", "most_similar()")
        word = st.text_input("Enter a word", "king", label_visibility="collapsed")
        if word and word.lower() in kv:
            topn = st.slider("top-n", 1, 20, 10)
            sims = kv.most_similar(word.lower(), topn=topn)
            st.dataframe(
                pd.DataFrame(sims, columns=["word", "cosine"]).style.format(
                    {"cosine": "{:.4f}"}
                ),
                use_container_width=True,
            )
            with st.expander("Manual cosine similarity check"):
                other = st.text_input("Compare with", "queen")
                if other.lower() in kv:
                    st.metric(f"cosine({word}, {other})",
                              f"{kv.similarity(word.lower(), other.lower()):.4f}")
        elif word:
            st.warning(f"'{word}' not in vocabulary.")

    with tabs[1]:
        section("Similarity Bar Chart", "top-10 nearest")
        word = st.text_input("Word for bar chart", "king", key="p2_bar")
        if word and word.lower() in kv:
            sims = pd.DataFrame(kv.most_similar(word.lower(), topn=10), columns=["word", "cosine"])
            fig = px.bar(
                sims, x="cosine", y="word", orientation="h",
                color="cosine",
                color_continuous_scale=[[0, "#22d3ee"], [1, "#7c5cff"]],
                title=f"Nearest neighbours of '{word}'",
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style_fig(fig), use_container_width=True)
        elif word:
            st.warning(f"'{word}' not in vocabulary.")

    with tabs[2]:
        section("Similarity Heatmap", "pairwise cosine")
        default = "king, queen, man, woman, prince, princess, paris, france, london, england"
        words_in = st.text_area("Words (comma separated)", default, height=70)
        words = [w.strip().lower() for w in words_in.split(",") if w.strip() and w.strip().lower() in kv]
        if len(words) >= 2:
            mat = np.array([[kv.similarity(a, b) for b in words] for a in words])
            fig = px.imshow(
                mat, x=words, y=words, text_auto=".2f",
                color_continuous_scale=[[0, "#0b1020"], [0.5, "#22d3ee"], [1, "#7c5cff"]],
                zmin=-1, zmax=1, title="Pairwise cosine similarity",
            )
            fig.update_layout(height=500)
            st.plotly_chart(style_fig(fig), use_container_width=True)
        else:
            st.info("Enter at least 2 valid words.")

# ===========================================================================
# 7. PAGE 3 - VISUALIZE (PCA / t-SNE side-by-side + dropdown switcher)
# ===========================================================================
elif page.startswith("3."):
    hero(
        "Visualize Embeddings: PCA vs t-SNE",
        "Compare linear global variance (PCA) with non-linear local neighborhoods (t-SNE) "
        "using a dropdown switcher or side-by-side view.",
        badges=["PCA", "t-SNE", "Comparison", "Explained Variance"],
    )

    # -----------------------------------------------------------------------
    # Controls row
    # -----------------------------------------------------------------------
    c1, c2, c3 = st.columns([1, 1, 2])

    source = c1.radio(
        "Embedding Model",
        [
            "Local GloVe (100-D)",
            "Built-in 16-D",
            "Trained Word2Vec (Small Corpus)",
        ],
    )

    view_mode = c2.selectbox(
        "Visualization Mode",
        [
            "Side-by-side comparison (PCA vs t-SNE)",
            "PCA only (2-D)",
            "t-SNE only (2-D)",
        ],
        index=0,
    )

    default_words = (
        "king, queen, man, woman, prince, princess, "
        "dog, cat, fox, paris, france, london, england"
    )
    words_in = c3.text_area("Words (comma separated)", default_words, height=80)
    words = [w.strip().lower() for w in words_in.split(",") if w.strip()]

    # -----------------------------------------------------------------------
    # Resolve model
    # -----------------------------------------------------------------------
    if source.startswith("Local GloVe") and GLOVE_PATH:
        kv = load_full_glove(str(GLOVE_PATH))
    elif source.startswith("Built-in"):
        kv = get_offline_model()
    else:
        m = st.session_state.get("small_w2v") or get_small_w2v()
        kv = m.wv

    keep = [w for w in words if w in kv]
    missing = [w for w in words if w not in kv]
    if missing:
        st.warning(f"Skipping words not in vocabulary: {missing}")

    if len(keep) < 3:
        st.warning("Enter at least 3 valid words to visualize.")
        st.stop()

    # Group labels for color coding
    def word_group(w: str) -> str:
        if w in {"king", "queen", "prince", "princess", "man", "woman"}:
            return "Royalty / Gender"
        if w in {"dog", "cat", "fox", "lion", "tiger", "bird"}:
            return "Animals"
        if w in {"paris", "france", "london", "england", "berlin", "germany", "tokyo", "japan"}:
            return "Places"
        if w in {"free", "win", "winner", "prize", "claim", "urgent", "offer"}:
            return "Spam Keywords"
        return "Other"

    groups = [word_group(w) for w in keep]
    vectors = np.vstack([np.asarray(kv[w], dtype=np.float32).ravel() for w in keep])

    # -----------------------------------------------------------------------
    # Compute projections
    # -----------------------------------------------------------------------
    pca_model = PCA(n_components=2, random_state=42)
    pca_coords = pca_model.fit_transform(vectors)
    pca_var = pca_model.explained_variance_ratio_ * 100  # percentages

    n = vectors.shape[0]
    perplexity = max(2, min(30, n - 1))
    tsne_model = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    tsne_coords = tsne_model.fit_transform(vectors)

    # -----------------------------------------------------------------------
    # Metric strip: explained variance & neighborhood summary
    # -----------------------------------------------------------------------
    metrics([
        ("Words", len(keep), "plotted points"),
        ("PCA PC1", f"{pca_var[0]:.1f}%", "variance explained"),
        ("PCA PC2", f"{pca_var[1]:.1f}%", "variance explained"),
        ("t-SNE Perplexity", perplexity, "local neighborhood size"),
    ])

    # -----------------------------------------------------------------------
    # Helper: build scatter figures
    # -----------------------------------------------------------------------
    def build_scatter(coords, title, xlabel, ylabel):
        df_plot = pd.DataFrame({
            "x": coords[:, 0],
            "y": coords[:, 1],
            "word": keep,
            "group": groups,
        })
        fig = px.scatter(
            df_plot,
            x="x", y="y",
            text="word",
            color="group",
            hover_data={"word": True, "group": True, "x": ":.2f", "y": ":.2f"},
            title=title,
            height=520,
            color_discrete_sequence=[
                "#7c5cff", "#22d3ee", "#f472b6",
                "#34d399", "#fbbf24", "#a78bfa",
            ],
        )
        fig.update_traces(
            textposition="top center",
            marker=dict(size=12, line=dict(width=1.5, color="#0b1020")),
        )
        fig.update_layout(
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        return style_fig(fig)

    # -----------------------------------------------------------------------
    # VIEW 1: Side-by-side comparison
    # -----------------------------------------------------------------------
    if view_mode.startswith("Side-by-side"):
        section("Side-by-Side Comparison", "PCA (global) vs t-SNE (local)")
        col_left, col_right = st.columns(2)

        with col_left:
            fig_pca = build_scatter(
                pca_coords,
                f"PCA (linear, global variance)",
                f"PC1 ({pca_var[0]:.1f}%)",
                f"PC2 ({pca_var[1]:.1f}%)",
            )
            st.plotly_chart(fig_pca, use_container_width=True)
            glass(
                "<p style='margin:0;color:#a7b0c8;font-size:13px;line-height:1.6;'>"
                "<b style='color:#eef2ff;'>PCA:</b> Linear projection onto directions of "
                "maximum variance. Axis labels show explained variance %. "
                "Distances between far clusters are meaningful."
                "</p>"
            )

        with col_right:
            fig_tsne = build_scatter(
                tsne_coords,
                f"t-SNE (non-linear, local neighborhoods)",
                "Dimension 1 (arbitrary)",
                "Dimension 2 (arbitrary)",
            )
            st.plotly_chart(fig_tsne, use_container_width=True)
            glass(
                "<p style='margin:0;color:#a7b0c8;font-size:13px;line-height:1.6;'>"
                "<b style='color:#eef2ff;'>t-SNE:</b> Non-linear projection that preserves "
                f"local neighborhoods (perplexity = {perplexity}). "
                "Tight clusters = semantically similar words. Axes have no unit meaning."
                "</p>"
            )

        # Explained variance breakdown
        section("PCA Explained Variance Breakdown", "why PC1/PC2 matter")
        var_df = pd.DataFrame({
            "component": ["PC1", "PC2"],
            "variance_%": pca_var,
        })
        fig_var = px.bar(
            var_df,
            x="component",
            y="variance_%",
            color="component",
            text_auto=".2f",
            color_discrete_sequence=["#7c5cff", "#22d3ee"],
            title="Explained variance per PCA component",
        )
        fig_var.update_layout(showlegend=False, yaxis_title="Variance explained (%)")
        st.plotly_chart(style_fig(fig_var), use_container_width=True)

    # -----------------------------------------------------------------------
    # VIEW 2: PCA only
    # -----------------------------------------------------------------------
    elif view_mode.startswith("PCA only"):
        section("PCA 2-D Projection", "linear / global variance")
        fig_pca = build_scatter(
            pca_coords,
            "Word Embeddings - PCA 2-D",
            f"PC1 ({pca_var[0]:.1f}% variance)",
            f"PC2 ({pca_var[1]:.1f}% variance)",
        )
        st.plotly_chart(fig_pca, use_container_width=True)

        var_df = pd.DataFrame({
            "component": ["PC1", "PC2"],
            "variance_%": pca_var,
        })
        fig_var = px.bar(
            var_df,
            x="component",
            y="variance_%",
            color="component",
            text_auto=".2f",
            color_discrete_sequence=["#7c5cff", "#22d3ee"],
            title="Explained variance per component",
        )
        fig_var.update_layout(showlegend=False, yaxis_title="Variance (%)")
        st.plotly_chart(style_fig(fig_var), use_container_width=True)

    # -----------------------------------------------------------------------
    # VIEW 3: t-SNE only
    # -----------------------------------------------------------------------
    else:
        section("t-SNE 2-D Projection", "non-linear / local neighborhoods")
        fig_tsne = build_scatter(
            tsne_coords,
            "Word Embeddings - t-SNE 2-D",
            "Dimension 1 (arbitrary units)",
            "Dimension 2 (arbitrary units)",
        )
        st.plotly_chart(fig_tsne, use_container_width=True)
        glass(
            "<p style='margin:0;color:#a7b0c8;font-size:13px;line-height:1.6;'>"
            f"<b style='color:#eef2ff;'>t-SNE parameters:</b> perplexity = {perplexity} "
            f"(clamped to n-1 = {n - 1}). Words that share context form tight local clusters. "
            "Distances between different clusters are not directly comparable."
            "</p>"
        )

    # -----------------------------------------------------------------------
    # Compact comparison table
    # -----------------------------------------------------------------------
    section("PCA vs t-SNE Quick Reference", "how to read the plots")
    st.markdown(
        '<table class="cmp-table"><thead><tr>'
        '<th>Property</th><th>PCA</th><th>t-SNE</th></tr></thead><tbody>'
        '<tr><td>Type</td><td>Linear</td><td>Non-linear (probabilistic)</td></tr>'
        '<tr><td>Preserves</td><td>Global variance & distances</td><td>Local neighborhoods / clusters</td></tr>'
        '<tr><td>Axes meaning</td><td>Variance % explained</td><td>Arbitrary units</td></tr>'
        '<tr><td>Speed</td><td>Very fast</td><td>Slower</td></tr>'
        '<tr><td>Determinism</td><td>Deterministic</td><td>Stochastic (random init)</td></tr>'
        '<tr><td>Best for</td><td>Overall structure & preprocessing</td><td>Discovering tight semantic groups</td></tr>'
        '</tbody></table>',
        unsafe_allow_html=True,
    )

# ===========================================================================
# 8. PAGE 4 - SPAM DETECTION
# ===========================================================================
elif page.startswith("4."):
    hero(
        "Spam Detection: TF-IDF vs Word2Vec",
        "Compare TF-IDF and Word2Vec features on spam.csv using LinearSVC and Logistic Regression.",
        badges=["SMS Spam", "TF-IDF", "Word2Vec", "LinearSVC", "LogReg"],
    )
    try:
        df = load_spam()
    except Exception as e:
        st.error(f"Could not load spam.csv: {e}")
        st.stop()

    metrics([
        ("Messages", f"{len(df):,}", "total rows"),
        ("Spam rate", f"{df['label_bin'].mean():.2%}", "label=spam"),
        ("Ham rate", f"{1 - df['label_bin'].mean():.2%}", "label=ham"),
    ])

    tabs = st.tabs(["Dataset Overview", "Run Comparison", "Results", "Leaderboard", "Feature Comparison"])

    with tabs[0]:
        section("Sample Messages")
        st.dataframe(df[["label", "text"]].head(8), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            section("Class Balance", "donut")
            bal = df["label"].value_counts()
            fig = px.pie(values=bal.values, names=bal.index, hole=0.6,
                         color_discrete_sequence=["#22d3ee", "#7c5cff"])
            st.plotly_chart(style_fig(fig), use_container_width=True)
        with c2:
            section("Length Distribution", "tokens per message")
            fig2 = px.histogram(x=df["text"].str.split().str.len(), nbins=40,
                                color_discrete_sequence=["#7c5cff"])
            fig2.update_layout(xaxis_title="tokens", yaxis_title="count")
            st.plotly_chart(style_fig(fig2), use_container_width=True)

    with tabs[1]:
        section("Configure & Run Comparison")
        emb_choice = st.radio(
            "Word2Vec Embedding Source",
            ["Local GloVe 100-D", "Train Word2Vec on SMS"],
            horizontal=True,
        )
        if emb_choice.startswith("Train"):
            c1, c2, c3 = st.columns(3)
            vs = c1.slider("Vector Size", 50, 300, 100, step=50)
            ep = c2.slider("Epochs", 5, 50, 15)
            sg = c3.selectbox("sg (1 = Skip-gram)", [1, 0])

        if st.button("Run Comparison"):
            train_txt, test_txt, y_tr, y_te = split_data(df)
            if emb_choice.startswith("Train"):
                with st.spinner("Training Word2Vec on SMS corpus..."):
                    model = train_word2vec(
                        [tokenize(t) for t in train_txt],
                        vector_size=vs, window=5, min_count=2, sg=sg, epochs=ep,
                    )
                kv_sms, vs_used = model.wv, vs
            else:
                if GLOVE_PATH:
                    kv_sms = load_full_glove(str(GLOVE_PATH))
                else:
                    kv_sms = get_offline_model()
                vs_used = kv_sms.vector_size

            with st.spinner("Evaluating classifiers..."):
                results = run_comparison(train_txt, test_txt, y_tr, y_te, kv_sms, vs_used)
            st.session_state["spam_results"] = results
            st.success("Comparison finished. Open the Results tab.")

    with tabs[2]:
        if "spam_results" not in st.session_state:
            st.info("Run a comparison on the Run Comparison tab first.")
        else:
            res = st.session_state["spam_results"]
            summary = pd.DataFrame(
                [{k: v[k] for k in ("accuracy", "precision", "recall", "f1")} for v in res.values()],
                index=list(res.keys()),
            ).round(4)
            section("Summary Metrics", "accuracy - precision - recall - F1")
            st.dataframe(summary.style.background_gradient(cmap="viridis", axis=0), use_container_width=True)
            st.bar_chart(summary[["accuracy", "f1"]])

            section("Per-class Precision / Recall / F1", "grouped bars")
            rows = []
            for name, r in res.items():
                for line in r["report"].splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and parts[0] in {"ham", "spam"}:
                        rows.append({
                            "model": name, "class": parts[0],
                            "precision": float(parts[1]),
                            "recall": float(parts[2]),
                            "f1": float(parts[3]),
                        })
            if rows:
                perf = pd.DataFrame(rows)
                fig = px.bar(
                    perf, x="model", y=["precision", "recall", "f1"],
                    barmode="group",
                    color_discrete_sequence=["#7c5cff", "#22d3ee", "#f472b6"],
                )
                fig.update_layout(legend_title_text="metric")
                st.plotly_chart(style_fig(fig), use_container_width=True)

            section("Confusion Matrices", "per model")
            for name, r in res.items():
                with st.expander(name):
                    cm = pd.DataFrame(r["confusion"], index=["ham", "spam"], columns=["pred ham", "pred spam"])
                    fig_cm = px.imshow(
                        cm, text_auto=True,
                        color_continuous_scale=[[0, "#0b1020"], [1, "#7c5cff"]],
                        title=f"Confusion matrix - {name}",
                    )
                    st.plotly_chart(style_fig(fig_cm), use_container_width=True)

    with tabs[3]:
        if "spam_results" not in st.session_state:
            st.info("Run a comparison on the Run Comparison tab first.")
        else:
            res = st.session_state["spam_results"]
            section("Leaderboard", "ranked by F1")
            rows = sorted([(name, r["f1"]) for name, r in res.items()], key=lambda x: -x[1])
            leaderboard(rows)
            best_name, best_f1 = rows[0]
            glass(
                f"<p style='margin:0;color:#a7b0c8;line-height:1.7;'>"
                f"<b style='color:#eef2ff;'>{best_name}</b> leads with "
                f"<span style='font-family:var(--font-mono);color:#22d3ee;'>F1 = {best_f1:.4f}</span>. "
                f"TF-IDF usually wins on short SMS because spam relies on specific high-signal keywords."
                f"</p>"
            )

    with tabs[4]:
        section("TF-IDF vs Word2Vec Feature Comparison", "qualitative")
        st.markdown(
            '<table class="cmp-table"><thead><tr>'
            '<th>Aspect</th><th>TF-IDF</th><th>Word2Vec / GloVe</th></tr></thead><tbody>'
            '<tr><td>Feature type</td><td>Sparse, high-dim, interpretable</td>'
            '<td>Dense, low-dim, semantic</td></tr>'
            '<tr><td>Short-text sensitivity</td><td><span class="pill pill-win">Strong</span></td>'
            '<td><span class="pill pill-lose">Weak</span> (mean-pooling loses order)</td></tr>'
            '<tr><td>Semantic generalisation</td><td><span class="pill pill-lose">None</span></td>'
            '<td><span class="pill pill-win">Yes</span> (similar words share vectors)</td></tr>'
            '<tr><td>SMS-spam performance</td><td><span class="pill pill-win">Typically higher</span></td>'
            '<td><span class="pill pill-mid">Close with 100-D GloVe</span></td></tr>'
            '<tr><td>Cost</td><td><span class="pill pill-win">Low</span></td>'
            '<td><span class="pill pill-mid">Medium</span></td></tr>'
            '</tbody></table>',
            unsafe_allow_html=True,
        )


# ===========================================================================
# 9. PAGE 5 - WORD SIMILARITY & ANALOGIES
# ===========================================================================
else:
    hero(
        "Word Similarity & Analogies",
        "Test king - man + woman = queen and custom word analogies on your local GloVe vectors.",
        badges=["GloVe 100-D", "Analogy", "Cosine"],
    )

    if GLOVE_PATH:
        kv = load_full_glove(str(GLOVE_PATH))
        st.caption(f"Using {GLOVE_PATH.name} ({len(kv.index_to_key):,} words, {kv.vector_size}-D)")
    else:
        kv = get_offline_model()
        st.caption("Using built-in 16-D fallback")

    tabs = st.tabs(["Classic Analogy (king - man + woman)", "Custom Analogy"])

    with tabs[0]:
        section("king - man + woman = ?", "most_similar")
        st.code("most_similar(positive=['king','woman'], negative=['man'])", language="python")
        res = analogy(kv, ["king", "woman"], ["man"], topn=5)
        df_a = pd.DataFrame(res, columns=["word", "score"])
        st.dataframe(df_a.style.format({"score": "{:.4f}"}), use_container_width=True)

        fig = px.bar(
            df_a, x="score", y="word", orientation="h",
            color="score",
            color_continuous_scale=[[0, "#22d3ee"], [1, "#7c5cff"]],
            title="Analogy result: king - man + woman",
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)

    with tabs[1]:
        section("Custom Analogy", "positive1 + positive2 - negative")
        c1, c2, c3 = st.columns(3)
        p1 = c1.text_input("Positive 1", "king")
        n1 = c2.text_input("Negative", "man")
        p2 = c3.text_input("Positive 2", "woman")
        if st.button("Compute Analogy"):
            res = analogy(kv, [p1, p2], [n1], topn=5)
            if not res:
                st.warning("One or more words not found in vocabulary.")
            else:
                df_c = pd.DataFrame(res, columns=["word", "score"])
                st.dataframe(df_c.style.format({"score": "{:.4f}"}), use_container_width=True)
                fig = px.bar(
                    df_c, x="score", y="word", orientation="h",
                    color="score",
                    color_continuous_scale=[[0, "#22d3ee"], [1, "#7c5cff"]],
                    title=f"{p1} + {p2} - {n1}",
                )
                fig.update_layout(yaxis=dict(autorange="reversed"))
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(style_fig(fig), use_container_width=True)