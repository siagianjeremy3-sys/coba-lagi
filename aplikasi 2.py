"""
🏨 StayShield — Hotel Booking Cancellation Intelligence Dashboard
Final Project Data Mining & Visualisasi 2026

Satu file, siap deploy ke Streamlit Community Cloud.
Taruh `Hotel_Reservations.csv` di folder yang sama dengan file ini
(atau unggah lewat sidebar). Model dilatih otomatis & di-cache.
"""
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
st.set_page_config(page_title="StayShield · Hotel Cancellation Dashboard", page_icon="🏨",
                   layout="wide", initial_sidebar_state="expanded")

# ══════════════════════════════════════════════════════════════════ THEME
GOLD, CORAL, TEAL, SKY, VIOLET = "#E0A030", "#E8505B", "#1FA89B", "#4C86E8", "#8B5CF6"
CMAP = {"Canceled": CORAL, "Not_Canceled": TEAL}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

def bg_uri():
    import base64
    for p in ["bg.jpg", "assets/bg.jpg"]:
        if Path(p).exists():
            return "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()
    return None


_BG = bg_uri()
_BGVAR = f'url("{_BG}")' if _BG else "none"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,800&display=swap');
:root { --bg: __BG__; --ink:#2B2433; --muted:#7A6B55; --gold:#E0A030; }
html, body, [class*="css"], .stApp { font-family:'Plus Jakarta Sans',sans-serif; }

/* ---------- LATAR: foto kamar hotel + gradasi terang ---------- */
.stApp { color:var(--ink);
  background:
    radial-gradient(900px 480px at 8% -5%, rgba(255,226,160,.85), transparent 60%),
    radial-gradient(800px 480px at 100% 0%, rgba(255,198,170,.70), transparent 58%),
    linear-gradient(180deg, rgba(255,251,242,.90) 0%, rgba(255,244,224,.86) 55%, rgba(255,236,208,.90) 100%),
    var(--bg);
  background-size:auto,auto,auto,cover; background-position:center,center,center,center top;
  background-attachment:fixed; }
#MainMenu, footer {visibility:hidden;} header[data-testid="stHeader"]{background:transparent;}
.block-container { padding-top:1.6rem; max-width:1320px; }
h1,h2,h3 { font-family:'Fraunces',serif !important; letter-spacing:-.01em; color:var(--ink); }
p, li, label, span { color:inherit; }

/* ---------- ANIMASI ---------- */
@keyframes fadeUp { from {opacity:0; transform:translateY(22px);} to {opacity:1; transform:none;} }
@keyframes slideR { from {opacity:0; transform:translateX(-34px);} to {opacity:1; transform:none;} }
@keyframes floaty { 0%,100% {transform:translateY(0) rotate(-3deg);} 50% {transform:translateY(-14px) rotate(3deg);} }
@keyframes shine { from {background-position:-200% 0;} to {background-position:200% 0;} }
@keyframes marquee { from {transform:translateX(0);} to {transform:translateX(-50%);} }
@keyframes pop { 0% {transform:scale(.92);} 60% {transform:scale(1.04);} 100% {transform:scale(1);} }
.hero, .kpi, .ins, .sec, .verdict { animation: fadeUp .6s cubic-bezier(.2,.8,.2,1) both; }
.kpi:nth-child(1){animation-delay:.05s}
[data-testid="stHorizontalBlock"] > div:nth-child(2) .kpi, [data-testid="stHorizontalBlock"] > div:nth-child(2) .ins {animation-delay:.1s}
[data-testid="stHorizontalBlock"] > div:nth-child(3) .kpi, [data-testid="stHorizontalBlock"] > div:nth-child(3) .ins {animation-delay:.18s}
[data-testid="stHorizontalBlock"] > div:nth-child(4) .kpi, [data-testid="stHorizontalBlock"] > div:nth-child(4) .ins {animation-delay:.26s}
[data-testid="stHorizontalBlock"] > div:nth-child(5) .kpi {animation-delay:.34s}
.stPlotlyChart, div[data-testid="stDataFrame"] { animation: fadeUp .7s .1s cubic-bezier(.2,.8,.2,1) both; }
div[data-baseweb="tab-panel"] { animation: slideR .5s cubic-bezier(.2,.8,.2,1) both; }

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] { background:
    linear-gradient(180deg, rgba(255,250,238,.92), rgba(255,236,206,.94)), var(--bg);
  background-size:cover; background-position:center; border-right:1px solid rgba(224,160,48,.35);
  box-shadow: 8px 0 40px rgba(180,120,30,.12); }
section[data-testid="stSidebar"] * { color:var(--ink); }
.brand { font-family:'Fraunces',serif; font-size:28px; font-weight:800;
  background:linear-gradient(90deg,#B9741A,#E0A030,#B9741A); background-size:200% 100%;
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; animation: shine 4s linear infinite; }
.stars { color:#E0A030; letter-spacing:4px; font-size:13px; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap:8px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  position:relative; overflow:hidden; width:100%; padding:13px 16px; border-radius:16px; cursor:pointer;
  background:rgba(255,255,255,.62); border:1px solid rgba(224,160,48,.28);
  transition: transform .35s cubic-bezier(.2,.9,.3,1.3), box-shadow .3s, border-color .3s; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display:none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {   /* warna yang "bergeser" masuk */
  content:""; position:absolute; inset:0; z-index:0; transform:translateX(-101%);
  background:linear-gradient(90deg,#FFD27A,#FF9F6B); transition: transform .45s cubic-bezier(.2,.9,.3,1); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > * { position:relative; z-index:1; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { font-weight:600; font-size:15px; transition: letter-spacing .3s; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { transform:translateX(8px); border-color:#E0A030;
  box-shadow:0 8px 22px rgba(224,160,48,.30); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover::before { transform:translateX(-82%); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:active { transform:translateX(8px) scale(.97); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { transform:translateX(14px);
  border-color:#E0A030; box-shadow:0 10px 26px rgba(224,160,48,.42); animation: pop .5s ease; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before { transform:translateX(0); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { font-weight:800; letter-spacing:.02em; color:#3B2406; }

/* ---------- HERO ---------- */
.hero { position:relative; overflow:hidden; border-radius:28px; padding:46px 48px; margin-bottom:22px;
  background: linear-gradient(100deg, rgba(255,250,238,.97) 0%, rgba(255,236,200,.90) 42%, rgba(255,214,150,.30) 100%), var(--bg);
  background-size:auto, cover; background-position:center, 78% 46%;
  border:1px solid rgba(224,160,48,.45); box-shadow: 0 22px 60px rgba(190,130,40,.22); }
.hero:before { content:""; position:absolute; right:-70px; top:-90px; width:360px; height:360px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,190,90,.65), transparent 65%); }
.hero:after { content:"🛎️ 🔑 🥂"; position:absolute; right:40px; bottom:14px; font-size:50px; letter-spacing:12px;
  animation: floaty 4.5s ease-in-out infinite; filter: drop-shadow(0 8px 10px rgba(120,70,0,.28)); }
.hero .tag { display:inline-block; padding:6px 15px; border-radius:99px; font-size:12px; font-weight:800;
  letter-spacing:.12em; text-transform:uppercase; color:#fff; background:linear-gradient(90deg,#E0A030,#FF8F6B); }
.hero h1 { font-size:46px; line-height:1.08; margin:14px 0 10px; font-weight:800;
  background:linear-gradient(90deg,#2B2433,#B9741A 75%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p { max-width:640px; color:#5A4C3A; font-size:16px; margin:0; }
.hero .rate { color:#E0A030; letter-spacing:5px; font-size:15px; margin-top:12px; }

/* pita amenitas berjalan */
.ribbon { overflow:hidden; border-radius:16px; margin:0 0 6px; background:linear-gradient(90deg,#FFE3A8,#FFD0B0,#FFE3A8);
  border:1px solid rgba(224,160,48,.4); }
.ribbon div { display:inline-block; white-space:nowrap; padding:11px 0; font-weight:700; color:#6B4A12; animation: marquee 32s linear infinite; }
.ribbon span { margin:0 26px; }

/* ---------- KARTU ---------- */
.kpi { background:linear-gradient(160deg, rgba(255,255,255,.88), rgba(255,247,232,.70));
  border:1px solid rgba(224,160,48,.30); border-radius:20px; padding:20px 22px; height:100%;
  backdrop-filter: blur(10px); transition:transform .3s cubic-bezier(.2,.9,.3,1.3), box-shadow .3s; position:relative; overflow:hidden;
  box-shadow:0 8px 24px rgba(190,130,40,.12); cursor:pointer; }
.kpi:hover { transform: translateY(-8px) scale(1.02); border-color:var(--c); box-shadow:0 18px 38px rgba(190,130,40,.28); }
.kpi:active { transform: scale(.96); }
.kpi:before { content:""; position:absolute; left:0; top:0; bottom:0; width:5px; background:var(--c); transition: width .3s; }
.kpi:hover:before { width:100%; opacity:.10; }
.kpi .l { font-size:12px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:var(--muted); }
.kpi .v { font-family:'Fraunces',serif; font-size:34px; font-weight:800; color:var(--ink); margin:6px 0 2px; }
.kpi .s { font-size:12.5px; color:var(--c); font-weight:700; }
.ins { background:rgba(255,255,255,.72); border:1px solid rgba(224,160,48,.25); border-radius:18px; padding:18px 20px; height:100%;
  transition: transform .3s cubic-bezier(.2,.9,.3,1.3), box-shadow .3s; box-shadow:0 6px 20px rgba(190,130,40,.10); cursor:pointer; }
.ins:hover { transform: translateY(-6px) rotate(-.6deg); box-shadow:0 16px 34px rgba(190,130,40,.25); }
.ins:active { transform: scale(.96); }
.ins .ic { font-size:28px; display:inline-block; transition:transform .4s; } .ins:hover .ic { transform: rotate(18deg) scale(1.25); }
.ins b { color:var(--ink); font-size:15px; }
.ins p { color:#6B5F4A; font-size:13.5px; margin:6px 0 0; line-height:1.5; }
.ins .big { font-family:'Fraunces',serif; font-size:30px; font-weight:800; color:var(--c); }
.sec { display:flex; align-items:center; gap:12px; margin:30px 0 10px; }
.sec span { width:6px; height:28px; border-radius:4px; background:linear-gradient(#E0A030,#FF6B6B); }
.sec h3 { margin:0; font-size:24px; }
.note { color:var(--muted); font-size:13px; margin:-4px 0 14px; }
.verdict { border-radius:22px; padding:26px 30px; border:1px solid; margin-bottom:10px; background:rgba(255,255,255,.7); }
.verdict h2 { margin:0 0 4px; font-size:30px; } .verdict p { margin:0; color:#4A3F35; }

/* ---------- WIDGET & INTERAKSI ---------- */
.stTabs [data-baseweb="tab-list"] { gap:6px; background:rgba(255,255,255,.6); padding:6px; border-radius:14px; border:1px solid rgba(224,160,48,.25); }
.stTabs [data-baseweb="tab"] { border-radius:10px; padding:8px 18px; font-weight:700; color:#8A7A5F; transition: transform .25s cubic-bezier(.2,.9,.3,1.3), background .25s; }
.stTabs [data-baseweb="tab"]:hover { transform: translateY(-3px); background:rgba(255,210,122,.45); }
.stTabs [data-baseweb="tab"]:active { transform: scale(.94); }
.stTabs [aria-selected="true"] { background:linear-gradient(90deg,#FFD27A,#FF9F6B) !important; color:#3B2406 !important; box-shadow:0 6px 16px rgba(224,160,48,.4); animation: pop .4s ease; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stButton>button, .stFormSubmitButton>button, .stDownloadButton>button {
  background:linear-gradient(90deg,#E0A030,#FF8F6B); color:#fff; font-weight:800; border:0; border-radius:14px;
  padding:.65rem 1.7rem; transition: transform .25s cubic-bezier(.2,.9,.3,1.3), box-shadow .25s; }
.stButton>button:hover, .stFormSubmitButton>button:hover, .stDownloadButton>button:hover {
  transform:translateY(-3px) scale(1.03); box-shadow:0 12px 28px rgba(224,160,48,.5); color:#fff; }
.stButton>button:active, .stFormSubmitButton>button:active, .stDownloadButton>button:active { transform: scale(.94); }
div[data-testid="stForm"] { background:rgba(255,255,255,.66); border:1px solid rgba(224,160,48,.30); border-radius:20px; padding:22px; backdrop-filter: blur(8px); }
div[data-testid="stMetric"] { background:rgba(255,255,255,.6); padding:10px 14px; border-radius:14px; border:1px solid rgba(224,160,48,.2); }
</style>
""".replace("__BG__", _BGVAR), unsafe_allow_html=True)



def themed(fig, h=380, legend=True):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.45)",
                      font=dict(family="Plus Jakarta Sans", color="#4A3F35"), height=h,
                      margin=dict(l=10, r=10, t=50, b=10), showlegend=legend,
                      title=dict(font=dict(size=16, color="#2B2433")),
                      legend=dict(orientation="h", y=-0.15, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="rgba(150,110,40,.14)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(150,110,40,.14)", zeroline=False)
    return fig


def plot(fig, h=380, legend=True):
    st.plotly_chart(themed(fig, h, legend), width="stretch")


def kpi(label, value, sub="", color=GOLD):
    return f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def insight(icon, title, big, text, color=GOLD):
    return (f'<div class="ins" style="--c:{color}"><div class="ic">{icon}</div><b>{title}</b>'
            f'<div class="big">{big}</div><p>{text}</p></div>')


def section(title, note=""):
    st.markdown(f'<div class="sec"><span></span><h3>{title}</h3></div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════ DATA
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["total_nights"] = d["no_of_weekend_nights"] + d["no_of_week_nights"]
    d["total_guests"] = d["no_of_adults"] + d["no_of_children"]
    d["has_children"] = (d["no_of_children"] > 0).astype(int)
    d["has_special_request"] = (d["no_of_special_requests"] > 0).astype(int)
    d["has_prev_cancellation"] = (d["no_of_previous_cancellations"] > 0).astype(int)
    arrival = pd.to_datetime(dict(year=d["arrival_year"], month=d["arrival_month"], day=d["arrival_date"]),
                             errors="coerce")
    d["arrival_dayofweek"] = arrival.dt.dayofweek
    d["booking_month"] = (arrival - pd.to_timedelta(d["lead_time"], unit="D")).dt.month
    d["price_per_person"] = d["avg_price_per_room"] / d["total_guests"].clip(lower=1)
    d["total_price"] = d["avg_price_per_room"] * d["total_nights"]
    return d


CAT = ["type_of_meal_plan", "room_type_reserved", "market_segment_type"]
NUM = ["total_nights", "total_guests", "required_car_parking_space", "lead_time", "arrival_month",
       "arrival_dayofweek", "repeated_guest", "no_of_previous_cancellations",
       "no_of_previous_bookings_not_canceled", "avg_price_per_room", "price_per_person",
       "no_of_special_requests", "has_children"]
SKEWED = ["lead_time", "avg_price_per_room", "price_per_person", "no_of_previous_cancellations",
          "no_of_previous_bookings_not_canceled", "total_nights"]
FEATURES = NUM + CAT


@st.cache_data(show_spinner=False)
def prepare(raw: pd.DataFrame):
    df = raw.copy()
    arrival = pd.to_datetime(dict(year=df.arrival_year, month=df.arrival_month, day=df.arrival_date), errors="coerce")
    nights = df.no_of_weekend_nights + df.no_of_week_nights
    ok = arrival.notna() & (nights > 0)
    df = engineer_features(df.loc[ok].reset_index(drop=True))
    df["target"] = (df["booking_status"] == "Canceled").astype(int)
    return df, int((~ok).sum())


def make_prep(linear: bool):
    if linear:
        non_skew = [c for c in NUM if c not in SKEWED]
        return ColumnTransformer([
            ("skew", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                               ("sc", StandardScaler())]), SKEWED),
            ("num", StandardScaler(), non_skew),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    return ColumnTransformer([("num", "passthrough", NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])


def evaluate(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, yh), "Precision": precision_score(y, yh, zero_division=0),
            "Recall": recall_score(y, yh), "F1": f1_score(y, yh), "ROC-AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p), "MCC": matthews_corrcoef(y, yh)}


@st.cache_resource(show_spinner=False)
def train_all(_df: pd.DataFrame, n_rows: int):
    X, y = _df[FEATURES], _df["target"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    models = {
        "Logistic Regression": Pipeline([("prep", make_prep(True)),
            ("clf", LogisticRegression(C=1, max_iter=2000, class_weight="balanced", random_state=SEED))]),
        "Random Forest": Pipeline([("prep", make_prep(False)),
            ("clf", RandomForestClassifier(n_estimators=250, min_samples_leaf=2, max_features="sqrt",
                                           class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
        "XGBoost": Pipeline([("prep", make_prep(False)),
            ("clf", XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=7, subsample=0.85,
                                  colsample_bytree=0.8, min_child_weight=3, scale_pos_weight=spw,
                                  eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=SEED))]),
    }
    probs, metrics, times = {}, {}, {}
    for n, m in models.items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        times[n] = time.time() - t0
        probs[n] = m.predict_proba(Xte)[:, 1]
        metrics[n] = evaluate(yte, probs[n])
    mdf = pd.DataFrame(metrics).T
    best = mdf["F1"].idxmax()
    prec, rec, thr = precision_recall_curve(yte, probs[best])
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    opt_thr = float(thr[np.argmax(f1s[:-1])])
    samp = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    pi = permutation_importance(models[best], samp, yte.loc[samp.index], scoring="roc_auc",
                                n_repeats=3, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"fitur": FEATURES, "importance": pi.importances_mean}).sort_values("importance", ascending=False)
    lr = models["Logistic Regression"]
    coef = pd.DataFrame({"fitur": lr.named_steps["prep"].get_feature_names_out(),
                         "coef": lr.named_steps["clf"].coef_[0]})
    coef["odds_ratio"] = np.exp(coef["coef"])
    return dict(models=models, metrics=mdf, probs=probs, y_test=yte.values, best=best, opt_thr=opt_thr,
                imp=imp, coef=coef, times=times, n_train=len(Xtr), n_test=len(Xte))


# ── sumber data
def locate_csv():
    for p in ["Hotel_Reservations.csv", "hotel_reservations.csv", "data/Hotel_Reservations.csv"]:
        if Path(p).exists():
            return p
    return None


with st.sidebar:
    st.markdown('<div class="brand">🏨 StayShield</div><div class="stars">★★★★★</div>', unsafe_allow_html=True)
    st.caption("Hotel Cancellation Intelligence")
    st.divider()

path = locate_csv()
upl = None
if path is None:
    upl = st.sidebar.file_uploader("Unggah Hotel_Reservations.csv", type="csv")
    if upl is None:
        st.markdown('<div class="hero"><span class="tag">Langkah awal</span><h1>Unggah dataset dulu</h1>'
                    '<p>Letakkan <b>Hotel_Reservations.csv</b> di folder yang sama dengan <code>app.py</code> '
                    '(repo GitHub), atau unggah lewat sidebar.</p></div>', unsafe_allow_html=True)
        st.stop()
raw = pd.read_csv(upl if upl is not None else path)
df, n_removed = prepare(raw)
df["is_canceled"] = df["target"]

with st.spinner("🧠 Melatih 3 model (hanya sekali, hasilnya di-cache)…"):
    R = train_all(df, len(df))
best, M = R["best"], R["metrics"]
bm = M.loc[best]

page = st.sidebar.radio("Navigasi", ["🏠  Beranda", "🔎  Eksplorasi Data", "🤖  Performa Model",
                                      "🎯  Prediksi Reservasi", "📘  Tentang & Kesimpulan"],
                        label_visibility="collapsed")
if st.session_state.get("_pg") != page:
    if "_pg" in st.session_state:
        st.toast(f"Membuka {page.strip()[1:].strip()}", icon="🛎️")
    st.session_state["_pg"] = page
st.sidebar.divider()
st.sidebar.markdown(f"**Model aktif**  \n`{best}`  \nF1 **{bm['F1']:.3f}** · AUC **{bm['ROC-AUC']:.3f}**")
st.sidebar.caption(f"{len(df):,} reservasi bersih · {n_removed} baris tidak valid dibuang")

# ══════════════════════════════════════════════════════════════════ BERANDA
if page.startswith("🏠"):
    st.markdown(f"""<div class="hero"><span class="tag">Data Mining & Visualisasi 2026</span>
    <h1>Prediksi pembatalan<br>reservasi hotel</h1>
    <div class="rate">★★★★★</div><p style="margin-top:8px">Dari {len(df):,} reservasi, {df.is_canceled.mean()*100:.0f}% berakhir batal. Dashboard ini memetakan
    polanya, membandingkan tiga algoritma, dan memberi skor risiko untuk setiap reservasi baru.</p></div>""",
                unsafe_allow_html=True)
    amen = ["🛎️ Concierge", "🔑 Check-in 14.00", "🍽️ Breakfast", "🏊 Pool", "🧳 Bellboy", "🛏️ Suite", "🥂 Lounge", "🚗 Valet", "💆 Spa", "📶 Wi-Fi"]
    st.markdown('<div class="ribbon"><div>' + "".join(f"<span>{x}</span>" for x in amen * 4) + '</div></div>', unsafe_allow_html=True)
    st.write("")
    c = st.columns(5)
    c[0].markdown(kpi("Total reservasi", f"{len(df):,}", "data bersih", SKY), unsafe_allow_html=True)
    c[1].markdown(kpi("Cancel rate", f"{df.is_canceled.mean()*100:.1f}%", f"{df.is_canceled.sum():,} dibatalkan", CORAL), unsafe_allow_html=True)
    c[2].markdown(kpi("Rata-rata lead time", f"{df.lead_time.mean():.0f} hari", f"median {df.lead_time.median():.0f}", GOLD), unsafe_allow_html=True)
    c[3].markdown(kpi("Harga / kamar", f"{df.avg_price_per_room.mean():.1f}", "rata-rata", TEAL), unsafe_allow_html=True)
    c[4].markdown(kpi("ROC-AUC model", f"{bm['ROC-AUC']:.3f}", best, VIOLET), unsafe_allow_html=True)

    # insight dinamis
    seg = df.groupby("market_segment_type").is_canceled.agg(["mean", "size"])
    seg = seg[seg["size"] >= 50]
    top_seg = seg["mean"].idxmax()
    lt_bins = pd.cut(df.lead_time, [-1, 7, 30, 90, 180, 1000], labels=["0-7", "8-30", "31-90", "91-180", ">180"])
    lt_rate = df.groupby(lt_bins, observed=True).is_canceled.mean()
    sr0 = df[df.no_of_special_requests == 0].is_canceled.mean()
    sr1 = df[df.no_of_special_requests > 0].is_canceled.mean()
    rg = df.groupby("repeated_guest").is_canceled.mean()
    section("Temuan utama", "Dihitung langsung dari data, bukan teks statis.")
    i = st.columns(4)
    i[0].markdown(insight("📡", "Kanal paling berisiko", f"{seg.loc[top_seg,'mean']*100:.0f}%",
                          f"Segmen <b>{top_seg}</b> punya cancel rate tertinggi.", CORAL), unsafe_allow_html=True)
    i[1].markdown(insight("⏳", "Lead time >180 hari", f"{lt_rate.iloc[-1]*100:.0f}%",
                          f"Dibanding {lt_rate.iloc[0]*100:.0f}% untuk pemesanan 0–7 hari sebelumnya.", GOLD), unsafe_allow_html=True)
    i[2].markdown(insight("💬", "Permintaan khusus", f"{sr1*100:.0f}%",
                          f"Cancel rate tamu dengan permintaan khusus vs {sr0*100:.0f}% tanpa permintaan.", TEAL), unsafe_allow_html=True)
    i[3].markdown(insight("🔁", "Tamu berulang", f"{rg.get(1, np.nan)*100:.0f}%",
                          f"Hanya segini yang batal, vs {rg.get(0, np.nan)*100:.0f}% tamu baru.", SKY), unsafe_allow_html=True)

    section("Gambaran umum")
    a, b = st.columns([1, 1.5])
    with a:
        d = df.booking_status.value_counts().reset_index()
        f = px.pie(d, names="booking_status", values="count", hole=.62, color="booking_status",
                   color_discrete_map=CMAP, title="Komposisi status reservasi")
        f.update_traces(textinfo="percent", marker=dict(line=dict(color="#FFF8EC", width=3)))
        plot(f, 360)
    with b:
        m = df.groupby("arrival_month").agg(n=("is_canceled", "size"), r=("is_canceled", "mean")).reset_index()
        f = go.Figure()
        f.add_bar(x=m.arrival_month, y=m.n, name="Jumlah reservasi", marker_color="rgba(76,134,232,.45)")
        f.add_scatter(x=m.arrival_month, y=m.r * 100, name="Cancel rate (%)", yaxis="y2", mode="lines+markers",
                      line=dict(color=CORAL, width=3), marker=dict(size=8))
        f.update_layout(title="Volume & cancel rate per bulan kedatangan",
                        yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                        xaxis=dict(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS))
        plot(f, 360)

    section("Faktor paling berpengaruh", f"Permutation importance pada model {best} (penurunan ROC-AUC saat fitur diacak).")
    imp = R["imp"].head(10).iloc[::-1]
    f = px.bar(imp, x="importance", y="fitur", orientation="h", color="importance",
               color_continuous_scale=[[0, "#BFD0F5"], [1, GOLD]])
    f.update_layout(coloraxis_showscale=False, xaxis_title="Penurunan ROC-AUC", yaxis_title="")
    plot(f, 400, False)

# ══════════════════════════════════════════════════════════════════ EKSPLORASI
elif page.startswith("🔎"):
    st.markdown('<div class="hero" style="padding:30px 40px"><span class="tag">Eksplorasi</span>'
                '<h1 style="font-size:36px">Selami datanya</h1><p>Gunakan filter di sidebar; semua grafik ikut berubah.</p></div>',
                unsafe_allow_html=True)
    with st.sidebar.expander("🎛️ Filter data", expanded=True):
        segs = sorted(df.market_segment_type.unique())
        seg = st.multiselect("Segmen pasar", segs, default=segs)
        mon = st.slider("Bulan kedatangan", 1, 12, (1, 12))
        mx = int(df.lead_time.max())
        lt = st.slider("Lead time (hari)", 0, mx, (0, mx))
        yrs = sorted(df.arrival_year.unique())
        yr = st.multiselect("Tahun", yrs, default=yrs)
    d = df[df.market_segment_type.isin(seg) & df.arrival_month.between(*mon) & df.lead_time.between(*lt)
           & df.arrival_year.isin(yr)]
    if d.empty:
        st.warning("Tidak ada data pada filter ini.")
        st.stop()
    c = st.columns(4)
    c[0].markdown(kpi("Reservasi terfilter", f"{len(d):,}", f"{len(d)/len(df)*100:.0f}% dari total", SKY), unsafe_allow_html=True)
    c[1].markdown(kpi("Cancel rate", f"{d.is_canceled.mean()*100:.1f}%", f"{(d.is_canceled.mean()-df.is_canceled.mean())*100:+.1f} pp vs total", CORAL), unsafe_allow_html=True)
    c[2].markdown(kpi("Rata-rata harga", f"{d.avg_price_per_room.mean():.1f}", "per kamar", TEAL), unsafe_allow_html=True)
    c[3].markdown(kpi("Rata-rata malam", f"{d.total_nights.mean():.1f}", "per reservasi", GOLD), unsafe_allow_html=True)
    st.write("")

    t = st.tabs(["Kategori", "Waktu", "Lead time & Harga", "Segmen × Bulan", "Korelasi", "Data"])
    with t[0]:
        col = st.selectbox("Variabel", ["market_segment_type", "type_of_meal_plan", "room_type_reserved",
                                        "repeated_guest", "no_of_special_requests", "has_children",
                                        "required_car_parking_space", "no_of_adults"])
        r = d.groupby(col).is_canceled.agg(["mean", "size"]).reset_index()
        r[col] = r[col].astype(str)
        r["rate"] = r["mean"] * 100
        a, b = st.columns(2)
        f = px.bar(r, x=col, y="rate", text=r.rate.round(1).astype(str) + "%", color="rate",
                   color_continuous_scale=[[0, "#BFD0F5"], [.5, GOLD], [1, CORAL]], title=f"Cancel rate per {col}")
        f.add_hline(y=d.is_canceled.mean() * 100, line_dash="dash", line_color="#5A4A32", opacity=.5)
        f.update_layout(coloraxis_showscale=False, yaxis_title="Cancel rate (%)")
        f.update_traces(textposition="outside")
        with a: plot(f, 400, False)
        f = px.bar(r, x=col, y="size", title="Jumlah reservasi", color_discrete_sequence=[SKY])
        with b: plot(f, 400, False)
    with t[1]:
        a, b = st.columns(2)
        m = d.groupby("arrival_month").agg(n=("is_canceled", "size"), r=("is_canceled", "mean")).reset_index()
        f = go.Figure()
        f.add_bar(x=m.arrival_month, y=m.n, name="Reservasi", marker_color="rgba(76,134,232,.45)")
        f.add_scatter(x=m.arrival_month, y=m.r * 100, name="Cancel rate", yaxis="y2", mode="lines+markers",
                      line=dict(color=CORAL, width=3))
        f.update_layout(title="Per bulan kedatangan", yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%"),
                        xaxis=dict(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS))
        with a: plot(f, 380)
        w = d.groupby("arrival_dayofweek").is_canceled.mean().reindex(range(7)) * 100
        f = px.bar(x=DAYS, y=w.values, title="Cancel rate per hari kedatangan", color=w.values,
                   color_continuous_scale=[[0, "#BFD0F5"], [1, CORAL]])
        f.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="%")
        with b: plot(f, 380, False)
    with t[2]:
        a, b = st.columns(2)
        f = px.violin(d, x="booking_status", y="lead_time", color="booking_status", box=True,
                      color_discrete_map=CMAP, title="Lead time vs status")
        with a: plot(f, 400, False)
        f = px.histogram(d[d.avg_price_per_room < 400], x="avg_price_per_room", color="booking_status", nbins=60,
                         barmode="overlay", opacity=.65, color_discrete_map=CMAP, title="Distribusi harga per kamar")
        with b: plot(f, 400)
        bins = pd.cut(d.lead_time, [-1, 7, 30, 90, 180, 1000], labels=["0-7", "8-30", "31-90", "91-180", ">180"])
        rr = (d.groupby(bins, observed=True).is_canceled.mean() * 100).reset_index()
        rr.columns = ["Lead time (hari)", "rate"]
        f = px.bar(rr, x="Lead time (hari)", y="rate", text=rr.rate.round(1).astype(str) + "%",
                   title="Semakin jauh dipesan, semakin sering batal", color="rate",
                   color_continuous_scale=[[0, TEAL], [1, CORAL]])
        f.update_layout(coloraxis_showscale=False, yaxis_title="Cancel rate (%)")
        plot(f, 360, False)
    with t[3]:
        pv = d.pivot_table(index="market_segment_type", columns="arrival_month", values="is_canceled", aggfunc="mean") * 100
        pv.columns = [MONTHS[int(c) - 1] for c in pv.columns]
        f = px.imshow(pv.round(0), text_auto=True, aspect="auto", color_continuous_scale=[[0, "#FFF1D0"], [.5, GOLD], [1, CORAL]],
                      title="Cancel rate (%) — segmen pasar × bulan kedatangan")
        plot(f, 400, False)
    with t[4]:
        cc = ["lead_time", "avg_price_per_room", "total_nights", "total_guests", "no_of_special_requests", "repeated_guest",
              "no_of_previous_cancellations", "no_of_previous_bookings_not_canceled", "required_car_parking_space",
              "arrival_month", "price_per_person", "target"]
        cr = d[cc].corr()
        f = px.imshow(cr.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                      title="Matriks korelasi (Pearson) — target = Canceled")
        plot(f, 640, False)
    with t[5]:
        st.dataframe(d.drop(columns=["is_canceled", "target"]).head(500), width="stretch", height=380)
        st.download_button("⬇️ Unduh data terfilter (CSV)", d.drop(columns=["is_canceled", "target"]).to_csv(index=False),
                           "hotel_filtered.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════ MODEL
elif page.startswith("🤖"):
    st.markdown(f'<div class="hero" style="padding:30px 40px"><span class="tag">Modeling</span>'
                f'<h1 style="font-size:36px">Tiga model, satu pemenang</h1>'
                f'<p>Hold-out stratified 80:20 ({R["n_train"]:,} latih / {R["n_test"]:,} uji). '
                f'Pemenang berdasarkan F1 kelas Canceled: <b>{best}</b>.</p></div>', unsafe_allow_html=True)
    c = st.columns(5)
    for col, (k, clr) in zip(c, [("Accuracy", SKY), ("Precision", TEAL), ("Recall", GOLD), ("F1", CORAL), ("ROC-AUC", VIOLET)]):
        col.markdown(kpi(k, f"{bm[k]:.3f}", best, clr), unsafe_allow_html=True)
    st.write("")
    t = st.tabs(["Perbandingan", "ROC & PR", "Confusion & Threshold", "Faktor penting"])
    with t[0]:
        long = M.drop(columns="MCC").reset_index().melt(id_vars="index", var_name="Metrik", value_name="Skor")
        f = px.bar(long, x="Metrik", y="Skor", color="index", barmode="group", title="Perbandingan metrik pada data uji",
                   color_discrete_sequence=[SKY, TEAL, GOLD])
        f.update_layout(yaxis_range=[0.5, 1.0], legend_title="")
        plot(f, 420)
        st.dataframe(M.round(4).style.highlight_max(axis=0, color="#BDEBD3"), width="stretch")
        st.caption("Waktu latih (detik): " + " · ".join(f"{k} {v:.1f}s" for k, v in R["times"].items()))
    with t[1]:
        a, b = st.columns(2)
        f, g = go.Figure(), go.Figure()
        for (n, p), clr in zip(R["probs"].items(), [SKY, TEAL, GOLD]):
            fpr, tpr, _ = roc_curve(R["y_test"], p)
            f.add_scatter(x=fpr, y=tpr, name=f"{n} (AUC {M.loc[n,'ROC-AUC']:.3f})", line=dict(color=clr, width=3))
            pr, rc, _ = precision_recall_curve(R["y_test"], p)
            g.add_scatter(x=rc, y=pr, name=f"{n} (AP {M.loc[n,'PR-AUC']:.3f})", line=dict(color=clr, width=3))
        f.add_scatter(x=[0, 1], y=[0, 1], name="Acak", line=dict(dash="dash", color="#999"))
        f.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        g.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
        with a: plot(f, 440)
        with b: plot(g, 440)
    with t[2]:
        sel = st.selectbox("Model", list(R["models"]), index=list(R["models"]).index(best))
        thr = st.slider("Threshold klasifikasi", 0.10, 0.90, 0.50, 0.01,
                        help=f"Threshold F1-optimal untuk {best}: {R['opt_thr']:.2f}")
        p = R["probs"][sel]
        ev = evaluate(R["y_test"], p, thr)
        cm = confusion_matrix(R["y_test"], (p >= thr).astype(int))
        a, b = st.columns([1, 1.2])
        f = px.imshow(cm, text_auto=True, x=["Not Canceled", "Canceled"], y=["Not Canceled", "Canceled"],
                      labels=dict(x="Prediksi", y="Aktual"), color_continuous_scale=[[0, "#FFF1D0"], [1, GOLD]],
                      title=f"Confusion Matrix @ {thr:.2f}")
        with a:
            plot(f, 400, False)
            m1, m2, m3 = st.columns(3)
            m1.metric("Precision", f"{ev['Precision']:.3f}")
            m2.metric("Recall", f"{ev['Recall']:.3f}")
            m3.metric("F1", f"{ev['F1']:.3f}")
        pr, rc, th = precision_recall_curve(R["y_test"], p)
        f1c = 2 * pr * rc / (pr + rc + 1e-12)
        f = go.Figure()
        for y_, n_, c_ in [(pr[:-1], "Precision", TEAL), (rc[:-1], "Recall", CORAL), (f1c[:-1], "F1", GOLD)]:
            f.add_scatter(x=th, y=y_, name=n_, line=dict(color=c_, width=3))
        f.add_vline(x=thr, line_dash="dash", line_color="#5A4A32")
        f.update_layout(title="Trade-off threshold", xaxis_title="Threshold")
        with b: plot(f, 470)
        st.info("💡 Threshold rendah → lebih banyak reservasi berisiko tertangkap (Recall naik) tetapi lebih banyak alarm palsu. "
                "Pilih sesuai biaya kamar kosong vs biaya salah menandai tamu.")
    with t[3]:
        a, b = st.columns(2)
        imp = R["imp"].iloc[::-1]
        f = px.bar(imp, x="importance", y="fitur", orientation="h", color="importance",
                   color_continuous_scale=[[0, "#BFD0F5"], [1, GOLD]], title=f"Permutation importance — {best}")
        f.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="Penurunan ROC-AUC")
        with a: plot(f, 560, False)
        co = R["coef"].reindex(R["coef"].coef.abs().sort_values(ascending=False).index).head(14).iloc[::-1]
        co["arah"] = np.where(co.coef > 0, "Naikkan risiko batal", "Turunkan risiko batal")
        f = px.bar(co, x="coef", y="fitur", orientation="h", color="arah", title="Koefisien Logistic Regression (arah pengaruh)",
                   color_discrete_map={"Naikkan risiko batal": CORAL, "Turunkan risiko batal": TEAL})
        f.update_layout(yaxis_title="", xaxis_title="Koefisien (fitur terstandarisasi)", legend_title="")
        with b: plot(f, 560)

# ══════════════════════════════════════════════════════════════════ PREDIKSI
elif page.startswith("🎯"):
    st.markdown('<div class="hero" style="padding:30px 40px"><span class="tag">Prediksi</span>'
                '<h1 style="font-size:36px">Seberapa berisiko reservasi ini?</h1>'
                '<p>Isi detail reservasi, model memberi probabilitas pembatalan dan simulasi sensitivitasnya.</p></div>',
                unsafe_allow_html=True)
    with st.form("input"):
        a, b, c = st.columns(3)
        with a:
            adults = st.number_input("Jumlah dewasa", 0, 6, 2)
            children = st.number_input("Jumlah anak", 0, 10, 0)
            wk_end = st.number_input("Malam akhir pekan", 0, 10, 1)
            wk_day = st.number_input("Malam hari kerja", 0, 20, 2)
            meal = st.selectbox("Paket makan", sorted(df.type_of_meal_plan.unique()))
        with b:
            room = st.selectbox("Tipe kamar", sorted(df.room_type_reserved.unique()))
            seg_ = st.selectbox("Segmen pasar", sorted(df.market_segment_type.unique()),
                                index=sorted(df.market_segment_type.unique()).index("Online") if "Online" in df.market_segment_type.unique() else 0)
            lead = st.number_input("Lead time (hari)", 0, 600, 60)
            arrival = st.date_input("Tanggal kedatangan", dt.date.today() + dt.timedelta(days=60))
            price = st.number_input("Harga rata-rata per kamar", 0.0, 600.0, 100.0, step=1.0)
        with c:
            parking = st.selectbox("Butuh parkir?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            repeated = st.selectbox("Tamu berulang?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            prev_c = st.number_input("Riwayat pembatalan sebelumnya", 0, 20, 0)
            prev_nc = st.number_input("Riwayat reservasi tidak batal", 0, 60, 0)
            req = st.number_input("Jumlah permintaan khusus", 0, 5, 0)
        thr = st.slider("Threshold klasifikasi", 0.1, 0.9, 0.5, 0.05,
                        help=f"Threshold F1-optimal pada data uji: {R['opt_thr']:.2f}")
        go_btn = st.form_submit_button("🔮  Prediksi sekarang")

    if go_btn:
        if wk_end + wk_day == 0:
            st.error("Total malam menginap harus lebih dari 0.")
            st.stop()
        base = {"no_of_adults": adults, "no_of_children": children, "no_of_weekend_nights": wk_end,
                "no_of_week_nights": wk_day, "type_of_meal_plan": meal, "required_car_parking_space": parking,
                "room_type_reserved": room, "lead_time": lead, "arrival_year": arrival.year,
                "arrival_month": arrival.month, "arrival_date": arrival.day, "market_segment_type": seg_,
                "repeated_guest": repeated, "no_of_previous_cancellations": prev_c,
                "no_of_previous_bookings_not_canceled": prev_nc, "avg_price_per_room": price,
                "no_of_special_requests": req}
        mdl = R["models"][best]
        pr_ = float(mdl.predict_proba(engineer_features(pd.DataFrame([base]))[FEATURES])[0, 1])
        high = pr_ >= thr
        clr = CORAL if high else TEAL
        title = "⚠️ Berisiko dibatalkan" if high else "✅ Kemungkinan tidak dibatalkan"
        advice = ("Pertimbangkan deposit/pembayaran di muka, kirim konfirmasi ulang 7 hari sebelum kedatangan, "
                  "atau terapkan overbooking terkontrol." if high else
                  "Risiko rendah — cukup pantau secara rutin. Tawarkan upgrade atau layanan tambahan untuk mempererat loyalitas.")
        if high:
            st.toast("Risiko tinggi terdeteksi — siapkan konfirmasi ulang!", icon="⚠️")
        else:
            st.balloons()
            st.toast("Reservasi aman 🎉", icon="✅")
        a, b = st.columns([1, 1.2])
        with a:
            st.markdown(f'<div class="verdict" style="background:{clr}22;border-color:{clr}88"><h2 style="color:{clr}">{title}</h2>'
                        f'<p>Probabilitas pembatalan <b>{pr_*100:.1f}%</b> (threshold {thr*100:.0f}%).</p><p style="margin-top:10px">{advice}</p></div>',
                        unsafe_allow_html=True)
        with b:
            g = go.Figure(go.Indicator(mode="gauge+number", value=pr_ * 100, number={"suffix": "%", "font": {"size": 46, "color": "#2B2433"}},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": clr, "thickness": .3},
                                              "bgcolor": "rgba(0,0,0,.04)", "borderwidth": 0,
                                              "steps": [{"range": [0, 30], "color": "rgba(46,196,182,.25)"},
                                                        {"range": [30, 60], "color": "rgba(245,194,107,.25)"},
                                                        {"range": [60, 100], "color": "rgba(255,107,107,.28)"}],
                                              "threshold": {"line": {"color": "#2B2433", "width": 4}, "value": thr * 100}}))
            plot(g, 280, False)

        section("Simulasi sensitivitas", "Bagaimana probabilitas berubah jika satu faktor digeser, faktor lain tetap.")
        s1, s2 = st.columns(2)
        lts = np.arange(0, 451, 10)
        x1 = pd.DataFrame([{**base, "lead_time": int(v)} for v in lts])
        p1 = mdl.predict_proba(engineer_features(x1)[FEATURES])[:, 1] * 100
        f = px.area(x=lts, y=p1, title="Probabilitas batal vs lead time", labels={"x": "Lead time (hari)", "y": "%"},
                    color_discrete_sequence=[CORAL])
        f.add_scatter(x=[lead], y=[pr_ * 100], mode="markers", marker=dict(size=14, color=GOLD, line=dict(color="#fff", width=2)), name="Input Anda")
        with s1: plot(f, 340, False)
        prs = np.arange(0, 401, 10)
        x2 = pd.DataFrame([{**base, "avg_price_per_room": float(v)} for v in prs])
        p2 = mdl.predict_proba(engineer_features(x2)[FEATURES])[:, 1] * 100
        f = px.area(x=prs, y=p2, title="Probabilitas batal vs harga per kamar", labels={"x": "Harga", "y": "%"},
                    color_discrete_sequence=[SKY])
        f.add_scatter(x=[price], y=[pr_ * 100], mode="markers", marker=dict(size=14, color=GOLD, line=dict(color="#fff", width=2)), name="Input Anda")
        with s2: plot(f, 340, False)
        rq = pd.DataFrame([{**base, "no_of_special_requests": int(v)} for v in range(0, 6)])
        p3 = mdl.predict_proba(engineer_features(rq)[FEATURES])[:, 1] * 100
        f = px.bar(x=list(range(6)), y=p3, title="Probabilitas batal vs jumlah permintaan khusus",
                   labels={"x": "Permintaan khusus", "y": "%"}, color=p3, color_continuous_scale=[[0, TEAL], [1, CORAL]])
        f.update_layout(coloraxis_showscale=False)
        plot(f, 300, False)

# ══════════════════════════════════════════════════════════════════ TENTANG
else:
    st.markdown('<div class="hero" style="padding:30px 40px"><span class="tag">Ringkasan</span>'
                '<h1 style="font-size:36px">Tentang proyek & kesimpulan</h1></div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        st.markdown("""### 🎯 Latar belakang
Pembatalan reservasi membuat kamar kosong, pendapatan hilang, dan menyulitkan hotel mengatur okupansi, tarif, serta staf.
Proyek ini membangun model klasifikasi **Canceled vs Not_Canceled** dari atribut yang sudah diketahui saat reservasi dibuat,
lalu mengemasnya dalam dashboard agar manajemen dapat bertindak lebih dini.

### 🧪 Alur kerja
1. **Preprocessing** — validasi tanggal, buang malam = 0, pertahankan harga 0 (segmen *Complementary*), tanpa hapus outlier
2. **Feature engineering** — total malam, total tamu, hari kedatangan, harga per orang, dll.
3. **Feature selection** — Mutual Information, korelasi/VIF, permutation importance
4. **Modeling** — Logistic Regression (baseline), Random Forest, XGBoost
5. **Evaluasi** — Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, MCC + analisis threshold
6. **Deployment** — Streamlit""")
    with b:
        top5 = ", ".join(f"`{x}`" for x in R["imp"].head(5).fitur)
        st.markdown(f"""### 🏁 Kesimpulan (dihitung otomatis)
- **Pola:** cancel rate keseluruhan **{df.is_canceled.mean()*100:.1f}%**. Kanal dengan risiko tertinggi: **{df.groupby('market_segment_type').is_canceled.mean().idxmax()}**; makin panjang lead time, makin sering batal.
- **Model terbaik:** **{best}** — F1 **{bm['F1']:.3f}**, ROC-AUC **{bm['ROC-AUC']:.3f}**, Recall **{bm['Recall']:.3f}** pada data uji.
- **Faktor dominan:** {top5}.
- **Aksi bisnis:** deposit untuk reservasi lead time panjang, konfirmasi ulang, dan overbooking terkontrol berdasarkan skor risiko.

### ⚠️ Catatan
Evaluasi memakai hold-out 80:20 stratified dengan class weight untuk menangani ketidakseimbangan ringan.
Hyperparameter pada dashboard ini ditetapkan tetap agar waktu muat singkat; hasil tuning penuh ada di notebook.""")
    section("Metrik semua model")
    st.dataframe(M.round(4).style.highlight_max(axis=0, color="#BDEBD3"), width="stretch")
    st.caption("Final Project Data Mining & Visualisasi 2026 · dibangun dengan Streamlit, scikit-learn, XGBoost & Plotly")
