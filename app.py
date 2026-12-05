"""
IHSG Next-Day Direction Predictor

Jalankan:
    pip install -r requirements.txt
    python -m streamlit run app.py

Letakkan best_model.joblib di folder yang sama dengan file ini.

PENTING: fungsi rsi(), build_features(), dan kelas Winsorizer di bawah ini harus
IDENTIK dengan yang dipakai di notebook training. Jangan diubah sendiri-sendiri.
Versi scikit-learn harus sama dengan versi pada requirements.txt.
"""

import os
import warnings
from hashlib import sha256
from html import escape
warnings.filterwarnings("ignore", category=UserWarning)

from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin

TRAIN_SKLEARN_VERSION = "1.7.2"


# --------------------------------------------------------------------------
# Kelas kustom yang dirujuk model (harus sama persis dengan notebook training)
# --------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.quantile(X, self.lower, axis=0), np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


# Model di-pickle sebagai __main__.Winsorizer; daftarkan agar joblib menemukannya.
import __main__ as _main
_main.Winsorizer = Winsorizer


# --------------------------------------------------------------------------
# Feature engineering: SALINAN PERSIS dari notebook
# --------------------------------------------------------------------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(df, lag_fx=True):
    X = pd.DataFrame(index=df.index)
    c, h, l, v = df["ihsg_Close"], df["ihsg_High"], df["ihsg_Low"], df["ihsg_Volume"]
    r1 = c.pct_change()

    # --- Teknikal IHSG ---
    for k in (1, 5, 10):
        X[f"ret_{k}d"] = c.pct_change(k)
    for k in (5, 10, 20):
        X[f"close_sma{k}"] = c / c.rolling(k).mean()
        X[f"close_ema{k}"] = c / c.ewm(span=k, adjust=False).mean()
    X["rsi14"] = rsi(c, 14)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    X["macd"], X["macd_signal"] = macd / c, sig / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    X["bb_pctb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    X["stoch_k"] = 100 * (c - ll) / (hh - ll)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    X["atr14_pct"] = tr.rolling(14).mean() / c
    X["vol10"] = r1.rolling(10).std()
    X["volume_chg"] = v.ffill().pct_change().replace([np.inf, -np.inf], np.nan)

    # --- Kurs USD/IDR ---
    fc = df["fx_Close"]
    FX = pd.DataFrame(index=df.index)
    FX["fx_ret_1d"] = fc.pct_change()
    FX["fx_ret_5d"] = fc.pct_change(5)
    FX["fx_close_sma10"] = fc / fc.rolling(10).mean()
    FX["fx_vol10"] = fc.pct_change().rolling(10).std()
    if lag_fx:
        FX = FX.shift(1)
    X = X.join(FX)

    # --- Kategorikal turunan ---
    X["day_of_week"] = df.index.dayofweek.astype(str)
    X["month"] = df.index.month.astype(str)
    X["rsi_zone"] = pd.cut(X["rsi14"], [-np.inf, 30, 70, np.inf],
                           labels=["oversold", "netral", "overbought"]).astype(str)
    X["macd_cross"] = np.where(macd > sig, "bullish", "bearish")
    return X


FEATURE_COLUMNS = [
    "ret_1d", "ret_5d", "ret_10d",
    "close_sma5", "close_ema5", "close_sma10", "close_ema10",
    "close_sma20", "close_ema20", "rsi14", "macd", "macd_signal",
    "bb_pctb", "stoch_k", "atr14_pct", "vol10", "volume_chg",
    "fx_ret_1d", "fx_ret_5d", "fx_close_sma10", "fx_vol10",
    "day_of_week", "month", "rsi_zone", "macd_cross",
]
NUMERIC_FEATURES = FEATURE_COLUMNS[:21]
CATEGORICAL_FEATURES = FEATURE_COLUMNS[21:]

# Nilai awal form manual (netral): rasio harga/MA = 1.0, bukan 0.
DEFAULTS = {
    "ret_1d": 0.0, "ret_5d": 0.0, "ret_10d": 0.0,
    "close_sma5": 1.0, "close_ema5": 1.0,
    "close_sma10": 1.0, "close_ema10": 1.0,
    "close_sma20": 1.0, "close_ema20": 1.0,
    "rsi14": 50.0, "macd": 0.0, "macd_signal": 0.0,
    "bb_pctb": 0.5, "stoch_k": 50.0, "atr14_pct": 0.01,
    "vol10": 0.01, "volume_chg": 0.0,
    "fx_ret_1d": 0.0, "fx_ret_5d": 0.0,
    "fx_close_sma10": 1.0, "fx_vol10": 0.003,
}

HARI_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.set_page_config(
    page_title="IHSG Direction Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

LIGHT = dict(paper="#F4F6F9", card="#FFFFFF", ink="#13243D", muted="#5E6C84", line="#DCE2EB",
             up="#0E8A5F", upbg="#E4F5EE", upline="#A9DCC7", down="#C8363B", downbg="#FBE9EA",
             downline="#F0B8BB", blue="#1F4E8C", bluehover="#173E71", side="#FFFFFF", hero="#13243D")
DARK = dict(paper="#0B1220", card="#131D30", ink="#E6ECF5", muted="#93A1B8", line="#26334A",
            up="#34D399", upbg="#0F2E27", upline="#1D5C4A", down="#F87171", downbg="#35181B",
            downline="#6B2C31", blue="#3B82F6", bluehover="#2F6FDB", side="#0F182A", hero="#16233D")


def build_css(dark: bool) -> str:
    t = DARK if dark else LIGHT
    v = ";".join(f"--{k}:{val}" for k, val in t.items())
    return """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{%s; color-scheme:%s;}
html, body, [class*="css"], .stApp, button, input, textarea { font-family:'Plus Jakarta Sans', system-ui, sans-serif; }
.stApp, [data-testid="stAppViewContainer"] { background:var(--paper); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stMarkdownContainer"] { color:var(--ink); }
.stApp .stCaption, .stApp [data-testid="stCaptionContainer"] { color:var(--muted); }
.block-container { max-width:1080px; padding:2.2rem 1.4rem 3rem 1.4rem; }

/* header: keep sidebar toggle visible, hide only Streamlit's own menu/deploy */
header[data-testid="stHeader"] { background:transparent; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer { display: none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button, [data-testid="stSidebarCollapseButton"] button {
  background:var(--blue) !important; color:#fff !important; border:2px solid var(--blue) !important;
  border-radius:12px !important; min-width:48px; min-height:48px; opacity:1 !important; visibility:visible !important;
  box-shadow:0 2px 8px rgba(0,0,0,.25); }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *,
[data-testid="collapsedControl"] button *, [data-testid="stSidebarCollapseButton"] button * {
  color: #fff !important; fill: #fff !important; stroke: #fff !important; opacity: 1 !important;
}

/* sidebar */
[data-testid="stSidebar"] { background:var(--side); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top:1.2rem; }
.brand { display:flex; gap:.7rem; align-items:center; margin:.2rem 0 1.2rem 0; }
.brand .logo { width:40px; height:40px; border-radius:12px; background:var(--blue); color:#fff;
  display:flex; align-items:center; justify-content:center; font-size:1.2rem; }
.brand b { font-size:1.05rem; font-weight:800; color:var(--ink); display:block; line-height:1.2; }
.brand small { color:var(--muted); font-size:.78rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap:.3rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:.65rem .8rem; border-radius:12px; width:100%%;
  border:1px solid transparent; cursor:pointer; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display:none; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:var(--paper); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:var(--blue); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color:#fff !important; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight:600; font-size:.95rem; }

/* hero */
.hero { background:var(--hero); border-radius:20px; padding:1.8rem 2rem; margin-bottom:1.4rem; }
.hero h1 { font-size:2rem; font-weight:800; letter-spacing:-.02em; margin:0 0 .35rem 0; padding:0; color:#fff !important; }
.hero p { margin:0; color:#B8C4D8 !important; max-width:52ch; line-height:1.55; font-size:.97rem; }

/* cards & widgets */
div[data-testid="stMetric"] { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.9rem 1.1rem; }
div[data-testid="stMetricLabel"] p { color:var(--muted) !important; font-weight:600; font-size:.85rem; }
div[data-testid="stMetricValue"] { font-weight:800; letter-spacing:-.01em; }
div[data-testid="stForm"], div[data-testid="stExpander"], [data-testid="stFileUploaderDropzone"] {
  background:var(--card); border:1px solid var(--line); border-radius:14px; }
div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary { background:transparent; }
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, div[data-baseweb="input"] input {
  background: var(--paper) !important; color: var(--ink) !important; border-color: var(--line) !important;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg { color: var(--ink) !important; fill: var(--ink) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"], div[data-baseweb="calendar"] {
  background: var(--card) !important; color: var(--ink) !important;
}
div[data-baseweb="popover"] li { color: var(--ink) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] {
  background: var(--paper); color: var(--ink);
}

/* Buttons */
.stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
  border-radius:12px; font-weight:700; padding:.7rem 1.1rem; min-height:48px;
  border:2px solid var(--blue); background:var(--card); color:var(--blue); }
.stButton > button p, .stDownloadButton > button p { color:var(--blue) !important; font-weight:700; }
.stButton > button:hover, .stDownloadButton > button:hover { background:var(--blue); }
.stButton > button:hover p, .stDownloadButton > button:hover p { color:#fff !important; }
.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background:var(--blue); border-color:var(--blue); color:#fff; box-shadow:0 3px 10px rgba(0,0,0,.2); }
.stButton > button[kind="primary"] p, div[data-testid="stFormSubmitButton"] > button[kind="primary"] p { color:#fff !important; }
.stButton > button[kind="primary"]:hover { background:var(--bluehover); border-color:var(--bluehover); }
.stButton > button:focus-visible { outline:3px solid #8DB4EA; outline-offset:2px; }

/* top menu (shown on phone/tablet so the menu is always visible) */
.st-key-nav_top { display:none; }
.st-key-nav_top [role="radiogroup"] { display:flex; flex-wrap:wrap; gap:.5rem; }
.st-key-nav_top [role="radiogroup"] label { flex:1 1 45%%; justify-content:center; padding:.7rem .6rem; border-radius:12px;
  border:2px solid var(--line); background:var(--card); cursor:pointer; }
.st-key-nav_top [role="radiogroup"] label > div:first-child { display:none; }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) { background:var(--blue); border-color:var(--blue); }
.st-key-nav_top [role="radiogroup"] label:has(input:checked) p { color:#fff !important; }
.st-key-nav_top [role="radiogroup"] label p { font-weight:700; font-size:.88rem; text-align:center; }
h4 { font-weight:700; letter-spacing:-.01em; }

/* verdict */
.verdict { border-radius:18px; padding:1.6rem 1.8rem; margin:1rem 0 1.2rem 0; border:1px solid; }
.verdict.up { background:var(--upbg); border-color:var(--upline); }
.verdict.down { background:var(--downbg); border-color:var(--downline); }
.verdict .small { font-size:.9rem; font-weight:600; color:var(--muted) !important; margin:0 0 .2rem 0; }
.verdict .big { font-size:2.6rem; font-weight:800; letter-spacing:-.03em; line-height:1.1; margin:0; }
.verdict.up .big { color:var(--up) !important; } .verdict.down .big { color:var(--down) !important; }
.verdict .sub { margin:.5rem 0 0 0; font-size:.95rem; }
.probbar { display:flex; height:14px; border-radius:999px; overflow:hidden; background:var(--line); margin:1.1rem 0 .5rem 0; }
.probbar .u { background:var(--up); } .probbar .d { background:var(--down); }
.problegend { display:flex; justify-content:space-between; font-weight:700; font-size:.95rem; }
.problegend .u { color:var(--up); } .problegend .d { color:var(--down); }
.disclaimer { color:var(--muted) !important; font-size:.85rem; line-height:1.5; border-left:3px solid var(--line); padding-left:.8rem; margin-top:1rem; }
.foot { color:var(--muted) !important; font-size:.82rem; text-align:center; margin-top:1.5rem; }

@media (max-width:900px){ .block-container{ padding:3.4rem 1rem 2.5rem 1rem; } .st-key-nav_top{ display:block; margin-bottom:1rem; } }
@media (max-width:640px){
  .block-container{ padding:3.4rem .8rem 2rem .8rem; }
  .hero{ padding:1.3rem 1.2rem; border-radius:16px; } .hero h1{ font-size:1.5rem; }
  .verdict{ padding:1.2rem 1.2rem; } .verdict .big{ font-size:2rem; }
  div[data-testid="stMetricValue"]{ font-size:1.4rem; }
}
</style>"""
    return template.replace("__VARS__", vars_css)


# --------------------------------------------------------------------------
# Pengambilan data dan perhitungan fitur (memakai build_features dari notebook)
# --------------------------------------------------------------------------
def _extract_close_series(df: pd.DataFrame) -> pd.Series:
    close = df["Close"].iloc[:, 0] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
    s = pd.to_numeric(close, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def _extract_ohlcv(df: pd.DataFrame, *, intraday: bool = False) -> pd.DataFrame:
    names = ["Open", "High", "Low", "Close", "Volume"]
    if isinstance(df.columns, pd.MultiIndex):
        out = pd.DataFrame({
            col: pd.to_numeric(df[col].iloc[:, 0], errors="coerce")
            for col in names if col in df.columns.get_level_values(0)
        })
    else:
        out = df[[c for c in names if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["Close"])
    timestamps = pd.DatetimeIndex(out.index)
    if intraday:
        if timestamps.tz is not None:
            timestamps = timestamps.tz_convert("Asia/Jakarta").tz_localize(None)
    else:
        timestamps = timestamps.tz_localize(None).normalize()
    out.index = timestamps
    return out[~out.index.duplicated(keep="last")].sort_index()


CHART_RANGES = ("1 day", "5 days", "1 month", "3 months", "6 months", "Year to date", "1 year", "3 years")
CHART_MONTHS = {"1 month": 1, "3 months": 3, "6 months": 6, "1 year": 12, "3 years": 36}
CHART_INTRADAY_SESSIONS = {"1 day": 1, "5 days": 5}


def _chart_start_date(as_of_date, chart_range):
    if chart_range == "Year to date":
        return as_of_date.replace(month=1, day=1)
    return (pd.Timestamp(as_of_date) - pd.DateOffset(months=CHART_MONTHS[chart_range])).date()


@st.cache_data(ttl=300, show_spinner="Menghitung perubahan harga IHSG...")
def fetch_chart_history(as_of_date):
    start_date = _chart_start_date(as_of_date, "3 years") - timedelta(days=14)
    end_date = as_of_date + timedelta(days=1)
    raw = yf.download(
        "^JKSE", start=start_date.isoformat(), end=end_date.isoformat(),
        interval="1d", progress=False, auto_adjust=False,
    )
    return pd.DataFrame() if raw is None or raw.empty else _extract_ohlcv(raw)


@st.cache_data(ttl=300, show_spinner="Mengambil data chart IHSG...")
def fetch_chart_ohlcv(as_of_date, chart_range):
    end_date = as_of_date + timedelta(days=1)
    sessions = CHART_INTRADAY_SESSIONS.get(chart_range)
    if sessions:
        start_date = end_date - timedelta(days=6 if sessions == 1 else 14)
        interval = "1m" if sessions == 1 else "15m"
    else:
        start_date = _chart_start_date(as_of_date, chart_range)
        if chart_range != "3 years":
            history = fetch_chart_history(as_of_date)
            return history if history.empty else history.loc[pd.Timestamp(start_date):]
        interval = "1wk"
    raw = yf.download(
        "^JKSE", start=start_date.isoformat(), end=end_date.isoformat(),
        interval=interval, ignore_tz=not bool(sessions), progress=False, auto_adjust=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    prices = _extract_ohlcv(raw, intraday=bool(sessions))
    if sessions and not prices.empty:
        trading_days = prices.index.normalize().unique()
        prices = prices.loc[prices.index >= trading_days[-sessions:][0]]
    return prices


@st.cache_data(ttl=300, show_spinner="Mengambil data pasar terbaru...")
def fetch_latest_features(as_of_date_str: str):
    """
    Ambil IHSG (^JKSE) dan USD/IDR (IDR=X) sampai as_of_date_str, hitung 25 fitur
    dengan fungsi yang sama seperti notebook, dan kembalikan fitur hari bursa terakhir.
    Return: (features, obs_date_str, ihsg_close, fx_close, catatan)
    """
    end_dt = datetime.strptime(as_of_date_str, "%Y-%m-%d") + timedelta(days=1)
    start_dt = end_dt - timedelta(days=300)   # cukup panjang agar EMA/RSI stabil
    kw = dict(start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"),
              progress=False, auto_adjust=False)

    ihsg_raw = yf.download("^JKSE", **kw)
    fx_raw = yf.download("IDR=X", **kw)
    if ihsg_raw is None or ihsg_raw.empty:
        raise ValueError("Data IHSG (^JKSE) kosong dari Yahoo Finance. Coba refresh beberapa saat lagi.")
    if fx_raw is None or fx_raw.empty:
        raise ValueError("Data USD/IDR (IDR=X) kosong dari Yahoo Finance. Coba refresh beberapa saat lagi.")

    ihsg = _extract_ohlcv(ihsg_raw)
    fx_close = _extract_close_series(fx_raw)

    notes = []
    now_jkt = datetime.now(ZoneInfo("Asia/Jakarta"))
    if ihsg.index[-1].date() == now_jkt.date() and (now_jkt.hour * 60 + now_jkt.minute) < 16 * 60 + 15:
        ihsg = ihsg.iloc[:-1]   # bar hari ini belum final, jangan dipakai
        notes.append("Bar hari ini belum final (bursa belum tutup), jadi data hari bursa sebelumnya yang dipakai.")

    if len(ihsg) < 60:
        raise ValueError("Data historis IHSG tidak cukup untuk menghitung indikator.")
    if len(fx_close) < 20:
        raise ValueError("Data historis USD/IDR tidak cukup untuk menghitung indikator.")

    df = ihsg.add_prefix("ihsg_")
    df["fx_Close"] = fx_close.reindex(df.index).ffill()
    df["ihsg_Volume"] = df["ihsg_Volume"].replace(0, np.nan)   # sama dengan notebook: Volume 0 = missing

    X_all = build_features(df, lag_fx=True)
    last = X_all.iloc[-1].copy()

    if pd.isna(last["volume_chg"]):
        last["volume_chg"] = 0.0
        notes.append("Perubahan volume tidak tersedia dari Yahoo, diisi 0.")
    nan_cols = [c for c in NUMERIC_FEATURES if pd.isna(last[c])]
    if nan_cols:
        raise ValueError("Fitur tidak dapat dihitung (NaN): " + ", ".join(nan_cols))

    features = {c: (float(last[c]) if c in NUMERIC_FEATURES else str(last[c])) for c in FEATURE_COLUMNS}
    obs_date = pd.Timestamp(df.index[-1])
    return (features, obs_date.strftime("%Y-%m-%d"),
            float(df["ihsg_Close"].iloc[-1]), float(fx_close.iloc[-1]), " ".join(notes))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.joblib")


@st.cache_resource(show_spinner="Memuat model...")
def load_model(revision):
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict):
        return {"models": {"Random Forest": artifact}, "metrics": {}, "evaluation": {}}
    if artifact.get("schema_version") != 1 or not artifact.get("models"):
        raise ValueError("Format paket model IHSG tidak dikenal.")
    if set(artifact["feature_columns"]) != set(FEATURE_COLUMNS):
        raise ValueError("Daftar fitur paket model berbeda dari skema aplikasi.")
    return artifact


def prepare_input(df):
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Kolom berikut belum ada: " + ", ".join(missing))

    X = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X[NUMERIC_FEATURES].isna().any().any():
        bad = X[NUMERIC_FEATURES].columns[X[NUMERIC_FEATURES].isna().any()].tolist()
        raise ValueError("Ada nilai kosong/non-numerik pada fitur: " + ", ".join(bad))

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str).str.strip().str.lower()

    allowed = {
        "day_of_week": {"0", "1", "2", "3", "4"},
        "month": {str(i) for i in range(1, 13)},
        "rsi_zone": {"netral", "overbought", "oversold"},
        "macd_cross": {"bearish", "bullish"},
    }
    for col, valid in allowed.items():
        invalid = sorted(set(X[col]) - valid)
        if invalid:
            raise ValueError(f"Nilai {col} tidak valid: {invalid}. Pilihan yang diterima: {sorted(valid)}")
    return X


def prediction_label(value):
    try:
        return "NAIK" if int(value) == 1 else "TURUN"
    except Exception:
        return str(value)


def _confidence_label(p_up: float) -> str:
    margin = abs(p_up - 0.5)
    if margin < 0.04:
        return "Keyakinan Sangat Rendah (Mendekati Netral)"
    if margin < 0.10:
        return "Keyakinan Moderat"
    return "Keyakinan Tinggi"


def _predict_model(model, X: pd.DataFrame, threshold=None):
    p_up = p_down = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        classes = list(model.classes_)
        p_up = float(probs[classes.index(1)]) if 1 in classes else None
        p_down = float(probs[classes.index(0)]) if 0 in classes else None

    sub = (
        f"Berdasarkan data penutupan <b>{obs_label}</b> untuk hari bursa berikutnya."
        if obs_label else "Berdasarkan fitur yang Anda masukkan."
    )
    bar = ""
    if p_up is not None and p_down is not None:
        bar = (
            f'<div class="probbar"><div class="u" style="width:{p_up*100:.1f}%"></div>'
            f'<div class="d" style="width:{p_down*100:.1f}%"></div></div>'
            f'<div class="problegend"><span class="u">Naik {p_up:.1%}</span>'
            f'<span class="d">Turun {p_down:.1%}</span></div>'
        )
    st.markdown(
        f'''<div class="verdict {cls}">
        <p class="small">Prediksi arah IHSG</p>
        <p class="big">{arrow} {label}</p>
        <p class="sub">{sub}</p>{bar}</div>''',
        unsafe_allow_html=True,
    )


def _fmt_pct_pill(val: float, invert: bool = False) -> str:
    cls = "up" if (val >= 0 and not invert) or (val < 0 and invert) else "down"
    sign = "+" if val >= 0 else ""
    return f'<span class="pill {cls} mono">{sign}{val*100:.2f}%</span>'


def _market_sparkline(values, color, name):
    points = np.asarray(values, dtype=float)
    points = points[np.isfinite(points)]
    if len(points) < 2:
        return ""
    low = float(points.min())
    spread = float(points.max()) - low
    levels = 60 - (points - low) / spread * 48 if spread else np.full(len(points), 36)
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(np.linspace(0, 210, len(points)), levels))
    return (
        '<svg class="kpi-spark" viewBox="0 0 210 74" preserveAspectRatio="none" aria-hidden="true">'
        f'<defs><linearGradient id="trend-{name}" x2="0" y2="1">'
        f'<stop stop-color="{color}" stop-opacity=".24"/><stop offset="100%" stop-color="{color}" stop-opacity="0"/>'
        f'</linearGradient></defs><polygon fill="url(#trend-{name})" points="0,74 {coords} 210,74"/>'
        f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5" '
        'stroke-linecap="round" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>'
    )


def _market_overview(values, observation, ihsg_close, fx_close, trends):
    day_name = HARI_ID[int(values["day_of_week"])]
    macd = values["macd_cross"]
    palette = {"ihsg": DARK["up"], "fx": "#38BDF8", "rsi": "#F2A441", "macd": "#B88BFF"}
    entries = [
        ("ihsg", "Penutupan IHSG", "IDX Composite", f"{ihsg_close:,.2f}", _fmt_pct_pill(values["ret_1d"]), "vs sesi sebelumnya"),
        ("fx", "Kurs USD/IDR", "Rupiah per dolar AS", f"Rp {fx_close:,.2f}", _fmt_pct_pill(values["fx_ret_1d"]), "perubahan lag 1 sesi"),
        ("rsi", "RSI 14", "Momentum IHSG", f"{values['rsi14']:.1f}", "", values["rsi_zone"].capitalize()),
        ("macd", "MACD", "Momentum terhadap harga", f"{values['macd'] * 100:+.2f}%",
         f'<span class="pill {"up" if macd == "bullish" else "down"}">{macd.capitalize()}</span>', "vs garis sinyal"),
    ]
    cards = "".join(
        f'<article class="kpi-card">{_market_sparkline(trends[key], palette[key], key)}'
        f'<p class="kpi-title">{name}</p><p class="kpi-description">{description}</p>'
        f'<p class="kpi-val">{value}</p><p class="kpi-sub">{status}<span>{detail}</span></p></article>'
        for key, name, description, value, status, detail in entries
    )
    st.markdown(
        '<div class="disclaimer">Ini keluaran model machine learning, bukan saran '
        'investasi atau jaminan pergerakan IHSG. Arah harian IHSG sangat sulit ditebak; '
        'probabilitas yang mendekati 50% berarti model hampir tidak yakin.</div>',
        unsafe_allow_html=True,
    )


def hero(title: str, text: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def page_auto(model):
    hero("Prediksi Otomatis",
         "Ambil data pasar terbaru dari Yahoo Finance, hitung indikator, lalu prediksi arah IHSG di hari bursa berikutnya.")
    today_jkt = datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%Y-%m-%d")
    col_d, col_b = st.columns([2, 1])
    with col_d:
        target_obs_date = st.date_input(
            "Tanggal referensi (WIB)",
            value=datetime.strptime(today_jkt, "%Y-%m-%d").date(),
        )
    with col_b:
        st.write("")
        st.write("")
        refresh_btn = st.button("🔄 Refresh data pasar", use_container_width=True)
    if refresh_btn:
        fetch_latest_features.clear()

    st.caption("Gunakan setelah bursa tutup (sekitar pukul 16.15 WIB) agar data hari ini sudah final.")

    try:
        auto_vals, actual_obs_date, ihsg_close, fx_close, note = fetch_latest_features(
            target_obs_date.strftime("%Y-%m-%d")
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Tanggal data observasi", actual_obs_date)
        m2.metric("Penutupan IHSG", f"{ihsg_close:,.2f}")
        m3.metric("Kurs USD/IDR", f"{fx_close:,.2f}")
        if note:
            st.info(note)

        # Grafik bergaya Stockbit (proporsional, tanpa celah libur, satu sumbu Y di kanan)
        bulan_id = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
                    "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        chart_df = recent_ohlcv.copy()
        chart_df.index = pd.to_datetime(chart_df.index)
        chart_df.index.name = "Tanggal"
        chart_df = chart_df.reset_index()

        chart_df["TanggalKey"] = chart_df["Tanggal"].apply(
            lambda d: f"{d.day:02d} {bulan_id[d.month]} {d.year}"
        )

        chart_df["Open"] = chart_df["Open"].fillna(chart_df["Close"])
        chart_df["High"] = chart_df["High"].fillna(chart_df["Close"])
        chart_df["Low"] = chart_df["Low"].fillna(chart_df["Close"])
        chart_df["Volume"] = chart_df["Volume"].fillna(0)
        chart_df["MA20"] = chart_df["Close"].rolling(20, min_periods=1).mean()
        chart_df["Arah"] = np.where(chart_df["Close"] >= chart_df["Open"], "Naik", "Turun")

        # Pastikan candle doji (Open == Close) tetap terlihat sebagai garis tipis
        chart_df["BodyTop"] = np.maximum(chart_df["Open"], chart_df["Close"])
        chart_df["BodyBot"] = np.minimum(chart_df["Open"], chart_df["Close"])
        doji_mask = (chart_df["BodyTop"] - chart_df["BodyBot"]) < 0.05
        chart_df.loc[doji_mask, "BodyTop"] = chart_df.loc[doji_mask, "BodyBot"] + 0.05

        first_close = float(chart_df["Close"].iloc[0])
        last_row = chart_df.iloc[-1]
        last_close = float(last_row["Close"])
        diff_pts = last_close - first_close
        diff_pct = (diff_pts / first_close) * 100 if first_close else 0.0
        is_bull = diff_pts >= 0

        accent = "#10B981" if is_bull else "#EF4444"
        grad_top = "rgba(16, 185, 129, 0.26)" if is_bull else "rgba(239, 68, 68, 0.26)"
        grad_bot = "rgba(16, 185, 129, 0.01)" if is_bull else "rgba(239, 68, 68, 0.01)"
        chg_cls = "up" if is_bull else "down"
        chg_sign = "+" if is_bull else ""

        # Pilih ~6 label tanggal berjarak merata untuk sumbu X ordinal
        n_bars = len(chart_df)
        step = max(1, n_bars // 6)
        tick_vals = chart_df["TanggalKey"].iloc[::step].tolist()
        if chart_df["TanggalKey"].iloc[-1] not in tick_vals:
            tick_vals.append(chart_df["TanggalKey"].iloc[-1])

        hdr_col, mode_col = st.columns([3.4, 1])
        with hdr_col:
            st.markdown(
                f'<div class="sec-card" style="margin-bottom:.35rem;padding:.75rem 1rem;">'
                f'<div class="sec-head" style="margin-bottom:.25rem;">'
                f'<h4>IHSG • IDX Composite <span class="pill {chg_cls} mono" style="margin-left:.4rem;">'
                f'{chg_sign}{diff_pts:,.2f} ({chg_sign}{diff_pct:.2f}%)</span></h4>'
                f'<span class="mono">{n_bars} Hari Bursa</span>'
                f'</div>'
                f'<div class="mono" style="font-size:.78rem;color:var(--muted);display:flex;gap:.9rem;flex-wrap:wrap;">'
                f'<span>O <b style="color:var(--ink)">{last_row["Open"]:,.2f}</b></span>'
                f'<span>H <b style="color:var(--up)">{last_row["High"]:,.2f}</b></span>'
                f'<span>L <b style="color:var(--down)">{last_row["Low"]:,.2f}</b></span>'
                f'<span>C <b style="color:var(--ink)">{last_close:,.2f}</b></span>'
                f'<span>MA20 <b style="color:#F59E0B">{last_row["MA20"]:,.2f}</b></span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        with mode_col:
            chart_mode = st.radio(
                "Tipe Grafik",
                ["Area", "Candle"],
                horizontal=True,
                label_visibility="collapsed",
                key="stockbit_chart_mode",
            )

        x_encoding = {
            "field": "TanggalKey",
            "type": "ordinal",
            "sort": None,
            "title": None,
            "axis": {
                "values": tick_vals,
                "labelExpr": "slice(datum.value, 0, 6)",
                "labelAngle": 0,
                "grid": False,
                "tickSize": 4,
            },
        }

        hover_sel = {
            "name": "hover",
            "select": {
                "type": "point",
                "encodings": ["x"],
                "nearest": True,
                "on": "mouseover",
                "clear": "mouseout",
            },
        }

        base_config = {
            "view": {"stroke": "#22304A", "strokeWidth": 1},
            "axis": {
                "gridColor": "#1B2740",
                "domainColor": "#22304A",
                "tickColor": "#22304A",
                "labelColor": "#94A3B8",
                "labelFont": "JetBrains Mono, monospace",
                "labelFontSize": 11,
            },
        }

        if chart_mode == "Area":
            low_p, high_p = float(chart_df["Close"].min()), float(chart_df["Close"].max())
            span = high_p - low_p
            pad = max(span * 0.16, high_p * 0.005, 1.0)
            y_min, y_max = low_p - pad, high_p + pad

            spec = {
                "height": 185,
                "autosize": {"type": "fit-x", "contains": "padding"},
                "background": "#111A2E",
                "padding": {"left": 8, "right": 6, "top": 10, "bottom": 6},
                "config": base_config,
                "layer": [
                    {
                        "mark": {
                            "type": "area",
                            "line": {"color": accent, "width": 2.2},
                            "color": {
                                "x1": 1, "y1": 1, "x2": 1, "y2": 0,
                                "gradient": "linear",
                                "stops": [
                                    {"offset": 0, "color": grad_bot},
                                    {"offset": 1, "color": grad_top},
                                ],
                            },
                        },
                        "encoding": {
                            "x": x_encoding,
                            "y": {
                                "field": "Close",
                                "type": "quantitative",
                                "title": None,
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": {"orient": "right", "format": ",.0f", "tickCount": 4},
                            },
                        },
                    },
                    {
                        "data": {"values": [{"base": first_close}]},
                        "mark": {"type": "rule", "color": "#64748B", "strokeDash": [4, 4], "strokeWidth": 1.1},
                        "encoding": {
                            "y": {"field": "base", "type": "quantitative", "axis": None},
                        },
                    },
                    {
                        "data": {"values": [{"last": last_close}]},
                        "mark": {"type": "rule", "color": accent, "strokeDash": [2, 3], "strokeWidth": 1.1, "opacity": 0.75},
                        "encoding": {
                            "y": {"field": "last", "type": "quantitative", "axis": None},
                        },
                    },
                    {
                        "params": [hover_sel],
                        "mark": {"type": "rule", "color": "#94A3B8", "strokeDash": [3, 3], "strokeWidth": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 0.85}, "value": 0},
                            "tooltip": [
                                {"field": "TanggalKey", "type": "ordinal", "title": "Tanggal"},
                                {"field": "Close", "type": "quantitative", "title": "Close", "format": ",.2f"},
                                {"field": "Open", "type": "quantitative", "title": "Open", "format": ",.2f"},
                                {"field": "High", "type": "quantitative", "title": "High", "format": ",.2f"},
                                {"field": "Low", "type": "quantitative", "title": "Low", "format": ",.2f"},
                            ],
                        },
                    },
                    {
                        "mark": {"type": "point", "filled": True, "size": 70, "color": accent, "stroke": "#FFFFFF", "strokeWidth": 1.5},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {"field": "Close", "type": "quantitative", "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 1}, "value": 0},
                        },
                    },
                ],
            }
        else:
            low_p, high_p = float(chart_df["Low"].min()), float(chart_df["High"].max())
            span = high_p - low_p
            pad_top = max(span * 0.12, high_p * 0.004, 1.0)
            pad_bot = max(span * 0.22, high_p * 0.007, 1.5)
            y_min, y_max = low_p - pad_bot, high_p + pad_top

            max_vol = float(chart_df["Volume"].max())
            vol_top = max_vol * 5.0 if max_vol > 0 else 1.0
            color_scale = {"domain": ["Naik", "Turun"], "range": ["#10B981", "#EF4444"]}

            spec = {
                "height": 205,
                "autosize": {"type": "fit-x", "contains": "padding"},
                "background": "#111A2E",
                "padding": {"left": 8, "right": 6, "top": 10, "bottom": 6},
                "resolve": {"scale": {"y": "independent"}},
                "config": base_config,
                "layer": [
                    {
                        "mark": {"type": "bar", "opacity": 0.24, "cornerRadiusTopLeft": 1, "cornerRadiusTopRight": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {
                                "field": "Volume",
                                "type": "quantitative",
                                "scale": {"domain": [0, vol_top]},
                                "axis": None,
                            },
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "rule", "strokeWidth": 1.3},
                        "encoding": {
                            "x": x_encoding,
                            "y": {
                                "field": "Low",
                                "type": "quantitative",
                                "title": None,
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": {"orient": "right", "format": ",.0f", "tickCount": 4},
                            },
                            "y2": {"field": "High"},
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "bar", "cornerRadius": 1},
                        "encoding": {
                            "x": {
                                "field": "TanggalKey",
                                "type": "ordinal",
                                "sort": None,
                                "axis": None,
                                "scale": {"paddingInner": 0.32, "paddingOuter": 0.2},
                            },
                            "y": {
                                "field": "BodyBot",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                            "y2": {"field": "BodyTop"},
                            "color": {"field": "Arah", "type": "nominal", "scale": color_scale, "legend": None},
                        },
                    },
                    {
                        "mark": {"type": "line", "color": "#F59E0B", "strokeWidth": 1.5, "opacity": 0.9},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "y": {
                                "field": "MA20",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                        },
                    },
                    {
                        "data": {"values": [{"last": last_close}]},
                        "mark": {"type": "rule", "color": accent, "strokeDash": [2, 3], "strokeWidth": 1.1, "opacity": 0.75},
                        "encoding": {
                            "y": {
                                "field": "last",
                                "type": "quantitative",
                                "scale": {"domain": [y_min, y_max], "zero": False},
                                "axis": None,
                            },
                        },
                    },
                    {
                        "params": [hover_sel],
                        "mark": {"type": "rule", "color": "#94A3B8", "strokeDash": [3, 3], "strokeWidth": 1},
                        "encoding": {
                            "x": {"field": "TanggalKey", "type": "ordinal", "sort": None, "axis": None},
                            "opacity": {"condition": {"param": "hover", "empty": False, "value": 0.85}, "value": 0},
                            "tooltip": [
                                {"field": "TanggalKey", "type": "ordinal", "title": "Tanggal"},
                                {"field": "Open", "type": "quantitative", "title": "Open", "format": ",.2f"},
                                {"field": "High", "type": "quantitative", "title": "High", "format": ",.2f"},
                                {"field": "Low", "type": "quantitative", "title": "Low", "format": ",.2f"},
                                {"field": "Close", "type": "quantitative", "title": "Close", "format": ",.2f"},
                                {"field": "MA20", "type": "quantitative", "title": "MA20", "format": ",.2f"},
                                {"field": "Volume", "type": "quantitative", "title": "Volume", "format": ",.0f"},
                            ],
                        },
                    },
                ],
            }

        st.vega_lite_chart(chart_df, spec, use_container_width=True)

        row = pd.DataFrame([auto_vals], columns=FEATURE_COLUMNS)
        X = prepare_input(row)
        with st.expander("Lihat 25 fitur terhitung", expanded=False):
            st.dataframe(X, use_container_width=True)
        if st.button("🔮 Prediksi hari bursa berikutnya", type="primary", use_container_width=True):
            render_prediction_result(model, X, obs_label=actual_obs_date)
    except Exception as e:
        overview.error("Gagal mengambil atau memproses data otomatis: " + str(e))


def page_csv(model):
    hero("Upload CSV", "Prediksi banyak baris sekaligus. File harus memuat 25 kolom fitur.")
    template = pd.DataFrame([{**DEFAULTS,
        "day_of_week": "0", "month": "1",
        "rsi_zone": "netral", "macd_cross": "bullish",
    }])[FEATURE_COLUMNS]

    c_dl, c_info = st.columns([1, 2])
    with c_dl:
        st.download_button(
            "⬇️ Unduh Template CSV",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="template_fitur_ihsg.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c_info:
        st.caption(
            "Pastikan setiap kolom dihitung dengan rumus yang identik dengan notebook training "
            "(contoh: close_sma5 = harga penutupan dibagi rata-rata 5 hari, bukan selisihnya)."
        )

    uploaded = st.file_uploader("Pilih atau tarik file CSV ke sini", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            if raw.empty:
                raise ValueError("File CSV belum berisi baris observasi.")
            X = prepare_input(raw)
            st.markdown("#### Pratinjau data")
            st.dataframe(X.head(10), use_container_width=True)
            if st.button("🔮 Prediksi data CSV", type="primary", use_container_width=True):
                preds = model.predict(X)
                result = raw.copy()
                result["prediksi_arah_ihsg"] = [prediction_label(p) for p in preds]
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X)
                    classes = list(model.classes_)
                    if 1 in classes:
                        result["probabilitas_naik"] = probs[:, classes.index(1)]
                    if 0 in classes:
                        result["probabilitas_turun"] = probs[:, classes.index(0)]
                st.markdown("#### Hasil prediksi")
                st.dataframe(result, use_container_width=True)
                st.download_button(
                    "⬇️ Unduh Hasil Prediksi (.csv)",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_ihsg.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(str(e))


def page_manual(model):
    hero("Input Manual",
         "Isi nilai fitur sendiri untuk mencoba model. Nilai awal hanya contoh netral, bukan data pasar aktual.")
    with st.form("manual_prediction"):
        values = {}

        def number_group(title, cols, hint=None):
            st.markdown(f"#### {title}")
            if hint:
                st.caption(hint)
            cs = st.columns(3)
            for i, col in enumerate(cols):
                with cs[i % 3]:
                    values[col] = st.number_input(col, value=float(DEFAULTS[col]), format="%.6f")
            st.divider()

        number_group(
            "1. Return & Rasio Harga terhadap Moving Average",
            [
                "ret_1d", "ret_5d", "ret_10d", "close_sma5", "close_ema5",
                "close_sma10", "close_ema10", "close_sma20", "close_ema20",
            ],
            hint="close_sma/ema = harga penutupan dibagi rata-rata (1.0 = tepat di garis MA). Return dalam bentuk desimal (0.01 = +1%).",
        )
        number_group(
            "2. Momentum & Volatilitas",
            [
                "rsi14", "macd", "macd_signal", "bb_pctb", "stoch_k",
                "atr14_pct", "vol10", "volume_chg",
            ],
            hint="macd dan macd_signal sudah dinormalisasi terhadap harga penutupan (mis. 0.003).",
        )
        number_group(
            "3. Indikator Kurs USD/IDR (Lag 1 Hari)",
            ["fx_ret_1d", "fx_ret_5d", "fx_close_sma10", "fx_vol10"],
            hint="Menggunakan data penutupan USD/IDR satu hari bursa sebelumnya.",
        )

        st.markdown("#### 4. Kalender & Kategori Sinyal")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            values["day_of_week"] = st.selectbox(
                "day_of_week", ["0", "1", "2", "3", "4"],
                format_func=lambda x: f"{x} ({HARI_ID[int(x)]})",
                help="Hari observasi (0=Senin s.d. 4=Jumat), bukan hari target prediksi.",
            )
        with c2:
            values["month"] = st.selectbox("month", [str(i) for i in range(1, 13)])
        with c3:
            values["rsi_zone"] = st.selectbox("rsi_zone", ["netral", "overbought", "oversold"])
        with c4:
            values["macd_cross"] = st.selectbox("macd_cross", ["bullish", "bearish"])

        st.write("")
        submitted = st.form_submit_button("🔮 Prediksi Arah IHSG", type="primary", use_container_width=True)

    if submitted:
        try:
            row = pd.DataFrame([values], columns=FEATURE_COLUMNS)
            render_prediction_result(bundle, prepare_input(row))
        except Exception as e:
            st.error("Prediksi gagal: " + str(e))


def page_about():
    hero("Tentang Model", "Cara kerja, target prediksi, dan batasan penggunaan.")
    st.markdown(
        """
**Model:** Random Forest di dalam pipeline preprocessing (winsorizing, one-hot encoding).

**Target:** `1 = IHSG naik`, `0 = IHSG turun` pada hari bursa berikutnya
(penutupan besok dibanding penutupan hari ini).

**Fitur (25):** return, rasio harga terhadap rata-rata bergerak (SMA/EMA), RSI (Wilder),
MACD (dinormalisasi harga), Bollinger %B, Stochastic, ATR, volatilitas, perubahan volume,
indikator USD/IDR (di-lag 1 hari), serta hari, bulan, zona RSI, dan persilangan MACD.

**Sumber data otomatis:** Yahoo Finance (`^JKSE` dan `IDR=X`). Rumus fitur di aplikasi
disalin persis dari notebook training agar preprocessing identik.

**Catatan:** arah harian IHSG mendekati acak, sehingga akurasi model wajar hanya
sedikit di atas tebakan. Ini proyek edukasi, bukan saran investasi.
        """
    )


PAGES = ["Dashboard", "Upload CSV", "Input Manual", "Tentang Model"]


def _sync(src: str, dst: str):
    st.session_state[dst] = st.session_state[src]


def main():
    for k in ("nav_side", "nav_top"):
        if st.session_state.get(k) not in PAGES:
            st.session_state[k] = PAGES[0]

    now_jkt = datetime.now(ZoneInfo("Asia/Jakarta"))
    is_closed = now_jkt.weekday() >= 5 or (now_jkt.hour * 60 + now_jkt.minute) >= 16 * 60 + 15
    market_status = "Data Final" if is_closed else "Sesi Berjalan"

    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="logo">📈</div><div><b>IHSG Predictor</b>'
            '<small>Arah pasar esok hari</small></div></div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Menu", PAGES, key="nav_side", label_visibility="collapsed",
            on_change=_sync, args=("nav_side", "nav_top"),
        )
        st.divider()
        dark = st.toggle("🌙 Mode gelap", key="dark_mode")
        st.caption("Proyek edukasi. Bukan saran investasi.")

    st.markdown(build_css(), unsafe_allow_html=True)
    st.radio(
        "Menu", PAGES, key="nav_top", horizontal=True, label_visibility="collapsed",
        on_change=_sync, args=("nav_top", "nav_side"),
    )
    page = st.session_state["nav_side"]

    if sklearn.__version__ != TRAIN_SKLEARN_VERSION:
        st.error(
            f"Paket model memerlukan scikit-learn {TRAIN_SKLEARN_VERSION}. "
            f"Environment ini memakai versi {sklearn.__version__}. "
            "Jalankan `python -m pip install -r requirements.txt` di environment proyek, "
            "lalu mulai ulang Streamlit."
        )
        st.stop()

    try:
        model = load_model(os.stat(MODEL_PATH).st_mtime_ns)
    except Exception as e:
        st.error("Model gagal dimuat. Pakai app.py dan best_model.joblib dari versi repositori yang sama.")
        st.exception(e)
        st.stop()

    if page == PAGES[0]:
        page_auto(model)
    elif page == PAGES[1]:
        page_csv(model)
    elif page == PAGES[2]:
        page_manual(model)
    else:
        page_about(model)

    st.markdown(
        '<div class="foot">IHSG Direction Predictor • Hasil bergantung pada kualitas data dan kesesuaian preprocessing.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
