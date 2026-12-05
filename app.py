"""
IHSG Next-Day Direction Predictor
Run:
    pip install -r requirements.txt yfinance
    py -m streamlit run app.py

Place best_model.joblib in the same directory as this file.
The model expects the 25 engineered features listed in FEATURE_COLUMNS.
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from sklearn.base import BaseEstimator, TransformerMixin

# Compatibility: the uploaded model references this custom class as __main__.Winsorizer.
# Keep this class name and module location when loading the joblib artifact.
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        is_df = isinstance(X, pd.DataFrame)
        arr = np.asarray(X, dtype=float).copy()
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] > 1:
            lo = np.nanquantile(arr, self.lower, axis=0)
            hi = np.nanquantile(arr, self.upper, axis=0)
            arr = np.clip(arr, lo, hi)
        if is_df:
            return pd.DataFrame(arr, columns=X.columns, index=X.index)
        return arr

try:
    import sklearn.compose._column_transformer as _ct
    if not hasattr(_ct, "_RemainderColsList"):
        _ct._RemainderColsList = type("_RemainderColsList", (list,), {})
except Exception:
    pass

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
[data-testid="stStatusWidget"], #MainMenu, footer { display:none !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button, [data-testid="stSidebarCollapseButton"] button {
  background:var(--blue) !important; color:#fff !important; border:2px solid var(--blue) !important;
  border-radius:12px !important; min-width:48px; min-height:48px; opacity:1 !important; visibility:visible !important;
  box-shadow:0 2px 8px rgba(0,0,0,.25); }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button *,
[data-testid="collapsedControl"] button *, [data-testid="stSidebarCollapseButton"] button * {
  color:#fff !important; fill:#fff !important; stroke:#fff !important; opacity:1 !important; }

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
  background:var(--paper) !important; color:var(--ink) !important; border-color:var(--line) !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] svg { color:var(--ink) !important; fill:var(--ink) !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] [role="listbox"], div[data-baseweb="calendar"] {
  background:var(--card) !important; color:var(--ink) !important; }
div[data-baseweb="popover"] li { color:var(--ink) !important; }
button[data-testid="stNumberInputStepDown"], button[data-testid="stNumberInputStepUp"] { background:var(--paper); color:var(--ink); }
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
</style>""" % (v, "dark" if dark else "light")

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

DEFAULTS = {
    "ret_1d": 0.0, "ret_5d": 0.0, "ret_10d": 0.0,
    "close_sma5": 0.0, "close_ema5": 0.0,
    "close_sma10": 0.0, "close_ema10": 0.0,
    "close_sma20": 0.0, "close_ema20": 0.0,
    "rsi14": 50.0, "macd": 0.0, "macd_signal": 0.0,
    "bb_pctb": 0.5, "stoch_k": 50.0, "atr14_pct": 0.0,
    "vol10": 0.0, "volume_chg": 0.0,
    "fx_ret_1d": 0.0, "fx_ret_5d": 0.0,
    "fx_close_sma10": 0.0, "fx_vol10": 0.0,
}


def _extract_close_series(df: pd.DataFrame) -> pd.Series:
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].iloc[:, 0]
    else:
        close = df["Close"]
    return pd.to_numeric(close, errors="coerce").dropna()


def _extract_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        out = pd.DataFrame({
            col: pd.to_numeric(df[col].iloc[:, 0], errors="coerce")
            for col in ["Open", "High", "Low", "Close", "Volume"]
            if col in df.columns.get_level_values(0)
        })
    else:
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        out = df[cols].apply(pd.to_numeric, errors="coerce")
    return out.dropna(subset=["Close"])


@st.cache_data(ttl=300, show_spinner="Mengambil data pasar terbaru...")
def fetch_latest_features(as_of_date_str: str) -> tuple[dict, str, float, float]:
    """
    Fetch IHSG (^JKSE) and USD/IDR (IDR=X) history up to as_of_date_str
    and compute the 25 features for the latest available trading day.
    """
    end_dt = datetime.strptime(as_of_date_str, "%Y-%m-%d") + timedelta(days=1)
    start_dt = end_dt - timedelta(days=120)

    ihsg_raw = yf.download(
        "^JKSE",
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
    )
    fx_raw = yf.download(
        "IDR=X",
        start=start_dt.strftime("%Y-%m-%d"),
        end=end_dt.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
    )

    ihsg = _extract_ohlcv(ihsg_raw)
    fx_close = _extract_close_series(fx_raw)

    if len(ihsg) < 30:
        raise ValueError("Data historis IHSG (^JKSE) tidak cukup untuk menghitung indikator.")
    if len(fx_close) < 15:
        raise ValueError("Data historis USD/IDR (IDR=X) tidak cukup untuk menghitung indikator.")

    # Align FX close to IHSG trading dates
    fx_aligned = fx_close.reindex(ihsg.index).ffill().bfill()

    close = ihsg["Close"]
    high = ihsg["High"] if "High" in ihsg else close
    low = ihsg["Low"] if "Low" in ihsg else close
    vol = ihsg["Volume"] if "Volume" in ihsg else pd.Series(0.0, index=ihsg.index)

    ret = close.pct_change()
    sma5 = close.rolling(5).mean()
    ema5 = close.ewm(span=5, adjust=False).mean()
    sma10 = close.rolling(10).mean()
    ema10 = close.ewm(span=10, adjust=False).mean()
    sma20 = close.rolling(20).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()

    # RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi14_series = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_series = ema12 - ema26
    signal_series = macd_series.ewm(span=9, adjust=False).mean()

    # Bollinger %B (20, 2)
    std20 = close.rolling(20).std()
    upper_bb = sma20 + 2 * std20
    lower_bb = sma20 - 2 * std20
    bb_pctb_series = (close - lower_bb) / (upper_bb - lower_bb).replace(0, np.nan)

    # Stochastic %K (14)
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k_series = ((close - low14) / (high14 - low14).replace(0, np.nan)) * 100.0

    # ATR(14) %
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14_pct_series = tr.rolling(14).mean() / close.replace(0, np.nan)

    # Volatility 10d & volume change
    vol10_series = ret.rolling(10).std()
    vol_chg_series = vol.pct_change()

    # FX features
    fx_ret = fx_aligned.pct_change()
    fx_sma10 = fx_aligned.rolling(10).mean()
    fx_vol10_series = fx_ret.rolling(10).std()

    idx = ihsg.index[-1]
    obs_date = pd.Timestamp(idx)
    rsi_val = float(rsi14_series.iloc[-1])
    macd_val = float(macd_series.iloc[-1])
    sig_val = float(signal_series.iloc[-1])

    if rsi_val >= 70:
        rsi_zone = "overbought"
    elif rsi_val <= 30:
        rsi_zone = "oversold"
    else:
        rsi_zone = "netral"

    macd_cross = "bullish" if macd_val >= sig_val else "bearish"
    dow = str(min(obs_date.dayofweek, 4))  # 0=Senin .. 4=Jumat

    def _rel_diff(num_s: pd.Series, den_s: pd.Series) -> float:
        d = float(den_s.iloc[-1])
        if not d or np.isnan(d):
            return 0.0
        return float(num_s.iloc[-1] / d - 1.0)

    def _safe_pct(s: pd.Series, periods: int) -> float:
        if len(s) <= periods:
            return 0.0
        prev = float(s.iloc[-1 - periods])
        curr = float(s.iloc[-1])
        if not prev or np.isnan(prev) or np.isnan(curr):
            return 0.0
        return (curr - prev) / prev

    def _clean(val: float, fallback: float = 0.0) -> float:
        return fallback if (val is None or np.isnan(val) or np.isinf(val)) else float(val)

    features = {
        "ret_1d": _clean(_safe_pct(close, 1)),
        "ret_5d": _clean(_safe_pct(close, 5)),
        "ret_10d": _clean(_safe_pct(close, 10)),
        "close_sma5": _clean(_rel_diff(close, sma5)),
        "close_ema5": _clean(_rel_diff(close, ema5)),
        "close_sma10": _clean(_rel_diff(close, sma10)),
        "close_ema10": _clean(_rel_diff(close, ema10)),
        "close_sma20": _clean(_rel_diff(close, sma20)),
        "close_ema20": _clean(_rel_diff(close, ema20)),
        "rsi14": _clean(rsi_val, 50.0),
        "macd": _clean(macd_val),
        "macd_signal": _clean(sig_val),
        "bb_pctb": _clean(float(bb_pctb_series.iloc[-1]), 0.5),
        "stoch_k": _clean(float(stoch_k_series.iloc[-1]), 50.0),
        "atr14_pct": _clean(float(atr14_pct_series.iloc[-1])),
        "vol10": _clean(float(vol10_series.iloc[-1])),
        "volume_chg": _clean(float(vol_chg_series.iloc[-1])),
        "fx_ret_1d": _clean(_safe_pct(fx_aligned, 1)),
        "fx_ret_5d": _clean(_safe_pct(fx_aligned, 5)),
        "fx_close_sma10": _clean(_rel_diff(fx_aligned, fx_sma10)),
        "fx_vol10": _clean(float(fx_vol10_series.iloc[-1])),
        "day_of_week": dow,
        "month": str(obs_date.month),
        "rsi_zone": rsi_zone,
        "macd_cross": macd_cross,
    }

    return features, obs_date.strftime("%Y-%m-%d"), float(close.iloc[-1]), float(fx_aligned.iloc[-1])


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    model_path = "best_model.joblib"
    if not __import__("os").path.exists(model_path):
        raise FileNotFoundError(
            "File best_model.joblib tidak ditemukan. Letakkan file model "
            "di folder yang sama dengan app.py."
        )
    return joblib.load(model_path)


def prepare_input(df):
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Kolom berikut belum ada: " + ", ".join(missing))

    X = df[FEATURE_COLUMNS].copy()

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    if X[NUMERIC_FEATURES].isna().any().any():
        bad = X[NUMERIC_FEATURES].columns[
            X[NUMERIC_FEATURES].isna().any()
        ].tolist()
        raise ValueError(
            "Ada nilai kosong/non-numerik pada fitur: " + ", ".join(bad)
        )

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
            raise ValueError(
                f"Nilai {col} tidak valid: {invalid}. "
                f"Pilihan yang diterima: {sorted(valid)}"
            )
    return X


def prediction_label(value):
    try:
        return "NAIK" if int(value) == 1 else "TURUN"
    except Exception:
        return str(value)


def render_prediction_result(model, X: pd.DataFrame, obs_label: str | None = None):
    pred = model.predict(X)[0]
    label = prediction_label(pred)
    is_up = label == "NAIK"
    cls = "up" if is_up else "down"
    arrow = "▲" if is_up else "▼"

    p_up = p_down = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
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
    st.markdown(
        '<div class="disclaimer">Ini keluaran model machine learning, bukan saran '
        'investasi atau jaminan pergerakan IHSG.</div>',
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

    try:
        auto_vals, actual_obs_date, ihsg_close, fx_close = fetch_latest_features(
            target_obs_date.strftime("%Y-%m-%d")
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Tanggal data observasi", actual_obs_date)
        m2.metric("Penutupan IHSG", f"{ihsg_close:,.2f}")
        m3.metric("Kurs USD/IDR", f"{fx_close:,.2f}")

        row = pd.DataFrame([auto_vals], columns=FEATURE_COLUMNS)
        X = prepare_input(row)
        with st.expander("Lihat 25 fitur terhitung", expanded=False):
            st.dataframe(X, use_container_width=True)
        if st.button("🔮 Prediksi hari bursa berikutnya", type="primary", use_container_width=True):
            render_prediction_result(model, X, obs_label=actual_obs_date)
    except Exception as e:
        st.error("Gagal mengambil atau memproses data otomatis: " + str(e))


def page_csv(model):
    hero("Upload CSV",
         "Prediksi banyak baris sekaligus. File harus memuat 25 kolom fitur.")
    template = pd.DataFrame([{**DEFAULTS,
        "day_of_week": "0", "month": "1",
        "rsi_zone": "netral", "macd_cross": "bullish"
    }])[FEATURE_COLUMNS]
    st.download_button(
        "⬇️ Unduh template CSV",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="template_fitur_ihsg.csv",
        mime="text/csv",
    )
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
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
                    "⬇️ Unduh hasil prediksi",
                    data=result.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_ihsg.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(str(e))


def page_manual(model):
    hero("Input Manual",
         "Isi nilai fitur sendiri untuk mencoba model. Nilai awal hanya contoh antarmuka, bukan data pasar aktual.")
    with st.form("manual_prediction"):
        values = {}

        def number_group(title, cols):
            st.markdown(f"**{title}**")
            cs = st.columns(3)
            for i, col in enumerate(cols):
                with cs[i % 3]:
                    values[col] = st.number_input(col, value=float(DEFAULTS[col]), format="%.6f")

        number_group("Return & moving average", [
            "ret_1d", "ret_5d", "ret_10d", "close_sma5", "close_ema5",
            "close_sma10", "close_ema10", "close_sma20", "close_ema20"])
        number_group("Momentum & volatilitas", [
            "rsi14", "macd", "macd_signal", "bb_pctb", "stoch_k",
            "atr14_pct", "vol10", "volume_chg"])
        number_group("Indikator USD/IDR", [
            "fx_ret_1d", "fx_ret_5d", "fx_close_sma10", "fx_vol10"])

        st.markdown("**Kalender & kategori**")
        c1, c2 = st.columns(2)
        c3, c4 = st.columns(2)
        with c1:
            values["day_of_week"] = st.selectbox(
                "day_of_week", ["0", "1", "2", "3", "4"],
                help="0=Senin, 4=Jumat (sesuaikan dengan encoding dataset).")
        with c2:
            values["month"] = st.selectbox("month", [str(i) for i in range(1, 13)])
        with c3:
            values["rsi_zone"] = st.selectbox("rsi_zone", ["netral", "overbought", "oversold"])
        with c4:
            values["macd_cross"] = st.selectbox("macd_cross", ["bullish", "bearish"])

        submitted = st.form_submit_button("🔮 Prediksi arah IHSG", type="primary", use_container_width=True)

    if submitted:
        try:
            row = pd.DataFrame([values], columns=FEATURE_COLUMNS)
            render_prediction_result(model, prepare_input(row))
        except Exception as e:
            st.error("Prediksi gagal: " + str(e))


def page_about():
    hero("Tentang Model", "Cara kerja, target prediksi, dan batasan penggunaan.")
    st.markdown(
        """
**Model:** Random Forest di dalam pipeline preprocessing.

**Target:** `1 = IHSG naik`, `0 = IHSG turun` pada hari bursa berikutnya.

**Fitur (25):** return, rata-rata bergerak (SMA/EMA), RSI, MACD, Bollinger %B,
Stochastic, ATR, volatilitas, perubahan volume, indikator USD/IDR, serta hari, bulan,
zona RSI, dan persilangan MACD.

**Sumber data otomatis:** Yahoo Finance (`^JKSE` dan `IDR=X`). Pastikan rumus
indikator sama dengan skrip training Anda.

**Catatan:** ini proyek edukasi. Keluaran model bukan saran investasi.
        """
    )


PAGES = ["📈  Prediksi Otomatis", "📄  Upload CSV", "✍️  Input Manual", "ℹ️  Tentang Model"]


def _sync(src: str, dst: str):
    st.session_state[dst] = st.session_state[src]


def main():
    for k in ("nav_side", "nav_top"):
        if k not in st.session_state:
            st.session_state[k] = PAGES[0]
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="logo">📈</div><div><b>IHSG Predictor</b>'
            '<small>Arah pasar esok hari</small></div></div>',
            unsafe_allow_html=True,
        )
        st.radio("Menu", PAGES, key="nav_side", label_visibility="collapsed",
                 on_change=_sync, args=("nav_side", "nav_top"))
        st.divider()
        dark = st.toggle("🌙 Mode gelap", key="dark_mode")
        st.caption("Proyek edukasi. Bukan saran investasi.")

    st.markdown(build_css(dark), unsafe_allow_html=True)
    st.radio("Menu", PAGES, key="nav_top", horizontal=True, label_visibility="collapsed",
             on_change=_sync, args=("nav_top", "nav_side"))
    page = st.session_state["nav_side"]

    try:
        model = load_model()
    except Exception as e:
        st.error("Model gagal dimuat.")
        st.exception(e)
        st.stop()

    if page == PAGES[0]:
        page_auto(model)
    elif page == PAGES[1]:
        page_csv(model)
    elif page == PAGES[2]:
        page_manual(model)
    else:
        page_about()

    st.markdown(
        '<div class="foot">Hasil prediksi bergantung pada kualitas data, feature '
        'engineering, dan kesesuaian preprocessing saat training.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
