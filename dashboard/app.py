from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ============================================================
# BANKVISION — Pastel Banking Intelligence & Campaign Platform
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "bank-full.csv"
MODEL_PATH = ROOT / "models" / "bank_term_deposit_model.pkl"
CONFIG_PATH = ROOT / "models" / "model_config.json"
PREDICTIONS_PATH = ROOT / "outputs" / "test_predictions.csv"
SEGMENTS_PATH = ROOT / "outputs" / "customer_segmentation.csv"
IMPORTANCE_PATH = ROOT / "outputs" / "feature_importance.csv"
VISUALS_PATH = ROOT / "visualizations"

st.set_page_config(
    page_title="BankVision | Banking Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Pastel palette
P = {
    "ink": "#344054",
    "muted": "#778399",
    "bg": "#F7F8FC",
    "surface": "#FFFFFF",
    "lavender": "#E9E4FA",
    "purple": "#9A8AD8",
    "mint": "#DDF3E9",
    "green": "#69B99A",
    "peach": "#FCE8DD",
    "coral": "#E99B83",
    "blue": "#DFECFA",
    "sky": "#80A9D6",
    "yellow": "#FFF2CC",
    "gold": "#D5AD5B",
    "pink": "#F8E2EC",
    "rose": "#D78DAA",
    "line": "#E8EAF1",
}
PALETTE = [P["purple"], P["green"], P["coral"], P["sky"], P["gold"], P["rose"]]

# Force the light theme for the current session (also set in .streamlit/config.toml)
try:
    for _k, _v in {
        "theme.base": "light", "theme.primaryColor": "#8E7CD0",
        "theme.backgroundColor": "#F7F8FC", "theme.secondaryBackgroundColor": "#EEE9FB",
        "theme.textColor": "#26334A",
    }.items():
        st._config.set_option(_k, _v)
except Exception:
    pass

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,600;0,700;1,600&display=swap');
:root {{ color-scheme: light only; }}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
  font-family:'DM Sans',sans-serif !important; color:#26334A !important;
}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background:linear-gradient(135deg,#F8F9FD 0%,#F2F6FB 55%,#FCF6F8 100%) !important;
}}
/* Top bar: pastel instead of dark, no separator */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {{
  background:transparent !important; box-shadow:none !important; border:0 !important;
}}
[data-testid="stToolbar"] *, header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {{
  color:#4A4377 !important; fill:#4A4377 !important;
}}
.block-container {{ padding-top:1.4rem; padding-bottom:3rem; max-width:1500px; }}

/* ---------- Text: always dark and readable on the light background ---------- */
.stApp p, .stApp span, .stApp label, .stApp small, .stApp li, .stApp td, .stApp th, .stApp div,
.stMarkdown, .stCaption, [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"],
[data-testid="stMarkdownContainer"] {{ color:#26334A; }}
h1,h2,h3,h4,h5,h6, .stApp h1, .stApp h2, .stApp h3 {{ color:#26334A !important; }}
h1 {{ font-family:'Playfair Display',serif; font-weight:700; letter-spacing:-.5px; }}
[data-testid="stCaptionContainer"], .stCaption {{ color:#53627A !important; }}
a {{ color:#5B4BB0 !important; }}
code {{ background:#EEE9FB !important; color:#3B2F7A !important; border-radius:6px; padding:1px 6px; }}
pre, pre code, [data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {{
  background:#F1ECFB !important; color:#2D2A57 !important;
}}
[data-testid="stCode"] {{ border:1px solid #DDD5F2 !important; border-radius:14px !important; }}
[data-testid="stCode"] span {{ color:#2D2A57 !important; }}

/* ---------- Hero / cards ---------- */
.hero {{ background:linear-gradient(110deg,#E9E4FA 0%,#E2F3EC 55%,#FCE8DD 100%);
 border:1px solid #E8E6F0; border-radius:24px; padding:26px 30px; margin-bottom:20px; }}
.hero h1 {{ margin:0; font-size:2.25rem; color:#26334A !important; }}
.hero p {{ color:#43516A !important; margin:.35rem 0 0 0; }}
.eyebrow {{ color:#665A9B !important; text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:800; }}
.metric-card {{ background:#FFFFFF; border:1px solid #E2E6EF; border-radius:18px; padding:17px 18px;
 box-shadow:0 4px 18px rgba(54,67,97,.055); min-height:112px; }}
.metric-label {{ color:#53627A !important; font-size:.78rem; font-weight:700; }}
.metric-value {{ color:#26334A !important; font-size:1.7rem; font-weight:800; margin-top:5px; }}
.metric-note {{ color:#59677D !important; font-size:.72rem; margin-top:2px; }}
.panel {{ background:#FFFFFF; border:1px solid #E2E6EF; border-radius:18px; padding:18px 20px; color:#26334A !important; }}
.panel * {{ color:#26334A !important; }}
.section-title {{ font-family:'Playfair Display',serif; font-size:1.35rem; margin:12px 0 4px; color:#26334A !important; }}
.small-muted {{ color:#53627A !important; font-size:.83rem; }}

/* ---------- Sidebar: colourful, no divider against the dashboard ---------- */
section[data-testid="stSidebar"], div[data-testid="stSidebar"] {{
  background:linear-gradient(180deg,#E4DBFA 0%,#D7E9F9 34%,#D6F0E4 68%,#FBDDCF 100%) !important;
  border:0 !important; border-right:0 !important; box-shadow:none !important; outline:0 !important;
}}
section[data-testid="stSidebar"] > div, div[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"], [data-testid="stSidebarHeader"] {{
  background:transparent !important; border:0 !important; box-shadow:none !important;
}}
[data-testid="stSidebarResizer"], [data-testid="stSidebar"] + div[role="separator"] {{ display:none !important; }}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {{
  font-family:'Playfair Display',serif; font-size:1.7rem; margin:0; color:#3B2F7A !important;
}}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
  color:#33415C !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{ gap:8px; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {{
  background:rgba(255,255,255,.66); border:1px solid rgba(255,255,255,.95);
  border-left:5px solid #B9A9EE; border-radius:14px; padding:10px 12px !important; margin:1px 0;
  box-shadow:0 2px 8px rgba(70,60,120,.07); transition:all .18s ease; width:100%;
}}
/* a different accent colour for each navigation item */
section[data-testid="stSidebar"] [data-testid="stRadio"] label:nth-child(5n+1) {{ border-left-color:#A793EA; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:nth-child(5n+2) {{ border-left-color:#7DB3E8; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:nth-child(5n+3) {{ border-left-color:#6CC3A0; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:nth-child(5n+4) {{ border-left-color:#F0A98F; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:nth-child(5n+5) {{ border-left-color:#E49BBB; }}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
  background:#FFFFFF; transform:translateX(4px); box-shadow:0 4px 12px rgba(70,60,120,.13);
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
  background:linear-gradient(100deg,#FFFFFF 0%,#EFE9FF 100%) !important;
  box-shadow:0 5px 16px rgba(92,74,160,.20); transform:translateX(4px);
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label span,
section[data-testid="stSidebar"] [data-testid="stRadio"] label div {{
  color:#2F3A56 !important; font-weight:600;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {{ color:#2A1F66 !important; font-weight:800; }}
/* hide the round radio dot so each item looks like a coloured nav tab */
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {{ display:none !important; }}
section[data-testid="stSidebar"] hr {{ border:0 !important; height:1px; background:rgba(92,74,160,.20) !important; }}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] {{
  color:#4A4377 !important; background:rgba(255,255,255,.7) !important; border-radius:10px !important;
}}

/* ---------- Buttons ---------- */
.stButton button, [data-testid="stFormSubmitButton"] button {{
  border-radius:12px; border:1px solid #BFB2EA !important; background:#E7E0FA !important; color:#2F2A5F !important; font-weight:800;
}}
.stButton button *, [data-testid="stFormSubmitButton"] button * {{ color:#2F2A5F !important; }}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {{ background:#D8CEF5 !important; border-color:#A999E0 !important; }}
.stDownloadButton button {{ border-radius:12px; background:#D9F1E6 !important; border:1px solid #A9D9C2 !important; color:#1F5240 !important; font-weight:800; }}
.stDownloadButton button * {{ color:#1F5240 !important; }}
.stDownloadButton button:hover {{ background:#C8EADB !important; }}

/* ---------- Inputs ---------- */
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stNumberInput"] > div > div, [data-testid="stTextInput"] > div > div {{
  color:#26334A !important; background-color:#FFFFFF !important; border-color:#D9D2EE !important;
}}
[data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] *, [data-testid="stNumberInput"] *,
[data-testid="stTextInput"] *, [data-testid="stTextArea"] *, [data-testid="stSlider"] * {{ color:#26334A !important; }}
[data-testid="stNumberInput"] button {{ background:#EEE9FB !important; }}
[data-testid="stNumberInput"] button svg {{ fill:#3B2F7A !important; }}
[data-baseweb="select"] svg {{ fill:#3B2F7A !important; }}
/* Dropdown menus and tooltips render in a portal outside the app: style them too */
div[data-baseweb="popover"], div[data-baseweb="popover"] > div, ul[role="listbox"], div[data-baseweb="menu"] {{
  background:#FFFFFF !important; color:#26334A !important; border-radius:12px !important;
}}
ul[role="listbox"] li, div[data-baseweb="menu"] li, [role="option"] {{ background:#FFFFFF !important; color:#26334A !important; }}
ul[role="listbox"] li:hover, [role="option"]:hover, [role="option"][aria-selected="true"] {{ background:#EEE9FB !important; color:#26334A !important; }}
ul[role="listbox"] li *, [role="option"] * {{ color:#26334A !important; }}
[data-testid="stTooltipContent"], div[data-baseweb="tooltip"], div[data-baseweb="tooltip"] > div {{
  background:#FFF4D6 !important; color:#26334A !important; border:1px solid #E8D49B !important;
}}
[data-testid="stTooltipContent"] * {{ color:#26334A !important; }}
/* Multi-select chips: pastel with dark text (default is a solid red chip) */
[data-baseweb="tag"] {{ background:#E7E0FA !important; border-radius:8px !important; }}
[data-baseweb="tag"] span, [data-baseweb="tag"] svg {{ color:#2F2A5F !important; fill:#2F2A5F !important; }}
/* Sliders */
[data-testid="stSlider"] [role="slider"] {{ background:#8E7CD0 !important; border-color:#8E7CD0 !important; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"] {{ color:#3B2F7A !important; }}
/* File uploader */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {{
  background:#F1ECFB !important; border:1.5px dashed #B9A9EE !important; border-radius:14px !important; color:#26334A !important;
}}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploader"] small {{ color:#26334A !important; }}
[data-testid="stFileUploaderDropzone"] button {{ background:#E7E0FA !important; color:#2F2A5F !important; border:1px solid #BFB2EA !important; }}
/* Forms, expanders, tabs */
[data-testid="stForm"] {{ background:#FFFFFF; border:1px solid #E2E6EF !important; border-radius:18px; padding:14px 18px; }}
[data-testid="stExpander"], [data-testid="stExpander"] details {{ background:#FFFFFF !important; border:1px solid #E2E6EF !important; border-radius:14px !important; }}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{ color:#26334A !important; background:transparent !important; }}
[data-baseweb="tab-list"] {{ background:transparent !important; }}
[data-baseweb="tab"] {{ color:#53627A !important; }}
[data-baseweb="tab"][aria-selected="true"] {{ color:#3B2F7A !important; font-weight:800; }}
[data-baseweb="tab-highlight"] {{ background:#8E7CD0 !important; }}
/* Metrics */
[data-testid="stMetric"] {{ background:#FFFFFF; border:1px solid #E2E6EF; border-radius:16px; padding:12px 16px; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color:#53627A !important; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ color:#26334A !important; font-weight:800; }}
/* Progress bar */
[data-testid="stProgress"] > div > div {{ background:#E7E0FA !important; }}
[data-testid="stProgress"] > div > div > div {{ background:linear-gradient(90deg,#9A8AD8,#69B99A) !important; }}
/* Alerts: pastel fills, dark text (default fills can be dark/translucent) */
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{ border-radius:14px !important; border:1px solid transparent; }}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {{ color:#26334A !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background:#DFECFA !important; border-color:#B7D2F0 !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ background:#DDF3E9 !important; border-color:#A9D9C2 !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ background:#FFF2CC !important; border-color:#E8D49B !important; }}
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]), [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ background:#FBE0E0 !important; border-color:#EBB4B4 !important; }}
[data-testid="stSpinner"] *, [data-testid="stToast"], [data-testid="stToast"] * {{ color:#26334A !important; }}
[data-testid="stToast"] {{ background:#FFFFFF !important; }}
/* Plotly modebar and hover labels stay light */
.js-plotly-plot .plotly .modebar {{ background:transparent !important; }}
.js-plotly-plot .plotly .modebar-btn path {{ fill:#6B6797 !important; }}

/* ---------- Tables: every table is a soft pastel table with dark text ---------- */
.bv-table-wrap {{ background:#F4F0FC; border:1px solid #DDD7EF; border-radius:14px; overflow:auto; margin:6px 0 14px 0; }}
table.bv-table {{ width:100%; border-collapse:separate; border-spacing:0; font-size:.86rem; background:#F4F0FC; }}
table.bv-table th {{ position:sticky; top:0; z-index:1; background:#E2DAF6; color:#26334A !important; font-weight:800;
  text-align:left; padding:9px 12px; border-bottom:1px solid #D0C6EC; white-space:nowrap; }}
table.bv-table td {{ color:#26334A !important; padding:8px 12px; border-bottom:1px solid #E6E0F5; white-space:nowrap; }}
table.bv-table tbody tr:nth-child(odd) td {{ background:#FAF8FE; }}
table.bv-table tbody tr:nth-child(even) td {{ background:#F0EBFA; }}
table.bv-table tbody tr:hover td {{ background:#E4F3EC; }}
table.bv-table td.bv-idx {{ background:#E9F3EE !important; font-weight:700; }}
table.bv-table td.bv-num {{ text-align:right; font-variant-numeric:tabular-nums; }}
hr {{ border:0; height:1px; background:#E2E6EF; }}
</style>
""", unsafe_allow_html=True)


# --------------------------- Data loading ---------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = [str(c).strip() for c in df.columns]
    return df


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return load_csv(str(path)) if exists(path) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def safe_model():
    if not exists(MODEL_PATH):
        return None, "Saved model not found"
    try:
        return load_model(str(MODEL_PATH)), "Loaded"
    except Exception as e:
        return None, f"Could not load model: {e}"


def safe_config():
    if not exists(CONFIG_PATH):
        return {}
    try:
        return load_json(str(CONFIG_PATH))
    except Exception:
        return {}


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Recreate the project's eight engineered features from raw bank fields."""
    x = frame.copy()
    if "pdays" in x:
        x["was_previously_contacted"] = (pd.to_numeric(x["pdays"], errors="coerce") != -1).astype(int)
    if "poutcome" in x:
        x["previous_success"] = (x["poutcome"].astype(str).str.lower() == "success").astype(int)
    if "age" in x:
        age = pd.to_numeric(x["age"], errors="coerce")
        x["age_group"] = pd.cut(
            age, bins=[0, 25, 35, 45, 55, 65, 120],
            labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
            include_lowest=True
        ).astype("object").fillna("Not Available")
    if "balance" in x:
        bal = pd.to_numeric(x["balance"], errors="coerce")
        x["balance_category"] = pd.cut(
            bal, bins=[-np.inf, 0, 1000, 5000, np.inf],
            labels=["Negative", "Low", "Medium", "High"]
        ).astype("object").fillna("Not Available")
    if "previous" in x:
        x["has_previous_campaign"] = (pd.to_numeric(x["previous"], errors="coerce").fillna(0) > 0).astype(int)
    if "pdays" in x:
        pdays = pd.to_numeric(x["pdays"], errors="coerce").fillna(-1)
        x["previous_contact_category"] = pd.cut(
            pdays, bins=[-1, 0, 2, 5, np.inf],
            labels=["None", "Low", "Medium", "High"],
            include_lowest=True
        ).astype("object").fillna("None")
    commitment_cols = [c for c in ["housing", "loan", "default"] if c in x]
    if commitment_cols:
        x["financial_commitments"] = sum((x[c].astype(str).str.lower() == "yes").astype(int) for c in commitment_cols)
    if "housing" in x and "loan" in x:
        x["has_any_loan"] = (
            (x["housing"].astype(str).str.lower() == "yes") |
            (x["loan"].astype(str).str.lower() == "yes")
        ).astype(int)
    return x


RAW_FEATURES = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "day", "month", "pdays",
    "previous", "poutcome"
]


def get_probability(model, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)
        classes = list(getattr(model, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else -1
        return np.asarray(probs)[:, pos_idx]
    preds = model.predict(x)
    return np.asarray(preds, dtype=float)


def get_threshold(config: dict) -> float:
    for key in ["threshold", "best_threshold", "selected_threshold"]:
        if key in config:
            try:
                return float(config[key])
            except Exception:
                pass
    return 0.16


def format_pct(x):
    return f"{x:.1%}" if pd.notna(x) else "—"


def metric_card(label: str, value: str, note: str = "", accent: str = "lavender"):
    bg = P.get(accent, P["lavender"])
    st.markdown(
        f'<div class="metric-card" style="background:linear-gradient(135deg,#fff 55%,{bg} 180%);">'
        f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True
    )


def page_header(title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">BANKVISION / INTELLIGENCE SUITE</div><h1>{title}</h1><p class="small-muted">{subtitle}</p>', unsafe_allow_html=True)


def pastel_layout(fig, height=350):
    fig.update_layout(
        height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FBFAFE",
        colorway=PALETTE,
        font=dict(family="DM Sans", color="#26334A", size=12),
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color="#344158")),
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(color="#344158"),
                   title_font=dict(color="#26334A")),
        yaxis=dict(gridcolor="#E9EAF2", zeroline=False, tickfont=dict(color="#344158"),
                   title_font=dict(color="#26334A")),
    )
    return fig


def show_table(data, height: int | None = None, hide_index: bool = False, max_rows: int = 1000, **_ignored):
    """Render a DataFrame/Series as a light pastel HTML table (never dark, always readable)."""
    import html as _html
    frame = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
    total = len(frame)
    view = frame.head(max_rows)

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        if isinstance(v, (float, np.floating)):
            return f"{v:,.0f}" if float(v).is_integer() and abs(v) < 1e15 else f"{v:,.4f}".rstrip("0").rstrip(".")
        if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
            return f"{v:,}" if abs(v) >= 100000 else str(v)
        return _html.escape(str(v))

    head = "".join(f"<th>{_html.escape(str(c))}</th>" for c in view.columns)
    if not hide_index:
        head = f"<th>{_html.escape(str(view.index.name or ''))}</th>" + head
    body = []
    for idx, row in zip(view.index, view.itertuples(index=False, name=None)):
        cells = "".join(
            f'<td class="{"bv-num" if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) else ""}">{fmt(v)}</td>'
            for v in row
        )
        if not hide_index:
            cells = f'<td class="bv-idx">{_html.escape(str(idx))}</td>' + cells
        body.append(f"<tr>{cells}</tr>")
    style = f"max-height:{int(height)}px;" if height else "max-height:560px;"
    st.markdown(
        f'<div class="bv-table-wrap" style="{style}"><table class="bv-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
    if total > max_rows:
        st.caption(f"Showing the first {max_rows:,} of {total:,} rows. Use the download button for the full table.")


def download_df(df: pd.DataFrame, label: str, filename: str):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", width="stretch")


def predict_frame(raw: pd.DataFrame, model, config: dict, threshold: float):
    x = add_engineered_features(raw)
    feature_order = config.get("features") or config.get("feature_order")
    if feature_order:
        missing = [c for c in feature_order if c not in x.columns]
        if missing:
            raise ValueError(f"Required model features are missing: {missing}")
        x = x[feature_order]
    probs = get_probability(model, x)
    out = raw.copy()
    out["Subscription_Probability"] = probs
    out["Predicted_Subscription"] = (probs >= threshold).astype(int)
    out["Prediction_Result"] = np.where(out["Predicted_Subscription"] == 1, "Likely to Subscribe", "Unlikely to Subscribe")
    out["Customer_Rank"] = pd.Series(probs).rank(method="first", ascending=False).astype(int).values
    out["Customer_Segment"] = pd.cut(
        probs, bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low Potential", "Medium Potential", "High Potential"]
    ).astype(str)
    return out


# Load core assets
df = pd.DataFrame()
load_error = None
if exists(DATA_PATH):
    try:
        df = load_dataset(str(DATA_PATH))
    except Exception as e:
        load_error = str(e)

predictions = safe_read_csv(PREDICTIONS_PATH)
segments = safe_read_csv(SEGMENTS_PATH)
importance = safe_read_csv(IMPORTANCE_PATH)
model, model_status = safe_model()
config = safe_config()
threshold_default = get_threshold(config)

if df.empty:
    st.error(f"Dataset not found or could not be loaded: {DATA_PATH}")
    st.info("Expected file: dataset/bank-full.csv (semicolon-separated). Keep this dashboard inside the dashboard/ folder.")
    st.stop()

if "y" in df:
    df["y_binary"] = (df["y"].astype(str).str.lower() == "yes").astype(int)
else:
    df["y_binary"] = np.nan

# Prediction output fallback: use existing saved predictions, otherwise make a test-like view from the dataset
if predictions.empty and model is not None:
    try:
        raw = df.drop(columns=["y", "y_binary"], errors="ignore")
        predictions = predict_frame(raw, model, config, threshold_default)
        if "y" in df:
            predictions["Actual_Subscription"] = df["y"].values
    except Exception:
        predictions = pd.DataFrame()

if not predictions.empty:
    if "Subscription_Probability" not in predictions:
        for c in ["probability", "Probability", "prediction_probability"]:
            if c in predictions:
                predictions["Subscription_Probability"] = predictions[c]
                break
    if "Predicted_Subscription" not in predictions and "Subscription_Probability" in predictions:
        predictions["Predicted_Subscription"] = (predictions["Subscription_Probability"] >= threshold_default).astype(int)
    if "Customer_Segment" not in predictions and "Subscription_Probability" in predictions:
        predictions["Customer_Segment"] = pd.cut(
            predictions["Subscription_Probability"], [-.001, .30, .60, 1.001],
            labels=["Low Potential", "Medium Potential", "High Potential"]
        ).astype(str)
    if "Customer_Rank" not in predictions and "Subscription_Probability" in predictions:
        predictions["Customer_Rank"] = predictions["Subscription_Probability"].rank(ascending=False, method="first").astype(int)

# Sidebar
with st.sidebar:
    st.markdown("## ✦ BankVision")
    st.caption("Intelligent Banking & Campaign Analytics")
    st.markdown("---")
    pages = [
        "Executive Overview", "Customer Profiles", "Data Explorer",
        "Campaign Intelligence", "Customer Segmentation", "Model Laboratory",
        "Prediction Results", "Model Explainability", "Prediction Studio",
        "Batch Prediction", "Smart Marketing Allocation", "What-if Simulator",
        "Human Review Center", "Banking Insights", "Executive Reports",
        "Dataset Health Monitor", "Threshold Optimization Explorer",
        "Customer Similarity Explorer", "Project Information"
    ]
    page = st.radio("NAVIGATION", pages, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**MODEL STATUS**")
    st.markdown(f"🟢 {model_status}" if model is not None else f"🟠 {model_status}")
    st.caption(f"Decision threshold · {threshold_default:.2f}")
    st.caption(f"Dataset · {len(df):,} records")


# Saved final test-set metrics (used by several pages)
known = {
    "Accuracy": .8672, "Precision": .4450, "Recall": .5473,
    "F1 Score": .4909, "ROC-AUC": .8013, "PR-AUC": .4580, "Log Loss": .2838
}

# Common data
positive_rate = float(df["y_binary"].mean()) if df["y_binary"].notna().any() else np.nan
yes_count = int(df["y_binary"].sum()) if df["y_binary"].notna().any() else 0
no_count = int(df["y_binary"].eq(0).sum()) if df["y_binary"].notna().any() else 0
has_test_actual = not predictions.empty and "Actual_Subscription" in predictions.columns
if has_test_actual:
    predictions["Actual_Binary"] = predictions["Actual_Subscription"].map(
        lambda v: 1 if str(v).lower() in ["yes", "1", "true"] else (0 if str(v).lower() in ["no", "0", "false"] else np.nan)
    )
    if predictions["Actual_Binary"].isna().all():
        predictions["Actual_Binary"] = pd.to_numeric(predictions["Actual_Subscription"], errors="coerce")


# ============================================================
# PAGE 1 — Executive Overview
# ============================================================
if page == "Executive Overview":
    st.markdown('<div class="hero"><div class="eyebrow">YOUR CAMPAIGN, IN A CLEARER LIGHT</div><h1>Banking intelligence, beautifully simple.</h1><p>Explore customer behaviour, campaign performance and machine-learning predictions in one place.</p></div>', unsafe_allow_html=True)
    c = st.columns(4)
    with c[0]: metric_card("CUSTOMERS ANALYSED", f"{len(df):,}", "Full bank marketing dataset", "lavender")
    with c[1]: metric_card("SUBSCRIBERS", f"{yes_count:,}", f"{format_pct(positive_rate)} of records", "mint")
    with c[2]: metric_card("NON-SUBSCRIBERS", f"{no_count:,}", "Historical target distribution", "peach")
    with c[3]: metric_card("MODEL THRESHOLD", f"{threshold_default:.2f}", "Validation-selected threshold", "blue")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown('<div class="section-title">Subscription distribution</div>', unsafe_allow_html=True)
        counts = pd.DataFrame({"Outcome": ["No subscription", "Subscribed"], "Customers": [no_count, yes_count]})
        fig = px.pie(counts, names="Outcome", values="Customers", hole=.66, color="Outcome",
                     color_discrete_map={"No subscription": P["blue"], "Subscribed": P["green"]})
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(pastel_layout(fig, 330), width="stretch")
    with right:
        st.markdown('<div class="section-title">Customer age profile</div>', unsafe_allow_html=True)
        if "age" in df:
            fig = px.histogram(df, x="age", color="y" if "y" in df else None, nbins=28,
                               barmode="overlay", opacity=.78,
                               color_discrete_sequence=[P["purple"], P["green"]])
            st.plotly_chart(pastel_layout(fig, 330), width="stretch")
        else:
            st.info("Age field not available.")

    a, b = st.columns(2)
    with a:
        st.markdown('<div class="section-title">Monthly campaign outcomes</div>', unsafe_allow_html=True)
        if "month" in df and "y" in df:
            monthly = df.groupby("month", observed=False)["y_binary"].mean().reset_index(name="Subscription rate")
            month_order = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
            monthly["month"] = pd.Categorical(monthly["month"].str.lower(), month_order, ordered=True)
            monthly = monthly.sort_values("month")
            fig = px.line(monthly, x="month", y="Subscription rate", markers=True)
            fig.update_traces(line_color=P["purple"], marker_size=9, fill="tozeroy", fillcolor="rgba(154,138,216,.12)")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(pastel_layout(fig, 310), width="stretch")
        else:
            st.info("Month or target field not available.")
    with b:
        st.markdown('<div class="section-title">Subscription by contact channel</div>', unsafe_allow_html=True)
        if "contact" in df and "y" in df:
            ch = df.groupby("contact", observed=False)["y_binary"].mean().reset_index()
            ch.columns = ["Contact channel", "Subscription rate"]
            fig = px.bar(ch, x="Contact channel", y="Subscription rate", color="Contact channel",
                         color_discrete_sequence=[P["purple"], P["green"], P["coral"]], text_auto=".1%")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(pastel_layout(fig, 310), width="stretch")
        else:
            st.info("Contact or target field not available.")
    st.markdown('<div class="section-title">Project snapshot</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">BankVision combines customer analytics, campaign intelligence, supervised learning, explainability and decision-support tools. The saved model uses pre-call customer and campaign-history fields; call duration and campaign count are excluded from prediction inputs to avoid information leakage.</div>', unsafe_allow_html=True)


# ============================================================
# PAGE 2 — Customer Profiles
# ============================================================
elif page == "Customer Profiles":
    page_header("Customer Profiles", "Understand the demographic and financial patterns behind the customer base.")
    numeric = [c for c in ["age", "balance", "day", "pdays", "previous"] if c in df]
    selected = st.multiselect("Explore numeric attributes", numeric, default=numeric[:2])
    if selected:
        cols = st.columns(min(3, len(selected)))
        for i, col in enumerate(selected):
            with cols[i % len(cols)]:
                fig = px.histogram(df, x=col, color="y" if "y" in df else None, nbins=30,
                                   color_discrete_sequence=[P["sky"], P["rose"]])
                st.plotly_chart(pastel_layout(fig, 270), width="stretch")
    cat_fields = [c for c in ["job", "marital", "education", "housing", "loan", "default"] if c in df]
    chosen = st.selectbox("Customer attribute", cat_fields)
    if "y" in df:
        summary = df.groupby(chosen, observed=False).agg(Customers=("y_binary", "size"), Subscription_Rate=("y_binary", "mean")).reset_index()
        left, right = st.columns(2)
        with left:
            fig = px.bar(summary, x=chosen, y="Customers", color=chosen, color_discrete_sequence=PALETTE)
            st.plotly_chart(pastel_layout(fig, 340), width="stretch")
        with right:
            fig = px.bar(summary, x=chosen, y="Subscription_Rate", color=chosen, color_discrete_sequence=PALETTE, text_auto=".1%")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(pastel_layout(fig, 340), width="stretch")
        show_table(summary.sort_values("Customers", ascending=False), width="stretch", hide_index=True)


# ============================================================
# PAGE 3 — Data Explorer
# ============================================================
elif page == "Data Explorer":
    page_header("Data Explorer", "Search, filter and inspect the underlying bank marketing records.")
    work = df.copy()
    f1, f2, f3 = st.columns(3)
    with f1:
        query = st.text_input("Search across visible values")
    with f2:
        target_filter = st.selectbox("Subscription outcome", ["All", "Yes", "No"])
    with f3:
        rows_per_page = st.selectbox("Rows per page", [25, 50, 100, 250], index=1)
    if target_filter != "All" and "y" in work:
        work = work[work["y"].astype(str).str.lower() == target_filter.lower()]
    if query:
        mask = work.astype(str).apply(lambda col: col.str.contains(query, case=False, na=False)).any(axis=1)
        work = work[mask]
    st.caption(f"Showing {len(work):,} matching records")
    page_no = st.number_input("Page", min_value=1, max_value=max(1, math.ceil(len(work) / rows_per_page)), value=1)
    show_table(work.iloc[(page_no-1)*rows_per_page:page_no*rows_per_page], width="stretch", height=460)
    download_df(work, "Download filtered data", "bankvision_filtered_data.csv")
    st.markdown("**Data quality overview**")
    q1, q2, q3, q4 = st.columns(4)
    with q1: metric_card("ROWS", f"{len(df):,}")
    with q2: metric_card("COLUMNS", str(df.shape[1]))
    with q3: metric_card("DUPLICATE ROWS", f"{df.duplicated().sum():,}")
    with q4: metric_card("MISSING CELLS", f"{int(df.isna().sum().sum()):,}")
    missing = df.isna().sum().reset_index()
    missing.columns = ["Column", "Missing values"]
    missing = missing[missing["Missing values"] > 0]
    if not missing.empty:
        st.plotly_chart(pastel_layout(px.bar(missing, x="Column", y="Missing values", color="Column", color_discrete_sequence=PALETTE)), width="stretch")
    else:
        st.success("No explicit null values detected. The dataset may still contain 'unknown' category values.")


# ============================================================
# PAGE 4 — Campaign Intelligence
# ============================================================
elif page == "Campaign Intelligence":
    page_header("Campaign Intelligence", "Discover which campaign contexts are associated with stronger historical subscription rates.")
    dims = [c for c in ["month", "contact", "day", "poutcome", "housing", "loan"] if c in df]
    chosen = st.selectbox("Break down campaign performance by", dims)
    if "y" in df:
        agg = df.groupby(chosen, observed=False).agg(Customers=("y_binary", "size"), Subscribers=("y_binary", "sum"), Rate=("y_binary", "mean")).reset_index()
        l, r = st.columns(2)
        with l:
            fig = px.bar(agg, x=chosen, y="Customers", color=chosen, color_discrete_sequence=PALETTE)
            st.plotly_chart(pastel_layout(fig), width="stretch")
        with r:
            fig = px.bar(agg, x=chosen, y="Rate", color=chosen, color_discrete_sequence=PALETTE, text_auto=".1%")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(pastel_layout(fig), width="stretch")
        show_table(agg.sort_values("Rate", ascending=False), width="stretch", hide_index=True)
    


# ============================================================
# PAGE 5 — Customer Segmentation
# ============================================================
elif page == "Customer Segmentation":
    page_header("Customer Segmentation", "Prioritise customers using model-estimated subscription propensity.")
    seg = segments.copy() if not segments.empty else predictions.copy()
    if not seg.empty and "Customer_Segment" in seg:
        segment_col = "Customer_Segment"
        if "Subscription_Probability" in seg:
            seg["Subscription_Probability"] = pd.to_numeric(seg["Subscription_Probability"], errors="coerce")
        counts = seg[segment_col].value_counts().reindex(["High Potential", "Medium Potential", "Low Potential"]).dropna().reset_index()
        counts.columns = ["Segment", "Customers"]
        l, r = st.columns(2)
        with l:
            fig = px.pie(counts, names="Segment", values="Customers", hole=.6,
                         color="Segment", color_discrete_map={"High Potential": P["green"], "Medium Potential": P["gold"], "Low Potential": P["blue"]})
            st.plotly_chart(pastel_layout(fig), width="stretch")
        with r:
            if "Subscription_Probability" in seg:
                fig = px.box(seg, x=segment_col, y="Subscription_Probability", color=segment_col, color_discrete_sequence=PALETTE)
                st.plotly_chart(pastel_layout(fig), width="stretch")
        show_table(counts, width="stretch", hide_index=True)
        if "Actual_Subscription" in seg:
            st.caption("Actual outcomes are retrospective test-set labels, not future customer outcomes.")
            show_table(seg.groupby(segment_col)["Actual_Subscription"].value_counts().unstack(fill_value=0), width="stretch")
        download_df(seg, "Download segment assignments", "bankvision_customer_segments.csv")
    else:
        st.info("No saved segmentation output or prediction file was found. Run 04_Model_Training.ipynb to create outputs/customer_segmentation.csv.")


# ============================================================
# PAGE 6 — Model Laboratory
# ============================================================
elif page == "Model Laboratory":
    page_header("Model Laboratory", "Compare candidate algorithms and inspect the selected model's test performance.")
    st.markdown('<div class="panel"><b>Selected model:</b> Tuned Gradient Boosting Classifier<br><b>Decision threshold:</b> 0.16 (selected using validation data)<br><span class="small-muted">The model was selected among the approaches tested in this experiment; it is not claimed to be universally optimal.</span></div>', unsafe_allow_html=True)
    known = {
        "Accuracy": .8672, "Precision": .4450, "Recall": .5473,
        "F1 Score": .4909, "ROC-AUC": .8013, "PR-AUC": .4580, "Log Loss": .2838
    }
    metric_df = pd.DataFrame({"Metric": list(known.keys()), "Test score": list(known.values())})
    l, r = st.columns([1, 1.2])
    with l:
        fig = px.bar(metric_df, x="Metric", y="Test score", color="Metric", color_discrete_sequence=PALETTE, text_auto=".3f")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(pastel_layout(fig, 360), width="stretch")
    with r:
        st.markdown("**Final untouched test-set metrics**")
        show_table(metric_df, width="stretch", hide_index=True)
        st.caption("These metrics correspond to the saved experiment results. Do not interpret accuracy alone as sufficient for this imbalanced classification task.")
    st.markdown("**Model comparison file**")
    comparison_candidates = [
        ROOT / "outputs" / "model_comparison.csv",
        ROOT / "outputs" / "model_comparison_results.csv",
        ROOT / "outputs" / "all_model_results.csv",
    ]
    comp = next((safe_read_csv(p) for p in comparison_candidates if exists(p)), pd.DataFrame())
    if not comp.empty:
        show_table(comp, width="stretch", hide_index=True)
        possible = [c for c in ["Accuracy", "Precision", "Recall", "F1 Score", "F1", "ROC-AUC", "PR-AUC"] if c in comp]
        if possible:
            metric = st.selectbox("Visualise comparison metric", possible)
            model_col = next((c for c in ["Model", "model", "Algorithm"] if c in comp), comp.columns[0])
            fig = px.bar(comp, x=model_col, y=metric, color=model_col, color_discrete_sequence=PALETTE, text_auto=".3f")
            st.plotly_chart(pastel_layout(fig, 380), width="stretch")
    else:
        st.info("No model-comparison CSV was found. Run 04_Model_Training.ipynb (it exports outputs/model_comparison.csv) to activate the full algorithm comparison chart.")
    st.markdown("**Confusion matrix — saved final test result**")
    cm = np.array([[7263, 722], [479, 579]])
    fig = px.imshow(cm, text_auto=True, x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
                    color_continuous_scale=["#F3F5FB", "#9A8AD8"], aspect="auto")
    st.plotly_chart(pastel_layout(fig, 320), width="stretch")
    st.caption("TN 7,263 · FP 722 · FN 479 · TP 579")


# ============================================================
# PAGE 7 — Prediction Results
# ============================================================
elif page == "Prediction Results":
    page_header("Prediction Results", "Review model outputs, predicted probabilities and test-set error patterns.")
    if predictions.empty:
        st.warning("Prediction results are not available. Ensure outputs/test_predictions.csv exists or the saved model can be loaded.")
    else:
        view = predictions.copy()
        if "Subscription_Probability" in view:
            view["Subscription_Probability"] = pd.to_numeric(view["Subscription_Probability"], errors="coerce")
            lo, hi = st.slider("Probability range", 0.0, 1.0, (0.0, 1.0), .01)
            view = view[view["Subscription_Probability"].between(lo, hi)]
        if "Customer_Segment" in view:
            selected_seg = st.multiselect("Segments", sorted(view["Customer_Segment"].dropna().unique()), default=sorted(view["Customer_Segment"].dropna().unique()))
            view = view[view["Customer_Segment"].isin(selected_seg)]
        if "Prediction_Result" in view:
            outcome = st.selectbox("Predicted outcome", ["All"] + sorted(view["Prediction_Result"].dropna().unique()))
            if outcome != "All":
                view = view[view["Prediction_Result"] == outcome]
        st.caption(f"{len(view):,} predictions match the selected filters.")
        show_table(view.head(1000), width="stretch", height=420)
        download_df(view, "Download filtered predictions", "bankvision_filtered_predictions.csv")
        l, r = st.columns(2)
        with l:
            if "Subscription_Probability" in view:
                fig = px.histogram(view, x="Subscription_Probability", nbins=30, color_discrete_sequence=[P["purple"]])
                st.plotly_chart(pastel_layout(fig), width="stretch")
        with r:
            if "Customer_Segment" in view:
                fig = px.histogram(view, x="Customer_Segment", color="Customer_Segment", color_discrete_sequence=PALETTE)
                st.plotly_chart(pastel_layout(fig), width="stretch")
        if has_test_actual and "Predicted_Subscription" in predictions:
            st.info("Actual-vs-predicted analysis below uses the held-out test labels.")
            pp = predictions.dropna(subset=["Actual_Binary"]).copy()
            pp["Predicted_Binary"] = pd.to_numeric(pp["Predicted_Subscription"], errors="coerce")
            pp["Result"] = np.select(
                [(pp.Actual_Binary == 1) & (pp.Predicted_Binary == 1),
                 (pp.Actual_Binary == 0) & (pp.Predicted_Binary == 0),
                 (pp.Actual_Binary == 0) & (pp.Predicted_Binary == 1)],
                ["True positive", "True negative", "False positive"], default="False negative"
            )
            fig = px.histogram(pp, x="Result", color="Result", color_discrete_sequence=PALETTE)
            st.plotly_chart(pastel_layout(fig, 300), width="stretch")


# ============================================================
# PAGE 8 — Model Explainability
# ============================================================
elif page == "Model Explainability":
    page_header("Model Explainability", "Understand which variables contribute most to the model's predictions.")
    if not importance.empty:
        imp = importance.copy()
        feature_col = next((c for c in ["Feature", "feature", "Feature Name", "feature_name"] if c in imp), imp.columns[0])
        value_col = next((c for c in ["Importance", "importance", "Mean", "mean"] if c in imp), imp.columns[-1])
        imp[value_col] = pd.to_numeric(imp[value_col], errors="coerce")
        imp = imp.dropna(subset=[value_col]).sort_values(value_col, ascending=True).tail(20)
        fig = px.bar(imp, x=value_col, y=feature_col, orientation="h", color=value_col, color_continuous_scale=["#E4EAF8", "#9A8AD8"])
        st.plotly_chart(pastel_layout(fig, 520), width="stretch")
        show_table(imp.sort_values(value_col, ascending=False), width="stretch", hide_index=True)
    else:
        # Grounded permutation importance values from the completed experiment.
        imp = pd.DataFrame({
            "Feature": ["month", "contact", "day", "poutcome", "pdays", "previous_success",
                        "financial_commitments", "age", "previous", "balance"],
            "Importance": [.11782, .06768, .06028, .05321, .02637, .01937, .01341, .00865, .00538, .00370]
        })
        fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale=["#E4EAF8", "#9A8AD8"])
        st.plotly_chart(pastel_layout(fig, 430), width="stretch")
        st.caption("Showing the saved permutation-importance values from the completed experiment.")
    
    st.markdown("**Local explanation**")
    if not predictions.empty and "Subscription_Probability" in predictions:
        idx = st.number_input("Prediction row to inspect", min_value=0, max_value=max(0, len(predictions)-1), value=0)
        row = predictions.iloc[int(idx)]
        st.metric("Predicted subscription probability", format_pct(float(row["Subscription_Probability"])))
        display_cols = [c for c in RAW_FEATURES if c in predictions.columns]
        show_table(row[display_cols].to_frame("Customer value"), width="stretch")
        
    else:
        st.info("Prediction file is required for a local customer profile.")


# ============================================================
# PAGE 9 — Prediction Studio
# ============================================================
elif page == "Prediction Studio":
    page_header("Prediction Studio", "Create a single-customer prediction using the saved model.")
    if model is None:
        st.error("Saved model could not be loaded. Check Python/scikit-learn compatibility and models/bank_term_deposit_model.pkl.")
    else:
        with st.form("single_prediction"):
            st.markdown("**Customer demographics**")
            a, b, c = st.columns(3)
            with a:
                age = st.number_input("Age", 18, 100, 35)
                job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown"])
                marital = st.selectbox("Marital status", ["married", "single", "divorced"])
                education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])
                default = st.selectbox("Credit in default?", ["no", "yes"])
            with b:
                balance = st.number_input("Account balance", value=1000, step=100)
                housing = st.selectbox("Housing loan?", ["no", "yes"])
                loan = st.selectbox("Personal loan?", ["no", "yes"])
                contact = st.selectbox("Contact channel", ["cellular", "telephone", "unknown"])
                day = st.slider("Last contact day", 1, 31, 15)
            with c:
                month = st.selectbox("Last contact month", ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], index=4)
                pdays = st.number_input("Days since previous contact (-1 = never)", min_value=-1, value=-1)
                previous = st.number_input("Previous contacts", min_value=0, value=0)
                poutcome = st.selectbox("Previous campaign outcome", ["unknown", "failure", "other", "success"])
            submit = st.form_submit_button("✨ Generate prediction", width="stretch")
        if submit:
            raw = pd.DataFrame([{
                "age": age, "job": job, "marital": marital, "education": education, "default": default,
                "balance": balance, "housing": housing, "loan": loan, "contact": contact, "day": day,
                "month": month, "pdays": pdays, "previous": previous, "poutcome": poutcome
            }])
            try:
                result = predict_frame(raw, model, config, threshold_default)
                prob = float(result.iloc[0]["Subscription_Probability"])
                st.markdown("---")
                l, r = st.columns([1, 1])
                with l:
                    st.metric("Estimated subscription probability", format_pct(prob))
                    st.success("Likely to subscribe" if prob >= threshold_default else "Unlikely to subscribe")
                    st.caption(f"Decision threshold: {threshold_default:.2f}")
                    st.progress(min(1.0, max(0.0, prob)))
                with r:
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number", value=prob*100, number={"suffix":"%"},
                        gauge={"axis":{"range":[0,100]}, "bar":{"color":P["purple"]},
                               "steps":[{"range":[0,30],"color":P["blue"]},{"range":[30,60],"color":P["yellow"]},{"range":[60,100],"color":P["mint"]}]}
                    ))
                    st.plotly_chart(pastel_layout(fig, 260), width="stretch")
                st.markdown("**Customer decision card**")
                show_table(result.T.rename(columns={0:"Value"}), width="stretch")
                st.info("Use this score as decision support, not as a guarantee. A positive-class probability is not automatically a calibrated probability of correctness.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.caption("Check that the model configuration feature order matches the engineered feature pipeline.")


# ============================================================
# PAGE 10 — Batch Prediction
# ============================================================
elif page == "Batch Prediction":
    page_header("Batch Prediction", "Upload a CSV of customers and score them in one run.")
    st.markdown("Your CSV should contain the 14 raw input fields below. Do not include `duration` or `campaign` as model inputs.")
    st.code(", ".join(RAW_FEATURES))
    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        st.markdown("**Preview**")
        show_table(batch.head())
        missing = [c for c in RAW_FEATURES if c not in batch.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        elif model is None:
            st.error("Saved model is not available.")
        elif st.button("Run batch predictions", width="stretch"):
            try:
                scored = predict_frame(batch[RAW_FEATURES], model, config, threshold_default)
                st.success(f"Scored {len(scored):,} customers.")
                show_table(scored.sort_values("Subscription_Probability", ascending=False), width="stretch", height=420)
                download_df(scored, "Download scored customers", "bankvision_batch_predictions.csv")
            except Exception as e:
                st.error(f"Batch prediction failed: {e}")


# ============================================================
# PAGE 11 — Smart Marketing Allocation Engine
# ============================================================
elif page == "Smart Marketing Allocation":
    page_header("Smart Marketing Allocation", "Turn model scores into a transparent, budget-aware outreach shortlist.")
    if predictions.empty or "Subscription_Probability" not in predictions:
        st.warning("Prediction probabilities are required. Ensure outputs/test_predictions.csv is available.")
    else:
        base = predictions.copy()
        base["Subscription_Probability"] = pd.to_numeric(base["Subscription_Probability"], errors="coerce")
        base = base.dropna(subset=["Subscription_Probability"]).sort_values("Subscription_Probability", ascending=False)
        l, r = st.columns(2)
        with l:
            budget = st.number_input("Campaign budget", min_value=0.0, value=50000.0, step=1000.0)
            cost = st.number_input("Estimated cost per contact", min_value=0.0, value=50.0, step=5.0)
            capacity = st.number_input("Maximum contact capacity", min_value=1, value=500, step=25)
        with r:
            min_prob = st.slider("Minimum predicted probability", 0.0, 1.0, 0.30, 0.01)
            segment_choice = st.multiselect("Eligible segments", ["High Potential", "Medium Potential", "Low Potential"],
                                            default=["High Potential", "Medium Potential"])
            st.caption("Selection is based on predicted probabilities only. Actual labels are not used to choose customers.")
        affordable = int(budget // cost) if cost > 0 else int(capacity)
        max_contacts = min(int(capacity), affordable)
        shortlist = base[base["Subscription_Probability"] >= min_prob]
        if "Customer_Segment" in shortlist and segment_choice:
            shortlist = shortlist[shortlist["Customer_Segment"].isin(segment_choice)]
        shortlist = shortlist.head(max_contacts).copy()
        n = len(shortlist)
        est_subs = float(shortlist["Subscription_Probability"].sum())
        spend = n * cost
        m = st.columns(4)
        with m[0]: metric_card("RECOMMENDED CONTACTS", f"{n:,}", "Ranked by model score", "lavender")
        with m[1]: metric_card("EXPECTED SUBSCRIBERS", f"{est_subs:.1f}", "Sum of estimated probabilities", "mint")
        with m[2]: metric_card("ESTIMATED SPEND", f"₹{spend:,.0f}", "Contacts × cost per contact", "peach")
        with m[3]: metric_card("BUDGET REMAINING", f"₹{max(0,budget-spend):,.0f}", "Indicative budget balance", "blue")
        if n:
            fig = px.histogram(shortlist, x="Subscription_Probability", nbins=20, color_discrete_sequence=[P["green"]])
            st.plotly_chart(pastel_layout(fig, 280), width="stretch")
            show_table(shortlist, width="stretch", height=380)
            download_df(shortlist, "Download recommended contact list", "bankvision_marketing_shortlist.csv")
        else:
            st.info("No customers meet the current probability, segment, budget and capacity constraints.")
        st.caption("Expected subscribers is a model-based estimate, not a guaranteed outcome. This shortlist is based on the available prediction file (typically the held-out test sample), not a live customer feed.")


# ============================================================
# PAGE 12 — What-if Simulator
# ============================================================
elif page == "What-if Simulator":
    page_header("What-if Campaign Simulator", "Explore how budget, threshold and capacity change the size and estimated yield of a campaign.")
    if predictions.empty or "Subscription_Probability" not in predictions:
        st.warning("Prediction probabilities are required for scenario simulation.")
    else:
        probs = pd.to_numeric(predictions["Subscription_Probability"], errors="coerce").dropna()
        c1, c2, c3 = st.columns(3)
        with c1: sim_threshold = st.slider("Probability threshold", 0.0, 1.0, threshold_default, .01)
        with c2: sim_capacity = st.number_input("Contact capacity", 1, 50000, 500, 25)
        with c3: sim_cost = st.number_input("Cost per contact (₹)", 0.0, 100000.0, 50.0, 5.0)
        sim_budget = st.number_input("Total campaign budget (₹)", 0.0, 100000000.0, 50000.0, 1000.0)
        count_budget = int(sim_budget // sim_cost) if sim_cost > 0 else int(sim_capacity)
        eligible = predictions.copy()
        eligible["Subscription_Probability"] = pd.to_numeric(eligible["Subscription_Probability"], errors="coerce")
        eligible = eligible.dropna(subset=["Subscription_Probability"]).query("Subscription_Probability >= @sim_threshold")
        selected = eligible.sort_values("Subscription_Probability", ascending=False).head(min(int(sim_capacity), count_budget))
        n = len(selected)
        expected = float(selected["Subscription_Probability"].sum())
        spend = n * sim_cost
        cols = st.columns(4)
        with cols[0]: metric_card("SELECTED CUSTOMERS", f"{n:,}", "Threshold + capacity + budget", "lavender")
        with cols[1]: metric_card("ESTIMATED SUBSCRIBERS", f"{expected:.1f}", "Sum of propensity scores", "mint")
        with cols[2]: metric_card("AVERAGE PROBABILITY", format_pct(selected["Subscription_Probability"].mean() if n else 0), "Selected list", "blue")
        with cols[3]: metric_card("CAMPAIGN COST", f"₹{spend:,.0f}", "Estimated contact cost", "peach")
        st.progress(min(1.0, n / max(1, len(predictions))))
        st.caption(f"Coverage of available scored records: {n/len(predictions):.1%} · Excluded from this scenario: {len(predictions)-n:,}")
        # Compare thresholds at fixed capacity and budget
        scenarios = []
        for t in [0.10, 0.16, 0.20, 0.30, 0.40, 0.50, 0.60]:
            pool = predictions.copy()
            pool["Subscription_Probability"] = pd.to_numeric(pool["Subscription_Probability"], errors="coerce")
            pool = pool.dropna(subset=["Subscription_Probability"])
            pool = pool[pool["Subscription_Probability"] >= t].sort_values("Subscription_Probability", ascending=False).head(min(int(sim_capacity), count_budget))
            scenarios.append({"Threshold": t, "Contacts": len(pool), "Expected subscribers": pool["Subscription_Probability"].sum(),
                              "Estimated cost": len(pool)*sim_cost})
        scen = pd.DataFrame(scenarios)
        l, r = st.columns(2)
        with l:
            fig = px.line(scen, x="Threshold", y="Contacts", markers=True)
            fig.update_traces(line_color=P["purple"], marker_size=9)
            st.plotly_chart(pastel_layout(fig, 310), width="stretch")
        with r:
            fig = px.line(scen, x="Threshold", y="Expected subscribers", markers=True)
            fig.update_traces(line_color=P["green"], marker_size=9)
            st.plotly_chart(pastel_layout(fig, 310), width="stretch")
        show_table(scen, width="stretch", hide_index=True)
        if n:
            st.markdown("**Customers selected in this scenario**")
            show_table(selected, width="stretch", height=300)
            download_df(selected, "Download scenario customer list", "bankvision_whatif_customers.csv")
        


# ============================================================
# PAGE 13 — Human Review Center
# ============================================================
elif page == "Human Review Center":
    page_header("Human-in-the-Loop Review Center", "Separate confident recommendations from cases that deserve human attention.")
    if predictions.empty or "Subscription_Probability" not in predictions:
        st.warning("Prediction probabilities are required.")
    else:
        review = predictions.copy()
        review["Subscription_Probability"] = pd.to_numeric(review["Subscription_Probability"], errors="coerce")
        confidence = st.slider("Auto-decision probability boundary", 0.50, 0.99, 0.80, .01)
        low_boundary = st.slider("Low-score boundary", 0.01, 0.49, 0.20, .01)
        review["Review_Status"] = np.select(
            [review["Subscription_Probability"] >= confidence,
             review["Subscription_Probability"] <= low_boundary],
            ["High-score queue", "Low-score queue"], default="Manual review"
        )
        status_counts = review["Review_Status"].value_counts().reindex(["High-score queue", "Manual review", "Low-score queue"]).fillna(0).reset_index()
        status_counts.columns = ["Queue", "Customers"]
        l, r = st.columns(2)
        with l:
            fig = px.pie(status_counts, names="Queue", values="Customers", hole=.6,
                         color="Queue", color_discrete_map={"High-score queue":P["green"],"Manual review":P["gold"],"Low-score queue":P["blue"]})
            st.plotly_chart(pastel_layout(fig, 320), width="stretch")
        with r:
            fig = px.histogram(review, x="Subscription_Probability", color="Review_Status", nbins=30,
                               color_discrete_sequence=PALETTE)
            st.plotly_chart(pastel_layout(fig, 320), width="stretch")
        show_table(status_counts, width="stretch", hide_index=True)
        selected_queue = st.selectbox("Open review queue", ["Manual review", "High-score queue", "Low-score queue"])
        queue = review[review["Review_Status"] == selected_queue].sort_values("Subscription_Probability", ascending=False)
        show_table(queue.head(500), width="stretch", height=350)
        download_df(queue, "Download selected review queue", "bankvision_review_queue.csv")
        if has_test_actual and "Predicted_Subscription" in predictions:
            st.markdown("**Retrospective test-set error distribution**")
            labelled = predictions.copy()
            labelled["Actual"] = labelled["Actual_Binary"]
            labelled["Predicted"] = pd.to_numeric(labelled["Predicted_Subscription"], errors="coerce")
            labelled["Error type"] = np.select(
                [(labelled.Actual==1)&(labelled.Predicted==1),(labelled.Actual==0)&(labelled.Predicted==0),
                 (labelled.Actual==0)&(labelled.Predicted==1)], ["True positive","True negative","False positive"], default="False negative")
            err = labelled["Error type"].value_counts().reset_index()
            err.columns = ["Error type","Customers"]
            fig = px.bar(err, x="Error type", y="Customers", color="Error type", color_discrete_sequence=PALETTE)
            st.plotly_chart(pastel_layout(fig, 300), width="stretch")
        


# ============================================================
# PAGE 14 — Banking Insights Assistant
# ============================================================
elif page == "Banking Insights":
    page_header("Banking Insights Assistant", "A transparent, rule-based insight layer generated from the loaded project data.")
    insights = []
    if "y" in df:
        insights.append(f"The historical subscription rate in the loaded dataset is {positive_rate:.1%}. The target is imbalanced, so PR-AUC, recall and precision are important alongside accuracy.")
    if "month" in df and "y" in df:
        month_rates = df.groupby("month", observed=False)["y_binary"].mean().dropna()
        if len(month_rates):
            best_m = month_rates.idxmax()
            worst_m = month_rates.idxmin()
            insights.append(f"Among recorded months, {best_m} has the highest observed subscription rate ({month_rates.max():.1%}); {worst_m} has the lowest ({month_rates.min():.1%}). This is an association in historical data, not proof that month causes conversion.")
    if "contact" in df and "y" in df:
        rates = df.groupby("contact", observed=False)["y_binary"].mean().dropna()
        if len(rates):
            best_c = rates.idxmax()
            insights.append(f"The {best_c} contact category has the highest observed subscription rate ({rates.max():.1%}) among the available contact categories.")
    if "poutcome" in df and "y" in df:
        rates = df.groupby("poutcome", observed=False)["y_binary"].mean().dropna()
        if "success" in rates.index:
            insights.append(f"Customers with a previous campaign outcome of 'success' show an observed subscription rate of {rates['success']:.1%} in this dataset.")
    if not importance.empty:
        fc = next((c for c in ["Feature","feature","Feature Name"] if c in importance), importance.columns[0])
        vc = next((c for c in ["Importance","importance"] if c in importance), importance.columns[-1])
        top = importance.sort_values(vc, ascending=False).iloc[0]
        insights.append(f"The strongest feature in the supplied importance table is {top[fc]}. Importance indicates predictive contribution, not causation.")
    else:
        insights.append("In the completed experiment, month, contact channel, day and previous campaign outcome were among the strongest permutation-importance features.")
    for i, insight in enumerate(insights, 1):
        st.markdown(f'<div class="panel" style="margin:10px 0;background:linear-gradient(100deg,#fff 70%,{[P["lavender"],P["mint"],P["peach"],P["blue"]][(i-1)%4]} 180%);"><b>Insight {i:02d}</b><br>{insight}</div>', unsafe_allow_html=True)
    st.markdown("**Business interpretation and guardrails**")
    st.markdown("""
- Use model scores to prioritise human-reviewed outreach, not to automatically deny or restrict services.
- Compare campaign response across groups and monitor for unfair differences.
- Validate these historical patterns on newer data before changing campaign policy.
- Keep personal data secure and follow applicable consent and contact regulations.
- Prediction probabilities are estimates; they are not guaranteed conversion rates.
""")


# ============================================================
# PAGE 15 — Executive Reports
# ============================================================
elif page == "Executive Reports":
    page_header("Executive Reports", "Export a concise management pack and the supporting analysis tables.")
    st.markdown("The PDF report is generated locally from the project data and the experiment metrics already established.")
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
        import io

        def build_pdf():
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=1.6*cm, leftMargin=1.6*cm, topMargin=1.5*cm, bottomMargin=1.5*cm)
            styles = getSampleStyleSheet()
            styles.add(ParagraphStyle(name="Brand", parent=styles["Title"], textColor=colors.HexColor("#7669A8"), fontSize=24, spaceAfter=8))
            styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], textColor=colors.HexColor("#69778C"), leading=15))
            story = [Paragraph("BankVision", styles["Brand"]),
                     Paragraph("Bank Term Deposit Subscription Prediction — Executive Report", styles["Heading2"]),
                     Paragraph(f"Generated from {len(df):,} loaded customer records.", styles["Sub"]), Spacer(1, 14)]
            story.append(Paragraph("1. Executive overview", styles["Heading2"]))
            story.append(Paragraph(f"Historical subscribers: {yes_count:,} ({positive_rate:.1%}); non-subscribers: {no_count:,}. "
                                   "The project applies supervised machine learning to estimate term-deposit subscription propensity.", styles["BodyText"]))
            story.append(Spacer(1, 10))
            story.append(Paragraph("2. Selected model performance", styles["Heading2"]))
            data = [["Metric", "Test score"]] + [[k, f"{v:.4f}"] for k, v in known.items()]
            table = Table(data, colWidths=[7*cm, 5*cm])
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#E9E4FA")),
                                       ("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#344054")),
                                       ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#E4E7EF")),
                                       ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F8F9FC")]),
                                       ("PADDING",(0,0),(-1,-1),7)]))
            story.append(table); story.append(Spacer(1, 10))
            story.append(Paragraph("3. Confusion matrix", styles["Heading2"]))
            cmdata = [["", "Predicted no", "Predicted yes"], ["Actual no", "7,263", "722"], ["Actual yes", "479", "579"]]
            cmt = Table(cmdata, colWidths=[4*cm,4*cm,4*cm])
            cmt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DDF3E9")),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#E4E7EF")),("PADDING",(0,0),(-1,-1),7)]))
            story.append(cmt); story.append(Spacer(1, 10))
            story.append(Paragraph("4. Methodology and responsible use", styles["Heading2"]))
            story.append(Paragraph("The final model is a tuned Gradient Boosting Classifier with a validation-selected threshold of 0.16. "
                                   "Duration and campaign count are excluded from pre-call prediction inputs. The dataset is imbalanced; "
                                   "precision, recall, F1 and PR-AUC should be considered together. Feature importance is predictive, not causal. "
                                   "Campaign allocation estimates are not guaranteed outcomes and should be subject to human review.", styles["BodyText"]))
            story.append(Spacer(1, 12))
            story.append(Paragraph("5. Limitations", styles["Heading2"]))
            story.append(Paragraph("Results reflect the supplied historical dataset and one held-out test experiment. Performance may change with time, "
                                   "customer mix, contact strategy or data quality. The dashboard does not connect to a live banking system.", styles["BodyText"]))
            doc.build(story)
            return buffer.getvalue()

        pdf_bytes = build_pdf()
        st.download_button("📄 Download Executive PDF Report", pdf_bytes, "BankVision_Executive_Report.pdf", "application/pdf", width="stretch")
    except Exception as e:
        st.warning(f"PDF generation needs ReportLab. Install it with: pip install reportlab. Details: {e}")
    st.markdown("**Export supporting tables**")
    download_df(df, "Download source dataset", "bankvision_source_dataset.csv")
    if not predictions.empty:
        download_df(predictions, "Download prediction results", "bankvision_predictions.csv")
    if not segments.empty:
        download_df(segments, "Download segmentation results", "bankvision_segmentation.csv")
    if not importance.empty:
        download_df(importance, "Download feature importance", "bankvision_feature_importance.csv")


# ============================================================
# EXTRA PAGE — Dataset Health Monitor
# ============================================================
elif page == "Dataset Health Monitor":
    page_header("Dataset Health Monitor", "Monitor completeness, duplicates, category quality and target imbalance.")
    missing = df.isna().sum()
    unknowns = df.select_dtypes(include="object").apply(lambda col: col.astype(str).str.lower().eq("unknown").sum())
    dupes = int(df.duplicated().sum())
    c = st.columns(4)
    with c[0]: metric_card("RECORDS", f"{len(df):,}", "Loaded rows", "lavender")
    with c[1]: metric_card("FEATURES", f"{df.shape[1]:,}", "Loaded columns", "mint")
    with c[2]: metric_card("DUPLICATES", f"{dupes:,}", "Exact duplicate rows", "peach")
    with c[3]: metric_card("MISSING CELLS", f"{int(missing.sum()):,}", "Explicit nulls", "blue")
    health = pd.DataFrame({"Column": df.columns, "Missing": [int(missing.get(c, 0)) for c in df.columns],
                           "Unknown category": [int(unknowns.get(c, 0)) for c in df.columns]})
    health["Missing %"] = health["Missing"] / max(1, len(df)) * 100
    show_table(health.sort_values(["Missing", "Unknown category"], ascending=False), width="stretch", hide_index=True)
    fig = px.bar(health.melt(id_vars="Column", value_vars=["Missing", "Unknown category"], var_name="Issue", value_name="Count"),
                 x="Column", y="Count", color="Issue", barmode="group", color_discrete_sequence=[P["purple"], P["coral"]])
    st.plotly_chart(pastel_layout(fig, 360), width="stretch")
    if "y" in df:
        st.markdown("**Target balance**")
        balance = df["y"].value_counts().rename_axis("Outcome").reset_index(name="Customers")
        fig = px.pie(balance, names="Outcome", values="Customers", hole=.62, color_discrete_sequence=[P["blue"], P["green"]])
        st.plotly_chart(pastel_layout(fig, 300), width="stretch")
    st.caption("The source dataset may encode missing categorical information as 'unknown', which is distinct from an actual null cell.")


# ============================================================
# EXTRA PAGE — Threshold Optimization Explorer
# ============================================================
elif page == "Threshold Optimization Explorer":
    page_header("Threshold Optimization Explorer", "Explore the precision-recall trade-off without retraining the model.")
    if predictions.empty or not has_test_actual or "Subscription_Probability" not in predictions:
        st.warning("This page requires saved test predictions with both Subscription_Probability and Actual_Subscription. Threshold selection must be done on validation data, not on the test set.")
    else:
        st.warning("The chart below is a retrospective test-set diagnostic only. Do not use it to choose or tune the production threshold. The project's threshold of 0.16 was selected on validation data.")
        y_true = predictions["Actual_Binary"].to_numpy()
        probs = pd.to_numeric(predictions["Subscription_Probability"], errors="coerce").to_numpy()
        rows = []
        for t in np.linspace(.05, .95, 37):
            pred = (probs >= t).astype(int)
            tp = int(((y_true == 1) & (pred == 1)).sum())
            fp = int(((y_true == 0) & (pred == 1)).sum())
            fn = int(((y_true == 1) & (pred == 0)).sum())
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = 2*precision*recall/max(1e-12, precision+recall)
            rows.append({"Threshold": t, "Precision": precision, "Recall": recall, "F1": f1})
        curves = pd.DataFrame(rows)
        fig = px.line(curves, x="Threshold", y=["Precision", "Recall", "F1"], markers=True,
                      color_discrete_sequence=[P["purple"], P["green"], P["coral"]])
        st.plotly_chart(pastel_layout(fig, 390), width="stretch")
        show_table(curves, width="stretch", hide_index=True)
        st.metric("Validation-selected threshold used by project", f"{threshold_default:.2f}")


# ============================================================
# EXTRA PAGE — Customer Similarity Explorer
# ============================================================
elif page == "Customer Similarity Explorer":
    page_header("Customer Similarity Explorer", "Find customers with similar observable profiles using a simple mixed-type distance.")
    st.caption("Similarity is a profile comparison, not a subscription probability or a causal explanation.")
    candidates = [c for c in RAW_FEATURES if c in df.columns]
    chosen_cols = st.multiselect("Attributes used for similarity", candidates,
                                 default=[c for c in ["age", "job", "marital", "education", "housing", "loan", "contact"] if c in candidates])
    if len(chosen_cols) < 2:
        st.info("Choose at least two attributes.")
    else:
        idx = st.number_input("Reference customer row", min_value=0, max_value=len(df)-1, value=0)
        sample_size = st.slider("Maximum comparison sample", 100, min(5000, len(df)), min(1000, len(df)), 100)
        reference = df.iloc[int(idx)][chosen_cols]
        sample = df[chosen_cols].sample(sample_size, random_state=42)
        distances = pd.Series(0.0, index=sample.index)
        for col in chosen_cols:
            series = sample[col].astype(str).fillna("Not Available")
            ref_val = str(reference[col])
            if pd.api.types.is_numeric_dtype(df[col]):
                values = pd.to_numeric(sample[col], errors="coerce")
                spread = pd.to_numeric(df[col], errors="coerce").std()
                spread = spread if pd.notna(spread) and spread > 0 else 1
                distances += ((values - float(reference[col])) / spread).abs().fillna(1)
            else:
                distances += (series != ref_val).astype(float)
        distances = distances / len(chosen_cols)
        similar = sample.assign(Similarity_Score=(1 - distances).clip(0, 1)).sort_values("Similarity_Score", ascending=False)
        similar = similar[similar.index != int(idx)].head(25)
        st.markdown("**Reference customer**")
        show_table(reference.to_frame("Reference value"), width="stretch")
        st.markdown("**Closest profiles in the sampled dataset**")
        show_table(df.loc[similar.index, chosen_cols].assign(Similarity_Score=similar["Similarity_Score"]), width="stretch")
        download_df(df.loc[similar.index, chosen_cols].assign(Similarity_Score=similar["Similarity_Score"]),
                    "Download similar profiles", "bankvision_similar_customers.csv")


# ============================================================
# PAGE 16 — Project Information
# ============================================================
elif page == "Project Information":
    page_header("Project Information", "The story, methodology and responsible-use principles behind BankVision.")
    st.markdown("""
<div class="hero">
<div class="eyebrow">PROJECT PURPOSE</div>
<h1>From customer data to smarter campaign decisions.</h1>
<p>An end-to-end machine-learning project that predicts bank term-deposit subscription propensity and translates model outputs into useful campaign intelligence.</p>
</div>
""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("DATASET", "Bank Marketing", "UCI-style bank-full dataset", "lavender")
    with c2: metric_card("RECORDS", f"{len(df):,}", "Loaded from local CSV", "mint")
    with c3: metric_card("PREDICTORS", "22", "14 raw + 8 engineered features", "peach")
    st.markdown("### Methodology")
    st.markdown("""
1. Data inspection, cleaning and duplicate handling.
2. Replace unknown categories with a consistent unavailable category.
3. Median imputation and scaling for numeric variables; most-frequent imputation and one-hot encoding for categorical variables.
4. Engineer eight additional pre-call customer-history features.
5. Compare nine candidate algorithms and select a tuned Gradient Boosting model using validation performance.
6. Select a decision threshold on validation data and evaluate once on the untouched test set.
7. Translate model scores into segments, explainability views and campaign-planning tools.
""")
    st.markdown("### Technology stack")
    st.markdown("Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit · Plotly · ReportLab")
    st.markdown("### Model results")
    show_table(pd.DataFrame({"Metric": list(known.keys()), "Test score": list(known.values())}), width="stretch", hide_index=True)
    st.markdown("### Responsible AI and limitations")
    st.markdown("""
- The model estimates patterns in historical data; it does not establish causation.
- The positive class is relatively rare, so accuracy alone is not an adequate performance measure.
- Probability scores should not be described as certainty or guaranteed conversion.
- Monitor drift, subgroup performance, false positives and false negatives.
- Do not use the model as the sole basis for decisions that restrict access to banking products or services.
- This is a local academic analytics dashboard, not a live bank integration.
""")
    st.markdown("### Notebook pipeline")
    show_table(pd.DataFrame({
        "Notebook": ["01_Data_Exploration.ipynb", "02_Data_Preprocessing.ipynb", "03_Feature_Engineering.ipynb", "04_Model_Training.ipynb"],
        "Purpose": [
            "Load the data, inspect quality, explore distributions, relationships and outliers.",
            "Remove duplicates, replace unknown values, separate the target and drop leakage columns.",
            "Create engineered features, split train/validation/test, build the preprocessing pipeline.",
            "Compare algorithms, tune, pick the threshold, evaluate, explain and export the model and outputs.",
        ],
        "Main outputs": [
            "Charts and data-quality findings",
            "outputs/pipeline_state/02_cleaned.pkl",
            "outputs/X_train.csv, X_test.csv, y_train.csv, y_test.csv",
            "models/*.pkl, models/model_config.json, outputs/*.csv, visualizations/*.png",
        ],
    }), hide_index=True)
    st.markdown("### Local project files")
    for path in [DATA_PATH, MODEL_PATH, CONFIG_PATH, PREDICTIONS_PATH, SEGMENTS_PATH, IMPORTANCE_PATH]:
        st.write(("🟢 " if exists(path) else "⚪ ") + str(path.relative_to(ROOT)))


st.markdown("---")
st.markdown('<div style="text-align:center;color:#98A1B1;font-size:.78rem;">✦ BANKVISION · PASTEL FINTECH ANALYTICS · ACADEMIC DECISION-SUPPORT PROJECT</div>', unsafe_allow_html=True)
