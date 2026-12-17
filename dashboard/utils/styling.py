"""Visual theme, CSS styling, and Plotly theme configuration for BANKVISION."""

import html
import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg_primary": "#060A08",
    "bg_panel": "#0C1813",
    "bg_panel_alt": "#102119",
    "bg_card": "#0E1C16",
    "emerald": "#10B981",
    "emerald_bright": "#34D399",
    "emerald_dim": "#059669",
    "emerald_soft": "rgba(16, 185, 129, 0.14)",
    "border": "rgba(16, 185, 129, 0.24)",
    "border_strong": "rgba(52, 211, 153, 0.45)",
    "text_primary": "#F2F7F4",
    "text_secondary": "#9CAEA5",
    "text_muted": "#6F8379",
    "amber": "#F59E0B",
    "coral": "#F87171",
    "slate": "#64748B",
    "teal": "#14B8A6",
    "cyan": "#22D3EE",
}

CHART_SEQUENCE = [
    "#10B981",
    "#34D399",
    "#14B8A6",
    "#F59E0B",
    "#64748B",
    "#059669",
    "#22D3EE",
    "#F87171",
]

SEGMENT_COLORS = {
    "High Potential": "#10B981",
    "Medium Potential": "#F59E0B",
    "Low Potential": "#64748B",
}


def inject_global_styles() -> None:
    """Inject custom BANKVISION dark-emerald fintech CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&display=swap');

        :root {
            --bv-bg: #060A08;
            --bv-panel: #0C1813;
            --bv-panel-alt: #11241B;
            --bv-emerald: #10B981;
            --bv-emerald-bright: #34D399;
            --bv-border: rgba(16, 185, 129, 0.24);
            --bv-text: #F2F7F4;
            --bv-muted: #9CAEA5;
        }

        html, body, [class*="css"], .stApp {
            background-color: var(--bv-bg);
            color: var(--bv-text);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(16, 185, 129, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 88% 15%, rgba(5, 150, 105, 0.06) 0%, transparent 38%),
                #060A08;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #07110D 0%, #0A1611 65%, #07100C 100%);
            border-right: 1px solid rgba(16, 185, 129, 0.22);
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            border-radius: 10px;
            padding: 0.42rem 0.72rem;
            margin: 0;
            border: 1px solid transparent;
            transition: all 0.18s ease;
            color: #C7D4CD;
            font-size: 0.90rem;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(16, 185, 129, 0.10);
            border-color: rgba(16, 185, 129, 0.25);
            color: #F2F7F4;
        }
        section[data-testid="stSidebar"] .stRadio label[data-baseweb="radio"]:has(input:checked),
        section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.24) 0%, rgba(16, 185, 129, 0.08) 100%);
            border: 1px solid rgba(52, 211, 153, 0.55);
            color: #34D399 !important;
            font-weight: 600;
            box-shadow: 0 0 14px rgba(16, 185, 129, 0.16);
        }

        /* Headings */
        h1, h2, h3, .bv-serif {
            font-family: 'Playfair Display', Georgia, serif !important;
            letter-spacing: -0.01em;
            color: #F2F7F4;
        }
        .bv-accent {
            color: #34D399;
            font-style: italic;
            font-weight: 600;
        }

        /* Page Hero Header */
        .bv-hero {
            background: linear-gradient(135deg, rgba(14, 29, 23, 0.95) 0%, rgba(9, 19, 15, 0.92) 100%);
            border: 1px solid rgba(16, 185, 129, 0.28);
            border-radius: 16px;
            padding: 1.45rem 1.75rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(52, 211, 153, 0.12);
        }
        .bv-hero-eyebrow {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: #34D399;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .bv-hero-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 2.05rem;
            font-weight: 600;
            line-height: 1.18;
            color: #F2F7F4;
            margin: 0 0 0.4rem 0;
        }
        .bv-hero-subtitle {
            font-size: 0.96rem;
            color: #A2B5AC;
            margin: 0;
            line-height: 1.5;
        }

        /* KPI Card */
        .bv-kpi-card {
            background: linear-gradient(160deg, #0E1D17 0%, #09130F 100%);
            border: 1px solid rgba(16, 185, 129, 0.24);
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
            transition: border-color 0.2s ease, transform 0.2s ease;
            height: 100%;
        }
        .bv-kpi-card:hover {
            border-color: rgba(52, 211, 153, 0.55);
            transform: translateY(-2px);
        }
        .bv-kpi-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #8CA197;
            font-weight: 600;
            margin-bottom: 0.45rem;
        }
        .bv-kpi-value {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.82rem;
            font-weight: 700;
            color: #F2F7F4;
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }
        .bv-kpi-sub {
            font-size: 0.79rem;
            color: #34D399;
            font-weight: 500;
        }
        .bv-kpi-sub.muted {
            color: #8CA197;
        }
        .bv-kpi-sub.amber {
            color: #FBBF24;
        }

        /* Glass Panel */
        .bv-panel {
            background: linear-gradient(165deg, rgba(14, 29, 23, 0.92) 0%, rgba(9, 18, 14, 0.95) 100%);
            border: 1px solid rgba(16, 185, 129, 0.22);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32);
        }
        .bv-panel-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.18rem;
            font-weight: 600;
            color: #F2F7F4;
            margin-bottom: 0.55rem;
        }

        /* Decision Card */
        .bv-decision-card {
            background: linear-gradient(145deg, #0E2018 0%, #08120E 100%);
            border: 1px solid rgba(52, 211, 153, 0.38);
            border-radius: 16px;
            padding: 1.5rem 1.65rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), 0 0 24px rgba(16, 185, 129, 0.09);
        }
        .bv-badge {
            display: inline-block;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .bv-badge-high {
            background: rgba(16, 185, 129, 0.20);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.5);
        }
        .bv-badge-medium {
            background: rgba(245, 158, 11, 0.18);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.48);
        }
        .bv-badge-low {
            background: rgba(100, 116, 139, 0.22);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.4);
        }
        .bv-badge-danger {
            background: rgba(248, 113, 113, 0.16);
            color: #FCA5A5;
            border: 1px solid rgba(248, 113, 113, 0.45);
        }

        /* Sidebar brand & status box */
        .bv-brand-box {
            padding: 0.85rem 0.9rem 0.95rem 0.9rem;
            border-radius: 12px;
            background: linear-gradient(145deg, rgba(16, 185, 129, 0.15) 0%, rgba(12, 24, 19, 0.9) 100%);
            border: 1px solid rgba(52, 211, 153, 0.30);
            margin-bottom: 0.8rem;
        }
        .bv-brand-name {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.38rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #F2F7F4;
            margin: 0;
        }
        .bv-brand-tag {
            font-size: 0.74rem;
            color: #34D399;
            margin-top: 0.2rem;
            letter-spacing: 0.02em;
        }
        .bv-status-box {
            padding: 0.8rem 0.9rem;
            border-radius: 12px;
            background: #0A1510;
            border: 1px solid rgba(16, 185, 129, 0.22);
            font-size: 0.80rem;
            color: #A2B5AC;
            line-height: 1.55;
        }

        /* Streamlit native widgets refinement */
        div[data-testid="stMetric"] {
            background: #0C1813;
            border: 1px solid rgba(16, 185, 129, 0.22);
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
        }
        div[data-testid="stDataFrame"], .stDataFrame {
            border: 1px solid rgba(16, 185, 129, 0.22);
            border-radius: 12px;
            overflow: hidden;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            background: #0A1410;
            padding: 0.3rem;
            border-radius: 12px;
            border: 1px solid rgba(16, 185, 129, 0.18);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            color: #9CAEA5;
            font-weight: 500;
            padding: 0.45rem 0.95rem;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(16, 185, 129, 0.20) !important;
            color: #34D399 !important;
            border: 1px solid rgba(52, 211, 153, 0.4) !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid rgba(52, 211, 153, 0.42);
            background: linear-gradient(135deg, #0D261C 0%, #091A13 100%);
            color: #F2F7F4;
            font-weight: 600;
            transition: all 0.18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #34D399;
            background: linear-gradient(135deg, #113527 0%, #0D241B 100%);
            color: #34D399;
            box-shadow: 0 0 14px rgba(16, 185, 129, 0.25);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #10B981 0%, #059669 100%);
            color: #04120B;
            border: 1px solid #34D399;
        }
        .stButton > button[kind="primary"]:hover {
            color: #020A06;
            box-shadow: 0 0 18px rgba(52, 211, 153, 0.4);
        }
        hr {
            border-color: rgba(16, 185, 129, 0.18);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    eyebrow: str,
    title_prefix: str,
    title_accent: str,
    subtitle: str,
    title_suffix: str = "",
) -> None:
    """Render an editorial serif page hero banner with italic emerald accent."""
    safe_eyebrow = html.escape(eyebrow)
    safe_prefix = html.escape(title_prefix)
    safe_accent = html.escape(title_accent)
    safe_suffix = html.escape(title_suffix)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="bv-hero">
            <div class="bv-hero-eyebrow">{safe_eyebrow}</div>
            <h1 class="bv-hero-title">
                {safe_prefix} <span class="bv-accent">{safe_accent}</span> {safe_suffix}
            </h1>
            <p class="bv-hero-subtitle">{safe_sub}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Apply consistent dark-emerald fintech styling to any Plotly figure."""
    layout_kwargs = dict(
        paper_bgcolor="rgba(12, 24, 19, 0.0)",
        plot_bgcolor="rgba(10, 20, 16, 0.65)",
        font=dict(family="Inter, sans-serif", color="#E5EFE9", size=12),
        title_font=dict(family="Playfair Display, Georgia, serif", color="#F2F7F4", size=17),
        legend=dict(
            bgcolor="rgba(9, 18, 14, 0.72)",
            bordercolor="rgba(16, 185, 129, 0.24)",
            borderwidth=1,
            font=dict(color="#CFE0D6", size=11),
        ),
        margin=dict(l=45, r=24, t=54, b=45),
        hoverlabel=dict(
            bgcolor="#0B1913",
            bordercolor="#10B981",
            font=dict(color="#F2F7F4", family="Inter, sans-serif"),
        ),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(16, 185, 129, 0.20)",
        linecolor="rgba(16, 185, 129, 0.22)",
        tickfont=dict(color="#9CAEA5"),
        title_font=dict(color="#CFE0D6"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(16, 185, 129, 0.20)",
        linecolor="rgba(16, 185, 129, 0.22)",
        tickfont=dict(color="#9CAEA5"),
        title_font=dict(color="#CFE0D6"),
    )
    return fig
