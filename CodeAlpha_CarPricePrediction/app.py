"""AutoValue AI — Intelligent Car Price Prediction System.

Refined, responsive SaaS-grade Streamlit analytics dashboard powered by
pre-trained, leak-free scikit-learn pipelines and real evaluation artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    DATASET_PATH,
    IMAGES_DIR,
    MODELS_DIR,
    REFERENCE_YEAR,
    clean_dataset,
    extract_model_family,
    load_dataset,
)

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------
NAVY = "#0F172A"
NAVY_MUTED = "#334155"
SLATE = "#64748B"
TEAL = "#0F766E"
TEAL_SOFT = "#CCFBF1"
BLUE = "#1D4ED8"
BLUE_MUTED = "#2563EB"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
BORDER = "#E2E8F0"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#F8FAFC"

NAV_ITEMS = [
    "Dashboard",
    "Car Price Prediction",
    "Model Comparison",
    "Explainability & EDA",
]

PLOTLY_BASE_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", color=NAVY, size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=SURFACE_ALT,
    hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", font_size=12),
    xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER),
    yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER),
)

# ---------------------------------------------------------------------------
# Page Config & Responsive SaaS Styles
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoValue AI — Car Price Prediction",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* ---------------- Global Canvas ---------------- */
        html, body, [class*="css"] {
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #0F172A;
        }
        .stApp {
            background-color: #F5F7FA;
            overflow-x: hidden;
        }
        .block-container {
            max-width: 1440px;
            padding-top: 1.5rem !important;
            padding-bottom: 2.25rem !important;
            padding-left: clamp(1rem, 2.5vw, 2.25rem) !important;
            padding-right: clamp(1rem, 2.5vw, 2.25rem) !important;
            overflow-x: hidden;
        }
        /* Hide unnecessary default chrome */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(245, 247, 250, 0.88);
            backdrop-filter: blur(6px);
            border-bottom: 1px solid #E2E8F0;
        }

        /* ---------------- Typography ---------------- */
        h1, h2, h3, h4 {
            color: #0F172A !important;
            letter-spacing: -0.02em;
        }
        .page-title {
            font-size: clamp(1.35rem, 2vw, 1.7rem);
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.15rem 0;
            line-height: 1.25;
            overflow-wrap: break-word;
        }
        .page-subtitle {
            font-size: 0.94rem;
            color: #475569;
            margin: 0 0 1.1rem 0;
            line-height: 1.45;
        }
        .section-heading {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.25rem 0 0.65rem 0;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }
        .form-section-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #0F766E;
            margin: 0.85rem 0 0.35rem 0;
            padding-bottom: 0.28rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .form-section-label:first-child {
            margin-top: 0;
        }

        /* ---------------- Sidebar ---------------- */
        section[data-testid="stSidebar"][aria-expanded="true"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
            width: 260px !important;
            min-width: 240px !important;
        }
        section[data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 0 !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.1rem;
            padding-bottom: 1rem;
        }
        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0 0 0.85rem 0;
            margin-bottom: 0.6rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .brand-mark {
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .brand-name {
            font-size: 1rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.1;
            margin: 0;
        }
        .brand-tag {
            font-size: 0.72rem;
            color: #64748B;
            margin: 0.1rem 0 0 0;
        }
        /* Clean pill navigation for sidebar radio */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.25rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: transparent;
            border-radius: 8px;
            padding: 0.5rem 0.7rem;
            margin: 0;
            transition: background-color 0.15s ease;
            border: 1px solid transparent;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: #F1F5F9;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: #F0FDFA;
            border-color: #99F6E4;
            color: #0F766E !important;
            font-weight: 600;
        }
        .sidebar-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.5rem;
        }
        .sidebar-card-title {
            font-size: 0.69rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #64748B;
            margin-bottom: 0.45rem;
        }
        .sidebar-kv {
            font-size: 0.78rem;
            color: #334155;
            margin-bottom: 0.35rem;
            line-height: 1.35;
        }
        .sidebar-kv strong {
            color: #0F172A;
            font-weight: 600;
        }
        .sidebar-meta-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.77rem;
            color: #475569;
            padding-top: 0.38rem;
            margin-top: 0.38rem;
            border-top: 1px solid #E2E8F0;
        }
        .sidebar-footer {
            font-size: 0.72rem;
            color: #64748B;
            line-height: 1.4;
            padding-top: 0.65rem;
            margin-top: 0.85rem;
            border-top: 1px solid #E2E8F0;
        }

        /* ---------------- Dashboard Intro ---------------- */
        .dash-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F766E;
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.85rem;
        }
        .dash-header h1 {
            font-size: clamp(1.35rem, 2.2vw, 1.75rem);
            font-weight: 800;
            color: #0F172A;
            margin: 0;
            line-height: 1.2;
        }
        .dash-header p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #475569;
        }
        .badge-group {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }
        .meta-badge {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 600;
            color: #0F766E;
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            border-radius: 999px;
            padding: 0.22rem 0.65rem;
            white-space: nowrap;
        }
        .meta-badge.navy {
            color: #1E3A8A;
            background: #EFF6FF;
            border-color: #DBEAFE;
        }

        /* ---------------- KPI & Surface Cards ---------------- */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: clamp(1.4rem, 1.9vw, 1.8rem);
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.25rem;
        }
        .kpi-value.accent { color: #0F766E; }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            line-height: 1.35;
            overflow-wrap: break-word;
        }
        .scenario-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .scenario-card.secondary {
            border-left-color: #1D4ED8;
        }
        .scenario-card .sc-tag {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #0F766E;
        }
        .scenario-card.secondary .sc-tag { color: #1D4ED8; }
        .scenario-card .sc-model {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.2rem 0 0.5rem 0;
        }
        .scenario-stats {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.45rem 0.75rem;
        }
        .sc-stat-label {
            font-size: 0.7rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .sc-stat-val {
            font-size: 0.92rem;
            font-weight: 700;
            color: #0F172A;
        }

        /* ---------------- Prediction Result Card ---------------- */
        .result-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 52%, #0F766E 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 1.4rem 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
            margin-bottom: 0.85rem;
        }
        .result-card .rc-eyebrow {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #CCFBF1;
        }
        .result-card .rc-price {
            font-size: clamp(1.95rem, 3vw, 2.55rem);
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.12;
            margin: 0.3rem 0 0.18rem 0;
            overflow-wrap: break-word;
        }
        .result-card .rc-inr {
            font-size: 1rem;
            font-weight: 500;
            color: #E2E8F0;
            margin-bottom: 0.75rem;
        }
        .result-card .rc-range {
            display: inline-block;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 8px;
            padding: 0.38rem 0.72rem;
            font-size: 0.84rem;
            color: #F8FAFC;
            line-height: 1.4;
        }
        .result-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 0.75rem;
        }
        .result-stat-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.72rem 0.88rem;
        }
        .result-stat-box .rs-label {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.18rem;
        }
        .result-stat-box .rs-val {
            font-size: 1rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
            overflow-wrap: break-word;
        }
        .result-stat-box .rs-sub {
            font-size: 0.73rem;
            color: #64748B;
            margin-top: 0.1rem;
        }

        /* ---------------- Takeaway / Explainer Note ---------------- */
        .takeaway-note {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #0F766E;
            border-radius: 8px;
            padding: 0.7rem 0.95rem;
            font-size: 0.85rem;
            color: #334155;
            line-height: 1.5;
            margin: 0.55rem 0 1rem 0;
        }
        .takeaway-note strong {
            color: #0F172A;
        }
        .muted-caption {
            font-size: 0.78rem;
            color: #64748B;
            line-height: 1.45;
            margin-top: 0.25rem;
        }

        /* ---------------- Styled Native Containers & Controls ---------------- */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-color: #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
        }
        .stButton > button[kind="primary"] {
            background-color: #0F766E;
            border-color: #0F766E;
            border-radius: 9px;
            font-weight: 600;
            min-height: 44px;
            transition: background-color 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #0D9488;
            border-color: #0D9488;
        }
        /* Clean scrollable tab bar on narrow viewports */
        button[data-baseweb="tab"] {
            font-size: 0.87rem;
            font-weight: 600;
            padding: 0.55rem 0.85rem;
            white-space: nowrap;
        }
        div[data-baseweb="tab-list"] {
            gap: 0.2rem;
            overflow-x: auto;
            border-bottom: 1px solid #E2E8F0;
        }
        /* Radio wrap for Scenario switcher */
        div[data-testid="stRadio"] div[role="radiogroup"] {
            flex-wrap: wrap;
            gap: 0.4rem 0.9rem;
        }
        /* Ensure Plotly charts never force horizontal overflow */
        div[data-testid="stPlotlyChart"],
        div[data-testid="stImage"],
        div[data-testid="stDataFrame"] {
            max-width: 100%;
            overflow-x: auto;
        }
        div[data-testid="stImage"] img {
            border-radius: 10px;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
        }

        /* ---------------- Responsive Breakpoints ---------------- */
        @media (max-width: 1200px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 235px !important;
                min-width: 220px !important;
            }
        }
        @media (max-width: 960px) {
            .block-container {
                padding-top: 1.1rem !important;
            }
            /* Stack multi-column layouts cleanly on tablets and phones */
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 calc(50% - 0.5rem) !important;
                min-width: min(260px, 100%) !important;
            }
        }
        @media (max-width: 640px) {
            section[data-testid="stSidebar"][aria-expanded="true"] {
                width: 82vw !important;
                max-width: 290px !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
            .dash-header {
                padding: 1rem;
            }
            .result-card {
                padding: 1.15rem;
            }
            .result-grid,
            .scenario-stats {
                grid-template-columns: 1fr;
            }
            .stButton > button,
            input,
            select {
                min-height: 44px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_trained_models() -> dict[str, Any]:
    """Load pre-trained end-to-end scikit-learn pipelines (no retraining)."""
    with_path = MODELS_DIR / "best_model_with_present_price.joblib"
    without_path = MODELS_DIR / "best_model_without_present_price.joblib"
    if not with_path.exists() or not without_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found in `models/`. Run `python -m src.train_models` first."
        )
    return {
        "with_present_price": joblib.load(with_path),
        "without_present_price": joblib.load(without_path),
    }


@st.cache_data(show_spinner=False)
def load_evaluation_artifacts() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load saved evaluation metrics, metadata, error analysis, and cleaned dataset."""
    metrics = json.loads((MODELS_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((MODELS_DIR / "training_metadata.json").read_text(encoding="utf-8"))
    error_df = pd.read_csv(MODELS_DIR / "error_analysis.csv")
    cleaned_df = clean_dataset(load_dataset(DATASET_PATH), reference_year=REFERENCE_YEAR)
    cleaned_df["Car_Age"] = REFERENCE_YEAR - cleaned_df["Year"]
    return metrics, metadata, error_df, cleaned_df


# ---------------------------------------------------------------------------
# Formatting & Reusable UI Helpers
# ---------------------------------------------------------------------------
def format_inr(lakhs: float) -> str:
    """Format a value in ₹ Lakhs using Indian digit grouping (e.g., ₹12,50,000)."""
    rupees = max(0, int(round(lakhs * 100_000)))
    s = str(rupees)
    if len(s) <= 3:
        return f"₹{s}"
    last_three = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"₹{','.join(groups)},{last_three}"


def format_lakhs(value: float) -> str:
    """Consistent ₹ Lakhs formatting across the entire app."""
    return f"₹{max(0.0, value):.2f} L"


def short_model_name(name: str) -> str:
    """Compact model display name that never clips on tight cards."""
    return name.replace(" Regressor", "").replace(" Regression", "")


def render_page_title(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str, accent: bool = False) -> None:
    val_cls = "kpi-value accent" if accent else "kpi-value"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="{val_cls}">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_takeaway(label: str, text: str) -> None:
    st.markdown(
        f'<div class="takeaway-note"><strong>{label}:</strong> {text}</div>',
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 320, **extra: Any) -> go.Figure:
    layout_kwargs = dict(**PLOTLY_BASE_LAYOUT, height=height, **extra)
    fig.update_layout(**layout_kwargs)
    return fig


def render_sidebar(
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    """Compact, collapsible SaaS sidebar."""
    audit = metadata["dataset_audit"]
    w_best = metrics["scenarios"]["with_present_price"]["best_model_metrics"]
    wo_best = metrics["scenarios"]["without_present_price"]["best_model_metrics"]

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
                <div class="brand-mark">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none"
                         stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M5 17h14M7 17a2 2 0 1 1-4 0M21 17a2 2 0 1 1-4 0"/>
                        <path d="M3 17v-5l2.5-5h13L21 12v5"/>
                        <path d="M5.5 12h13"/>
                    </svg>
                </div>
                <div>
                    <p class="brand-name">AutoValue AI</p>
                    <p class="brand-tag">Car Valuation Analytics</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            label_visibility="collapsed",
        )

        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Active Models</div>
                <div class="sidebar-kv">
                    <strong>With Price:</strong> {short_model_name(w_best['model'])}<br/>
                    Test R² {w_best['test_r2']:.3f} &middot; CV R² {w_best['cv_r2_mean']:.3f}
                </div>
                <div class="sidebar-kv" style="margin-bottom:0;">
                    <strong>No Price:</strong> {short_model_name(wo_best['model'])}<br/>
                    Test R² {wo_best['test_r2']:.3f} &middot; CV R² {wo_best['cv_r2_mean']:.3f}
                </div>
                <div class="sidebar-meta-row">
                    <span>Records</span>
                    <strong>{audit['cleaned_records']} clean</strong>
                </div>
                <div class="sidebar-meta-row">
                    <span>Reference Year</span>
                    <strong>{metadata['reference_year']}</strong>
                </div>
            </div>
            <div class="sidebar-footer">
                CodeAlpha Data Science Internship<br/>
                AutoValue AI &middot; v2.0
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page


# ---------------------------------------------------------------------------
# View 1: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard(
    metrics: dict[str, Any],
    metadata: dict[str, Any],
    cleaned_df: pd.DataFrame,
) -> None:
    audit = metadata["dataset_audit"]
    best_with = metrics["scenarios"]["with_present_price"]["best_model_metrics"]
    best_without = metrics["scenarios"]["without_present_price"]["best_model_metrics"]
    n_models = len(metrics["scenarios"]["with_present_price"]["results"])

    # A. Compact project introduction (shown only on Dashboard)
    st.markdown(
        f"""
        <div class="dash-header">
            <div>
                <h1>AutoValue AI</h1>
                <p>Intelligent resale car price prediction built with leak-free scikit-learn pipelines and dual-scenario valuation.</p>
            </div>
            <div class="badge-group">
                <span class="meta-badge">CodeAlpha Internship</span>
                <span class="meta-badge navy">{n_models} Algorithms</span>
                <span class="meta-badge navy">{audit['cleaned_records']} Records</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Four KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Clean Dataset Records",
            f"{audit['cleaned_records']}",
            f"{audit['original_records']} original &middot; {audit['records_removed']} duplicates removed",
        )
    with c2:
        render_kpi_card(
            "Unique Car Models",
            f"{audit['unique_car_names_normalized']}",
            f"{audit['unique_car_names_raw']} raw names normalized",
        )
    with c3:
        render_kpi_card(
            "Best R² (With Price)",
            f"{best_with['test_r2']:.3f}",
            f"Test R² &middot; CV R² {best_with['cv_r2_mean']:.3f} ({short_model_name(best_with['model'])})",
            accent=True,
        )
    with c4:
        render_kpi_card(
            "Best R² (No Price)",
            f"{best_without['test_r2']:.3f}",
            f"Test R² &middot; CV R² {best_without['cv_r2_mean']:.3f} ({short_model_name(best_without['model'])})",
            accent=True,
        )

    # C. Model highlights
    st.markdown('<div class="section-heading" style="margin-top:1.15rem;">Best-Performing Models by Scenario</div>', unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="scenario-card">
                <div class="sc-tag">With Present_Price &middot; Primary Valuation</div>
                <div class="sc-model">{best_with['model']}</div>
                <div class="scenario-stats">
                    <div><div class="sc-stat-label">Test R² (n=60)</div><div class="sc-stat-val">{best_with['test_r2']:.4f}</div></div>
                    <div><div class="sc-stat-label">5×3 CV R²</div><div class="sc-stat-val">{best_with['cv_r2_mean']:.4f} &plusmn; {best_with['cv_r2_std']:.3f}</div></div>
                    <div><div class="sc-stat-label">Test RMSE</div><div class="sc-stat-val">{format_lakhs(best_with['test_rmse'])}</div></div>
                    <div><div class="sc-stat-label">Test MAE</div><div class="sc-stat-val">{format_lakhs(best_with['test_mae'])}</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="scenario-card secondary">
                <div class="sc-tag">Without Present_Price &middot; Fallback Valuation</div>
                <div class="sc-model">{best_without['model']}</div>
                <div class="scenario-stats">
                    <div><div class="sc-stat-label">Test R² (n=60)</div><div class="sc-stat-val">{best_without['test_r2']:.4f}</div></div>
                    <div><div class="sc-stat-label">5×3 CV R²</div><div class="sc-stat-val">{best_without['cv_r2_mean']:.4f} &plusmn; {best_without['cv_r2_std']:.3f}</div></div>
                    <div><div class="sc-stat-label">Test RMSE</div><div class="sc-stat-val">{format_lakhs(best_without['test_rmse'])}</div></div>
                    <div><div class="sc-stat-label">Test MAE</div><div class="sc-stat-val">{format_lakhs(best_without['test_mae'])}</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="muted-caption">Two scenarios are maintained because current ex-showroom price '
        '(<code>Present_Price</code>) is a strong anchor when available, while the fallback model '
        'estimates resale value solely from vehicle specs when it is unknown.</div>',
        unsafe_allow_html=True,
    )

    # D. Dataset overview
    st.markdown('<div class="section-heading" style="margin-top:1.15rem;">Dataset Overview</div>', unsafe_allow_html=True)
    ch1, ch2, ch3 = st.columns([1.45, 1, 1])

    with ch1:
        with st.container(border=True):
            fig_price = px.histogram(
                cleaned_df,
                x="Selling_Price",
                nbins=24,
                color_discrete_sequence=[TEAL],
                labels={"Selling_Price": "Selling Price (₹ Lakhs)"},
                title="Selling Price Distribution",
            )
            median_val = float(cleaned_df["Selling_Price"].median())
            fig_price.add_vline(
                x=median_val,
                line_dash="dash",
                line_color=NAVY,
                annotation_text=f"Median {format_lakhs(median_val)}",
                annotation_position="top right",
            )
            apply_plotly_theme(
                fig_price,
                height=265,
                margin=dict(l=12, r=12, t=38, b=12),
                yaxis_title="Vehicles",
                title_font_size=13,
            )
            st.plotly_chart(fig_price, width="stretch", config={"displayModeBar": False})

    with ch2:
        with st.container(border=True):
            fuel_df = cleaned_df["Fuel_Type"].value_counts().reset_index()
            fuel_df.columns = ["Fuel Type", "Count"]
            fig_fuel = px.bar(
                fuel_df,
                x="Fuel Type",
                y="Count",
                text="Count",
                color_discrete_sequence=[BLUE],
                title="Fuel Type Distribution",
            )
            fig_fuel.update_traces(textposition="outside", cliponaxis=False)
            apply_plotly_theme(
                fig_fuel,
                height=265,
                margin=dict(l=12, r=12, t=38, b=12),
                xaxis_title="",
                yaxis_title="Vehicles",
                yaxis_range=[0, float(fuel_df["Count"].max()) * 1.18],
                title_font_size=13,
            )
            st.plotly_chart(fig_fuel, width="stretch", config={"displayModeBar": False})

    with ch3:
        with st.container(border=True):
            trans_df = cleaned_df["Transmission"].value_counts().reset_index()
            trans_df.columns = ["Transmission", "Count"]
            fig_trans = px.pie(
                trans_df,
                names="Transmission",
                values="Count",
                hole=0.58,
                color_discrete_sequence=[TEAL, NAVY],
                title="Transmission Split",
            )
            fig_trans.update_traces(textinfo="label+percent", textposition="outside")
            apply_plotly_theme(
                fig_trans,
                height=265,
                margin=dict(l=12, r=12, t=38, b=12),
                showlegend=False,
                title_font_size=13,
            )
            st.plotly_chart(fig_trans, width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        st.markdown('<div class="section-heading" style="margin-top:0;">Numerical Feature Summary</div>', unsafe_allow_html=True)
        num_cols = ["Selling_Price", "Present_Price", "Driven_kms", "Car_Age", "Owner"]
        stats_df = cleaned_df[num_cols].describe().T[["min", "50%", "mean", "std", "max"]].round(2)
        stats_df.index = [
            "Selling Price (₹L)",
            "Present Price (₹L)",
            "Driven (km)",
            f"Car Age (yrs, ref. {metadata['reference_year']})",
            "Previous Owners",
        ]
        stats_df.columns = ["Min", "Median", "Mean", "Std Dev", "Max"]
        stats_df = stats_df.reset_index().rename(columns={"index": "Feature"})
        st.dataframe(
            stats_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Min": st.column_config.NumberColumn(format="%.2f"),
                "Median": st.column_config.NumberColumn(format="%.2f"),
                "Mean": st.column_config.NumberColumn(format="%.2f"),
                "Std Dev": st.column_config.NumberColumn(format="%.2f"),
                "Max": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    # E. Compact expandable methodology & data audit
    with st.expander("Model Selection Methodology & Data Audit"):
        st.markdown(
            f"**Selection Criterion:** `{metrics['selection_criterion']}`. Models are never "
            "chosen using training accuracy alone. Each algorithm is wrapped in a leak-free "
            "scikit-learn `Pipeline` with fold-local imputation and encoding, tuned via "
            f"{metrics['cv_splits']}-fold cross-validation, and benchmarked across "
            f"**Repeated {metrics['cv_splits']}×{metrics['cv_repeats']} K-Fold CV** (`15` folds) "
            f"plus a holdout test split (`n={metrics['scenarios']['with_present_price']['test_size']}`, "
            f"`random_state={metrics['random_state']}`)."
        )
        st.markdown(
            "**High-Cardinality Handling:** `Car_Name` (`98` raw → `97` normalized) uses "
            f"`{metrics['car_name_strategy']}` (`min_frequency={metrics.get('min_frequency', 3)}`) "
            "combined with extracted `Model_Family` so rare luxury vehicles and rare two-wheelers "
            "retain meaningful group signal."
        )
        checks = audit["invalid_checks"]
        a1, a2 = st.columns(2)
        with a1:
            audit_rows = pd.DataFrame(
                [
                    ("Duplicate Rows Removed", checks["duplicate_rows_raw"]),
                    ("Missing Values (Raw)", checks["total_missing_raw"]),
                    ("Invalid Prices / Negative Values", checks["non_positive_selling_price"] + checks["non_positive_present_price"] + checks["negative_driven_kms"] + checks["negative_owner"]),
                    ("Out-of-Range Years", checks["out_of_range_year"]),
                    ("Selling > Present Price", checks["selling_exceeds_present"]),
                ],
                columns=["Check", "Count"],
            )
            st.dataframe(audit_rows, width="stretch", hide_index=True)
        with a2:
            iqr_rows = pd.DataFrame(
                [
                    {
                        "Feature": k,
                        "IQR Outliers": v["count"],
                        "Upper Bound": v["upper_bound"],
                        "Max": v["max"],
                    }
                    for k, v in audit["outliers_iqr_1_5"].items()
                ]
            )
            st.dataframe(iqr_rows, width="stretch", hide_index=True)
        st.caption(
            "Valid extremes (e.g., Land Cruiser at ₹92.6L present / ₹35.0L selling; Activa 3g at 500,000 km) "
            "are retained after auditing to reflect real market observations."
        )


# ---------------------------------------------------------------------------
# View 2: Car Price Prediction
# ---------------------------------------------------------------------------
def render_prediction_page(
    models: dict[str, Any],
    metrics: dict[str, Any],
    metadata: dict[str, Any],
    cleaned_df: pd.DataFrame,
) -> None:
    render_page_title(
        "Car Price Prediction",
        "Estimate fair resale value using validated vehicle attributes and pre-trained dual-scenario pipelines.",
    )

    ui_meta = metadata["ui"]
    car_defaults = ui_meta["car_defaults"]

    top_c1, top_c2 = st.columns([1.2, 1])
    with top_c1:
        use_present_price = st.toggle(
            "Include Present Price",
            value=True,
            help="Toggle off to use the fallback model trained without ex-showroom price.",
        )
    with top_c2:
        use_custom_model = st.checkbox(
            "Enter a custom / unseen car model",
            value=False,
        )

    col_form, col_result = st.columns([1.1, 1], gap="large")

    with col_form:
        with st.container(border=True):
            # Section 1: Vehicle Information
            st.markdown('<div class="form-section-label">Vehicle Information</div>', unsafe_allow_html=True)
            if use_custom_model:
                raw_custom = st.text_input(
                    "Car Model Name",
                    value="honda city",
                    placeholder="e.g., maruti baleno, royal enfield classic 350",
                    max_chars=80,
                )
                car_name = raw_custom.strip()
                defaults = {
                    "present_price": 7.50,
                    "year": 2016,
                    "driven_kms": 30000,
                    "fuel_type": "Petrol",
                    "selling_type": "Dealer",
                    "transmission": "Manual",
                    "owner": 0,
                    "model_family": extract_model_family(car_name or "unknown"),
                    "count": 0,
                }
            else:
                default_idx = ui_meta["car_models"].index("ciaz") if "ciaz" in ui_meta["car_models"] else 0
                car_name = st.selectbox("Car Model", options=ui_meta["car_models"], index=default_idx)
                defaults = car_defaults[car_name]

            vi1, vi2 = st.columns(2)
            with vi1:
                year = st.number_input(
                    "Manufacturing Year",
                    min_value=int(ui_meta["year_min"]),
                    max_value=int(REFERENCE_YEAR),
                    value=min(int(defaults["year"]), int(REFERENCE_YEAR)),
                    step=1,
                )
                car_age = int(REFERENCE_YEAR) - int(year)
                st.caption(f"Car Age: **{car_age} years** (ref. {REFERENCE_YEAR})")
            with vi2:
                driven_kms = st.number_input(
                    "Kilometres Driven",
                    min_value=0,
                    max_value=1_000_000,
                    value=int(defaults["driven_kms"]),
                    step=1000,
                )

            # Section 2: Vehicle Configuration
            st.markdown('<div class="form-section-label">Vehicle Configuration</div>', unsafe_allow_html=True)
            vc1, vc2 = st.columns(2)
            with vc1:
                fuel_idx = ui_meta["fuel_types"].index(defaults["fuel_type"])
                fuel_type = st.selectbox("Fuel Type", options=ui_meta["fuel_types"], index=fuel_idx)
                trans_idx = ui_meta["transmissions"].index(defaults["transmission"])
                transmission = st.selectbox("Transmission", options=ui_meta["transmissions"], index=trans_idx)
            with vc2:
                sell_idx = ui_meta["selling_types"].index(defaults["selling_type"])
                selling_type = st.selectbox("Selling Type", options=ui_meta["selling_types"], index=sell_idx)
                owner = st.selectbox(
                    "Previous Owners",
                    options=[0, 1, 2, 3],
                    index=min(int(defaults["owner"]), 3),
                    format_func=lambda x: "0 (First Owner)" if x == 0 else f"{x} Owner{'s' if x > 1 else ''}",
                )

            # Section 3: Price Information (only when Include Present Price is ON)
            present_price: float | None = None
            if use_present_price:
                st.markdown('<div class="form-section-label">Price Information</div>', unsafe_allow_html=True)
                present_price = st.number_input(
                    "Present Ex-Showroom Price (₹ Lakhs)",
                    min_value=0.10,
                    max_value=150.00,
                    value=float(defaults["present_price"]),
                    step=0.25,
                    format="%.2f",
                    help="Current new-vehicle ex-showroom price in ₹ Lakhs.",
                )

            # Input validation
            validation_errors: list[str] = []
            if not car_name:
                validation_errors.append("Car model name cannot be empty.")
            if year < 1990 or year > REFERENCE_YEAR:
                validation_errors.append(f"Manufacturing year must be between 1990 and {REFERENCE_YEAR}.")
            if driven_kms < 0 or driven_kms > 1_000_000:
                validation_errors.append("Kilometres driven must be between 0 and 1,000,000.")
            if use_present_price and (present_price is None or present_price <= 0):
                validation_errors.append("Present ex-showroom price must be greater than ₹0.00 L.")

            for err in validation_errors:
                st.error(err)

            st.markdown("")
            predict_clicked = st.button(
                "Predict Resale Price",
                type="primary",
                width="stretch",
                disabled=bool(validation_errors),
            )

    current_sig = (
        car_name.lower(),
        int(year),
        int(driven_kms),
        fuel_type,
        selling_type,
        transmission,
        int(owner),
        bool(use_present_price),
        round(float(present_price), 2) if present_price is not None else None,
    )

    if not validation_errors and (predict_clicked or "last_prediction" not in st.session_state):
        base_row = {
            "Car_Name": car_name,
            "Year": int(year),
            "Driven_kms": float(driven_kms),
            "Fuel_Type": fuel_type,
            "Selling_type": selling_type,
            "Transmission": transmission,
            "Owner": int(owner),
        }
        if use_present_price and present_price is not None:
            input_with = pd.DataFrame([{**base_row, "Present_Price": float(present_price)}])
            raw_with = float(models["with_present_price"].predict(input_with)[0])
            input_without = pd.DataFrame([base_row])
            raw_without = float(models["without_present_price"].predict(input_without)[0])
            active_key, active_raw, alt_raw = "with_present_price", raw_with, raw_without
        else:
            input_without = pd.DataFrame([base_row])
            raw_without = float(models["without_present_price"].predict(input_without)[0])
            active_key, active_raw, alt_raw = "without_present_price", raw_without, None

        st.session_state["last_prediction"] = {
            "sig": current_sig,
            "car_name": car_name,
            "year": int(year),
            "car_age": int(REFERENCE_YEAR) - int(year),
            "present_price": float(present_price) if present_price is not None else None,
            "active_key": active_key,
            "active_raw": active_raw,
            "alt_raw": alt_raw,
            "scenario_label": "With Present_Price" if use_present_price else "Without Present_Price",
        }

    with col_result:
        if "last_prediction" in st.session_state:
            pred = st.session_state["last_prediction"]
            is_stale = pred["sig"] != current_sig
            active_metrics = metrics["scenarios"][pred["active_key"]]["best_model_metrics"]

            display_price = max(0.0, float(pred["active_raw"]))
            mae = float(active_metrics["test_mae"])
            low_est = max(0.0, display_price - mae)
            high_est = display_price + mae

            if is_stale:
                st.warning("Inputs changed. Click **Predict Resale Price** to refresh this estimate.")

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="rc-eyebrow">Estimated Resale Value &middot; {pred['scenario_label']}</div>
                    <div class="rc-price">{format_lakhs(display_price)}</div>
                    <div class="rc-inr">{format_inr(display_price)} &nbsp;&middot;&nbsp; {pred['car_name']} ({pred['year']})</div>
                    <div class="rc-range">
                        Indicative error range (&plusmn;Test MAE): <strong>{format_lakhs(low_est)} – {format_lakhs(high_est)}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if pred["active_raw"] < 0:
                st.warning("The raw model output was below zero for this extreme input and has been clamped to ₹0.00 L.")

            # Clean 2x2 metric grid so text never truncates with ellipsis
            retention_html = "N/A"
            retention_sub = "Present price disabled"
            if pred["present_price"] and pred["present_price"] > 0:
                ret_pct = (display_price / pred["present_price"]) * 100.0
                retention_html = f"{ret_pct:.1f}%"
                retention_sub = f"{max(0.0, 100.0 - ret_pct):.1f}% est. depreciation"

            st.markdown(
                f"""
                <div class="result-grid">
                    <div class="result-stat-box">
                        <div class="rs-label">Model Used</div>
                        <div class="rs-val">{short_model_name(active_metrics['model'])}</div>
                        <div class="rs-sub">{pred['scenario_label']}</div>
                    </div>
                    <div class="result-stat-box">
                        <div class="rs-label">Value Retention</div>
                        <div class="rs-val">{retention_html}</div>
                        <div class="rs-sub">{retention_sub}</div>
                    </div>
                    <div class="result-stat-box">
                        <div class="rs-label">Test R² (n=60)</div>
                        <div class="rs-val">{active_metrics['test_r2']:.4f}</div>
                        <div class="rs-sub">Holdout evaluation</div>
                    </div>
                    <div class="result-stat-box">
                        <div class="rs-label">Cross-Validation R²</div>
                        <div class="rs-val">{active_metrics['cv_r2_mean']:.4f}</div>
                        <div class="rs-sub">Repeated 5×3 CV (&plusmn;{active_metrics['cv_r2_std']:.3f})</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="muted-caption">The range above uses the active model’s holdout '
                '<strong>Test MAE</strong> as an indicative error band only — it is <strong>not</strong> '
                'a statistically guaranteed prediction interval.</div>',
                unsafe_allow_html=True,
            )

            if pred["alt_raw"] is not None:
                alt_val = max(0.0, float(pred["alt_raw"]))
                alt_m = metrics["scenarios"]["without_present_price"]["best_model_metrics"]
                st.markdown(
                    f'<div class="takeaway-note"><strong>Fallback Comparison (No Present_Price):</strong> '
                    f'{short_model_name(alt_m["model"])} estimates <strong>{format_lakhs(alt_val)}</strong> '
                    f'({format_inr(alt_val)}).</div>',
                    unsafe_allow_html=True,
                )

            with st.container(border=True):
                max_axis = max(float(cleaned_df["Selling_Price"].max()), display_price * 1.15, 10.0)
                dataset_median = float(cleaned_df["Selling_Price"].median())
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=display_price,
                        number={"prefix": "₹", "suffix": " L", "font": {"size": 24, "color": NAVY}},
                        title={"text": "Price Position vs Dataset (₹ Lakhs)", "font": {"size": 12.5, "color": SLATE}},
                        gauge={
                            "axis": {"range": [0, max_axis], "tickcolor": SLATE},
                            "bar": {"color": TEAL},
                            "bgcolor": "#F8FAFC",
                            "borderwidth": 1,
                            "bordercolor": BORDER,
                            "steps": [
                                {"range": [0, 2], "color": "#ECFDF5"},
                                {"range": [2, 6], "color": "#EFF6FF"},
                                {"range": [6, 12], "color": "#FEF3C7"},
                                {"range": [12, max_axis], "color": "#FEE2E2"},
                            ],
                            "threshold": {
                                "line": {"color": NAVY, "width": 2.5},
                                "thickness": 0.78,
                                "value": dataset_median,
                            },
                        },
                    )
                )
                apply_plotly_theme(fig_gauge, height=225, margin=dict(l=20, r=20, t=40, b=8))
                st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})
                st.caption(f"Black marker indicates the dataset median selling price ({format_lakhs(dataset_median)}).")


# ---------------------------------------------------------------------------
# View 3: Model Comparison
# ---------------------------------------------------------------------------
def render_model_comparison(metrics: dict[str, Any]) -> None:
    render_page_title(
        "Model Comparison",
        "Benchmark of six regression algorithms evaluated with Repeated 5×3 Cross-Validation and a holdout test split.",
    )

    scenario_choice = st.radio(
        "Evaluation Scenario",
        options=["Side-by-Side Comparison", "With Present_Price", "Without Present_Price"],
        horizontal=True,
    )

    w_df = pd.DataFrame(metrics["scenarios"]["with_present_price"]["results"])
    wo_df = pd.DataFrame(metrics["scenarios"]["without_present_price"]["results"])

    if scenario_choice == "Side-by-Side Comparison":
        comp = w_df[["model", "test_r2", "cv_r2_mean", "test_rmse", "test_mae", "overfit_gap"]].merge(
            wo_df[["model", "test_r2", "cv_r2_mean", "test_rmse", "test_mae", "overfit_gap"]],
            on="model",
            suffixes=("_with", "_without"),
        )
        comp["label"] = comp["model"].map(short_model_name)
        comp = comp.sort_values("cv_r2_mean_with", ascending=False)

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            with st.container(border=True):
                m_df = comp.melt(
                    id_vars="label",
                    value_vars=["test_r2_with", "test_r2_without"],
                    var_name="Scenario",
                    value_name="Test R²",
                )
                m_df["Scenario"] = m_df["Scenario"].map(
                    {"test_r2_with": "With Present_Price", "test_r2_without": "Without Present_Price"}
                )
                fig_test = px.bar(
                    m_df, x="label", y="Test R²", color="Scenario", barmode="group",
                    color_discrete_sequence=[TEAL, BLUE],
                    title="Holdout Test R² (Higher is Better)",
                )
                apply_plotly_theme(fig_test, height=310, margin=dict(l=12, r=12, t=42, b=16), xaxis_title="", yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.12, x=0))
                st.plotly_chart(fig_test, width="stretch", config={"displayModeBar": False})

        with r1c2:
            with st.container(border=True):
                m_cv = comp.melt(
                    id_vars="label",
                    value_vars=["cv_r2_mean_with", "cv_r2_mean_without"],
                    var_name="Scenario",
                    value_name="CV R²",
                )
                m_cv["Scenario"] = m_cv["Scenario"].map(
                    {"cv_r2_mean_with": "With Present_Price", "cv_r2_mean_without": "Without Present_Price"}
                )
                fig_cv = px.bar(
                    m_cv, x="label", y="CV R²", color="Scenario", barmode="group",
                    color_discrete_sequence=[TEAL, BLUE],
                    title="Repeated 5×3 CV R² Mean (Higher is Better)",
                )
                apply_plotly_theme(fig_cv, height=310, margin=dict(l=12, r=12, t=42, b=16), xaxis_title="", yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.12, x=0))
                st.plotly_chart(fig_cv, width="stretch", config={"displayModeBar": False})

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            with st.container(border=True):
                m_rmse = comp.melt(
                    id_vars="label",
                    value_vars=["test_rmse_with", "test_rmse_without"],
                    var_name="Scenario",
                    value_name="Test RMSE (₹L)",
                )
                m_rmse["Scenario"] = m_rmse["Scenario"].map(
                    {"test_rmse_with": "With Present_Price", "test_rmse_without": "Without Present_Price"}
                )
                fig_rmse = px.bar(
                    m_rmse, x="label", y="Test RMSE (₹L)", color="Scenario", barmode="group",
                    color_discrete_sequence=[NAVY, AMBER],
                    title="Test RMSE in ₹ Lakhs (Lower is Better)",
                )
                apply_plotly_theme(fig_rmse, height=300, margin=dict(l=12, r=12, t=42, b=16), xaxis_title="", legend=dict(orientation="h", y=1.12, x=0))
                st.plotly_chart(fig_rmse, width="stretch", config={"displayModeBar": False})

        with r2c2:
            with st.container(border=True):
                m_mae = comp.melt(
                    id_vars="label",
                    value_vars=["test_mae_with", "test_mae_without"],
                    var_name="Scenario",
                    value_name="Test MAE (₹L)",
                )
                m_mae["Scenario"] = m_mae["Scenario"].map(
                    {"test_mae_with": "With Present_Price", "test_mae_without": "Without Present_Price"}
                )
                fig_mae = px.bar(
                    m_mae, x="label", y="Test MAE (₹L)", color="Scenario", barmode="group",
                    color_discrete_sequence=[TEAL, SLATE],
                    title="Test MAE in ₹ Lakhs (Lower is Better)",
                )
                apply_plotly_theme(fig_mae, height=300, margin=dict(l=12, r=12, t=42, b=16), xaxis_title="", legend=dict(orientation="h", y=1.12, x=0))
                st.plotly_chart(fig_mae, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown('<div class="section-heading" style="margin-top:0;">Summary Comparison Table</div>', unsafe_allow_html=True)
            table_df = comp[[
                "label", "test_r2_with", "cv_r2_mean_with", "test_rmse_with",
                "test_r2_without", "cv_r2_mean_without", "test_rmse_without",
            ]].rename(columns={
                "label": "Model",
                "test_r2_with": "Test R² (With)",
                "cv_r2_mean_with": "CV R² (With)",
                "test_rmse_with": "RMSE (With)",
                "test_r2_without": "Test R² (No Price)",
                "cv_r2_mean_without": "CV R² (No Price)",
                "test_rmse_without": "RMSE (No Price)",
            })
            st.dataframe(
                table_df,
                width="stretch",
                hide_index=True,
                column_config={col: st.column_config.NumberColumn(format="%.4f") for col in table_df.columns[1:]},
            )
    else:
        key = "with_present_price" if scenario_choice == "With Present_Price" else "without_present_price"
        df = w_df.copy() if key == "with_present_price" else wo_df.copy()
        df["label"] = df["model"].map(short_model_name)

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                fig_r2 = go.Figure()
                fig_r2.add_trace(
                    go.Bar(
                        name="Repeated 5×3 CV R²",
                        x=df["label"],
                        y=df["cv_r2_mean"],
                        error_y=dict(type="data", array=df["cv_r2_std"], visible=True, thickness=1.4),
                        marker_color=TEAL,
                    )
                )
                fig_r2.add_trace(
                    go.Bar(
                        name="Holdout Test R²",
                        x=df["label"],
                        y=df["test_r2"],
                        marker_color=BLUE,
                    )
                )
                apply_plotly_theme(
                    fig_r2,
                    height=330,
                    barmode="group",
                    yaxis_title="R² Score",
                    yaxis_range=[0, 1.08],
                    title=f"{scenario_choice} — Test vs CV R²",
                    legend=dict(orientation="h", y=1.12, x=0),
                    margin=dict(l=12, r=12, t=46, b=16),
                )
                st.plotly_chart(fig_r2, width="stretch", config={"displayModeBar": False})

        with c2:
            with st.container(border=True):
                fig_err = go.Figure()
                fig_err.add_trace(go.Bar(name="RMSE (₹L)", x=df["label"], y=df["test_rmse"], marker_color=NAVY))
                fig_err.add_trace(go.Bar(name="MAE (₹L)", x=df["label"], y=df["test_mae"], marker_color=AMBER))
                apply_plotly_theme(
                    fig_err,
                    height=330,
                    barmode="group",
                    yaxis_title="Error (₹ Lakhs)",
                    title=f"{scenario_choice} — RMSE & MAE (Lower is Better)",
                    legend=dict(orientation="h", y=1.12, x=0),
                    margin=dict(l=12, r=12, t=46, b=16),
                )
                st.plotly_chart(fig_err, width="stretch", config={"displayModeBar": False})

        # Overfitting gap analysis
        with st.container(border=True):
            gap_df = df.sort_values("overfit_gap", ascending=True)
            bar_colors = [TEAL if g <= 0.15 else (AMBER if g <= 0.30 else CRIMSON) for g in gap_df["overfit_gap"]]
            fig_gap = go.Figure(
                go.Bar(
                    x=gap_df["overfit_gap"],
                    y=gap_df["label"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{g:+.3f}" for g in gap_df["overfit_gap"]],
                    textposition="outside",
                )
            )
            apply_plotly_theme(
                fig_gap,
                height=265,
                title=f"{scenario_choice} — Overfitting Gap (Train R² − Test R²)",
                xaxis_title="R² Gap (closer to 0 indicates better generalization)",
                margin=dict(l=12, r=36, t=42, b=12),
                xaxis_range=[0, max(0.25, float(gap_df["overfit_gap"].max()) * 1.18)],
            )
            st.plotly_chart(fig_gap, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown('<div class="section-heading" style="margin-top:0;">Detailed Metrics Table</div>', unsafe_allow_html=True)
            tbl = df[[
                "label", "train_r2", "cv_r2_mean", "cv_r2_std", "test_r2",
                "test_mae", "test_rmse", "overfit_gap", "selection_score",
            ]].rename(columns={
                "label": "Model",
                "train_r2": "Train R²",
                "cv_r2_mean": "CV R²",
                "cv_r2_std": "CV Std",
                "test_r2": "Test R²",
                "test_mae": "MAE (₹L)",
                "test_rmse": "RMSE (₹L)",
                "overfit_gap": "Gap",
                "selection_score": "Score",
            })
            st.dataframe(
                tbl,
                width="stretch",
                hide_index=True,
                column_config={col: st.column_config.NumberColumn(format="%.4f") for col in tbl.columns[1:]},
            )

        with st.expander("View Tuned Hyperparameters"):
            params_rows = pd.DataFrame(
                [
                    {
                        "Model": r["model"],
                        "Scaler": r["scaler"],
                        "Best Parameters": ", ".join(f"{k}={v}" for k, v in r["best_params"].items()) or "default",
                    }
                    for r in df.to_dict(orient="records")
                ]
            )
            st.dataframe(params_rows, width="stretch", hide_index=True)

    render_takeaway(
        "Reading the Comparison",
        "Always distinguish <strong>Test R²</strong> (single holdout split, n=60) from "
        "<strong>CV R²</strong> (mean across 15 Repeated 5×3 folds). Because a single ₹33.0L "
        "<code>fortuner 2017</code> landed in the holdout test split, Gradient Boosting and Random Forest "
        "show higher CV R² while Extra Trees generalizes most smoothly on that extreme record.",
    )

    with st.expander("Car_Name High-Cardinality Encoding Ablation (5-Fold CV)"):
        ablation = pd.DataFrame(metrics.get("encoding_ablation", []))
        if not ablation.empty:
            ablation["Strategy"] = ablation["car_name_strategy"] + np.where(
                ablation["add_model_family"], " + Model_Family", " (no family)"
            )
            abl_view = ablation[["scenario", "Strategy", "cv_r2_mean", "cv_r2_std", "cv_rmse_mean"]].rename(
                columns={
                    "scenario": "Scenario",
                    "cv_r2_mean": "CV R² Mean",
                    "cv_r2_std": "CV R² Std",
                    "cv_rmse_mean": "CV RMSE Mean",
                }
            )
            st.dataframe(
                abl_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "CV R² Mean": st.column_config.NumberColumn(format="%.4f"),
                    "CV R² Std": st.column_config.NumberColumn(format="%.4f"),
                    "CV RMSE Mean": st.column_config.NumberColumn(format="%.4f"),
                },
            )


# ---------------------------------------------------------------------------
# View 4: Explainability & EDA
# ---------------------------------------------------------------------------
def render_explainability_page(error_df: pd.DataFrame) -> None:
    render_page_title(
        "Explainability & EDA",
        "Visual diagnostics explaining what drives predicted car prices and where models make larger errors.",
    )

    tabs = st.tabs(
        [
            "Feature Importance",
            "Actual vs Predicted",
            "Residual Analysis",
            "Error Analysis",
            "Model & Scenario Charts",
            "Dataset Overview",
        ]
    )

    with tabs[0]:
        img_path = IMAGES_DIR / "feature_importance.png"
        if img_path.exists():
            st.image(str(img_path), width="stretch")
        render_takeaway(
            "How to Read This",
            "<strong>Permutation Importance</strong> shows how much Test R² drops when one feature is randomly shuffled — "
            "higher bars mean greater reliance. When <code>Present_Price</code> is included, it dominates predictions; "
            "without it, <code>Car_Name</code>, <code>Fuel_Type</code>, and <code>Selling_type</code> carry the most signal.",
        )

    with tabs[1]:
        img_path = IMAGES_DIR / "actual_vs_predicted.png"
        if img_path.exists():
            st.image(str(img_path), width="stretch")
        render_takeaway(
            "How to Read This",
            "Each dot compares a car’s true resale price (x-axis) with the model’s prediction (y-axis). "
            "Points closer to the dashed diagonal line represent more accurate predictions; the shaded band highlights "
            "errors within &plusmn;₹2.0 Lakhs. The labelled <code>fortuner (2017)</code> is the highest-priced vehicle in the test split.",
        )

    with tabs[2]:
        img_path = IMAGES_DIR / "residual_distribution.png"
        if img_path.exists():
            st.image(str(img_path), width="stretch")
        render_takeaway(
            "How to Read This",
            "Residuals equal <code>Actual − Predicted</code>. A well-calibrated model produces residuals centered tightly "
            "around zero with no strong curved pattern across predicted values. Wide tails indicate rare, high-value outliers.",
        )

    with tabs[3]:
        img_path = IMAGES_DIR / "prediction_error_analysis.png"
        if img_path.exists():
            st.image(str(img_path), width="stretch")
        render_takeaway(
            "How to Read This",
            "Absolute errors tend to be lowest for Budget (≤₹2L) and Economy (₹2–6L) vehicles and largest in the Premium (>₹12L) "
            "segment, where fewer training examples exist.",
        )

        with st.container(border=True):
            fc1, fc2 = st.columns([1.2, 1])
            with fc1:
                scen_filter = st.selectbox(
                    "Filter Error Table by Scenario",
                    options=sorted(error_df["scenario_label"].unique().tolist()),
                )
            with fc2:
                show_all_cols = st.checkbox("Show all columns", value=False)

            sub = error_df[error_df["scenario_label"] == scen_filter].sort_values("Abs_Error", ascending=False)
            cols = (
                [
                    "Car_Name", "Year", "Car_Age", "Present_Price", "Driven_kms",
                    "Fuel_Type", "Actual_Price", "Predicted_Price", "Residual",
                    "Abs_Error", "Pct_Error", "Price_Segment",
                ]
                if show_all_cols
                else [
                    "Car_Name", "Year", "Actual_Price", "Predicted_Price",
                    "Abs_Error", "Pct_Error", "Price_Segment",
                ]
            )
            st.dataframe(
                sub[cols].head(15),
                width="stretch",
                hide_index=True,
                column_config={
                    "Actual_Price": st.column_config.NumberColumn("Actual (₹L)", format="%.2f"),
                    "Predicted_Price": st.column_config.NumberColumn("Predicted (₹L)", format="%.2f"),
                    "Abs_Error": st.column_config.NumberColumn("Abs Error (₹L)", format="%.2f"),
                    "Pct_Error": st.column_config.NumberColumn("Error %", format="%.1f%%"),
                    "Present_Price": st.column_config.NumberColumn("Present (₹L)", format="%.2f"),
                    "Residual": st.column_config.NumberColumn("Residual (₹L)", format="%.2f"),
                },
            )

    with tabs[4]:
        for fname, label, note in [
            (
                "model_comparison.png",
                "Model Comparison Chart",
                "Compares all 6 regressors on Repeated 5×3 CV R² (±1 std), Holdout Test R², RMSE, and MAE across both scenarios.",
            ),
            (
                "scenario_comparison.png",
                "Scenario & Encoding Ablation",
                "Shows how removing Present_Price affects each algorithm and why pairing Model_Family with Car_Name encoding prevents large drops on rare vehicles.",
            ),
        ]:
            img_path = IMAGES_DIR / fname
            if img_path.exists():
                st.image(str(img_path), width="stretch")
                render_takeaway(label, note)

    with tabs[5]:
        img_path = IMAGES_DIR / "eda_overview.png"
        if img_path.exists():
            st.image(str(img_path), width="stretch")
        render_takeaway(
            "Dataset Patterns",
            "Selling price rises strongly with Present Price, decreases with Car Age, and trends higher for "
            "Diesel, Automatic, and Dealer-listed vehicles compared to Petrol, Manual, and Individual listings.",
        )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        models = load_trained_models()
        metrics, metadata, error_df, cleaned_df = load_evaluation_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    page = render_sidebar(metrics, metadata)

    if page == "Dashboard":
        render_dashboard(metrics, metadata, cleaned_df)
    elif page == "Car Price Prediction":
        render_prediction_page(models, metrics, metadata, cleaned_df)
    elif page == "Model Comparison":
        render_model_comparison(metrics)
    elif page == "Explainability & EDA":
        render_explainability_page(error_df)


if __name__ == "__main__":
    main()
