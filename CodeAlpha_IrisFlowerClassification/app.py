"""Polished Streamlit SaaS dashboard for CodeAlpha Task 1: Iris Flower Classification."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data_preprocessing import (
    DEFAULT_DATASET_PATH,
    DEFAULT_IMAGES_DIR,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    ID_COLUMN,
    SPECIES_NAMES,
    TARGET_COLUMN,
    get_data_summary,
    load_dataset,
    split_train_test,
)
from src.evaluate_model import (
    build_evaluation_report_text,
    compute_multiclass_roc_curves,
    evaluate_models,
)
from src.predict import SAMPLE_FLOWERS, load_model, predict_species
from src.train_model import (
    build_models,
    compare_models,
    compute_roc_auc_ovr,
    get_model_info,
    select_best_model_name,
    train_and_save_best_model,
)

# ---------------------------------------------------------------------------
# Page configuration & visual design tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Iris Flower Classification | CodeAlpha",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

SPECIES_COLORS: dict[str, str] = {
    "Iris-setosa": "#6366F1",
    "Iris-versicolor": "#0EA5E9",
    "Iris-virginica": "#9333EA",
}

SPECIES_IMAGE_FILES: dict[str, Path] = {
    "Iris-setosa": DEFAULT_IMAGES_DIR / "iris_setosa.png",
    "Iris-versicolor": DEFAULT_IMAGES_DIR / "iris_versicolor.png",
    "Iris-virginica": DEFAULT_IMAGES_DIR / "iris_virginica.png",
}

COLUMN_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "Id": ("Identifier", "Unique row ID (1–150). Retained for lookup only; excluded from ML features."),
    "SepalLengthCm": ("ML Feature", "Outer leaf-like sepal length measured in centimeters."),
    "SepalWidthCm": ("ML Feature", "Outer leaf-like sepal width measured in centimeters."),
    "PetalLengthCm": ("ML Feature", "Inner colored petal length measured in centimeters."),
    "PetalWidthCm": ("ML Feature", "Inner colored petal width measured in centimeters."),
    "Species": ("Target Label", "Iris flower species class (Iris-setosa, Iris-versicolor, Iris-virginica)."),
}

NAV_ITEMS: list[tuple[str, str]] = [
    ("Home", "⌂  Home"),
    ("Dataset Explorer", "▤  Dataset Explorer"),
    ("Exploratory Data Analysis", "◈  Exploratory Data Analysis"),
    ("Model Training", "⚙  Model Training"),
    ("Model Evaluation", "◫  Model Evaluation"),
    ("Predict Iris", "✦  Predict Iris"),
    ("About Project", "ⓘ  About Project"),
]
NAV_LABELS: dict[str, str] = dict(NAV_ITEMS)
NAV_PAGES: list[str] = [key for key, _ in NAV_ITEMS]

IRIS_LOGO_SVG = (
    '<svg width="38" height="38" viewBox="0 0 40 40" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true" style="flex-shrink:0;">'
    '<rect width="40" height="40" rx="10" fill="rgba(255,255,255,0.16)" '
    'stroke="rgba(255,255,255,0.28)" stroke-width="1"/>'
    '<path d="M20 7C23.5 11.5 23.5 17 20 21C16.5 17 16.5 11.5 20 7Z" fill="#C4B5FD"/>'
    '<path d="M11 13.5C15.5 14 19 17.5 19.5 21.5C15 21.5 11.5 18 11 13.5Z" fill="#93C5FD"/>'
    '<path d="M29 13.5C24.5 14 21 17.5 20.5 21.5C25 21.5 28.5 18 29 13.5Z" fill="#DDD6FE"/>'
    '<path d="M13 26C16.5 22.5 20 21.5 20 21.5C20 21.5 17.5 27.5 13 26Z" fill="#A5B4FC"/>'
    '<path d="M27 26C23.5 22.5 20 21.5 20 21.5C20 21.5 22.5 27.5 27 26Z" fill="#C4B5FD"/>'
    '<circle cx="20" cy="21" r="2.4" fill="#FDE68A"/>'
    '<path d="M20 23.4V32" stroke="#6EE7B7" stroke-width="2.2" stroke-linecap="round"/>'
    '</svg>'
)

CUSTOM_CSS = """
<style>
    /* Fix top header clearance so page headings are never clipped */
    .block-container,
    div[data-testid="stAppViewBlockContainer"] {
        padding-top: 3.9rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1320px;
    }

    /* Keep Streamlit top chrome minimal and crisp without hiding controls */
    header[data-testid="stHeader"] {
        background: rgba(248, 247, 252, 0.92);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #EAE8F7;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E1B4B 0%, #272262 60%, #312E81 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
        padding-bottom: 1rem;
        display: flex;
        flex-direction: column;
        height: 100%;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.72rem;
        padding: 0.25rem 0.2rem 1.05rem 0.2rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.14);
        margin-bottom: 1.05rem;
    }
    .sidebar-brand-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #FFFFFF !important;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.01em;
    }
    .sidebar-brand-sub {
        font-size: 0.73rem;
        color: #C7D2FE !important;
        margin: 0.15rem 0 0 0;
        line-height: 1.25;
    }
    .sidebar-section-label {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #A5B4FC !important;
        margin: 0.1rem 0 0.55rem 0.2rem;
    }

    /* Hide raw radio circles inside sidebar navigation for clean SaaS pills */
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.36rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        display: flex;
        align-items: center;
        width: 100%;
        min-height: 42px;
        background: transparent;
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 9px;
        padding: 0.52rem 0.8rem;
        margin: 0;
        transition: background 0.15s ease, border-color 0.15s ease;
        cursor: pointer;
        box-sizing: border-box;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {
        font-size: 0.89rem;
        font-weight: 500;
        color: #E0E7FF !important;
        margin: 0;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.09);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: rgba(255, 255, 255, 0.16);
        border-color: rgba(196, 181, 253, 0.25);
        border-left: 3px solid #A78BFA;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600;
    }

    /* Prevent horizontal overflow and ensure responsive spacing */
    .stApp {
        overflow-x: hidden;
    }
    div[data-testid="stHorizontalBlock"] {
        align-items: stretch;
    }
    @media (max-width: 960px) {
        .block-container,
        div[data-testid="stAppViewBlockContainer"] {
            padding-left: 1.15rem !important;
            padding-right: 1.15rem !important;
        }
        .kpi-value {
            font-size: 1.2rem;
        }
    }
    @media (max-width: 640px) {
        .block-container,
        div[data-testid="stAppViewBlockContainer"] {
            padding-top: 3.6rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        .hero-title {
            font-size: 1.38rem !important;
        }
        h1.page-title {
            font-size: 1.36rem !important;
        }
    }

    /* Typography & Page Headers */
    h1.page-title {
        font-size: 1.62rem;
        font-weight: 750;
        color: #1E1B4B;
        line-height: 1.25;
        letter-spacing: -0.02em;
        margin: 0 0 0.2rem 0;
        padding-top: 0.1rem;
    }
    p.page-subtitle {
        font-size: 0.92rem;
        color: #64748B;
        line-height: 1.45;
        margin: 0 0 1.05rem 0;
    }
    .eyebrow {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #6366F1;
        margin-bottom: 0.2rem;
    }

    /* Compact refined hero banner */
    .hero-card {
        background: linear-gradient(125deg, #2E2A72 0%, #4F46E5 60%, #2563EB 100%);
        border-radius: 14px;
        padding: 1.05rem 1.45rem;
        color: #FFFFFF;
        box-shadow: 0 6px 18px rgba(49, 46, 129, 0.13);
        margin-bottom: 0.9rem;
        box-sizing: border-box;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        padding: 0.15rem 0.68rem;
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.38rem;
    }
    .hero-title {
        font-size: 1.56rem;
        font-weight: 750;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #E0E7FF;
        max-width: 780px;
        margin: 0;
        line-height: 1.46;
    }

    /* Equal-height KPI & Info Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E6E4F2;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 8px rgba(30, 27, 75, 0.035);
        min-height: 104px;
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kpi-label {
        font-size: 0.71rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.045em;
        color: #6366F1;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.38rem;
        font-weight: 750;
        color: #1E1B4B;
        line-height: 1.18;
    }
    .kpi-note {
        font-size: 0.76rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    .algo-card {
        background: #FFFFFF;
        border: 1px solid #E6E4F2;
        border-top: 3px solid #6366F1;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 8px rgba(30, 27, 75, 0.035);
        min-height: 132px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .algo-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #1E1B4B;
        margin: 0.15rem 0 0.3rem 0;
    }
    .algo-desc {
        font-size: 0.8rem;
        color: #5B5F7A;
        line-height: 1.45;
        margin: 0;
    }
    .algo-tag {
        font-size: 0.69rem;
        font-weight: 600;
        color: #4F46E5;
        background: #EEF2FF;
        border-radius: 999px;
        padding: 0.14rem 0.55rem;
        display: inline-block;
        width: fit-content;
        margin-top: 0.55rem;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid #E6E4F2;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(30, 27, 75, 0.035);
        margin-bottom: 0.85rem;
    }
    .takeaway-box {
        background: #F4F3FF;
        border: 1px solid #E0DCFA;
        border-left: 3px solid #6366F1;
        border-radius: 8px;
        padding: 0.68rem 0.9rem;
        font-size: 0.85rem;
        color: #334155;
        margin-top: 0.4rem;
        margin-bottom: 0.7rem;
        line-height: 1.48;
    }

    /* Compact 5-step workflow strip */
    .workflow-strip {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.6rem;
        margin: 0.4rem 0 0.85rem 0;
    }
    .workflow-step {
        background: #FFFFFF;
        border: 1px solid #E6E4F2;
        border-radius: 10px;
        padding: 0.68rem 0.78rem;
    }
    .workflow-num {
        font-size: 0.68rem;
        font-weight: 700;
        color: #6366F1;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .workflow-label {
        font-size: 0.85rem;
        font-weight: 700;
        color: #1E1B4B;
        margin: 0.1rem 0 0.08rem 0;
    }
    .workflow-note {
        font-size: 0.74rem;
        color: #64748B;
        line-height: 1.3;
    }
    @media (max-width: 900px) {
        .workflow-strip {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    /* Best model highlight banner */
    .best-model-banner {
        background: linear-gradient(125deg, #EEF2FF 0%, #F5F3FF 65%, #E0F2FE 100%);
        border: 1px solid #C7D2FE;
        border-left: 4px solid #4F46E5;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        margin: 0.65rem 0 0.85rem 0;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }

    /* Prediction result banner */
    .prediction-banner {
        background: linear-gradient(135deg, #EEF2FF 0%, #F5F3FF 60%, #E0F2FE 100%);
        border: 1.5px solid #C4B5FD;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.85rem;
    }
    .pred-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
        color: #4F46E5;
    }
    .pred-species {
        font-size: 1.65rem;
        font-weight: 750;
        color: #1E1B4B;
        margin: 0.1rem 0;
        line-height: 1.2;
    }
    .pred-conf {
        font-size: 0.9rem;
        color: #475569;
        font-weight: 500;
    }

    /* Subtle button polish */
    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
        font-size: 0.86rem;
        padding-top: 0.45rem;
        padding-bottom: 0.45rem;
        border: 1px solid #DDD6FE;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(120deg, #4F46E5, #6366F1);
        border: none;
        color: #FFFFFF;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.5rem 0.9rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data & model helpers (reusing existing src/ modules exclusively)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    """Load the original untouched dataset/Iris.csv read-only."""
    return load_dataset(DEFAULT_DATASET_PATH)


@st.cache_resource(show_spinner=False)
def get_cached_model() -> Any:
    """Load the persisted trained model pipeline."""
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_cached_comparison() -> dict[str, Any]:
    """Compute consistent 4-model comparison metrics on the 80:20 stratified split."""
    df = load_dataset(DEFAULT_DATASET_PATH)
    X_train, X_test, y_train, y_test = split_train_test(df, test_size=0.2, random_state=42)
    _, results_df, predictions = compare_models(
        models=build_models(random_state=42),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_splits=5,
        random_state=42,
    )
    best_name = str(results_df.iloc[0]["Model"])
    return {
        "results_df": results_df,
        "best_model_name": best_name,
        "best_cm": confusion_matrix(y_test, predictions[best_name], labels=SPECIES_NAMES),
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_best": predictions[best_name],
        "cv_best_row": results_df.iloc[0].to_dict(),
    }


@st.cache_data(show_spinner=False)
def get_cached_evaluation() -> dict[str, Any]:
    """Run and cache evaluation without saving static charts on every page rerun."""
    return evaluate_models(
        dataset_path=DEFAULT_DATASET_PATH,
        model_path=DEFAULT_MODEL_PATH,
        random_state=42,
        save_charts=False,
    )


def render_kpi_card(label: str, value: str, note: str = "") -> None:
    """Render an equal-height KPI metric card."""
    note_html = f'<div class="kpi-note">{note}</div>' if note else '<div class="kpi-note">&nbsp;</div>'
    st.markdown(
        f"""
        <div class="kpi-card">
            <div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a crisp non-clipped page header."""
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <h1 class="page-title">{title}</h1>
        <p class="page-subtitle">{subtitle}</p>
        """,
        unsafe_allow_html=True,
    )


def render_takeaway(text: str) -> None:
    """Render a compact analytical takeaway strip below charts."""
    st.markdown(f'<div class="takeaway-box">{text}</div>', unsafe_allow_html=True)


def navigate_to(page_name: str) -> None:
    """Switch the active sidebar navigation page cleanly."""
    st.session_state["nav_page"] = page_name


def style_plotly(
    fig: go.Figure,
    title: str = "",
    height: int = 360,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent spacing so titles and horizontal legends never overlap."""
    fig.update_layout(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=14, color="#1E1B4B"),
        ) if title else None,
        height=height,
        showlegend=show_legend,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", family="sans-serif", size=12),
        margin=dict(l=24, r=20, t=54 if title else 24, b=72 if show_legend else 42),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            title_text="",
            font=dict(size=11, color="#334155"),
        ) if show_legend else None,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2FF", zeroline=False, title_font=dict(size=12))
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2FF", zeroline=False, title_font=dict(size=12))
    return fig


def build_prediction_explanation(
    measurements: dict[str, float],
    predicted_species: str,
    df: pd.DataFrame,
) -> str:
    """Explain a prediction relative to observed species averages in dataset/Iris.csv."""
    species_means = df[df[TARGET_COLUMN] == predicted_species][FEATURE_COLUMNS].mean()
    deltas = []
    for col in FEATURE_COLUMNS:
        label = FEATURE_LABELS[col].replace(" (cm)", "").lower()
        val = measurements[col]
        avg = float(species_means[col])
        deltas.append((abs(val - avg), label, val, avg))
    deltas.sort(key=lambda item: item[0])
    c1, c2 = deltas[0], deltas[1]
    return (
        f"These measurements align most closely with **{predicted_species}**—especially "
        f"**{c1[1]}** ({c1[2]:.2f} cm vs. species avg {c1[3]:.2f} cm) and "
        f"**{c2[1]}** ({c2[2]:.2f} cm vs. species avg {c2[3]:.2f} cm) in `dataset/Iris.csv`."
    )


# ---------------------------------------------------------------------------
# Sidebar navigation (zero-indent HTML prevents Markdown code-block bug)
# ---------------------------------------------------------------------------
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Home"

with st.sidebar:
    brand_html = (
        '<div class="sidebar-brand">'
        f"{IRIS_LOGO_SVG}"
        "<div>"
        '<p class="sidebar-brand-title">Iris Classifier</p>'
        '<p class="sidebar-brand-sub">CodeAlpha Data Science · Task 1</p>'
        "</div>"
        "</div>"
        '<div class="sidebar-section-label">Navigation</div>'
    )
    st.markdown(brand_html, unsafe_allow_html=True)

    active_page = st.radio(
        "Navigation",
        options=NAV_PAGES,
        format_func=lambda page: NAV_LABELS[page],
        key="nav_page",
        label_visibility="collapsed",
    )

# ---------------------------------------------------------------------------
# Load original dataset safely
# ---------------------------------------------------------------------------
try:
    iris_df = get_cached_dataset()
    data_summary = get_data_summary(iris_df)
    feature_ranges = data_summary["feature_ranges"]
except Exception as exc:
    st.error(f"Could not load `{DEFAULT_DATASET_PATH}`: {exc}")
    st.info("Ensure the original CodeAlpha `Iris.csv` file exists inside `dataset/` and refresh.")
    st.stop()


# ---------------------------------------------------------------------------
# Page 1: Home Dashboard
# ---------------------------------------------------------------------------
if active_page == "Home":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">CODEALPHA DATA SCIENCE INTERNSHIP · TASK 1</div>
            <h1 class="hero-title">Iris Flower Classification</h1>
            <p class="hero-subtitle">
                End-to-end Machine Learning classification dashboard powered by the original
                CodeAlpha <code>dataset/Iris.csv</code>. Predicts whether an Iris flower is
                <strong>Iris-setosa</strong>, <strong>Iris-versicolor</strong>, or
                <strong>Iris-virginica</strong> from four sepal and petal measurements.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp = get_cached_comparison()
    best_name = comp["best_model_name"]
    best_acc = float(comp["cv_best_row"]["Test Accuracy"])
    best_cv = float(comp["cv_best_row"]["CV Mean Accuracy"])
    short_model = "SVM (RBF)" if "Support Vector" in best_name else best_name

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Dataset Records", str(data_summary["shape"][0]), "Original Iris.csv")
    with k2:
        render_kpi_card("Flower Species", str(len(SPECIES_NAMES)), "50 samples each")
    with k3:
        render_kpi_card("Input Features", str(len(FEATURE_COLUMNS)), "Id excluded from ML")
    with k4:
        render_kpi_card("Best Model", short_model, "5-fold CV selected")
    with k5:
        render_kpi_card("Test Accuracy", f"{best_acc:.2%}", f"CV mean: {best_cv:.2%}")

    st.write("")
    left, right = st.columns([1.2, 1])

    with left:
        counts_df = iris_df[TARGET_COLUMN].value_counts().reindex(SPECIES_NAMES).reset_index()
        counts_df.columns = ["Species", "Count"]
        fig = px.bar(
            counts_df,
            x="Species",
            y="Count",
            color="Species",
            text="Count",
            color_discrete_map=SPECIES_COLORS,
        )
        fig.update_traces(textposition="outside", marker_line_width=0)
        fig.update_layout(yaxis_range=[0, 62], xaxis_title="Species", yaxis_title="Number of Records")
        st.plotly_chart(
            style_plotly(fig, title="Species Distribution (dataset/Iris.csv)", height=296, show_legend=False),
            width="stretch",
        )

    with right:
        st.markdown(
            """
            <div class="info-card" style="min-height:296px;height:100%;box-sizing:border-box;display:flex;flex-direction:column;justify-content:space-between;margin-bottom:0;">
                <div>
                    <div class="eyebrow">Scope</div>
                    <h3 style="margin:0 0 0.6rem 0;font-size:1.15rem;color:#1E1B4B;">Project Objectives</h3>
                    <ul style="color:#475569;font-size:0.89rem;line-height:1.72;padding-left:1.15rem;margin:0;">
                        <li>Inspect and verify the original 150-row CodeAlpha <code>Iris.csv</code>.</li>
                        <li>Analyze distributions, duplicates, and correlations via interactive charts.</li>
                        <li>Compare Logistic Regression, KNN, Decision Tree, and SVM fairly.</li>
                        <li>Prevent leakage with stratified 80:20 splits and <code>StandardScaler</code> pipelines.</li>
                        <li>Deliver real-time predictions with probabilities and range warnings.</li>
                    </ul>
                </div>
                <div style="font-size:0.78rem;color:#64748B;border-top:1px solid #EEF2FF;padding-top:0.6rem;margin-top:0.8rem;">
                    Source: <code>dataset/Iris.csv</code> &nbsp;·&nbsp; Saved pipeline: <code>models/best_model.pkl</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="eyebrow" style="margin-top:1.05rem;">Pipeline</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="workflow-strip">
            <div class="workflow-step">
                <div class="workflow-num">Step 1</div>
                <div class="workflow-label">Load Data</div>
                <div class="workflow-note">Read original Iris.csv safely</div>
            </div>
            <div class="workflow-step">
                <div class="workflow-num">Step 2</div>
                <div class="workflow-label">Explore &amp; EDA</div>
                <div class="workflow-note">Check quality &amp; correlations</div>
            </div>
            <div class="workflow-step">
                <div class="workflow-num">Step 3</div>
                <div class="workflow-label">Preprocess</div>
                <div class="workflow-note">Drop Id · 80:20 stratified</div>
            </div>
            <div class="workflow-step">
                <div class="workflow-num">Step 4</div>
                <div class="workflow-label">Train &amp; CV</div>
                <div class="workflow-note">4 models · 5-fold CV</div>
            </div>
            <div class="workflow-step">
                <div class="workflow-num">Step 5</div>
                <div class="workflow-label">Predict</div>
                <div class="workflow-note">Live inference + warnings</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            f'<div class="info-card" style="min-height:112px;height:100%;margin-bottom:0;">'
            f'<div class="eyebrow">Dataset Summary</div>'
            f'<div style="font-size:0.9rem;color:#334155;line-height:1.65;">'
            f'<strong>Source:</strong> <code>dataset/Iris.csv</code> ({data_summary["shape"][0]} rows &times; {data_summary["shape"][1]} cols)<br>'
            f'<strong>Quality:</strong> {data_summary["missing_total"]} missing &middot; '
            f'{data_summary["duplicate_count_all"]} dupes incl. Id &middot; '
            f'{data_summary["duplicate_count_features"]} excl. Id'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with sc2:
        model_meta = get_model_info(get_cached_model(), DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
        if model_meta:
            steps_text = " &rarr; ".join(model_meta["pipeline_steps"])
            size_text = f"{model_meta['file_size_kb']:.1f} KB" if model_meta["file_size_kb"] is not None else "n/a"
            model_html = (
                f'<strong>Selected Model:</strong> {best_name} (by 5-fold training CV)<br>'
                f'<strong>Pipeline:</strong> <code>{steps_text}</code> ({size_text})'
            )
        else:
            model_html = "No saved model found. Visit <strong>Model Training</strong> to train and save."
        st.markdown(
            f'<div class="info-card" style="min-height:112px;height:100%;margin-bottom:0;">'
            f'<div class="eyebrow">Model Summary</div>'
            f'<div style="font-size:0.9rem;color:#334155;line-height:1.65;">{model_html}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.button("Dataset Explorer", on_click=navigate_to, args=("Dataset Explorer",), width="stretch")
    with q2:
        st.button("Exploratory Data Analysis", on_click=navigate_to, args=("Exploratory Data Analysis",), width="stretch")
    with q3:
        st.button("Model Evaluation", on_click=navigate_to, args=("Model Evaluation",), width="stretch")
    with q4:
        st.button("Predict Iris Species", type="primary", on_click=navigate_to, args=("Predict Iris",), width="stretch")


# ---------------------------------------------------------------------------
# Page 2: Dataset Explorer
# ---------------------------------------------------------------------------
elif active_page == "Dataset Explorer":
    render_page_header(
        "Data Inspection",
        "Dataset Explorer",
        "Search, filter, and audit the original CodeAlpha dataset loaded read-only from dataset/Iris.csv.",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Records", str(data_summary["shape"][0]), "100% original rows")
    with k2:
        render_kpi_card("Total Columns", str(data_summary["shape"][1]), "Id + 4 features + target")
    with k3:
        render_kpi_card("Missing Values", str(data_summary["missing_total"]), "Zero null entries")
    with k4:
        render_kpi_card(
            "Exact Dupes (incl. Id)",
            str(data_summary["duplicate_count_all"]),
            "Across all 6 columns",
        )
    with k5:
        render_kpi_card(
            "Dupes (excl. Id)",
            str(data_summary["duplicate_count_features"]),
            "Measurements + Species",
        )

    st.write("")
    f1, f2, f3, f4 = st.columns([1.2, 1.0, 1.0, 1.0])
    with f1:
        selected_species = st.multiselect("Filter by Species", options=SPECIES_NAMES, default=SPECIES_NAMES)
    with f2:
        search_text = st.text_input("Search (Id or Species)", placeholder="e.g. versicolor or 25")
    with f3:
        min_sl, max_sl = feature_ranges["SepalLengthCm"]
        sepal_range = st.slider(
            "Sepal Length (cm)", float(min_sl), float(max_sl), (float(min_sl), float(max_sl)), step=0.1
        )
    with f4:
        min_pl, max_pl = feature_ranges["PetalLengthCm"]
        petal_range = st.slider(
            "Petal Length (cm)", float(min_pl), float(max_pl), (float(min_pl), float(max_pl)), step=0.1
        )

    filtered_df = iris_df[
        iris_df[TARGET_COLUMN].isin(selected_species)
        & iris_df["SepalLengthCm"].between(sepal_range[0], sepal_range[1])
        & iris_df["PetalLengthCm"].between(petal_range[0], petal_range[1])
    ]
    if search_text.strip():
        query = search_text.strip().lower()
        mask = (
            filtered_df[TARGET_COLUMN].str.lower().str.contains(query, na=False)
            | filtered_df[ID_COLUMN].astype(str).str.contains(query, na=False)
        )
        filtered_df = filtered_df[mask]

    dl_col1, dl_col2, dl_sp = st.columns([1.2, 1.2, 2.2])
    with dl_col1:
        st.download_button(
            label="Download Original Iris.csv",
            data=DEFAULT_DATASET_PATH.read_bytes(),
            file_name="Iris.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="iris_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_sp:
        st.caption(
            f"Showing **{len(filtered_df)}** of **{len(iris_df)}** records · "
            "`Id` is kept as a record identifier and **excluded from ML input features**."
        )
    st.dataframe(filtered_df, width="stretch", height=320, hide_index=True)

    tab_rows, tab_schema, tab_stats, tab_quality = st.tabs(
        ["First & Last Records", "Column Descriptions & Schema", "Statistical Summary", "Data Quality & Duplicates"]
    )
    with tab_rows:
        ca, cb = st.columns(2)
        with ca:
            st.markdown("**First 5 Records**")
            st.dataframe(iris_df.head(5), width="stretch", hide_index=True)
        with cb:
            st.markdown("**Last 5 Records**")
            st.dataframe(iris_df.tail(5), width="stretch", hide_index=True)
    with tab_schema:
        schema_df = pd.DataFrame(
            {
                "Column": list(iris_df.columns),
                "Role": [COLUMN_DESCRIPTIONS[c][0] for c in iris_df.columns],
                "Data Type": [str(iris_df[c].dtype) for c in iris_df.columns],
                "Missing": [int(iris_df[c].isnull().sum()) for c in iris_df.columns],
                "Description": [COLUMN_DESCRIPTIONS[c][1] for c in iris_df.columns],
            }
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)
    with tab_stats:
        st.dataframe(data_summary["describe"], width="stretch")
    with tab_quality:
        qa, qb = st.columns([1.45, 1])
        with qa:
            st.markdown(
                f"""
                <div class="takeaway-box" style="margin-top:0;">
                    <strong>Duplicate Validation (Strictly Separated):</strong><br>
                    1. Exact duplicate rows <strong>including <code>Id</code></strong>: <strong>{data_summary['duplicate_count_all']}</strong><br>
                    2. Duplicate flower measurements &amp; species <strong>excluding <code>Id</code></strong>: <strong>{data_summary['duplicate_count_features']}</strong><br>
                    <span style="color:#64748B;">All 150 original records remain intact so <code>dataset/Iris.csv</code> is never modified.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(data_summary["duplicate_rows_features"], width="stretch", hide_index=True)
        with qb:
            sc_df = iris_df[TARGET_COLUMN].value_counts().reindex(SPECIES_NAMES).reset_index()
            sc_df.columns = ["Species", "Count"]
            sc_df["Percentage"] = (sc_df["Count"] / len(iris_df) * 100).map(lambda v: f"{v:.1f}%")
            st.markdown("**Species Balance**")
            st.dataframe(sc_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Exploratory Data Analysis (5 structured tabs, zero legend overlap)
# ---------------------------------------------------------------------------
elif active_page == "Exploratory Data Analysis":
    render_page_header(
        "Visual Insights",
        "Exploratory Data Analysis",
        "Structured statistical and interactive visual analysis of all four measurements across three species.",
    )

    tab_sp, tab_dist, tab_rel, tab_cmp, tab_corr = st.tabs(
        [
            "Species Distribution",
            "Feature Distributions",
            "Feature Relationships",
            "Feature Comparison",
            "Correlation Analysis",
        ]
    )

    with tab_sp:
        counts_df = iris_df[TARGET_COLUMN].value_counts().reindex(SPECIES_NAMES).reset_index()
        counts_df.columns = ["Species", "Count"]
        counts_df["Percentage"] = (counts_df["Count"] / len(iris_df) * 100).round(1)

        c_left, c_right = st.columns([1.15, 1])
        with c_left:
            fig_cnt = px.bar(
                counts_df,
                x="Species",
                y="Count",
                color="Species",
                text="Count",
                color_discrete_map=SPECIES_COLORS,
            )
            fig_cnt.update_traces(textposition="outside", marker_line_width=0)
            fig_cnt.update_layout(yaxis_range=[0, 62], xaxis_title="Species", yaxis_title="Record Count")
            st.plotly_chart(
                style_plotly(fig_cnt, title="Species Count Distribution", height=350, show_legend=False),
                width="stretch",
            )
        with c_right:
            fig_pct = px.pie(
                counts_df,
                names="Species",
                values="Count",
                hole=0.52,
                color="Species",
                color_discrete_map=SPECIES_COLORS,
            )
            fig_pct.update_traces(textinfo="label+percent", textposition="inside")
            st.plotly_chart(
                style_plotly(fig_pct, title="Percentage Distribution", height=350, show_legend=True),
                width="stretch",
            )
        render_takeaway(
            "<strong>Takeaway:</strong> The dataset is perfectly balanced with <strong>50 flowers (33.3%)</strong> per species, "
            "preventing class imbalance bias during model training and evaluation."
        )

    with tab_dist:
        r1 = st.columns(2)
        r2 = st.columns(2)
        for container, col in zip(r1 + r2, FEATURE_COLUMNS):
            with container:
                fig_h = px.histogram(
                    iris_df,
                    x=col,
                    color=TARGET_COLUMN,
                    category_orders={TARGET_COLUMN: SPECIES_NAMES},
                    barmode="overlay",
                    nbins=20,
                    opacity=0.68,
                    color_discrete_map=SPECIES_COLORS,
                    labels={col: FEATURE_LABELS[col]},
                )
                fig_h.update_layout(xaxis_title=FEATURE_LABELS[col], yaxis_title="Count")
                st.plotly_chart(
                    style_plotly(fig_h, title=FEATURE_LABELS[col], height=335, show_legend=True),
                    width="stretch",
                )
        render_takeaway(
            "<strong>Takeaway:</strong> <strong>Petal Length</strong> and <strong>Petal Width</strong> show bimodal separation "
            "that cleanly isolates <em>Iris-setosa</em>, while <em>Iris-versicolor</em> and <em>Iris-virginica</em> overlap slightly."
        )

    with tab_rel:
        s1, s2 = st.columns(2)
        with s1:
            x_feat = st.selectbox("X-Axis Feature", FEATURE_COLUMNS, index=2, format_func=lambda c: FEATURE_LABELS[c])
        with s2:
            y_feat = st.selectbox("Y-Axis Feature", FEATURE_COLUMNS, index=3, format_func=lambda c: FEATURE_LABELS[c])

        fig_sc = px.scatter(
            iris_df,
            x=x_feat,
            y=y_feat,
            color=TARGET_COLUMN,
            category_orders={TARGET_COLUMN: SPECIES_NAMES},
            hover_data=[ID_COLUMN],
            color_discrete_map=SPECIES_COLORS,
            labels={x_feat: FEATURE_LABELS[x_feat], y_feat: FEATURE_LABELS[y_feat]},
        )
        fig_sc.update_traces(marker=dict(size=9, opacity=0.88, line=dict(width=0.7, color="#FFFFFF")))
        st.plotly_chart(
            style_plotly(
                fig_sc,
                title=f"{FEATURE_LABELS[x_feat]} vs. {FEATURE_LABELS[y_feat]}",
                height=420,
                show_legend=True,
            ),
            width="stretch",
        )
        render_takeaway(
            "<strong>Takeaway:</strong> Plotting petal length against petal width yields the clearest visual separation "
            "between all three species with minimal boundary overlap."
        )

        st.markdown("**Pair Plot (All Measurement Combinations)**")
        pairplot_img = DEFAULT_IMAGES_DIR / "pairplot.png"
        if pairplot_img.exists():
            st.image(str(pairplot_img), caption="Pair Plot from dataset/Iris.csv", width="stretch")
        else:
            pair_df = iris_df[FEATURE_COLUMNS + [TARGET_COLUMN]].rename(columns=FEATURE_LABELS)
            pair = sns.pairplot(pair_df, hue=TARGET_COLUMN, diag_kind="kde", corner=True)
            st.pyplot(pair.fig)
            plt.close(pair.fig)

    with tab_cmp:
        cmp_feat = st.selectbox(
            "Select Measurement to Compare",
            FEATURE_COLUMNS,
            index=2,
            format_func=lambda c: FEATURE_LABELS[c],
            key="cmp_feat",
        )
        bc1, bc2 = st.columns(2)
        with bc1:
            fig_box = px.box(
                iris_df,
                x=TARGET_COLUMN,
                y=cmp_feat,
                color=TARGET_COLUMN,
                points="outliers",
                category_orders={TARGET_COLUMN: SPECIES_NAMES},
                color_discrete_map=SPECIES_COLORS,
                labels={cmp_feat: FEATURE_LABELS[cmp_feat], TARGET_COLUMN: "Species"},
            )
            st.plotly_chart(
                style_plotly(fig_box, title=f"Box Plot: {FEATURE_LABELS[cmp_feat]}", height=360, show_legend=False),
                width="stretch",
            )
        with bc2:
            fig_vio = px.violin(
                iris_df,
                x=TARGET_COLUMN,
                y=cmp_feat,
                color=TARGET_COLUMN,
                box=True,
                points="all",
                category_orders={TARGET_COLUMN: SPECIES_NAMES},
                color_discrete_map=SPECIES_COLORS,
                labels={cmp_feat: FEATURE_LABELS[cmp_feat], TARGET_COLUMN: "Species"},
            )
            st.plotly_chart(
                style_plotly(fig_vio, title=f"Violin Plot: {FEATURE_LABELS[cmp_feat]}", height=360, show_legend=False),
                width="stretch",
            )

        st.markdown("**Species-Wise Feature Summary (Mean ± Std)**")
        grouped = iris_df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].agg(["mean", "std"]).reindex(SPECIES_NAMES).round(2)
        summary_display = pd.DataFrame(index=SPECIES_NAMES)
        for col in FEATURE_COLUMNS:
            summary_display[FEATURE_LABELS[col]] = [
                f"{grouped.loc[sp, (col, 'mean')]:.2f} ± {grouped.loc[sp, (col, 'std')]:.2f}"
                for sp in SPECIES_NAMES
            ]
        st.dataframe(summary_display, width="stretch")
        render_takeaway(
            "<strong>Takeaway:</strong> <em>Iris-virginica</em> exhibits the highest average sepal length, petal length, "
            "and petal width, whereas <em>Iris-setosa</em> tends to have wider sepals relative to its compact petals."
        )

    with tab_corr:
        corr = iris_df[FEATURE_COLUMNS].corr().round(2)
        pretty = [FEATURE_LABELS[c].replace(" (cm)", "") for c in FEATURE_COLUMNS]
        fig_corr = px.imshow(
            corr.values,
            x=pretty,
            y=pretty,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            aspect="auto",
        )
        fig_corr.update_layout(coloraxis_colorbar_title="r")
        st.plotly_chart(
            style_plotly(fig_corr, title="Pearson Correlation Heatmap", height=420, show_legend=False),
            width="stretch",
        )
        c1, c2 = st.columns(2)
        with c1:
            render_takeaway(
                f"<strong>Strongest Positive Pair:</strong> Petal Length &amp; Petal Width "
                f"(<strong>r = {corr.loc['PetalLengthCm', 'PetalWidthCm']:.2f}</strong>) move closely together across all species."
            )
        with c2:
            render_takeaway(
                f"<strong>Sepal vs. Petal:</strong> Sepal Length strongly tracks Petal Length "
                f"(<strong>r = {corr.loc['SepalLengthCm', 'PetalLengthCm']:.2f}</strong>), while Sepal Width shows a weak negative relationship."
            )


# ---------------------------------------------------------------------------
# Page 4: Model Training
# ---------------------------------------------------------------------------
elif active_page == "Model Training":
    render_page_header(
        "Training Pipeline",
        "Model Training",
        "Train and compare four supervised classification algorithms with leak-free preprocessing.",
    )

    algos = [
        ("Logistic Regression", "Linear multi-class classifier suited to well-separated features.", "StandardScaler Pipeline"),
        ("K-Nearest Neighbors", "Instance-based voting across k=5 nearest standardized flowers.", "StandardScaler Pipeline"),
        ("Decision Tree", "Interpretable rule splits (max_depth=4); unaffected by feature scale.", "No scaling required"),
        ("Support Vector Machine", "RBF-kernel max-margin classifier calibrated for probabilities.", "StandardScaler Pipeline"),
    ]
    a_cols = st.columns(4)
    for col, (title, desc, tag) in zip(a_cols, algos):
        with col:
            st.markdown(
                f"""
                <div class="algo-card">
                    <div>
                        <div class="eyebrow">Algorithm</div>
                        <div class="algo-title">{title}</div>
                        <p class="algo-desc">{desc}</p>
                    </div>
                    <span class="algo-tag">{tag}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown(
        """
        <div class="info-card">
            <div class="eyebrow">Training &amp; Validation Configuration</div>
            <div style="display:flex;flex-wrap:wrap;gap:1.2rem;font-size:0.87rem;color:#334155;margin-top:0.2rem;">
                <span><strong>Split:</strong> 80% Train (120) / 20% Test (30)</span>
                <span><strong>Stratified:</strong> Yes (balanced species)</span>
                <span><strong>Random State:</strong> <code>42</code></span>
                <span><strong>Cross-Validation:</strong> 5-Fold Stratified CV</span>
                <span><strong>Data Leakage:</strong> Prevented (<code>Id</code> dropped; scaling inside Pipeline)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    btn_col, note_col = st.columns([1, 3])
    with btn_col:
        train_clicked = st.button("Train Models", type="primary", width="stretch")
    with note_col:
        st.caption(
            "**CV-Only Selection Rule (no test-set leakage):** Ranked strictly by **5-fold training CV mean accuracy**, "
            "then **CV mean F1**, then lowest **CV std**. Held-out test metrics are evaluated only after selection."
        )

    if train_clicked:
        with st.status("Training and validating all four models...", expanded=True) as status:
            st.write("Loading original `dataset/Iris.csv` and building stratified 80:20 split...")
            artifacts = train_and_save_best_model(DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH, random_state=42)
            st.write(f"Selected best model: **{artifacts['best_model_name']}**")
            st.write(f"Saved complete pipeline to `{DEFAULT_MODEL_PATH.name}` via Joblib.")
            get_cached_model.clear()
            get_cached_comparison.clear()
            get_cached_evaluation.clear()
            st.session_state["last_training_results"] = artifacts["results_df"]
            st.session_state["last_best_model"] = artifacts["best_model_name"]
            status.update(label="Training complete and best model saved!", state="complete")

    if "last_training_results" in st.session_state:
        results_df = st.session_state["last_training_results"]
        best_name = st.session_state["last_best_model"]
        status_label = "Latest Training Run"
    else:
        comp = get_cached_comparison()
        results_df = comp["results_df"]
        best_name = comp["best_model_name"]
        status_label = "Saved Baseline Comparison (click Train Models to re-run & persist)"

    best_row = results_df.iloc[0]
    st.markdown(
        f"""
        <div class="best-model-banner">
            <div>
                <div class="eyebrow">Selected Best Model (Training CV Only) · {status_label}</div>
                <div style="font-size:1.25rem;font-weight:750;color:#1E1B4B;">{best_name}</div>
            </div>
            <div style="font-size:0.88rem;color:#334155;">
                <strong>CV Mean Acc:</strong> {best_row['CV Mean Accuracy']:.4f} &nbsp;|&nbsp;
                <strong>CV Mean F1:</strong> {best_row['CV Mean F1']:.4f} &nbsp;|&nbsp;
                <strong>CV Std:</strong> &plusmn;{best_row['CV Std']:.4f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(results_df, width="stretch", hide_index=True)

    if DEFAULT_MODEL_PATH.exists():
        info = get_model_info(get_cached_model(), DEFAULT_MODEL_PATH)
        with st.expander("Saved Model Information", expanded=False):
            ic1, ic2 = st.columns(2)
            with ic1:
                st.write(f"**File:** `models/{info['model_file']}` ({info['file_size_kb']} KB)")
                st.write(f"**Estimator:** `{info['estimator_label']}`")
                st.write(f"**Supports Probabilities:** `{'Yes' if info['supports_proba'] else 'No'}`")
            with ic2:
                st.write(f"**Pipeline Steps:** `{' -> '.join(info['pipeline_steps'])}`")
                st.write(f"**Key Parameters:** `{info['key_params']}`")
                st.write(f"**Classes:** `{', '.join(info['classes'])}`")


# ---------------------------------------------------------------------------
# Page 5: Model Evaluation
# ---------------------------------------------------------------------------
elif active_page == "Model Evaluation":
    render_page_header(
        "Performance Metrics",
        "Model Evaluation",
        "Test-set accuracy, precision, recall, F1-score, confusion matrix, and actual vs. predicted audit.",
    )

    if not DEFAULT_MODEL_PATH.exists():
        st.warning("No trained model found at `models/best_model.pkl`. Run **Model Training** first.")
        st.stop()

    eval_data = get_cached_evaluation()
    best_name = eval_data["best_model_name"]
    cv_metrics = eval_data["cv_metrics"]
    test_metrics = eval_data["test_metrics"]
    cm = eval_data["confusion_matrix"]
    X_test = eval_data["X_test"]
    y_test = eval_data["y_test"]
    y_pred = eval_data["y_pred"]
    correct_count = int((y_pred == y_test).sum())
    roc_data = eval_data["roc_data"]
    results_df = eval_data["results_df"]

    st.markdown('<div class="eyebrow">Stage 1 · Training Cross-Validation (5-Fold on Train Set, n=120 — Used for Model Selection)</div>', unsafe_allow_html=True)
    cv1, cv2, cv3 = st.columns(3)
    with cv1:
        render_kpi_card("CV Mean Accuracy", f"{cv_metrics['CV Mean Accuracy']:.4f}", "Used to select best model")
    with cv2:
        render_kpi_card("CV Mean F1 (Weighted)", f"{cv_metrics['CV Mean F1']:.4f}", "5-fold stratified training")
    with cv3:
        render_kpi_card("CV Accuracy Std", f"±{cv_metrics['CV Std']:.4f}", "Lower means more stable")

    st.write("")
    st.markdown('<div class="eyebrow">Stage 2 · Final Held-Out Test Performance (n=30 Unseen Samples — Never Used for Selection)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Test Accuracy", f"{test_metrics['Accuracy']:.2%}", f"{correct_count}/{len(y_test)} correct")
    with m2:
        render_kpi_card("Precision", f"{test_metrics['Precision (Weighted)']:.4f}", "Weighted average")
    with m3:
        render_kpi_card("Recall", f"{test_metrics['Recall (Weighted)']:.4f}", "Weighted average")
    with m4:
        render_kpi_card("F1-Score", f"{test_metrics['F1-Score (Weighted)']:.4f}", "Weighted average")
    with m5:
        roc_label = f"{test_metrics['ROC-AUC (OvR Macro)']:.4f}" if test_metrics["ROC-AUC (OvR Macro)"] is not None else "N/A"
        render_kpi_card("ROC-AUC (OvR)", roc_label, "Macro multiclass AUC")

    st.write("")
    d1, d2, d_sp = st.columns([1.3, 1.3, 2])
    with d1:
        report_text = build_evaluation_report_text(eval_data)
        st.download_button(
            label="Download Evaluation Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name="model_evaluation_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download Comparison Table (.csv)",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
            width="stretch",
        )

    st.write("")
    ch1, ch2 = st.columns([1.2, 1])
    with ch1:
        plot_df = results_df.melt(
            id_vars="Model",
            value_vars=["CV Mean Accuracy", "Test Accuracy"],
            var_name="Metric",
            value_name="Accuracy",
        )
        fig_comp = px.bar(
            plot_df,
            x="Model",
            y="Accuracy",
            color="Metric",
            barmode="group",
            text=plot_df["Accuracy"].map(lambda v: f"{v:.3f}"),
            color_discrete_sequence=["#0EA5E9", "#4F46E5"],
        )
        fig_comp.update_traces(textposition="outside")
        fig_comp.update_layout(yaxis_range=[0.85, 1.06], xaxis_title="Model", yaxis_title="Accuracy")
        st.plotly_chart(
            style_plotly(fig_comp, title="Model Comparison (Training CV vs. Held-Out Test)", height=390, show_legend=True),
            width="stretch",
        )
    with ch2:
        fig_cm = px.imshow(
            cm,
            x=SPECIES_NAMES,
            y=SPECIES_NAMES,
            text_auto="d",
            color_continuous_scale="Purples",
            labels=dict(x="Predicted Species", y="Actual Species", color="Count"),
        )
        fig_cm.update_layout(coloraxis_colorbar_title="Count")
        st.plotly_chart(
            style_plotly(fig_cm, title=f"Confusion Matrix – {best_name}", height=390, show_legend=False),
            width="stretch",
        )

    render_takeaway(
        f"<strong>Interpretation:</strong> <strong>{best_name}</strong> was selected strictly using 5-fold training CV "
        f"(mean accuracy <strong>{cv_metrics['CV Mean Accuracy']:.4f}</strong>). Evaluated once on 30 unseen test flowers, it classified "
        f"<strong>{correct_count} ({test_metrics['Accuracy']:.2%})</strong> correctly with macro OvR ROC-AUC "
        f"<strong>{roc_label}</strong>."
    )

    tab_roc, tab_rep, tab_avp = st.tabs(["Multiclass ROC Curves", "Classification Report", "Actual vs. Predicted"])
    with tab_roc:
        if roc_data:
            fig_roc = go.Figure()
            for sp, curve in roc_data["per_class"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=curve["fpr"],
                        y=curve["tpr"],
                        mode="lines",
                        name=f"{sp} (AUC = {curve['auc']:.3f})",
                        line=dict(color=SPECIES_COLORS.get(sp, "#6366F1"), width=2.5),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance (AUC = 0.500)",
                    line=dict(color="#94A3B8", width=1.5, dash="dash"),
                )
            )
            fig_roc.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis_range=[-0.02, 1.02],
                yaxis_range=[-0.02, 1.04],
            )
            st.plotly_chart(
                style_plotly(
                    fig_roc,
                    title=f"One-vs-Rest Multiclass ROC Curves (Macro AUC = {roc_data['macro_auc']:.4f})",
                    height=380,
                    show_legend=True,
                ),
                width="stretch",
            )
        else:
            st.info("The saved model does not output probability scores, so ROC curves are unavailable.")
    with tab_rep:
        rep_dict = classification_report(
            y_test, y_pred, labels=SPECIES_NAMES, target_names=SPECIES_NAMES,
            output_dict=True, zero_division=0,
        )
        st.dataframe(pd.DataFrame(rep_dict).T.round(4), width="stretch")
    with tab_avp:
        avp_df = X_test.copy()
        avp_df["Actual"] = y_test.values
        avp_df["Predicted"] = y_pred
        avp_df["Status"] = np.where(y_test.values == y_pred, "Correct", "Mismatch")
        st.dataframe(avp_df.reset_index(drop=True), width="stretch", height=340, hide_index=True)


# ---------------------------------------------------------------------------
# Page 6: Predict Iris
# ---------------------------------------------------------------------------
elif active_page == "Predict Iris":
    render_page_header(
        "Live Inference",
        "Predict Iris Flower Species",
        "Enter four flower measurements (cm) to classify species using the saved models/best_model.pkl pipeline.",
    )

    if not DEFAULT_MODEL_PATH.exists():
        st.error("Saved model not found at `models/best_model.pkl`. Please train models first on **Model Training**.")
        st.stop()

    defaults = {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2}
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)
    st.session_state.setdefault("prediction_history", [])

    def apply_preset(sample: dict[str, Any]) -> None:
        st.session_state["sl"] = float(sample["SepalLengthCm"])
        st.session_state["sw"] = float(sample["SepalWidthCm"])
        st.session_state["pl"] = float(sample["PetalLengthCm"])
        st.session_state["pw"] = float(sample["PetalWidthCm"])

    def reset_inputs() -> None:
        for key, val in defaults.items():
            st.session_state[key] = val
        st.session_state.pop("last_prediction", None)

    st.markdown('<div class="eyebrow">Quick Sample Presets</div>', unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns([1, 1, 1, 0.75])
    for col, sample in zip((p1, p2, p3), SAMPLE_FLOWERS):
        with col:
            st.button(sample["label"], on_click=apply_preset, args=(sample,), width="stretch")
    with p4:
        st.button("Reset", on_click=reset_inputs, width="stretch")

    st.write("")
    form_col, result_col = st.columns([1, 1.2])

    with form_col:
        with st.form("iris_prediction_form", border=True):
            st.markdown("#### Flower Measurements")
            sepal_length = st.number_input(
                "Sepal Length (cm)", min_value=0.0, max_value=30.0, step=0.1, format="%.2f", key="sl",
                help=f"Observed dataset range: {feature_ranges['SepalLengthCm'][0]:.1f}–{feature_ranges['SepalLengthCm'][1]:.1f} cm",
            )
            sepal_width = st.number_input(
                "Sepal Width (cm)", min_value=0.0, max_value=30.0, step=0.1, format="%.2f", key="sw",
                help=f"Observed dataset range: {feature_ranges['SepalWidthCm'][0]:.1f}–{feature_ranges['SepalWidthCm'][1]:.1f} cm",
            )
            petal_length = st.number_input(
                "Petal Length (cm)", min_value=0.0, max_value=30.0, step=0.1, format="%.2f", key="pl",
                help=f"Observed dataset range: {feature_ranges['PetalLengthCm'][0]:.1f}–{feature_ranges['PetalLengthCm'][1]:.1f} cm",
            )
            petal_width = st.number_input(
                "Petal Width (cm)", min_value=0.0, max_value=30.0, step=0.1, format="%.2f", key="pw",
                help=f"Observed dataset range: {feature_ranges['PetalWidthCm'][0]:.1f}–{feature_ranges['PetalWidthCm'][1]:.1f} cm",
            )
            submitted = st.form_submit_button("Predict Flower", type="primary", width="stretch")

        if submitted:
            try:
                saved_model = get_cached_model()
                pred = predict_species(
                    sepal_length=sepal_length,
                    sepal_width=sepal_width,
                    petal_length=petal_length,
                    petal_width=petal_width,
                    model=saved_model,
                    feature_ranges=feature_ranges,
                )
                st.session_state["last_prediction"] = pred
                probs_map = pred["probabilities"]
                conf_val = probs_map.get(pred["predicted_species"])
                entry = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "SepalLengthCm": round(float(sepal_length), 2),
                    "SepalWidthCm": round(float(sepal_width), 2),
                    "PetalLengthCm": round(float(petal_length), 2),
                    "PetalWidthCm": round(float(petal_width), 2),
                    "PredictedSpecies": pred["predicted_species"],
                    "Confidence": f"{conf_val:.2%}" if conf_val is not None else "N/A",
                    "OutOfRange": "Yes" if pred["range_warnings"] else "No",
                }
                for sp in SPECIES_NAMES:
                    if sp in probs_map:
                        entry[f"Prob_{sp}"] = probs_map[sp]
                st.session_state["prediction_history"].insert(0, entry)
            except ValueError as exc:
                st.error(f"Invalid input: {exc}")

        info = get_model_info(get_cached_model(), DEFAULT_MODEL_PATH)
        with st.expander("Model Information", expanded=False):
            st.write(f"**Model File:** `models/{info['model_file']}` ({info['file_size_kb']} KB)")
            st.write(f"**Pipeline:** `{' -> '.join(info['pipeline_steps'])}`")
            st.write(f"**Estimator:** `{info['estimator_label']}`")
            st.write(f"**Selection Basis:** 5-fold training CV (no test-set leakage)")

    with result_col:
        prediction = st.session_state.get("last_prediction")
        if prediction is None:
            st.markdown(
                """
                <div class="info-card" style="text-align:center;padding:3.2rem 1.5rem;min-height:360px;display:flex;flex-direction:column;justify-content:center;">
                    <div class="eyebrow">Awaiting Input</div>
                    <h3 style="color:#1E1B4B;margin:0.2rem 0 0.45rem 0;font-size:1.15rem;">Ready to Classify</h3>
                    <p style="color:#64748B;font-size:0.89rem;max-width:340px;margin:0 auto;line-height:1.55;">
                        Enter four flower measurements on the left (or select a preset) and click
                        <strong>Predict Flower</strong> to view the predicted species, probabilities,
                        illustration, and feature comparison.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            species = prediction["predicted_species"]
            probs = prediction["probabilities"]
            conf = probs.get(species)
            conf_html = f"Confidence: <strong>{conf:.2%}</strong>" if conf is not None else ""

            if prediction["range_warnings"]:
                for warning in prediction["range_warnings"]:
                    st.warning(warning)

            st.markdown(
                f"""
                <div class="prediction-banner">
                    <div class="pred-label">Predicted Iris Species</div>
                    <div class="pred-species">{species}</div>
                    <div class="pred-conf">{conf_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            img_col, txt_col = st.columns([0.95, 1.35])
            with img_col:
                img_path = SPECIES_IMAGE_FILES.get(species)
                if img_path and img_path.exists():
                    st.image(str(img_path), caption=species, width="stretch")
            with txt_col:
                st.markdown("**Explanation**")
                st.write(build_prediction_explanation(prediction["input_measurements"], species, iris_df))
                input_tbl = pd.DataFrame(
                    {
                        "Measurement": [FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
                        "Input Value": [f"{prediction['input_measurements'][c]:.2f} cm" for c in FEATURE_COLUMNS],
                    }
                )
                st.dataframe(input_tbl, width="stretch", hide_index=True)

            if probs:
                prob_df = pd.DataFrame(
                    {"Species": list(probs.keys()), "Probability": list(probs.values())}
                ).sort_values("Probability", ascending=True)
                fig_prob = px.bar(
                    prob_df,
                    x="Probability",
                    y="Species",
                    orientation="h",
                    color="Species",
                    text=prob_df["Probability"].map(lambda v: f"{v:.2%}"),
                    color_discrete_map=SPECIES_COLORS,
                )
                fig_prob.update_traces(textposition="outside")
                fig_prob.update_layout(xaxis_range=[0, 1.18], xaxis_title="Probability", yaxis_title="")
                st.plotly_chart(
                    style_plotly(fig_prob, title="Class Probabilities", height=235, show_legend=False),
                    width="stretch",
                )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.write("")
        st.markdown('<div class="eyebrow">Session History</div>', unsafe_allow_html=True)
        hist_df = pd.DataFrame(history)
        hc1, hc2, hc3 = st.columns([1.4, 1, 2.6])
        with hc1:
            st.download_button(
                label="Download Prediction Report (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="iris_prediction_report.csv",
                mime="text/csv",
                width="stretch",
            )
        with hc2:
            if st.button("Clear History", width="stretch"):
                st.session_state["prediction_history"] = []
                st.rerun()
        st.dataframe(hist_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 7: About Project
# ---------------------------------------------------------------------------
elif active_page == "About Project":
    render_page_header(
        "Documentation",
        "About This Project",
        "Architecture, dataset specification, algorithms, and workflow for CodeAlpha Data Science Task 1.",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="info-card" style="min-height:245px;">
                <div class="eyebrow">Overview</div>
                <h3 style="margin:0 0 0.45rem 0;font-size:1.08rem;color:#1E1B4B;">Problem Statement &amp; Goals</h3>
                <p style="color:#475569;font-size:0.89rem;line-height:1.6;">
                    Manual classification of Iris species from sepal and petal measurements is error-prone
                    where <em>Iris-versicolor</em> and <em>Iris-virginica</em> overlap. This application
                    delivers a reproducible ML pipeline paired with an interactive Streamlit dashboard.
                </p>
                <ul style="color:#475569;font-size:0.87rem;line-height:1.65;padding-left:1.15rem;margin-bottom:0;">
                    <li>Load only the original untouched <code>dataset/Iris.csv</code>.</li>
                    <li>Explore distributions, duplicate counts, and feature correlations.</li>
                    <li>Train, compare, and persist the best pipeline cleanly with Joblib.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="info-card" style="min-height:245px;">
                <div class="eyebrow">Metadata</div>
                <h3 style="margin:0 0 0.45rem 0;font-size:1.08rem;color:#1E1B4B;">Internship &amp; Technical Stack</h3>
                <ul style="color:#475569;font-size:0.88rem;line-height:1.72;padding-left:1.15rem;margin-bottom:0.65rem;">
                    <li><strong>Program:</strong> CodeAlpha Data Science Internship</li>
                    <li><strong>Task:</strong> Task 1 – Iris Flower Classification</li>
                    <li><strong>Dataset:</strong> <code>dataset/Iris.csv</code> (150 × 6, <code>Id</code> excluded from ML)</li>
                    <li><strong>Classes:</strong> Iris-setosa, Iris-versicolor, Iris-virginica</li>
                </ul>
                <div style="font-size:0.82rem;color:#4F46E5;font-weight:600;">
                    Python 3 · Streamlit · Plotly · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib · Pytest
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="info-card">
            <div class="eyebrow">Architecture</div>
            <h3 style="margin:0 0 0.45rem 0;font-size:1.08rem;color:#1E1B4B;">Modular Workflow &amp; Separation of Concerns</h3>
            <p style="color:#475569;font-size:0.89rem;line-height:1.6;margin-bottom:0;">
                All machine learning logic lives inside reusable Python modules under <code>src/</code>
                (<code>data_preprocessing.py</code>, <code>eda.py</code>, <code>train_model.py</code>,
                <code>evaluate_model.py</code>, <code>predict.py</code>), while <code>app.py</code> handles
                only the Streamlit presentation layer and <code>main.py</code> provides a terminal menu.
                Automated checks live in <code>tests/test_model.py</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="eyebrow">Summary</div>
            <h3 style="margin:0 0 0.4rem 0;font-size:1.08rem;color:#1E1B4B;">Conclusion</h3>
            <p style="color:#475569;font-size:0.89rem;line-height:1.6;margin-bottom:0;">
                Every metric, chart, duplicate count, and prediction displayed in this dashboard is computed
                live from the original CodeAlpha <code>dataset/Iris.csv</code> and persisted Scikit-learn
                pipeline—delivering a reliable, portfolio-ready Data Science application.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
