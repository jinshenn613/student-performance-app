import html
import json
import math
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st
import streamlit.components.v1 as components
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="GradeScope | 4-Technique Student Analytics",
    page_icon="🎓",
    layout="wide",
)

# =========================================================
# 2. HIGH-CONTRAST INDIGO THEME & INTERACTIVE HOVER EFFECTS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(950px 520px at 8% -8%, rgba(99, 102, 241, 0.16) 0%, rgba(99, 102, 241, 0) 60%),
            radial-gradient(850px 480px at 95% 4%, rgba(16, 185, 129, 0.10) 0%, rgba(16, 185, 129, 0) 58%),
            linear-gradient(180deg, #F4F7FF 0%, #EFF3FB 48%, #E9EEF8 100%);
        color: #0F172A;
    }

    .main .block-container {
        padding-top: 1.3rem;
        padding-bottom: 3rem;
        max-width: 1340px;
    }

    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] span,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #1E293B;
    }

    /* ---------- Solid Elevated 3D Panels ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #CBD5E1 !important;
        border-bottom: 4px solid #94A3B8 !important;
        border-radius: 14px !important;
        padding: 12px 14px;
        box-shadow: 0 10px 24px -6px rgba(15, 23, 42, 0.10) !important;
    }

    /* ---------- 3D Hero Banner ---------- */
    .top-banner {
        position: relative;
        overflow: hidden;
        animation: slideFadeIn 0.75s cubic-bezier(0.22, 1, 0.36, 1) forwards;
        background:
            radial-gradient(110% 140% at 96% 0%, rgba(251, 191, 36, 0.30) 0%, rgba(251, 191, 36, 0) 46%),
            radial-gradient(80% 100% at 10% 100%, rgba(56, 189, 248, 0.22) 0%, rgba(56, 189, 248, 0) 50%),
            linear-gradient(135deg, #1E1B4B 0%, #3730A3 48%, #4F46E5 100%);
        color: #FFFFFF;
        padding: 26px 30px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.26);
        border-bottom: 5px solid #1E1B4B;
        margin-bottom: 14px;
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.35),
            0 20px 40px -10px rgba(30, 27, 75, 0.42),
            0 8px 16px rgba(49, 46, 129, 0.22);
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.25s ease;
    }
    .top-banner:hover {
        transform: translateY(-2px);
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.42),
            0 24px 46px -10px rgba(30, 27, 75, 0.48),
            0 10px 20px rgba(49, 46, 129, 0.26);
    }
    @keyframes slideFadeIn {
        from { opacity: 0; transform: translateY(-10px) scale(0.99); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    .top-banner::after {
        content: "";
        position: absolute;
        inset: 0;
        background-image: radial-gradient(rgba(255,255,255,0.12) 1px, transparent 1px);
        background-size: 18px 18px;
        opacity: 0.48;
        pointer-events: none;
    }
    .top-banner h1 {
        position: relative;
        font-family: 'Sora', 'Inter', sans-serif;
        font-size: 26px;
        font-weight: 800;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
        color: #FFFFFF !important;
        text-shadow: 0 2px 10px rgba(15, 23, 42, 0.35);
    }
    .top-banner p {
        position: relative;
        color: #E0E7FF !important;
        font-size: 14px;
        margin: 0;
        max-width: 860px;
    }

    .pill-row { display: flex; gap: 10px; flex-wrap: wrap; }
    .live-pill {
        background: linear-gradient(180deg, rgba(16, 185, 129, 0.34) 0%, rgba(5, 150, 105, 0.28) 100%);
        color: #ECFDF5 !important;
        border: 1px solid rgba(110, 231, 183, 0.75);
        border-bottom: 2.5px solid rgba(6, 95, 70, 0.75);
        font-size: 12px;
        font-weight: 700;
        padding: 5px 13px;
        border-radius: 999px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 4px 10px rgba(0, 0, 0, 0.22);
    }
    .model-pill {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.24) 0%, rgba(255, 255, 255, 0.12) 100%);
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.42);
        border-bottom: 2.5px solid rgba(30, 27, 75, 0.45);
        font-size: 12px;
        font-weight: 700;
        padding: 5px 13px;
        border-radius: 999px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 4px 10px rgba(0, 0, 0, 0.20);
    }

    /* ---------- Navigation Label ---------- */
    .nav-label {
        font-family: 'Sora', sans-serif;
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #4338CA !important;
        margin: 4px 0 8px 2px;
    }

    /* ---------- 3D Tactile Primary Buttons ---------- */
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(180deg, #6366F1 0%, #4338CA 72%, #3730A3 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #4F46E5 !important;
        border-bottom: 4px solid #1E1B4B !important;
        border-radius: 13px !important;
        font-weight: 700 !important;
        min-height: 44px !important;
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.38),
            0 8px 18px rgba(49, 46, 129, 0.28) !important;
        transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.16s ease, border-bottom-width 0.12s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(180deg, #6D70F5 0%, #4F46E5 70%, #3730A3 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.45),
            0 12px 24px rgba(49, 46, 129, 0.38) !important;
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(2px) !important;
        border-bottom-width: 2px !important;
        box-shadow: 0 3px 8px rgba(30, 27, 75, 0.28) !important;
    }
    div.stButton > button[kind="primary"] p { color: #FFFFFF !important; }

    /* ---------- 3D Tactile Secondary & Download Buttons ---------- */
    div.stButton > button[kind="secondary"],
    div.stButton > button[data-testid="stBaseButton-secondary"],
    div.stDownloadButton > button {
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%) !important;
        color: #1E293B !important;
        border: 1.5px solid #CBD5E1 !important;
        border-bottom: 4px solid #94A3B8 !important;
        border-radius: 13px !important;
        font-weight: 700 !important;
        min-height: 44px !important;
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.98),
            0 6px 14px rgba(15, 23, 42, 0.08) !important;
        transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.16s ease, border-color 0.16s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover,
    div.stDownloadButton > button:hover {
        background: linear-gradient(180deg, #FFFFFF 0%, #EEF2FF 100%) !important;
        border-color: #6366F1 !important;
        border-bottom-color: #4338CA !important;
        transform: translateY(-2px) !important;
        box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.98),
            0 10px 20px rgba(67, 56, 202, 0.18) !important;
    }
    div.stButton > button[kind="secondary"]:active,
    div.stDownloadButton > button:active {
        transform: translateY(2px) !important;
        border-bottom-width: 2px !important;
        box-shadow: 0 3px 6px rgba(15, 23, 42, 0.10) !important;
    }
    div.stButton > button[kind="secondary"] p,
    div.stDownloadButton > button p { color: #1E293B !important; }
    div.stButton > button[kind="secondary"]:hover p,
    div.stDownloadButton > button:hover p { color: #312E81 !important; }

    /* ---------- 3D Beveled Dropdowns ---------- */
    div[data-baseweb="select"] > div {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%) !important;
        border: 1.5px solid #C7D2FE !important;
        border-bottom: 3px solid #A5B4FC !important;
        border-radius: 11px !important;
        cursor: pointer !important;
        box-shadow: inset 0 1px 0 #FFFFFF, 0 4px 10px rgba(49, 46, 129, 0.06) !important;
        transition: all 0.18s ease !important;
    }
    div[data-baseweb="select"] > div:hover {
        background: linear-gradient(180deg, #FFFFFF 0%, #EEF2FF 100%) !important;
        border-color: #6366F1 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 16px rgba(67, 56, 202, 0.16) !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #4338CA !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.22) !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] div { color: #0F172A !important; font-weight: 600 !important; }
    div[data-baseweb="select"] svg { color: #4338CA !important; fill: #4338CA !important; }

    ul[role="listbox"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #C7D2FE !important;
        border-bottom: 3px solid #A5B4FC !important;
        border-radius: 12px !important;
        box-shadow: 0 16px 32px rgba(49, 46, 129, 0.18) !important;
        padding: 6px !important;
    }
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-radius: 8px !important;
        margin: 2px 0 !important;
        padding: 8px 12px !important;
        transition: background-color 0.15s ease, padding-left 0.15s ease !important;
    }
    li[role="option"]:hover {
        background-color: #EEF2FF !important;
        color: #312E81 !important;
        font-weight: 700 !important;
        padding-left: 16px !important;
    }
    li[role="option"][aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ---------- Headings & 3D Metrics ---------- */
    .panel-heading {
        font-family: 'Sora', 'Inter', sans-serif;
        color: #0F172A !important;
        font-size: 17px;
        font-weight: 700;
        margin: 0 0 4px 0;
    }
    .panel-sub {
        color: #475569 !important;
        font-size: 13px;
        margin: 0 0 10px 0;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1.5px solid #D8E0FA;
        border-bottom: 4px solid #C7D2FE;
        border-radius: 15px;
        padding: 14px 16px;
        box-shadow: inset 0 1px 0 #FFFFFF, 0 8px 18px rgba(49, 46, 129, 0.08);
        transition: border-color 0.2s ease, transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #6366F1;
        transform: translateY(-4px);
        box-shadow: inset 0 1px 0 #FFFFFF, 0 14px 26px rgba(67, 56, 202, 0.16);
    }
    [data-testid="stMetricLabel"] p { color: #4338CA !important; font-weight: 600 !important; }
    [data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 800 !important; }

    /* ---------- Tabs ---------- */
    /* ---------- 3D Tactile Sliders ---------- */
    div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background: radial-gradient(circle at 32% 30%, #A5B4FC 0%, #4F46E5 55%, #312E81 100%) !important;
        border: 2px solid #FFFFFF !important;
        box-shadow: 0 4px 10px rgba(49, 46, 129, 0.38), inset 0 1px 2px rgba(255, 255, 255, 0.7) !important;
        width: 20px !important;
        height: 20px !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    div[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"]:hover {
        transform: scale(1.18) !important;
        box-shadow: 0 6px 14px rgba(67, 56, 202, 0.48), 0 0 0 4px rgba(99, 102, 241, 0.18) !important;
    }

    /* ---------- 3D Tabs ---------- */
    button[data-baseweb="tab"] {
        color: #334155 !important;
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%) !important;
        border: 1px solid #CBD5E1 !important;
        border-bottom: 3px solid #94A3B8 !important;
        border-radius: 12px 12px 0 0 !important;
        padding: 9px 18px !important;
        margin-right: 6px !important;
        font-weight: 700 !important;
        transition: transform 0.16s ease, box-shadow 0.16s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background: linear-gradient(180deg, #FFFFFF 0%, #EEF2FF 100%) !important;
        color: #312E81 !important;
        border-color: #818CF8 !important;
        transform: translateY(-2px) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(180deg, #6366F1 0%, #4338CA 100%) !important;
        color: #FFFFFF !important;
        border-color: #4338CA !important;
        border-bottom: 3px solid #1E1B4B !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 6px 14px rgba(49, 46, 129, 0.25) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; }

    /* ---------- 3D Info Strips, Cards & Verdict Boxes ---------- */
    .signal-strip {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1.5px solid #D8E0FA;
        border-left: 5px solid #4338CA;
        border-bottom: 3px solid #C7D2FE;
        padding: 11px 15px;
        border-radius: 12px;
        font-size: 13px;
        color: #0F172A;
        margin-top: 10px;
        box-shadow: inset 0 1px 0 #FFFFFF, 0 8px 18px rgba(49, 46, 129, 0.08);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .signal-strip:hover {
        transform: translateY(-2px);
        box-shadow: inset 0 1px 0 #FFFFFF, 0 12px 24px rgba(49, 46, 129, 0.12);
    }
    .chart-explain {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1.5px solid #D8E0FA;
        border-left: 5px solid #6366F1;
        border-bottom: 3px solid #C7D2FE;
        border-radius: 12px;
        padding: 12px 15px;
        margin-top: 8px;
        margin-bottom: 12px;
        font-size: 13px;
        line-height: 1.55;
        color: #1E293B;
        box-shadow: inset 0 1px 0 #FFFFFF, 0 8px 18px rgba(49, 46, 129, 0.07);
    }
    .chart-explain .exp-title {
        font-weight: 700;
        color: #312E81;
        margin-bottom: 3px;
    }
    .cluster-box {
        border-radius: 14px;
        padding: 13px 16px;
        margin-top: 10px;
        font-size: 13px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8), 0 8px 18px rgba(15, 23, 42, 0.08);
    }
    .verdict-box {
        background: linear-gradient(135deg, #EEF2FF 0%, #ECFDF5 100%);
        border: 1.5px solid #A5B4FC;
        border-left: 6px solid #4338CA;
        border-bottom: 4px solid #818CF8;
        border-radius: 15px;
        padding: 16px 18px;
        margin-top: 10px;
        margin-bottom: 14px;
        box-shadow: inset 0 1.5px 0 rgba(255, 255, 255, 0.9), 0 12px 26px rgba(49, 46, 129, 0.11);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .verdict-box:hover {
        transform: translateY(-2px);
        box-shadow: inset 0 1.5px 0 rgba(255, 255, 255, 0.9), 0 16px 32px rgba(49, 46, 129, 0.15);
    }
    .case-card, .metric-3d-card {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
        border: 1.5px solid #D8E0FA;
        border-bottom: 4px solid #C7D2FE;
        border-radius: 15px;
        padding: 15px 17px;
        margin-bottom: 10px;
        box-shadow: inset 0 1.5px 0 #FFFFFF, 0 10px 22px -6px rgba(49, 46, 129, 0.10);
        transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease, border-color 0.2s ease;
    }
    .case-card:hover, .metric-3d-card:hover {
        transform: translateY(-4px);
        border-color: #6366F1;
        box-shadow: inset 0 1.5px 0 #FFFFFF, 0 18px 32px -8px rgba(67, 56, 202, 0.20);
    }
    .badge-ok {
        display: inline-block; background: linear-gradient(180deg, #ECFDF5 0%, #D1FAE5 100%); color: #047857;
        border: 1px solid #6EE7B7; border-bottom: 2px solid #34D399; font-size: 12px; font-weight: 700;
        padding: 3px 11px; border-radius: 999px; box-shadow: 0 2px 6px rgba(5, 150, 105, 0.14);
    }
    .badge-partial {
        display: inline-block; background: linear-gradient(180deg, #FEF3C7 0%, #FDE68A 100%); color: #B45309;
        border: 1px solid #FCD34D; border-bottom: 2px solid #F59E0B; font-size: 12px; font-weight: 700;
        padding: 3px 11px; border-radius: 999px; box-shadow: 0 2px 6px rgba(217, 119, 6, 0.14);
    }
    .badge-miss {
        display: inline-block; background: linear-gradient(180deg, #FEF2F2 0%, #FEE2E2 100%); color: #B91C1C;
        border: 1px solid #FCA5A5; border-bottom: 2px solid #F87171; font-size: 12px; font-weight: 700;
        padding: 3px 11px; border-radius: 999px; box-shadow: 0 2px 6px rgba(220, 38, 38, 0.14);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 3. PROJECT FILE PATHS & FEATURE METADATA
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "student-por.csv"

PASS_MARK = 10.0
MAX_MARK = 20.0
GRADE_TARGETS = ["G1", "G2", "G3"]
GRADE_COLORS = {"G1": "#6366F1", "G2": "#2563EB", "G3": "#059669"}
TIER_ORDER = ["High-Performing Group", "Moderate Group", "At-Risk / Support Group"]


def grade_to_tier(score: float) -> str:
    if score < PASS_MARK:
        return "At-Risk / Support Group"
    if score < 13.0:
        return "Moderate Group"
    return "High-Performing Group"


NAV_PAGES = [
    ("EDA & Descriptive", "🔍 Descriptive Analytics & EDA"),
    ("4 Techniques", "📊 All 4 Techniques"),
    ("Comparison & Cases", "🏆 Comparison & Cases"),
    ("Statistical Inferential", "🧪 Statistical Inferential"),
]

TECHNIQUE_NAV = [
    ("Linear Regression", "📐 Linear Regression"),
    ("K-Nearest Neighbour (KNN)", "🎯 K-Nearest Neighbour (KNN)"),
    ("Support Vector Machine (SVM)", "⚡ Support Vector Machine (SVM)"),
    ("Bayes Classification", "🎲 Bayes Classification"),
]

CASE_NAV = [
    ("all_cases", "📊 All 4 Cases Summary"),
    ("case_1", "🌟 Case 1: High-Achiever"),
    ("case_2", "⚖️ Case 2: Moderate Student"),
    ("case_3", "🚨 Case 3: At-Risk Student"),
    ("case_4", "🎉 Case 4: Alcohol & Outings"),
]

# 4 Real-World Student Case Scenarios for Hypothesis Testing Across All 4 Techniques
STUDENT_CASES = [
    {
        "id": "case_1",
        "short_name": "Case 1: High-Achiever",
        "title": "Case 1 — Academically Driven, High-Support Student",
        "story": (
            "A disciplined student aiming for university who studies over 10 hours per week (Level 4), "
            "has zero prior failures, almost perfect attendance (1 absence), minimal alcohol intake, "
            "balanced social life, and university-educated parents."
        ),
        "h0": "High weekly study effort (≥ 5 hrs/wk) and zero prior failures yield a mean G1–G3 grade no higher than the remaining cohort (μ_high ≤ μ_rest).",
        "h1": "High weekly study effort and zero failures significantly raise mean G1–G3 grades above the remaining cohort (μ_high > μ_rest), with Case 1 predicted ≥ 13.00/20 and classified into the High-Performing Group by Bayes Classification.",
        "expected_min": 13.0,
        "expected_max": 20.0,
        "expected_tier": "High-Performing Group",
        "overrides": {
            "studytime": 4, "failures": 0, "higher": "yes", "absences": 1,
            "schoolsup": "no", "Dalc": 1, "Walc": 1, "goout": 2,
            "famrel": 5, "Medu": 4, "Fedu": 4, "internet": "yes", "address": "U",
        },
    },
    {
        "id": "case_2",
        "short_name": "Case 2: Moderate Student",
        "title": "Case 2 — Average Student with Balanced Study & Social Life",
        "story": (
            "A typical mid-cohort student who studies 2–5 hours per week (Level 2), has zero past failures, "
            "4 absences across the term, average social outings, light weekend alcohol use, "
            "moderate parental education, and plans to pursue higher education."
        ),
        "h0": "Moderate weekly study (2–5 hrs/wk) and average absences (2–6) show no statistically significant difference in mean G1–G3 grades from the overall cohort average (μ_mod = 11.63/20).",
        "h1": "Moderate weekly study and average absences produce a mean G1–G3 grade that differs significantly from the cohort average (μ_mod ≠ 11.63/20).",
        "expected_min": 10.0,
        "expected_max": 13.5,
        "expected_tier": "Moderate Group",
        "overrides": {
            "studytime": 2, "failures": 0, "higher": "yes", "absences": 4,
            "schoolsup": "no", "Dalc": 1, "Walc": 2, "goout": 3,
            "famrel": 4, "Medu": 2, "Fedu": 2, "internet": "yes", "address": "U",
        },
    },
    {
        "id": "case_3",
        "short_name": "Case 3: At-Risk Student",
        "title": "Case 3 — Disengaged, High-Risk Student with Prior Failures",
        "story": (
            "A struggling student with 2 prior class failures, 16 absences, under 2 hours of weekly study (Level 1), "
            "no plan for higher education, frequent outings with friends (Level 5), and elevated workday/weekend "
            "alcohol consumption despite receiving extra school support."
        ),
        "h0": "Students with prior failures paired with low study effort or high absences still maintain at least the passing threshold across G1–G3 (μ_risk ≥ 10.0/20).",
        "h1": "Prior failures paired with low study effort or high absences significantly reduce mean G1–G3 grades below the passing threshold (μ_risk < 10.0/20), placing Case 3 in the At-Risk Group.",
        "expected_min": 0.0,
        "expected_max": 9.99,
        "expected_tier": "At-Risk / Support Group",
        "overrides": {
            "studytime": 1, "failures": 2, "higher": "no", "absences": 16,
            "schoolsup": "yes", "Dalc": 3, "Walc": 4, "goout": 5,
            "famrel": 2, "Medu": 2, "Fedu": 1, "internet": "no", "address": "R",
        },
    },
    {
        "id": "case_4",
        "short_name": "Case 4: Alcohol & Outings",
        "title": "Case 4 — Frequent Outings & Heavy Alcohol Use (Zero Failures)",
        "story": (
            "A student with zero prior class failures and moderate attendance (6 absences), "
            "but heavy weekend/workday alcohol use (Walc = 5, Dalc = 3), very frequent outings with friends (Level 5), "
            "and under 2 hours of weekly study (Level 1)."
        ),
        "h0": "Frequent social outings and heavy alcohol use do not lower mean G1–G3 grades compared with light-alcohol peers (μ_heavy ≥ μ_light).",
        "h1": "Frequent outings and heavy alcohol use significantly reduce mean G1–G3 grades below light-alcohol peers (μ_heavy < μ_light), compressing scores to the borderline Moderate range (10.00–12.50/20).",
        "expected_min": 10.0,
        "expected_max": 12.5,
        "expected_tier": "Moderate Group",
        "overrides": {
            "studytime": 1, "failures": 0, "higher": "yes", "absences": 6,
            "Dalc": 3, "Walc": 5, "goout": 5, "freetime": 4,
        },
    },
]

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Address Type",
    "famsize": "Family Size", "Pstatus": "Parents' Status",
    "Medu": "Mother's Education (0–4)", "Fedu": "Father's Education (0–4)",
    "Mjob": "Mother's Job", "Fjob": "Father's Job", "guardian": "Guardian",
    "famsup": "Family Support", "famrel": "Family Quality (1–5)", "reason": "Choice Reason",
    "traveltime": "Commute Time (1–4)", "studytime": "Weekly Study (1–4)",
    "failures": "Past Failures", "schoolsup": "School Support", "paid": "Paid Extra Classes",
    "higher": "Higher Ed Goal", "nursery": "Nursery School", "activities": "Activities",
    "internet": "Home Internet", "romantic": "Romantic", "freetime": "Free Time (1–5)",
    "goout": "Going Out (1–5)", "Dalc": "Workday Alcohol (1–5)", "Walc": "Weekend Alcohol (1–5)",
    "health": "Health (1–5)", "absences": "Absences",
    "G1": "Term 1 Grade (G1)", "G2": "Term 2 Grade (G2)", "G3": "Final Grade (G3)",
}

# =========================================================
# 4. METRICS, DATA LOADING, 4-TECHNIQUE ENGINE & COMPONENTS
# =========================================================
def calc_mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error (%) computed on non-zero actual grades."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0)


def calc_directional_accuracy(y_true, y_pred, ref_mean: float) -> float:
    """Percentage of test predictions correctly above/below the training mean."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_t >= ref_mean) == (y_p >= ref_mean)) * 100.0)


@st.cache_data
def load_dataset(path: Path, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, sep=";").drop_duplicates().reset_index(drop=True)


@st.cache_resource
def build_all_four_techniques(df_source: pd.DataFrame):
    X_all = df_source.drop(columns=GRADE_TARGETS)
    Y_all = df_source[GRADE_TARGETS]

    num_feats = X_all.select_dtypes(include=["number"]).columns
    cat_feats = X_all.select_dtypes(include=["object", "string", "category"]).columns

    def make_preprocessor():
        return ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_feats),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat_feats),
        ])

    X_train, X_test, Y_train, Y_test = train_test_split(X_all, Y_all, test_size=0.2, random_state=42)
    train_means = {t: float(Y_train[t].mean()) for t in GRADE_TARGETS}
    overall_train_mean = float(Y_train.values.mean())

    base_y_test_all = np.concatenate([Y_test[t].values for t in GRADE_TARGETS])
    base_pred_parts = []
    base_by_target = {}
    for t in GRADE_TARGETS:
        b_est = DummyRegressor(strategy="mean").fit(X_train, Y_train[t])
        b_pred = b_est.predict(X_test)
        base_pred_parts.append(b_pred)
        base_by_target[t] = {
            "mae": float(mean_absolute_error(Y_test[t], b_pred)),
            "rmse": float(np.sqrt(mean_squared_error(Y_test[t], b_pred))),
            "mape": calc_mape(Y_test[t], b_pred),
            "da": calc_directional_accuracy(Y_test[t], b_pred, train_means[t]),
        }
    baseline_pred_all = np.concatenate(base_pred_parts)
    baseline_mae = float(mean_absolute_error(base_y_test_all, baseline_pred_all))
    baseline_rmse = float(np.sqrt(mean_squared_error(base_y_test_all, baseline_pred_all)))
    baseline_mape = calc_mape(base_y_test_all, baseline_pred_all)
    baseline_da = calc_directional_accuracy(base_y_test_all, baseline_pred_all, overall_train_mean)

    def make_estimator(model_name: str):
        if model_name == "Linear Regression":
            return LinearRegression()
        if model_name == "K-Nearest Neighbour (KNN)":
            return KNeighborsRegressor(n_neighbors=5, weights="distance")
        return SVR(kernel="rbf", C=1.0, epsilon=0.1)

    model_names = [
        "Linear Regression",
        "K-Nearest Neighbour (KNN)",
        "Support Vector Machine (SVM)",
    ]

    reg_artifacts = {}
    for name in model_names:
        by_target = {}
        y_pred_parts = []
        for t in GRADE_TARGETS:
            pipe = Pipeline([("preprocessor", make_preprocessor()), ("regressor", make_estimator(name))])
            pipe.fit(X_train, Y_train[t])
            y_pred_t = np.clip(pipe.predict(X_test), 0.0, MAX_MARK)
            y_pred_parts.append(y_pred_t)
            by_target[t] = {
                "pipeline": pipe,
                "test_mae": float(mean_absolute_error(Y_test[t], y_pred_t)),
                "test_rmse": float(np.sqrt(mean_squared_error(Y_test[t], y_pred_t))),
                "test_r2": float(r2_score(Y_test[t], y_pred_t)),
                "test_mape": calc_mape(Y_test[t], y_pred_t),
                "test_da": calc_directional_accuracy(Y_test[t], y_pred_t, train_means[t]),
                "y_test": Y_test[t].values,
                "y_pred_test": y_pred_t,
            }

        all_y_pred = np.concatenate(y_pred_parts)
        reg_artifacts[name] = {
            "by_target": by_target,
            "test_mae": float(mean_absolute_error(base_y_test_all, all_y_pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(base_y_test_all, all_y_pred))),
            "test_r2": float(r2_score(base_y_test_all, all_y_pred)),
            "test_mape": calc_mape(base_y_test_all, all_y_pred),
            "test_da": calc_directional_accuracy(base_y_test_all, all_y_pred, overall_train_mean),
            "baseline_mae": baseline_mae,
            "baseline_rmse": baseline_rmse,
            "baseline_mape": baseline_mape,
            "baseline_da": baseline_da,
        }

    # Multi-metric composite ranking across all 3 grade targets (G1, G2, G3)
    rank_df = pd.DataFrame([
        {
            "Model": n,
            "test_mae": a["test_mae"],
            "test_rmse": a["test_rmse"],
            "test_mape": a["test_mape"],
            "test_r2": a["test_r2"],
            "test_da": a["test_da"],
        }
        for n, a in reg_artifacts.items()
    ])
    rank_df["avg_rank"] = (
        rank_df["test_mae"].rank(ascending=True)
        + rank_df["test_rmse"].rank(ascending=True)
        + rank_df["test_mape"].rank(ascending=True)
        + rank_df["test_r2"].rank(ascending=False)
        + rank_df["test_da"].rank(ascending=False)
    ) / 5.0
    rank_df = rank_df.sort_values(["avg_rank", "test_mae"]).reset_index(drop=True)

    for _, r in rank_df.iterrows():
        reg_artifacts[r["Model"]]["avg_rank"] = float(r["avg_rank"])
    best_name = str(rank_df.loc[0, "Model"])

    # KNN-specific diagnostic: k sensitivity curve on Hold-Out Test MAE across G1, G2, G3 & Overall
    knn_k_rows = []
    for k_val in range(1, 16, 2):
        per_t_maes = []
        for t in GRADE_TARGETS:
            k_pipe = Pipeline([
                ("preprocessor", make_preprocessor()),
                ("regressor", KNeighborsRegressor(n_neighbors=k_val, weights="distance")),
            ])
            k_pipe.fit(X_train, Y_train[t])
            k_pred = np.clip(k_pipe.predict(X_test), 0.0, MAX_MARK)
            t_mae = float(mean_absolute_error(Y_test[t], k_pred))
            per_t_maes.append(t_mae)
            knn_k_rows.append({
                "k": k_val,
                "Target": t,
                "Test_MAE": t_mae,
                "Selected": "Current (k=5)" if k_val == 5 else "Other k",
            })
        knn_k_rows.append({
            "k": k_val,
            "Target": "Overall (G1–G3)",
            "Test_MAE": float(np.mean(per_t_maes)),
            "Selected": "Current (k=5)" if k_val == 5 else "Other k",
        })
    knn_k_df = pd.DataFrame(knn_k_rows)

    # Technique 4: Gaussian Naive Bayes Classification across G1, G2, G3 & Overall Tier
    nb_by_target = {}
    nb_pred_parts = []
    for t in GRADE_TARGETS:
        y_tr_cls = Y_train[t].map(grade_to_tier)
        y_te_cls = Y_test[t].map(grade_to_tier)
        nb_pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", GaussianNB(var_smoothing=0.05)),
        ])
        nb_pipe.fit(X_train, y_tr_cls)
        pred_cls_te = nb_pipe.predict(X_test)
        probs_te = nb_pipe.predict_proba(X_test)
        cls_names = list(nb_pipe.classes_)
        cls_means_map = Y_train[t].groupby(y_tr_cls).mean().to_dict()
        mean_vec = np.array([cls_means_map.get(c, train_means[t]) for c in cls_names], dtype=float)
        nb_exp_te = np.clip(probs_te @ mean_vec, 0.0, MAX_MARK)
        nb_pred_parts.append(nb_exp_te)
        nb_by_target[t] = {
            "pipeline": nb_pipe,
            "class_means": cls_means_map,
            "classes": cls_names,
            "test_acc": float(accuracy_score(y_te_cls, pred_cls_te) * 100.0),
            "test_f1": float(f1_score(y_te_cls, pred_cls_te, average="weighted")),
            "test_mae": float(mean_absolute_error(Y_test[t], nb_exp_te)),
            "test_rmse": float(np.sqrt(mean_squared_error(Y_test[t], nb_exp_te))),
            "test_r2": float(r2_score(Y_test[t], nb_exp_te)),
            "test_mape": calc_mape(Y_test[t], nb_exp_te),
            "test_da": calc_directional_accuracy(Y_test[t], nb_exp_te, train_means[t]),
        }

    overall_tr_tier = Y_train.mean(axis=1).map(grade_to_tier)
    overall_te_tier = Y_test.mean(axis=1).map(grade_to_tier)
    nb_overall_pipe = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", GaussianNB(var_smoothing=0.05)),
    ])
    nb_overall_pipe.fit(X_train, overall_tr_tier)
    overall_pred_te = nb_overall_pipe.predict(X_test)
    bayes_overall_acc = float(accuracy_score(overall_te_tier, overall_pred_te) * 100.0)
    bayes_overall_f1 = float(f1_score(overall_te_tier, overall_pred_te, average="weighted"))

    cm_mat = confusion_matrix(overall_te_tier, overall_pred_te, labels=TIER_ORDER)
    cm_rows = []
    for r_i, act_t in enumerate(TIER_ORDER):
        row_tot = max(int(cm_mat[r_i].sum()), 1)
        for c_i, pred_t in enumerate(TIER_ORDER):
            cnt = int(cm_mat[r_i, c_i])
            cm_rows.append({
                "Actual Tier": act_t,
                "Predicted Tier": pred_t,
                "Count": cnt,
                "Row Share (%)": round((cnt / row_tot) * 100.0, 2),
                "Cell Label": f"{cnt} ({(cnt / row_tot) * 100.0:.2f}%)",
            })
    bayes_cm_df = pd.DataFrame(cm_rows)

    nb_pred_all = np.concatenate(nb_pred_parts)
    bayes_metrics = {
        "by_target": nb_by_target,
        "overall_pipeline": nb_overall_pipe,
        "overall_class_means": Y_train.mean(axis=1).groupby(overall_tr_tier).mean().to_dict(),
        "test_acc": bayes_overall_acc,
        "test_f1": bayes_overall_f1,
        "avg_target_acc": float(np.mean([nb_by_target[t]["test_acc"] for t in GRADE_TARGETS])),
        "test_mae": float(mean_absolute_error(base_y_test_all, nb_pred_all)),
        "test_rmse": float(np.sqrt(mean_squared_error(base_y_test_all, nb_pred_all))),
        "test_r2": float(r2_score(base_y_test_all, nb_pred_all)),
        "test_mape": calc_mape(base_y_test_all, nb_pred_all),
        "test_da": calc_directional_accuracy(base_y_test_all, nb_pred_all, overall_train_mean),
    }

    bayes_df = df_source.copy()
    bayes_df["Tier"] = bayes_df[GRADE_TARGETS].mean(axis=1).map(grade_to_tier)
    bayes_df["Predicted_Tier"] = nb_overall_pipe.predict(X_all)
    bayes_summary = (
        bayes_df.groupby("Predicted_Tier")
        .agg(
            Student_Count=("G3", "count"),
            Average_G1=("G1", "mean"),
            Average_G2=("G2", "mean"),
            Average_G3=("G3", "mean"),
            Average_Absences=("absences", "mean"),
            Average_Study_Time=("studytime", "mean"),
        )
        .reindex(TIER_ORDER)
        .reset_index()
        .rename(columns={"Predicted_Tier": "Tier"})
    )
    bayes_summary["Average_Overall_Grade"] = bayes_summary[["Average_G1", "Average_G2", "Average_G3"]].mean(axis=1)

    return {
        "regressors": reg_artifacts,
        "best_model_name": best_name,
        "train_means": train_means,
        "train_mean": overall_train_mean,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_mape": baseline_mape,
        "baseline_da": baseline_da,
        "base_by_target": base_by_target,
        "cat_feats": sorted(list(cat_feats), key=len, reverse=True),
        "knn_k_df": knn_k_df,
        "X_train": X_train.reset_index(drop=True),
        "Y_train": Y_train.reset_index(drop=True),
        "bayes_metrics": bayes_metrics,
        "bayes_cm_df": bayes_cm_df,
        "bayes_summary": bayes_summary,
        "bayes_df": bayes_df,
    }


def style_altair(chart: alt.Chart, title: str = "", legend_orient: str = "bottom", show_grid: bool = True) -> alt.Chart:
    """Applies high-contrast light styling with bold centered titles and full container width to Altair charts."""
    if title:
        chart = chart.properties(
            title=alt.TitleParams(
                text=title,
                anchor="middle",
                frame="bounds",
                font="Inter",
                fontSize=16,
                fontWeight="bold",
                color="#0F172A",
                offset=14,
                limit=0,
            )
        )
    return (
        chart.properties(
            width="container",
            background="#FFFFFF",
            padding={"top": 12, "bottom": 10, "left": 10, "right": 10},
        )
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFont="Inter",
            titleFont="Inter",
            labelFontSize=12.5,
            titleFontSize=13,
            labelLimit=280,
            labelColor="#64748B" if not show_grid else "#334155",
            titleColor="#0F172A",
            grid=show_grid,
            gridColor="#E2E8F0",
            domainColor="#CBD5E1" if not show_grid else "#94A3B8",
            tickColor="#CBD5E1" if not show_grid else "#94A3B8",
            tickSize=6,
            labelPadding=8,
        )
        .configure_legend(
            labelFont="Inter",
            titleFont="Inter",
            labelFontSize=12,
            titleFontSize=12.5,
            labelColor="#1E293B",
            titleColor="#0F172A",
            orient=legend_orient,
            labelLimit=320,
            symbolSize=120,
        )
    )


def render_chart_explanation(heading: str, body_html: str):
    st.markdown(
        f"""
        <div class="chart-explain">
            <div class="exp-title">📌 {html.escape(heading)}</div>
            <div>{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scroll_gauge(
    score: float,
    max_score: float = 20.0,
    title: str = "Predicted Final Grade (G3)",
    filled_label: str = "Predicted",
    remaining_label: str = "Remaining",
    fill_color: str = "#4F6BED",
    track_color: str = "#E5E7EB",
    decimals: int = 2,
    height: int = 250,
):
    clamped = max(0.0, min(max_score, float(score)))
    ratio = clamped / max_score if max_score > 0 else 0.0

    safe_title = html.escape(title)
    safe_filled = html.escape(filled_label)
    safe_rem = html.escape(remaining_label)
    safe_fill_col = html.escape(fill_color)
    safe_track_col = html.escape(track_color)

    arc_length = math.pi * 96.0

    gauge_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap');
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: #FFFFFF;
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
          display: flex;
          align-items: center;
          justify-content: center;
          height: {height}px;
          overflow: hidden;
        }}
        .gauge-wrap {{
          width: 100%;
          max-width: 400px;
          text-align: center;
          opacity: 0;
          transform: translateY(18px) scale(0.97);
          transition: opacity 0.45s ease, transform 0.45s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .gauge-wrap.visible {{ opacity: 1; transform: translateY(0) scale(1); }}
        .gauge-title {{
          font-size: 16px;
          font-weight: 700;
          color: #0F172A;
          text-align: center;
          margin-bottom: 6px;
        }}
        svg {{ width: 100%; height: auto; max-height: 185px; display: block; margin: 0 auto; }}
        .legend {{
          display: flex; justify-content: center; align-items: center; gap: 20px;
          margin-top: 6px; font-size: 12.5px; font-weight: 600; color: #374151;
        }}
        .legend-item {{ display: inline-flex; align-items: center; gap: 7px; }}
        .swatch {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
      </style>
    </head>
    <body>
      <div id="gaugeWrap" class="gauge-wrap">
        <div class="gauge-title">{safe_title}</div>
        <svg viewBox="0 0 360 185" aria-label="{safe_title}">
          <path d="M 84 158 A 96 96 0 0 1 276 158" fill="none" stroke="{safe_track_col}" stroke-width="24" stroke-linecap="round" />
          <path id="fillArc" d="M 84 158 A 96 96 0 0 1 276 158" fill="none" stroke="{safe_fill_col}" stroke-width="24" stroke-linecap="round"
                stroke-dasharray="{arc_length:.4f}" stroke-dashoffset="{arc_length:.4f}" opacity="0" />
          <g id="pointerGroup" transform="rotate(-90 180 158)">
            <polygon points="175.8,76 184.2,76 181.0,44 179.0,44" fill="#111827" />
          </g>
          <text id="scoreText" x="180" y="138" text-anchor="middle" font-size="22" font-weight="700" fill="#1F2937">0.00/{max_score:.0f}</text>
        </svg>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:{safe_fill_col};"></span>{safe_filled}</span>
          <span class="legend-item"><span class="swatch" style="background:{safe_track_col};"></span>{safe_rem}</span>
        </div>
      </div>
      <script>
        (function() {{
          const wrap = document.getElementById("gaugeWrap");
          const fillArc = document.getElementById("fillArc");
          const pointer = document.getElementById("pointerGroup");
          const scoreText = document.getElementById("scoreText");
          const targetScore = {clamped:.6f};
          const maxScore = {max_score:.6f};
          const targetRatio = {ratio:.6f};
          const decimals = {decimals};
          const arcLen = {arc_length:.4f};
          let animId = null;
          let isShown = false;

          function renderState(r, val) {{
            fillArc.style.strokeDashoffset = (arcLen * (1 - r)).toFixed(3);
            fillArc.style.opacity = r > 0.001 ? "1" : "0";
            pointer.setAttribute("transform", "rotate(" + ((r - 0.5) * 180).toFixed(2) + " 180 158)");
            scoreText.textContent = val.toFixed(decimals) + "/" + maxScore.toFixed(0);
          }}
          function resetGauge() {{
            if (animId) cancelAnimationFrame(animId);
            isShown = false;
            wrap.classList.remove("visible");
            renderState(0, 0);
          }}
          function animateGauge() {{
            if (isShown) return;
            isShown = true;
            wrap.classList.add("visible");
            const start = performance.now();
            function step(now) {{
              const t = Math.min(1, (now - start) / 700);
              const eased = 1 - Math.pow(1 - t, 3);
              renderState(targetRatio * eased, targetScore * eased);
              if (t < 1) animId = requestAnimationFrame(step);
            }}
            animId = requestAnimationFrame(step);
          }}
          try {{
            const frameEl = window.frameElement;
            if (frameEl && window.parent && window.parent.IntersectionObserver) {{
              const observer = new window.parent.IntersectionObserver((entries) => {{
                entries.forEach((entry) => {{
                  if (entry.intersectionRatio >= 0.2) animateGauge();
                  else if (entry.intersectionRatio === 0) resetGauge();
                }});
              }}, {{ root: null, threshold: [0, 0.2] }});
              observer.observe(frameEl);
            }} else animateGauge();
          }} catch (err) {{ animateGauge(); }}
        }})();
      </script>
    </body>
    </html>
    """
    components.html(gauge_html, height=height, scrolling=False)


def build_grade_gauge_items(
    preds: dict[str, float],
    avg_accent: str = "#4F46E5",
    include_avg: bool = True,
    score_prefix: str = "",
) -> list[dict]:
    """Build live semicircular gauge specs for G1, G2, G3 (and optionally G1–G3 average)."""
    labels = {
        "G1": f"{score_prefix}G1 (Term 1)",
        "G2": f"{score_prefix}G2 (Term 2)",
        "G3": f"{score_prefix}G3 (Final)",
    }
    items: list[dict] = []
    for target in GRADE_TARGETS:
        val = float(np.clip(preds[target], 0.0, MAX_MARK))
        is_pass = val >= PASS_MARK
        items.append({
            "label": labels[target],
            "value": val,
            "max_val": MAX_MARK,
            "unit": "/ 20.00",
            "accent": GRADE_COLORS[target],
            "badge": f"PASS (≥ {PASS_MARK:.2f})" if is_pass else f"AT-RISK (< {PASS_MARK:.2f})",
            "badge_bg": "#ECFDF5" if is_pass else "#FEF2F2",
            "badge_fg": "#047857" if is_pass else "#B91C1C",
            "badge_border": "#A7F3D0" if is_pass else "#FECACA",
            "show_pass_tick": True,
        })
    if include_avg:
        avg_val = float(np.mean([float(np.clip(preds[t], 0.0, MAX_MARK)) for t in GRADE_TARGETS]))
        is_pass = avg_val >= PASS_MARK
        items.append({
            "label": "Overall Avg (G1–G3)",
            "value": avg_val,
            "max_val": MAX_MARK,
            "unit": "/ 20.00",
            "accent": avg_accent,
            "badge": f"PASS (≥ {PASS_MARK:.2f})" if is_pass else f"AT-RISK (< {PASS_MARK:.2f})",
            "badge_bg": "#ECFDF5" if is_pass else "#FEF2F2",
            "badge_fg": "#047857" if is_pass else "#B91C1C",
            "badge_border": "#A7F3D0" if is_pass else "#FECACA",
            "show_pass_tick": True,
        })
    return items


def render_technique_gauges(gauges: list[dict], height: int = 248):
    """Render a Minecraft-voxel-inspired 3D interactive row of live semicircular gauges + XP progress bar."""
    arc_len = math.pi * 48.0
    cards_html: list[str] = []
    for idx, g in enumerate(gauges):
        max_val = max(float(g.get("max_val", MAX_MARK)), 1e-6)
        val = float(np.clip(g.get("value", 0.0), 0.0, max_val))
        ratio = float(np.clip(val / max_val, 0.0, 1.0))
        target_offset = arc_len * (1.0 - ratio)
        target_deg = -90.0 + 180.0 * ratio
        xp_pct = round(ratio * 100.0, 1)
        accent = html.escape(str(g.get("accent", "#4F46E5")))
        label = html.escape(str(g.get("label", "")))
        unit = html.escape(str(g.get("unit", "")))
        badge = html.escape(str(g.get("badge", "")))
        badge_bg = html.escape(str(g.get("badge_bg", "#EEF2FF")))
        badge_fg = html.escape(str(g.get("badge_fg", "#3730A3")))
        badge_border = html.escape(str(g.get("badge_border", "#C7D2FE")))
        pass_tick_svg = (
            '<line x1="70" y1="16" x2="70" y2="29" stroke="#DC2626" stroke-width="2.1" stroke-dasharray="2.5,2"/>'
            '<text x="70" y="13" text-anchor="middle" font-size="8" font-weight="800" fill="#DC2626">10.00</text>'
            if g.get("show_pass_tick", False)
            else ""
        )
        cards_html.append(
            f"""
            <div class="g-card">
              <div class="g-glare"></div>
              <div class="g-label">{label}</div>
              <svg viewBox="0 0 140 84" class="g-svg" aria-label="{label} gauge">
                <defs>
                  <linearGradient id="track3d-{idx}" x1="0%" y1="0%" x2="0%" y2="100%">
                    <stop offset="0%" stop-color="#94A3B8"/>
                    <stop offset="100%" stop-color="#E2E8F0"/>
                  </linearGradient>
                  <linearGradient id="arc3d-{idx}" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="{accent}" stop-opacity="0.90"/>
                    <stop offset="50%" stop-color="{accent}" stop-opacity="1"/>
                    <stop offset="100%" stop-color="{accent}" stop-opacity="0.86"/>
                  </linearGradient>
                  <filter id="glow3d-{idx}" x="-20%" y="-20%" width="140%" height="140%">
                    <feDropShadow dx="0" dy="2" stdDeviation="2.2" flood-color="{accent}" flood-opacity="0.38"/>
                  </filter>
                  <filter id="needleShadow-{idx}" x="-40%" y="-40%" width="180%" height="180%">
                    <feDropShadow dx="1" dy="2" stdDeviation="1.4" flood-color="#0F172A" flood-opacity="0.35"/>
                  </filter>
                </defs>
                <path d="M 22 70 A 48 48 0 0 1 118 70" fill="none" stroke="#E2E8F0" stroke-width="12.5" stroke-linecap="butt"/>
                <path id="arc-{idx}" d="M 22 70 A 48 48 0 0 1 118 70" fill="none" stroke="{accent}" stroke-width="11" stroke-linecap="butt"
                      stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{arc_len:.2f}" data-target="{target_offset:.2f}"/>
                {pass_tick_svg}
                <g id="needle-{idx}" transform="rotate(-90 70 70)" data-deg="{target_deg:.2f}">
                  <polygon points="67,70 73,70 71,25 69,25" fill="#0F172A"/>
                </g>
                <rect x="65" y="65" width="10" height="10" rx="1.5" fill="#0F172A" stroke="#CBD5E1" stroke-width="1.5"/>
              </svg>
              <div class="g-val">{val:.2f} <span class="g-unit">{unit}</span></div>
              <div class="xp-bar" title="Score Progress"><div class="xp-fill" style="width:{xp_pct}%; background:{accent};"></div></div>
              <div class="g-badge" style="background:{badge_bg};color:{badge_fg};border-color:{badge_border};">{badge}</div>
            </div>
            """
        )

    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }}
        body {{ margin: 0; padding: 4px 4px 12px 4px; background: transparent; }}
        .g-grid {{
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          gap: 12px;
          width: 100%;
          perspective: 1100px;
        }}
        @media (max-width: 680px) {{
          .g-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        .g-card {{
          position: relative;
          overflow: hidden;
          transform-style: preserve-3d;
          background: #FFFFFF;
          border: 2px solid #1E293B;
          border-bottom: 5px solid #64748B;
          border-radius: 6px;
          padding: 10px 9px 11px 9px;
          text-align: center;
          box-shadow: 0 8px 18px -6px rgba(15, 23, 42, 0.14);
          transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease, border-color 0.2s ease;
          cursor: pointer;
        }}
        .g-card:hover {{
          border-color: #15803D;
          border-bottom-color: #166534;
          box-shadow: 0 14px 26px -6px rgba(21, 128, 61, 0.22);
        }}
        .g-glare {{ display: none; }}
        .g-label {{
          position: relative;
          z-index: 2;
          font-size: 11.5px;
          font-weight: 800;
          color: #1E293B;
          margin-bottom: 2px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
          transform: translateZ(12px);
        }}
        .g-svg {{
          position: relative;
          z-index: 2;
          width: 146px;
          max-width: 100%;
          height: 86px;
          display: block;
          margin: 0 auto;
          transform: translateZ(18px);
        }}
        .g-val {{
          position: relative;
          z-index: 2;
          margin-top: -2px;
          font-size: 17.5px;
          font-weight: 800;
          color: #0F172A;
          line-height: 1.2;
          transform: translateZ(16px);
        }}
        .g-unit {{
          font-size: 11px;
          font-weight: 700;
          color: #475569;
        }}
        .xp-bar {{
          position: relative;
          z-index: 2;
          height: 7px;
          margin: 6px 10px 4px 10px;
          background: #1E293B;
          border: 1.5px solid #0F172A;
          border-radius: 2px;
          overflow: hidden;
          background-image: repeating-linear-gradient(90deg, transparent, transparent 9%, rgba(15,23,42,0.55) 9%, rgba(15,23,42,0.55) 10%);
        }}
        .xp-fill {{
          height: 100%;
          box-shadow: inset 0 1.5px 0 rgba(255,255,255,0.45);
          transition: width 0.5s ease;
        }}
        .g-badge {{
          position: relative;
          z-index: 2;
          display: inline-block;
          margin-top: 4px;
          padding: 3px 9px;
          border-radius: 4px;
          border: 1.5px solid transparent;
          border-bottom-width: 2.5px;
          font-size: 10.5px;
          font-weight: 800;
          line-height: 1.3;
          box-shadow: 0 2px 5px rgba(15, 23, 42, 0.10);
          transform: translateZ(14px);
        }}
      </style>
    </head>
    <body>
      <div class="g-grid">{"".join(cards_html)}</div>
      <script>
        (function() {{
          var arcs = document.querySelectorAll('[id^="arc-"]');
          requestAnimationFrame(function() {{
            requestAnimationFrame(function() {{
              for (var i = 0; i < arcs.length; i++) {{
                var a = arcs[i];
                var n = document.getElementById('needle-' + i);
                a.style.transition = 'stroke-dashoffset 560ms cubic-bezier(0.22, 1, 0.36, 1)';
                a.style.strokeDashoffset = a.getAttribute('data-target');
                if (n) {{
                  n.style.transition = 'transform 560ms cubic-bezier(0.22, 1, 0.36, 1)';
                  n.setAttribute('transform', 'rotate(' + n.getAttribute('data-deg') + ' 70 70)');
                }}
              }}
            }});
          }});

          document.querySelectorAll('.g-card').forEach(function(card) {{
            var glare = card.querySelector('.g-glare');
            card.addEventListener('mousemove', function(e) {{
              var rect = card.getBoundingClientRect();
              var x = (e.clientX - rect.left) / Math.max(rect.width, 1);
              var y = (e.clientY - rect.top) / Math.max(rect.height, 1);
              var rotY = (x - 0.5) * 14;
              var rotX = (0.5 - y) * 14;
              card.style.transform = 'perspective(700px) rotateX(' + rotX.toFixed(2) + 'deg) rotateY(' + rotY.toFixed(2) + 'deg) translateY(-4px) scale(1.015)';
              if (glare) {{
                glare.style.opacity = '1';
                glare.style.background = 'radial-gradient(circle at ' + (x * 100).toFixed(1) + '% ' + (y * 100).toFixed(1) + '%, rgba(255,255,255,0.68) 0%, rgba(255,255,255,0) 65%)';
              }}
            }});
            card.addEventListener('mouseleave', function() {{
              card.style.transform = '';
              if (glare) glare.style.opacity = '0';
            }});
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(full_html, height=height, scrolling=False)


def render_hover_kpi_strip(items: list[dict], height: int = 156):
    radius = 56.0
    arc_len = math.pi * radius
    col_tracks = " ".join(
        f"minmax(0, {max(0.84, 0.60 + 0.048 * max(len(str(it['front_value'])), len(str(it['label'])) * 0.30)):.2f}fr)"
        for it in items
    )
    cards_html = []
    for idx, item in enumerate(items):
        label = html.escape(item["label"])
        front_val = html.escape(item["front_value"])
        show_gauge = bool(item.get("show_gauge", True))
        if show_gauge:
            gauge_val = html.escape(item["gauge_value"])
            gauge_sub = html.escape(item.get("gauge_sub", ""))
            ratio = max(0.0, min(1.0, float(item["ratio"])))
            fill_col = html.escape(item.get("fill_color", "#4F6BED"))
            cards_html.append(f"""
                <div class="kpi-card has-gauge" data-idx="{idx}" data-ratio="{ratio:.6f}">
                  <div class="kpi-glare"></div>
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-front"><div class="kpi-value">{front_val}</div></div>
                  <div class="kpi-gauge" aria-hidden="true">
                    <svg viewBox="0 0 180 96">
                      <defs>
                        <filter id="kpiShadow-{idx}" x="-20%" y="-20%" width="140%" height="140%">
                          <feDropShadow dx="0" dy="2" stdDeviation="2" flood-color="{fill_col}" flood-opacity="0.35"/>
                        </filter>
                      </defs>
                      <path d="M 34 82 A 56 56 0 0 1 146 82" fill="none" stroke="#E2E8F0" stroke-width="15" stroke-linecap="round" />
                      <path class="g-fill" d="M 34 82 A 56 56 0 0 1 146 82" fill="none" stroke="{fill_col}" stroke-width="15" stroke-linecap="round"
                            filter="url(#kpiShadow-{idx})" stroke-dasharray="{arc_len:.4f}" stroke-dashoffset="{arc_len:.4f}" opacity="0" />
                      <g class="g-pointer" transform="rotate(-90 90 82)">
                        <polygon points="87.4,37 92.6,37 90.8,14 89.2,14" fill="#0F172A" />
                      </g>
                      <text x="90" y="68" text-anchor="middle" font-size="14.5" font-weight="800" fill="#0F172A">{gauge_val}</text>
                      <text x="90" y="84" text-anchor="middle" font-size="9.5" font-weight="600" fill="#64748B">{gauge_sub}</text>
                    </svg>
                  </div>
                </div>
            """)
        else:
            sub_txt = html.escape(item.get("front_sub", ""))
            sub_html = f'<div class="kpi-sub">{sub_txt}</div>' if sub_txt else ""
            cards_html.append(f"""
                <div class="kpi-card">
                  <div class="kpi-glare"></div>
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-front"><div class="kpi-value">{front_val}</div>{sub_html}</div>
                </div>
            """)

    strip_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap');
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: transparent; font-family: 'Inter', sans-serif; padding: 6px 4px 12px 4px; overflow: hidden; }}
        .kpi-grid {{ display: grid; grid-template-columns: {col_tracks}; gap: 12px; perspective: 1100px; }}
        .kpi-card {{
          position: relative;
          transform-style: preserve-3d;
          background: linear-gradient(165deg, #FFFFFF 0%, #F8FAFF 65%, #EEF2FF 100%);
          border: 1.5px solid #CBD5E1;
          border-bottom: 4.5px solid #94A3B8;
          border-radius: 15px;
          height: 134px;
          padding: 13px 14px;
          box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.98),
            0 10px 22px -6px rgba(15, 23, 42, 0.10),
            0 3px 6px rgba(49, 46, 129, 0.05);
          transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.18s cubic-bezier(0.22, 1, 0.36, 1);
          overflow: hidden;
        }}
        .kpi-card.has-gauge {{ cursor: pointer; }}
        .kpi-card:hover {{
          border-color: #6366F1;
          border-bottom-color: #4338CA;
          box-shadow:
            inset 0 1.5px 0 rgba(255, 255, 255, 0.98),
            0 18px 30px -8px rgba(67, 56, 202, 0.24);
        }}
        .kpi-glare {{
          position: absolute; inset: 0; pointer-events: none; opacity: 0; transition: opacity 0.18s ease; z-index: 1;
        }}
        .kpi-label {{ font-size: 13.5px; font-weight: 700; color: #334155; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; position: relative; z-index: 3; transform: translateZ(14px); }}
        .kpi-front {{ position: absolute; left: 14px; right: 14px; top: 43px; opacity: 1; transform: translateZ(18px); transition: opacity 0.2s ease, transform 0.2s ease; z-index: 2; }}
        .kpi-value {{ display: inline-block; font-size: 32px; font-weight: 800; color: #0F172A; letter-spacing: -0.025em; line-height: 1.12; white-space: nowrap; font-variant-numeric: tabular-nums; }}
        .kpi-sub {{ font-size: 12.5px; font-weight: 500; color: #64748B; margin-top: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .kpi-gauge {{
          position: absolute; inset: 26px 8px 4px 8px; display: flex; align-items: center; justify-content: center;
          opacity: 0; visibility: hidden; transform: scale(0.92) translateZ(20px); transition: opacity 0.22s ease, transform 0.22s ease, visibility 0.22s ease; pointer-events: none; z-index: 2;
        }}
        .kpi-gauge svg {{ width: 100%; height: 100%; max-width: 175px; }}
        .kpi-card.has-gauge.hovered .kpi-front {{ opacity: 0; transform: translateY(-8px); pointer-events: none; }}
        .kpi-card.has-gauge.hovered .kpi-gauge {{ opacity: 1; visibility: visible; transform: scale(1) translateZ(20px); }}
      </style>
    </head>
    <body>
      <div class="kpi-grid">{"".join(cards_html)}</div>
      <script>
        (function() {{
          const arcLen = {arc_len:.4f};
          function fitKpiValues() {{
            document.querySelectorAll(".kpi-card").forEach((card) => {{
              const lblEl = card.querySelector(".kpi-label");
              const frontEl = card.querySelector(".kpi-front");
              const valEl = card.querySelector(".kpi-value");
              if (!frontEl || !valEl) return;
              const avail = frontEl.clientWidth;
              if (avail < 60) return;
              if (lblEl) {{
                lblEl.style.display = "inline-block";
                lblEl.style.fontSize = "13.5px";
                let lfs = 13.5;
                while (lblEl.offsetWidth > avail && lfs > 10.5) {{
                  lfs -= 0.5;
                  lblEl.style.fontSize = lfs.toFixed(1) + "px";
                }}
                lblEl.style.display = "";
              }}
              valEl.style.fontSize = "32px";
              let fs = 32;
              while (valEl.offsetWidth > avail && fs > 15) {{
                fs -= 0.5;
                valEl.style.fontSize = fs.toFixed(1) + "px";
              }}
            }});
          }}
          fitKpiValues();
          requestAnimationFrame(fitKpiValues);
          setTimeout(fitKpiValues, 80);
          window.addEventListener("resize", fitKpiValues);
          if (typeof ResizeObserver !== "undefined") {{
            const ro = new ResizeObserver(() => fitKpiValues());
            const grid = document.querySelector(".kpi-grid");
            if (grid) ro.observe(grid);
          }}
          if (document.fonts && document.fonts.ready) {{
            document.fonts.ready.then(fitKpiValues);
          }}
          document.querySelectorAll(".kpi-card").forEach((card) => {{
            const glare = card.querySelector(".kpi-glare");
            card.addEventListener("mousemove", (e) => {{
              const rect = card.getBoundingClientRect();
              const x = (e.clientX - rect.left) / Math.max(rect.width, 1);
              const y = (e.clientY - rect.top) / Math.max(rect.height, 1);
              const rotY = (x - 0.5) * 14;
              const rotX = (0.5 - y) * 14;
              card.style.transform = `perspective(700px) rotateX(${{rotX.toFixed(2)}}deg) rotateY(${{rotY.toFixed(2)}}deg) translateY(-4px) scale(1.015)`;
              if (glare) {{
                glare.style.opacity = "1";
                glare.style.background = `radial-gradient(circle at ${{(x*100).toFixed(1)}}% ${{(y*100).toFixed(1)}}%, rgba(255,255,255,0.72) 0%, rgba(255,255,255,0) 65%)`;
              }}
            }});
            card.addEventListener("mouseleave", () => {{
              card.style.transform = "";
              if (glare) glare.style.opacity = "0";
            }});
          }});
          document.querySelectorAll(".kpi-card.has-gauge").forEach((card) => {{
            const fillEl = card.querySelector(".g-fill");
            const ptrEl = card.querySelector(".g-pointer");
            const targetRatio = parseFloat(card.dataset.ratio || "0");
            let animId = null;
            function setGauge(r) {{
              fillEl.style.strokeDashoffset = (arcLen * (1 - r)).toFixed(3);
              fillEl.style.opacity = r > 0.001 ? "1" : "0";
              ptrEl.setAttribute("transform", "rotate(" + ((r - 0.5) * 180).toFixed(2) + " 90 82)");
            }}
            card.addEventListener("mouseenter", () => {{
              if (animId) cancelAnimationFrame(animId);
              card.classList.add("hovered");
              setGauge(0);
              const start = performance.now();
              function step(now) {{
                const t = Math.min(1, (now - start) / 520);
                setGauge(targetRatio * (1 - Math.pow(1 - t, 3)));
                if (t < 1) animId = requestAnimationFrame(step);
              }}
              animId = requestAnimationFrame(step);
            }});
            card.addEventListener("mouseleave", () => {{
              if (animId) cancelAnimationFrame(animId);
              card.classList.remove("hovered");
              setGauge(0);
            }});
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(strip_html, height=height, scrolling=False)


# Load dataset & build all 4 techniques
if not DATASET_PATH.exists():
    st.error(f"Missing dataset file: `{DATASET_PATH}`.")
    st.stop()

df = load_dataset(DATASET_PATH, DATASET_PATH.stat().st_mtime)
X = df.drop(columns=["G1", "G2", "G3"])
bundle = build_all_four_techniques(df)

best_model_name = bundle["best_model_name"]
bayes_metrics = bundle["bayes_metrics"]
bayes_summary_df = bundle["bayes_summary"]
bayes_cm_df = bundle["bayes_cm_df"]
bayes_df = bundle["bayes_df"]

# =========================================================
# 5. PROFILE STATE & SHARED UI HELPERS
# =========================================================
def build_tier_metadata(summary_df: pd.DataFrame) -> dict:
    tier_styles = {
        "High-Performing Group": ("#059669", "#ECFDF5", "#6EE7B7"),
        "Moderate Group": ("#2563EB", "#EFF6FF", "#93C5FD"),
        "At-Risk / Support Group": ("#DC2626", "#FEF2F2", "#FCA5A5"),
    }
    meta = {}
    for _, row in summary_df.iterrows():
        t_name = str(row["Tier"])
        accent, bg, border = tier_styles.get(t_name, ("#4338CA", "#EEF2FF", "#C7D2FE"))
        meta[t_name] = {
            "name": t_name, "accent": accent, "bg": bg, "border": border,
            "count": int(row["Student_Count"]),
            "avg_g1": float(row["Average_G1"]),
            "avg_g2": float(row["Average_G2"]),
            "avg_g3": float(row["Average_G3"]),
            "avg_overall": float(row["Average_Overall_Grade"]),
            "avg_absences": float(row["Average_Absences"]),
            "avg_studytime": float(row["Average_Study_Time"]),
        }
    return meta


tier_meta = build_tier_metadata(bayes_summary_df)


def default_profile() -> dict:
    prof = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            prof[col] = int(X[col].median())
        else:
            prof[col] = sorted(X[col].dropna().unique().tolist())[0]
    return prof


def build_case_profile(case_obj: dict) -> dict:
    prof = default_profile()
    prof.update(case_obj["overrides"])
    return prof


FEATURE_NUM_BOUNDS = {
    col: (int(X[col].min()), int(X[col].max()))
    for col in X.columns if pd.api.types.is_numeric_dtype(X[col])
}
FEATURE_CAT_OPTIONS = {
    col: sorted(X[col].dropna().unique().tolist())
    for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])
}


def _apply_profile_to_sim_widgets(prof: dict, label: str):
    st.session_state["active_profile"] = dict(prof)
    st.session_state["active_profile_label"] = label
    for col, val in prof.items():
        st.session_state[f"sim_{col}"] = val


def _sync_sim_field(col: str):
    st.session_state["active_profile"][col] = st.session_state[f"sim_{col}"]
    st.session_state["active_profile_label"] = "Custom Simulator Profile"


def load_case_by_id(case_id: str):
    for c in STUDENT_CASES:
        if c["id"] == case_id:
            _apply_profile_to_sim_widgets(build_case_profile(c), c["short_name"])
            return


def reset_simulator_profile():
    _apply_profile_to_sim_widgets(default_profile(), "Default Profile")


def render_complete_table(df_in: pd.DataFrame, caption: str | None = None):
    """Render all rows and columns without ellipsis truncation, keeping all decimal values at 2 decimal places."""
    if caption:
        st.markdown(f"**{caption}**")
    headers = "".join(
        f"<th style='text-align:left; padding:10px 12px; background:linear-gradient(180deg, #EEF2FF 0%, #E0E7FF 100%); color:#312E81; "
        f"font-weight:700; font-size:12.5px; border-bottom:2px solid #A5B4FC; white-space:nowrap;'>{html.escape(str(c))}</th>"
        for c in df_in.columns
    )
    body_rows = []
    for idx, (_, row) in enumerate(df_in.iterrows()):
        bg = "#FFFFFF" if idx % 2 == 0 else "#F8FAFF"
        cells = []
        for col_name in df_in.columns:
            val = row[col_name]
            if isinstance(val, (float, np.floating)):
                txt = "—" if pd.isna(val) else f"{float(val):.2f}"
                align = "right"
            elif isinstance(val, (int, np.integer)):
                txt = str(int(val))
                align = "right"
            else:
                txt = html.escape(str(val))
                align = "left"
            cells.append(
                f"<td style='text-align:{align}; padding:8px 12px; color:#0F172A; font-size:12.5px; "
                f"border-bottom:1px solid #E2E8F0; line-height:1.45; vertical-align:top;'>{txt}</td>"
            )
        body_rows.append(f"<tr style='background:{bg};'>{''.join(cells)}</tr>")

    table_html = (
        "<div style='width:100%; overflow-x:auto; border:1.5px solid #D8E0FA; border-bottom:4px solid #C7D2FE; border-radius:14px; "
        "box-shadow:inset 0 1px 0 #FFFFFF, 0 10px 24px -6px rgba(49,46,129,0.10); margin:8px 0 12px 0; background:#FFFFFF;'>"
        "<table style='width:100%; border-collapse:collapse; font-family:Inter, sans-serif;'>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def load_case_and_open_model(case_id: str, target_page: str):
    load_case_by_id(case_id)
    st.session_state["active_page"] = target_page


def get_active_profile() -> dict:
    return st.session_state["active_profile"]


def set_page(page_name: str):
    st.session_state["active_page"] = page_name


def set_technique(tech_name: str):
    st.session_state["active_technique"] = tech_name


def set_case(case_id: str):
    st.session_state["active_case"] = case_id


# Initialize active student profile & navigation state
st.session_state.setdefault("active_profile", default_profile())
st.session_state.setdefault("active_profile_label", "Default Profile")
for _f_col, _f_val in st.session_state["active_profile"].items():
    st.session_state.setdefault(f"sim_{_f_col}", _f_val)
st.session_state.setdefault("active_page", "EDA & Descriptive")
st.session_state.setdefault("active_technique", "Linear Regression")
st.session_state.setdefault("active_case", "all_cases")

valid_pages = [p[0] for p in NAV_PAGES]
if st.session_state["active_page"] not in valid_pages:
    st.session_state["active_page"] = "EDA & Descriptive"

valid_techs = [t[0] for t in TECHNIQUE_NAV]
if st.session_state["active_technique"] not in valid_techs:
    st.session_state["active_technique"] = "Linear Regression"

valid_cases = [c[0] for c in CASE_NAV]
if st.session_state["active_case"] not in valid_cases:
    st.session_state["active_case"] = "all_cases"


def _apply_3d_sim_patch(patch: dict) -> bool:
    """Apply bidirectional inputs coming directly from the 3D Interactive Student Simulator."""
    if not isinstance(patch, dict):
        return False
    nonce = patch.get("nonce")
    if nonce is not None and st.session_state.get("_last_3d_nonce") == nonce:
        return False

    changed = False
    preset_id = patch.get("preset")
    if preset_id:
        if preset_id == "default":
            reset_simulator_profile()
        else:
            load_case_by_id(str(preset_id))
        changed = True

    fields = patch.get("fields") or {}
    if isinstance(fields, dict):
        for col, raw_val in fields.items():
            if col in FEATURE_NUM_BOUNDS:
                lo, hi = FEATURE_NUM_BOUNDS[col]
                try:
                    val = max(lo, min(hi, int(round(float(raw_val)))))
                except (TypeError, ValueError):
                    continue
            elif col in FEATURE_CAT_OPTIONS:
                opts = FEATURE_CAT_OPTIONS[col]
                val = raw_val if raw_val in opts else opts[0]
            else:
                continue
            if st.session_state["active_profile"].get(col) != val:
                st.session_state["active_profile"][col] = val
                st.session_state[f"sim_{col}"] = val
                st.session_state["active_profile_label"] = "Custom 3D Simulator Profile"
                changed = True

    if nonce is not None:
        st.session_state["_last_3d_nonce"] = nonce
    return changed


_SIM_3D_HTML = """
<div class="mc-shell" id="mcShell">
<div class="mc-minimized-bar" id="mcMinBar" style="display:none;">
  <div class="mc-min-left">
    <span class="mc-min-title">⛏️ Minecraft 3D Student Simulator Closed</span>
    <span class="mc-min-sub" id="mcMinStatus">PASS · Avg 0.00/20.00</span>
  </div>
  <div class="mc-min-actions">
    <button type="button" class="solid-green-btn" id="btnReopenWorld">▶ Open 3D Interface</button>
    <button type="button" class="solid-blue-btn" id="btnReopenEnlarge">⤢ Enlarge Interface</button>
  </div>
</div>
<div class="mc-world" id="vp3d">
  <canvas id="canvas3d" tabindex="0"></canvas>

  <div class="hud-top">
    <div class="hud-left-col">
      <span class="hud-badge" id="hudTitle">⛏️ Minecraft Student World</span>
      <div class="anim-bar">
        <button type="button" class="cam-btn active" id="btnPlayPause" title="Pause/Resume 3D Animations (Key: P)">▶ Playing</button>
        <button type="button" class="cam-btn active" id="btnSpeed" title="Character Speed Maintained at 1.0">⚡ 1.0x</button>
        <button type="button" class="cam-btn" id="btnSky" title="Toggle Day / Dusk Sky">☀️ Day</button>
        <button type="button" class="cam-btn" id="camIso">Iso</button>
        <button type="button" class="cam-btn" id="camFollow">Follow</button>
        <button type="button" class="cam-btn" id="camTop">Top</button>
        <button type="button" class="cam-btn active" id="btnSpin">Spin</button>
        <button type="button" class="cam-btn" id="btnZoomIn">＋</button>
        <button type="button" class="cam-btn" id="btnZoomOut">－</button>
        <button type="button" class="cam-btn" id="btnExpand" title="Toggle Tall In-Page View (Key: V)">↕ Tall</button>
      </div>
    </div>

    <div class="hud-right-col">
      <div class="interface-actions">
        <button type="button" class="solid-green-btn" id="btnFull" title="Enlarge 3D Interface to Full Screen (Key: F)">⤢ Enlarge Interface</button>
        <button type="button" class="solid-red-btn" id="btnExitWorld" title="Exit Enlarged Mode / Close 3D Interface (Key: Esc)">✕ Exit Interface</button>
      </div>
      <div class="score-trio-mini" id="scoreMini"></div>
      <span class="hud-status" id="hudStatus">PASS</span>
    </div>
  </div>

  <div class="hud-action-flash" id="hudFlash"></div>
  <div class="hover-tip" id="hoverTip"></div>

  <!-- Bottom Left Solid 3D Character Controller -->
  <div class="move-pad" id="movePad">
    <div class="ctrl-pad-head">
      <span>🎮 CHARACTER</span>
      <span class="ctrl-state" id="ctrlState">IDLE</span>
    </div>
    <div class="pad-row">
      <button type="button" class="pad-btn" data-dir="up" data-key="KeyW" title="Move Infront / Forward (W / Up)"><b>W</b><span>▲</span></button>
    </div>
    <div class="pad-row">
      <button type="button" class="pad-btn" data-dir="left" data-key="KeyA" title="Move Left (A / Left)"><b>A</b><span>◀</span></button>
      <button type="button" class="pad-btn jump-btn" data-dir="jump" data-key="Space" title="Jump (Space)"><b>␣</b><span>JUMP</span></button>
      <button type="button" class="pad-btn" data-dir="right" data-key="KeyD" title="Move Right (D / Right)"><b>D</b><span>▶</span></button>
    </div>
    <div class="pad-row">
      <button type="button" class="pad-btn" data-dir="down" data-key="KeyS" title="Move Back / Into Scene (S / Down)"><b>S</b><span>▼</span></button>
    </div>
    <div class="pad-hint">WASD / Click Grass to Walk · Space Jump</div>
  </div>

  <!-- Bottom Center Active Tool Action Bar + Classic 9-Slot Minecraft Hotbar -->
  <div class="hotbar-dock">
    <div class="active-tool-strip" id="activeToolStrip">
      <span class="tool-name" id="activeToolLabel">📚 Study Bookshelf</span>
      <button type="button" class="nudge-btn minus" id="btnHotMinus" title="Break / Decrease (-)">－ Break</button>
      <button type="button" class="nudge-btn plus" id="btnHotPlus" title="Place / Increase (+)">＋ Place</button>
      <button type="button" class="nudge-btn chest-btn" id="btnToggleChest" title="Open Full Crafting Chest (E)">🎒 All 30 [E]</button>
    </div>
    <div class="hotbar" id="hotbar"></div>
  </div>

  <!-- In-Game Minecraft Crafting Chest Modal (Hidden until [E] or Slot 9 clicked) -->
  <div class="chest-backdrop" id="chestModal" style="display:none;">
    <div class="chest-window">
      <div class="chest-header">
        <span class="chest-title">🧰 Minecraft Student Crafting Chest — <span id="chestProfileLbl">Default Profile</span></span>
        <button type="button" class="cam-btn" id="btnCloseChest">✕ Close [E]</button>
      </div>
      <div class="preset-bar" id="presetBar">
        <button type="button" class="pre-btn" data-preset="case_1">💚 Case 1</button>
        <button type="button" class="pre-btn" data-preset="case_2">🟦 Case 2</button>
        <button type="button" class="pre-btn" data-preset="case_3">🧨 Case 3</button>
        <button type="button" class="pre-btn" data-preset="case_4">🧪 Case 4</button>
        <button type="button" class="pre-btn" data-preset="default">🟩 Default</button>
      </div>
      <div class="cat-tabs" id="catTabs">
        <button type="button" class="cat-tab active" data-tab="core">📚 Core</button>
        <button type="button" class="cat-tab" data-tab="social">🧪 Social</button>
        <button type="button" class="cat-tab" data-tab="family">🏡 Family</button>
        <button type="button" class="cat-tab" data-tab="school">🧱 School</button>
      </div>
      <div class="ctrl-grid" id="ctrlGrid"></div>
    </div>
  </div>
</div>
<div class="world-resize-grip" id="worldResizeGrip" title="Drag up/down to enlarge or shrink the 3D simulator · Double-click to reset">
  ⇕ Drag edge to enlarge / resize 3D simulator · Click ⤢ Enlarge [V] or ⛶ Fullscreen [F] · Double-click to reset
</div>
</div>
"""

_SIM_3D_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
  .mc-shell {
    width: 100%;
    border-radius: 6px;
    overflow: hidden;
    border: 3px solid #1E293B;
    box-shadow:
      inset 3px 3px 0 rgba(255,255,255,0.45),
      inset -3px -3px 0 rgba(15,23,42,0.40),
      0 16px 32px -8px rgba(15, 23, 42, 0.34);
  }
  .mc-world {
    position: relative;
    width: 100%;
    height: 505px;
    overflow: hidden;
    background: linear-gradient(180deg, #4BA3E3 0%, #7CC6F8 55%, #B9E5FF 100%);
    user-select: none;
    transition: height 0.16s ease;
  }
  .mc-world.pseudo-full {
    position: fixed !important;
    inset: 12px !important;
    width: calc(100vw - 24px) !important;
    height: calc(100vh - 24px) !important;
    z-index: 99999 !important;
    border: 3px solid #0F172A !important;
    border-radius: 8px !important;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65) !important;
  }
  .mc-world:fullscreen {
    width: 100vw !important;
    height: 100vh !important;
  }
  .world-resize-grip {
    height: 22px;
    background: #C6C6C6;
    border-top: 2px solid #1E293B;
    box-shadow: inset 2px 2px 0 #FFFFFF, inset -2px -2px 0 #555555;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 800;
    color: #1E293B;
    cursor: ns-resize;
    user-select: none;
  }
  .world-resize-grip:hover {
    background: #5D9E38;
    color: #FFFFFF;
    box-shadow: inset 2px 2px 0 #84CC16, inset -2px -2px 0 #365314;
  }
  .mc-world.dusk {
    background: linear-gradient(180deg, #1E1B4B 0%, #4338CA 52%, #F97316 100%);
  }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    outline: none;
    cursor: grab;
  }
  canvas:active { cursor: grabbing; }

  .crosshair {
    position: absolute;
    left: 50%; top: 47%;
    transform: translate(-50%, -50%);
    color: rgba(255, 255, 255, 0.52);
    font-size: 16px;
    font-weight: 800;
    pointer-events: none;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.55);
  }

  .hud-top {
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: flex-start;
    pointer-events: none; gap: 8px; flex-wrap: wrap;
  }
  .hud-left-col { display: flex; flex-direction: column; gap: 6px; align-items: flex-start; }
  .hud-right-col { display: flex; flex-direction: column; gap: 5px; align-items: flex-end; pointer-events: auto; }
  .interface-actions { display: flex; gap: 6px; align-items: center; pointer-events: auto; }
  .mc-minimized-bar {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    background: #1E293B; color: #FFFFFF; padding: 10px 14px;
  }
  .mc-min-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .mc-min-title { font-size: 13px; font-weight: 800; color: #FFFFFF; }
  .mc-min-sub {
    font-size: 11.5px; font-weight: 800; color: #A7F3D0;
    background: #0F172A; border: 1.5px solid #16A34A; border-radius: 4px; padding: 2px 8px;
  }
  .mc-min-actions { display: flex; gap: 6px; }
  .solid-green-btn {
    background: #16A34A; color: #FFFFFF;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #4ADE80, inset -2px -2px 0 #166534;
    border-radius: 4px; padding: 4px 10px; font-size: 11.5px; font-weight: 800;
    cursor: pointer; transition: transform 0.1s ease, background 0.12s ease;
  }
  .solid-green-btn:hover { background: #15803D; transform: translateY(-1px); }
  .solid-blue-btn {
    background: #2563EB; color: #FFFFFF;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #60A5FA, inset -2px -2px 0 #1E40AF;
    border-radius: 4px; padding: 4px 10px; font-size: 11.5px; font-weight: 800;
    cursor: pointer; transition: transform 0.1s ease;
  }
  .solid-blue-btn:hover { background: #1D4ED8; transform: translateY(-1px); }
  .solid-red-btn {
    background: #DC2626; color: #FFFFFF;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #F87171, inset -2px -2px 0 #991B1B;
    border-radius: 4px; padding: 4px 10px; font-size: 11.5px; font-weight: 800;
    cursor: pointer; transition: transform 0.1s ease, background 0.12s ease;
  }
  .solid-red-btn:hover { background: #B91C1C; transform: translateY(-1px); }

  .anim-bar { display: flex; gap: 4px; flex-wrap: wrap; pointer-events: auto; }
  .hud-badge {
    background: #1E293B;
    color: #FFFFFF;
    border: 2px solid #0F172A;
    box-shadow: inset 1.5px 1.5px 0 #475569;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 800;
  }
  .hud-status {
    background: #0F172A;
    color: #FFFFFF;
    border: 2px solid #16A34A;
    box-shadow: 0 3px 8px rgba(15, 23, 42, 0.25);
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 800;
  }
  .score-trio-mini { display: flex; gap: 5px; }
  .mini-pill {
    background: #334155;
    border: 2px solid #0F172A;
    box-shadow: inset 1.5px 1.5px 0 #64748B;
    border-radius: 4px; padding: 3px 8px; text-align: center; min-width: 56px;
  }
  .mini-lbl { font-size: 9px; font-weight: 800; color: #CBD5E1; text-transform: uppercase; }
  .mini-val { font-size: 12.5px; font-weight: 800; color: #FFFFFF; }

  .cam-btn {
    background: #E2E8F0;
    color: #0F172A;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #FFFFFF, inset -2px -2px 0 #94A3B8;
    border-radius: 3px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 800;
    cursor: pointer;
    transition: transform 0.1s ease;
  }
  .cam-btn:hover { background: #FFFFFF; transform: translateY(-1px); }
  .cam-btn:active { box-shadow: inset 2px 2px 0 #94A3B8, inset -2px -2px 0 #FFFFFF; transform: translateY(1px); }
  .cam-btn.active {
    background: #16A34A;
    color: #FFFFFF;
    box-shadow: inset 2px 2px 0 #4ADE80, inset -2px -2px 0 #166534;
  }

  .hud-action-flash {
    position: absolute;
    top: 72px; left: 50%; transform: translateX(-50%);
    background: #0F172A;
    color: #A3E635;
    border: 2px solid #16A34A;
    border-radius: 4px;
    padding: 4px 12px;
    font-size: 11.5px;
    font-weight: 800;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.25s ease;
    z-index: 12;
  }
  .hover-tip {
    position: absolute; display: none; pointer-events: none;
    background: #0F172A; color: #FFFFFF;
    border: 2px solid #6366F1; border-radius: 4px;
    padding: 6px 10px; font-size: 11px; font-weight: 700; line-height: 1.4;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35); z-index: 20; max-width: 245px;
  }

  /* Bottom-Left Solid Character Controller Console */
  .move-pad {
    position: absolute; left: 10px; bottom: 10px;
    background: #1E293B;
    border: 2.5px solid #0F172A;
    border-bottom: 5px solid #090D16;
    border-radius: 6px;
    padding: 7px 9px;
    box-shadow: inset 1.5px 1.5px 0 #475569, 0 8px 18px rgba(15, 23, 42, 0.45);
    display: flex; flex-direction: column; align-items: center; gap: 4px;
    z-index: 11;
  }
  .ctrl-pad-head {
    width: 100%;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 9.5px; font-weight: 800; color: #F8FAFC;
    background: #0F172A; padding: 2px 6px; border-radius: 3px; border: 1px solid #334155;
  }
  .ctrl-state { color: #4ADE80; font-weight: 800; }
  .pad-row { display: flex; gap: 4px; }
  .pad-btn {
    width: 44px; height: 36px;
    background: #E2E8F0;
    color: #0F172A;
    border: 2px solid #0F172A;
    border-bottom: 4px solid #64748B;
    box-shadow: inset 2px 2px 0 #FFFFFF;
    border-radius: 4px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    line-height: 1.05;
    cursor: pointer;
    transition: transform 0.08s ease, background 0.1s ease;
  }
  .pad-btn b { font-size: 11px; font-weight: 900; }
  .pad-btn span { font-size: 8.5px; font-weight: 800; color: #334155; }
  .pad-btn:hover { background: #FFFFFF; transform: translateY(-1px); }
  .pad-btn:active, .pad-btn.pressed {
    background: #16A34A; color: #FFFFFF;
    border-bottom-width: 2px;
    box-shadow: inset 1.5px 1.5px 0 #4ADE80;
    transform: translateY(2px);
  }
  .pad-btn:active span, .pad-btn.pressed span { color: #ECFDF5; }
  .jump-btn { background: #FACC15; border-bottom-color: #B45309; }
  .jump-btn span { color: #422006; }
  .jump-btn:hover { background: #FDE047; }
  .jump-btn.pressed, .jump-btn:active { background: #EAB308; color: #0F172A; }
  .pad-hint {
    margin-top: 1px;
    background: #0F172A;
    color: #CBD5E1;
    border: 1px solid #334155;
    border-radius: 3px;
    padding: 2px 6px;
    font-size: 9px; font-weight: 700;
    white-space: nowrap;
  }

  /* Classic Bottom Center Minecraft Hotbar Dock */
  .hotbar-dock {
    position: absolute; left: 50%; bottom: 10px; transform: translateX(-50%);
    display: flex; flex-direction: column; align-items: center; gap: 5px;
    z-index: 10; max-width: calc(100% - 340px);
  }
  @media (max-width: 900px) {
    .move-pad { transform: scale(0.86); transform-origin: bottom left; }
    .hotbar-dock { left: auto; right: 10px; transform: none; max-width: 66%; }
  }
  .active-tool-strip {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap; justify-content: center;
    background: #1E293B;
    border: 2px solid #0F172A;
    border-radius: 4px;
    padding: 4px 8px;
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.35);
  }
  .tool-name { font-size: 11.5px; font-weight: 800; color: #FDE047; margin-right: 4px; }
  .nudge-btn {
    border: 2px solid #0F172A;
    border-radius: 3px;
    padding: 3px 8px;
    font-size: 11px; font-weight: 800;
    cursor: pointer;
  }
  .nudge-btn.minus { background: #DC2626; color: #FFFFFF; }
  .nudge-btn.minus:hover { background: #B91C1C; }
  .nudge-btn.plus { background: #16A34A; color: #FFFFFF; }
  .nudge-btn.plus:hover { background: #15803D; }
  .nudge-btn.chest-btn { background: #E2E8F0; color: #0F172A; }
  .nudge-btn.chest-btn:hover { background: #FFFFFF; }

  .hotbar {
    display: flex; gap: 3px;
    background: #1E293B;
    border: 2.5px solid #0F172A;
    box-shadow: 0 6px 14px rgba(15, 23, 42, 0.38);
    border-radius: 4px;
    padding: 4px;
  }
  .hb-slot {
    position: relative;
    width: 58px; height: 52px;
    background: #64748B;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #334155, inset -2px -2px 0 #94A3B8;
    border-radius: 3px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    cursor: pointer;
    transition: transform 0.1s ease;
  }
  .hb-slot:hover { background: #475569; transform: translateY(-2px); }
  .hb-slot.selected {
    background: #334155;
    border: 2.5px solid #FDE047;
    box-shadow: 0 0 0 2px #0F172A;
    transform: translateY(-3px);
  }
  .hb-num { position: absolute; top: 1px; left: 3px; font-size: 9px; font-weight: 800; color: #FFFFFF; }
  .hb-ico { font-size: 17px; line-height: 1.1; }
  .hb-tag { font-size: 9px; font-weight: 800; color: #FFFFFF; margin-top: 1px; white-space: nowrap; }
  .hb-cnt {
    position: absolute; bottom: 1px; right: 3px;
    font-size: 9.5px; font-weight: 800; color: #FDE047;
  }

  /* In-Game Minecraft Crafting Chest Modal Overlay */
  .chest-backdrop {
    position: absolute; inset: 0;
    background: rgba(15, 23, 42, 0.72);
    display: flex; align-items: center; justify-content: center;
    padding: 16px; z-index: 30;
  }
  .chest-window {
    width: 100%; max-width: 760px; max-height: 86%;
    background: #E2E8F0;
    border: 3px solid #0F172A;
    box-shadow: inset 3px 3px 0 #FFFFFF, inset -3px -3px 0 #94A3B8, 0 20px 40px rgba(0, 0, 0, 0.50);
    border-radius: 6px;
    padding: 12px 14px;
    display: flex; flex-direction: column; gap: 9px;
  }
  .chest-header {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    background: #1E293B; color: #FFFFFF;
    padding: 7px 10px; border-radius: 4px; border: 2px solid #0F172A;
  }
  .chest-title { font-size: 13px; font-weight: 800; }
  .preset-bar { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 5px; }
  .pre-btn {
    background: #475569; color: #FFFFFF;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #64748B, inset -2px -2px 0 #334155;
    border-radius: 4px; padding: 5px 4px; font-size: 11px; font-weight: 800;
    cursor: pointer;
  }
  .pre-btn:hover { background: #16A34A; box-shadow: inset 2px 2px 0 #4ADE80, inset -2px -2px 0 #166534; }
  .cat-tabs { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
  .cat-tab {
    background: #CBD5E1; color: #0F172A;
    border: 2px solid #0F172A;
    box-shadow: inset 2px 2px 0 #FFFFFF, inset -2px -2px 0 #94A3B8;
    border-radius: 4px; padding: 5px 4px; font-size: 11.5px; font-weight: 800; cursor: pointer;
  }
  .cat-tab.active {
    background: #16A34A; color: #FFFFFF;
    box-shadow: inset 2px 2px 0 #4ADE80, inset -2px -2px 0 #166534;
  }
  .ctrl-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px;
    overflow-y: auto; padding-right: 2px;
  }
  @media (max-width: 680px) { .ctrl-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .ctrl-card {
    background: #FFFFFF; border: 2px solid #1E293B;
    border-bottom: 3.5px solid #64748B;
    border-radius: 4px; padding: 6px 8px;
  }
  .ctrl-head { display: flex; justify-content: space-between; align-items: center; gap: 4px; margin-bottom: 4px; }
  .ctrl-lbl { font-size: 10.5px; font-weight: 800; color: #1E293B; }
  .ctrl-val { font-size: 10.5px; font-weight: 800; color: #FFFFFF; background: #365314; padding: 1px 6px; border-radius: 3px; border: 1px solid #1E293B; }
  .slider-row { display: flex; align-items: center; gap: 4px; }
  .step-btn {
    width: 21px; height: 21px; flex-shrink: 0;
    background: #C6C6C6; border: 2px solid #1E293B;
    box-shadow: inset 1.5px 1.5px 0 #FFFFFF, inset -1.5px -1.5px 0 #555555;
    border-radius: 3px; font-size: 12px; font-weight: 800; color: #0F172A; cursor: pointer;
  }
  .step-btn:hover { background: #5D9E38; color: #FFFFFF; }
  .range-3d {
    -webkit-appearance: none; appearance: none;
    width: 100%; height: 8px; border-radius: 2px;
    background: #1E293B; border: 1px solid #0F172A; cursor: pointer;
  }
  .range-3d::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 14px; height: 17px; border-radius: 2px;
    background: #84CC16; border: 2px solid #1E293B; cursor: pointer;
  }
  .yn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }
  .yn-btn {
    background: #B0B3BE; color: #1E293B; border: 2px solid #1E293B;
    border-radius: 3px; padding: 3px 5px; font-size: 10.5px; font-weight: 800; cursor: pointer;
  }
  .yn-btn.on { background: #5D9E38; color: #FFFFFF; }
  .sel-3d {
    width: 100%; padding: 3px 5px; font-size: 11px; font-weight: 800; color: #0F172A;
    background: #FFFFFF; border: 2px solid #334155; border-radius: 3px; cursor: pointer;
  }
"""

_SIM_3D_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data) return;

  // Cancel any prior rAF loop and window listeners when Streamlit re-renders with updated data
  if (typeof parentElement.__gsCleanup === "function") {
    parentElement.__gsCleanup();
    parentElement.__gsCleanup = null;
  }

  if (!parentElement.__gsState) {
    parentElement.__gsState = {
      yaw: -0.52,
      pitch: 0.42,
      zoom: 1.04,
      autoSpin: false,
      followCam: false,
      animPlaying: true,
      animSpeed: 1.0,
      dayMode: "day",
      hotbarIdx: 0,
      chestOpen: false,
      activeTab: "core",
      tPhase: 0,
      steveX: 0,
      steveZ: 34,
      steveY: 0,
      steveVy: 0,
      targetX: null,
      targetZ: null,
      facing: 3.14,
      walkCycle: 0,
      armSwing: 0,
      particles: [],
      dispG1: Number(data.g1),
      dispG2: Number(data.g2),
      dispG3: Number(data.g3),
      keysHeld: {},
      worldHeight: 505,
      pseudoFull: false,
      worldClosed: false,
      lastCW: 0,
      lastCH: 0,
      rafId: null,
      loopToken: 0,
      lastFrameTs: 0,
    };
  }
  const st = parentElement.__gsState;
  st.animSpeed = 1.0;
  st.loopToken = (st.loopToken || 0) + 1;
  const myLoopToken = st.loopToken;
  const vp = parentElement.querySelector("#vp3d");
  const mcMinBar = parentElement.querySelector("#mcMinBar");
  const mcMinStatus = parentElement.querySelector("#mcMinStatus");
  const btnReopenWorld = parentElement.querySelector("#btnReopenWorld");
  const btnReopenEnlarge = parentElement.querySelector("#btnReopenEnlarge");
  const canvas = parentElement.querySelector("#canvas3d");
  const ctx = canvas.getContext("2d");
  const tip = parentElement.querySelector("#hoverTip");
  const hudTitle = parentElement.querySelector("#hudTitle");
  const hudStatus = parentElement.querySelector("#hudStatus");
  const hudFlash = parentElement.querySelector("#hudFlash");
  const scoreMini = parentElement.querySelector("#scoreMini");
  const hotbarEl = parentElement.querySelector("#hotbar");
  const activeToolLabel = parentElement.querySelector("#activeToolLabel");
  const chestModal = parentElement.querySelector("#chestModal");
  const chestProfileLbl = parentElement.querySelector("#chestProfileLbl");
  const ctrlGrid = parentElement.querySelector("#ctrlGrid");

  const btnPlayPause = parentElement.querySelector("#btnPlayPause");
  const btnSpeed = parentElement.querySelector("#btnSpeed");
  const btnSky = parentElement.querySelector("#btnSky");
  const btnSpin = parentElement.querySelector("#btnSpin");
  const btnFollow = parentElement.querySelector("#camFollow");
  const btnExpand = parentElement.querySelector("#btnExpand");
  const btnFull = parentElement.querySelector("#btnFull");
  const btnExitWorld = parentElement.querySelector("#btnExitWorld");
  const worldResizeGrip = parentElement.querySelector("#worldResizeGrip");
  const ctrlState = parentElement.querySelector("#ctrlState");

  let S = data;
  let loopAlive = true;
  let dragging = false;
  let lastX = 0, lastY = 0;
  let movedPx = 0;
  let mouseX = -999, mouseY = -999;
  let hitTargets = [];

  const HOTBAR_ITEMS = [
    { col: "studytime", ico: "📚", tag: "Study", name: "📚 Study Bookshelf (1–4)", step: 1, min: 1, max: 4, kind: "num", wx: -34, wz: 12, color: "#925B28" },
    { col: "failures",  ico: "🧨", tag: "Failures", name: "🧨 Past Failures TNT (0–3)", step: 1, min: 0, max: 3, kind: "num", wx: 0, wz: 76, color: "#DC2626" },
    { col: "absences",  ico: "🟨", tag: "Absences", name: "🟨 Absences Tower (0–32d)", step: 2, min: 0, max: 32, kind: "num", wx: -76, wz: -24, color: "#F59E0B" },
    { col: "Walc",      ico: "🧪", tag: "Wknd", name: "🧪 Weekend Alcohol (1–5)", step: 1, min: 1, max: 5, kind: "num", wx: 88, wz: -10, color: "#DB2777" },
    { col: "Dalc",      ico: "🍷", tag: "Work", name: "🍷 Workday Alcohol (1–5)", step: 1, min: 1, max: 5, kind: "num", wx: 72, wz: -26, color: "#F43F5E" },
    { col: "goout",     ico: "🎉", tag: "Go Out", name: "🎉 Social Outings (1–5)", step: 1, min: 1, max: 5, kind: "num", wx: 72, wz: 8, color: "#8B5CF6" },
    { col: "higher",    ico: "🎓", tag: "Higher", name: "🎓 Scholar Helmet (YES/NO)", kind: "yn", wx: 0, wz: 34, color: "#10B981" },
    { col: "famsup",    ico: "🏠", tag: "Family", name: "🏠 Family Support (YES/NO)", kind: "yn", wx: 36, wz: 34, color: "#2563EB" },
    { col: "__chest__", ico: "🎒", tag: "All 30", name: "🎒 Crafting Chest [E]", kind: "chest", wx: 0, wz: 0, color: "#C6C6C6" },
  ];

  hudTitle.textContent = "⛏️ Minecraft Student World · " + S.tech;
  hudStatus.textContent = S.status + " · Avg " + Number(S.avg).toFixed(2) + "/20.00";
  hudStatus.style.borderColor = S.accent;
  chestProfileLbl.textContent = S.profileLabel;
  scoreMini.innerHTML =
    '<div class="mini-pill"><div class="mini-lbl">G1</div><div class="mini-val" style="color:#A5B4FC;">' + Number(S.g1).toFixed(2) + '</div></div>' +
    '<div class="mini-pill"><div class="mini-lbl">G2</div><div class="mini-val" style="color:#67E8F9;">' + Number(S.g2).toFixed(2) + '</div></div>' +
    '<div class="mini-pill"><div class="mini-lbl">G3</div><div class="mini-val" style="color:#6EE7B7;">' + Number(S.g3).toFixed(2) + '</div></div>';

  vp.classList.toggle("dusk", st.dayMode === "dusk");
  btnPlayPause.textContent = st.animPlaying ? "▶ Playing" : "⏸ Paused";
  btnPlayPause.classList.toggle("active", st.animPlaying);
  btnSpeed.textContent = "⚡ 1.0x";
  btnSpeed.classList.add("active");
  btnSky.textContent = st.dayMode === "day" ? "☀️ Day" : "🌙 Dusk";
  btnSpin.classList.toggle("active", st.autoSpin);
  btnFollow.classList.toggle("active", st.followCam);
  vp.style.height = st.worldHeight + "px";
  vp.classList.toggle("pseudo-full", st.pseudoFull);
  vp.style.display = st.worldClosed ? "none" : "block";
  worldResizeGrip.style.display = st.worldClosed ? "none" : "flex";
  mcMinBar.style.display = st.worldClosed ? "flex" : "none";
  mcMinStatus.textContent = S.status + " · Avg " + Number(S.avg).toFixed(2) + "/20.00";
  const isTall = st.worldHeight >= 680;
  btnExpand.textContent = isTall ? "↕ Standard" : "↕ Tall";
  btnExpand.classList.toggle("active", isTall);
  const isEnlarged = st.pseudoFull || document.fullscreenElement === vp;
  btnFull.textContent = isEnlarged ? "⤡ Shrink" : "⤢ Enlarge Interface";
  btnFull.classList.toggle("active", isEnlarged);
  btnExitWorld.textContent = isEnlarged || isTall ? "✕ Exit Enlarge" : "✕ Exit Interface";
  chestModal.style.display = st.chestOpen ? "flex" : "none";

  function flashAction(txt) {
    hudFlash.textContent = txt;
    hudFlash.style.opacity = "1";
    clearTimeout(parentElement.__flashTmr);
    parentElement.__flashTmr = setTimeout(() => { hudFlash.style.opacity = "0"; }, 1250);
  }

  function spawnParticles(px, py, pz, col, count) {
    for (let i = 0; i < count; i++) {
      st.particles.push({
        x: px + (Math.random() - 0.5) * 14,
        y: py + Math.random() * 8,
        z: pz + (Math.random() - 0.5) * 14,
        vx: (Math.random() - 0.5) * 3.6,
        vy: 2.2 + Math.random() * 3.4,
        vz: (Math.random() - 0.5) * 3.6,
        size: 3.5 + Math.random() * 3.5,
        col: col,
        life: 1.0,
      });
    }
  }

  function emitFields(fieldsObj, notice, fxPos, fxColor) {
    Object.assign(S.profile, fieldsObj);
    st.armSwing = 1.0;
    if (fxPos) spawnParticles(fxPos.x, fxPos.y, fxPos.z, fxColor || "#84CC16", 12);
    if (notice) flashAction(notice);
    renderHotbar();
    setTriggerValue("patch", { fields: fieldsObj, nonce: String(Date.now()) + "-" + Math.floor(Math.random() * 1000000) });
  }

  function emitPreset(presetId) {
    spawnParticles(st.steveX, 24, st.steveZ, "#34D399", 18);
    st.chestOpen = false;
    chestModal.style.display = "none";
    setTriggerValue("patch", { preset: presetId, nonce: String(Date.now()) + "-" + Math.floor(Math.random() * 1000000) });
  }

  function adjustItem(item, delta, walkToStation) {
    if (!item || item.kind === "chest") {
      st.chestOpen = !st.chestOpen;
      chestModal.style.display = st.chestOpen ? "flex" : "none";
      if (st.chestOpen) renderControls();
      return;
    }
    if (walkToStation && item.wx !== undefined) {
      st.targetX = item.wx * 0.72;
      st.targetZ = item.wz * 0.72;
    }
    const cur = S.profile[item.col];
    if (item.kind === "num") {
      const nv = Math.max(item.min, Math.min(item.max, Number(cur) + delta * item.step));
      if (nv !== Number(cur)) {
        emitFields({ [item.col]: nv }, item.ico + " " + item.tag + " → " + nv, { x: item.wx, y: 20, z: item.wz }, item.color);
      } else {
        flashAction(item.ico + " " + item.tag + " at limit (" + nv + ")");
      }
    } else if (item.kind === "yn") {
      const nv = cur === "yes" ? "no" : "yes";
      emitFields({ [item.col]: nv }, item.ico + " " + item.tag + " → " + nv.toUpperCase(), { x: item.wx, y: 34, z: item.wz }, item.color);
    }
  }

  function renderHotbar() {
    hotbarEl.innerHTML = "";
    HOTBAR_ITEMS.forEach((it, idx) => {
      const slot = document.createElement("div");
      slot.className = "hb-slot" + (st.hotbarIdx === idx ? " selected" : "");
      let cntTxt = "";
      if (it.kind === "num") cntTxt = String(S.profile[it.col]);
      else if (it.kind === "yn") cntTxt = String(S.profile[it.col]).toUpperCase();
      else cntTxt = "[E]";

      slot.innerHTML =
        '<span class="hb-num">' + (idx + 1) + '</span>' +
        '<span class="hb-ico">' + it.ico + '</span>' +
        '<span class="hb-tag">' + it.tag + '</span>' +
        '<span class="hb-cnt">' + cntTxt + '</span>';

      slot.onclick = () => {
        st.hotbarIdx = idx;
        if (it.kind === "chest") {
          st.chestOpen = !st.chestOpen;
          chestModal.style.display = st.chestOpen ? "flex" : "none";
          if (st.chestOpen) renderControls();
        } else if (it.wx !== undefined) {
          st.targetX = it.wx * 0.65;
          st.targetZ = it.wz * 0.65;
        }
        renderHotbar();
      };
      hotbarEl.appendChild(slot);
    });

    const act = HOTBAR_ITEMS[st.hotbarIdx] || HOTBAR_ITEMS[0];
    const actVal = act.col === "__chest__" ? "" : (" [" + S.profile[act.col] + "]");
    activeToolLabel.textContent = act.name + actVal;
  }

  parentElement.querySelector("#btnHotMinus").onclick = () => adjustItem(HOTBAR_ITEMS[st.hotbarIdx], -1, true);
  parentElement.querySelector("#btnHotPlus").onclick = () => adjustItem(HOTBAR_ITEMS[st.hotbarIdx], +1, true);
  parentElement.querySelector("#btnToggleChest").onclick = () => {
    st.chestOpen = !st.chestOpen;
    chestModal.style.display = st.chestOpen ? "flex" : "none";
    if (st.chestOpen) renderControls();
  };
  parentElement.querySelector("#btnCloseChest").onclick = () => {
    st.chestOpen = false;
    chestModal.style.display = "none";
  };

  const TAB_GROUPS = {
    core: ["studytime", "failures", "absences", "higher", "schoolsup", "paid", "traveltime", "reason"],
    social: ["Dalc", "Walc", "goout", "freetime", "activities", "romantic", "health"],
    family: ["Medu", "Fedu", "famrel", "famsup", "Mjob", "Fjob", "guardian", "famsize", "Pstatus"],
    school: ["school", "sex", "age", "address", "internet", "nursery"],
  };

  function renderControls() {
    parentElement.querySelectorAll(".cat-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === st.activeTab));
    const cols = TAB_GROUPS[st.activeTab] || TAB_GROUPS.core;
    ctrlGrid.innerHTML = "";
    cols.forEach(col => {
      const card = document.createElement("div");
      card.className = "ctrl-card";
      const lbl = (S.labels && S.labels[col]) || col;
      const curVal = S.profile[col];
      const isNum = S.bounds && Object.prototype.hasOwnProperty.call(S.bounds, col);

      const head = document.createElement("div");
      head.className = "ctrl-head";
      const lblEl = document.createElement("span");
      lblEl.className = "ctrl-lbl";
      lblEl.textContent = lbl;
      const valEl = document.createElement("span");
      valEl.className = "ctrl-val";
      valEl.textContent = String(curVal);
      head.appendChild(lblEl);
      head.appendChild(valEl);
      card.appendChild(head);

      if (isNum) {
        const [lo, hi] = S.bounds[col];
        const row = document.createElement("div");
        row.className = "slider-row";
        const minus = document.createElement("button");
        minus.type = "button";
        minus.className = "step-btn";
        minus.textContent = "−";
        minus.onclick = () => {
          const nv = Math.max(lo, Number(S.profile[col]) - 1);
          if (nv !== Number(S.profile[col])) emitFields({ [col]: nv }, lbl + " → " + nv);
        };
        const rng = document.createElement("input");
        rng.type = "range";
        rng.className = "range-3d";
        rng.min = String(lo);
        rng.max = String(hi);
        rng.step = "1";
        rng.value = String(curVal);
        rng.oninput = () => { valEl.textContent = rng.value; };
        rng.onchange = () => { emitFields({ [col]: Number(rng.value) }, lbl + " → " + rng.value); };
        const plus = document.createElement("button");
        plus.type = "button";
        plus.className = "step-btn";
        plus.textContent = "+";
        plus.onclick = () => {
          const nv = Math.min(hi, Number(S.profile[col]) + 1);
          if (nv !== Number(S.profile[col])) emitFields({ [col]: nv }, lbl + " → " + nv);
        };
        row.appendChild(minus);
        row.appendChild(rng);
        row.appendChild(plus);
        card.appendChild(row);
      } else {
        const opts = (S.catOpts && S.catOpts[col]) || [];
        if (opts.length === 2 && opts.includes("yes") && opts.includes("no")) {
          const ynRow = document.createElement("div");
          ynRow.className = "yn-row";
          ["no", "yes"].forEach(opt => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "yn-btn" + (curVal === opt ? " on" : "");
            b.textContent = opt.toUpperCase();
            b.onclick = () => { if (curVal !== opt) emitFields({ [col]: opt }, lbl + " → " + opt.toUpperCase()); };
            ynRow.appendChild(b);
          });
          card.appendChild(ynRow);
        } else {
          const sel = document.createElement("select");
          sel.className = "sel-3d";
          opts.forEach(opt => {
            const o = document.createElement("option");
            o.value = opt; o.textContent = opt;
            if (opt === curVal) o.selected = true;
            sel.appendChild(o);
          });
          sel.onchange = () => emitFields({ [col]: sel.value }, lbl + " → " + sel.value);
          card.appendChild(sel);
        }
      }
      ctrlGrid.appendChild(card);
    });
  }

  parentElement.querySelectorAll(".cat-tab").forEach(tab => {
    tab.onclick = () => { st.activeTab = tab.dataset.tab; renderControls(); };
  });
  parentElement.querySelectorAll(".pre-btn").forEach(btn => {
    btn.onclick = () => emitPreset(btn.dataset.preset);
  });

  renderHotbar();
  if (st.chestOpen) renderControls();

  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(vp.clientWidth, 320);
    const h = Math.max(vp.clientHeight, 380);
    st.lastCW = w;
    st.lastCH = h;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resizeCanvas();

  function syncEnlargeButtons() {
    const isTall = st.worldHeight >= 680;
    const isFull = st.pseudoFull || document.fullscreenElement === vp;
    btnExpand.textContent = isTall ? "↕ Standard" : "↕ Tall";
    btnExpand.classList.toggle("active", isTall);
    btnFull.textContent = isFull ? "⤡ Shrink" : "⤢ Enlarge Interface";
    btnFull.classList.toggle("active", isFull);
    btnExitWorld.textContent = isFull || isTall ? "✕ Exit Enlarge" : "✕ Exit Interface";
  }

  function applyWorldHeight(hPx) {
    st.worldHeight = Math.max(400, Math.min(960, Math.round(hPx)));
    vp.style.height = st.worldHeight + "px";
    syncEnlargeButtons();
    resizeCanvas();
  }

  function toggleEnlargeHeight() {
    if (st.worldHeight >= 680) applyWorldHeight(505);
    else applyWorldHeight(760);
  }

  function enterEnlargedMode() {
    st.worldClosed = false;
    vp.style.display = "block";
    worldResizeGrip.style.display = "flex";
    mcMinBar.style.display = "none";
    if (vp.requestFullscreen) {
      vp.requestFullscreen().then(() => {
        syncEnlargeButtons();
        setTimeout(resizeCanvas, 60);
      }).catch(() => {
        st.pseudoFull = true;
        vp.classList.add("pseudo-full");
        syncEnlargeButtons();
        setTimeout(resizeCanvas, 40);
      });
    } else {
      st.pseudoFull = true;
      vp.classList.add("pseudo-full");
      syncEnlargeButtons();
      setTimeout(resizeCanvas, 40);
    }
  }

  function toggleFullscreenMode() {
    if (document.fullscreenElement === vp) {
      document.exitFullscreen().catch(() => {});
      return;
    }
    if (st.pseudoFull) {
      st.pseudoFull = false;
      vp.classList.remove("pseudo-full");
      syncEnlargeButtons();
      setTimeout(resizeCanvas, 40);
      return;
    }
    enterEnlargedMode();
  }

  function exitInterfaceMode() {
    if (document.fullscreenElement === vp) {
      document.exitFullscreen().catch(() => {});
      return;
    }
    if (st.pseudoFull) {
      st.pseudoFull = false;
      vp.classList.remove("pseudo-full");
      syncEnlargeButtons();
      setTimeout(resizeCanvas, 40);
      return;
    }
    if (st.worldHeight >= 680) {
      applyWorldHeight(505);
      return;
    }
    st.worldClosed = true;
    vp.style.display = "none";
    worldResizeGrip.style.display = "none";
    mcMinBar.style.display = "flex";
    mcMinStatus.textContent = S.status + " · Avg " + Number(S.avg).toFixed(2) + "/20.00";
  }

  function reopenWorld(enlargeNow) {
    st.worldClosed = false;
    vp.style.display = "block";
    worldResizeGrip.style.display = "flex";
    mcMinBar.style.display = "none";
    syncEnlargeButtons();
    setTimeout(resizeCanvas, 30);
    if (enlargeNow) enterEnlargedMode();
  }

  function proj(x, y, z, cx, cy, scale) {
    const cyaw = Math.cos(st.yaw), syaw = Math.sin(st.yaw);
    const rx = st.followCam ? (x - st.steveX * 0.55) : x;
    const rz = st.followCam ? (z - st.steveZ * 0.55) : z;
    const x1 = rx * cyaw - rz * syaw;
    const z1 = rx * syaw + rz * cyaw;
    const cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const fov = 620 * st.zoom;
    const dist = fov + z2;
    const k = fov / Math.max(dist, 90);
    return { x: cx + x1 * k * scale, y: cy - y2 * k * scale, z: z2 };
  }

  function shadeHex(hex, factor) {
    const clean = hex.replace("#", "");
    if (clean.length !== 6) return hex;
    const r = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(0,2),16) * factor)));
    const g = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(2,4),16) * factor)));
    const b = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(4,6),16) * factor)));
    return "rgb(" + r + "," + g + "," + b + ")";
  }

  function addBox(faces, cx3, cy3, cz3, wx, hy, dz, color, label, strokeColor, actionKey, groundPos) {
    const hx = wx / 2, hdz = dz / 2;
    const pts = [
      [cx3 - hx, cy3,      cz3 - hdz],
      [cx3 + hx, cy3,      cz3 - hdz],
      [cx3 + hx, cy3 + hy, cz3 - hdz],
      [cx3 - hx, cy3 + hy, cz3 - hdz],
      [cx3 - hx, cy3,      cz3 + hdz],
      [cx3 + hx, cy3,      cz3 + hdz],
      [cx3 + hx, cy3 + hy, cz3 + hdz],
      [cx3 - hx, cy3 + hy, cz3 + hdz],
    ];
    const quads = [
      { idx: [0,1,2,3], shade: 0.92 },
      { idx: [4,5,6,7], shade: 1.00 },
      { idx: [3,2,6,7], shade: 1.18 },
      { idx: [0,1,5,4], shade: 0.65 },
      { idx: [1,5,6,2], shade: 0.80 },
      { idx: [0,4,7,3], shade: 0.85 },
    ];
    quads.forEach(q => {
      faces.push({
        pts3: q.idx.map(i => pts[i]),
        fill: shadeHex(color, q.shade),
        stroke: strokeColor || "rgba(15, 23, 42, 0.34)",
        label: label,
        action: actionKey || null,
        groundPos: groundPos || null,
      });
    });
  }

  function addRotatedBodyPart(faces, baseX, baseY, baseZ, offY, angleX, facingYaw, wx, hy, dz, color, label, actionKey, strokeHex, lineW) {
    const hx = wx / 2, hdz = dz / 2;
    const rawPts = [
      [-hx, offY,      -hdz],
      [ hx, offY,      -hdz],
      [ hx, offY - hy, -hdz],
      [-hx, offY - hy, -hdz],
      [-hx, offY,       hdz],
      [ hx, offY,       hdz],
      [ hx, offY - hy,  hdz],
      [-hx, offY - hy,  hdz],
    ];
    const ca = Math.cos(angleX), sa = Math.sin(angleX);
    const cf = Math.cos(facingYaw), sf = Math.sin(facingYaw);
    const worldPts = rawPts.map(([lx, ly, lz]) => {
      const y1 = ly * ca - lz * sa;
      const z1 = ly * sa + lz * ca;
      const wx2 = lx * cf + z1 * sf + baseX;
      const wz2 = -lx * sf + z1 * cf + baseZ;
      return [wx2, y1 + baseY, wz2];
    });
    const quads = [
      { idx: [0,1,2,3], shade: 0.88 },
      { idx: [4,5,6,7], shade: 1.00 },
      { idx: [0,1,5,4], shade: 1.15 },
      { idx: [3,2,6,7], shade: 0.68 },
      { idx: [1,5,6,2], shade: 0.80 },
      { idx: [0,4,7,3], shade: 0.85 },
    ];
    quads.forEach(q => {
      faces.push({
        pts3: q.idx.map(i => worldPts[i]),
        fill: shadeHex(color, q.shade),
        stroke: strokeHex || "#0F172A",
        lineWidth: lineW || 1.3,
        label: label,
        action: actionKey || null,
        groundPos: null,
      });
    });
  }

  function stepSimulation(dtScale) {
    st.animSpeed = 1.0;
    const sp = dtScale;
    st.tPhase += 0.032 * sp;
    if (st.autoSpin && !dragging) st.yaw += 0.0045 * sp;

    // Smooth Grade Tower animations
    st.dispG1 += (Number(S.g1) - st.dispG1) * Math.min(1, 0.14 * sp);
    st.dispG2 += (Number(S.g2) - st.dispG2) * Math.min(1, 0.14 * sp);
    st.dispG3 += (Number(S.g3) - st.dispG3) * Math.min(1, 0.14 * sp);

    // Camera-aligned Keyboard + HUD D-pad movement (W/Up moves infront/foreground; S/Down moves backward into scene)
    let mvX = 0, mvZ = 0;
    const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
    if (st.keysHeld["KeyW"] || st.keysHeld["ArrowUp"] || st.keysHeld["pad_up"])       { mvX += sy; mvZ += cy; }
    if (st.keysHeld["KeyS"] || st.keysHeld["ArrowDown"] || st.keysHeld["pad_down"])   { mvX -= sy; mvZ -= cy; }
    if (st.keysHeld["KeyA"] || st.keysHeld["ArrowLeft"] || st.keysHeld["pad_left"])   { mvX -= cy; mvZ += sy; }
    if (st.keysHeld["KeyD"] || st.keysHeld["ArrowRight"] || st.keysHeld["pad_right"]) { mvX += cy; mvZ -= sy; }

    let isMoving = false;
    const moveSpeed = 1.6 * dtScale;
    if (Math.hypot(mvX, mvZ) > 0.01) {
      st.targetX = null; st.targetZ = null;
      const n = Math.hypot(mvX, mvZ);
      const dx = (mvX / n) * moveSpeed;
      const dz = (mvZ / n) * moveSpeed;
      st.steveX = Math.max(-88, Math.min(88, st.steveX + dx));
      st.steveZ = Math.max(-44, Math.min(88, st.steveZ + dz));
      st.facing = Math.atan2(dx, dz);
      isMoving = true;
    } else if (st.targetX !== null && st.targetZ !== null) {
      const dx = st.targetX - st.steveX;
      const dz = st.targetZ - st.steveZ;
      const dist = Math.hypot(dx, dz);
      if (dist > 3.0) {
        const vx = (dx / dist) * moveSpeed;
        const vz = (dz / dist) * moveSpeed;
        st.steveX += vx; st.steveZ += vz;
        st.facing = Math.atan2(vx, vz);
        isMoving = true;
      } else {
        st.targetX = null; st.targetZ = null;
      }
    }

    if (isMoving) {
      st.walkCycle += 0.21 * sp;
    } else {
      st.walkCycle *= Math.pow(0.78, sp);
    }

    if (st.steveY > 0 || st.steveVy !== 0) {
      ctrlState.textContent = "JUMPING";
      ctrlState.style.color = "#FACC15";
    } else if (isMoving) {
      ctrlState.textContent = "WALKING";
      ctrlState.style.color = "#4ADE80";
    } else {
      ctrlState.textContent = "READY";
      ctrlState.style.color = "#93C5FD";
    }

    // Jump gravity
    if (st.steveY > 0 || st.steveVy !== 0) {
      st.steveY += st.steveVy * sp;
      st.steveVy -= 0.42 * sp;
      if (st.steveY <= 0) {
        st.steveY = 0;
        st.steveVy = 0;
        spawnParticles(st.steveX, -14, st.steveZ, "#5D9E38", 6);
      }
    }

    if (st.armSwing > 0) {
      st.armSwing = Math.max(0, st.armSwing - 0.11 * sp);
    }

    // Ambient particles for Study Torch & Brewing Alcohol
    if (Number(S.profile.studytime) >= 3 && Math.random() < 0.08 * sp) {
      spawnParticles(-34, 24 + Number(S.profile.studytime) * 10, 12, "#FDE047", 1);
    }
    if (Number(S.profile.Walc) >= 3 && Math.random() < 0.09 * sp) {
      spawnParticles(88, Number(S.profile.Walc) * 8 - 10, -10, "#F472B6", 1);
    }

    // Step particles
    for (let i = st.particles.length - 1; i >= 0; i--) {
      const p = st.particles[i];
      p.x += p.vx * sp;
      p.y += p.vy * sp;
      p.z += p.vz * sp;
      p.vy -= 0.22 * sp;
      p.life -= 0.045 * sp;
      if (p.life <= 0) st.particles.splice(i, 1);
    }
  }

  function drawScene(now) {
    if (!loopAlive || st.loopToken !== myLoopToken) return;
    const ts = typeof now === "number" ? now : performance.now();
    const rawDt = st.lastFrameTs ? Math.max(0, ts - st.lastFrameTs) : 16.6667;
    const dtScale = Math.min(2.5, rawDt / 16.6667);
    st.lastFrameTs = ts;
    if (st.animPlaying && dtScale > 0) stepSimulation(dtScale);

    const W = Math.max(vp.clientWidth, 320), H = Math.max(vp.clientHeight, 380);
    if (Math.abs(W - st.lastCW) > 1 || Math.abs(H - st.lastCH) > 1) {
      resizeCanvas();
    }
    ctx.clearRect(0, 0, W, H);
    const cx = W * 0.50;
    const cy = H * 0.59;
    const scale = Math.min(W, H) / 310;
    const P = S.profile;

    // Sky Sun/Moon & Drifting Voxel Clouds
    ctx.save();
    ctx.fillStyle = st.dayMode === "day" ? "#FDE047" : "#E0E7FF";
    ctx.strokeStyle = st.dayMode === "day" ? "#F59E0B" : "#818CF8";
    ctx.lineWidth = 3;
    ctx.fillRect(W * 0.5 - 18, 42, 34, 34);
    ctx.strokeRect(W * 0.5 - 18, 42, 34, 34);

    const cloudOffset = (st.tPhase * 11) % (W + 180);
    [[cloudOffset - 90, 58, 66, 16], [((cloudOffset + W * 0.52) % (W + 180)) - 90, 86, 50, 13]].forEach(([clX, clY, clW, clH]) => {
      ctx.fillStyle = st.dayMode === "day" ? "#FFFFFF" : "#93C5FD";
      ctx.fillRect(clX, clY, clW, clH);
      ctx.fillRect(clX + 12, clY - 8, clW - 24, 8);
    });
    ctx.restore();

    const faces = [];
    const blockBorder = "#1E293B";

    // 1. Minecraft 5x5 Floating Grass Terrain Island (clickable to walk anywhere!)
    const tileSz = 42;
    for (let gx = -2; gx <= 2; gx++) {
      for (let gz = -2; gz <= 2; gz++) {
        const bx = gx * tileSz;
        const bz = gz * tileSz;
        const altGrass = (gx + gz) % 2 === 0 ? "#5D9E38" : "#518E30";
        addBox(faces, bx, -34, bz, tileSz, 12, tileSz, "#79553A", "Click Grass to Walk Steve Here", blockBorder, "walk", { x: bx, z: bz });
        addBox(faces, bx, -22, bz, tileSz, 6, tileSz, altGrass, "Click Grass to Walk Steve Here", blockBorder, "walk", { x: bx, z: bz });
      }
    }

    // 2. Oak Crafting Station + Family Support Hearth
    addBox(faces, 0, -16, -24, 34, 14, 18, "#A16207", "Campus Crafting Desk", blockBorder);
    addBox(faces, 36, -16, 34, 18, 12, 18, P.famsup === "yes" ? "#2563EB" : "#64748B", "Family Support: " + String(P.famsup).toUpperCase() + " (Left-Click Toggle)", blockBorder, "famsup");

    // 3. Clickable Bookshelf Stack (Study Time 1..4)
    const studyN = Number(P.studytime);
    const spineCols = ["#DC2626", "#2563EB", "#16A34A", "#F59E0B"];
    const studyLbl = "Study Time: Lv " + studyN + "/4 (Left-Click +1 · Right-Click -1)";
    addBox(faces, -34, -16, 12, 22, 4, 22, "#78350F", studyLbl, blockBorder, "studytime");
    for (let b = 0; b < studyN; b++) {
      const by = -12 + b * 12;
      addBox(faces, -34, by, 12, 18, 11.5, 16, "#925B28", studyLbl, blockBorder, "studytime");
      addBox(faces, -34, by + 3, 3.8, 14, 5.5, 1.2, spineCols[b % spineCols.length], studyLbl, blockBorder, "studytime");
    }
    addBox(faces, -34, -12 + studyN * 12, 12, 6, 10, 6, studyN >= 3 ? "#FDE047" : "#64748B", studyLbl, blockBorder, "studytime");

    // 4. Clickable Obsidian Pad & Orbiting TNT Failure Blocks (0..3)
    const failN = Number(P.failures);
    const failLbl = "Past Failures: " + failN + "/3 (Left-Click +1 · Right-Click -1)";
    addBox(faces, 0, -16, 76, 22, 6, 22, failN > 0 ? "#2E1065" : "#475569", failLbl, "#A78BFA", "failures");
    for (let f = 0; f < failN; f++) {
      const ang = st.tPhase * 0.95 + (f * Math.PI * 2) / Math.max(failN, 1);
      const fx = Math.cos(ang) * 70;
      const fz = Math.sin(ang) * 60;
      const fy = 12 + Math.sin(st.tPhase * 1.6 + f) * 5;
      addBox(faces, fx, fy, fz, 14, 5, 14, "#DC2626", failLbl, blockBorder, "failures");
      addBox(faces, fx, fy + 5, fz, 14.3, 4.5, 14.3, "#F8FAFC", failLbl, blockBorder, "failures");
      addBox(faces, fx, fy + 9.5, fz, 14, 5, 14, "#DC2626", failLbl, blockBorder, "failures");
    }

    // 5. Clickable Gold / Sandstone Absences Pillar (0..32)
    const absN = Number(P.absences);
    const absBlocks = Math.max(1, Math.round((absN / 32) * 6));
    const absCol = absN > 15 ? "#F59E0B" : "#D6D3D1";
    const absLbl = "Absences: " + absN + " days (Left-Click +2 · Right-Click -2)";
    for (let ab = 0; ab < absBlocks; ab++) {
      addBox(faces, -76, -16 + ab * 12, -24, 16, 11.5, 16, absCol, absLbl, blockBorder, "absences");
    }

    // 6. Clickable Potion Brewing Columns (Dalc, Walc, goout)
    for (let k = 0; k < Number(P.Dalc); k++) {
      addBox(faces, 72, -16 + k * 9, -26, 12, 8.5, 12, "#F43F5E", "Workday Alcohol (Dalc): Lv " + P.Dalc + "/5 (L:+1 / R:-1)", blockBorder, "Dalc");
    }
    for (let k = 0; k < Number(P.Walc); k++) {
      addBox(faces, 88, -16 + k * 9, -10, 12, 8.5, 12, "#DB2777", "Weekend Alcohol (Walc): Lv " + P.Walc + "/5 (L:+1 / R:-1)", blockBorder, "Walc");
    }
    for (let k = 0; k < Number(P.goout); k++) {
      addBox(faces, 72, -16 + k * 9, 8, 12, 8.5, 12, "#8B5CF6", "Going Out (goout): Lv " + P.goout + "/5 (L:+1 / R:-1)", blockBorder, "goout");
    }

    // 7. Live Smoothly Animated Ore Towers for G1 (Lapis), G2 (Diamond), G3 (Emerald)
    const towers = [
      { label: "G1 Lapis Tower: " + st.dispG1.toFixed(2) + " / 20.00", val: st.dispG1, x: -42, z: -64, col: "#4F46E5", short: "G1" },
      { label: "G2 Diamond Tower: " + st.dispG2.toFixed(2) + " / 20.00", val: st.dispG2, x: 0,   z: -74, col: "#06B6D4", short: "G2" },
      { label: "G3 Emerald Tower: " + st.dispG3.toFixed(2) + " / 20.00", val: st.dispG3, x: 42,  z: -64, col: "#10B981", short: "G3" },
    ];
    towers.forEach(tw => {
      const th = Math.max(6, (tw.val / 20) * 80);
      const steps = Math.max(1, Math.ceil(th / 14));
      const bh = th / steps;
      for (let sIdx = 0; sIdx < steps; sIdx++) {
        addBox(faces, tw.x, -16 + sIdx * bh, tw.z, 20, bh - 0.6, 20, tw.col, tw.label, "#0F172A", null);
      }
    });

    // 8. Solid Grounded Minecraft Scholar Character ("Scholar Steve")!
    const sx = st.steveX, sy = -16 + st.steveY, sz = st.steveZ;
    const legSwing = Math.sin(st.walkCycle) * 0.58;
    const rArmSwing = Math.sin(st.walkCycle + Math.PI) * 0.55 - Math.sin(st.armSwing * Math.PI) * 1.15;
    const lArmSwing = Math.sin(st.walkCycle) * 0.55;
    const bodyBob = Math.abs(Math.sin(st.walkCycle)) * 2.0;
    const shirtCol = absN > 18 ? "#475569" : "#0891B2";
    const higherLbl = "Scholar Steve · Higher Ed: " + String(P.higher).toUpperCase() + " (Click Steve to Toggle Helmet)";

    // Solid ground shadow under Steve
    const shScale = Math.max(0.55, 1.0 - st.steveY * 0.015);
    addBox(faces, sx, -16, sz, 24 * shScale, 1.4, 18 * shScale, "#1E293B", higherLbl, "#0F172A", "higher");

    const hipY = sy + 16 + bodyBob;
    const cf = Math.cos(st.facing), sf = Math.sin(st.facing);

    // Legs (Pants + Solid Obsidian Boots)
    addRotatedBodyPart(faces, sx - 4.8 * cf, hipY, sz + 4.8 * sf, 0, legSwing, st.facing, 8.8, 12.5, 9.4, "#312E81", higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, sx - 4.8 * cf, hipY, sz + 4.8 * sf, -12, legSwing, st.facing, 9.2, 4.2, 9.8, "#1E293B", higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, sx + 4.8 * cf, hipY, sz - 4.8 * sf, 0, -legSwing, st.facing, 8.8, 12.5, 9.4, "#312E81", higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, sx + 4.8 * cf, hipY, sz - 4.8 * sf, -12, -legSwing, st.facing, 9.2, 4.2, 9.8, "#1E293B", higherLbl, "higher", "#0F172A", 1.3);

    // Solid Torso + Waist Belt + Scholar Backpack
    addRotatedBodyPart(faces, sx, hipY + 20, sz, 0, 0, st.facing, 19, 17, 11, shirtCol, higherLbl, "higher", "#0F172A", 1.35);
    addRotatedBodyPart(faces, sx, hipY + 3.5, sz, 0, 0, st.facing, 19.4, 3.5, 11.4, "#78350F", higherLbl, "higher", "#0F172A", 1.2);
    // Scholar Backpack on back (-Z local -> shifted by -8*sf, -8*cf)
    addRotatedBodyPart(faces, sx - 7.5 * sf, hipY + 17, sz - 7.5 * cf, 0, 0, st.facing, 14, 13, 5.5, "#92400E", higherLbl, "higher", "#0F172A", 1.25);

    // Solid Arms (Sleeves + Forearms) + Held Block
    const lArmX = sx - 13.8 * cf, lArmZ = sz + 13.8 * sf;
    const rArmX = sx + 13.8 * cf, rArmZ = sz - 13.8 * sf;
    addRotatedBodyPart(faces, lArmX, hipY + 19.5, lArmZ, 0, lArmSwing, st.facing, 8.4, 7.5, 8.6, shirtCol, higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, lArmX, hipY + 19.5, lArmZ, -7, lArmSwing, st.facing, 7.8, 11.5, 8.0, "#D99B72", higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, rArmX, hipY + 19.5, rArmZ, 0, rArmSwing, st.facing, 8.4, 7.5, 8.6, shirtCol, higherLbl, "higher", "#0F172A", 1.3);
    addRotatedBodyPart(faces, rArmX, hipY + 19.5, rArmZ, -7, rArmSwing, st.facing, 7.8, 11.5, 8.0, "#D99B72", higherLbl, "higher", "#0F172A", 1.3);

    // Held Tool Block
    const actItem = HOTBAR_ITEMS[st.hotbarIdx] || HOTBAR_ITEMS[0];
    if (actItem.kind !== "chest") {
      const handAng = rArmSwing;
      const handFwd = Math.sin(handAng) * 14 + 4;
      const hxPos = rArmX + sf * handFwd;
      const hzPos = rArmZ + cf * handFwd;
      const hyPos = hipY + 3 + Math.cos(handAng) * 3;
      addBox(faces, hxPos, hyPos, hzPos, 7.5, 7.5, 7.5, actItem.color, "Equipped: " + actItem.name, "#0F172A", null);
    }

    // Solid Head + Eyes + Smile + Hair + Emerald Scholar Crown
    addRotatedBodyPart(faces, sx, hipY + 38.5, sz, 0, 0, st.facing, 18.5, 18.5, 18.5, "#E4AF8A", higherLbl, "higher", "#0F172A", 1.35);
    addRotatedBodyPart(faces, sx, hipY + 39.5, sz, 0, 0, st.facing, 19.2, 5.5, 19.2, "#4A2C18", higherLbl, "higher", "#0F172A", 1.3);
    // Crisp White Eyes, Pupils, & Mouth on +Z face
    const eyeF = 9.4;
    addRotatedBodyPart(faces, sx - 4.2 * cf + eyeF * sf, hipY + 32, sz + 4.2 * sf + eyeF * cf, 0, 0, st.facing, 4.2, 2.8, 1.0, "#FFFFFF", higherLbl, "higher", "#0F172A", 0.9);
    addRotatedBodyPart(faces, sx - 3.6 * cf + (eyeF + 0.3) * sf, hipY + 32, sz + 3.6 * sf + (eyeF + 0.3) * cf, 0, 0, st.facing, 2.2, 2.6, 1.0, "#1D4ED8", higherLbl, "higher", "#0F172A", 0.8);
    addRotatedBodyPart(faces, sx + 4.2 * cf + eyeF * sf, hipY + 32, sz - 4.2 * sf + eyeF * cf, 0, 0, st.facing, 4.2, 2.8, 1.0, "#FFFFFF", higherLbl, "higher", "#0F172A", 0.9);
    addRotatedBodyPart(faces, sx + 3.6 * cf + (eyeF + 0.3) * sf, hipY + 32, sz - 3.6 * sf + (eyeF + 0.3) * cf, 0, 0, st.facing, 2.2, 2.6, 1.0, "#1D4ED8", higherLbl, "higher", "#0F172A", 0.8);
    addRotatedBodyPart(faces, sx + eyeF * sf, hipY + 25.5, sz + eyeF * cf, 0, 0, st.facing, 5.5, 2.2, 1.0, "#78350F", higherLbl, "higher", "#0F172A", 0.8);

    if (P.higher === "yes") {
      const helmH = hipY + 45.5 + Math.sin(st.tPhase * 1.4) * 1.8;
      addRotatedBodyPart(faces, sx, helmH, sz, 0, 0, st.facing, 22, 5.5, 22, "#10B981", higherLbl, "higher", "#0F172A", 1.35);
      addRotatedBodyPart(faces, sx, helmH + 4.5, sz, 0, 0, st.facing, 13, 4.5, 13, "#FACC15", higherLbl, "higher", "#0F172A", 1.25);
    }

    // Active 3D Particles
    st.particles.forEach(p => {
      addBox(faces, p.x, p.y, p.z, p.size, p.size, p.size, p.col, "", "rgba(255,255,255,0.4)", null);
    });

    const projected = faces.map(f => {
      const p2 = f.pts3.map(pt => proj(pt[0], pt[1], pt[2], cx, cy, scale));
      const avgZ = (p2[0].z + p2[1].z + p2[2].z + p2[3].z) / 4;
      return { p2, avgZ, fill: f.fill, stroke: f.stroke, lineWidth: f.lineWidth || 0.95, label: f.label, action: f.action, groundPos: f.groundPos };
    }).sort((a, b) => b.avgZ - a.avgZ);

    hitTargets = [];
    projected.forEach(face => {
      const pts = face.p2;
      ctx.beginPath();
      ctx.moveTo(pts[0].x, pts[0].y);
      ctx.lineTo(pts[1].x, pts[1].y);
      ctx.lineTo(pts[2].x, pts[2].y);
      ctx.lineTo(pts[3].x, pts[3].y);
      ctx.closePath();
      ctx.fillStyle = face.fill;
      ctx.fill();
      ctx.strokeStyle = face.stroke;
      ctx.lineWidth = face.lineWidth;
      ctx.stroke();
      hitTargets.push({ pts, label: face.label, action: face.action, groundPos: face.groundPos });
    });

    towers.forEach(tw => {
      const th = Math.max(6, (tw.val / 20) * 80);
      const lp = proj(tw.x, -16 + th + 16, tw.z, cx, cy, scale);
      ctx.fillStyle = "#0F172A";
      ctx.fillRect(lp.x - 32, lp.y - 11, 64, 21);
      ctx.strokeStyle = tw.col;
      ctx.lineWidth = 2;
      ctx.strokeRect(lp.x - 32, lp.y - 11, 64, 21);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "800 11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tw.short + ": " + tw.val.toFixed(2), lp.x, lp.y);
    });

    let foundHit = null;
    if (mouseX >= 0 && mouseY >= 0 && !dragging) {
      for (let i = hitTargets.length - 1; i >= 0; i--) {
        const poly = hitTargets[i].pts;
        let inside = false;
        for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
          const xi = poly[a].x, yi = poly[a].y, xj = poly[b].x, yj = poly[b].y;
          if (((yi > mouseY) !== (yj > mouseY)) && (mouseX < (xj - xi) * (mouseY - yi) / ((yj - yi) || 1e-6) + xi)) {
            inside = !inside;
          }
        }
        if (inside) { foundHit = hitTargets[i]; break; }
      }
    }
    if (foundHit && foundHit.label) {
      canvas.style.cursor = foundHit.action ? "pointer" : "grab";
      tip.style.display = "block";
      tip.textContent = foundHit.label;
      tip.style.left = Math.min(W - 245, Math.max(8, mouseX + 12)) + "px";
      tip.style.top = Math.min(H - 65, Math.max(8, mouseY + 12)) + "px";
    } else {
      canvas.style.cursor = dragging ? "grabbing" : "grab";
      tip.style.display = "none";
    }

    if (loopAlive && st.loopToken === myLoopToken) {
      st.rafId = requestAnimationFrame(drawScene);
    }
  }

  function findHitAt(cxp, cyp) {
    for (let i = hitTargets.length - 1; i >= 0; i--) {
      const poly = hitTargets[i].pts;
      let inside = false;
      for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
        const xi = poly[a].x, yi = poly[a].y, xj = poly[b].x, yj = poly[b].y;
        if (((yi > cyp) !== (yj > cyp)) && (cxp < (xj - xi) * (cyp - yi) / ((yj - yi) || 1e-6) + xi)) {
          inside = !inside;
        }
      }
      if (inside) return hitTargets[i];
    }
    return null;
  }

  let downButton = 0;
  function onDown(e) {
    canvas.focus({ preventScroll: true });
    dragging = true;
    downButton = e.button;
    movedPx = 0;
    lastX = e.clientX;
    lastY = e.clientY;
  }

  let resizeDragging = false;
  let resizeStartY = 0;
  let resizeStartH = st.worldHeight;

  worldResizeGrip.onmousedown = e => {
    e.preventDefault();
    resizeDragging = true;
    resizeStartY = e.clientY;
    resizeStartH = st.worldHeight;
    vp.style.transition = "none";
  };
  worldResizeGrip.ondblclick = () => {
    vp.style.transition = "height 0.16s ease";
    applyWorldHeight(505);
  };

  function onWinMove(e) {
    if (resizeDragging) {
      applyWorldHeight(resizeStartH + (e.clientY - resizeStartY));
      return;
    }
    const rect = canvas.getBoundingClientRect();
    mouseX = e.clientX - rect.left;
    mouseY = e.clientY - rect.top;
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    movedPx += Math.hypot(dx, dy);
    if (movedPx >= 5) {
      st.autoSpin = false;
      btnSpin.classList.remove("active");
    }
    lastX = e.clientX;
    lastY = e.clientY;
    st.yaw += dx * 0.011;
    st.pitch = Math.max(-0.15, Math.min(1.25, st.pitch + dy * 0.009));
  }

  function onWinUp(e) {
    if (resizeDragging) {
      resizeDragging = false;
      vp.style.transition = "height 0.16s ease";
      return;
    }
    if (!dragging) return;
    dragging = false;
    if (movedPx < 5) {
      const rect = canvas.getBoundingClientRect();
      const cxp = e.clientX - rect.left;
      const cyp = e.clientY - rect.top;
      if (cxp >= 0 && cyp >= 0 && cxp <= rect.width && cyp <= rect.height) {
        const hit = findHitAt(cxp, cyp);
        if (hit && hit.action) {
          if (hit.action === "walk" && hit.groundPos) {
            st.targetX = hit.groundPos.x;
            st.targetZ = hit.groundPos.z;
          } else {
            const delta = downButton === 2 ? -1 : 1;
            const slotIdx = HOTBAR_ITEMS.findIndex(it => it.col === hit.action);
            if (slotIdx >= 0) {
              st.hotbarIdx = slotIdx;
              adjustItem(HOTBAR_ITEMS[slotIdx], delta, true);
            }
          }
        }
      }
    }
  }

  function onCanvasContext(e) { e.preventDefault(); }

  function onKeyDown(e) {
    if (st.chestOpen && e.code === "Escape") {
      st.chestOpen = false;
      chestModal.style.display = "none";
      return;
    }
    if (e.code === "KeyE") {
      e.preventDefault();
      st.chestOpen = !st.chestOpen;
      chestModal.style.display = st.chestOpen ? "flex" : "none";
      if (st.chestOpen) renderControls();
      return;
    }
    if (st.chestOpen) return;

    if (["KeyW","KeyA","KeyS","KeyD","ArrowUp","ArrowDown","ArrowLeft","ArrowRight","Space"].includes(e.code)) {
      e.preventDefault();
      st.keysHeld[e.code] = true;
      syncPadPressedStates();
      if (e.code === "Space" && st.steveY === 0) {
        st.steveVy = 5.4;
      }
    } else if (e.code === "KeyP") {
      st.animPlaying = !st.animPlaying;
      btnPlayPause.textContent = st.animPlaying ? "▶ Playing" : "⏸ Paused";
      btnPlayPause.classList.toggle("active", st.animPlaying);
    } else if (e.code === "KeyV") {
      e.preventDefault();
      toggleEnlargeHeight();
    } else if (e.code === "KeyF") {
      e.preventDefault();
      toggleFullscreenMode();
    } else if (e.code === "Escape" && st.pseudoFull) {
      toggleFullscreenMode();
    } else if (e.key >= "1" && e.key <= "9") {
      const nIdx = parseInt(e.key, 10) - 1;
      if (HOTBAR_ITEMS[nIdx]) {
        st.hotbarIdx = nIdx;
        if (HOTBAR_ITEMS[nIdx].kind === "chest") {
          st.chestOpen = !st.chestOpen;
          chestModal.style.display = st.chestOpen ? "flex" : "none";
          if (st.chestOpen) renderControls();
        }
        renderHotbar();
      }
    } else if (e.key === "=" || e.key === "+") {
      adjustItem(HOTBAR_ITEMS[st.hotbarIdx], +1, true);
    } else if (e.key === "-" || e.key === "_") {
      adjustItem(HOTBAR_ITEMS[st.hotbarIdx], -1, true);
    }
  }

  function syncPadPressedStates() {
    parentElement.querySelectorAll(".pad-btn").forEach(pb => {
      const dir = pb.dataset.dir;
      const k = pb.dataset.key;
      const isArrowMatch =
        (dir === "up" && st.keysHeld["ArrowUp"]) ||
        (dir === "down" && st.keysHeld["ArrowDown"]) ||
        (dir === "left" && st.keysHeld["ArrowLeft"]) ||
        (dir === "right" && st.keysHeld["ArrowRight"]);
      const active = !!(st.keysHeld[k] || st.keysHeld["pad_" + dir] || isArrowMatch || (dir === "jump" && st.steveY > 0));
      pb.classList.toggle("pressed", active);
    });
  }

  function onKeyUp(e) {
    delete st.keysHeld[e.code];
    syncPadPressedStates();
  }

  // Solid tactile D-Pad mouse & touch hold bindings
  parentElement.querySelectorAll(".pad-btn").forEach(pb => {
    const dir = pb.dataset.dir;
    pb.onpointerdown = e => {
      e.preventDefault();
      canvas.focus({ preventScroll: true });
      if (dir === "jump") {
        if (st.steveY === 0) st.steveVy = 5.4;
      } else {
        st.keysHeld["pad_" + dir] = true;
      }
      syncPadPressedStates();
    };
    const clearPad = () => {
      if (dir !== "jump") delete st.keysHeld["pad_" + dir];
      syncPadPressedStates();
    };
    pb.onpointerup = pb.onpointercancel = pb.onpointerleave = clearPad;
  });

  canvas.onmousedown = onDown;
  canvas.oncontextmenu = onCanvasContext;
  canvas.onmouseleave = () => { mouseX = -999; mouseY = -999; tip.style.display = "none"; };
  canvas.onwheel = e => {
    e.preventDefault();
    st.zoom = Math.max(0.65, Math.min(1.75, st.zoom * (e.deltaY < 0 ? 1.08 : 0.92)));
  };
  canvas.onkeydown = onKeyDown;
  canvas.onkeyup = onKeyUp;

  btnPlayPause.onclick = () => {
    st.animPlaying = !st.animPlaying;
    btnPlayPause.textContent = st.animPlaying ? "▶ Playing" : "⏸ Paused";
    btnPlayPause.classList.toggle("active", st.animPlaying);
  };
  btnSpeed.onclick = () => {
    st.animSpeed = 1.0;
    btnSpeed.textContent = "⚡ 1.0x";
  };
  btnSky.onclick = () => {
    st.dayMode = st.dayMode === "day" ? "dusk" : "day";
    vp.classList.toggle("dusk", st.dayMode === "dusk");
    btnSky.textContent = st.dayMode === "day" ? "☀️ Day" : "🌙 Dusk";
  };
  parentElement.querySelector("#camIso").onclick = () => { st.followCam = false; btnFollow.classList.remove("active"); st.yaw = -0.52; st.pitch = 0.42; st.zoom = 1.04; };
  btnFollow.onclick = () => { st.followCam = !st.followCam; btnFollow.classList.toggle("active", st.followCam); };
  parentElement.querySelector("#camTop").onclick = () => { st.followCam = false; btnFollow.classList.remove("active"); st.yaw = 0.0; st.pitch = 1.18; st.zoom = 0.96; };
  parentElement.querySelector("#btnZoomIn").onclick = () => { st.zoom = Math.min(1.75, st.zoom * 1.14); };
  parentElement.querySelector("#btnZoomOut").onclick = () => { st.zoom = Math.max(0.65, st.zoom * 0.88); };
  btnSpin.onclick = () => {
    st.autoSpin = !st.autoSpin;
    btnSpin.classList.toggle("active", st.autoSpin);
  };
  btnExpand.onclick = toggleEnlargeHeight;
  btnFull.onclick = toggleFullscreenMode;
  btnExitWorld.onclick = exitInterfaceMode;
  btnReopenWorld.onclick = () => reopenWorld(false);
  btnReopenEnlarge.onclick = () => reopenWorld(true);

  function onFullscreenChange() {
    syncEnlargeButtons();
    setTimeout(resizeCanvas, 50);
  }

  document.addEventListener("fullscreenchange", onFullscreenChange);
  window.addEventListener("mousemove", onWinMove);
  window.addEventListener("mouseup", onWinUp);
  window.addEventListener("resize", resizeCanvas);
  if (st.rafId) cancelAnimationFrame(st.rafId);
  st.rafId = requestAnimationFrame(drawScene);

  const cleanup = () => {
    loopAlive = false;
    if (st.rafId) {
      cancelAnimationFrame(st.rafId);
      st.rafId = null;
    }
    document.removeEventListener("fullscreenchange", onFullscreenChange);
    window.removeEventListener("mousemove", onWinMove);
    window.removeEventListener("mouseup", onWinUp);
    window.removeEventListener("resize", resizeCanvas);
  };
  parentElement.__gsCleanup = cleanup;
  return cleanup;
}
"""

_SIM_3D_COMPONENT = st.components.v2.component(
    "gradescope_3d_student_simulator",
    html=_SIM_3D_HTML,
    css=_SIM_3D_CSS,
    js=_SIM_3D_JS,
    isolate_styles=True,
)


def render_3d_student_simulator_stage(
    prof: dict,
    active_tech_name: str,
    sim_preds: dict[str, float],
    status_label: str,
    accent_hex: str,
):
    """Mount the bidirectional 3D Canvas + 3D Control Console component synced with Streamlit state."""
    overall_avg = float(np.mean([float(np.clip(sim_preds[t], 0.0, MAX_MARK)) for t in GRADE_TARGETS]))
    scene_payload = {
        "tech": str(active_tech_name),
        "profileLabel": str(st.session_state.get("active_profile_label", "Default Profile")),
        "status": str(status_label),
        "accent": str(accent_hex),
        "g1": round(float(sim_preds["G1"]), 2),
        "g2": round(float(sim_preds["G2"]), 2),
        "g3": round(float(sim_preds["G3"]), 2),
        "avg": round(overall_avg, 2),
        "profile": {
            col: (int(val) if col in FEATURE_NUM_BOUNDS else str(val))
            for col, val in prof.items()
        },
        "bounds": {col: [int(lo), int(hi)] for col, (lo, hi) in FEATURE_NUM_BOUNDS.items()},
        "catOpts": {col: list(opts) for col, opts in FEATURE_CAT_OPTIONS.items()},
        "labels": dict(LABELS),
    }
    return _SIM_3D_COMPONENT(
        key="sim_3d_stage",
        data=scene_payload,
        height="content",
        on_patch_change=lambda: None,
    )


def render_student_simulator_panel(
    active_tech_name: str,
    sim_preds: dict[str, float] | None = None,
    status_label: str = "Live Prediction",
    accent_hex: str = "#4F46E5",
):
    """Interactive 3D Student Simulator embedded on All 4 Techniques to drive dynamic predictions & gauges live."""
    prof = st.session_state["active_profile"]
    prof_lbl = st.session_state.get("active_profile_label", "Default Profile")

    with st.container(border=True):
        st.markdown(
            f'<p class="panel-heading">🎛️ 3D Interactive Student Simulator — {html.escape(active_tech_name)}</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="panel-sub">Active Profile: <b>{html.escape(prof_lbl)}</b> · '
            f'Study: <b>Level {int(prof["studytime"])}</b> · Failures: <b>{int(prof["failures"])}</b> · '
            f'Absences: <b>{int(prof["absences"])} days</b> · Weekend Alcohol: <b>Level {int(prof["Walc"])}</b> · '
            f'Adjust inputs directly inside the <b>3D Simulator</b> (click 3D Books, Graduation Crown, Failure Pad/Cubes, Absences Bar, Alcohol Pillars, or use the 3D Console controls) to update <b>{html.escape(active_tech_name)} — Live Prediction Gauges &amp; Metrics</b> immediately.</p>',
            unsafe_allow_html=True,
        )

        if sim_preds is not None:
            comp_res = render_3d_student_simulator_stage(
                prof=prof,
                active_tech_name=active_tech_name,
                sim_preds=sim_preds,
                status_label=status_label,
                accent_hex=accent_hex,
            )
            if comp_res is not None and getattr(comp_res, "patch", None):
                if _apply_3d_sim_patch(comp_res.patch):
                    st.rerun()

        def draw_sim_field(col_name: str):
            lbl = LABELS.get(col_name, col_name)
            w_key = f"sim_{col_name}"
            if col_name in FEATURE_NUM_BOUNDS:
                lo, hi = FEATURE_NUM_BOUNDS[col_name]
                st.slider(lbl, min_value=lo, max_value=hi, key=w_key, on_change=_sync_sim_field, args=(col_name,))
            else:
                st.selectbox(lbl, options=FEATURE_CAT_OPTIONS[col_name], key=w_key, on_change=_sync_sim_field, args=(col_name,))

        with st.expander("📋 Synced Quick Presets & 2D Form View (All 30 Features)", expanded=False):
            p_cols = st.columns(5)
            preset_specs = [
                ("🌟 Case 1", lambda: load_case_by_id("case_1"), "sim_preset_c1"),
                ("⚖️ Case 2", lambda: load_case_by_id("case_2"), "sim_preset_c2"),
                ("🚨 Case 3", lambda: load_case_by_id("case_3"), "sim_preset_c3"),
                ("🎉 Case 4", lambda: load_case_by_id("case_4"), "sim_preset_c4"),
                ("↺ Default", reset_simulator_profile, "sim_preset_def"),
            ]
            for box, (lbl, fn, k) in zip(p_cols, preset_specs):
                with box:
                    st.button(lbl, key=k, use_container_width=True, on_click=fn)

            sim_tabs = st.tabs(["📚 Academic & Attendance", "🍺 Lifestyle & Social", "🏠 Family Background", "🏫 Personal & School"])
            tab_groups = [
                ["studytime", "failures", "absences", "higher", "schoolsup", "paid", "traveltime", "reason"],
                ["Dalc", "Walc", "goout", "freetime", "activities", "romantic", "health"],
                ["Medu", "Fedu", "famrel", "famsup", "Mjob", "Fjob", "guardian", "famsize", "Pstatus"],
                ["school", "sex", "age", "address", "internet", "nursery"],
            ]
            for t_box, feat_list in zip(sim_tabs, tab_groups):
                with t_box:
                    for start in range(0, len(feat_list), 4):
                        chunk = feat_list[start : start + 4]
                        row_cols = st.columns(len(chunk))
                        for c_box, f_col in zip(row_cols, chunk):
                            with c_box:
                                draw_sim_field(f_col)


def render_smart_recommendations(active: dict):
    with st.container(border=True):
        st.markdown('<p class="panel-heading">💡 Smart Recommendations for Active Profile</p>', unsafe_allow_html=True)
        recs = []
        if active["studytime"] < 3:
            recs.append("📈 **Increase Study Time:** Aim for Level 3 (5–10 hours/week) or Level 4 (>10 hours/week).")
        if active["absences"] > 5:
            recs.append("🏫 **Improve Attendance:** Reducing absences directly lowers academic risk.")
        if active["failures"] > 0:
            recs.append("⚠️ **Targeted Tutoring:** Prior failures are the strongest negative indicator across G1, G2, and G3.")
        if active["higher"] == "no":
            recs.append("🎓 **Set Higher Ed Goal:** Higher-education aspiration strongly aligns with higher G1, G2, and G3.")
        if active["Dalc"] >= 2 or active["Walc"] >= 3:
            recs.append("🍺 **Reduce Alcohol Intake:** Lower Dalc/Walc improves predicted G1–G3 grades and Bayes Classification performance tier.")
        if not recs:
            recs.append("🌟 **Strong Profile!** Maintain current study, attendance, and lifestyle habits.")
        for start in range(0, len(recs), 3):
            chunk = recs[start : start + 3]
            r_cols = st.columns(len(chunk))
            for box, rec in zip(r_cols, chunk):
                with box:
                    st.info(rec)


def render_descriptive_analytics_eda():
    """Task 3: Descriptive statistical analysis and 4 purposeful EDA figures with proper labels, units, scales & mappings."""
    eda_specs = [
        ("G1", "Term 1 Grade (G1)", "0–20 points"),
        ("G2", "Term 2 Grade (G2)", "0–20 points"),
        ("G3", "Final Grade (G3)", "0–20 points"),
        ("absences", "School Absences", "days (0–32)"),
        ("studytime", "Weekly Study Time", "1 (<2h) to 4 (>10h)"),
        ("failures", "Past Class Failures", "count (0–3)"),
        ("Dalc", "Workday Alcohol", "1 (very low) to 5 (very high)"),
        ("Walc", "Weekend Alcohol", "1 (very low) to 5 (very high)"),
        ("goout", "Going Out Frequency", "1 (very low) to 5 (very high)"),
        ("freetime", "Free Time After School", "1 (very low) to 5 (very high)"),
        ("famrel", "Family Relationship Quality", "1 (very bad) to 5 (excellent)"),
        ("health", "Current Health Status", "1 (very bad) to 5 (very good)"),
        ("Medu", "Mother's Education", "0 (none) to 4 (higher ed)"),
        ("Fedu", "Father's Education", "0 (none) to 4 (higher ed)"),
        ("traveltime", "Home-School Travel Time", "1 (<15m) to 4 (>1h)"),
        ("age", "Student Age", "years (15–22)"),
    ]

    summary_rows = []
    for col, label, unit_scale in eda_specs:
        s = df[col].astype(float)
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        summary_rows.append({
            "Variable": label,
            "Scale / Unit": unit_scale,
            "Count (n)": int(s.count()),
            "Mean": round(float(s.mean()), 2),
            "SD": round(float(s.std()), 2),
            "Median": round(float(s.median()), 2),
            "IQR": round(q3 - q1, 2),
            "Min": round(float(s.min()), 2),
            "Max": round(float(s.max()), 2),
            "Skewness": round(float(s.skew()), 2),
        })

    q1_abs, q3_abs = float(df["absences"].quantile(0.25)), float(df["absences"].quantile(0.75))
    iqr_abs = q3_abs - q1_abs
    abs_fence = q3_abs + 1.5 * iqr_abs
    n_abs_outliers = int((df["absences"] > abs_fence).sum())
    n_g3_zero = int((df["G3"] == 0).sum())
    n_missing = int(df.isna().sum().sum())

    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    cat_rows = []
    for col in cat_cols:
        vc = df[col].value_counts()
        top_cat = str(vc.index[0])
        top_cnt = int(vc.iloc[0])
        top_pct = (top_cnt / max(len(df), 1)) * 100.0
        cat_rows.append({
            "Attribute": LABELS.get(col, col),
            "Code": col,
            "Categories": int(df[col].nunique()),
            "Most Frequent (Mode)": top_cat,
            "Mode Count": top_cnt,
            "Mode Share (%)": round(top_pct, 2),
            "All Category Counts": ", ".join(f"{k}: {int(v)}" for k, v in vc.items()),
        })

    with st.container(border=True):
        st.markdown('<p class="panel-heading">📋 Descriptive Statistical Analysis &amp; Variable Scales</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="panel-sub">Complete summary statistics across all 16 numeric variables and all 17 categorical variables on <code>student-por.csv</code> (all continuous values rounded to 2 decimal places).</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="signal-strip" style="margin-top:0; margin-bottom:12px;">
                <b>Data Quality &amp; Summary:</b>
                <b>{len(df):,}</b> unique students · <b>{df.shape[1]}</b> attributes (30 predictors + 3 targets: G1, G2, G3) ·
                Missing values: <b>{n_missing}</b> ·
                Tukey IQR Absence Outliers (&gt; {abs_fence:.2f} days): <b>{n_abs_outliers}</b> ·
                Zero-Final-Grade Anomalies (G3 = 0): <b>{n_g3_zero}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_complete_table(pd.DataFrame(summary_rows), caption="All 16 Numeric Variables — Complete Descriptive Statistics (2 Decimal Places)")
        render_complete_table(pd.DataFrame(cat_rows), caption="All 17 Categorical Variables — Complete Cohort Distributions (2 Decimal Places)")

    st.markdown("")

    # --- 4 Purposeful EDA Figures (Row-by-Row, Diagram-by-Diagram, Larger Full-Width Layout) ---

    # FIGURE 1: DISTRIBUTIONS (G1, G2 & G3 Histograms — 3 full-width responsive panels)
    with st.container(border=True):
        st.markdown('<p class="panel-heading">📊 Figure 1 (Distributions): Grade Distributions Across G1, G2 &amp; G3 (0–20 Points)</p>', unsafe_allow_html=True)
        grade_name_map = {"G1": "G1 (Term 1 Grade)", "G2": "G2 (Term 2 Grade)", "G3": "G3 (Final Grade)"}
        max_bin_cnt = int(max(df[t].value_counts().max() for t in GRADE_TARGETS)) + 15
        f1_cols = st.columns(3, gap="medium")
        for col_box, t in zip(f1_cols, GRADE_TARGETS):
            with col_box:
                t_df = pd.DataFrame({"Score": df[t].astype(int)})
                counts_df = (
                    t_df.groupby("Score", as_index=False)
                    .size()
                    .rename(columns={"size": "Students"})
                )
                t_mean = float(df[t].mean())
                bars_f1 = (
                    alt.Chart(counts_df)
                    .mark_bar(color=GRADE_COLORS[t], opacity=0.88, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Score:Q", scale=alt.Scale(domain=[-0.5, 20.5]), axis=alt.Axis(values=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]), title="Score (0–20 pts)"),
                        y=alt.Y("Students:Q", scale=alt.Scale(domain=[0, max_bin_cnt]), title="Students (n)" if t == "G1" else ""),
                        tooltip=[alt.Tooltip("Score:Q", title=f"{t} Score"), alt.Tooltip("Students:Q", title="Students")],
                    )
                )
                pass_r = alt.Chart(pd.DataFrame({"x": [PASS_MARK]})).mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[5, 4]).encode(x="x:Q")
                mean_r = alt.Chart(pd.DataFrame({"x": [t_mean]})).mark_rule(color="#0F172A", strokeWidth=1.8, strokeDash=[2, 2]).encode(x="x:Q")
                pass_lbl = alt.Chart(pd.DataFrame({"x": [PASS_MARK], "y": [max_bin_cnt * 0.94], "lbl": ["Pass 10.00"]})).mark_text(align="right", dx=-4, fontSize=11, fontWeight="bold", color="#DC2626").encode(x="x:Q", y="y:Q", text="lbl:N")
                mean_lbl = alt.Chart(pd.DataFrame({"x": [t_mean], "y": [max_bin_cnt * 0.85], "lbl": [f"Mean {t_mean:.2f}"]})).mark_text(align="left", dx=4, fontSize=11, fontWeight="bold", color="#0F172A").encode(x="x:Q", y="y:Q", text="lbl:N")

                st.altair_chart(
                    style_altair((bars_f1 + pass_r + mean_r + pass_lbl + mean_lbl).properties(height=360), title=grade_name_map[t]),
                    use_container_width=True,
                    theme=None,
                )

        render_chart_explanation(
            "Figure 1 Explanation (Grade Distributions Across G1, G2 & G3)",
            f"Each panel displays the full-cohort score distribution on the 0–20 point scale against the red <b>10.00-point</b> pass mark and black mean line. "
            f"<b>G1</b> (mean <b>{df['G1'].mean():.2f}</b>, median <b>{df['G1'].median():.2f}</b>, skew <b>{df['G1'].skew():.2f}</b>) is nearly symmetric, "
            f"<b>G2</b> (mean <b>{df['G2'].mean():.2f}</b>, median <b>{df['G2'].median():.2f}</b>, skew <b>{df['G2'].skew():.2f}</b>) shifts slightly upward, "
            f"and <b>G3</b> (mean <b>{df['G3'].mean():.2f}</b>, median <b>{df['G3'].median():.2f}</b>, skew <b>{df['G3'].skew():.2f}</b>) develops a pronounced left tail caused by <b>{n_g3_zero}</b> zero-score final grades.",
        )

    st.markdown("")

    # FIGURE 2: RELATIONSHIPS (Pearson Correlation Heatmap with G1, G2, G3)
    with st.container(border=True):
        st.markdown('<p class="panel-heading">🔗 Figure 2 (Relationships): Pearson Correlation Matrix with G1, G2 &amp; G3</p>', unsafe_allow_html=True)
        corr_vars = [
            ("failures", "Past Failures (0–3)"),
            ("studytime", "Weekly Study (1–4)"),
            ("Medu", "Mother's Edu (0–4)"),
            ("Fedu", "Father's Edu (0–4)"),
            ("Dalc", "Workday Alcohol (1–5)"),
            ("Walc", "Weekend Alcohol (1–5)"),
            ("absences", "Absences (days)"),
            ("goout", "Going Out (1–5)"),
            ("age", "Student Age (yrs)"),
            ("traveltime", "Commute Time (1–4)"),
            ("famrel", "Family Quality (1–5)"),
        ]
        corr_rows = []
        mean_abs_corr = {}
        for col, lbl in corr_vars:
            vals = []
            for g_col in GRADE_TARGETS:
                r_val = float(df[col].corr(df[g_col]))
                vals.append(r_val)
                corr_rows.append({"Feature": lbl, "Grade": g_col, "r": r_val, "r_label": f"{r_val:+.2f}"})
            mean_abs_corr[lbl] = float(np.mean(vals))

        corr_feat_order = sorted(mean_abs_corr.keys(), key=lambda k: mean_abs_corr[k], reverse=True)
        corr_df = pd.DataFrame(corr_rows)

        heat = (
            alt.Chart(corr_df)
            .mark_rect(cornerRadius=4, stroke="#FFFFFF", strokeWidth=2)
            .encode(
                x=alt.X("Grade:N", sort=GRADE_TARGETS, title="Target Grade (0–20 pts)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Feature:N", sort=corr_feat_order, title=""),
                color=alt.Color(
                    "r:Q",
                    title="Pearson r",
                    scale=alt.Scale(domain=[-0.45, 0, 0.45], range=["#DC2626", "#F8FAFC", "#4338CA"]),
                ),
                tooltip=["Feature:N", "Grade:N", alt.Tooltip("r:Q", title="Pearson r", format="+.2f")],
            )
        )
        heat_txt = (
            alt.Chart(corr_df)
            .mark_text(fontSize=12.5, fontWeight="bold")
            .encode(
                x=alt.X("Grade:N", sort=GRADE_TARGETS),
                y=alt.Y("Feature:N", sort=corr_feat_order),
                text="r_label:N",
                color=alt.condition("abs(datum.r) > 0.24", alt.value("#FFFFFF"), alt.value("#0F172A")),
            )
        )
        fig2 = style_altair(
            (heat + heat_txt).properties(height=420),
            title="Pearson Correlation (r) Between Student Features and G1, G2 & G3",
            show_grid=False,
        )
        st.altair_chart(fig2, use_container_width=True, theme=None)

        r_fail = float(df["failures"].corr(df["G3"]))
        r_study = float(df["studytime"].corr(df["G3"]))
        r_medu = float(df["Medu"].corr(df["G3"]))
        render_chart_explanation(
            "Figure 2 Explanation (Feature Relationships Across G1, G2 & G3)",
            f"Cells show Pearson correlation coefficients (<i>r</i>) from −1 to +1. <b>Past Failures</b> exhibits the strongest negative correlation across all three terms (r = <b>{r_fail:+.2f}</b> on G3), "
            f"followed by workday alcohol and absences. Conversely, <b>Weekly Study Time</b> (r = <b>{r_study:+.2f}</b>) and <b>Mother's Education</b> (r = <b>{r_medu:+.2f}</b>) "
            f"are the strongest positive academic drivers across G1, G2, and G3.",
        )

    st.markdown("")

    # FIGURE 3: GROUPS (Mapped Categorical / Ordinal Subgroups across G1, G2, G3)
    with st.container(border=True):
        st.markdown('<p class="panel-heading">👥 Figure 3 (Groups): Subgroup Comparison Across G1, G2 &amp; G3 (Mapped Labels)</p>', unsafe_allow_html=True)
        group_configs = {
            "Weekly Study Time Level": (
                "studytime",
                {1: "1: <2 hrs/wk", 2: "2: 2–5 hrs/wk", 3: "3: 5–10 hrs/wk", 4: "4: >10 hrs/wk"},
                ["1: <2 hrs/wk", "2: 2–5 hrs/wk", "3: 5–10 hrs/wk", "4: >10 hrs/wk"],
            ),
            "Higher Education Aspiration": (
                "higher",
                {"no": "No (No Higher Ed)", "yes": "Yes (Aims Higher Ed)"},
                ["No (No Higher Ed)", "Yes (Aims Higher Ed)"],
            ),
            "Mother's Education Level": (
                "Medu",
                {0: "0: None", 1: "1: Primary", 2: "2: 5th–9th", 3: "3: Secondary", 4: "4: Higher Ed"},
                ["0: None", "1: Primary", "2: 5th–9th", "3: Secondary", "4: Higher Ed"],
            ),
            "Address Type (Urban vs. Rural)": (
                "address",
                {"U": "Urban (U)", "R": "Rural (R)"},
                ["Urban (U)", "Rural (R)"],
            ),
            "School": (
                "school",
                {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"},
                ["Gabriel Pereira (GP)", "Mousinho da Silveira (MS)"],
            ),
        }
        sel_grp = st.selectbox("Select Grouping Variable (Mapped Categories)", list(group_configs.keys()), index=0, key="eda_group_select")
        g_col_name, g_map, g_order = group_configs[sel_grp]

        grp_df = df[[g_col_name] + GRADE_TARGETS].copy()
        grp_df["Group"] = grp_df[g_col_name].map(g_map)
        grp_agg = (
            grp_df.groupby("Group", as_index=False)
            .agg(Count=("G3", "count"), G1=("G1", "mean"), G2=("G2", "mean"), G3=("G3", "mean"))
        )
        grp_long = grp_agg.melt(id_vars=["Group", "Count"], value_vars=GRADE_TARGETS, var_name="Grade", value_name="Mean Score")

        grp_bars = (
            alt.Chart(grp_long)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Group:N", sort=g_order, title=sel_grp, axis=alt.Axis(labelAngle=0, labelLimit=240)),
                xOffset="Grade:N",
                y=alt.Y("Mean Score:Q", scale=alt.Scale(domain=[0, 20]), title="Group Mean Grade (0–20 points)"),
                color=alt.Color("Grade:N", sort=GRADE_TARGETS, scale=alt.Scale(domain=GRADE_TARGETS, range=[GRADE_COLORS[t] for t in GRADE_TARGETS]), legend=alt.Legend(orient="top")),
                tooltip=["Group:N", "Count:Q", "Grade:N", alt.Tooltip("Mean Score:Q", format=".2f")],
            )
            .properties(height=400)
        )
        grp_lbls = (
            alt.Chart(grp_long)
            .mark_text(dy=-8, fontSize=11.5, fontWeight="bold", color="#0F172A")
            .encode(
                x=alt.X("Group:N", sort=g_order),
                xOffset="Grade:N",
                y="Mean Score:Q",
                text=alt.Text("Mean Score:Q", format=".2f"),
            )
        )
        pass_r_f3 = alt.Chart(pd.DataFrame({"y": [PASS_MARK]})).mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[5, 4]).encode(y="y:Q")
        st.altair_chart(
            style_altair((grp_bars + grp_lbls + pass_r_f3), title=f"Mean G1, G2 & G3 by {sel_grp} (Red Line = Pass 10.00)", legend_orient="top"),
            use_container_width=True,
            theme=None,
        )

        best_g = grp_agg.loc[grp_agg["G3"].idxmax()]
        worst_g = grp_agg.loc[grp_agg["G3"].idxmin()]
        render_chart_explanation(
            "Figure 3 Explanation (Subgroup Grade Differences)",
            f"Comparing mapped subgroups for <b>{html.escape(sel_grp)}</b> shows that <b>{html.escape(str(best_g['Group']))}</b> (n = <b>{int(best_g['Count'])}</b>) "
            f"achieves the highest mean scores across all three terms (G1/G2/G3: <b>{best_g['G1']:.2f} / {best_g['G2']:.2f} / {best_g['G3']:.2f}</b>), "
            f"outperforming <b>{html.escape(str(worst_g['Group']))}</b> (n = <b>{int(worst_g['Count'])}</b>; <b>{worst_g['G1']:.2f} / {worst_g['G2']:.2f} / {worst_g['G3']:.2f}</b>) "
            f"by <b>{best_g['G3'] - worst_g['G3']:.2f}</b> G3 points.",
        )

    st.markdown("")

    # FIGURE 4: UNUSUAL OBSERVATIONS (Box Plots of Absences IQR Outliers & G3 Grade Outliers)
    with st.container(border=True):
        st.markdown('<p class="panel-heading">⚠️ Figure 4 (Unusual Observations): Box Plots of School Absences &amp; Final Grade (G3) Outliers</p>', unsafe_allow_html=True)
        anom_df = df[["absences", "G1", "G2", "G3", "failures", "studytime"]].copy()
        anom_df["Attendance Group"] = np.where(
            anom_df["absences"] > abs_fence,
            f"High-Absence Outlier (>{abs_fence:.2f} days, n={n_abs_outliers})",
            f"Typical Attendance (≤{abs_fence:.2f} days, n={len(anom_df) - n_abs_outliers})",
        )
        anom_df["Cohort"] = f"All Students (n={len(anom_df)})"

        # Box Plot 1: School Absences showing Tukey 1.5xIQR upper outliers (> 15.00 days)
        abs_box = (
            alt.Chart(anom_df)
            .mark_boxplot(
                extent=1.5,
                size=46,
                color="#4338CA",
                median={"color": "#FFFFFF", "strokeWidth": 2.5},
                outliers={"size": 80, "color": "#F59E0B", "opacity": 0.9},
            )
            .encode(
                x=alt.X("absences:Q", scale=alt.Scale(domain=[-0.5, 34]), title="School Absences (days)"),
                y=alt.Y("Cohort:N", title=""),
                tooltip=["Cohort:N", "absences:Q", "G3:Q"],
            )
            .properties(height=180)
        )
        fence_rule_bp = alt.Chart(pd.DataFrame({"x": [abs_fence]})).mark_rule(color="#D97706", strokeDash=[5, 4], strokeWidth=2.2).encode(x="x:Q")
        fence_lbl_bp = alt.Chart(pd.DataFrame({"x": [abs_fence], "lbl": [f"IQR Upper Fence: {abs_fence:.2f} days"]})).mark_text(align="left", dx=6, dy=-58, fontSize=11.5, fontWeight="bold", color="#B45309").encode(x="x:Q", text="lbl:N")

        st.altair_chart(
            style_altair((abs_box + fence_rule_bp + fence_lbl_bp), title="Box Plot A: School Absences (days) — Q1 = 0.00, Median = 2.00, Q3 = 6.00 & 21 Upper-Tail Outliers (> 15.00 days)"),
            use_container_width=True,
            theme=None,
        )

        # Box Plot 2: Final Grade G3 comparing Typical vs High-Absence groups (revealing Zero-G3 anomalies)
        grp_order_f4 = [
            f"Typical Attendance (≤{abs_fence:.2f} days, n={len(anom_df) - n_abs_outliers})",
            f"High-Absence Outlier (>{abs_fence:.2f} days, n={n_abs_outliers})",
        ]
        g3_box = (
            alt.Chart(anom_df)
            .mark_boxplot(
                extent=1.5,
                size=44,
                median={"color": "#FFFFFF", "strokeWidth": 2.5},
                outliers={"size": 85, "color": "#DC2626", "opacity": 0.9},
            )
            .encode(
                x=alt.X("G3:Q", scale=alt.Scale(domain=[-0.5, 20.5]), title="Final Grade G3 (0–20 points)"),
                y=alt.Y("Attendance Group:N", sort=grp_order_f4, title="", axis=alt.Axis(labelLimit=280)),
                color=alt.Color(
                    "Attendance Group:N",
                    sort=grp_order_f4,
                    scale=alt.Scale(domain=grp_order_f4, range=["#6366F1", "#F59E0B"]),
                    legend=None,
                ),
                tooltip=["Attendance Group:N", "G3:Q", "G1:Q", "absences:Q"],
            )
            .properties(height=240)
        )
        pass_rule_bp = alt.Chart(pd.DataFrame({"x": [PASS_MARK]})).mark_rule(color="#DC2626", strokeDash=[5, 4], strokeWidth=2.2).encode(x="x:Q")
        pass_lbl_bp = alt.Chart(pd.DataFrame({"x": [PASS_MARK], "lbl": ["Pass Mark: 10.00"]})).mark_text(align="left", dx=6, dy=-82, fontSize=11.5, fontWeight="bold", color="#DC2626").encode(x="x:Q", text="lbl:N")

        st.altair_chart(
            style_altair((g3_box + pass_rule_bp + pass_lbl_bp), title="Box Plot B: Final Grade G3 by Attendance Tier — Lower-Tail Anomalies (Red) & Median Shift"),
            use_container_width=True,
            theme=None,
        )

        q1_g3_typ, med_g3_typ, q3_g3_typ = anom_df.loc[anom_df["absences"] <= abs_fence, "G3"].quantile([0.25, 0.5, 0.75])
        q1_g3_out, med_g3_out, q3_g3_out = anom_df.loc[anom_df["absences"] > abs_fence, "G3"].quantile([0.25, 0.5, 0.75])
        mean_g3_out = float(anom_df.loc[anom_df["absences"] > abs_fence, "G3"].mean())
        mean_g3_typ = float(anom_df.loc[(anom_df["absences"] <= abs_fence) & (anom_df["G3"] > 0), "G3"].mean())
        g3_zero_g1 = float(anom_df.loc[anom_df["G3"] == 0, "G1"].mean())
        g3_low_outliers = int((anom_df.loc[anom_df["absences"] <= abs_fence, "G3"] < (q1_g3_typ - 1.5 * (q3_g3_typ - q1_g3_typ))).sum())
        render_chart_explanation(
            "Figure 4 Explanation (Box-Plot Outlier Analysis)",
            f"<b>Box Plot A (Absences):</b> Uses Tukey's 1.5×IQR fence (Q1 = <b>{q1_abs:.2f}</b>, Median = <b>{float(anom_df['absences'].median()):.2f}</b>, "
            f"Q3 = <b>{q3_abs:.2f}</b>, upper fence = <b>{abs_fence:.2f} days</b>) to flag <b>{n_abs_outliers}</b> high-absence outliers (amber dots, up to <b>32 days</b>). "
            f"<b>Box Plot B (Final Grade G3):</b> Shows high-absence students drop in median G3 from <b>{med_g3_typ:.2f}</b> (Q1–Q3: {q1_g3_typ:.2f}–{q3_g3_typ:.2f}; typical non-zero mean = <b>{mean_g3_typ:.2f}</b>) "
            f"down to <b>{med_g3_out:.2f}</b> (Q1–Q3: {q1_g3_out:.2f}–{q3_g3_out:.2f}; mean = <b>{mean_g3_out:.2f}</b>), while exposing <b>{g3_low_outliers}</b> extreme low-grade outliers "
            f"below the left whisker (including <b>{n_g3_zero}</b> zero-score <b>G3 = 0.00</b> anomalies averaging Term 1 score <b>{g3_zero_g1:.2f}</b>).",
        )


def render_best_technique_decision():
    regs = bundle["regressors"]
    nb_art = bundle["bayes_metrics"]
    ranked_regs = sorted(regs.items(), key=lambda kv: (kv[1]["avg_rank"], kv[1]["test_mae"]))
    winner_name, winner_art = ranked_regs[0]
    runner_name, runner_art = ranked_regs[1]
    third_name, third_art = ranked_regs[2]

    baseline_mae = bundle["baseline_mae"]
    baseline_mape = bundle["baseline_mape"]
    baseline_da = bundle["baseline_da"]
    mae_improve = baseline_mae - winner_art["test_mae"]
    mape_improve = baseline_mape - winner_art["test_mape"]
    da_improve = winner_art["test_da"] - baseline_da

    bayes_acc = nb_art["test_acc"]
    bayes_f1 = nb_art["test_f1"]
    overall_spread = bayes_summary_df["Average_Overall_Grade"].max() - bayes_summary_df["Average_Overall_Grade"].min()

    # Keep Directional Accuracy & per-grade MAEs (G1, G2, G3) in the table & verdict; exclude DA from the line graph
    all_rows = []
    for name, art in ranked_regs:
        bt = art["by_target"]
        all_rows.append({
            "Technique": name,
            "Type": "Supervised (Regression)",
            "G1 MAE": round(bt["G1"]["test_mae"], 2),
            "G2 MAE": round(bt["G2"]["test_mae"], 2),
            "G3 MAE": round(bt["G3"]["test_mae"], 2),
            "Test MAE": round(art["test_mae"], 2),
            "Test RMSE": round(art["test_rmse"], 2),
            "Test MAPE (%)": round(art["test_mape"], 2),
            "Test R²": round(art["test_r2"], 2),
            "Directional Acc. (%)": round(art["test_da"], 2),
            "Suitability": (
                "🏆 Best & Most Accurate" if name == winner_name
                else ("Strong Runner-Up" if name == runner_name else "Higher Error in High Dimensions")
            ),
        })
    nb_bt = nb_art["by_target"]
    all_rows.append({
        "Technique": "Bayes Classification",
        "Type": "Supervised (Probabilistic Classification)",
        "G1 MAE": round(nb_bt["G1"]["test_mae"], 2),
        "G2 MAE": round(nb_bt["G2"]["test_mae"], 2),
        "G3 MAE": round(nb_bt["G3"]["test_mae"], 2),
        "Test MAE": round(nb_art["test_mae"], 2),
        "Test RMSE": round(nb_art["test_rmse"], 2),
        "Test MAPE (%)": round(nb_art["test_mape"], 2),
        "Test R²": round(nb_art["test_r2"], 2),
        "Directional Acc. (%)": round(nb_art["test_da"], 2),
        "Suitability": f"Probabilistic Tier Classifier (Acc = {bayes_acc:.2f}%, F1 = {bayes_f1:.2f})",
    })

    metrics_df = pd.DataFrame(all_rows)
    tech_order = metrics_df["Technique"].tolist()
    tech_color_map = {
        "Support Vector Machine (SVM)": "#EF4F36",
        "Linear Regression": "#4338CA",
        "K-Nearest Neighbour (KNN)": "#2563EB",
        "Bayes Classification": "#10B981",
    }
    tech_colors = [tech_color_map[t] for t in tech_order]

    # Build long-format data for MAE, RMSE, MAPE (%), R² (Directional Accuracy excluded from graph)
    metric_specs = [
        ("Test MAE", "MAE", True, "{:.2f}"),
        ("Test RMSE", "RMSE", True, "{:.2f}"),
        ("Test MAPE (%)", "MAPE (%)", True, "{:.2f}%"),
        ("Test R²", "R²", False, "{:.2f}"),
    ]
    metric_order = [m[1] for m in metric_specs]

    long_rows = []
    for idx, (col, m_lbl, lower_better, fmt) in enumerate(metric_specs):
        vals = metrics_df[col].astype(float)
        vmin, vmax = float(vals.min()), float(vals.max())
        span = vmax - vmin
        ranks = vals.rank(ascending=lower_better, method="min").astype(int)
        for r_idx, row in metrics_df.iterrows():
            raw_v = float(row[col])
            if span < 1e-9:
                perf_score = 100.0
            elif lower_better:
                perf_score = 25.0 + 70.0 * ((vmax - raw_v) / span)
            else:
                perf_score = 25.0 + 70.0 * ((raw_v - vmin) / span)
            long_rows.append({
                "Technique": row["Technique"],
                "Metric": m_lbl,
                "MetricOrder": idx,
                "TechOrder": tech_order.index(row["Technique"]),
                "RawValue": raw_v,
                "PerformanceScore": round(perf_score, 2),
                "ExactLabel": fmt.format(raw_v),
                "Rank": f"#{int(ranks.loc[r_idx])}",
            })
    long_df = pd.DataFrame(long_rows)

    def render_cursor_interactive_bar_chart(
        selected_view: str,
        focus_metric: str,
        is_relative: bool,
        show_labels: bool,
    ):
        """Render a responsive SVG bar chart with cursor wheel/box zoom and bottom-edge height drag resize."""
        if focus_metric != "All 4 Metrics (Full View)":
            m_name = focus_metric.replace("Zoom: ", "")
            sub_df = long_df[long_df["Metric"] == m_name].copy()
            if selected_view != "All Techniques Together":
                sub_df = sub_df[sub_df["Technique"] == selected_view].copy()
            vals = sub_df["RawValue"].astype(float)
            vmin, vmax = float(vals.min()), float(vals.max())
            y_lo = 0.0 if vmin >= 0 else round(vmin * 1.15, 2)
            y_hi = round(max(vmax * 1.20, 0.10), 2)
            c_title = f"{m_name} Across Techniques"
            y_title = f"{m_name} (Exact Value)"
            categories = [t for t in tech_order if t in sub_df["Technique"].values]
            series_list = [{"name": t, "color": tech_color_map[t]} for t in categories]
            bars_data = [
                {
                    "cat": str(r["Technique"]),
                    "series": str(r["Technique"]),
                    "color": tech_color_map[str(r["Technique"])],
                    "val": float(r["RawValue"]),
                    "exact": str(r["ExactLabel"]),
                    "rank": str(r["Rank"]),
                    "score": float(r["PerformanceScore"]),
                    "metric": str(r["Metric"]),
                }
                for _, r in sub_df.iterrows()
            ]
            grouped_by_cat = False
        else:
            y_col = "PerformanceScore" if is_relative else "RawValue"
            y_title = "Performance Score (0–100, Higher = Better)" if is_relative else "Metric Value"
            if is_relative:
                y_lo, y_hi = 0.0, 110.0
            else:
                vmin = float(long_df["RawValue"].min())
                vmax = float(long_df["RawValue"].max())
                y_lo = 0.0 if vmin >= 0 else round(vmin - 0.5, 2)
                y_hi = float(math.ceil(vmax + 2.0))

            categories = metric_order
            if selected_view == "All Techniques Together":
                plot_df = long_df.copy()
                c_title = (
                    "All 4 Techniques Across MAE, RMSE, MAPE (%) & R² — Relative Performance"
                    if is_relative
                    else "All 4 Techniques Across MAE, RMSE, MAPE (%) & R²"
                )
                series_list = [{"name": t, "color": tech_color_map[t]} for t in tech_order]
                grouped_by_cat = True
            else:
                plot_df = long_df[long_df["Technique"] == selected_view].copy()
                c_title = f"{selected_view} — MAE, RMSE, MAPE (%) & R²"
                series_list = [{"name": selected_view, "color": tech_color_map.get(selected_view, "#4338CA")}]
                grouped_by_cat = False

            bars_data = [
                {
                    "cat": str(r["Metric"]),
                    "series": str(r["Technique"]),
                    "color": tech_color_map.get(str(r["Technique"]), "#4338CA"),
                    "val": float(r[y_col]),
                    "exact": str(r["ExactLabel"]),
                    "rank": str(r["Rank"]),
                    "score": float(r["PerformanceScore"]),
                    "metric": str(r["Metric"]),
                }
                for _, r in plot_df.iterrows()
            ]

        payload = {
            "title": c_title,
            "yTitle": y_title,
            "yLo": float(y_lo),
            "yHi": float(y_hi),
            "categories": categories,
            "series": series_list,
            "grouped": grouped_by_cat,
            "showLabels": bool(show_labels),
            "bars": bars_data,
        }
        payload_json = json.dumps(payload).replace("</", "<\\/")

        base_height = 445
        chart_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    background: transparent;
    color: #0F172A;
    user-select: none;
  }}
  .card {{
    position: relative;
    width: 100%;
    height: 100%;
    background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFF 100%);
    border: 1.5px solid #D8E0FA;
    border-bottom: 4px solid #C7D2FE;
    border-radius: 16px;
    box-shadow: inset 0 1.5px 0 #FFFFFF, 0 14px 28px -8px rgba(49, 46, 129, 0.12);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .header {{
    padding: 12px 18px 4px 18px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .title {{
    font-size: 15px;
    font-weight: 800;
    color: #0F172A;
  }}
  .status-pill {{
    font-size: 11.5px;
    font-weight: 700;
    color: #312E81;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 3px 10px;
  }}
  .legend {{
    padding: 4px 18px 6px 18px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    font-weight: 600;
    color: #1E293B;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .legend-swatch {{
    width: 11px;
    height: 11px;
    border-radius: 3px;
    display: inline-block;
  }}
  .svg-wrap {{
    position: relative;
    flex: 1 1 auto;
    min-height: 220px;
    width: 100%;
    padding: 0 8px;
  }}
  svg {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }}
  .tooltip {{
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.95);
    color: #FFFFFF;
    padding: 8px 11px;
    border-radius: 9px;
    font-size: 12px;
    line-height: 1.45;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.25);
    z-index: 9999;
    display: none;
    max-width: 260px;
  }}
  .resize-grip {{
    height: 22px;
    background: linear-gradient(180deg, #F8FAFC 0%, #EEF2FF 100%);
    border-top: 1px solid #E0E7FF;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    font-size: 11.5px;
    font-weight: 700;
    color: #4338CA;
    cursor: ns-resize;
    flex-shrink: 0;
  }}
  .resize-grip:hover {{
    background: #E0E7FF;
    color: #312E81;
  }}
</style>
</head>
<body>
<div id="card" class="card" style="height:{base_height - 6}px;">
  <div class="header">
    <div id="chartTitle" class="title"></div>
    <div id="rangeBadge" class="status-pill"></div>
  </div>
  <div id="legendRow" class="legend"></div>
  <div id="svgWrap" class="svg-wrap">
    <svg id="chartSvg" xmlns="http://www.w3.org/2000/svg"></svg>
  </div>
  <div id="resizeGrip" class="resize-grip" title="Drag up or down with cursor to resize graph">
    ⇕ Drag edge with cursor to enlarge / resize · Scroll or drag bars to zoom Y · Double-click to reset
  </div>
</div>
<div id="tooltip" class="tooltip"></div>

<script>
(function() {{
  const DATA = {payload_json};
  const card = document.getElementById("card");
  const svgWrap = document.getElementById("svgWrap");
  const svg = document.getElementById("chartSvg");
  const legendRow = document.getElementById("legendRow");
  const chartTitle = document.getElementById("chartTitle");
  const rangeBadge = document.getElementById("rangeBadge");
  const tooltip = document.getElementById("tooltip");
  const resizeGrip = document.getElementById("resizeGrip");

  chartTitle.textContent = DATA.title;
  if (DATA.series.length > 1) {{
    legendRow.innerHTML = DATA.series.map(s =>
      `<span class="legend-item"><span class="legend-swatch" style="background:${{s.color}}"></span>${{s.name}}</span>`
    ).join("");
  }} else {{
    legendRow.style.display = "none";
  }}

  let yMin = DATA.yLo;
  let yMax = DATA.yHi;
  let cardHeight = {base_height - 6};
  let dragBox = null;
  let isResizing = false;
  let resizeStartY = 0;
  let resizeStartH = cardHeight;

  function syncIframeHeight(h) {{
    const frameH = h + 6;
    card.style.height = h + "px";
    try {{
      if (window.frameElement) {{
        window.frameElement.style.height = frameH + "px";
        window.frameElement.height = frameH;
        let p = window.frameElement.parentElement;
        for (let i = 0; i < 3 && p; i++) {{
          if (p.style && p.style.height) p.style.height = frameH + "px";
          p = p.parentElement;
        }}
      }}
    }} catch (e) {{}}
  }}

  function niceTicks(lo, hi, targetCount) {{
    const span = Math.max(hi - lo, 0.02);
    const rawStep = span / Math.max(targetCount, 2);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let nice = 1;
    if (norm > 5) nice = 10;
    else if (norm > 2.5) nice = 5;
    else if (norm > 1.5) nice = 2;
    const step = Math.max(nice * mag, 0.01);
    const start = Math.ceil(lo / step - 1e-9) * step;
    const ticks = [];
    for (let v = start; v <= hi + step * 0.001; v += step) {{
      if (v >= lo - 1e-6 && v <= hi + 1e-6) ticks.push(Number(v.toFixed(6)));
    }}
    if (lo <= 0 && hi >= 0 && !ticks.some(t => Math.abs(t) < 1e-6)) ticks.unshift(0);
    return ticks;
  }}

  let plotGeom = {{ x: 64, y: 18, w: 600, h: 250 }};

  function render() {{
    const W = Math.max(svgWrap.clientWidth - 16, 360);
    const H = Math.max(svgWrap.clientHeight, 220);
    svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

    const padL = 62, padR = 20, padT = 22, padB = 34;
    const pw = Math.max(W - padL - padR, 120);
    const ph = Math.max(H - padT - padB, 100);
    plotGeom = {{ x: padL, y: padT, w: pw, h: ph }};

    rangeBadge.textContent = `Y: ${{yMin.toFixed(2)}} – ${{yMax.toFixed(2)}} (Scroll / Drag Zoom · Height: ${{Math.round(cardHeight)}}px)`;

    const yScale = v => padT + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
    const ticks = niceTicks(yMin, yMax, Math.min(8, Math.max(4, Math.floor(ph / 42))));

    let out = [];
    out.push(`<defs><clipPath id="plotClip"><rect x="${{padL}}" y="${{padT}}" width="${{pw}}" height="${{ph}}" /></clipPath><style>.bar-rect:hover{{filter:brightness(1.12);}}</style></defs>`);
    out.push(`<rect x="${{padL}}" y="${{padT}}" width="${{pw}}" height="${{ph}}" fill="#FFFFFF" />`);

    ticks.forEach(t => {{
      const py = yScale(t);
      const isZero = Math.abs(t) < 1e-6;
      out.push(`<line x1="${{padL}}" y1="${{py}}" x2="${{padL + pw}}" y2="${{py}}" stroke="${{isZero ? '#94A3B8' : '#E2E8F0'}}" stroke-width="${{isZero ? 1.4 : 1}}" />`);
      out.push(`<text x="${{padL - 8}}" y="${{py + 4}}" text-anchor="end" font-size="11.5" font-weight="600" fill="#475569">${{t.toFixed(2)}}</text>`);
    }});

    out.push(`<text x="16" y="${{padT + ph / 2}}" transform="rotate(-90, 16, ${{padT + ph / 2}})" text-anchor="middle" font-size="12" font-weight="700" fill="#1E293B">${{DATA.yTitle}}</text>`);

    const cats = DATA.categories;
    const slotW = pw / Math.max(cats.length, 1);
    const seriesNames = DATA.series.map(s => s.name);
    const yZeroPx = yScale(0);

    let barNodes = [];
    let lblNodes = [];

    function push3DBar(bx, topY, bw, bh, baseColor, barDataAttr) {{
      const dx = Math.min(8, Math.max(4, bw * 0.22));
      const dy = Math.min(6, Math.max(3, bw * 0.16));
      const botY = topY + bh;
      const rightX = bx + bw;
      barNodes.push(
        `<g class="bar-rect" ${{barDataAttr}} style="cursor:pointer; transition:filter 0.14s;">` +
        `<polygon points="${{bx + 2}},${{topY + 2}} ${{bx + bw + dx}},${{topY + 2}} ${{bx + bw + dx + 3}},${{botY + 3}} ${{bx + 4}},${{botY + 3}}" fill="rgba(15,23,42,0.09)" />` +
        `<polygon points="${{bx}},${{topY}} ${{bx + dx}},${{topY - dy}} ${{rightX + dx}},${{topY - dy}} ${{rightX}},${{topY}}" fill="${{baseColor}}" />` +
        `<polygon points="${{bx}},${{topY}} ${{bx + dx}},${{topY - dy}} ${{rightX + dx}},${{topY - dy}} ${{rightX}},${{topY}}" fill="#FFFFFF" fill-opacity="0.28" />` +
        `<polygon points="${{rightX}},${{topY}} ${{rightX + dx}},${{topY - dy}} ${{rightX + dx}},${{botY - dy}} ${{rightX}},${{botY}}" fill="${{baseColor}}" />` +
        `<polygon points="${{rightX}},${{topY}} ${{rightX + dx}},${{topY - dy}} ${{rightX + dx}},${{botY - dy}} ${{rightX}},${{botY}}" fill="#0F172A" fill-opacity="0.24" />` +
        `<rect x="${{bx}}" y="${{topY}}" width="${{bw}}" height="${{bh}}" rx="2.5" fill="${{baseColor}}" />` +
        `<line x1="${{bx + 1}}" y1="${{topY + 1}}" x2="${{rightX - 1}}" y2="${{topY + 1}}" stroke="rgba(255,255,255,0.60)" stroke-width="1.4" />` +
        `</g>`
      );
      return dy;
    }}

    cats.forEach((cat, cIdx) => {{
      const cx = padL + cIdx * slotW;
      if (cIdx > 0) {{
        out.push(`<line x1="${{cx}}" y1="${{padT}}" x2="${{cx}}" y2="${{padT + ph}}" stroke="#F1F5F9" stroke-width="1" />`);
      }}
      out.push(`<text x="${{cx + slotW / 2}}" y="${{padT + ph + 20}}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">${{cat}}</text>`);

      const catBars = DATA.bars.filter(b => b.cat === cat);
      const groupPad = Math.min(slotW * 0.16, 28);
      const availW = Math.max(slotW - groupPad * 2, 16);

      if (DATA.grouped) {{
        const nS = seriesNames.length;
        const gap = Math.min(availW * 0.10, 10);
        const bw = Math.max((availW - gap * (nS - 1)) / nS - 3, 6);
        catBars.forEach(b => {{
          const sIdx = Math.max(0, seriesNames.indexOf(b.series));
          const bx = cx + groupPad + sIdx * (bw + gap);
          const byVal = yScale(b.val);
          const topY = Math.min(byVal, yZeroPx);
          const bh = Math.max(Math.abs(yZeroPx - byVal), 1.5);
          const barDataAttr = `data-tech="${{b.series}}" data-metric="${{b.metric}}" data-exact="${{b.exact}}" data-rank="${{b.rank}}" data-score="${{b.score.toFixed(2)}}"`;
          const dy = push3DBar(bx, topY, bw, bh, b.color, barDataAttr);
          if (DATA.showLabels) {{
            const ly = Math.max(topY - dy - 5, padT + 12);
            lblNodes.push(`<text x="${{bx + bw / 2 + 2}}" y="${{ly}}" text-anchor="middle" font-size="11" font-weight="700" fill="#0F172A">${{b.exact}}</text>`);
          }}
        }});
      }} else if (catBars.length > 0) {{
        const b = catBars[0];
        const bw = Math.min(availW * 0.58, 104);
        const bx = cx + (slotW - bw) / 2;
        const byVal = yScale(b.val);
        const topY = Math.min(byVal, yZeroPx);
        const bh = Math.max(Math.abs(yZeroPx - byVal), 1.5);
        const barDataAttr = `data-tech="${{b.series}}" data-metric="${{b.metric}}" data-exact="${{b.exact}}" data-rank="${{b.rank}}" data-score="${{b.score.toFixed(2)}}"`;
        const dy = push3DBar(bx, topY, bw, bh, b.color, barDataAttr);
        if (DATA.showLabels) {{
          const ly = Math.max(topY - dy - 6, padT + 13);
          lblNodes.push(`<text x="${{bx + bw / 2 + 3}}" y="${{ly}}" text-anchor="middle" font-size="12" font-weight="700" fill="#0F172A">${{b.exact}}</text>`);
        }}
      }}
    }});

    out.push(`<g clip-path="url(#plotClip)">${{barNodes.join("")}}</g>`);
    out.push(`<g clip-path="url(#plotClip)">${{lblNodes.join("")}}</g>`);
    out.push(`<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT + ph}}" stroke="#CBD5E1" stroke-width="1.2" />`);
    out.push(`<line x1="${{padL}}" y1="${{padT + ph}}" x2="${{padL + pw}}" y2="${{padT + ph}}" stroke="#CBD5E1" stroke-width="1.2" />`);

    if (dragBox) {{
      const yA = Math.max(padT, Math.min(padT + ph, Math.min(dragBox.startY, dragBox.curY)));
      const yB = Math.max(padT, Math.min(padT + ph, Math.max(dragBox.startY, dragBox.curY)));
      const boxH = Math.max(yB - yA, 2);
      const valHi = (yMin + ((padT + ph - yA) / ph) * (yMax - yMin)).toFixed(2);
      const valLo = (yMin + ((padT + ph - yB) / ph) * (yMax - yMin)).toFixed(2);
      out.push(`<rect x="${{padL}}" y="${{yA}}" width="${{pw}}" height="${{boxH}}" fill="rgba(99, 102, 241, 0.16)" stroke="#4338CA" stroke-width="1.5" stroke-dasharray="5,4" />`);
      out.push(`<text x="${{padL + 10}}" y="${{Math.max(yA + 16, padT + 16)}}" font-size="11.5" font-weight="800" fill="#312E81">Zoom: ${{valLo}} – ${{valHi}}</text>`);
    }}

    svg.innerHTML = out.join("");
  }}

  svg.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const py = Math.max(plotGeom.y, Math.min(plotGeom.y + plotGeom.h, e.clientY - rect.top));
    const ratioFromBottom = (plotGeom.y + plotGeom.h - py) / Math.max(plotGeom.h, 1);
    const anchor = yMin + ratioFromBottom * (yMax - yMin);
    const factor = e.deltaY < 0 ? 0.84 : 1.19;
    const minSpan = 0.25;
    let newMin = anchor - (anchor - yMin) * factor;
    let newMax = anchor + (yMax - anchor) * factor;
    if (DATA.yLo >= 0) {{
      newMin = Math.max(0.0, newMin);
    }} else {{
      newMin = Math.max(DATA.yLo * 1.2, newMin);
    }}
    newMax = Math.min(DATA.yHi * 1.15, newMax);
    if (newMax - newMin < minSpan) {{
      newMax = newMin + minSpan;
    }}
    yMin = newMin;
    yMax = newMax;
    render();
  }}, {{ passive: false }});

  svg.addEventListener("mousedown", (e) => {{
    if (e.button !== 0) return;
    const rect = svg.getBoundingClientRect();
    const py = e.clientY - rect.top;
    if (py >= plotGeom.y && py <= plotGeom.y + plotGeom.h) {{
      dragBox = {{ startY: py, curY: py }};
    }}
  }});

  window.addEventListener("mousemove", (e) => {{
    if (isResizing) {{
      const nextH = Math.max(300, Math.min(920, resizeStartH + (e.clientY - resizeStartY)));
      cardHeight = nextH;
      syncIframeHeight(nextH);
      render();
      return;
    }}
    if (dragBox) {{
      const rect = svg.getBoundingClientRect();
      dragBox.curY = e.clientY - rect.top;
      render();
    }}
  }});

  window.addEventListener("mouseup", () => {{
    if (isResizing) {{
      isResizing = false;
      document.body.style.cursor = "";
    }}
    if (dragBox) {{
      const yA = Math.max(plotGeom.y, Math.min(plotGeom.y + plotGeom.h, Math.min(dragBox.startY, dragBox.curY)));
      const yB = Math.max(plotGeom.y, Math.min(plotGeom.y + plotGeom.h, Math.max(dragBox.startY, dragBox.curY)));
      if (yB - yA >= 14) {{
        const newHi = yMin + ((plotGeom.y + plotGeom.h - yA) / plotGeom.h) * (yMax - yMin);
        const newLo = yMin + ((plotGeom.y + plotGeom.h - yB) / plotGeom.h) * (yMax - yMin);
        if (newHi - newLo >= 0.08) {{
          yMin = Math.max(DATA.yLo >= 0 ? 0.0 : DATA.yLo, newLo);
          yMax = newHi;
        }}
      }}
      dragBox = null;
      render();
    }}
  }});

  svg.addEventListener("dblclick", () => {{
    yMin = DATA.yLo;
    yMax = DATA.yHi;
    render();
  }});

  svg.addEventListener("mousemove", (e) => {{
    if (dragBox || isResizing) {{
      tooltip.style.display = "none";
      return;
    }}
    const target = e.target;
    if (target && target.classList && target.classList.contains("bar-rect")) {{
      const tech = target.getAttribute("data-tech");
      const metric = target.getAttribute("data-metric");
      const exact = target.getAttribute("data-exact");
      const rank = target.getAttribute("data-rank");
      const score = target.getAttribute("data-score");
      tooltip.innerHTML =
        `<div style="font-weight:800; margin-bottom:3px; color:#A5B4FC;">${{tech}}</div>` +
        `<div>Metric: <b>${{metric}}</b></div>` +
        `<div>Exact Value: <b>${{exact}}</b> (Rank <b>${{rank}}</b>)</div>` +
        `<div>Relative Score: <b>${{score}} / 100.00</b></div>`;
      tooltip.style.left = Math.min(window.innerWidth - 260, e.clientX + 14) + "px";
      tooltip.style.top = Math.max(8, e.clientY - 24) + "px";
      tooltip.style.display = "block";
    }} else {{
      tooltip.style.display = "none";
    }}
  }});

  svg.addEventListener("mouseleave", () => {{
    tooltip.style.display = "none";
  }});

  resizeGrip.addEventListener("mousedown", (e) => {{
    e.preventDefault();
    isResizing = true;
    resizeStartY = e.clientY;
    resizeStartH = cardHeight;
    document.body.style.cursor = "ns-resize";
  }});

  const ro = new ResizeObserver(() => render());
  ro.observe(svgWrap);
  syncIframeHeight(cardHeight);
  render();
}})();
</script>
</body>
</html>"""
        components.html(chart_html, height=base_height)

    with st.container(border=True):
        st.markdown('<p class="panel-heading">🏆 Technique Comparison &amp; Best Model Decision (G1, G2 &amp; G3)</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="panel-sub">Evaluation across all 4 techniques over <b>G1, G2, and G3</b> on <code>student-por.csv</code> '
            f'(Directional Accuracy measures above/below cohort mean grade = {bundle["train_mean"]:.2f} and is retained in the table &amp; verdict).</p>',
            unsafe_allow_html=True,
        )

        reason_map = {
            "Support Vector Machine (SVM)": (
                "SVR's RBF kernel and ε-insensitive margin capture nonlinear patterns and resist grade outliers, "
                "achieving the lowest prediction error, highest R², and strong directional consistency without distance degradation across 56 encoded features."
            ),
            "Linear Regression": (
                "Linear Regression generalizes cleanly across 649 rows with transparent feature weights, low percentage error, "
                "and reliable fit above the mean baseline."
            ),
            "K-Nearest Neighbour (KNN)": (
                "KNN captures local peer neighborhoods effectively around similar student profiles."
            ),
        }

        st.markdown(
            f"""
            <div class="verdict-box">
                <div style="font-size:15.5px; font-weight:800; color:#312E81; margin-bottom:6px;">
                    🏆 Best &amp; Most Accurate Predictive Technique: {html.escape(winner_name)}
                </div>
                <p style="margin:0 0 6px 0; font-size:13.5px; color:#1E293B;">
                    <b>Error &amp; Fit Accuracy (All Grades G1, G2 &amp; G3):</b> Achieves overall Test MAE <b>{winner_art['test_mae']:.2f}</b>
                    ({mae_improve:+.2f} vs. baseline {baseline_mae:.2f}; G1 = <b>{winner_art['by_target']['G1']['test_mae']:.2f}</b>,
                    G2 = <b>{winner_art['by_target']['G2']['test_mae']:.2f}</b>, G3 = <b>{winner_art['by_target']['G3']['test_mae']:.2f}</b>),
                    Test RMSE <b>{winner_art['test_rmse']:.2f}</b>, Test MAPE <b>{winner_art['test_mape']:.2f}%</b>
                    ({mape_improve:+.2f}% better than baseline {baseline_mape:.2f}%), and Test R² <b>{winner_art['test_r2']:.2f}</b>.
                </p>
                <p style="margin:0 0 6px 0; font-size:13.5px; color:#1E293B;">
                    <b>Directional Accuracy:</b> Correctly predicts above/below cohort mean <b>{winner_art['test_da']:.2f}%</b> of the time
                    ({da_improve:+.2f}% vs. baseline {baseline_da:.2f}%), ahead of <b>{html.escape(runner_name)}</b>
                    ({runner_art['test_da']:.2f}%, MAE {runner_art['test_mae']:.2f}) and <b>{html.escape(third_name)}</b>
                    ({third_art['test_da']:.2f}%, MAE {third_art['test_mae']:.2f}).
                </p>
                <p style="margin:0 0 6px 0; font-size:13.5px; color:#1E293B;">
                    <b>Why It Is Most Suitable:</b> {html.escape(reason_map[winner_name])}
                </p>
                <p style="margin:0; font-size:13.5px; color:#1E293B;">
                    <b>Role of Bayes Classification:</b> Evaluated via posterior probability-weighted expected grades across G1, G2, and G3 (MAE <b>{nb_art['test_mae']:.2f}</b>, R² <b>{nb_art['test_r2']:.2f}</b>),
                    Gaussian Naive Bayes classifies students into 3 performance tiers spanning <b>{overall_spread:.2f}</b> grade points across G1–G3 (Hold-Out Accuracy = <b>{bayes_acc:.2f}%</b>, Weighted F1 = <b>{bayes_f1:.2f}</b>)—serving as the probabilistic risk-tier companion to <b>{html.escape(winner_name)}</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_complete_table(metrics_df, caption="Complete Technique Performance Table (2 Decimal Places)")

        # --- Dropdown & Enlarge/Zoom Controls ---
        st.markdown("")
        dd1, dd2, dd3 = st.columns([1.35, 1.1, 1.05], gap="medium")
        with dd1:
            selected_view = st.selectbox(
                "Select Technique to Plot (All Together or One by One)",
                options=["All Techniques Together"] + tech_order,
                index=0,
                key="cmp_line_tech_dropdown",
            )
        with dd2:
            focus_metric = st.selectbox(
                "Zoom / Focus Metric",
                options=["All 4 Metrics (Full View)", "Zoom: MAE", "Zoom: RMSE", "Zoom: MAPE (%)", "Zoom: R²"],
                index=0,
                key="cmp_line_focus_dropdown",
            )
        with dd3:
            y_scale_mode = st.selectbox(
                "Y-Axis Scale",
                options=["Exact Metric Values", "Relative Performance Score (0–100)"],
                index=0,
                key="cmp_line_scale_dropdown",
                disabled=(focus_metric != "All 4 Metrics (Full View)"),
            )

        is_relative = (y_scale_mode == "Relative Performance Score (0–100)") and (focus_metric == "All 4 Metrics (Full View)")
        st.session_state.setdefault("cmp_show_labels", False)

        tb1, tb2 = st.columns([1.05, 2.95], gap="medium")
        with tb1:
            show_labels = st.toggle("🏷️ Show Exact Labels", key="cmp_show_labels")
        with tb2:
            st.markdown(
                "<div style='padding:8px 12px; background:#EEF2FF; border:1px solid #C7D2FE; border-radius:10px; "
                "font-size:12.5px; font-weight:600; color:#312E81;'>"
                "🖱️ <b>Cursor Controls:</b> Drag the bottom border up/down to resize graph height · "
                "Scroll or drag vertically inside the bars to zoom Y-axis · Double-click chart to reset"
                "</div>",
                unsafe_allow_html=True,
            )

        render_cursor_interactive_bar_chart(
            selected_view=selected_view,
            focus_metric=focus_metric,
            is_relative=is_relative,
            show_labels=show_labels,
        )

        render_chart_explanation(
            "How to Enlarge & Track Values Using Your Cursor",
            "<b>1. Drag Bottom Border to Enlarge Height:</b> Place your cursor on the bottom edge of the chart and drag down to enlarge the height smoothly up to 920px. "
            "<b>2. Scroll or Drag Inside Bars to Magnify:</b> Place your cursor over the bars and scroll/pinch (or click-and-drag a selection box) to magnify smaller metrics like MAE, RMSE, and R². Double-click inside the graph to reset zoom. "
            "<b>3. Preset Metric Zoom:</b> Choose <b>Zoom: MAE</b>, <b>Zoom: RMSE</b>, <b>Zoom: MAPE (%)</b>, or <b>Zoom: R²</b> to focus on one metric directly.",
        )


def compute_case_statistical_inference(case_id: str) -> dict:
    """Compute real scipy.stats inferential test results and empirical distributions for each case."""
    grade_avg = df[GRADE_TARGETS].mean(axis=1)
    cohort_mean = float(grade_avg.mean())

    if case_id == "case_1":
        mask = (df["studytime"] >= 3) & (df["failures"] == 0)
        sub = grade_avg[mask]
        ref = grade_avg[~mask]
        t_stat, p_val = stats.ttest_ind(sub, ref, equal_var=False, alternative="greater")
        test_name = "Welch Two-Sample t-Test (One-Tailed, α = 0.05)"
        df_val = float(len(sub) - 1)
        h0_val = float(ref.mean())
        h0_label = f"Rest of Cohort Mean = {h0_val:.2f}"
        sub_label = f"High-Study & 0-Failure Peers (n={len(sub)})"
        ref_label = f"Remaining Cohort (n={len(ref)})"
        accent = "#4338CA"
    elif case_id == "case_2":
        mask = (df["studytime"] == 2) & (df["absences"] >= 2) & (df["absences"] <= 6)
        sub = grade_avg[mask]
        ref = grade_avg
        t_stat, p_val = stats.ttest_1samp(sub, popmean=cohort_mean, alternative="two-sided")
        test_name = "One-Sample t-Test vs. Cohort Mean (Two-Tailed, α = 0.05)"
        df_val = float(len(sub) - 1)
        h0_val = cohort_mean
        h0_label = f"Cohort Mean (μ₀) = {h0_val:.2f}"
        sub_label = f"Moderate Study & Attendance Peers (n={len(sub)})"
        ref_label = f"Full Cohort Baseline (n={len(ref)})"
        accent = "#2563EB"
    elif case_id == "case_3":
        mask = (df["failures"] >= 1) & ((df["studytime"] == 1) | (df["absences"] >= 8))
        sub = grade_avg[mask]
        ref = grade_avg[df["failures"] == 0]
        t_stat, p_val = stats.ttest_1samp(sub, popmean=PASS_MARK, alternative="less")
        test_name = "One-Sample t-Test vs. Pass Benchmark (Left-Tailed, α = 0.05)"
        df_val = float(len(sub) - 1)
        h0_val = float(PASS_MARK)
        h0_label = f"Pass Threshold (μ₀) = {h0_val:.2f}"
        sub_label = f"At-Risk Peer Subgroup (n={len(sub)})"
        ref_label = f"Zero-Failure Cohort (n={len(ref)})"
        accent = "#DC2626"
    else:
        sub_mask = (df["Walc"] >= 4) & (df["goout"] >= 4)
        ref_mask = (df["Walc"] <= 2) & (df["goout"] <= 3)
        sub = grade_avg[sub_mask]
        ref = grade_avg[ref_mask]
        t_stat, p_val = stats.ttest_ind(sub, ref, equal_var=False, alternative="less")
        test_name = "Welch Two-Sample t-Test: Heavy Alcohol & Outings vs. Light Peers (Left-Tailed, α = 0.05)"
        df_val = float(len(sub) - 1)
        h0_val = float(ref.mean())
        h0_label = f"Light-Alcohol Peers Mean (μ_light) = {h0_val:.2f}"
        sub_label = f"Heavy Alcohol & Frequent Outings (n={len(sub)})"
        ref_label = f"Light Alcohol & Balanced Outings (n={len(ref)})"
        accent = "#D97706"

    sub_mean = float(sub.mean())
    sub_sd = float(sub.std(ddof=1))
    se = sub_sd / math.sqrt(len(sub))
    t_crit = float(stats.t.ppf(0.975, df=len(sub) - 1))
    ci_lo = sub_mean - t_crit * se
    ci_hi = sub_mean + t_crit * se

    reject = bool(float(p_val) < 0.05)
    decision = "Reject H₀" if reject else "Fail to Reject H₀"
    p_str = f"{float(p_val):.2f}"

    return {
        "test_name": test_name,
        "n_sub": int(len(sub)),
        "n_ref": int(len(ref)),
        "sub_mean": sub_mean,
        "sub_sd": sub_sd,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "h0_val": h0_val,
        "h0_label": h0_label,
        "sub_label": sub_label,
        "ref_label": ref_label,
        "t_stat": float(t_stat),
        "df_val": df_val,
        "p_val": float(p_val),
        "p_str": p_str,
        "reject": reject,
        "decision": decision,
        "accent": accent,
        "sub_series": sub,
        "ref_series": ref,
    }


def build_case_distribution_diagram(inf: dict, case_short: str, pred_mean: float) -> alt.Chart:
    """Build Diagram 1: empirical subgroup vs. cohort grade distribution with 95% CI and H0 benchmark."""
    bins = np.arange(0, 21, 1)
    sub_counts, _ = np.histogram(np.clip(inf["sub_series"], 0, 20), bins=bins)
    ref_counts, _ = np.histogram(np.clip(inf["ref_series"], 0, 20), bins=bins)
    sub_pct = (sub_counts / max(len(inf["sub_series"]), 1)) * 100.0
    ref_pct = (ref_counts / max(len(inf["ref_series"]), 1)) * 100.0

    rows = []
    for idx in range(len(bins) - 1):
        mid = float(bins[idx]) + 0.5
        rows.append({"GradeBin": mid, "Range": f"{int(bins[idx])}–{int(bins[idx+1])}", "Group": inf["ref_label"], "Share (%)": float(ref_pct[idx]), "Count": int(ref_counts[idx])})
        rows.append({"GradeBin": mid, "Range": f"{int(bins[idx])}–{int(bins[idx+1])}", "Group": inf["sub_label"], "Share (%)": float(sub_pct[idx]), "Count": int(sub_counts[idx])})
    hist_df = pd.DataFrame(rows)
    y_max = float(max(hist_df["Share (%)"].max() * 1.18, 10.0))

    grp_domain = [inf["ref_label"], inf["sub_label"]]
    grp_colors = ["#94A3B8", inf["accent"]]

    ci_band = (
        alt.Chart(pd.DataFrame({"x1": [inf["ci_lo"]], "x2": [inf["ci_hi"]], "y1": [0.0], "y2": [y_max]}))
        .mark_rect(opacity=0.14, color=inf["accent"])
        .encode(x=alt.X("x1:Q", scale=alt.Scale(domain=[0, 20])), x2="x2:Q", y=alt.Y("y1:Q", scale=alt.Scale(domain=[0, y_max])), y2="y2:Q")
    )

    bars = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.58, width=15, clip=True)
        .encode(
            x=alt.X("GradeBin:Q", scale=alt.Scale(domain=[0, 20]), title="Average Grade Across G1, G2 & G3 (0–20)"),
            y=alt.Y("Share (%):Q", scale=alt.Scale(domain=[0, y_max]), title="Share of Students (%)"),
            y2=alt.datum(0),
            color=alt.Color("Group:N", sort=grp_domain, scale=alt.Scale(domain=grp_domain, range=grp_colors), legend=alt.Legend(orient="top", title="Distribution Group")),
            tooltip=["Group:N", alt.Tooltip("Range:N", title="Grade Bin"), alt.Tooltip("Count:Q", title="Students"), alt.Tooltip("Share (%):Q", format=".2f")],
        )
    )

    markers_df = pd.DataFrame([
        {"x": inf["h0_val"], "Marker": f"H₀ Benchmark ({inf['h0_val']:.2f})"},
        {"x": inf["sub_mean"], "Marker": f"Subgroup Mean ({inf['sub_mean']:.2f})"},
        {"x": pred_mean, "Marker": f"{case_short} Predicted Mean ({pred_mean:.2f})"},
    ])
    m_domain = markers_df["Marker"].tolist()
    m_colors = ["#0F172A", inf["accent"], "#059669"]

    rules = (
        alt.Chart(markers_df)
        .mark_rule(strokeWidth=2.5, strokeDash=[6, 4])
        .encode(
            x="x:Q",
            color=alt.Color("Marker:N", sort=m_domain, scale=alt.Scale(domain=m_domain, range=m_colors), legend=alt.Legend(orient="bottom", title="Statistical Reference Markers")),
            tooltip=["Marker:N"],
        )
    )

    return style_altair(
        (ci_band + bars + rules).properties(height=360).resolve_scale(color="independent"),
        title=f"Diagram 1: Empirical Distribution, 95% CI [{inf['ci_lo']:.2f}, {inf['ci_hi']:.2f}] & {inf['decision']}",
        legend_orient="top",
    )


def render_real_case_hypothesis_testing():
    summary_rows = []
    chart_rows = []
    case_evals = []

    for case in STUDENT_CASES:
        prof = build_case_profile(case)
        row_df = pd.DataFrame([prof], columns=X.columns)

        lr_preds = {
            t: float(np.clip(bundle["regressors"]["Linear Regression"]["by_target"][t]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))
            for t in GRADE_TARGETS
        }
        knn_preds = {
            t: float(np.clip(bundle["regressors"]["K-Nearest Neighbour (KNN)"]["by_target"][t]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))
            for t in GRADE_TARGETS
        }
        svm_preds = {
            t: float(np.clip(bundle["regressors"]["Support Vector Machine (SVM)"]["by_target"][t]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))
            for t in GRADE_TARGETS
        }

        nb_pipe_overall = bayes_metrics["overall_pipeline"]
        nb_tier = str(nb_pipe_overall.predict(row_df)[0])
        nb_probs = dict(zip(nb_pipe_overall.classes_, nb_pipe_overall.predict_proba(row_df)[0]))
        nb_conf = float(nb_probs.get(nb_tier, 0.0) * 100.0)
        nb_info = tier_meta[nb_tier]

        lr_mean = float(np.mean(list(lr_preds.values())))
        knn_mean = float(np.mean(list(knn_preds.values())))
        svm_mean = float(np.mean(list(svm_preds.values())))
        pred_mean = float(np.mean([lr_mean, knn_mean, svm_mean]))

        inf = compute_case_statistical_inference(case["id"])

        reg_matches = sum(case["expected_min"] <= val <= case["expected_max"] for val in (lr_mean, knn_mean, svm_mean))
        tier_match = nb_tier == case["expected_tier"]

        if reg_matches == 3 and tier_match:
            verdict, badge_cls = "Confirmed (4/4)", "badge-ok"
        elif reg_matches >= 2 or (reg_matches >= 1 and tier_match):
            verdict, badge_cls = f"Partially Confirmed ({reg_matches + int(tier_match)}/4)", "badge-partial"
        else:
            verdict, badge_cls = f"Not Confirmed ({reg_matches + int(tier_match)}/4)", "badge-miss"

        summary_rows.append({
            "Student Case": case["short_name"],
            "Expected (G1–G3)": f"≥ {case['expected_min']:.2f}" if case["expected_max"] == 20.0 else ("< 10.00" if case["expected_min"] == 0.0 else f"{case['expected_min']:.2f}–{case['expected_max']:.2f}"),
            "Linear Reg (G1 / G2 / G3)": f"{lr_preds['G1']:.2f} / {lr_preds['G2']:.2f} / {lr_preds['G3']:.2f}",
            "KNN (G1 / G2 / G3)": f"{knn_preds['G1']:.2f} / {knn_preds['G2']:.2f} / {knn_preds['G3']:.2f}",
            "SVM (G1 / G2 / G3)": f"{svm_preds['G1']:.2f} / {svm_preds['G2']:.2f} / {svm_preds['G3']:.2f}",
            "Bayes Classification": f"{nb_tier} ({nb_conf:.2f}%)",
            "t-Stat & p-Value": f"t = {inf['t_stat']:+.2f}, p = {inf['p_str']}" + (" (< 0.01)" if inf["p_val"] < 0.01 else ""),
            "Statistical Conclusion": inf["decision"],
            "Model Verdict": verdict,
        })

        for t_lbl, preds_dict in [("Linear Regression", lr_preds), ("KNN (k=5)", knn_preds), ("SVM (SVR)", svm_preds)]:
            for g_col in GRADE_TARGETS:
                chart_rows.append({"Case": case["short_name"], "Technique": t_lbl, "Grade": g_col, "Predicted": preds_dict[g_col]})

        case_evals.append({
            "case": case, "lr": lr_preds, "knn": knn_preds, "svm": svm_preds,
            "pred_mean": pred_mean, "inf": inf,
            "nb_tier": nb_tier, "nb_conf": nb_conf, "nb_info": nb_info,
            "verdict": verdict, "badge_cls": badge_cls,
        })

    active_case_id = st.session_state["active_case"]
    st.markdown('<p class="nav-label">Select Student Case (Statistical Inference)</p>', unsafe_allow_html=True)
    case_nav_cols = st.columns(len(CASE_NAV))
    for col_box, (cid, clabel) in zip(case_nav_cols, CASE_NAV):
        with col_box:
            st.button(
                clabel,
                key=f"case_nav_{cid}",
                use_container_width=True,
                type="primary" if active_case_id == cid else "secondary",
                on_click=set_case,
                args=(cid,),
            )

    st.markdown("")

    chart_df = pd.DataFrame(chart_rows)
    case_order = [c["short_name"] for c in STUDENT_CASES]
    tech_order = ["Linear Regression", "KNN (k=5)", "SVM (SVR)"]

    if active_case_id == "all_cases":
        with st.container(border=True):
            st.markdown('<p class="panel-heading">📊 All 4 Cases Summary &amp; Cross-Case Comparison (G1, G2 &amp; G3 Across All 4 Techniques)</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="panel-sub">Side-by-side summary testing all 4 realistic student situations across G1, G2, and G3 using Linear Regression, K-Nearest Neighbour (KNN), Support Vector Machine (SVM), and Bayes Classification.</p>',
                unsafe_allow_html=True,
            )

            render_complete_table(pd.DataFrame(summary_rows))

            st.markdown("**Predicted G1, G2 & G3 Across 4 Real Student Cases (Red Dashed Line = Pass Mark 10.00)**")
            case_grade_cols = st.columns(3, gap="medium")
            for col_box, g_col in zip(case_grade_cols, GRADE_TARGETS):
                with col_box:
                    sub_cdf = chart_df[chart_df["Grade"] == g_col].copy()
                    bars = (
                        alt.Chart(sub_cdf)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, clip=True)
                        .encode(
                            x=alt.X("Case:N", title="", sort=case_order, axis=alt.Axis(labelAngle=-12, labelLimit=180, labelPadding=8)),
                            xOffset="Technique:N",
                            y=alt.Y("Predicted:Q", scale=alt.Scale(domain=[0, 20]), title="Predicted Grade (0–20)" if g_col == "G1" else ""),
                            y2=alt.datum(0),
                            color=alt.Color(
                                "Technique:N", sort=tech_order,
                                scale=alt.Scale(domain=tech_order, range=["#4338CA", "#2563EB", "#059669"]),
                                legend=alt.Legend(orient="top", title="Technique"),
                            ),
                            tooltip=["Case:N", "Grade:N", "Technique:N", alt.Tooltip("Predicted:Q", format=".2f")],
                        )
                    )
                    bar_lbls = (
                        alt.Chart(sub_cdf)
                        .mark_text(dy=-7, fontSize=10.5, fontWeight="bold", color="#0F172A")
                        .encode(
                            x=alt.X("Case:N", sort=case_order),
                            xOffset="Technique:N",
                            y="Predicted:Q",
                            text=alt.Text("Predicted:Q", format=".2f"),
                        )
                    )
                    pass_rule = alt.Chart(pd.DataFrame({"y": [PASS_MARK]})).mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[5, 4]).encode(y="y:Q")
                    st.altair_chart(
                        style_altair((bars + bar_lbls + pass_rule).properties(height=340), title=f"{g_col} Predictions", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )
    else:
        selected_ev = next((ev for ev in case_evals if ev["case"]["id"] == active_case_id), case_evals[0])
        sc = selected_ev["case"]

        with st.container(border=True):
            st.markdown(
                f'<p class="panel-heading">🧪 Statistical Inferential Analysis — {html.escape(sc["title"])}</p>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="panel-sub">Hypothesis test (H₀ vs. H₁) evaluating predicted G1, G2, and G3 grades plus Bayes Classification performance tier for the selected student scenario.</p>',
                unsafe_allow_html=True,
            )

            t_left, t_right = st.columns([1.18, 1.12], gap="large")
            with t_left:
                st.markdown(
                    f"""
                    <div class="case-card">
                        <span class="{selected_ev['badge_cls']}">{html.escape(selected_ev['verdict'])}</span>
                        <h4 style="margin:8px 0 6px 0; color:#0F172A;">{html.escape(sc['title'])}</h4>
                        <p style="margin:0 0 8px 0;"><b>Student Situation:</b> {html.escape(sc['story'])}</p>
                        <p style="margin:0 0 6px 0;"><b>Null Hypothesis (H₀):</b> {html.escape(sc['h0'])}</p>
                        <p style="margin:0;"><b>Test Hypothesis (H₁):</b> {html.escape(sc['h1'])}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"⚡ Load {sc['short_name']} & Inspect Across All 4 Techniques",
                    key=f"btn_load_{sc['id']}",
                    use_container_width=True,
                    on_click=load_case_and_open_model,
                    args=(sc["id"], "4 Techniques"),
                )
            with t_right:
                nb_i = selected_ev["nb_info"]
                lr_vals = f"{selected_ev['lr']['G1']:.2f} / {selected_ev['lr']['G2']:.2f} / {selected_ev['lr']['G3']:.2f}"
                knn_vals = f"{selected_ev['knn']['G1']:.2f} / {selected_ev['knn']['G2']:.2f} / {selected_ev['knn']['G3']:.2f}"
                svm_vals = f"{selected_ev['svm']['G1']:.2f} / {selected_ev['svm']['G2']:.2f} / {selected_ev['svm']['G3']:.2f}"
                lr_mean_v = float(np.mean(list(selected_ev["lr"].values())))
                knn_mean_v = float(np.mean(list(selected_ev["knn"].values())))
                svm_mean_v = float(np.mean(list(selected_ev["svm"].values())))
                nb_avg_vals = f"{nb_i['avg_g1']:.2f} / {nb_i['avg_g2']:.2f} / {nb_i['avg_g3']:.2f}"

                st.markdown(
                    f"""
                    <div style="display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px;">
                        <div class="metric-3d-card" style="margin-bottom:0;">
                            <div style="color:#4338CA; font-weight:700; font-size:13px; margin-bottom:6px;">📐 Linear Reg (G1 / G2 / G3)</div>
                            <div style="color:#0F172A; font-weight:800; font-size:19px; line-height:1.3; word-break:break-word;">{lr_vals}</div>
                            <div style="display:inline-block; margin-top:8px; background:#EEF2FF; color:#312E81; border:1px solid #C7D2FE; border-radius:999px; padding:2px 10px; font-size:12px; font-weight:700;">
                                Mean: {lr_mean_v:.2f} / 20.00
                            </div>
                        </div>
                        <div class="metric-3d-card" style="margin-bottom:0;">
                            <div style="color:#4338CA; font-weight:700; font-size:13px; margin-bottom:6px;">🎯 KNN (G1 / G2 / G3)</div>
                            <div style="color:#0F172A; font-weight:800; font-size:19px; line-height:1.3; word-break:break-word;">{knn_vals}</div>
                            <div style="display:inline-block; margin-top:8px; background:#EEF2FF; color:#312E81; border:1px solid #C7D2FE; border-radius:999px; padding:2px 10px; font-size:12px; font-weight:700;">
                                Mean: {knn_mean_v:.2f} / 20.00
                            </div>
                        </div>
                        <div class="metric-3d-card" style="margin-bottom:0;">
                            <div style="color:#4338CA; font-weight:700; font-size:13px; margin-bottom:6px;">⚡ SVM (G1 / G2 / G3)</div>
                            <div style="color:#0F172A; font-weight:800; font-size:19px; line-height:1.3; word-break:break-word;">{svm_vals}</div>
                            <div style="display:inline-block; margin-top:8px; background:#EEF2FF; color:#312E81; border:1px solid #C7D2FE; border-radius:999px; padding:2px 10px; font-size:12px; font-weight:700;">
                                Mean: {svm_mean_v:.2f} / 20.00
                            </div>
                        </div>
                        <div class="metric-3d-card" style="margin-bottom:0;">
                            <div style="color:#4338CA; font-weight:700; font-size:13px; margin-bottom:6px;">🎲 Bayes Classification</div>
                            <div style="color:#0F172A; font-weight:800; font-size:17px; line-height:1.3; word-break:break-word;">{html.escape(selected_ev['nb_tier'])}</div>
                            <div style="display:inline-block; margin-top:8px; background:{nb_i['bg']}; color:{nb_i['accent']}; border:1px solid {nb_i['border']}; border-radius:999px; padding:2px 10px; font-size:12px; font-weight:700;">
                                Confidence: {selected_ev['nb_conf']:.2f}% · Avg: {nb_avg_vals}
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            sel_case_df = chart_df[chart_df["Case"] == sc["short_name"]].copy()
            sel_bars = (
                alt.Chart(sel_case_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, clip=True)
                .encode(
                    x=alt.X("Grade:N", sort=GRADE_TARGETS, title="Grade Term", axis=alt.Axis(labelAngle=0)),
                    xOffset="Technique:N",
                    y=alt.Y("Predicted:Q", scale=alt.Scale(domain=[0, 20]), title="Predicted Grade (0–20)"),
                    y2=alt.datum(0),
                    color=alt.Color(
                        "Technique:N",
                        sort=tech_order,
                        scale=alt.Scale(domain=tech_order, range=["#4338CA", "#2563EB", "#059669"]),
                        legend=alt.Legend(orient="top", title="Technique"),
                    ),
                    tooltip=["Case:N", "Grade:N", "Technique:N", alt.Tooltip("Predicted:Q", format=".2f")],
                )
            )
            sel_lbls = (
                alt.Chart(sel_case_df)
                .mark_text(dy=-9, fontSize=12, fontWeight="bold", color="#0F172A")
                .encode(
                    x=alt.X("Grade:N", sort=GRADE_TARGETS),
                    xOffset="Technique:N",
                    y="Predicted:Q",
                    text=alt.Text("Predicted:Q", format=".2f"),
                )
            )
            sel_pass = (
                alt.Chart(pd.DataFrame({"y": [PASS_MARK]}))
                .mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[5, 4])
                .encode(y="y:Q")
            )
            st.altair_chart(
                build_case_distribution_diagram(selected_ev["inf"], sc["short_name"], selected_ev["pred_mean"]),
                use_container_width=True,
                theme=None,
            )

            st.altair_chart(
                style_altair((sel_bars + sel_lbls + sel_pass).properties(height=360), title=f"Diagram 2: {sc['short_name']} — Predicted G1, G2 & G3 vs. Pass Mark (10.00)", legend_orient="top"),
                use_container_width=True,
                theme=None,
            )

            inf = selected_ev["inf"]
            p_disp = f"p = {inf['p_val']:.2f}" + (" (< 0.01)" if inf["p_val"] < 0.01 else "")
            if inf["reject"]:
                dec_bg, dec_border, dec_badge_bg, dec_text = "#EEF2FF", "#4338CA", "#4338CA", "#FFFFFF"
                stat_summary = (
                    f"Because <b>{p_disp}</b> (below significance level α = 0.05; <b>t = {inf['t_stat']:+.2f}</b>, df = {int(inf['df_val'])}), "
                    f"we have statistically significant evidence to <b>Reject H₀</b> in favor of H₁. "
                    f"The empirical subgroup mean (<b>{inf['sub_mean']:.2f}/20</b>, 95% CI <b>[{inf['ci_lo']:.2f}, {inf['ci_hi']:.2f}]</b>) "
                    f"lies completely outside the H₀ benchmark (<b>{inf['h0_val']:.2f}</b>), aligning with the 4-technique predictions "
                    f"(Linear Reg, KNN &amp; SVM mean = <b>{selected_ev['pred_mean']:.2f}/20</b>; Bayes Classification = <b>{selected_ev['nb_tier']}</b> at <b>{selected_ev['nb_conf']:.2f}%</b>)."
                )
            else:
                dec_bg, dec_border, dec_badge_bg, dec_text = "#FEF3C7", "#D97706", "#B45309", "#FFFFFF"
                stat_summary = (
                    f"Because <b>{p_disp} ≥ 0.05</b> (<b>t = {inf['t_stat']:+.2f}</b>, df = {int(inf['df_val'])}), "
                    f"we <b>Fail to Reject H₀</b>. The peer subgroup mean (<b>{inf['sub_mean']:.2f}/20</b>, 95% CI <b>[{inf['ci_lo']:.2f}, {inf['ci_hi']:.2f}]</b>) "
                    f"overlaps the reference benchmark (<b>{inf['h0_val']:.2f}</b>), meaning this profile subgroup shows "
                    f"no statistically significant deviation from the baseline — consistent with Bayes Classification assigning <b>{selected_ev['nb_tier']}</b> (<b>{selected_ev['nb_conf']:.2f}%</b> confidence) "
                    f"and G1–G3 predictions averaging <b>{selected_ev['pred_mean']:.2f}/20</b>."
                )

            st.markdown(
                f"""
                <div style="background:{dec_bg}; border-left:5px solid {dec_border}; border-radius:10px; padding:14px 18px; margin-top:10px;">
                    <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px;">
                        <span style="background:{dec_badge_bg}; color:{dec_text}; padding:4px 12px; border-radius:999px; font-weight:800; font-size:13px;">
                            Conclusion: {html.escape(inf['decision'])}
                        </span>
                        <span style="font-size:13px; font-weight:700; color:#1E293B;">
                            {html.escape(inf['test_name'])} · t = {inf['t_stat']:+.2f} · {p_disp} · 95% CI [{inf['ci_lo']:.2f}, {inf['ci_hi']:.2f}]
                        </span>
                    </div>
                    <p style="margin:0; font-size:13.5px; color:#0F172A; line-height:1.55;">
                        <b>Explanation:</b> {stat_summary}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# 6. HEADER & HOVER-GAUGE DATASET STATISTICS BAR
# =========================================================
active_page = st.session_state["active_page"]

st.markdown(
    f"""
    <div class="top-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; position: relative; z-index: 2;">
            <h1><img src="https://api.dicebear.com/7.x/initials/svg?seed=G&backgroundColor=4338CA&textColor=ffffff&radius=20" width="42" style="vertical-align: middle; margin-right: 14px; margin-bottom: 6px; box-shadow: 0 4px 6px rgba(0,0,0,0.2);"> GradeScope — 4-Technique Student Analytics</h1>
            <div class="pill-row">
                <span class="model-pill">🏆 Best Model: {html.escape(best_model_name)}</span>
                <span class="live-pill">● Active: {html.escape(active_page)}</span>
            </div>
        </div>
        <p>Explore G1, G2, and G3 predictions, diagnostic charts, model comparisons, and real-case hypothesis testing across all 4 machine learning techniques.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

mean_g1 = df["G1"].mean()
mean_g2 = df["G2"].mean()
mean_g3 = df["G3"].mean()
all_grades_vals = df[GRADE_TARGETS].values.ravel()
mean_all = float(np.mean(all_grades_vals))
median_all = float(np.median(all_grades_vals))
std_all = float(np.std(all_grades_vals))
pass_rate_all = float((all_grades_vals >= PASS_MARK).mean() * 100.0)
mean_abs = df["absences"].mean()
max_abs = max(1, int(df["absences"].max()))

render_hover_kpi_strip([
    {"label": "👥 Dataset Students", "front_value": f"{len(df):,}", "front_sub": "Deduplicated records", "show_gauge": False},
    {"label": "📊 Mean G1 / G2 / G3", "front_value": f"{mean_g1:.2f} / {mean_g2:.2f} / {mean_g3:.2f}", "gauge_value": f"{mean_all:.2f}/20", "gauge_sub": "Overall G1–G3 avg", "ratio": mean_all / MAX_MARK, "fill_color": "#4F6BED"},
    {"label": "📈 Median / Std (G1–G3)", "front_value": f"{median_all:.2f} / {std_all:.2f}", "gauge_value": f"{median_all:.2f}/20", "gauge_sub": f"Std Dev: {std_all:.2f}", "ratio": median_all / MAX_MARK, "fill_color": "#4F6BED"},
    {"label": "✅ Pass Rate (G1–G3)", "front_value": f"{pass_rate_all:.2f}%", "gauge_value": f"{pass_rate_all:.2f}%", "gauge_sub": "G1–G3 ≥ 10.00", "ratio": pass_rate_all / 100.0, "fill_color": "#059669"},
    {"label": "📅 Mean Absences", "front_value": f"{mean_abs:.2f}", "gauge_value": f"{mean_abs:.2f}/{max_abs}", "gauge_sub": f"Max: {max_abs} days", "ratio": mean_abs / max_abs, "fill_color": "#DC2626"},
])

# =========================================================
# 7. NAVIGATION BAR (EDA + 4 TECHNIQUES + COMPARISON + INFERENTIAL)
# =========================================================
st.markdown('<p class="nav-label">Navigation</p>', unsafe_allow_html=True)

nav_cols = st.columns(len(NAV_PAGES))
for col_box, (page_key, page_label) in zip(nav_cols, NAV_PAGES):
    with col_box:
        st.button(
            page_label,
            use_container_width=True,
            type="primary" if active_page == page_key else "secondary",
            on_click=set_page,
            args=(page_key,),
        )

st.markdown("")

# =========================================================
# 8. PAGE ROUTING: EDA / ALL 4 TECHNIQUES / COMPARISON / INFERENTIAL
# =========================================================
if active_page == "EDA & Descriptive":
    render_descriptive_analytics_eda()

elif active_page == "4 Techniques":
    active_tech = st.session_state["active_technique"]

    st.markdown('<p class="nav-label">Select Technique</p>', unsafe_allow_html=True)
    tech_cols = st.columns([1.05, 1.35, 1.45, 1.15])
    for col_box, (tech_key, tech_label) in zip(tech_cols, TECHNIQUE_NAV):
        with col_box:
            st.button(
                tech_label,
                key=f"tech_nav_{tech_key}",
                use_container_width=True,
                type="primary" if active_tech == tech_key else "secondary",
                on_click=set_technique,
                args=(tech_key,),
            )

    lr_art = bundle["regressors"]["Linear Regression"]
    knn_art = bundle["regressors"]["K-Nearest Neighbour (KNN)"]
    svm_art = bundle["regressors"]["Support Vector Machine (SVM)"]

    active_prof = get_active_profile()
    active_df = pd.DataFrame([active_prof], columns=X.columns)

    lr_preds = {t: float(np.clip(lr_art["by_target"][t]["pipeline"].predict(active_df)[0], 0.0, MAX_MARK)) for t in GRADE_TARGETS}
    knn_preds = {t: float(np.clip(knn_art["by_target"][t]["pipeline"].predict(active_df)[0], 0.0, MAX_MARK)) for t in GRADE_TARGETS}
    svm_preds = {t: float(np.clip(svm_art["by_target"][t]["pipeline"].predict(active_df)[0], 0.0, MAX_MARK)) for t in GRADE_TARGETS}

    nb_pipe_overall = bayes_metrics["overall_pipeline"]
    nb_overall_tier = str(nb_pipe_overall.predict(active_df)[0])
    nb_overall_probs = dict(zip(nb_pipe_overall.classes_, nb_pipe_overall.predict_proba(active_df)[0]))
    nb_exp_preds = {}
    for t in GRADE_TARGETS:
        t_art = bayes_metrics["by_target"][t]
        t_pipe = t_art["pipeline"]
        t_probs = dict(zip(t_pipe.classes_, t_pipe.predict_proba(active_df)[0]))
        nb_exp_preds[t] = float(np.clip(sum(t_probs[c] * t_art["class_means"][c] for c in t_pipe.classes_), 0.0, MAX_MARK))
    nb_info = tier_meta[nb_overall_tier]

    pred_by_model = {
        "Linear Regression": lr_preds,
        "K-Nearest Neighbour (KNN)": knn_preds,
        "Support Vector Machine (SVM)": svm_preds,
    }
    best_preds = pred_by_model[best_model_name]

    if active_tech == "Bayes Classification":
        sim_preds_for_stage = nb_exp_preds
        sim_status_for_stage = nb_overall_tier
        sim_accent_for_stage = nb_info["accent"]
    else:
        sim_preds_for_stage = pred_by_model[active_tech]
        sim_mean_stage = float(np.mean(list(sim_preds_for_stage.values())))
        sim_status_for_stage = f"PASS (≥ {PASS_MARK:.2f})" if sim_mean_stage >= PASS_MARK else f"AT-RISK (< {PASS_MARK:.2f})"
        sim_accent_for_stage = "#059669" if sim_mean_stage >= PASS_MARK else "#DC2626"

    st.markdown("")
    render_student_simulator_panel(
        active_tech,
        sim_preds=sim_preds_for_stage,
        status_label=sim_status_for_stage,
        accent_hex=sim_accent_for_stage,
    )
    st.markdown("")

    # ---------------------------------------------------------
    # TECHNIQUE 1: LINEAR REGRESSION — LIVE GAUGES & METRICS
    # ---------------------------------------------------------
    if active_tech == "Linear Regression":
        with st.container(border=True):
            st.markdown('<p class="panel-heading">📐 1. Linear Regression — Live Prediction Gauges &amp; Metrics (G1, G2 &amp; G3)</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Predicted Grades: <b>G1 = {lr_preds["G1"]:.2f}</b> · <b>G2 = {lr_preds["G2"]:.2f}</b> · <b>G3 = {lr_preds["G3"]:.2f} / 20</b> · '
                f'Overall Test MAE: <b>{lr_art["test_mae"]:.2f}</b> · RMSE: <b>{lr_art["test_rmse"]:.2f}</b> · '
                f'MAPE: <b>{lr_art["test_mape"]:.2f}%</b> · Directional Acc.: <b>{lr_art["test_da"]:.2f}%</b> · R²: <b>{lr_art["test_r2"]:.2f}</b></p>',
                unsafe_allow_html=True,
            )
            render_technique_gauges(build_grade_gauge_items(lr_preds, avg_accent="#4F46E5"))

            lr_bt = lr_art["by_target"]
            lr_per_term_rows = [
                {
                    "Target": t,
                    "Live Predicted": round(lr_preds[t], 2),
                    "Test MAE": round(lr_bt[t]["test_mae"], 2),
                    "Test RMSE": round(lr_bt[t]["test_rmse"], 2),
                    "Test MAPE (%)": round(lr_bt[t]["test_mape"], 2),
                    "Directional Acc. (%)": round(lr_bt[t]["test_da"], 2),
                    "Test R²": round(lr_bt[t]["test_r2"], 2),
                }
                for t in GRADE_TARGETS
            ]
            render_complete_table(pd.DataFrame(lr_per_term_rows), caption="Linear Regression Predictions & Test Metrics Across G1, G2 & G3 (2 Decimal Places)")

    # ---------------------------------------------------------
    # TECHNIQUE 2: K-NEAREST NEIGHBOUR (KNN) — LIVE GAUGES & METRICS
    # ---------------------------------------------------------
    elif active_tech == "K-Nearest Neighbour (KNN)":
        with st.container(border=True):
            st.markdown('<p class="panel-heading">🎯 2. K-Nearest Neighbour (KNN) — Live Prediction Gauges &amp; Metrics (G1, G2 &amp; G3)</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Predicted Grades: <b>G1 = {knn_preds["G1"]:.2f}</b> · <b>G2 = {knn_preds["G2"]:.2f}</b> · <b>G3 = {knn_preds["G3"]:.2f} / 20</b> · '
                f'Overall Test MAE: <b>{knn_art["test_mae"]:.2f}</b> · RMSE: <b>{knn_art["test_rmse"]:.2f}</b> · '
                f'MAPE: <b>{knn_art["test_mape"]:.2f}%</b> · Directional Acc.: <b>{knn_art["test_da"]:.2f}%</b> · R²: <b>{knn_art["test_r2"]:.2f}</b></p>',
                unsafe_allow_html=True,
            )
            render_technique_gauges(build_grade_gauge_items(knn_preds, avg_accent="#0284C7"))

            knn_pipe_ref = knn_art["by_target"]["G3"]["pipeline"]
            pre_knn = knn_pipe_ref.named_steps["preprocessor"]
            reg_knn = knn_pipe_ref.named_steps["regressor"]
            d_nbr, i_nbr = reg_knn.kneighbors(pre_knn.transform(active_df), n_neighbors=5)

            nbr_df = bundle["X_train"].iloc[i_nbr[0]][["studytime", "failures", "absences"]].copy()
            nbr_df.insert(0, "Neighbour", [f"Peer #{i+1}" for i in range(5)])
            for t in GRADE_TARGETS:
                nbr_df[f"Actual {t}"] = bundle["Y_train"][t].iloc[i_nbr[0]].values
            nbr_df["Distance"] = np.round(d_nbr[0], 2)
            render_complete_table(nbr_df, caption="5 Closest Historical Training Peers (Complete Data)")

    # ---------------------------------------------------------
    # TECHNIQUE 3: SUPPORT VECTOR MACHINE (SVM / SVR) — LIVE GAUGES & METRICS
    # ---------------------------------------------------------
    elif active_tech == "Support Vector Machine (SVM)":
        with st.container(border=True):
            st.markdown('<p class="panel-heading">⚡ 3. Support Vector Machine (SVM / SVR) — Live Prediction Gauges &amp; Metrics (G1, G2 &amp; G3)</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Predicted Grades: <b>G1 = {svm_preds["G1"]:.2f}</b> · <b>G2 = {svm_preds["G2"]:.2f}</b> · <b>G3 = {svm_preds["G3"]:.2f} / 20</b> · '
                f'Overall Test MAE: <b>{svm_art["test_mae"]:.2f}</b> · RMSE: <b>{svm_art["test_rmse"]:.2f}</b> · '
                f'MAPE: <b>{svm_art["test_mape"]:.2f}%</b> · Directional Acc.: <b>{svm_art["test_da"]:.2f}%</b> · R²: <b>{svm_art["test_r2"]:.2f}</b></p>',
                unsafe_allow_html=True,
            )
            render_technique_gauges(build_grade_gauge_items(svm_preds, avg_accent="#7C3AED"))

            sv_counts = {}
            for t in GRADE_TARGETS:
                est_t = svm_art["by_target"][t]["pipeline"].named_steps["regressor"]
                sv_counts[t] = int(est_t.n_support_[0]) if hasattr(est_t, "n_support_") else len(est_t.support_)
            ref_svr = svm_art["by_target"]["G3"]["pipeline"].named_steps["regressor"]

            st.caption(
                f"SVR Configuration: **Kernel = RBF**, **C = {ref_svr.C}**, **ε = {ref_svr.epsilon}** · "
                f"Active Support Vectors (of {len(bundle['X_train'])} training students): "
                f"**G1: {sv_counts['G1']}**, **G2: {sv_counts['G2']}**, **G3: {sv_counts['G3']}**."
            )

            svm_bt = svm_art["by_target"]
            svm_per_term_rows = [
                {
                    "Target": t,
                    "Live Predicted": round(svm_preds[t], 2),
                    "Support Vectors": sv_counts[t],
                    "Test MAE": round(svm_bt[t]["test_mae"], 2),
                    "Test RMSE": round(svm_bt[t]["test_rmse"], 2),
                    "Test MAPE (%)": round(svm_bt[t]["test_mape"], 2),
                    "Directional Acc. (%)": round(svm_bt[t]["test_da"], 2),
                    "Test R²": round(svm_bt[t]["test_r2"], 2),
                }
                for t in GRADE_TARGETS
            ]
            render_complete_table(pd.DataFrame(svm_per_term_rows), caption="SVM (SVR) Predictions & Test Metrics Across G1, G2 & G3 (2 Decimal Places)")

    # ---------------------------------------------------------
    # TECHNIQUE 4: BAYES CLASSIFICATION (GAUSSIAN NAIVE BAYES) — LIVE GAUGES & METRICS
    # ---------------------------------------------------------
    else:
        with st.container(border=True):
            st.markdown('<p class="panel-heading">🎲 4. Bayes Classification (Gaussian Naive Bayes) — Live Prediction Gauges &amp; Metrics (G1, G2 &amp; G3)</p>', unsafe_allow_html=True)
            top_conf = float(nb_overall_probs.get(nb_overall_tier, 0.0) * 100.0)
            st.markdown(
                f'<p class="panel-sub">Predicted Overall Tier: <b>{html.escape(nb_overall_tier)} ({top_conf:.2f}% confidence)</b> · '
                f'Expected Grades: <b>G1 = {nb_exp_preds["G1"]:.2f}</b> · <b>G2 = {nb_exp_preds["G2"]:.2f}</b> · <b>G3 = {nb_exp_preds["G3"]:.2f} / 20</b> · '
                f'Hold-Out Tier Accuracy: <b>{bayes_metrics["test_acc"]:.2f}%</b> · Weighted F1: <b>{bayes_metrics["test_f1"]:.2f}</b></p>',
                unsafe_allow_html=True,
            )
            nb_gauges = [
                {
                    "label": "Tier Confidence",
                    "value": top_conf,
                    "max_val": 100.0,
                    "unit": "%",
                    "accent": nb_info["accent"],
                    "badge": nb_overall_tier,
                    "badge_bg": nb_info["bg"],
                    "badge_fg": nb_info["accent"],
                    "badge_border": nb_info["border"],
                    "show_pass_tick": False,
                },
                *build_grade_gauge_items(nb_exp_preds, include_avg=False, score_prefix="Expected "),
            ]
            render_technique_gauges(nb_gauges)

            cm_summary_rows = []
            for act_t in TIER_ORDER:
                sub_cm = bayes_cm_df[bayes_cm_df["Actual Tier"] == act_t]
                tot_n = int(sub_cm["Count"].sum())
                correct_row = sub_cm[sub_cm["Actual Tier"] == sub_cm["Predicted Tier"]].iloc[0]
                cm_summary_rows.append({
                    "Actual Tier": act_t,
                    "Test Students (n)": tot_n,
                    "Correct Predictions": int(correct_row["Count"]),
                    "Misclassified": tot_n - int(correct_row["Count"]),
                    "Tier Accuracy (%)": round(float(correct_row["Row Share (%)"]), 2),
                })

            summary_display = bayes_summary_df.rename(columns={"Tier": "Performance Tier"}).copy().round(2)
            nb_per_term_rows = []
            for g_col in GRADE_TARGETS:
                bm = bayes_metrics["by_target"][g_col]
                nb_per_term_rows.append({
                    "Target": g_col,
                    "Hold-Out Accuracy (%)": round(bm["test_acc"], 2),
                    "Weighted F1": round(bm["test_f1"], 2),
                    "Expected-Grade MAE": round(bm["test_mae"], 2),
                    "Expected-Grade RMSE": round(bm["test_rmse"], 2),
                    "Expected-Grade R²": round(bm["test_r2"], 2),
                })
            nb_per_term_rows.append({
                "Target": "Overall (G1–G3)",
                "Hold-Out Accuracy (%)": round(bayes_metrics["test_acc"], 2),
                "Weighted F1": round(bayes_metrics["test_f1"], 2),
                "Expected-Grade MAE": round(bayes_metrics["test_mae"], 2),
                "Expected-Grade RMSE": round(bayes_metrics["test_rmse"], 2),
                "Expected-Grade R²": round(bayes_metrics["test_r2"], 2),
            })

            render_complete_table(pd.DataFrame(cm_summary_rows), caption="Hold-Out Tier Classification Breakdown (130 Test Students — Complete Data)")
            render_complete_table(summary_display, caption="Bayes Classification Performance Tier Summary (G1, G2 & G3 — Complete Data)")
            render_complete_table(pd.DataFrame(nb_per_term_rows), caption="Bayes Classification Metrics Across G1, G2, G3 & Overall (2 Decimal Places)")

        st.markdown("")
    render_smart_recommendations(active_prof)

# =========================================================
# 9. DEDICATED PAGES: COMPARISON & STATISTICAL INFERENTIAL
# =========================================================
elif active_page == "Comparison & Cases":
    render_best_technique_decision()
else:
    render_real_case_hypothesis_testing()