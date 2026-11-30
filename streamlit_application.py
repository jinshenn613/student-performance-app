import html
import math
import random
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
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
        background: radial-gradient(1200px 600px at 10% -10%, #EEF2FF 0%, #F8FAFC 45%, #F1F5F9 100%);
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

    /* ---------- White Cards ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: rgba(255, 255, 255, 0.85) !important;
        backdrop-filter: blur(10px) !important;
        border: 1px solid #E0E7FF !important;
        border-radius: 16px !important;
        padding: 10px 12px;
        box-shadow: 0 4px 18px rgba(49, 46, 129, 0.06);
    }

    /* ---------- Top Banner ---------- */
    .top-banner {
        position: relative;
        overflow: hidden;
        animation: slideFadeIn 0.8s ease-out forwards;
        background: radial-gradient(120% 140% at 100% 0%, rgba(245, 158, 11, 0.28) 0%, rgba(245, 158, 11, 0) 45%),
                    linear-gradient(135deg, #312E81 0%, #4338CA 55%, #6366F1 100%);
        color: #FFFFFF;
        padding: 26px 30px;
        border-radius: 18px;
        margin-bottom: 12px;
        box-shadow: 0 14px 32px rgba(49, 46, 129, 0.22);
    }
    @keyframes slideFadeIn {
        from { opacity: 0; transform: translateY(-10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .top-banner::after {
        content: "";
        position: absolute;
        inset: 0;
        background-image: radial-gradient(rgba(255,255,255,0.10) 1px, transparent 1px);
        background-size: 18px 18px;
        opacity: 0.5;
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
    }
    .top-banner p {
        position: relative;
        color: #E0E7FF !important;
        font-size: 14px;
        margin: 0;
        max-width: 860px;
    }

    .pill-row { display: flex; gap: 8px; flex-wrap: wrap; }
    .live-pill {
        background: rgba(16, 185, 129, 0.18);
        color: #ECFDF5 !important;
        border: 1px solid rgba(110, 231, 183, 0.7);
        font-size: 12px;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
    }
    .model-pill {
        background: rgba(255, 255, 255, 0.16);
        color: #F8FAFC !important;
        border: 1px solid rgba(255, 255, 255, 0.35);
        font-size: 12px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 999px;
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

    /* ---------- Primary Buttons ---------- */
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #4338CA 0%, #6366F1 100%) !important;
        color: #FFFFFF !important;
        border: 1.5px solid #312E81 !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        min-height: 42px !important;
        box-shadow: 0 8px 18px rgba(67, 56, 202, 0.30) !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #312E81 0%, #4338CA 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 24px rgba(49, 46, 129, 0.38) !important;
    }
    div.stButton > button[kind="primary"] p { color: #FFFFFF !important; }

    /* ---------- Secondary & Download Buttons ---------- */
    div.stButton > button[kind="secondary"],
    div.stButton > button[data-testid="stBaseButton-secondary"],
    div.stDownloadButton > button {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border: 1.5px solid #C7D2FE !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        min-height: 42px !important;
        box-shadow: 0 2px 6px rgba(49, 46, 129, 0.05) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover,
    div.stDownloadButton > button:hover {
        background-color: #EEF2FF !important;
        border-color: #4338CA !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 20px rgba(67, 56, 202, 0.18) !important;
    }
    div.stButton > button[kind="secondary"] p,
    div.stDownloadButton > button p { color: #1E293B !important; }
    div.stButton > button[kind="secondary"]:hover p,
    div.stDownloadButton > button:hover p { color: #312E81 !important; }

    /* ---------- Dropdowns ---------- */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1.5px solid #C7D2FE !important;
        border-radius: 10px !important;
        cursor: pointer !important;
        transition: all 0.18s ease !important;
    }
    div[data-baseweb="select"] > div:hover {
        background-color: #EEF2FF !important;
        border-color: #6366F1 !important;
        box-shadow: 0 6px 14px rgba(67, 56, 202, 0.16) !important;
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
        border-radius: 10px !important;
        box-shadow: 0 12px 24px rgba(49, 46, 129, 0.14) !important;
        padding: 6px !important;
    }
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border-radius: 7px !important;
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
        background-color: #4338CA !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* ---------- Headings & Metrics ---------- */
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
        background-color: #FFFFFF;
        border: 1.5px solid #E0E7FF;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(49, 46, 129, 0.05);
        transition: border-color 0.18s ease, transform 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #A5B4FC;
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"] p { color: #4338CA !important; font-weight: 600 !important; }
    [data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 800 !important; }

    /* ---------- Tabs ---------- */
    button[data-baseweb="tab"] {
        color: #334155 !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E0E7FF !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 8px 16px !important;
        margin-right: 4px !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"]:hover {
        background-color: #EEF2FF !important;
        color: #312E81 !important;
        border-color: #A5B4FC !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #4338CA !important;
        color: #FFFFFF !important;
        border-color: #4338CA !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; }

    /* ---------- Info Strips, What-If Banner & Chart Explanations ---------- */
    .signal-strip {
        background: #F8FAFC;
        border: 1px solid #E0E7FF;
        border-left: 4px solid #4338CA;
        padding: 10px 14px;
        border-radius: 10px;
        font-size: 13px;
        color: #0F172A;
        margin-top: 10px;
    }
    .whatif-banner {
        background: linear-gradient(135deg, #ECFDF5 0%, #EEF2FF 100%);
        border: 1.5px solid #6EE7B7;
        border-left: 5px solid #059669;
        border-radius: 12px;
        padding: 11px 14px;
        margin-top: 10px;
        font-size: 13px;
        color: #0F172A;
    }
    .whatif-banner-neg {
        background: linear-gradient(135deg, #FEF2F2 0%, #FFF7ED 100%);
        border: 1.5px solid #FCA5A5;
        border-left: 5px solid #DC2626;
        border-radius: 12px;
        padding: 11px 14px;
        margin-top: 10px;
        font-size: 13px;
        color: #0F172A;
    }
    .chart-explain {
        background: #F8FAFC;
        border: 1px solid #E0E7FF;
        border-left: 4px solid #6366F1;
        border-radius: 10px;
        padding: 11px 14px;
        margin-top: 8px;
        margin-bottom: 12px;
        font-size: 13px;
        line-height: 1.55;
        color: #1E293B;
    }
    .chart-explain .exp-title {
        font-weight: 700;
        color: #312E81;
        margin-bottom: 3px;
    }
    .cluster-box { border-radius: 12px; padding: 12px 14px; margin-top: 10px; font-size: 13px; }
    .verdict-box {
        background: linear-gradient(135deg, #EEF2FF 0%, #ECFDF5 100%);
        border: 1.5px solid #A5B4FC;
        border-left: 5px solid #4338CA;
        border-radius: 12px;
        padding: 16px 18px;
        margin-top: 10px;
        margin-bottom: 14px;
    }
    .case-card {
        background: #FFFFFF;
        border: 1.5px solid #E0E7FF;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .badge-ok {
        display: inline-block; background: #ECFDF5; color: #047857;
        border: 1px solid #6EE7B7; font-size: 12px; font-weight: 700;
        padding: 3px 10px; border-radius: 999px;
    }
    .badge-partial {
        display: inline-block; background: #FEF3C7; color: #B45309;
        border: 1px solid #FCD34D; font-size: 12px; font-weight: 700;
        padding: 3px 10px; border-radius: 999px;
    }
    .badge-miss {
        display: inline-block; background: #FEF2F2; color: #B91C1C;
        border: 1px solid #FCA5A5; font-size: 12px; font-weight: 700;
        padding: 3px 10px; border-radius: 999px;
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
CLUSTER_MODEL_PATH = BASE_DIR / "models" / "student_clustering.joblib"

PASS_MARK = 10.0
MAX_MARK = 20.0

NAV_PAGES = [
    ("Linear Regression", "📐 Linear Regression"),
    ("K-Nearest Neighbour (KNN)", "🎯 K-Nearest Neighbour (KNN)"),
    ("Support Vector Machine (SVM)", "⚡ Support Vector Machine (SVM)"),
    ("Clustering", "🧩 Clustering"),
    ("Comparison & Cases", "🏆 Comparison & Cases"),
]

# 3 Real-World Student Case Scenarios for Hypothesis Testing Across All 4 Techniques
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
        "h0": "Strong study effort, zero prior failures, and high parental education do not raise predicted G3 above average or place the student in the top cluster.",
        "h1": "Linear Regression, KNN, and SVM will predict a high passing grade (≥ 13.0/20), and K-Means will assign this student to the High-Performing Group.",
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
        "h0": "Average study habits and moderate attendance produce extreme (failing or top-tier) predictions.",
        "h1": "Linear Regression, KNN, and SVM will predict a steady passing grade (10.0–13.5/20), and K-Means will assign this student to the Moderate Group.",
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
        "h0": "Repeated failures, high absenteeism, low study time, and heavy alcohol use still yield a passing grade (≥ 10.0/20).",
        "h1": "Linear Regression, KNN, and SVM will predict an At-Risk / Failing grade (< 10.0/20), and K-Means will flag this student in the At-Risk / Support Group.",
        "expected_min": 0.0,
        "expected_max": 9.99,
        "expected_tier": "At-Risk / Support Group",
        "overrides": {
            "studytime": 1, "failures": 2, "higher": "no", "absences": 16,
            "schoolsup": "yes", "Dalc": 3, "Walc": 4, "goout": 5,
            "famrel": 2, "Medu": 2, "Fedu": 1, "internet": "no", "address": "R",
        },
    },
]

INPUT_TABS = {
    "Academic": ["studytime", "failures", "higher", "schoolsup", "paid", "traveltime", "reason", "nursery"],
    "Lifestyle": ["absences", "goout", "freetime", "Dalc", "Walc", "health", "activities", "internet", "romantic"],
    "Family": ["Medu", "Fedu", "famsup", "famrel", "Mjob", "Fjob", "guardian", "famsize", "Pstatus"],
    "Personal": ["school", "sex", "age", "address"],
}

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
    "health": "Health (1–5)", "absences": "Absences", "G3": "Final Grade (G3)",
}

HELP_TEXT = {
    "Medu": "0: None, 1: Primary, 2: 5th–9th, 3: Secondary, 4: Higher ed",
    "Fedu": "0: None, 1: Primary, 2: 5th–9th, 3: Secondary, 4: Higher ed",
    "traveltime": "1: <15m, 2: 15–30m, 3: 30m–1h, 4: >1h",
    "studytime": "1: <2h/wk, 2: 2–5h/wk, 3: 5–10h/wk, 4: >10h/wk",
    "failures": "Number of prior class failures (0–3)",
    "famrel": "1 (very bad) to 5 (excellent)",
    "freetime": "1 (very low) to 5 (very high)",
    "goout": "1 (very low) to 5 (very high)",
    "Dalc": "Workday alcohol: 1 (very low) to 5 (very high)",
    "Walc": "Weekend alcohol: 1 (very low) to 5 (very high)",
    "health": "1 (very bad) to 5 (very good)",
}

VALUE_MAPS = {
    "school": {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "famsize": {"LE3": "≤ 3", "GT3": "> 3"},
    "Pstatus": {"T": "Together", "A": "Apart"},
    "Mjob": {"at_home": "At home", "health": "Health", "other": "Other", "services": "Services", "teacher": "Teacher"},
    "Fjob": {"at_home": "At home", "health": "Health", "other": "Other", "services": "Services", "teacher": "Teacher"},
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
    "reason": {"course": "Course", "home": "Home", "reputation": "Reputation", "other": "Other"},
}

# =========================================================
# 4. METRICS, DATA LOADING, 4-TECHNIQUE ENGINE & COMPONENTS
# =========================================================
def calc_mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error (%) computed on non-zero actual G3 grades."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0)


def calc_directional_accuracy(y_true, y_pred, ref_mean: float) -> float:
    """Percentage of test students correctly predicted above/below the training mean."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_t >= ref_mean) == (y_p >= ref_mean)) * 100.0)


@st.cache_data
def load_dataset(path: Path, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path, sep=";").drop_duplicates().reset_index(drop=True)


@st.cache_resource
def build_all_four_techniques(df_source: pd.DataFrame, cluster_mtime: float):
    X_all = df_source.drop(columns=["G1", "G2", "G3"])
    y_all = df_source["G3"]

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

    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
    train_mean = float(y_train.mean())

    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    baseline_mape = calc_mape(y_test, baseline_pred)
    baseline_da = calc_directional_accuracy(y_test, baseline_pred, train_mean)

    estimators = {
        "Linear Regression": LinearRegression(),
        "K-Nearest Neighbour (KNN)": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "Support Vector Machine (SVM)": SVR(kernel="rbf", C=1.0, epsilon=0.1),
    }

    reg_artifacts = {}
    for name, est in estimators.items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("regressor", est)])
        pipe.fit(X_train, y_train)
        y_pred_test = np.clip(pipe.predict(X_test), 0.0, MAX_MARK)

        reg_artifacts[name] = {
            "pipeline": pipe,
            "test_mae": float(mean_absolute_error(y_test, y_pred_test)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
            "test_r2": float(r2_score(y_test, y_pred_test)),
            "test_mape": calc_mape(y_test, y_pred_test),
            "test_da": calc_directional_accuracy(y_test, y_pred_test, train_mean),
            "baseline_mae": baseline_mae,
            "baseline_rmse": baseline_rmse,
            "baseline_mape": baseline_mape,
            "baseline_da": baseline_da,
            "y_test": y_test.values,
            "y_pred_test": y_pred_test,
        }

    # Multi-metric composite ranking (includes Directional Accuracy)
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

    # KNN-specific diagnostic: k sensitivity curve on Hold-Out Test MAE (k = 1..15)
    knn_k_rows = []
    knn_k_models = {}
    for k_val in range(1, 16, 2):
        k_pipe = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("regressor", KNeighborsRegressor(n_neighbors=k_val, weights="distance")),
        ])
        k_pipe.fit(X_train, y_train)
        k_pred = np.clip(k_pipe.predict(X_test), 0.0, MAX_MARK)
        k_mae = float(mean_absolute_error(y_test, k_pred))
        knn_k_models[k_val] = k_pipe
        knn_k_rows.append({"k": k_val, "Test_MAE": k_mae, "Selected": "Current (k=5)" if k_val == 5 else "Other k"})
    knn_k_df = pd.DataFrame(knn_k_rows)

    if CLUSTER_MODEL_PATH.exists():
        cluster_bundle = joblib.load(CLUSTER_MODEL_PATH)
        c_pre = cluster_bundle["preprocessor"]
        c_model = cluster_bundle["model"]
        X_cl = c_pre.transform(X_all)
        cluster_labels = c_model.predict(X_cl)
    else:
        c_pre = make_preprocessor()
        X_cl = c_pre.fit_transform(X_all)
        c_model = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_labels = c_model.fit_predict(X_cl)
        cluster_bundle = {"preprocessor": c_pre, "model": c_model}

    # Evaluate K-Means as a Cluster-Mean proxy on the exact same hold-out test split (no y_test leakage)
    train_cl = c_model.predict(c_pre.transform(X_train))
    test_cl = c_model.predict(c_pre.transform(X_test))
    train_cl_means = pd.Series(y_train.values).groupby(train_cl).mean().to_dict()
    km_pred_test = np.array([train_cl_means.get(int(cid), train_mean) for cid in test_cl], dtype=float)

    cluster_metrics = {
        "test_mae": float(mean_absolute_error(y_test, km_pred_test)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, km_pred_test))),
        "test_r2": float(r2_score(y_test, km_pred_test)),
        "test_mape": calc_mape(y_test, km_pred_test),
        "test_da": calc_directional_accuracy(y_test, km_pred_test, train_mean),
    }

    sil_score = float(silhouette_score(X_cl, cluster_labels))
    clustered_df = df_source.copy()
    clustered_df["Cluster"] = cluster_labels
    cluster_summary = (
        clustered_df.groupby("Cluster")
        .agg(
            Student_Count=("G3", "count"),
            Average_Final_Grade=("G3", "mean"),
            Average_Absences=("absences", "mean"),
            Average_Study_Time=("studytime", "mean"),
        )
        .reset_index()
    )

    return {
        "regressors": reg_artifacts,
        "best_model_name": best_name,
        "train_mean": train_mean,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_mape": baseline_mape,
        "baseline_da": baseline_da,
        "cat_feats": sorted(list(cat_feats), key=len, reverse=True),
        "knn_k_df": knn_k_df,
        "knn_k_models": knn_k_models,
        "X_train": X_train.reset_index(drop=True),
        "y_train": y_train.reset_index(drop=True),
        "cluster_bundle": cluster_bundle,
        "cluster_metrics": cluster_metrics,
        "cluster_silhouette": sil_score,
        "cluster_summary": cluster_summary,
        "clustered_df": clustered_df,
    }


def style_altair(chart: alt.Chart, title: str = "", legend_orient: str = "bottom", show_grid: bool = True) -> alt.Chart:
    """Applies high-contrast light styling with bold centered titles to Altair charts."""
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
            background="#FFFFFF",
            padding={"top": 12, "bottom": 8, "left": 8, "right": 8},
        )
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelFont="Inter",
            titleFont="Inter",
            labelFontSize=12,
            titleFontSize=12.5,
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
            labelColor="#1E293B",
            titleColor="#0F172A",
            orient=legend_orient,
            labelLimit=320,
            symbolSize=110,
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


def render_hover_kpi_strip(items: list[dict], height: int = 142):
    radius = 56.0
    arc_len = math.pi * radius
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
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-front"><div class="kpi-value">{front_val}</div></div>
                  <div class="kpi-gauge" aria-hidden="true">
                    <svg viewBox="0 0 180 96">
                      <path d="M 34 82 A 56 56 0 0 1 146 82" fill="none" stroke="#E5E7EB" stroke-width="15" stroke-linecap="round" />
                      <path class="g-fill" d="M 34 82 A 56 56 0 0 1 146 82" fill="none" stroke="{fill_col}" stroke-width="15" stroke-linecap="round"
                            stroke-dasharray="{arc_len:.4f}" stroke-dashoffset="{arc_len:.4f}" opacity="0" />
                      <g class="g-pointer" transform="rotate(-90 90 82)">
                        <polygon points="87.4,37 92.6,37 90.8,14 89.2,14" fill="#111827" />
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
        body {{ background: transparent; font-family: 'Inter', sans-serif; padding: 6px 2px; overflow: hidden; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; }}
        .kpi-card {{
          position: relative; background: #FFFFFF; border: 1.5px solid #CBD5E1; border-radius: 12px;
          height: 126px; padding: 12px 16px; box-shadow: 0 2px 5px rgba(15, 23, 42, 0.04);
          transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease; overflow: hidden;
        }}
        .kpi-card.has-gauge {{ cursor: pointer; }}
        .kpi-card:hover {{ border-color: #4338CA; transform: translateY(-3px); box-shadow: 0 10px 20px rgba(67, 56, 202, 0.14); }}
        .kpi-label {{ font-size: 12.5px; font-weight: 600; color: #334155; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; position: relative; z-index: 3; }}
        .kpi-front {{ position: absolute; left: 16px; right: 16px; top: 44px; opacity: 1; transform: translateY(0); transition: opacity 0.2s ease, transform 0.2s ease; }}
        .kpi-value {{ font-size: 28px; font-weight: 800; color: #0F172A; letter-spacing: -0.02em; line-height: 1.15; white-space: nowrap; }}
        .kpi-sub {{ font-size: 11.5px; font-weight: 500; color: #64748B; margin-top: 6px; }}
        .kpi-gauge {{
          position: absolute; inset: 26px 8px 4px 8px; display: flex; align-items: center; justify-content: center;
          opacity: 0; visibility: hidden; transform: scale(0.92); transition: opacity 0.22s ease, transform 0.22s ease, visibility 0.22s ease; pointer-events: none;
        }}
        .kpi-gauge svg {{ width: 100%; height: 100%; max-width: 175px; }}
        .kpi-card.has-gauge.hovered .kpi-front {{ opacity: 0; transform: translateY(-8px); pointer-events: none; }}
        .kpi-card.has-gauge.hovered .kpi-gauge {{ opacity: 1; visibility: visible; transform: scale(1); }}
      </style>
    </head>
    <body>
      <div class="kpi-grid">{"".join(cards_html)}</div>
      <script>
        (function() {{
          const arcLen = {arc_len:.4f};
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
cluster_mtime = CLUSTER_MODEL_PATH.stat().st_mtime if CLUSTER_MODEL_PATH.exists() else 0.0
bundle = build_all_four_techniques(df, cluster_mtime)

best_model_name = bundle["best_model_name"]
cluster_bundle = bundle["cluster_bundle"]
cluster_summary_df = bundle["cluster_summary"]
clustered_df = bundle["clustered_df"]

# =========================================================
# 5. UNIFIED BASELINE + WHAT-IF STATE & SHARED UI HELPERS
# =========================================================
def build_cluster_metadata(summary_df: pd.DataFrame) -> dict:
    ranked = summary_df.sort_values("Average_Final_Grade", ascending=False).reset_index(drop=True)
    tier_styles = [
        ("High-Performing Group", "#059669", "#ECFDF5", "#6EE7B7"),
        ("Moderate Group", "#2563EB", "#EFF6FF", "#93C5FD"),
        ("At-Risk / Support Group", "#DC2626", "#FEF2F2", "#FCA5A5"),
    ]
    meta = {}
    for rank_idx, row in ranked.iterrows():
        cid = int(row["Cluster"])
        name, accent, bg, border = tier_styles[min(rank_idx, len(tier_styles) - 1)]
        meta[cid] = {
            "name": name, "accent": accent, "bg": bg, "border": border,
            "count": int(row["Student_Count"]),
            "avg_g3": float(row["Average_Final_Grade"]),
            "avg_absences": float(row["Average_Absences"]),
            "avg_studytime": float(row["Average_Study_Time"]),
        }
    return meta


cluster_meta = build_cluster_metadata(cluster_summary_df)
clustered_df["Cluster_Tier"] = clustered_df["Cluster"].map(
    lambda cid: cluster_meta.get(int(cid), {}).get("name", f"Cluster {cid}")
)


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


def set_baseline_and_live(profile: dict, label: str):
    """Sets both the live inputs (f_*) and the Baseline snapshot to a clean starting profile."""
    for col, val in profile.items():
        if col in X.columns:
            st.session_state[f"f_{col}"] = val
    st.session_state["baseline_profile"] = {col: st.session_state[f"f_{col}"] for col in X.columns}
    st.session_state["baseline_label"] = label


def apply_whatif_to_live(updates: dict):
    """Modifies only the live sliders/dropdowns while preserving the saved Baseline for comparison."""
    for col, val in updates.items():
        if col in X.columns:
            st.session_state[f"f_{col}"] = val


def reset_live_to_baseline():
    base = st.session_state["baseline_profile"]
    for col, val in base.items():
        if col in X.columns:
            st.session_state[f"f_{col}"] = val


def lock_live_as_baseline():
    st.session_state["baseline_profile"] = {col: st.session_state[f"f_{col}"] for col in X.columns}
    st.session_state["baseline_label"] = "Custom Baseline"


def load_case_by_id(case_id: str):
    for c in STUDENT_CASES:
        if c["id"] == case_id:
            set_baseline_and_live(build_case_profile(c), c["short_name"])
            return


def load_case_and_open_model(case_id: str, target_page: str):
    load_case_by_id(case_id)
    st.session_state["active_page"] = target_page


def load_preset(name: str):
    prof = default_profile()
    if name == "Random":
        rng = random.Random()
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                prof[col] = rng.randint(int(X[col].min()), int(X[col].max()))
            else:
                prof[col] = rng.choice(sorted(X[col].dropna().unique().tolist()))
        set_baseline_and_live(prof, "Random Profile")
    else:
        set_baseline_and_live(prof, "Default Profile")


def get_live_and_baseline() -> tuple[dict, dict, dict]:
    live_prof = {col: st.session_state[f"f_{col}"] for col in X.columns}
    base_prof = st.session_state["baseline_profile"]
    changed_fields = {
        col: (base_prof[col], live_prof[col])
        for col in X.columns
        if base_prof[col] != live_prof[col]
    }
    return base_prof, live_prof, changed_fields


def format_val(col: str, val):
    if isinstance(val, str) and col in VALUE_MAPS:
        return VALUE_MAPS[col].get(val, val)
    return val


def set_page(page_name: str):
    st.session_state["active_page"] = page_name


# Initialize live inputs (f_*) and baseline snapshot
_init_prof = default_profile()
for col, val in _init_prof.items():
    st.session_state.setdefault(f"f_{col}", val)
st.session_state.setdefault("baseline_profile", dict(_init_prof))
st.session_state.setdefault("baseline_label", "Default Profile")
st.session_state.setdefault("active_page", "Linear Regression")

valid_pages = [p[0] for p in NAV_PAGES]
if st.session_state["active_page"] not in valid_pages:
    st.session_state["active_page"] = "Linear Regression"


def render_quick_case_bar():
    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        st.button("Case 1: High-Achiever", use_container_width=True, on_click=load_case_by_id, args=("case_1",))
    with b2:
        st.button("Case 2: Moderate", use_container_width=True, on_click=load_case_by_id, args=("case_2",))
    with b3:
        st.button("Case 3: At-Risk", use_container_width=True, on_click=load_case_by_id, args=("case_3",))
    with b4:
        st.button("Default Profile", use_container_width=True, on_click=load_preset, args=("Default",))
    with b5:
        st.button("Random Profile", use_container_width=True, on_click=load_preset, args=("Random",))


def render_unified_profile_and_whatif(page_key: str, changed_fields: dict):
    """
    Single unified panel combining all 30 Student Profile Inputs with What-If Scenario controls.
    Any edit immediately compares Live (What-If) against the stored Baseline on all charts.
    """
    base_label = st.session_state.get("baseline_label", "Default Profile")
    has_changes = len(changed_fields) > 0

    with st.container(border=True):
        h_left, h_right = st.columns([2.2, 1.5])
        with h_left:
            st.markdown('<p class="panel-heading">🎛️ Student Profile &amp; What-If Simulator</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Baseline: <b>{html.escape(base_label)}</b> · Drag any slider or click a What-If scenario below to compare live on <b>{html.escape(page_key)}</b> charts.</p>',
                unsafe_allow_html=True,
            )
        with h_right:
            ctl1, ctl2 = st.columns(2)
            with ctl1:
                st.button(
                    "🔄 Reset",
                    key=f"uni_reset_{page_key}",
                    use_container_width=True,
                    on_click=reset_live_to_baseline,
                    disabled=(not has_changes),
                    help="Revert all sliders back to the current Baseline.",
                )
            with ctl2:
                st.button(
                    "📌 Set Baseline",
                    key=f"uni_lock_{page_key}",
                    use_container_width=True,
                    on_click=lock_live_as_baseline,
                    disabled=(not has_changes),
                    help="Lock current values as the new Baseline.",
                )

        # Compact 1-row What-If Quick Scenarios
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            st.button(
                "📈 Best Academic",
                key=f"uni_w1_{page_key}",
                use_container_width=True,
                on_click=apply_whatif_to_live,
                args=({"studytime": 4, "absences": 0, "failures": 0, "higher": "yes"},),
            )
        with w2:
            st.button(
                "👨‍👩‍👧 High-Performing",
                key=f"uni_w2_{page_key}",
                use_container_width=True,
                on_click=apply_whatif_to_live,
                args=({"Medu": 4, "Fedu": 4, "Dalc": 1, "Walc": 1, "goout": 2, "absences": 1},),
            )
        with w3:
            st.button(
                "⚠️ High-Risk Test",
                key=f"uni_w3_{page_key}",
                use_container_width=True,
                on_click=apply_whatif_to_live,
                args=({"studytime": 1, "absences": 16, "failures": 2, "higher": "no", "Dalc": 3, "Walc": 4, "goout": 5},),
            )
        with w4:
            st.button(
                "🍺 Party Spike",
                key=f"uni_w4_{page_key}",
                use_container_width=True,
                on_click=apply_whatif_to_live,
                args=({"Dalc": 3, "Walc": 5, "goout": 5, "absences": 12},),
            )

        # Single unified set of 30 Student Profile sliders & dropdowns
        cat_tabs = st.tabs(list(INPUT_TABS.keys()))
        for tab_box, (_, cols) in zip(cat_tabs, INPUT_TABS.items()):
            with tab_box:
                two_cols = st.columns(2)
                for idx, feat in enumerate(cols):
                    if feat not in X.columns:
                        continue
                    with two_cols[idx % 2]:
                        lbl = LABELS.get(feat, feat)
                        hlp = HELP_TEXT.get(feat)
                        w_key = f"f_{feat}"
                        if pd.api.types.is_numeric_dtype(X[feat]):
                            st.slider(lbl, int(X[feat].min()), int(X[feat].max()), step=1, key=w_key, help=hlp)
                        else:
                            opts = sorted(X[feat].dropna().unique().tolist())
                            st.selectbox(
                                lbl, options=opts,
                                format_func=lambda v, c=feat: str(format_val(c, v)),
                                key=w_key, help=hlp,
                            )

        if has_changes:
            changes_str = " · ".join(
                f"<b>{html.escape(LABELS.get(k, k))}</b>: {html.escape(str(format_val(k, old_v)))} → <b>{html.escape(str(format_val(k, new_v)))}</b>"
                for k, (old_v, new_v) in changed_fields.items()
            )
            st.markdown(
                f'<div class="signal-strip"><b>Active What-If Edits ({len(changed_fields)} vs. {html.escape(base_label)}):</b> {changes_str}</div>',
                unsafe_allow_html=True,
            )


def render_smart_recommendations(active: dict):
    with st.container(border=True):
        st.markdown('<p class="panel-heading">💡 Smart Recommendations for Active Profile</p>', unsafe_allow_html=True)
        recs = []
        if active["studytime"] < 3:
            recs.append("📈 **Increase Study Time:** Aim for Level 3 (5–10 hours/week) or Level 4 (>10 hours/week).")
        if active["absences"] > 5:
            recs.append("🏫 **Improve Attendance:** Reducing absences directly lowers academic risk.")
        if active["failures"] > 0:
            recs.append("⚠️ **Targeted Tutoring:** Prior failures are the strongest negative indicator of G3.")
        if active["higher"] == "no":
            recs.append("🎓 **Set Higher Ed Goal:** Higher-education aspiration strongly aligns with higher G3.")
        if active["Dalc"] >= 2 or active["Walc"] >= 3:
            recs.append("🍺 **Reduce Alcohol Intake:** Lower Dalc/Walc improves both predicted G3 and K-Means cluster tier.")
        if not recs:
            recs.append("🌟 **Strong Profile!** Maintain current study, attendance, and lifestyle habits.")
        r_cols = st.columns(min(3, len(recs)))
        for box, rec in zip(r_cols, recs[:3]):
            with box:
                st.info(rec)


def render_best_technique_decision():
    regs = bundle["regressors"]
    km_art = bundle["cluster_metrics"]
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

    sil_score = bundle["cluster_silhouette"]
    g3_spread = cluster_summary_df["Average_Final_Grade"].max() - cluster_summary_df["Average_Final_Grade"].min()

    # Keep Directional Accuracy in the table & decision verdict; exclude it from the line graph
    all_rows = []
    for name, art in ranked_regs:
        all_rows.append({
            "Technique": name,
            "Type": "Supervised (Regression)",
            "Test MAE": round(art["test_mae"], 3),
            "Test RMSE": round(art["test_rmse"], 3),
            "Test MAPE (%)": round(art["test_mape"], 2),
            "Test R²": round(art["test_r2"], 3),
            "Directional Acc. (%)": round(art["test_da"], 1),
            "Suitability": (
                "🏆 Best & Most Accurate" if name == winner_name
                else ("Strong Runner-Up" if name == runner_name else "Higher Error in High Dimensions")
            ),
        })
    all_rows.append({
        "Technique": "Clustering (K-Means)",
        "Type": "Unsupervised (Cluster-Mean Proxy)",
        "Test MAE": round(km_art["test_mae"], 3),
        "Test RMSE": round(km_art["test_rmse"], 3),
        "Test MAPE (%)": round(km_art["test_mape"], 2),
        "Test R²": round(km_art["test_r2"], 3),
        "Directional Acc. (%)": round(km_art["test_da"], 1),
        "Suitability": f"Cohort Segmentation (Silhouette = {sil_score:.3f})",
    })

    metrics_df = pd.DataFrame(all_rows)
    tech_order = metrics_df["Technique"].tolist()
    tech_color_map = {
        "Support Vector Machine (SVM)": "#EF4F36",
        "Linear Regression": "#4338CA",
        "K-Nearest Neighbour (KNN)": "#2563EB",
        "Clustering (K-Means)": "#10B981",
    }
    tech_colors = [tech_color_map[t] for t in tech_order]

    # Build long-format data for MAE, RMSE, MAPE (%), R² (Directional Accuracy excluded from graph)
    metric_specs = [
        ("Test MAE", "MAE", True, "{:.3f}"),
        ("Test RMSE", "RMSE", True, "{:.3f}"),
        ("Test MAPE (%)", "MAPE (%)", True, "{:.2f}%"),
        ("Test R²", "R²", False, "{:.3f}"),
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
                "PerformanceScore": round(perf_score, 1),
                "ExactLabel": fmt.format(raw_v),
                "Rank": f"#{int(ranks.loc[r_idx])}",
            })
    long_df = pd.DataFrame(long_rows)

    def build_comparison_line_chart(
        selected_view: str,
        focus_metric: str,
        is_relative: bool,
        y_domain: list[float],
        show_labels: bool,
        chart_height: int,
    ) -> alt.Chart:
        is_enlarged = chart_height >= 520
        dot_size = 200 if is_enlarged else 140
        stroke_w = 3.8 if is_enlarged else 3.2
        lbl_size = 13 if is_enlarged else 11.5

        # Mode 1: Zoomed into ONE metric (spreads the 4 techniques across X with tight auto-zoomed Y)
        if focus_metric != "All 4 Metrics (Full View)":
            m_name = focus_metric.replace("Zoom: ", "")
            sub_df = long_df[long_df["Metric"] == m_name].copy()
            if selected_view != "All Techniques Together":
                sub_df = sub_df[sub_df["Technique"] == selected_view].copy()

            vals = sub_df["RawValue"].astype(float)
            vmin, vmax = float(vals.min()), float(vals.max())
            pad = max((vmax - vmin) * 0.32, abs(vmax) * 0.08, 0.04)
            z_domain = [round(vmin - pad, 4), round(vmax + pad, 4)]

            line_l = (
                alt.Chart(sub_df)
                .mark_line(strokeWidth=stroke_w, color="#EF4F36", clip=True)
                .encode(
                    x=alt.X("Technique:N", sort=tech_order, title="", axis=alt.Axis(labelAngle=0, labelLimit=240)),
                    y=alt.Y("RawValue:Q", scale=alt.Scale(domain=z_domain), title=f"{m_name} (Exact Value)"),
                    order="TechOrder:Q",
                )
            )
            pts_l = (
                alt.Chart(sub_df)
                .mark_circle(size=dot_size, opacity=1.0, stroke="#FFFFFF", strokeWidth=2.6, clip=True)
                .encode(
                    x=alt.X("Technique:N", sort=tech_order),
                    y=alt.Y("RawValue:Q", scale=alt.Scale(domain=z_domain)),
                    color=alt.Color(
                        "Technique:N",
                        sort=tech_order,
                        scale=alt.Scale(domain=tech_order, range=tech_colors),
                        legend=None,
                    ),
                    tooltip=[
                        "Technique:N",
                        "Metric:N",
                        alt.Tooltip("ExactLabel:N", title="Exact Value"),
                        alt.Tooltip("Rank:N", title="Metric Rank"),
                    ],
                )
            )
            lbl_l = (
                alt.Chart(sub_df)
                .mark_text(dy=-15, fontSize=lbl_size, fontWeight="bold", color="#0F172A", clip=True)
                .encode(
                    x=alt.X("Technique:N", sort=tech_order),
                    y=alt.Y("RawValue:Q", scale=alt.Scale(domain=z_domain)),
                    text="ExactLabel:N",
                )
            )
            zoomed_chart = (line_l + pts_l + lbl_l).properties(height=chart_height).interactive(bind_x=False, bind_y=True)
            return style_altair(
                zoomed_chart,
                title=f"Zoomed View: {m_name} Across Techniques (Scroll to Zoom Y · Drag to Pan)",
                show_grid=True,
            )

        # Mode 2: Full 4-metric line graph (All Techniques Together or One by One)
        y_col = "PerformanceScore" if is_relative else "RawValue"
        y_title = "Performance Score (Higher = Better)" if is_relative else "Metric Value"

        if selected_view == "All Techniques Together":
            plot_df = long_df.copy()
            line_l = (
                alt.Chart(plot_df)
                .mark_line(strokeWidth=stroke_w, clip=True)
                .encode(
                    x=alt.X("Metric:N", sort=metric_order, title="", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain), title=y_title),
                    color=alt.Color(
                        "Technique:N",
                        sort=tech_order,
                        scale=alt.Scale(domain=tech_order, range=tech_colors),
                        legend=alt.Legend(orient="top", title="Technique"),
                    ),
                    order="MetricOrder:Q",
                )
            )
            pts_l = (
                alt.Chart(plot_df)
                .mark_circle(size=dot_size, opacity=1.0, stroke="#FFFFFF", strokeWidth=2.6, clip=True)
                .encode(
                    x=alt.X("Metric:N", sort=metric_order),
                    y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain)),
                    color=alt.Color("Technique:N", sort=tech_order, scale=alt.Scale(domain=tech_order, range=tech_colors)),
                    tooltip=[
                        "Technique:N",
                        "Metric:N",
                        alt.Tooltip("ExactLabel:N", title="Exact Value"),
                        alt.Tooltip("Rank:N", title="Metric Rank"),
                        alt.Tooltip("PerformanceScore:Q", title="Relative Score (0–100)", format=".1f"),
                    ],
                )
            )
            layers = line_l + pts_l
            if show_labels:
                lbl_l = (
                    alt.Chart(plot_df)
                    .mark_text(dy=-13, fontSize=lbl_size - 0.5, fontWeight="bold", clip=True)
                    .encode(
                        x=alt.X("Metric:N", sort=metric_order),
                        y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain)),
                        color=alt.Color("Technique:N", sort=tech_order, scale=alt.Scale(domain=tech_order, range=tech_colors), legend=None),
                        text="ExactLabel:N",
                    )
                )
                layers = layers + lbl_l
            c_title = (
                "All 4 Techniques Across MAE, RMSE, MAPE (%) & R² — Relative Performance"
                if is_relative
                else "All 4 Techniques Across MAE, RMSE, MAPE (%) & R²"
            )
            return style_altair(
                layers.properties(height=chart_height).interactive(bind_x=False, bind_y=True),
                title=c_title,
                legend_orient="top",
                show_grid=is_enlarged,
            )

        # Single Technique View — coral-red line with white-ringed markers + exact labels
        plot_df = long_df[long_df["Technique"] == selected_view].copy()
        line_l = (
            alt.Chart(plot_df)
            .mark_line(strokeWidth=stroke_w + 0.3, color="#EF4F36", clip=True)
            .encode(
                x=alt.X("Metric:N", sort=metric_order, title="", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain), title=y_title),
                order="MetricOrder:Q",
            )
        )
        pts_l = (
            alt.Chart(plot_df)
            .mark_circle(size=dot_size + 15, opacity=1.0, color="#EF4F36", stroke="#FFFFFF", strokeWidth=2.8, clip=True)
            .encode(
                x=alt.X("Metric:N", sort=metric_order),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain)),
                tooltip=[
                    "Technique:N",
                    "Metric:N",
                    alt.Tooltip("ExactLabel:N", title="Exact Value"),
                    alt.Tooltip("Rank:N", title="Metric Rank"),
                    alt.Tooltip("PerformanceScore:Q", title="Relative Score (0–100)", format=".1f"),
                ],
            )
        )
        lbl_l = (
            alt.Chart(plot_df)
            .mark_text(dy=-15, fontSize=lbl_size, fontWeight="bold", color="#0F172A", clip=True)
            .encode(
                x=alt.X("Metric:N", sort=metric_order),
                y=alt.Y(f"{y_col}:Q", scale=alt.Scale(domain=y_domain)),
                text="ExactLabel:N",
            )
        )
        return style_altair(
            (line_l + pts_l + lbl_l).properties(height=chart_height).interactive(bind_x=False, bind_y=True),
            title=f"{selected_view} — MAE, RMSE, MAPE (%) & R²",
            show_grid=is_enlarged,
        )

    # Full-width modal popup dialog for inspecting the enlarged chart (Streamlit >= 1.37)
    if hasattr(st, "dialog"):
        @st.dialog("🔍 Enlarged Technique Comparison Graph", width="large")
        def show_enlarged_dialog(sel_view: str, foc_metric: str, is_rel: bool, y_dom: list[float], show_lbls: bool):
            d_c1, d_c2, d_c3 = st.columns([1.3, 1.1, 1.1])
            with d_c1:
                dlg_view = st.selectbox(
                    "Technique",
                    options=["All Techniques Together"] + tech_order,
                    index=(["All Techniques Together"] + tech_order).index(sel_view),
                    key="dlg_cmp_tech",
                )
            with d_c2:
                focus_opts = ["All 4 Metrics (Full View)", "Zoom: MAE", "Zoom: RMSE", "Zoom: MAPE (%)", "Zoom: R²"]
                dlg_focus = st.selectbox(
                    "Zoom / Focus Metric",
                    options=focus_opts,
                    index=focus_opts.index(foc_metric),
                    key="dlg_cmp_focus",
                )
            with d_c3:
                dlg_lbls = st.checkbox("Show Exact Data Labels", value=True, key="dlg_cmp_labels")

            dlg_domain = y_dom
            if dlg_focus == "All 4 Metrics (Full View)" and not is_rel:
                raw_min = float(min(0.0, round(long_df["RawValue"].min() - 0.5, 1)))
                raw_max = float(math.ceil(long_df["RawValue"].max() + 2.0))
                init_lo = max(raw_min, min(raw_max, float(y_dom[0])))
                init_hi = max(init_lo, min(raw_max, float(y_dom[1])))
                dlg_domain = list(
                    st.slider(
                        "Y-Axis Zoom Range (Drag to Magnify MAE / RMSE / R²)",
                        min_value=raw_min,
                        max_value=raw_max,
                        value=(init_lo, init_hi),
                        step=0.1,
                        key="dlg_y_zoom_slider",
                    )
                )

            dlg_chart = build_comparison_line_chart(dlg_view, dlg_focus, is_rel, dlg_domain, dlg_lbls, chart_height=560)
            st.altair_chart(dlg_chart, use_container_width=True, theme=None)
            st.caption("Tip: Scroll / pinch on the chart to zoom vertically, drag up/down to pan, or double-click to reset zoom.")

    with st.container(border=True):
        st.markdown('<p class="panel-heading">🏆 Technique Comparison &amp; Best Model Decision</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="panel-sub">Evaluation across all 4 techniques on <code>student-por.csv</code> (Directional Accuracy measures above/below cohort mean G3 = {bundle["train_mean"]:.2f} and is retained in the table &amp; verdict, while excluded from the line graph below).</p>',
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
                    <b>Error &amp; Fit Accuracy:</b> Achieves Test MAE <b>{winner_art['test_mae']:.3f}</b>
                    ({mae_improve:+.3f} vs. baseline {baseline_mae:.3f}), Test RMSE <b>{winner_art['test_rmse']:.3f}</b>,
                    Test MAPE <b>{winner_art['test_mape']:.2f}%</b> ({mape_improve:+.2f}% better than baseline {baseline_mape:.2f}%),
                    and Test R² <b>{winner_art['test_r2']:.3f}</b>.
                </p>
                <p style="margin:0 0 6px 0; font-size:13.5px; color:#1E293B;">
                    <b>Directional Accuracy:</b> Correctly predicts above/below cohort mean <b>{winner_art['test_da']:.1f}%</b> of the time
                    ({da_improve:+.1f}% vs. baseline {baseline_da:.1f}%), ahead of <b>{html.escape(runner_name)}</b>
                    ({runner_art['test_da']:.1f}%, MAE {runner_art['test_mae']:.3f}) and <b>{html.escape(third_name)}</b>
                    ({third_art['test_da']:.1f}%, MAE {third_art['test_mae']:.3f}).
                </p>
                <p style="margin:0 0 6px 0; font-size:13.5px; color:#1E293B;">
                    <b>Why It Is Most Suitable:</b> {html.escape(reason_map[winner_name])}
                </p>
                <p style="margin:0; font-size:13.5px; color:#1E293B;">
                    <b>Role of Clustering:</b> Evaluated via training cluster-mean G3 as a benchmark proxy (MAE <b>{km_art['test_mae']:.3f}</b>, R² <b>{km_art['test_r2']:.3f}</b>),
                    K-Means separates students into 3 risk tiers spanning <b>{g3_spread:.2f}</b> G3 points (Silhouette = <b>{sil_score:.3f}</b>)—serving as the ideal companion to <b>{html.escape(winner_name)}</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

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
        st.session_state.setdefault("cmp_enlarge_inline", False)
        st.session_state.setdefault("cmp_show_labels", False)

        # Compact Enlarge, Labels, and Popup Toolbar
        tb1, tb2, tb3 = st.columns([1.15, 1.15, 1.7], gap="medium")
        with tb1:
            is_inline_enlarged = st.toggle("🔍 Enlarge Graph Height", key="cmp_enlarge_inline")
        with tb2:
            show_labels = st.toggle("🏷️ Show Exact Labels", key="cmp_show_labels")
        with tb3:
            if hasattr(st, "dialog"):
                open_popup = st.button("⛶ Open Enlarged Popup View", use_container_width=True, key="btn_open_enlarged_popup")
            else:
                open_popup = False

        # Manual Y-Axis Zoom Range slider
        if is_relative:
            y_domain = [0.0, 110.0]
        elif focus_metric == "All 4 Metrics (Full View)":
            raw_min = float(min(0.0, round(long_df["RawValue"].min() - 0.5, 1)))
            raw_max = float(math.ceil(long_df["RawValue"].max() + 2.0))
            y_domain = list(
                st.slider(
                    "🔎 Y-Axis Zoom Range (Drag right handle down to ~3.5 to magnify MAE, RMSE & R²)",
                    min_value=raw_min,
                    max_value=raw_max,
                    value=(raw_min, raw_max),
                    step=0.1,
                    key="cmp_y_zoom_slider",
                )
            )
        else:
            y_domain = [0.0, 20.0]

        if open_popup and hasattr(st, "dialog"):
            show_enlarged_dialog(selected_view, focus_metric, is_relative, y_domain, show_labels)

        chart_height = 600 if is_inline_enlarged else 380
        final_line_chart = build_comparison_line_chart(
            selected_view=selected_view,
            focus_metric=focus_metric,
            is_relative=is_relative,
            y_domain=y_domain,
            show_labels=show_labels,
            chart_height=chart_height,
        )
        st.altair_chart(final_line_chart, use_container_width=True, theme=None)

        render_chart_explanation(
            "How to Enlarge & Track Actual Values Across Techniques",
            "<b>1. Trackpad / Mouse Zoom:</b> Scroll or pinch directly over the graph to zoom vertically, drag to pan, and double-click to reset. "
            "<b>2. Instant Metric Zoom:</b> Choose <b>Zoom: MAE</b>, <b>Zoom: RMSE</b>, <b>Zoom: MAPE (%)</b>, or <b>Zoom: R²</b> to tightly magnify that metric with exact labels above every dot. "
            "<b>3. Enlarge View:</b> Toggle <b>🔍 Enlarge Graph Height</b> or click <b>⛶ Open Enlarged Popup View</b> for a large interactive view (Directional Accuracy remains in the table above and is excluded from the graph).",
        )


def render_real_case_hypothesis_testing():
    summary_rows = []
    chart_rows = []
    case_evals = []

    for case in STUDENT_CASES:
        prof = build_case_profile(case)
        row_df = pd.DataFrame([prof], columns=X.columns)

        lr_pred = float(np.clip(bundle["regressors"]["Linear Regression"]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))
        knn_pred = float(np.clip(bundle["regressors"]["K-Nearest Neighbour (KNN)"]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))
        svm_pred = float(np.clip(bundle["regressors"]["Support Vector Machine (SVM)"]["pipeline"].predict(row_df)[0], 0.0, MAX_MARK))

        Xc = cluster_bundle["preprocessor"].transform(row_df)
        cl_id = int(cluster_bundle["model"].predict(Xc)[0])
        cl_tier = cluster_meta[cl_id]["name"]

        reg_matches = sum(case["expected_min"] <= val <= case["expected_max"] for val in (lr_pred, knn_pred, svm_pred))
        tier_match = cl_tier == case["expected_tier"]

        if reg_matches == 3 and tier_match:
            verdict, badge_cls = "Confirmed (4/4)", "badge-ok"
        elif reg_matches >= 2 or (reg_matches >= 1 and tier_match):
            verdict, badge_cls = f"Partially Confirmed ({reg_matches + int(tier_match)}/4)", "badge-partial"
        else:
            verdict, badge_cls = f"Not Confirmed ({reg_matches + int(tier_match)}/4)", "badge-miss"

        summary_rows.append({
            "Student Case": case["short_name"],
            "Expected G3": f"≥ {case['expected_min']:.0f}" if case["expected_max"] == 20.0 else ("< 10.0" if case["expected_min"] == 0.0 else f"{case['expected_min']:.0f}–{case['expected_max']:.1f}"),
            "Linear Regression": round(lr_pred, 2),
            "KNN (k=5)": round(knn_pred, 2),
            "SVM (SVR)": round(svm_pred, 2),
            "Clustering (K-Means)": f"C{cl_id} — {cl_tier}",
            "Hypothesis Verdict": verdict,
        })

        for t_lbl, val in [("Linear Regression", lr_pred), ("KNN (k=5)", knn_pred), ("SVM (SVR)", svm_pred)]:
            chart_rows.append({"Case": case["short_name"], "Technique": t_lbl, "Predicted G3": val})

        case_evals.append({
            "case": case, "lr": lr_pred, "knn": knn_pred, "svm": svm_pred,
            "cl_id": cl_id, "cl_tier": cl_tier, "verdict": verdict, "badge_cls": badge_cls,
        })

    with st.container(border=True):
        st.markdown('<p class="panel-heading">🧪 Real-Case Student Hypothesis Testing (3 Cases × All 4 Techniques)</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="panel-sub">Testing 3 realistic student situations across Linear Regression, K-Nearest Neighbour (KNN), Support Vector Machine (SVM), and Clustering.</p>',
            unsafe_allow_html=True,
        )

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(chart_rows)
        case_order = [c["short_name"] for c in STUDENT_CASES]
        tech_order = ["Linear Regression", "KNN (k=5)", "SVM (SVR)"]

        bars = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Case:N", title="", sort=case_order, axis=alt.Axis(labelAngle=0, labelLimit=180, labelPadding=8)),
                xOffset="Technique:N",
                y=alt.Y("Predicted G3:Q", scale=alt.Scale(domain=[0, 20]), title="Predicted Final Grade (G3)"),
                color=alt.Color(
                    "Technique:N", sort=tech_order,
                    scale=alt.Scale(domain=tech_order, range=["#4338CA", "#2563EB", "#059669"]),
                    legend=alt.Legend(orient="top", title="Regression Technique"),
                ),
                tooltip=["Case:N", "Technique:N", alt.Tooltip("Predicted G3:Q", format=".2f")],
            )
        )
        labels = (
            alt.Chart(chart_df)
            .mark_text(dy=-8, fontSize=11.5, fontWeight="bold", color="#0F172A")
            .encode(
                x=alt.X("Case:N", sort=case_order),
                y=alt.Y("Predicted G3:Q", scale=alt.Scale(domain=[0, 20])),
                text=alt.Text("Predicted G3:Q", format=".1f"),
            )
        )
        pass_rule = (
            alt.Chart(pd.DataFrame({"y": [PASS_MARK]}))
            .mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[6, 4])
            .encode(y="y:Q")
        )
        st.altair_chart(
            style_altair(
                (bars + labels + pass_rule).properties(height=340),
                title="Predicted G3 Across 3 Real Student Cases (Red Dashed Line = Pass Mark 10.0)",
                legend_orient="top",
            ),
            use_container_width=True,
            theme=None,
        )

        case_tabs = st.tabs([c["short_name"] for c in STUDENT_CASES])
        for tab_box, ev in zip(case_tabs, case_evals):
            c = ev["case"]
            with tab_box:
                t_left, t_right = st.columns([1.35, 1], gap="large")
                with t_left:
                    st.markdown(
                        f"""
                        <div class="case-card">
                            <span class="{ev['badge_cls']}">{html.escape(ev['verdict'])}</span>
                            <h4 style="margin:8px 0 6px 0; color:#0F172A;">{html.escape(c['title'])}</h4>
                            <p style="margin:0 0 8px 0;"><b>Student Situation:</b> {html.escape(c['story'])}</p>
                            <p style="margin:0 0 6px 0;"><b>Null Hypothesis (H₀):</b> {html.escape(c['h0'])}</p>
                            <p style="margin:0;"><b>Test Hypothesis (H₁):</b> {html.escape(c['h1'])}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        f"⚡ Load {c['short_name']} & Inspect in {best_model_name}",
                        key=f"btn_load_{c['id']}",
                        use_container_width=True,
                        on_click=load_case_and_open_model,
                        args=(c["id"], best_model_name),
                    )
                with t_right:
                    r1, r2 = st.columns(2)
                    with r1:
                        st.metric("📐 Linear Regression", f"{ev['lr']:.2f} / 20")
                        st.metric("⚡ Support Vector Machine (SVM)", f"{ev['svm']:.2f} / 20")
                    with r2:
                        st.metric("🎯 K-Nearest Neighbour (KNN)", f"{ev['knn']:.2f} / 20")
                        st.metric("🧩 Clustering", f"C{ev['cl_id']} ({ev['cl_tier'].split()[0]})")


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
        <p>Adjust any student input or click a What-If scenario inside the unified simulator to compare Baseline vs. What-If live on each technique's charts.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

mean_g3 = df["G3"].mean()
median_g3 = df["G3"].median()
std_g3 = df["G3"].std()
pass_rate = (df["G3"] >= PASS_MARK).mean() * 100
mean_abs = df["absences"].mean()
max_abs = max(1, int(df["absences"].max()))

render_hover_kpi_strip([
    {"label": "👥 Dataset Students", "front_value": f"{len(df):,}", "front_sub": "Deduplicated records", "show_gauge": False},
    {"label": "📊 Mean G3 Grade", "front_value": f"{mean_g3:.2f} / 20", "gauge_value": f"{mean_g3:.2f}/20", "gauge_sub": f"{(mean_g3 / MAX_MARK) * 100:.1f}% of max", "ratio": mean_g3 / MAX_MARK, "fill_color": "#4F6BED"},
    {"label": "📈 Median G3 / Std", "front_value": f"{median_g3:.1f} / {std_g3:.2f}", "gauge_value": f"{median_g3:.1f}/20", "gauge_sub": f"Std Dev: {std_g3:.2f}", "ratio": median_g3 / MAX_MARK, "fill_color": "#4F6BED"},
    {"label": "✅ Cohort Pass Rate", "front_value": f"{pass_rate:.1f}%", "gauge_value": f"{pass_rate:.1f}%", "gauge_sub": "G3 ≥ 10.0", "ratio": pass_rate / 100.0, "fill_color": "#059669"},
    {"label": "📅 Mean Absences", "front_value": f"{mean_abs:.2f}", "gauge_value": f"{mean_abs:.2f}/{max_abs}", "gauge_sub": f"Max: {max_abs} days", "ratio": mean_abs / max_abs, "fill_color": "#DC2626"},
])

# =========================================================
# 7. NAVIGATION BAR (FULL TECHNIQUE NAMES + COMPARISON TAB)
# =========================================================
st.markdown('<p class="nav-label">Navigation</p>', unsafe_allow_html=True)

nav_cols = st.columns([1.05, 1.35, 1.45, 0.85, 1.15])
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
# 8. SUPERVISED TECHNIQUE PAGES (LINEAR REGRESSION, KNN, SVM)
# =========================================================
if active_page in ("Linear Regression", "K-Nearest Neighbour (KNN)", "Support Vector Machine (SVM)"):
    tech_art = bundle["regressors"][active_page]
    tech_pipe = tech_art["pipeline"]

    render_quick_case_bar()
    st.markdown("")

    left_col, right_col = st.columns([1.28, 1], gap="large")
    base_prof, live_prof, changed_fields = get_live_and_baseline()

    with left_col:
        render_unified_profile_and_whatif(active_page, changed_fields)

    base_prof, live_prof, changed_fields = get_live_and_baseline()
    has_whatif = len(changed_fields) > 0

    base_df = pd.DataFrame([base_prof], columns=X.columns)
    live_df = pd.DataFrame([live_prof], columns=X.columns)

    base_pred = float(np.clip(tech_pipe.predict(base_df)[0], 0.0, MAX_MARK))
    live_pred = float(np.clip(tech_pipe.predict(live_df)[0], 0.0, MAX_MARK))
    wif_delta = live_pred - base_pred

    diff_pass = live_pred - PASS_MARK
    percentile = float((df["G3"] <= live_pred).mean() * 100.0)

    with right_col:
        with st.container(border=True):
            st.markdown(f'<p class="panel-heading">{html.escape(active_page)} — Live Forecast</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Test MAE: <b>{tech_art["test_mae"]:.3f}</b> · Test RMSE: <b>{tech_art["test_rmse"]:.3f}</b> · MAPE: <b>{tech_art["test_mape"]:.2f}%</b> · Directional Acc.: <b>{tech_art["test_da"]:.1f}%</b></p>',
                unsafe_allow_html=True,
            )

            render_scroll_gauge(
                score=live_pred,
                max_score=MAX_MARK,
                title=f"{active_page} {'What-If' if has_whatif else 'Predicted'} G3",
                filled_label="What-If G3" if has_whatif else "Predicted",
                remaining_label="Remaining",
                fill_color="#059669" if (has_whatif and wif_delta > 0 and live_pred >= PASS_MARK) else ("#DC2626" if live_pred < PASS_MARK else "#4338CA"),
                decimals=2,
            )

            m1, m2, m3 = st.columns(3)
            with m1:
                if has_whatif:
                    st.metric("What-If G3", f"{live_pred:.2f} / 20", delta=f"{wif_delta:+.2f} vs baseline ({base_pred:.2f})")
                else:
                    st.metric("Predicted G3", f"{live_pred:.2f} / 20", delta=f"{live_pred - mean_g3:+.2f} vs. mean")
            with m2:
                st.metric("Cohort Percentile", f"{percentile:.0f}th")
            with m3:
                st.metric("Vs. Pass (10.0)", f"{diff_pass:+.2f}")

            if has_whatif:
                banner_cls = "whatif-banner" if wif_delta >= 0 else "whatif-banner-neg"
                st.markdown(
                    f"""
                    <div class="{banner_cls}">
                        <b>🧪 What-If Impact ({html.escape(active_page)}):</b>
                        Baseline <b>{base_pred:.2f}</b> → What-If <b>{live_pred:.2f}</b> (<b>{wif_delta:+.2f}</b> marks)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            mae_gain = tech_art["baseline_mae"] - tech_art["test_mae"]
            st.markdown(
                f"""
                <div class="signal-strip">
                    <b>{html.escape(active_page)} Accuracy Snapshot:</b>
                    Test MAE <b>{tech_art['test_mae']:.3f}</b> ({mae_gain:+.3f} vs. baseline) ·
                    RMSE <b>{tech_art['test_rmse']:.3f}</b> ·
                    MAPE <b>{tech_art['test_mape']:.2f}%</b> ·
                    Directional Acc. <b>{tech_art['test_da']:.1f}%</b> ·
                    R² <b>{tech_art['test_r2']:.3f}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("")
            report_row = dict(live_prof)
            report_row["Technique"] = active_page
            report_row["Baseline_G3"] = round(base_pred, 2)
            report_row["Predicted_G3"] = round(live_pred, 2)
            if has_whatif:
                report_row["WhatIf_Delta"] = round(wif_delta, 2)
            report_row["Status"] = "Passing" if live_pred >= PASS_MARK else "At-Risk"
            st.download_button(
                f"⬇️ Export {active_page} Prediction (CSV)",
                data=pd.DataFrame([report_row]).to_csv(index=False).encode("utf-8"),
                file_name=f"prediction_{active_page.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    st.markdown("")

    # --- Technique-Specific Charts Driven Live by Unified Simulator ---
    with st.container(border=True):
        st.markdown(f'<p class="panel-heading">{html.escape(active_page)} — Technique-Specific Diagnostic Charts</p>', unsafe_allow_html=True)

        eval_pts = pd.DataFrame({
            "Actual_G3": tech_art["y_test"],
            "Predicted_G3": tech_art["y_pred_test"],
            "Residual": tech_art["y_test"] - tech_art["y_pred_test"],
        })

        # -----------------------------------------------------
        # 1) LINEAR REGRESSION CHARTS
        # -----------------------------------------------------
        if active_page == "Linear Regression":
            d_left, d_right = st.columns([1.2, 1], gap="large")

            with d_left:
                pre_lr = tech_pipe.named_steps["preprocessor"]
                reg_lr = tech_pipe.named_steps["regressor"]
                feat_names = pre_lr.get_feature_names_out()

                if has_whatif:
                    x_base_t = pre_lr.transform(base_df)[0]
                    x_live_t = pre_lr.transform(live_df)[0]
                    raw_contribs = (x_live_t - x_base_t) * reg_lr.coef_

                    col_deltas = {}
                    for fn, val in zip(feat_names, raw_contribs):
                        if fn.startswith("num__"):
                            orig = fn[len("num__"):]
                        elif fn.startswith("cat__"):
                            rest = fn[len("cat__"):]
                            orig = next((c for c in bundle["cat_feats"] if rest.startswith(c + "_")), rest)
                        else:
                            orig = fn
                        col_deltas[orig] = col_deltas.get(orig, 0.0) + float(val)

                    delta_rows = [
                        {
                            "Feature": LABELS.get(k, k),
                            "Delta_G3": v,
                            "Direction": "Gain (+)" if v >= 0 else "Drop (−)",
                        }
                        for k, v in col_deltas.items()
                        if k in changed_fields
                    ]
                    delta_df = pd.DataFrame(delta_rows).sort_values("Delta_G3", ascending=False)
                    max_abs_d = max(1.0, float(delta_df["Delta_G3"].abs().max()) * 1.32)

                    d_bars = (
                        alt.Chart(delta_df)
                        .mark_bar(cornerRadiusEnd=5)
                        .encode(
                            x=alt.X("Delta_G3:Q", scale=alt.Scale(domain=[-max_abs_d, max_abs_d]), title="Exact Linear Grade Shift (Δ G3)"),
                            y=alt.Y("Feature:N", sort="-x", title=""),
                            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Gain (+)", "Drop (−)"], range=["#059669", "#EF4444"]), legend=alt.Legend(orient="top")),
                            tooltip=["Feature:N", alt.Tooltip("Delta_G3:Q", title="Exact Δ G3", format="+.3f")],
                        )
                        .properties(height=330)
                    )
                    pos_lbl = (
                        alt.Chart(delta_df[delta_df["Delta_G3"] >= 0])
                        .mark_text(dx=6, fontSize=11.5, fontWeight="bold", color="#047857", align="left")
                        .encode(x="Delta_G3:Q", y=alt.Y("Feature:N", sort="-x"), text=alt.Text("Delta_G3:Q", format="+.2f"))
                    )
                    neg_lbl = (
                        alt.Chart(delta_df[delta_df["Delta_G3"] < 0])
                        .mark_text(dx=-6, fontSize=11.5, fontWeight="bold", color="#B91C1C", align="right")
                        .encode(x="Delta_G3:Q", y=alt.Y("Feature:N", sort="-x"), text=alt.Text("Delta_G3:Q", format="+.2f"))
                    )
                    zero_v = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#475569", strokeWidth=1.5).encode(x="x:Q")
                    st.altair_chart(
                        style_altair(
                            (d_bars + pos_lbl + neg_lbl + zero_v).properties(height=330),
                            title="Linear What-If Breakdown: Exact Δ G3 per Changed Feature",
                            legend_orient="top",
                        ),
                        use_container_width=True,
                        theme=None,
                    )

                    biggest = delta_df.iloc[delta_df["Delta_G3"].abs().argmax()]
                    render_chart_explanation(
                        "What-If Insight (Linear Feature Decomposition)",
                        f"Because Linear Regression computes an additive sum (ŷ = β₀ + Σβᵢxᵢ), each bar shows the exact mark shift from your edits vs. baseline. "
                        f"<b>{html.escape(str(biggest['Feature']))}</b> drives the largest shift (<b>{biggest['Delta_G3']:+.2f}</b> marks), "
                        f"and all {len(delta_df)} changed feature(s) move predicted G3 from <b>{base_pred:.2f}</b> to <b>{live_pred:.2f}</b> (<b>{wif_delta:+.2f}</b>).",
                    )
                else:
                    coef_df = pd.DataFrame({
                        "Feature": [f.replace("num__", "").replace("cat__", "") for f in feat_names],
                        "Weight": reg_lr.coef_,
                    })
                    top_pos = coef_df.nlargest(6, "Weight")
                    top_neg = coef_df.nsmallest(6, "Weight")
                    top_coefs = pd.concat([top_pos, top_neg]).drop_duplicates()
                    top_coefs["Effect"] = np.where(top_coefs["Weight"] >= 0, "Positive Weight", "Negative Weight")

                    coef_chart = (
                        alt.Chart(top_coefs)
                        .mark_bar(cornerRadiusEnd=4)
                        .encode(
                            x=alt.X("Weight:Q", title="Linear Coefficient (Impact on G3)"),
                            y=alt.Y("Feature:N", sort="-x", title=""),
                            color=alt.Color("Effect:N", scale=alt.Scale(domain=["Positive Weight", "Negative Weight"], range=["#4338CA", "#EF4444"])),
                            tooltip=["Feature:N", alt.Tooltip("Weight:Q", format="+.3f")],
                        )
                        .properties(height=330)
                    )
                    st.altair_chart(
                        style_altair(coef_chart, title="Linear Regression Feature Coefficients (Top Weights)", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )

                    strongest_pos = top_pos.iloc[0]
                    strongest_neg = top_neg.iloc[0]
                    render_chart_explanation(
                        "How to Read This Chart (Feature Weights)",
                        f"Blue bars push predicted <b>G3</b> higher and red bars pull it down. "
                        f"The strongest positive driver is <b>{html.escape(str(strongest_pos['Feature']))}</b> (<b>{strongest_pos['Weight']:+.2f}</b>), "
                        f"while <b>{html.escape(str(strongest_neg['Feature']))}</b> (<b>{strongest_neg['Weight']:+.2f}</b>) has the largest negative drag. "
                        f"Adjust any slider above to turn this chart into a live per-feature Δ G3 breakdown.",
                    )

            with d_right:
                diag = alt.Chart(pd.DataFrame({"x": [0, 20], "y": [0, 20]})).mark_line(color="#94A3B8", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q", y="y:Q")
                pts_ap = (
                    alt.Chart(eval_pts)
                    .mark_circle(size=60, opacity=0.65, color="#6366F1")
                    .encode(
                        x=alt.X("Actual_G3:Q", scale=alt.Scale(domain=[0, 20]), title="Actual Final Grade (G3)"),
                        y=alt.Y("Predicted_G3:Q", scale=alt.Scale(domain=[0, 20]), title="Linear Predicted G3"),
                        tooltip=["Actual_G3:Q", alt.Tooltip("Predicted_G3:Q", format=".2f"), alt.Tooltip("Residual:Q", format="+.2f")],
                    )
                )
                layers = pts_ap + diag
                base_line = alt.Chart(pd.DataFrame({"y": [base_pred]})).mark_rule(color="#334155", strokeWidth=2.5, strokeDash=[4, 3]).encode(y="y:Q")
                base_lbl = alt.Chart(pd.DataFrame({"x": [0.8], "y": [base_pred], "t": [f"Baseline: {base_pred:.2f}"]})).mark_text(align="left", dy=-7, fontSize=11, fontWeight="bold", color="#334155").encode(x="x:Q", y="y:Q", text="t:N")
                layers = layers + base_line + base_lbl

                if has_whatif:
                    w_col = "#059669" if wif_delta >= 0 else "#DC2626"
                    wif_line = alt.Chart(pd.DataFrame({"y": [live_pred]})).mark_rule(color=w_col, strokeWidth=3).encode(y="y:Q")
                    wif_lbl = alt.Chart(pd.DataFrame({"x": [19.4], "y": [live_pred], "t": [f"What-If: {live_pred:.2f} ({wif_delta:+.2f})"]})).mark_text(align="right", dy=-7, fontSize=11.5, fontWeight="bold", color=w_col).encode(x="x:Q", y="y:Q", text="t:N")
                    layers = layers + wif_line + wif_lbl

                st.altair_chart(
                    style_altair(layers.properties(height=330), title="Linear Fit Plot with Live Baseline vs. What-If Line"),
                    use_container_width=True,
                    theme=None,
                )

                within_2 = float((np.abs(eval_pts["Residual"]) <= 2.0).mean() * 100.0)
                if has_whatif:
                    render_chart_explanation(
                        "What-If Shift on the Linear Fit Plot",
                        f"The dashed slate line marks the <b>Baseline</b> Linear Regression forecast (<b>{base_pred:.2f}</b>), while the solid colored line tracks your live <b>What-If</b> forecast "
                        f"(<b>{live_pred:.2f}</b>, <b>{wif_delta:+.2f}</b>) across the hold-out test cloud (<b>{within_2:.1f}%</b> within ±2.0 marks).",
                    )
                else:
                    render_chart_explanation(
                        "How to Read This Chart (Linear Fit Accuracy)",
                        f"Each dot is a hold-out test student, and the dashed line marks the baseline predicted G3 (<b>{base_pred:.2f}</b>). "
                        f"<b>{within_2:.1f}%</b> of test students fall within <b>±2.0</b> grade points of their actual G3 "
                        f"(Test MAE = <b>{tech_art['test_mae']:.3f}</b>, MAPE = <b>{tech_art['test_mape']:.2f}%</b>, Directional Acc. = <b>{tech_art['test_da']:.1f}%</b>).",
                    )

        # -----------------------------------------------------
        # 2) KNN CHARTS
        # -----------------------------------------------------
        elif active_page == "K-Nearest Neighbour (KNN)":
            d_left, d_right = st.columns([1.2, 1], gap="large")

            pre_knn = tech_pipe.named_steps["preprocessor"]
            reg_knn = tech_pipe.named_steps["regressor"]
            d_base, i_base = reg_knn.kneighbors(pre_knn.transform(base_df), n_neighbors=5)

            nbr_base = bundle["X_train"].iloc[i_base[0]][["studytime", "failures", "absences", "higher", "Medu", "Fedu"]].copy()
            nbr_base.insert(0, "Neighbour", [f"Peer #{i+1}" for i in range(5)])
            nbr_base["Actual G3"] = bundle["y_train"].iloc[i_base[0]].values
            nbr_base["Distance"] = np.round(d_base[0], 3)

            with d_left:
                if has_whatif:
                    d_live, i_live = reg_knn.kneighbors(pre_knn.transform(live_df), n_neighbors=5)
                    nbr_live = bundle["X_train"].iloc[i_live[0]][["studytime", "failures", "absences", "higher", "Medu", "Fedu"]].copy()
                    nbr_live.insert(0, "Neighbour", [f"Peer #{i+1}" for i in range(5)])
                    nbr_live["Actual G3"] = bundle["y_train"].iloc[i_live[0]].values
                    nbr_live["Distance"] = np.round(d_live[0], 3)

                    peer_cmp = pd.concat([
                        nbr_base[["Neighbour", "Actual G3", "Distance"]].assign(Scenario="Baseline Peers"),
                        nbr_live[["Neighbour", "Actual G3", "Distance"]].assign(Scenario="What-If Peers"),
                    ], ignore_index=True)

                    w_col = "#059669" if wif_delta >= 0 else "#DC2626"
                    nbr_bars = (
                        alt.Chart(peer_cmp)
                        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                        .encode(
                            x=alt.X("Neighbour:N", title="5 Closest Training Students (Before vs. After)", axis=alt.Axis(labelAngle=0)),
                            xOffset="Scenario:N",
                            y=alt.Y("Actual G3:Q", scale=alt.Scale(domain=[0, 20]), title="Peer Actual Final Grade (G3)"),
                            color=alt.Color("Scenario:N", scale=alt.Scale(domain=["Baseline Peers", "What-If Peers"], range=["#64748B", w_col]), legend=alt.Legend(orient="top")),
                            tooltip=["Neighbour:N", "Scenario:N", "Actual G3:Q", "Distance:Q"],
                        )
                        .properties(height=270)
                    )
                    l_base = alt.Chart(pd.DataFrame({"y": [base_pred]})).mark_rule(color="#334155", strokeWidth=2, strokeDash=[4, 3]).encode(y="y:Q")
                    l_live = alt.Chart(pd.DataFrame({"y": [live_pred]})).mark_rule(color=w_col, strokeWidth=3).encode(y="y:Q")
                    st.altair_chart(
                        style_altair((nbr_bars + l_base + l_live), title="KNN What-If: Baseline vs. Simulated 5 Nearest Neighbours", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )

                    overlap_cnt = len(set(i_base[0]).intersection(set(i_live[0])))
                    render_chart_explanation(
                        "What-If Insight (Peer Re-Matching)",
                        f"Your edits repositioned this student so KNN matched <b>{5 - overlap_cnt} new historical peer(s)</b> "
                        f"(mean peer G3 moved from <b>{nbr_base['Actual G3'].mean():.2f}</b> to <b>{nbr_live['Actual G3'].mean():.2f}</b>). "
                        f"The distance-weighted KNN prediction shifted from the dashed grey line (<b>{base_pred:.2f}</b>) to the solid line (<b>{live_pred:.2f}</b>, <b>{wif_delta:+.2f}</b>).",
                    )
                    st.caption("Updated 5 Nearest Historical Peers under What-If Scenario:")
                    st.dataframe(nbr_live, use_container_width=True, hide_index=True)
                else:
                    nbr_chart = (
                        alt.Chart(nbr_base)
                        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#2563EB")
                        .encode(
                            x=alt.X("Neighbour:N", title="5 Closest Training Students", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("Actual G3:Q", scale=alt.Scale(domain=[0, 20]), title="Peer Actual Final Grade (G3)"),
                            tooltip=["Neighbour:N", "Actual G3:Q", "Distance:Q", "studytime:Q", "failures:Q", "absences:Q"],
                        )
                        .properties(height=270)
                    )
                    pred_line = alt.Chart(pd.DataFrame({"y": [base_pred]})).mark_rule(color="#059669", strokeWidth=2.5, strokeDash=[5, 4]).encode(y="y:Q")
                    st.altair_chart(
                        style_altair((nbr_chart + pred_line), title="Live 5 Nearest Neighbours vs. KNN Prediction (Green Line)"),
                        use_container_width=True,
                        theme=None,
                    )

                    render_chart_explanation(
                        "How to Read This Chart (Peer-Based Prediction)",
                        f"KNN locates the <b>5 historical students</b> closest to your profile (distance <b>{nbr_base['Distance'].iloc[0]:.2f}</b> to <b>{nbr_base['Distance'].iloc[-1]:.2f}</b>). "
                        f"Their actual grades span <b>{int(nbr_base['Actual G3'].min())}</b> to <b>{int(nbr_base['Actual G3'].max())}</b>, yielding a distance-weighted prediction of <b>{base_pred:.2f} / 20</b>. "
                        f"Drag any slider above to turn this chart into a live per-peer prediction adjustment view.",
                    )
                    st.dataframe(nbr_base, use_container_width=True, hide_index=True)

            with d_right:
                if has_whatif:
                    k_sim_rows = []
                    for k_val, k_model in bundle["knn_k_models"].items():
                        k_sim_rows.append({"k": k_val, "Scenario": "Baseline Profile", "Predicted G3": float(np.clip(k_model.predict(base_df)[0], 0.0, MAX_MARK))})
                        k_sim_rows.append({"k": k_val, "Scenario": "What-If Profile", "Predicted G3": float(np.clip(k_model.predict(live_df)[0], 0.0, MAX_MARK))})
                    k_sim_df = pd.DataFrame(k_sim_rows)
                    w_col = "#059669" if wif_delta >= 0 else "#DC2626"

                    k_sim_chart = (
                        alt.Chart(k_sim_df)
                        .mark_line(point=True, strokeWidth=2.8)
                        .encode(
                            x=alt.X("k:Q", title="Number of Neighbours (k)", axis=alt.Axis(values=list(range(1, 16, 2)))),
                            y=alt.Y("Predicted G3:Q", scale=alt.Scale(domain=[0, 20]), title="Predicted Final Grade (G3)"),
                            color=alt.Color("Scenario:N", scale=alt.Scale(domain=["Baseline Profile", "What-If Profile"], range=["#64748B", w_col]), legend=alt.Legend(orient="top")),
                            tooltip=["k:Q", "Scenario:N", alt.Tooltip("Predicted G3:Q", format=".2f")],
                        )
                        .properties(height=350)
                    )
                    k5_rule = alt.Chart(pd.DataFrame({"x": [5]})).mark_rule(color="#4338CA", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q")
                    st.altair_chart(
                        style_altair((k_sim_chart + k5_rule), title="KNN What-If Stability Across k = 1 to 15 (Indigo Line = k=5)", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )

                    base_vals = k_sim_df[k_sim_df["Scenario"] == "Baseline Profile"]["Predicted G3"].values
                    live_vals = k_sim_df[k_sim_df["Scenario"] == "What-If Profile"]["Predicted G3"].values
                    avg_lift = float(np.mean(live_vals - base_vals))
                    render_chart_explanation(
                        "What-If Insight (Stability Across Neighbourhood Sizes)",
                        f"Comparing Baseline vs. What-If across every <b>k</b> from 1 to 15 confirms whether the simulated shift holds consistently across different peer group sizes. "
                        f"Across all 8 k-values, your edits shift predicted G3 by an average of <b>{avg_lift:+.2f}</b> marks (<b>{wif_delta:+.2f}</b> at <b>k = 5</b>).",
                    )
                else:
                    k_df = bundle["knn_k_df"]
                    k_line = (
                        alt.Chart(k_df)
                        .mark_line(color="#4338CA", strokeWidth=2.5)
                        .encode(
                            x=alt.X("k:Q", title="Number of Neighbours (k)", axis=alt.Axis(values=list(range(1, 16, 2)))),
                            y=alt.Y("Test_MAE:Q", scale=alt.Scale(zero=False), title="Hold-Out Test MAE (Lower = Better)"),
                        )
                    )
                    k_pts = (
                        alt.Chart(k_df)
                        .mark_circle(size=95)
                        .encode(
                            x="k:Q",
                            y="Test_MAE:Q",
                            color=alt.Color("Selected:N", scale=alt.Scale(domain=["Current (k=5)", "Other k"], range=["#DC2626", "#4338CA"]), legend=alt.Legend(orient="top")),
                            tooltip=[alt.Tooltip("k:Q", title="k"), alt.Tooltip("Test_MAE:Q", title="Test MAE", format=".3f")],
                        )
                    )
                    st.altair_chart(
                        style_altair((k_line + k_pts).properties(height=350), title="KNN Sensitivity Curve: k-Value vs. Hold-Out Test MAE", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )

                    k1_mae = float(k_df.loc[k_df["k"] == 1, "Test_MAE"].iloc[0])
                    k5_mae = float(k_df.loc[k_df["k"] == 5, "Test_MAE"].iloc[0])
                    best_k_row = k_df.loc[k_df["Test_MAE"].idxmin()]
                    render_chart_explanation(
                        "How to Read This Chart (Choosing k)",
                        f"At <b>k = 1</b> (Test MAE = <b>{k1_mae:.3f}</b>), KNN memorizes single noisy students and overfits. "
                        f"Increasing <b>k</b> smooths predictions—lowest hold-out error occurs at <b>k = {int(best_k_row['k'])}</b> (<b>{best_k_row['Test_MAE']:.3f}</b>), "
                        f"while the active red dot at <b>k = 5</b> scores <b>{k5_mae:.3f}</b>.",
                    )

        # -----------------------------------------------------
        # 3) SVM (SVR) CHARTS
        # -----------------------------------------------------
        else:
            svr_est = tech_pipe.named_steps["regressor"]
            n_sv = int(svr_est.n_support_[0]) if hasattr(svr_est, "n_support_") else len(svr_est.support_)
            eval_pts["Error_Band"] = np.where(np.abs(eval_pts["Residual"]) <= 2.0, "Within ±2.0 Marks", "Outside ±2.0 Marks")

            st.caption(
                f"SVR Configuration: **Kernel = RBF**, **C = {svr_est.C}**, **ε = {svr_est.epsilon}** · "
                f"Active Support Vectors: **{n_sv}** of **{len(bundle['X_train'])}** training students."
            )
            d_left, d_right = st.columns(2, gap="large")

            with d_left:
                diag = alt.Chart(pd.DataFrame({"x": [0, 20], "y": [0, 20]})).mark_line(color="#94A3B8", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q", y="y:Q")
                pts_ap = (
                    alt.Chart(eval_pts)
                    .mark_circle(size=60, opacity=0.72)
                    .encode(
                        x=alt.X("Actual_G3:Q", scale=alt.Scale(domain=[0, 20]), title="Actual Final Grade (G3)"),
                        y=alt.Y("Predicted_G3:Q", scale=alt.Scale(domain=[0, 20]), title="SVR Predicted G3"),
                        color=alt.Color("Error_Band:N", scale=alt.Scale(domain=["Within ±2.0 Marks", "Outside ±2.0 Marks"], range=["#059669", "#EF4444"])),
                        tooltip=["Actual_G3:Q", alt.Tooltip("Predicted_G3:Q", format=".2f"), alt.Tooltip("Residual:Q", format="+.2f")],
                    )
                )
                svm_layers = pts_ap + diag
                base_l = alt.Chart(pd.DataFrame({"y": [base_pred]})).mark_rule(color="#334155", strokeWidth=2.5, strokeDash=[4, 3]).encode(y="y:Q")
                base_t = alt.Chart(pd.DataFrame({"x": [0.8], "y": [base_pred], "t": [f"Baseline: {base_pred:.2f}"]})).mark_text(align="left", dy=-7, fontSize=11, fontWeight="bold", color="#334155").encode(x="x:Q", y="y:Q", text="t:N")
                svm_layers = svm_layers + base_l + base_t

                if has_whatif:
                    w_col = "#4338CA" if wif_delta >= 0 else "#DC2626"
                    wif_l = alt.Chart(pd.DataFrame({"y": [live_pred]})).mark_rule(color=w_col, strokeWidth=3).encode(y="y:Q")
                    wif_t = alt.Chart(pd.DataFrame({"x": [19.4], "y": [live_pred], "t": [f"What-If: {live_pred:.2f} ({wif_delta:+.2f})"]})).mark_text(align="right", dy=-7, fontSize=11.5, fontWeight="bold", color=w_col).encode(x="x:Q", y="y:Q", text="t:N")
                    svm_layers = svm_layers + wif_l + wif_t

                st.altair_chart(
                    style_altair(svm_layers.properties(height=320), title="SVM (SVR) Margin Accuracy with Live What-If Shift", legend_orient="top"),
                    use_container_width=True,
                    theme=None,
                )

                n_in_band = int((np.abs(eval_pts["Residual"]) <= 2.0).sum())
                n_total = len(eval_pts)
                pct_in_band = (n_in_band / n_total) * 100.0
                if has_whatif:
                    render_chart_explanation(
                        "What-If Shift on the SVR Margin Plot",
                        f"Your edits shift the SVR RBF forecast from the dashed slate line (<b>{base_pred:.2f}</b>) to the solid line "
                        f"(<b>{live_pred:.2f}</b>, <b>{wif_delta:+.2f}</b> marks). Across hold-out testing, <b>{n_in_band}/{n_total}</b> students "
                        f"(<b>{pct_in_band:.1f}%</b>) fall inside the green ±2.0 accuracy band.",
                    )
                else:
                    render_chart_explanation(
                        "How to Read This Chart (SVR Margin Fit)",
                        f"Green dots show <b>{n_in_band} of {n_total}</b> test students (<b>{pct_in_band:.1f}%</b>) predicted within <b>±2.0</b> marks using <b>{n_sv} support vectors</b>. "
                        f"The dashed line tracks your baseline SVR prediction (<b>{base_pred:.2f}</b>). Drag any slider above to compare Baseline vs. What-If live on this plot.",
                    )

            with d_right:
                if has_whatif:
                    solo_candidates = []
                    for col, (_, new_v) in changed_fields.items():
                        solo_prof = dict(base_prof)
                        solo_prof[col] = new_v
                        solo_pred = float(np.clip(tech_pipe.predict(pd.DataFrame([solo_prof], columns=X.columns))[0], 0.0, MAX_MARK))
                        short_col = LABELS.get(col, col).split("(")[0].strip()
                        solo_candidates.append({
                            "Step": f"{short_col}={new_v}",
                            "Predicted G3": solo_pred,
                            "Category": "Single Change",
                            "AbsDiff": abs(solo_pred - base_pred),
                        })
                    solo_candidates = sorted(solo_candidates, key=lambda r: r["AbsDiff"], reverse=True)[:6]

                    lever_rows = [{"Step": "Baseline", "Predicted G3": base_pred, "Category": "Baseline"}] + [
                        {k: r[k] for k in ("Step", "Predicted G3", "Category")} for r in solo_candidates
                    ]
                    if len(changed_fields) > 1:
                        lever_rows.append({"Step": "Combined", "Predicted G3": live_pred, "Category": "Combined What-If"})

                    lever_df = pd.DataFrame(lever_rows)
                    step_order = [r["Step"] for r in lever_rows]
                    comb_col = "#059669" if wif_delta >= 0 else "#DC2626"

                    lev_bars = (
                        alt.Chart(lever_df)
                        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                        .encode(
                            x=alt.X("Step:N", sort=step_order, title="", axis=alt.Axis(labelAngle=-15 if len(lever_rows) > 4 else 0, labelLimit=140)),
                            y=alt.Y("Predicted G3:Q", scale=alt.Scale(domain=[0, 20]), title="SVR Predicted G3"),
                            color=alt.Color(
                                "Category:N",
                                scale=alt.Scale(domain=["Baseline", "Single Change", "Combined What-If"], range=["#64748B", "#6366F1", comb_col]),
                                legend=alt.Legend(orient="top"),
                            ),
                            tooltip=["Step:N", alt.Tooltip("Predicted G3:Q", format=".2f")],
                        )
                    )
                    lev_txt = (
                        alt.Chart(lever_df)
                        .mark_text(dy=-8, fontSize=11.5, fontWeight="bold", color="#0F172A")
                        .encode(x=alt.X("Step:N", sort=step_order), y="Predicted G3:Q", text=alt.Text("Predicted G3:Q", format=".2f"))
                    )
                    pass_r = alt.Chart(pd.DataFrame({"y": [PASS_MARK]})).mark_rule(color="#DC2626", strokeWidth=2, strokeDash=[6, 4]).encode(y="y:Q")
                    st.altair_chart(
                        style_altair((lev_bars + lev_txt + pass_r).properties(height=320), title="SVM (SVR) What-If Sensitivity by Changed Input (Red Line = Pass 10.0)", legend_orient="top"),
                        use_container_width=True,
                        theme=None,
                    )

                    top_mover = solo_candidates[0]
                    render_chart_explanation(
                        "What-If Insight (Nonlinear RBF Lever Impact)",
                        f"SVR's RBF kernel responds nonlinearly to each student habit. Indigo bars isolate each changed input individually, while the final bar shows their combined SVR forecast (<b>{live_pred:.2f}</b>). "
                        f"Largest individual mover: <b>{html.escape(top_mover['Step'])}</b> (<b>{top_mover['Predicted G3'] - base_pred:+.2f}</b> marks to <b>{top_mover['Predicted G3']:.2f}</b>).",
                    )
                else:
                    res_hist = (
                        alt.Chart(eval_pts)
                        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#4338CA")
                        .encode(
                            x=alt.X("Residual:Q", bin=alt.Bin(maxbins=18), title="SVR Prediction Error (Actual − Predicted)"),
                            y=alt.Y("count():Q", title="Test Students"),
                            tooltip=[alt.Tooltip("count():Q", title="Students")],
                        )
                    )
                    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#DC2626", strokeWidth=2).encode(x="x:Q")
                    st.altair_chart(
                        style_altair((res_hist + zero_line).properties(height=320), title="SVM (SVR) Test Residual Distribution"),
                        use_container_width=True,
                        theme=None,
                    )

                    mean_res = float(eval_pts["Residual"].mean())
                    std_res = float(eval_pts["Residual"].std())
                    bias_dir = "very slightly under-predicts" if mean_res > 0.1 else ("very slightly over-predicts" if mean_res < -0.1 else "remains nearly unbiased")
                    render_chart_explanation(
                        "How to Read This Chart (Error Symmetry)",
                        f"Bars tightly centered on the red <b>0</b> line show well-calibrated predictions. "
                        f"Mean residual is <b>{mean_res:+.2f}</b> (SD = <b>{std_res:.2f}</b>), confirming SVR <b>{bias_dir}</b> on average. "
                        f"Adjust any slider above to turn this panel into a live SVR lever sensitivity chart.",
                    )

    st.markdown("")
    render_smart_recommendations(live_prof)

# =========================================================
# 9. UNSUPERVISED TECHNIQUE PAGE: CLUSTERING (K-MEANS, k=3)
# =========================================================
elif active_page == "Clustering":
    render_quick_case_bar()
    st.markdown("")

    left_col, right_col = st.columns([1.22, 1], gap="large")
    base_prof, live_prof, changed_fields = get_live_and_baseline()

    with left_col:
        render_unified_profile_and_whatif("Clustering", changed_fields)

    base_prof, live_prof, changed_fields = get_live_and_baseline()
    has_whatif = len(changed_fields) > 0

    base_df = pd.DataFrame([base_prof], columns=X.columns)
    live_df = pd.DataFrame([live_prof], columns=X.columns)

    X_trans_base = cluster_bundle["preprocessor"].transform(base_df)
    base_cluster = int(cluster_bundle["model"].predict(X_trans_base)[0])
    centroid_dists_base = cluster_bundle["model"].transform(X_trans_base)[0]
    b_info = cluster_meta[base_cluster]

    X_trans_live = cluster_bundle["preprocessor"].transform(live_df)
    live_cluster = int(cluster_bundle["model"].predict(X_trans_live)[0])
    centroid_dists_live = cluster_bundle["model"].transform(X_trans_live)[0]
    l_info = cluster_meta[live_cluster]

    best_pipe = bundle["regressors"][best_model_name]["pipeline"]
    live_g3_base = float(np.clip(best_pipe.predict(base_df)[0], 0.0, MAX_MARK))
    live_g3_sim = float(np.clip(best_pipe.predict(live_df)[0], 0.0, MAX_MARK))

    with right_col:
        with st.container(border=True):
            st.markdown('<p class="panel-heading">Clustering (K-Means, k = 3) — Live Student Segment</p>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="panel-sub">Unsupervised grouping on 30 features (G1, G2, G3 excluded) · Silhouette Score: <b>{bundle["cluster_silhouette"]:.3f}</b></p>',
                unsafe_allow_html=True,
            )

            shift_tag = (
                f" (Shifted C{base_cluster} → C{live_cluster}!)"
                if (has_whatif and live_cluster != base_cluster)
                else (" (Same Cluster)" if has_whatif else "")
            )

            st.markdown(
                f"""
                <div class="cluster-box" style="background:{l_info['bg']}; border:1.5px solid {l_info['border']}; border-left:5px solid {l_info['accent']};">
                    <div style="font-size:15px; font-weight:800; color:{l_info['accent']}; margin-bottom:4px;">
                        🧩 {'What-If' if has_whatif else 'Assigned'} Segment: Cluster {live_cluster} — {l_info['name']}{html.escape(shift_tag)}
                    </div>
                    <div style="color:#334155;">
                        Students: <b>{l_info['count']}</b> · Avg G3: <b>{l_info['avg_g3']:.2f}</b> ·
                        Avg Absences: <b>{l_info['avg_absences']:.2f}</b> · Avg Study Time: <b>{l_info['avg_studytime']:.2f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("")
            render_scroll_gauge(
                score=l_info["avg_g3"],
                max_score=MAX_MARK,
                title=f"Cluster {live_cluster} Average Final Grade",
                filled_label="Cluster Avg G3",
                remaining_label="Remaining",
                fill_color=l_info["accent"],
                decimals=2,
            )

            km_m1, km_m2, km_m3 = st.columns(3)
            with km_m1:
                st.metric("Baseline Cluster", f"C{base_cluster}", help=b_info["name"])
            with km_m2:
                st.metric("What-If Cluster", f"C{live_cluster}" if has_whatif else "—", delta="Changed" if (has_whatif and live_cluster != base_cluster) else ("Unchanged" if has_whatif else None), delta_color="off")
            with km_m3:
                st.metric("Cluster Avg G3", f"{l_info['avg_g3']:.2f} / 20", delta=f"{l_info['avg_g3'] - b_info['avg_g3']:+.2f}" if has_whatif else None)

            if has_whatif:
                banner_cls = "whatif-banner" if l_info["avg_g3"] >= b_info["avg_g3"] else "whatif-banner-neg"
                st.markdown(
                    f"""
                    <div class="{banner_cls}">
                        <b>🧪 What-If Impact (Clustering):</b>
                        Baseline <b>C{base_cluster} ({html.escape(b_info['name'])})</b> →
                        What-If <b>C{live_cluster} ({html.escape(l_info['name'])})</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("")

    # --- Clustering Charts Driven Live by Unified Simulator ---
    with st.container(border=True):
        st.markdown('<p class="panel-heading">Clustering (K-Means) — Live Centroid &amp; Segmentation Charts</p>', unsafe_allow_html=True)

        summary_display = cluster_summary_df.copy()
        summary_display["Profile Tier"] = summary_display["Cluster"].map(lambda cid: cluster_meta[int(cid)]["name"])
        summary_display = summary_display[
            ["Cluster", "Profile Tier", "Student_Count", "Average_Final_Grade", "Average_Absences", "Average_Study_Time"]
        ].round(2)

        top_cl_left, top_cl_right = st.columns([1.2, 1], gap="large")
        with top_cl_left:
            if has_whatif:
                dist_rows = []
                for cid in sorted(cluster_meta.keys()):
                    t_lbl = f"C{cid}: {cluster_meta[cid]['name']}"
                    dist_rows.append({"Cluster Tier": t_lbl, "Scenario": "Baseline", "Distance": float(centroid_dists_base[cid])})
                    dist_rows.append({"Cluster Tier": t_lbl, "Scenario": "What-If", "Distance": float(centroid_dists_live[cid])})
                dist_cmp_df = pd.DataFrame(dist_rows)

                dist_chart = (
                    alt.Chart(dist_cmp_df)
                    .mark_bar(cornerRadiusEnd=5)
                    .encode(
                        x=alt.X("Distance:Q", title="Euclidean Distance to Centroid (Lower = Closer Match)"),
                        y=alt.Y("Cluster Tier:N", title=""),
                        yOffset="Scenario:N",
                        color=alt.Color("Scenario:N", scale=alt.Scale(domain=["Baseline", "What-If"], range=["#64748B", "#059669"]), legend=alt.Legend(orient="top")),
                        tooltip=["Cluster Tier:N", "Scenario:N", alt.Tooltip("Distance:Q", format=".2f")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    style_altair(dist_chart, title="K-Means What-If: Baseline vs. Simulated Centroid Distances", legend_orient="top"),
                    use_container_width=True,
                    theme=None,
                )

                delta_dist = float(centroid_dists_live[live_cluster] - centroid_dists_base[live_cluster])
                render_chart_explanation(
                    "What-If Insight (Centroid Distance Shift)",
                    f"Grey bars show Euclidean distances for the baseline profile; green bars show distances after your edits. "
                    f"Distance to <b>Cluster {live_cluster} ({html.escape(l_info['name'])})</b> shifted by <b>{delta_dist:+.2f}</b> "
                    f"(from <b>{centroid_dists_base[live_cluster]:.2f}</b> to <b>{centroid_dists_live[live_cluster]:.2f}</b>), "
                    f"{'crossing into a new cluster segment!' if live_cluster != base_cluster else 'remaining closest to the same centroid (adjust Alcohol or Parent Education to cross cluster boundaries).'}",
                )
            else:
                dist_df = pd.DataFrame([
                    {
                        "Cluster_ID": cid,
                        "Cluster Tier": f"C{cid}: {cluster_meta[cid]['name']}",
                        "Distance": float(centroid_dists_base[cid]),
                        "Assigned": "Closest (Assigned)" if cid == base_cluster else "Other Cluster",
                    }
                    for cid in sorted(cluster_meta.keys())
                ]).sort_values("Distance").reset_index(drop=True)

                dist_chart = (
                    alt.Chart(dist_df)
                    .mark_bar(cornerRadiusEnd=5)
                    .encode(
                        x=alt.X("Distance:Q", title="Euclidean Distance to Centroid (Lower = Closer Match)"),
                        y=alt.Y("Cluster Tier:N", sort="x", title=""),
                        color=alt.Color("Assigned:N", scale=alt.Scale(domain=["Closest (Assigned)", "Other Cluster"], range=[b_info["accent"], "#94A3B8"])),
                        tooltip=["Cluster Tier:N", alt.Tooltip("Distance:Q", format=".2f")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(
                    style_altair(dist_chart, title="Student Distance to Each K-Means Centroid", legend_orient="top"),
                    use_container_width=True,
                    theme=None,
                )

                best_d = float(dist_df.iloc[0]["Distance"])
                next_d = float(dist_df.iloc[1]["Distance"])
                next_lbl = str(dist_df.iloc[1]["Cluster Tier"])
                render_chart_explanation(
                    "How to Read This Chart (Centroid Assignment)",
                    f"Shorter bars mean a closer match to that cluster's center across all 30 scaled features. "
                    f"This profile sits closest to <b>Cluster {base_cluster} ({html.escape(b_info['name'])})</b> at distance <b>{best_d:.2f}</b> "
                    f"(margin of <b>{next_d - best_d:.2f}</b> ahead of <b>{html.escape(next_lbl)}</b>). Drag any slider above to compare Baseline vs. What-If distances.",
                )

        with top_cl_right:
            cl_bar = (
                alt.Chart(summary_display)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Profile Tier:N", title="", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Average_Final_Grade:Q", scale=alt.Scale(domain=[0, 20]), title="Average Final Grade (G3)"),
                    color=alt.Color(
                        "Profile Tier:N", legend=None,
                        scale=alt.Scale(
                            domain=["High-Performing Group", "Moderate Group", "At-Risk / Support Group"],
                            range=["#059669", "#2563EB", "#DC2626"],
                        ),
                    ),
                    tooltip=["Profile Tier:N", "Student_Count:Q", "Average_Final_Grade:Q", "Average_Absences:Q"],
                )
                .properties(height=270)
            )
            st.altair_chart(style_altair(cl_bar, title="Average Final Grade (G3) by K-Means Cluster"), use_container_width=True, theme=None)

            ranked_sum = summary_display.sort_values("Average_Final_Grade", ascending=False).reset_index(drop=True)
            top_row, mid_row, low_row = ranked_sum.iloc[0], ranked_sum.iloc[1], ranked_sum.iloc[2]
            grade_gap = float(top_row["Average_Final_Grade"] - low_row["Average_Final_Grade"])
            render_chart_explanation(
                "How to Read This Chart (Outcome Validation)",
                f"Even though <b>G3</b> was excluded during clustering, the 3 groups separate cleanly by academic outcome: "
                f"<b>{html.escape(str(top_row['Profile Tier']))}</b> (<b>{top_row['Average_Final_Grade']:.2f}</b>), "
                f"<b>{html.escape(str(mid_row['Profile Tier']))}</b> (<b>{mid_row['Average_Final_Grade']:.2f}</b>), and "
                f"<b>{html.escape(str(low_row['Profile Tier']))}</b> (<b>{low_row['Average_Final_Grade']:.2f}</b>)—a <b>{grade_gap:.2f}-point</b> spread.",
            )

        st.markdown("")
        cx1, cx2 = st.columns(2)
        num_c_opts = ["absences", "studytime", "failures", "Dalc", "Walc", "goout", "Medu", "Fedu", "G3"]
        with cx1:
            cl_x = st.selectbox("Cluster Plot X-Axis", num_c_opts, index=0, format_func=lambda c: LABELS.get(c, c))
        with cx2:
            cl_y = st.selectbox("Cluster Plot Y-Axis", num_c_opts, index=len(num_c_opts) - 1, format_func=lambda c: LABELS.get(c, c))

        cl_scatter = (
            alt.Chart(clustered_df)
            .mark_circle(size=55, opacity=0.52)
            .encode(
                x=alt.X(f"{cl_x}:Q", title=LABELS.get(cl_x, cl_x)),
                y=alt.Y(f"{cl_y}:Q", title=LABELS.get(cl_y, cl_y)),
                color=alt.Color(
                    "Cluster_Tier:N", title="Cluster Tier",
                    scale=alt.Scale(
                        domain=["High-Performing Group", "Moderate Group", "At-Risk / Support Group"],
                        range=["#059669", "#2563EB", "#DC2626"],
                    ),
                ),
                tooltip=["Cluster_Tier:N", "G3:Q", "absences:Q", "studytime:Q", "failures:Q"],
            )
        )

        base_x_val = live_g3_base if cl_x == "G3" else float(base_prof[cl_x])
        base_y_val = live_g3_base if cl_y == "G3" else float(base_prof[cl_y])
        base_pt_df = pd.DataFrame([{"x": base_x_val, "y": base_y_val, "Point": f"Baseline (C{base_cluster})"}])

        base_marker = (
            alt.Chart(base_pt_df)
            .mark_point(shape="diamond", size=240, filled=True, color="#0F172A", stroke="#FFFFFF", strokeWidth=2)
            .encode(x="x:Q", y="y:Q", tooltip=["Point:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f")])
        )
        base_lbl = (
            alt.Chart(base_pt_df)
            .mark_text(dy=-14, fontSize=11, fontWeight="bold", color="#0F172A")
            .encode(x="x:Q", y="y:Q", text="Point:N")
        )
        scatter_layers = cl_scatter + base_marker + base_lbl

        if has_whatif:
            live_x_val = live_g3_sim if cl_x == "G3" else float(live_prof[cl_x])
            live_y_val = live_g3_sim if cl_y == "G3" else float(live_prof[cl_y])
            live_pt_df = pd.DataFrame([{"x": live_x_val, "y": live_y_val, "Point": f"What-If (C{live_cluster})"}])
            path_df = pd.DataFrame([
                {"x": base_x_val, "y": base_y_val, "ord": 1},
                {"x": live_x_val, "y": live_y_val, "ord": 2},
            ])
            move_line = (
                alt.Chart(path_df)
                .mark_line(color="#0F172A", strokeWidth=2.5, strokeDash=[5, 4])
                .encode(x="x:Q", y="y:Q", order="ord:Q")
            )
            live_marker = (
                alt.Chart(live_pt_df)
                .mark_point(shape="diamond", size=290, filled=True, color="#F59E0B", stroke="#0F172A", strokeWidth=2)
                .encode(x="x:Q", y="y:Q", tooltip=["Point:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f")])
            )
            live_lbl = (
                alt.Chart(live_pt_df)
                .mark_text(dy=16, fontSize=11.5, fontWeight="bold", color="#B45309")
                .encode(x="x:Q", y="y:Q", text="Point:N")
            )
            scatter_layers = scatter_layers + move_line + live_marker + live_lbl

        st.altair_chart(
            style_altair(
                scatter_layers.properties(height=320),
                title=f"K-Means Cluster Scatter: {LABELS.get(cl_x, cl_x)} vs. {LABELS.get(cl_y, cl_y)}",
                legend_orient="top",
            ),
            use_container_width=True,
            theme=None,
        )

        xy_corr = float(clustered_df[cl_x].corr(clustered_df[cl_y])) if cl_x != cl_y else 1.0
        corr_desc = "positive" if xy_corr > 0.05 else ("negative" if xy_corr < -0.05 else "weak/flat")
        if has_whatif:
            render_chart_explanation(
                "What-If Movement on the Cluster Scatter",
                f"The dark diamond marks your <b>Baseline</b> student (<b>{base_x_val:.1f}, {base_y_val:.1f}</b>), and the dashed line tracks the simulated move to the gold <b>What-If</b> diamond "
                f"(<b>{live_x_val:.1f}, {live_y_val:.1f}</b>). Switch the X-Axis dropdown to any feature you edited (such as <b>absences</b>, <b>Dalc</b>, or <b>Medu</b>) to inspect the movement along that dimension.",
            )
        else:
            render_chart_explanation(
                "How to Read This Chart (2D Cluster Separation)",
                f"The dark diamond plots your baseline student among all 649 students. Across the cohort, <b>{html.escape(LABELS.get(cl_x, cl_x))}</b> and "
                f"<b>{html.escape(LABELS.get(cl_y, cl_y))}</b> have a <b>{corr_desc}</b> correlation (<b>r = {xy_corr:+.2f}</b>). "
                f"Move any slider above to draw a live trajectory arrow from Baseline to What-If on this plot.",
            )

        with st.expander("View K-Means Cluster Summary Table"):
            st.dataframe(summary_display, use_container_width=True, hide_index=True)

    st.markdown("")
    render_smart_recommendations(live_prof)

# =========================================================
# 10. DEDICATED PAGE: COMPARISON & HYPOTHESIS CASES
# =========================================================
else:
    render_best_technique_decision()
    st.markdown("")
    render_real_case_hypothesis_testing()