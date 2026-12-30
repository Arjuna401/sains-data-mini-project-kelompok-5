import html
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ==================================================
# 1. KONFIGURASI HALAMAN & DESIGN TOKENS (SEMBAKOSMART)
# ==================================================
st.set_page_config(
    page_title="StrokeSmart — Prediksi Risiko Stroke (Kelompok 5)",
    page_icon=":material/ecg_heart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Exact SembakoSmart Color System
BRAND = "#16845B"
BRAND_HOVER = "#116E4B"
BRAND_DARK = "#0D573B"
BRAND_LIGHT = "#E8F7EF"
BG_CANVAS = "#F6F8FB"
SURFACE = "#FFFFFF"
BORDER = "#E8EDF3"
INK = "#182230"
MUTED = "#778397"
SUBTLE = "#9AA4B2"
DANGER = "#ED695F"
DANGER_TEXT = "#D6453D"
DANGER_BG = "#FEECEE"
WARNING = "#D18B24"
WARNING_TEXT = "#C27816"
WARNING_BG = "#FFF3DF"
INFO = "#477CCE"
INFO_BG = "#EAF1FF"
AI_ACCENT = "#8C62CF"
AI_BG = "#F2EAFF"

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
DATASET_PATH = REPO_DIR / "data" / "healthcare-dataset-stroke-data.csv"

NUMERICAL_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
ALL_FEATURES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]
FEATURE_LABELS = {
    "age": "Usia (Tahun)",
    "avg_glucose_level": "Kadar Glukosa",
    "hypertension": "Riwayat Hipertensi",
    "heart_disease": "Penyakit Jantung",
    "bmi": "Body Mass Index (BMI)",
    "ever_married": "Status Menikah",
    "work_type": "Jenis Pekerjaan",
    "smoking_status": "Status Merokok",
    "gender": "Jenis Kelamin",
    "Residence_type": "Wilayah Tinggal",
}
CORE_8_MODELS = [
    "LR - Baseline",
    "LR - Class Weight",
    "LR - SMOTE",
    "RF - Baseline",
    "RF - Class Weight",
    "RF - SMOTE",
    "LR - SMOTENC",
    "RF - SMOTENC",
]

NAV_ITEMS = [
    ("Ringkasan & EDA", "Dashboard & EDA", ":material/grid_view:"),
    ("Prediksi Risiko Stroke (ML)", "Prediksi Risiko (ML)", ":material/ecg_heart:"),
    ("Komparasi Model & ROC", "Komparasi Model & ROC", ":material/monitoring:"),
    ("Confusion Matrix & Threshold", "Matrix & Threshold", ":material/tune:"),
    ("Simulasi Biaya Risiko", "Simulasi Biaya Risiko", ":material/payments:"),
    ("Error Analysis (M2)", "Error Analysis (M2)", ":material/troubleshoot:"),
    ("Laporan, Ekspor CSV & Tim", "Laporan, CSV & Tim", ":material/description:"),
]

# Crisp Lucide-style inline SVG icons (zero emojis)
LUCIDE_SVG = {
    "heart_pulse": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/><path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "bar_chart": '<line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "trending_up": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "check_circle": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "award": '<path d="m15.477 12.89 1.515 8.526a.5.5 0 0 1-.81.47l-3.58-2.687a1 1 0 0 0-1.197 0l-3.586 2.686a.5.5 0 0 1-.81-.469l1.514-8.526"/><circle cx="12" cy="8" r="6"/>',
    "shield_check": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "wallet": '<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>',
    "sliders": '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
    "file_spreadsheet": '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M8 13h2"/><path d="M14 13h2"/><path d="M8 17h2"/><path d="M14 17h2"/>',
    "id_card": '<path d="M16 10h2"/><path d="M16 14h2"/><path d="M6.17 15a3 3 0 0 1 5.66 0"/><circle cx="9" cy="11" r="2"/><rect x="2" y="5" width="20" height="14" rx="2"/>',
    "zap": '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
}


def svg_icon(name: str, size: int = 18, stroke_width: float = 2.0) -> str:
    paths = LUCIDE_SVG.get(name, LUCIDE_SVG["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round">'
        f"{paths}</svg>"
    )


# Inject SembakoSmart SaaS Light CSS (exact AppShell sidebar + cards + pills)
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {{
        --ss-primary: {BRAND};
        --ss-primary-hover: {BRAND_HOVER};
        --ss-primary-light: {BRAND_LIGHT};
        --ss-bg: {BG_CANVAS};
        --ss-surface: {SURFACE};
        --ss-border: {BORDER};
        --ss-ink: {INK};
        --ss-muted: {MUTED};
    }}

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }}

    .stApp {{
        background-color: {BG_CANVAS} !important;
        color: {INK} !important;
    }}

    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1380px !important;
    }}

    /* Sidebar — Exact SembakoSmart AppShell white rail */
    section[data-testid="stSidebar"] {{
        background-color: {SURFACE} !important;
        border-right: 1px solid {BORDER} !important;
    }}
    section[data-testid="stSidebar"] > div {{
        padding-top: 1.15rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }}

    /* Brand mark in sidebar (Exact SembakoSmart AppShell logo style) */
    .ss-brand-row {{
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 6px 18px 6px;
        border-bottom: 1px solid #F0F3F7;
        margin-bottom: 14px;
    }}
    .ss-brand-logo {{
        width: 40px;
        height: 40px;
        border-radius: 12px;
        background: {BRAND};
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 3px 10px rgba(22, 132, 91, 0.24);
        flex-shrink: 0;
    }}
    .ss-brand-title {{
        font-size: 16px;
        font-weight: 800;
        color: {INK};
        line-height: 1.15;
        letter-spacing: -0.02em;
    }}
    .ss-brand-sub {{
        font-size: 11px;
        font-weight: 500;
        color: {MUTED};
        margin-top: 2px;
    }}
    .ss-nav-section {{
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.12em;
        color: {SUBTLE};
        text-transform: uppercase;
        padding: 0 10px;
        margin: 4px 0 8px 0;
    }}

    /* Sidebar Navigation Buttons (Exact SembakoSmart AppShell nav items, zero radio dots!) */
    section[data-testid="stSidebar"] .stButton {{
        margin-bottom: 2px !important;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
        gap: 10px !important;
        padding: 0.62rem 0.85rem !important;
        border-radius: 12px !important;
        border: 1px solid transparent !important;
        background-color: transparent !important;
        color: #637083 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease, color 0.15s ease !important;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background-color: #F3FAF6 !important;
        color: {BRAND} !important;
        border-color: transparent !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: {BRAND_LIGHT} !important;
        color: {BRAND} !important;
        font-weight: 700 !important;
        border: 1px solid transparent !important;
        border-right: 3.5px solid {BRAND} !important;
        box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        background-color: #DCF3E7 !important;
        color: {BRAND_DARK} !important;
        border-right: 3.5px solid {BRAND_DARK} !important;
    }}
    section[data-testid="stSidebar"] .stButton > button p {{
        font-size: 13px !important;
        margin: 0 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button span[data-testid="stIconMaterial"] {{
        font-size: 18px !important;
    }}

    /* Page Header */
    .ss-header {{
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 1.25rem;
    }}
    .ss-eyebrow-row {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
    }}
    .ss-eyebrow {{
        font-size: 10.5px;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: {BRAND};
        text-transform: uppercase;
    }}
    .ss-live-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 9999px;
        background: {BRAND_LIGHT};
        color: {BRAND};
        font-size: 10.5px;
        font-weight: 700;
    }}
    .ss-pulse-dot {{
        width: 6px;
        height: 6px;
        border-radius: 9999px;
        background: {BRAND};
        display: inline-block;
    }}
    .ss-title {{
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {INK};
        margin: 0;
        line-height: 1.2;
    }}
    .ss-subtitle {{
        font-size: 13.5px;
        color: {MUTED};
        margin: 4px 0 0 0;
    }}

    /* KPI Card (Exact SembakoSmart rounded-2xl card with Lucide SVG tile) */
    .ss-kpi-card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
        height: 100%;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }}
    .ss-kpi-card:hover {{
        border-color: #D2DCE8;
        box-shadow: 0 4px 12px rgba(16, 24, 40, 0.05);
    }}
    .ss-kpi-top {{
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 10px;
    }}
    .ss-kpi-label {{
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: {MUTED};
        text-transform: uppercase;
    }}
    .ss-kpi-icon {{
        width: 38px;
        height: 38px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }}
    .ss-kpi-value {{
        margin-top: 10px;
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {INK};
        line-height: 1.15;
    }}
    .ss-kpi-sub {{
        margin-top: 7px;
        font-size: 12px;
        font-weight: 600;
        line-height: 1.35;
    }}

    /* Surface Card container */
    .ss-card {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 18px 22px;
        box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04);
        margin-bottom: 14px;
    }}
    .ss-card-title {{
        font-size: 15px;
        font-weight: 700;
        color: {INK};
        margin: 0;
    }}
    .ss-card-desc {{
        font-size: 12.5px;
        color: {MUTED};
        margin: 3px 0 0 0;
    }}

    /* Status Pills */
    .ss-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 11px;
        border-radius: 9999px;
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 0.02em;
    }}
    .ss-pill-danger {{
        background: {DANGER_BG};
        color: {DANGER_TEXT};
        border: 1px solid rgba(237, 105, 95, 0.25);
    }}
    .ss-pill-warning {{
        background: {WARNING_BG};
        color: {WARNING_TEXT};
        border: 1px solid rgba(209, 139, 36, 0.25);
    }}
    .ss-pill-brand {{
        background: {BRAND_LIGHT};
        color: {BRAND};
        border: 1px solid rgba(22, 132, 91, 0.22);
    }}
    .ss-pill-info {{
        background: {INFO_BG};
        color: {INFO};
        border: 1px solid rgba(71, 124, 206, 0.22);
    }}
    .ss-pill-ai {{
        background: {AI_BG};
        color: {AI_ACCENT};
        border: 1px solid rgba(140, 98, 207, 0.22);
    }}
    .ss-dot {{
        width: 7px;
        height: 7px;
        border-radius: 9999px;
        display: inline-block;
    }}

    /* Callout Banners */
    .ss-banner {{
        padding: 14px 18px;
        border-radius: 14px;
        font-size: 13px;
        line-height: 1.55;
        margin: 12px 0;
    }}
    .ss-banner-brand {{
        background: {BRAND_LIGHT};
        border: 1px solid #C6EBD7;
        color: {BRAND_DARK};
    }}
    .ss-banner-danger {{
        background: {DANGER_BG};
        border: 1px solid #FAD0CC;
        color: #9E2A24;
    }}
    .ss-banner-warning {{
        background: {WARNING_BG};
        border: 1px solid #F7DFB4;
        color: #8C530A;
    }}
    .ss-banner-info {{
        background: {INFO_BG};
        border: 1px solid #CFE0FC;
        color: #264E8E;
    }}

    /* Main-area Buttons & Download Buttons */
    section[data-testid="stMain"] .stButton > button,
    .stFormSubmitButton > button {{
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 13px !important;
        padding: 0.55rem 1.1rem !important;
        transition: all 0.15s ease !important;
        border: 1px solid {BORDER} !important;
        background-color: {SURFACE} !important;
        color: {INK} !important;
    }}
    section[data-testid="stMain"] .stButton > button:hover {{
        border-color: {BRAND} !important;
        color: {BRAND} !important;
        background-color: {BRAND_LIGHT} !important;
    }}
    section[data-testid="stMain"] .stButton > button[kind="primary"],
    .stFormSubmitButton > button {{
        background-color: {BRAND} !important;
        border-color: {BRAND} !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 6px rgba(22, 132, 91, 0.22) !important;
    }}
    section[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {{
        background-color: {BRAND_HOVER} !important;
        border-color: {BRAND_HOVER} !important;
        color: #FFFFFF !important;
    }}

    .stDownloadButton > button {{
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 12.5px !important;
        padding: 0.5rem 1rem !important;
        background-color: {SURFACE} !important;
        color: {BRAND_DARK} !important;
        border: 1.5px solid #BFE6D1 !important;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
    }}
    .stDownloadButton > button:hover {{
        background-color: {BRAND} !important;
        color: #FFFFFF !important;
        border-color: {BRAND} !important;
    }}

    /* Segmented Tabs (SembakoSmart filter tabs style) */
    .stTabs [data-baseweb="tab-list"] {{
        background-color: {SURFACE} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
        padding: 5px !important;
        gap: 6px !important;
        width: fit-content !important;
        margin-bottom: 1rem !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 10px !important;
        padding: 8px 18px !important;
        font-size: 13px !important;
        font-weight: 700 !important;
        color: {MUTED} !important;
        background-color: transparent !important;
        border: none !important;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {BRAND} !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 5px rgba(22, 132, 91, 0.22) !important;
    }}
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {{
        display: none !important;
    }}

    /* Form, Expander, Dataframe containers */
    div[data-testid="stForm"] {{
        background: {SURFACE} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 16px !important;
        padding: 20px 22px !important;
        box-shadow: 0 1px 3px rgba(16, 24, 40, 0.04) !important;
    }}
    details[data-testid="stExpander"] {{
        background: {SURFACE} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {BORDER} !important;
        border-radius: 14px !important;
        overflow: hidden !important;
    }}

    ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: #D7DFE9; border-radius: 9999px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: #B9C5D5; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 2. UI HELPER COMPONENTS (SEMBAKOSMART STYLE)
# ==================================================
TONE_STYLES = {
    "brand": (BRAND_LIGHT, BRAND, BRAND),
    "danger": (DANGER_BG, DANGER, DANGER_TEXT),
    "warning": (WARNING_BG, WARNING, WARNING_TEXT),
    "info": (INFO_BG, INFO, INFO),
    "ai": (AI_BG, AI_ACCENT, AI_ACCENT),
    "muted": ("#F1F5F9", "#475569", MUTED),
}


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    badge_text: str = "Live ML Engine · 10 Model Aktif",
) -> None:
    st.markdown(
        f"""
        <div class="ss-header">
            <div>
                <div class="ss-eyebrow-row">
                    <span class="ss-eyebrow">{html.escape(eyebrow)}</span>
                    <span class="ss-live-pill">
                        <span class="ss-pulse-dot"></span>
                        {html.escape(badge_text)}
                    </span>
                </div>
                <h1 class="ss-title">{html.escape(title)}</h1>
                <p class="ss-subtitle">{html.escape(subtitle)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    icon_name: str,
    tone: str = "brand",
    sub_tone: str = "muted",
) -> None:
    icon_bg, icon_fg, _ = TONE_STYLES.get(tone, TONE_STYLES["brand"])
    _, _, sub_fg = TONE_STYLES.get(sub_tone, TONE_STYLES["muted"])
    icon_html = svg_icon(icon_name, size=18, stroke_width=2.1)
    st.markdown(
        f"""
        <div class="ss-kpi-card">
            <div class="ss-kpi-top">
                <span class="ss-kpi-label">{html.escape(label)}</span>
                <div class="ss-kpi-icon" style="background:{icon_bg}; color:{icon_fg};">{icon_html}</div>
            </div>
            <div class="ss-kpi-value">{html.escape(value)}</div>
            <div class="ss-kpi-sub" style="color:{sub_fg};">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def classify_urgency(prob: float, threshold: float) -> tuple[str, str, str, str]:
    """Return (tier_code, pill_label, css_tone, clinical_recommendation)."""
    waspada_cut = max(0.10, threshold * 0.65)
    if prob >= threshold:
        return (
            "KRITIS",
            "RISIKO TINGGI · PERLU RUJUKAN",
            "danger",
            "Segera jadwalkan pemeriksaan klinis lanjutan (tekanan darah, profil lipid, HbA1c, & evaluasi neurologis).",
        )
    if prob >= waspada_cut:
        return (
            "WASPADA",
            "WASPADA · BORDERLINE",
            "warning",
            "Pantau ketat faktor risiko metabolik (glukosa, BMI, tekanan darah) & evaluasi ulang berkala.",
        )
    return (
        "AMAN",
        "RISIKO RENDAH · AMAN",
        "brand",
        "Pertahankan gaya hidup sehat, aktivitas fisik rutin, dan pemeriksaan kesehatan tahunan.",
    )


def render_pill_html(label: str, tone: str = "brand") -> str:
    dot_color = TONE_STYLES.get(tone, TONE_STYLES["brand"])[1]
    return (
        f'<span class="ss-pill ss-pill-{tone}">'
        f'<span class="ss-dot" style="background:{dot_color};"></span>'
        f"{html.escape(label)}</span>"
    )


def to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    """Export DataFrame as UTF-8 BOM CSV so Excel Indonesia opens columns cleanly."""
    return dataframe.to_csv(index=False).encode("utf-8-sig")


def style_plotly(fig: go.Figure, height: int = 380, legend_top: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color=INK, size=12),
        margin=dict(l=24, r=24, t=42, b=32),
        hoverlabel=dict(
            bgcolor=INK,
            font_size=12,
            font_family="Plus Jakarta Sans, Inter, sans-serif",
            font_color="#FFFFFF",
        ),
        xaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor="#EEF2F6", linecolor=BORDER, zerolinecolor=BORDER),
    )
    if legend_top:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                bgcolor="rgba(255,255,255,0)",
            )
        )
    return fig


# ==================================================
# 3. DATA LOADING & LIVE ML PIPELINE ENGINE (10 MODELS)
# ==================================================
@st.cache_data(show_spinner="Memuat dataset stroke...")
def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        st.error(f"Dataset tidak ditemukan di: {DATASET_PATH}")
        st.stop()
    return pd.read_csv(DATASET_PATH)


@st.cache_resource(show_spinner="Melatih 10 model Machine Learning secara real-time (hanya sekali)...")
def train_all_models():
    df = load_dataset()
    X = df.drop(columns=["id", "stroke"])
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    preprocessor_smotenc = ColumnTransformer(
        transformers=[
            (
                "num",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    cat_indices = list(
        range(
            len(NUMERICAL_FEATURES),
            len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES),
        )
    )

    model_defs = {
        "LR - Baseline": SklearnPipeline(
            [("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000))]
        ),
        "LR - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "LR - SMOTE": ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "RF - Baseline": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "RF - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
                    ),
                ),
            ]
        ),
        "RF - SMOTE": ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "LR - SMOTENC": ImbPipeline(
            [
                ("preprocessor", preprocessor_smotenc),
                ("smotenc", SMOTENC(categorical_features=cat_indices, random_state=42)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "RF - SMOTENC": ImbPipeline(
            [
                ("preprocessor", preprocessor_smotenc),
                ("smotenc", SMOTENC(categorical_features=cat_indices, random_state=42)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "DT - Baseline": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", DecisionTreeClassifier(random_state=42)),
            ]
        ),
        "DT - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", DecisionTreeClassifier(random_state=42, class_weight="balanced")),
            ]
        ),
    }

    fitted_models = {}
    metrics_rows = []
    cm_rows = []
    roc_store = {}
    prob_store = {}
    train_ref_means = {}
    all_dataset_probs = {}

    for name, pipe in model_defs.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        fitted_models[name] = pipe
        prob_store[name] = y_prob
        roc_store[name] = (fpr, tpr)

        X_tr_trans = pipe.named_steps["preprocessor"].transform(X_train)
        if hasattr(X_tr_trans, "toarray"):
            X_tr_trans = X_tr_trans.toarray()
        train_ref_means[name] = np.asarray(X_tr_trans, dtype=float).mean(axis=0)

        if name in ("LR - SMOTENC", "LR - SMOTE", "RF - SMOTENC"):
            all_dataset_probs[name] = pipe.predict_proba(X)[:, 1]

        metrics_rows.append(
            {
                "Model": name,
                "Kategori": "8 Model Utama" if name in CORE_8_MODELS else "Pembanding Decision Tree",
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
                "TP": int(tp),
                "FN": int(fn),
                "FP": int(fp),
                "TN": int(tn),
            }
        )
        cm_rows.append({"Model": name, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})

    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": fitted_models,
        "metrics_df": pd.DataFrame(metrics_rows),
        "cm_df": pd.DataFrame(cm_rows),
        "roc_store": roc_store,
        "prob_store": prob_store,
        "train_ref_means": train_ref_means,
        "all_dataset_probs": all_dataset_probs,
    }


def _map_transformed_col_to_base_feature(col_name: str) -> str:
    clean = col_name.split("__", 1)[-1]
    for feat in NUMERICAL_FEATURES + CATEGORICAL_FEATURES:
        if clean == feat or clean.startswith(f"{feat}_"):
            return feat
    return clean


def compute_local_feature_contributions(
    model_name: str, input_df: pd.DataFrame, bundle_obj: dict
) -> tuple[pd.DataFrame, str]:
    pipe = bundle_obj["models"][model_name]
    prep = pipe.named_steps["preprocessor"]
    est = pipe.named_steps["model"]
    x_trans = prep.transform(input_df)
    if hasattr(x_trans, "toarray"):
        x_trans = x_trans.toarray()
    x_vec = np.asarray(x_trans, dtype=float).ravel()
    ref_vec = bundle_obj["train_ref_means"][model_name]

    try:
        raw_names = list(prep.get_feature_names_out())
    except Exception:
        raw_names = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    grouped = {f: 0.0 for f in ALL_FEATURES}

    if hasattr(est, "coef_"):
        coefs = np.asarray(est.coef_, dtype=float).ravel()
        contribs = coefs * (x_vec - ref_vec)
        for cname, val in zip(raw_names, contribs):
            base = _map_transformed_col_to_base_feature(str(cname))
            grouped[base] = grouped.get(base, 0.0) + float(val)
        method_label = "Kontribusi Log-Odds Eksak (Koefisien x Deviasi dari Rata-rata Latih)"
    else:
        imps = np.asarray(est.feature_importances_, dtype=float).ravel()
        for cname, imp, xv, rv in zip(raw_names, imps, x_vec, ref_vec):
            base = _map_transformed_col_to_base_feature(str(cname))
            direction = 1.0 if (xv - rv) >= 0 else -1.0
            grouped[base] = grouped.get(base, 0.0) + float(imp * direction)
        method_label = "Feature Importance Berarah (Bobot Pohon x Arah Deviasi Pasien)"

    rows = []
    for feat, val in grouped.items():
        raw_val = input_df.iloc[0][feat]
        rows.append(
            {
                "Fitur": FEATURE_LABELS.get(feat, feat),
                "Nilai Pasien": str(raw_val),
                "Kontribusi": round(val, 4),
                "Arah": "Meningkatkan Risiko" if val >= 0 else "Menurunkan Risiko",
            }
        )
    out = pd.DataFrame(rows)
    out["Abs"] = out["Kontribusi"].abs()
    out = out.sort_values("Abs", ascending=True).drop(columns=["Abs"])
    return out, method_label


def run_counterfactual_scenarios(
    model_name: str, input_df: pd.DataFrame, base_prob: float, bundle_obj: dict
) -> pd.DataFrame:
    pipe = bundle_obj["models"][model_name]
    row = input_df.iloc[0]
    scenarios = []

    def eval_mod(label: str, mods: dict):
        mod_df = input_df.copy()
        for k, v in mods.items():
            mod_df[k] = v
        new_prob = float(pipe.predict_proba(mod_df)[0, 1])
        scenarios.append(
            {
                "Skenario Intervensi (What-If)": label,
                "Probabilitas Awal": base_prob * 100,
                "Probabilitas Baru": new_prob * 100,
                "Perubahan Risiko (Δ)": (new_prob - base_prob) * 100,
            }
        )

    if float(row["avg_glucose_level"]) > 105:
        eval_mod("Kontrol Glukosa ke Normal (95 mg/dL)", {"avg_glucose_level": 95.0})
    if float(row["bmi"]) > 25.0:
        eval_mod("Turunkan BMI ke Ideal (23,0 kg/m²)", {"bmi": 23.0})
    if str(row["smoking_status"]) in ("smokes", "formerly smoked"):
        eval_mod("Status Non-Perokok (never smoked)", {"smoking_status": "never smoked"})
    if int(row["hypertension"]) == 1:
        eval_mod("Simulasi Tanpa Hipertensi (Terkontrol = 0)", {"hypertension": 0})

    combo_mods = {}
    if float(row["avg_glucose_level"]) > 105:
        combo_mods["avg_glucose_level"] = 95.0
    if float(row["bmi"]) > 25.0:
        combo_mods["bmi"] = 23.0
    if str(row["smoking_status"]) in ("smokes", "formerly smoked"):
        combo_mods["smoking_status"] = "never smoked"
    if len(combo_mods) >= 2:
        eval_mod("Kombinasi Intervensi Gaya Hidup (Glukosa + BMI + Rokok)", combo_mods)

    if not scenarios:
        eval_mod("Simulasi Kenaikan Glukosa (210 mg/dL)", {"avg_glucose_level": 210.0})
        eval_mod("Simulasi Tambahan Hipertensi (1)", {"hypertension": 1})

    return pd.DataFrame(scenarios)


def normalize_batch_csv(raw_df: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    aliases = {
        "jenis_kelamin": "gender",
        "kelamin": "gender",
        "sex": "gender",
        "usia": "age",
        "umur": "age",
        "hipertensi": "hypertension",
        "tekanan_darah_tinggi": "hypertension",
        "penyakit_jantung": "heart_disease",
        "jantung": "heart_disease",
        "pernah_menikah": "ever_married",
        "menikah": "ever_married",
        "pekerjaan": "work_type",
        "jenis_pekerjaan": "work_type",
        "tempat_tinggal": "Residence_type",
        "wilayah": "Residence_type",
        "residence_type": "Residence_type",
        "glukosa": "avg_glucose_level",
        "kadar_glukosa": "avg_glucose_level",
        "glucose": "avg_glucose_level",
        "imt": "bmi",
        "status_merokok": "smoking_status",
        "merokok": "smoking_status",
    }

    renamed = {}
    for col in raw_df.columns:
        low = str(col).strip().lower().replace(" ", "_")
        if low in aliases:
            renamed[col] = aliases[low]
        elif low == "residence_type":
            renamed[col] = "Residence_type"
        elif low in [f.lower() for f in ALL_FEATURES]:
            for f in ALL_FEATURES:
                if f.lower() == low:
                    renamed[col] = f
                    break

    norm = raw_df.rename(columns=renamed).copy()
    missing = [f for f in ALL_FEATURES if f not in norm.columns]
    if missing:
        return None, missing

    for num_col in NUMERICAL_FEATURES:
        norm[num_col] = pd.to_numeric(norm[num_col], errors="coerce")
    for cat_col in CATEGORICAL_FEATURES:
        norm[cat_col] = norm[cat_col].fillna("Unknown").astype(str).str.strip()

    return norm, []


bundle = train_all_models()
df = bundle["df"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]
metrics_df = bundle["metrics_df"]
cm_df = bundle["cm_df"]
roc_store = bundle["roc_store"]
prob_store = bundle["prob_store"]
fitted_models = bundle["models"]

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []
if "active_page" not in st.session_state:
    st.session_state["active_page"] = NAV_ITEMS[0][0]


# ==================================================
# 4. SIDEBAR NAVIGASI (EXACT SEMBAKOSMART APPSHELL)
# ==================================================
with st.sidebar:
    st.markdown(
        f"""
        <div class="ss-brand-row">
            <div class="ss-brand-logo">{svg_icon("heart_pulse", size=22, stroke_width=2.3)}</div>
            <div style="min-width:0;">
                <div class="ss-brand-title">StrokeSmart</div>
                <div class="ss-brand-sub">Kelompok 5 · Sains Data UMB</div>
            </div>
        </div>
        <div class="ss-nav-section">Menu Utama</div>
        """,
        unsafe_allow_html=True,
    )

    for page_key, page_label, page_icon in NAV_ITEMS:
        is_active = st.session_state["active_page"] == page_key
        if st.button(
            page_label,
            key=f"nav_{page_key}",
            icon=page_icon,
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

    st.markdown(
        f'<div style="border-top:1px solid #F0F3F7;margin:14px 0 12px 0;"></div>'
        f'<div class="ss-nav-section">Pengaturan Global</div>',
        unsafe_allow_html=True,
    )
    include_dt = st.toggle("Sertakan Decision Tree (10 Model)", value=True)
    default_threshold = st.slider(
        "Threshold Skrining Default",
        min_value=0.10,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Ambang probabilitas minimum agar pasien ditandai Berisiko Tinggi (KRITIS).",
    )

    st.markdown(
        f"""
        <div style="margin-top:14px;padding:12px 14px;border-radius:14px;background:#F8FAFC;border:1px solid {BORDER};">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;">
                <div style="width:28px;height:28px;border-radius:8px;background:{BRAND_LIGHT};color:{BRAND};display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                    {svg_icon("shield_check", size=15, stroke_width=2.2)}
                </div>
                <div>
                    <div style="font-size:11px;font-weight:700;color:{INK};line-height:1.15;">Model Rekomendasi</div>
                    <div style="font-size:12px;font-weight:800;color:{BRAND};">LR - SMOTENC</div>
                </div>
            </div>
            <div style="font-size:11px;color:{MUTED};line-height:1.45;">
                Recall <b>80,0%</b> · F1 <b>0,2410</b> · AUC <b>0,8373</b><br>
                Split 80:20 · <code>random_state=42</code>
            </div>
        </div>
        <div style="text-align:center;font-size:10px;font-weight:700;letter-spacing:0.12em;color:{SUBTLE};margin-top:14px;">
            STROKESMART · V2.0
        </div>
        """,
        unsafe_allow_html=True,
    )

menu = st.session_state["active_page"]
active_models = (
    metrics_df["Model"].tolist()
    if include_dt
    else [m for m in metrics_df["Model"].tolist() if m in CORE_8_MODELS]
)
active_metrics = metrics_df[metrics_df["Model"].isin(active_models)].reset_index(drop=True)
active_cm = cm_df[cm_df["Model"].isin(active_models)].reset_index(drop=True)


# ==================================================
# HALAMAN 1: RINGKASAN EKSEKUTIF & EDA INTERAKTIF
# ==================================================
if menu == "Ringkasan & EDA":
    render_page_header(
        eyebrow="Ringkasan Klinis & Data",
        title="StrokeSmart Risk Intelligence",
        subtitle="Dashboard analitik end-to-end untuk deteksi dini risiko stroke pada dataset medis tidak seimbang (5.110 pasien).",
        badge_text=f"Sinkron Real-Time · {len(active_models)} Model Terlatih",
    )

    total = len(df)
    stroke_cnt = int((df["stroke"] == 1).sum())
    non_stroke_cnt = int((df["stroke"] == 0).sum())
    stroke_pct = stroke_cnt / total * 100
    missing_bmi = int(df["bmi"].isna().sum())
    best_smotenc = metrics_df.loc[metrics_df["Model"] == "LR - SMOTENC"].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Pasien", f"{total:,}", "10 fitur klinis + 1 target", "users", "info", "muted")
    with k2:
        render_kpi_card("Kasus Stroke (1)", f"{stroke_cnt:,}", f"{stroke_pct:.2f}% (kelas minoritas)", "alert", "danger", "danger")
    with k3:
        render_kpi_card("Rasio Imbalance", f"{non_stroke_cnt / stroke_cnt:.1f} : 1", f"{non_stroke_cnt:,} tidak stroke", "scale", "warning", "warning")
    with k4:
        render_kpi_card(
            "Recall LR - SMOTENC",
            f"{best_smotenc['Recall']:.0%}",
            f"40/50 stroke terdeteksi (F1 {best_smotenc['F1-Score']:.4f})",
            "target",
            "brand",
            "brand",
        )
    with k5:
        render_kpi_card("Missing Value BMI", f"{missing_bmi}", f"{missing_bmi / total * 100:.2f}% diimputasi median", "activity", "ai", "muted")

    st.markdown(
        """
        <div class="ss-banner ss-banner-info">
            <b>Mengapa Accuracy 95,21% Menyesatkan (Accuracy Trap)?</b>
            Karena <b>95,13%</b> data adalah pasien tidak stroke, model <code>LR - Baseline</code> meraih Accuracy 95,21% namun
            <b>Recall hanya 2%</b> (melewatkan 49 dari 50 pasien stroke). Dengan <b>SMOTENC</b>, Recall melonjak ke <b>80%</b>
            dan memangkas False Negative dari 49 menjadi hanya 10 kasus.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.markdown('<div class="ss-card"><p class="ss-card-title">Distribusi Kelas Target</p><p class="ss-card-desc">Perbandingan absolut pasien Tidak Stroke vs Stroke</p></div>', unsafe_allow_html=True)
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=["Tidak Stroke (0)", "Stroke (1)"],
                    y=[non_stroke_cnt, stroke_cnt],
                    marker_color=[BRAND, DANGER],
                    text=[f"{non_stroke_cnt:,} ({100 - stroke_pct:.2f}%)", f"{stroke_cnt:,} ({stroke_pct:.2f}%)"],
                    textposition="outside",
                    width=0.52,
                )
            ]
        )
        fig_bar.update_layout(yaxis_title="Jumlah Pasien", showlegend=False)
        fig_bar.update_yaxes(range=[0, non_stroke_cnt * 1.15])
        st.plotly_chart(style_plotly(fig_bar, height=340), width="stretch")

    with c_right:
        st.markdown('<div class="ss-card"><p class="ss-card-title">Proporsi Ketidakseimbangan Kelas</p><p class="ss-card-desc">Visualisasi rasio 19,5 : 1 pada dataset penuh</p></div>', unsafe_allow_html=True)
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Tidak Stroke (0)", "Stroke (1)"],
                    values=[non_stroke_cnt, stroke_cnt],
                    hole=0.62,
                    marker_colors=[BRAND, DANGER],
                    textinfo="percent",
                    hovertemplate="<b>%{label}</b><br>Jumlah: %{value:,}<br>Proporsi: %{percent}<extra></extra>",
                )
            ]
        )
        fig_donut.add_annotation(
            text=f"<b>{stroke_pct:.2f}%</b><br><span style='font-size:11px;color:{MUTED}'>Stroke</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=18, color=DANGER_TEXT),
        )
        st.plotly_chart(style_plotly(fig_donut, height=340, legend_top=True), width="stretch")

    st.markdown(
        '<div class="ss-card"><p class="ss-card-title">Eksplorasi Fitur Klinis Interaktif (Live EDA)</p>'
        '<p class="ss-card-desc">Filter segmen pasien secara langsung lalu unduh hasil subset data ke format CSV siap Excel</p></div>',
        unsafe_allow_html=True,
    )
    f1, f2, f3, f4 = st.columns([1.1, 1.3, 1.1, 1.5])
    with f1:
        sel_gender = st.multiselect(
            "Gender",
            options=sorted(df["gender"].unique().tolist()),
            default=sorted(df["gender"].unique().tolist()),
        )
    with f2:
        sel_smoking = st.multiselect(
            "Status Merokok",
            options=sorted(df["smoking_status"].unique().tolist()),
            default=sorted(df["smoking_status"].unique().tolist()),
        )
    with f3:
        sel_hyp = st.multiselect(
            "Hipertensi",
            options=[0, 1],
            default=[0, 1],
            format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
        )
    with f4:
        age_range = st.slider(
            "Rentang Usia (tahun)",
            float(df["age"].min()),
            float(df["age"].max()),
            (0.0, 82.0),
        )

    filtered_df = df[
        df["gender"].isin(sel_gender)
        & df["smoking_status"].isin(sel_smoking)
        & df["hypertension"].isin(sel_hyp)
        & df["age"].between(age_range[0], age_range[1])
    ]

    bar_info, bar_dl1, bar_dl2 = st.columns([2.4, 1, 1])
    with bar_info:
        if len(filtered_df) > 0:
            filt_stroke_cnt = int(filtered_df["stroke"].sum())
            filt_stroke_pct = filtered_df["stroke"].mean() * 100
            pill_total = render_pill_html(f"{len(filtered_df):,} Pasien Terfilter", "info")
            pill_stroke = render_pill_html(f"{filt_stroke_cnt} Stroke ({filt_stroke_pct:.2f}%)", "danger")
            st.markdown(f"{pill_total} {pill_stroke}", unsafe_allow_html=True)
        else:
            st.warning("Tidak ada pasien yang cocok dengan kombinasi filter saat ini.")
    with bar_dl1:
        st.download_button(
            "Download Dataset (.csv)",
            data=to_csv_bytes(filtered_df),
            file_name=f"stroke_dataset_filtered_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            disabled=len(filtered_df) == 0,
        )
    with bar_dl2:
        desc_df = filtered_df[NUMERICAL_FEATURES].describe().round(3).reset_index() if len(filtered_df) > 0 else pd.DataFrame()
        st.download_button(
            "Download Statistik (.csv)",
            data=to_csv_bytes(desc_df),
            file_name=f"statistik_deskriptif_stroke_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            disabled=len(filtered_df) == 0,
        )

    if len(filtered_df) > 0:
        e1, e2 = st.columns(2)
        with e1:
            plot_df = filtered_df.copy()
            plot_df["Status"] = plot_df["stroke"].map({0: "Tidak Stroke (0)", 1: "Stroke (1)"})
            fig_age = px.box(
                plot_df,
                x="Status",
                y="age",
                color="Status",
                color_discrete_map={"Tidak Stroke (0)": BRAND, "Stroke (1)": DANGER},
                points="outliers",
                title="Distribusi Usia Berdasarkan Status Stroke",
            )
            fig_age.update_layout(showlegend=False, xaxis_title="", yaxis_title="Usia (Tahun)")
            st.plotly_chart(style_plotly(fig_age, height=360), width="stretch")

        with e2:
            fig_scat = px.scatter(
                plot_df,
                x="age",
                y="avg_glucose_level",
                color="Status",
                color_discrete_map={"Tidak Stroke (0)": "#93C5FD", "Stroke (1)": DANGER},
                opacity=0.72,
                hover_data=["gender", "bmi", "hypertension", "heart_disease", "smoking_status"],
                title="Peta Sebaran Usia vs Kadar Glukosa",
            )
            fig_scat.update_layout(xaxis_title="Usia (Tahun)", yaxis_title="Kadar Glukosa (mg/dL)")
            st.plotly_chart(style_plotly(fig_scat, height=360, legend_top=True), width="stretch")

        c_corr, c_rate = st.columns(2)
        with c_corr:
            corr = filtered_df[NUMERICAL_FEATURES + ["stroke"]].corr().round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale=["#477CCE", "#FFFFFF", "#ED695F"],
                zmin=-1,
                zmax=1,
                title="Matriks Korelasi Fitur Numerik & Target Stroke",
            )
            st.plotly_chart(style_plotly(fig_corr, height=360), width="stretch")

        with c_rate:
            age_bins = pd.cut(
                filtered_df["age"],
                bins=[0, 30, 45, 60, 75, 100],
                labels=["<=30 thn", "31-45 thn", "46-60 thn", "61-75 thn", ">75 thn"],
            )
            rate_df = (
                filtered_df.assign(kelompok_usia=age_bins)
                .groupby("kelompok_usia", observed=False)["stroke"]
                .agg(["count", "mean"])
                .reset_index()
            )
            rate_df["stroke_pct"] = (rate_df["mean"] * 100).round(2)
            fig_rate = go.Figure(
                data=[
                    go.Bar(
                        x=rate_df["kelompok_usia"].astype(str),
                        y=rate_df["stroke_pct"],
                        marker_color=[BRAND if v < 5 else (WARNING if v < 12 else DANGER) for v in rate_df["stroke_pct"]],
                        text=[f"{v:.1f}%<br>(n={c})" for v, c in zip(rate_df["stroke_pct"], rate_df["count"])],
                        textposition="outside",
                    )
                ]
            )
            fig_rate.update_layout(
                title="Persentase Kasus Stroke per Kelompok Usia",
                xaxis_title="Kelompok Usia",
                yaxis_title="Prevalensi Stroke (%)",
                showlegend=False,
            )
            fig_rate.update_yaxes(range=[0, max(25.0, float(rate_df["stroke_pct"].max()) * 1.25)])
            st.plotly_chart(style_plotly(fig_rate, height=360), width="stretch")

        with st.expander("Lihat Pratinjau Dataset Terfilter & Statistik Deskriptif"):
            st.dataframe(filtered_df.head(50), width="stretch", hide_index=True)
            st.dataframe(desc_df, width="stretch", hide_index=True)


# ==================================================
# HALAMAN 2: PREDIKSI RISIKO STROKE (REAL ML STUDIO)
# ==================================================
elif menu == "Prediksi Risiko Stroke (ML)":
    render_page_header(
        eyebrow="Rekomendasi Cerdas · Live Inference",
        title="Studio Prediksi Risiko Stroke",
        subtitle="Inferensi Machine Learning real-time untuk pasien tunggal (dilengkapi explainability & what-if), skrining batch CSV, dan daftar prioritas cohort.",
        badge_text="Real-Time Predict Proba · Explainable ML",
    )

    tab_single, tab_batch, tab_cohort = st.tabs(
        [
            ":material/person_search: Prediksi Pasien Tunggal & Explainability",
            ":material/upload_file: Skrining Massal Upload CSV (Batch)",
            ":material/format_list_numbered: Daftar Prioritas Cohort (1.022 Uji)",
        ]
    )

    # ---------- TAB 1: SINGLE PATIENT REAL ML PREDICTION ----------
    with tab_single:
        PRESETS = {
            "Kustom / Manual": {
                "nama": "Pasien Simulasi 01",
                "gender": "Male",
                "age": 58.0,
                "hypertension": 1,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 156.0,
                "bmi": 29.8,
                "smoking_status": "formerly smoked",
            },
            "Sehat Usia Muda (Low Risk)": {
                "nama": "Rina — Kontrol Rutin",
                "gender": "Female",
                "age": 29.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 88.5,
                "bmi": 22.1,
                "smoking_status": "never smoked",
            },
            "Komorbid Lansia (High Risk)": {
                "nama": "Bpk. Hendra — Poli Jantung",
                "gender": "Male",
                "age": 74.0,
                "hypertension": 1,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Self-employed",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.4,
                "bmi": 33.6,
                "smoking_status": "smokes",
            },
            "Kasus Uji Nyata #94 (Bayu M2)": {
                "nama": "Test #94 (ID 54385 — Aktual Stroke)",
                "gender": "Male",
                "age": 45.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Rural",
                "avg_glucose_level": 64.14,
                "bmi": 29.4,
                "smoking_status": "never smoked",
            },
            "Kasus Uji Nyata #133 (Arjuna M2)": {
                "nama": "Test #133 (Aktual Stroke, BMI Median)",
                "gender": "Female",
                "age": 38.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "Private",
                "Residence_type": "Rural",
                "avg_glucose_level": 101.45,
                "bmi": 28.1,
                "smoking_status": "formerly smoked",
            },
        }

        p_col1, p_col2 = st.columns([2.2, 1.3])
        with p_col1:
            selected_preset = st.selectbox(
                "Pilih Profil Cepat (Preset Klinis) atau Isi Manual:",
                options=list(PRESETS.keys()),
                index=0,
            )
        with p_col2:
            sim_model = st.selectbox(
                "Model Inferensi Utama:",
                options=active_models,
                index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
            )

        pv = PRESETS[selected_preset]

        with st.form("single_patient_prediction_form"):
            st.markdown(
                f'<p class="ss-card-title" style="margin-bottom:2px;">Profil Klinis Pasien</p>'
                f'<p class="ss-card-desc" style="margin-bottom:14px;">Setiap parameter diproses langsung oleh pipeline <b>{sim_model}</b> (imputasi, scaling, encoding, & prediksi probabilitas nyata).</p>',
                unsafe_allow_html=True,
            )
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                patient_name = st.text_input("Nama / Kode Pasien", value=pv["nama"])
                gender = st.selectbox(
                    "Jenis Kelamin",
                    ["Female", "Male", "Other"],
                    index=["Female", "Male", "Other"].index(pv["gender"]),
                )
                age = st.slider("Usia (Tahun)", 1.0, 90.0, float(pv["age"]), 1.0)
                ever_married = st.selectbox(
                    "Pernah Menikah",
                    ["Yes", "No"],
                    index=["Yes", "No"].index(pv["ever_married"]),
                )
            with fc2:
                hypertension = st.selectbox(
                    "Riwayat Hipertensi",
                    [0, 1],
                    index=int(pv["hypertension"]),
                    format_func=lambda x: "Ya — Hipertensi (1)" if x == 1 else "Tidak (0)",
                )
                heart_disease = st.selectbox(
                    "Riwayat Penyakit Jantung",
                    [0, 1],
                    index=int(pv["heart_disease"]),
                    format_func=lambda x: "Ya — Penyakit Jantung (1)" if x == 1 else "Tidak (0)",
                )
                avg_glucose_level = st.number_input(
                    "Rata-rata Kadar Glukosa (mg/dL)",
                    min_value=45.0,
                    max_value=320.0,
                    value=float(pv["avg_glucose_level"]),
                    step=0.5,
                )
                bmi = st.number_input(
                    "Body Mass Index (BMI)",
                    min_value=10.0,
                    max_value=65.0,
                    value=float(pv["bmi"]),
                    step=0.1,
                )
            with fc3:
                work_opts = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
                work_type = st.selectbox("Jenis Pekerjaan", work_opts, index=work_opts.index(pv["work_type"]))
                res_opts = ["Urban", "Rural"]
                residence_type = st.selectbox(
                    "Wilayah Tempat Tinggal", res_opts, index=res_opts.index(pv["Residence_type"])
                )
                smoke_opts = ["never smoked", "formerly smoked", "smokes", "Unknown"]
                smoking_status = st.selectbox(
                    "Status Merokok", smoke_opts, index=smoke_opts.index(pv["smoking_status"])
                )
                sim_threshold = st.slider(
                    "Threshold Keputusan (Cutoff)",
                    min_value=0.10,
                    max_value=0.85,
                    value=float(default_threshold),
                    step=0.05,
                )

            b1, b2 = st.columns([2, 1])
            with b1:
                run_pred = st.form_submit_button(
                    "Jalankan Prediksi ML Real-Time",
                    icon=":material/analytics:",
                    width="stretch",
                )
            with b2:
                save_to_log = st.checkbox("Simpan ke Riwayat CSV Sesi", value=True)

        input_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "age": age,
                    "hypertension": hypertension,
                    "heart_disease": heart_disease,
                    "ever_married": ever_married,
                    "work_type": work_type,
                    "Residence_type": residence_type,
                    "avg_glucose_level": avg_glucose_level,
                    "bmi": bmi,
                    "smoking_status": smoking_status,
                }
            ]
        )

        primary_pipe = fitted_models[sim_model]
        prob = float(primary_pipe.predict_proba(input_df)[0, 1])
        pred_label = int(prob >= sim_threshold)
        tier_code, tier_label, tier_tone, recommendation = classify_urgency(prob, sim_threshold)

        consensus_rows = []
        for m_name in active_models:
            m_prob = float(fitted_models[m_name].predict_proba(input_df)[0, 1])
            consensus_rows.append(
                {
                    "Model": m_name,
                    "Probabilitas (%)": round(m_prob * 100, 2),
                    "Keputusan": "Stroke (1)" if m_prob >= sim_threshold else "Aman (0)",
                    "Prob_Raw": m_prob,
                }
            )
        consensus_df = pd.DataFrame(consensus_rows).sort_values("Probabilitas (%)", ascending=False)
        positive_votes = int((consensus_df["Prob_Raw"] >= sim_threshold).sum())
        ensemble_avg = float(consensus_df["Prob_Raw"].mean())

        ref_dist = bundle["all_dataset_probs"].get(sim_model, prob_store[sim_model])
        percentile_rank = float((ref_dist <= prob).mean() * 100)
        odds_ratio = prob / max(1e-6, 1.0 - prob)

        if run_pred and save_to_log:
            st.session_state["prediction_history"].insert(
                0,
                {
                    "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Nama_Pasien": patient_name.strip() or "Tanpa Nama",
                    "Model_Utama": sim_model,
                    "Threshold": sim_threshold,
                    "Usia": age,
                    "Gender": gender,
                    "Hipertensi": hypertension,
                    "Jantung": heart_disease,
                    "Glukosa_mg_dL": avg_glucose_level,
                    "BMI": bmi,
                    "Merokok": smoking_status,
                    "Probabilitas_Stroke_%": round(prob * 100, 2),
                    "Rata2_Ensemble_%": round(ensemble_avg * 100, 2),
                    "Konsensus_Model": f"{positive_votes}/{len(active_models)}",
                    "Status_Urgensi": tier_code,
                    "Prediksi_Kelas": pred_label,
                    "Rekomendasi": recommendation,
                },
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        rk1, rk2, rk3, rk4 = st.columns(4)
        with rk1:
            render_kpi_card(
                f"Probabilitas ({sim_model})",
                f"{prob * 100:.2f}%",
                f"Odds {odds_ratio:.2f}x | Cutoff {sim_threshold * 100:.0f}%",
                "bar_chart",
                tier_tone,
                tier_tone,
            )
        with rk2:
            status_icon = "alert" if tier_code in ("KRITIS", "WASPADA") else "check_circle"
            render_kpi_card(
                "Status Skrining",
                tier_code,
                "Positif Risiko (1)" if pred_label == 1 else "Di Bawah Ambang (0)",
                status_icon,
                tier_tone,
                tier_tone,
            )
        with rk3:
            render_kpi_card(
                "Konsensus Multi-Model",
                f"{positive_votes} / {len(active_models)} Model",
                f"Rata-rata ensemble {ensemble_avg * 100:.2f}%",
                "cpu",
                "ai",
                "ai",
            )
        with rk4:
            render_kpi_card(
                "Persentil Populasi",
                f"Top {max(0.1, 100 - percentile_rank):.1f}%",
                f"Lebih tinggi dari {percentile_rank:.1f}% populasi",
                "trending_up",
                "info",
                "muted",
            )

        banner_cls = "ss-banner-danger" if tier_tone == "danger" else ("ss-banner-warning" if tier_tone == "warning" else "ss-banner-brand")
        st.markdown(
            f"""
            <div class="ss-banner {banner_cls}">
                <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:4px;">
                    {render_pill_html(tier_label, tier_tone)}
                    <b>Pasien: {html.escape(patient_name)}</b>
                </div>
                <b>Rekomendasi Klinis Skrining:</b> {html.escape(recommendation)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        g_col, xai_col = st.columns([1, 1.35])
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=round(prob * 100, 2),
                    number={"suffix": "%", "font": {"size": 36, "color": INK}},
                    delta={
                        "reference": sim_threshold * 100,
                        "suffix": "% vs cutoff",
                        "increasing": {"color": DANGER_TEXT},
                        "decreasing": {"color": BRAND},
                    },
                    title={"text": f"Skor Risiko — {sim_model}", "font": {"size": 14, "color": MUTED}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": SUBTLE},
                        "bar": {"color": DANGER if tier_code == "KRITIS" else (WARNING if tier_code == "WASPADA" else BRAND)},
                        "bgcolor": "#F1F5F9",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, sim_threshold * 65], "color": BRAND_LIGHT},
                            {"range": [sim_threshold * 65, sim_threshold * 100], "color": WARNING_BG},
                            {"range": [sim_threshold * 100, 100], "color": DANGER_BG},
                        ],
                        "threshold": {
                            "line": {"color": INK, "width": 3},
                            "thickness": 0.8,
                            "value": sim_threshold * 100,
                        },
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, height=340), width="stretch")

        with xai_col:
            contrib_df, method_label = compute_local_feature_contributions(sim_model, input_df, bundle)
            fig_xai = go.Figure(
                data=[
                    go.Bar(
                        y=contrib_df["Fitur"],
                        x=contrib_df["Kontribusi"],
                        orientation="h",
                        marker_color=[DANGER if v >= 0 else BRAND for v in contrib_df["Kontribusi"]],
                        text=[f"{v:+.3f} ({nv})" for v, nv in zip(contrib_df["Kontribusi"], contrib_df["Nilai Pasien"])],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Kontribusi: %{x:+.4f}<extra></extra>",
                    )
                ]
            )
            max_abs = max(0.3, float(contrib_df["Kontribusi"].abs().max()) * 1.45)
            fig_xai.update_layout(
                title=f"Faktor Pendorong Prediksi Pasien ({method_label.split(' (')[0]})",
                xaxis_title="Menurunkan Risiko  |  Meningkatkan Risiko",
                yaxis_title="",
                showlegend=False,
            )
            fig_xai.update_xaxes(range=[-max_abs, max_abs], zeroline=True, zerolinewidth=1.5, zerolinecolor=INK)
            st.plotly_chart(style_plotly(fig_xai, height=340), width="stretch")

        m_col, wi_col = st.columns([1.2, 1])
        with m_col:
            fig_cons = go.Figure(
                data=[
                    go.Bar(
                        y=consensus_df["Model"],
                        x=consensus_df["Probabilitas (%)"],
                        orientation="h",
                        marker_color=[DANGER if p >= sim_threshold * 100 else BRAND for p in consensus_df["Probabilitas (%)"]],
                        text=[f"{p:.1f}%" for p in consensus_df["Probabilitas (%)"]],
                        textposition="outside",
                    )
                ]
            )
            fig_cons.add_vline(
                x=sim_threshold * 100,
                line_dash="dash",
                line_color=INK,
                annotation_text=f"Cutoff {sim_threshold * 100:.0f}%",
                annotation_position="top right",
            )
            fig_cons.update_layout(
                title=f"Konsensus Prediksi di Seluruh {len(active_models)} Model Terlatih",
                xaxis_title="Probabilitas Risiko Stroke (%)",
                yaxis=dict(autorange="reversed"),
                showlegend=False,
            )
            fig_cons.update_xaxes(range=[0, 112])
            st.plotly_chart(style_plotly(fig_cons, height=370), width="stretch")

        with wi_col:
            st.markdown(
                '<div class="ss-card"><p class="ss-card-title">Simulasi Intervensi (What-If Counterfactual)</p>'
                '<p class="ss-card-desc">Dampak nyata perubahan faktor klinis yang dapat dimodifikasi terhadap skor probabilitas model</p></div>',
                unsafe_allow_html=True,
            )
            cf_df = run_counterfactual_scenarios(sim_model, input_df, prob, bundle)
            st.dataframe(
                cf_df.style.format(
                    {
                        "Probabilitas Awal": "{:.2f}%",
                        "Probabilitas Baru": "{:.2f}%",
                        "Perubahan Risiko (Δ)": "{:+.2f}%",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            single_export = pd.DataFrame(
                [
                    {
                        "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Nama_Pasien": patient_name,
                        "Model_Utama": sim_model,
                        "Threshold": sim_threshold,
                        **input_df.iloc[0].to_dict(),
                        "Probabilitas_Stroke_%": round(prob * 100, 2),
                        "Rata2_Ensemble_%": round(ensemble_avg * 100, 2),
                        "Konsensus_Model": f"{positive_votes}/{len(active_models)}",
                        "Persentil_Populasi_%": round(percentile_rank, 1),
                        "Status_Urgensi": tier_code,
                        "Rekomendasi": recommendation,
                    }
                ]
            )
            st.download_button(
                "Download Hasil Prediksi Pasien (.csv)",
                data=to_csv_bytes(single_export),
                file_name=f"prediksi_stroke_{patient_name.lower().replace(' ', '_')[:24]}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        if st.session_state["prediction_history"]:
            st.divider()
            hist_df = pd.DataFrame(st.session_state["prediction_history"])
            h_left, h_right1, h_right2 = st.columns([2.3, 1.1, 0.8])
            with h_left:
                st.markdown(
                    f'<p class="ss-card-title">Riwayat Prediksi Sesi Ini ({len(hist_df)} Pasien)</p>'
                    f'<p class="ss-card-desc">Tercatat otomatis setiap kali tombol prediksi ditekan</p>',
                    unsafe_allow_html=True,
                )
            with h_right1:
                st.download_button(
                    "Download Riwayat (.csv)",
                    data=to_csv_bytes(hist_df),
                    file_name=f"riwayat_prediksi_stroke_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with h_right2:
                if st.button("Hapus Riwayat", icon=":material/delete:", width="stretch"):
                    st.session_state["prediction_history"] = []
                    st.rerun()

            st.dataframe(hist_df, width="stretch", hide_index=True)

    # ---------- TAB 2: BATCH CSV UPLOAD PREDICTION ----------
    with tab_batch:
        st.markdown(
            '<div class="ss-card"><p class="ss-card-title">Skrining Massal Berbasis CSV (Batch Inference)</p>'
            '<p class="ss-card-desc">Unggah file CSV berisi puluhan atau ribuan pasien. Model ML akan menghitung probabilitas risiko, konsensus multi-model, dan prioritas rujukan secara otomatis lalu siap diunduh kembali sebagai CSV.</p></div>',
            unsafe_allow_html=True,
        )

        template_df = pd.DataFrame(
            [
                {
                    "patient_id": "P-001",
                    "nama_pasien": "Budi Santoso",
                    "gender": "Male",
                    "age": 68,
                    "hypertension": 1,
                    "heart_disease": 1,
                    "ever_married": "Yes",
                    "work_type": "Private",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 218.5,
                    "bmi": 32.1,
                    "smoking_status": "formerly smoked",
                },
                {
                    "patient_id": "P-002",
                    "nama_pasien": "Siti Aminah",
                    "gender": "Female",
                    "age": 34,
                    "hypertension": 0,
                    "heart_disease": 0,
                    "ever_married": "Yes",
                    "work_type": "Govt_job",
                    "Residence_type": "Rural",
                    "avg_glucose_level": 91.2,
                    "bmi": 23.4,
                    "smoking_status": "never smoked",
                },
                {
                    "patient_id": "P-003",
                    "nama_pasien": "Andi Wijaya",
                    "gender": "Male",
                    "age": 59,
                    "hypertension": 1,
                    "heart_disease": 0,
                    "ever_married": "Yes",
                    "work_type": "Self-employed",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 164.0,
                    "bmi": np.nan,
                    "smoking_status": "smokes",
                },
                {
                    "patient_id": "P-004",
                    "nama_pasien": "Dewi Lestari",
                    "gender": "Female",
                    "age": 77,
                    "hypertension": 0,
                    "heart_disease": 1,
                    "ever_married": "Yes",
                    "work_type": "Private",
                    "Residence_type": "Urban",
                    "avg_glucose_level": 192.3,
                    "bmi": 28.9,
                    "smoking_status": "Unknown",
                },
                {
                    "patient_id": "P-005",
                    "nama_pasien": "Rizky Pratama",
                    "gender": "Male",
                    "age": 44,
                    "hypertension": 0,
                    "heart_disease": 0,
                    "ever_married": "No",
                    "work_type": "Private",
                    "Residence_type": "Rural",
                    "avg_glucose_level": 108.4,
                    "bmi": 26.5,
                    "smoking_status": "never smoked",
                },
            ]
        )

        bc1, bc2, bc3 = st.columns([1.2, 1.1, 1.1])
        with bc1:
            batch_model = st.selectbox(
                "Model Skrining Batch:",
                options=active_models,
                index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
                key="batch_model_sel",
            )
        with bc2:
            batch_thr = st.slider(
                "Threshold Batch:",
                0.10,
                0.85,
                float(default_threshold),
                0.05,
                key="batch_thr_sel",
            )
        with bc3:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            st.download_button(
                "Download Template CSV",
                data=to_csv_bytes(template_df),
                file_name="template_skrining_pasien_stroke.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        up_col, demo_col = st.columns([2.5, 1])
        with up_col:
            uploaded_file = st.file_uploader(
                "Unggah File CSV Pasien (mendukung header Bahasa Indonesia maupun Inggris):",
                type=["csv"],
            )
        with demo_col:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            use_sample_batch = st.checkbox("Gunakan 5 Contoh Template (Demo Cepat)", value=uploaded_file is None)

        raw_batch = None
        if uploaded_file is not None:
            try:
                raw_batch = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Gagal membaca CSV: {exc}")
        elif use_sample_batch:
            raw_batch = template_df.copy()

        if raw_batch is not None and len(raw_batch) > 0:
            norm_batch, missing_cols = normalize_batch_csv(raw_batch)
            if missing_cols:
                st.error(
                    f"Kolom wajib tidak ditemukan pada CSV: `{', '.join(missing_cols)}`. "
                    f"Silakan unduh **Template CSV** di atas sebagai acuan."
                )
            else:
                X_batch = norm_batch[ALL_FEATURES]
                b_pipe = fitted_models[batch_model]
                b_probs = b_pipe.predict_proba(X_batch)[:, 1]

                vote_matrix = np.column_stack(
                    [(fitted_models[m].predict_proba(X_batch)[:, 1] >= batch_thr).astype(int) for m in active_models]
                )
                vote_counts = vote_matrix.sum(axis=1)

                tiers, recs = [], []
                for p in b_probs:
                    t_code, _, _, t_rec = classify_urgency(float(p), batch_thr)
                    tiers.append(t_code)
                    recs.append(t_rec)

                result_batch = raw_batch.copy()
                result_batch["Probabilitas_Stroke_%"] = np.round(b_probs * 100, 2)
                result_batch["Prediksi_Stroke"] = (b_probs >= batch_thr).astype(int)
                result_batch["Status_Urgensi"] = tiers
                result_batch["Konsensus_Model"] = [f"{int(v)}/{len(active_models)}" for v in vote_counts]
                result_batch["Rekomendasi_Tindakan"] = recs
                result_batch = result_batch.sort_values("Probabilitas_Stroke_%", ascending=False).reset_index(drop=True)

                cnt_kritis = int((result_batch["Status_Urgensi"] == "KRITIS").sum())
                cnt_waspada = int((result_batch["Status_Urgensi"] == "WASPADA").sum())
                cnt_aman = int((result_batch["Status_Urgensi"] == "AMAN").sum())

                bk1, bk2, bk3, bk4 = st.columns(4)
                with bk1:
                    render_kpi_card("Total Pasien Batch", f"{len(result_batch):,}", f"Model: {batch_model}", "file_spreadsheet", "info", "muted")
                with bk2:
                    render_kpi_card("Perlu Rujukan (KRITIS)", f"{cnt_kritis:,}", f"Prob >= {batch_thr * 100:.0f}%", "alert", "danger", "danger")
                with bk3:
                    render_kpi_card("Waspada (Borderline)", f"{cnt_waspada:,}", "Perlu pemantauan berkala", "activity", "warning", "warning")
                with bk4:
                    render_kpi_card("Risiko Rendah (AMAN)", f"{cnt_aman:,}", "Di bawah ambang waspada", "check_circle", "brand", "brand")

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                bf1, bf2 = st.columns([2, 1])
                with bf1:
                    batch_filter = st.radio(
                        "Filter Daftar Prioritas Batch:",
                        ["Semua", "Perlu Tindakan (KRITIS & WASPADA)", "KRITIS Saja", "AMAN"],
                        horizontal=True,
                    )
                with bf2:
                    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
                    st.download_button(
                        "Download Hasil Batch (.csv)",
                        data=to_csv_bytes(result_batch),
                        file_name=f"hasil_prediksi_batch_{batch_model.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

                if batch_filter == "Perlu Tindakan (KRITIS & WASPADA)":
                    view_batch = result_batch[result_batch["Status_Urgensi"].isin(["KRITIS", "WASPADA"])]
                elif batch_filter == "KRITIS Saja":
                    view_batch = result_batch[result_batch["Status_Urgensi"] == "KRITIS"]
                elif batch_filter == "AMAN":
                    view_batch = result_batch[result_batch["Status_Urgensi"] == "AMAN"]
                else:
                    view_batch = result_batch

                st.dataframe(
                    view_batch,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Probabilitas_Stroke_%": st.column_config.ProgressColumn(
                            "Probabilitas Risiko (%)",
                            format="%.2f%%",
                            min_value=0.0,
                            max_value=100.0,
                        )
                    },
                )

                if len(result_batch) >= 3:
                    fig_bhist = px.histogram(
                        result_batch,
                        x="Probabilitas_Stroke_%",
                        color="Status_Urgensi",
                        nbins=20,
                        color_discrete_map={"KRITIS": DANGER, "WASPADA": WARNING, "AMAN": BRAND},
                        title="Distribusi Probabilitas Risiko Hasil Skrining Batch",
                    )
                    fig_bhist.add_vline(x=batch_thr * 100, line_dash="dash", line_color=INK)
                    st.plotly_chart(style_plotly(fig_bhist, height=310, legend_top=True), width="stretch")

    # ---------- TAB 3: COHORT PRIORITY LIST (1,022 TEST PATIENTS) ----------
    with tab_cohort:
        co1, co2, co3 = st.columns([1.3, 1.3, 1.2])
        with co1:
            cohort_model = st.selectbox(
                "Model Evaluasi Cohort:",
                options=active_models,
                index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
                key="cohort_model_sel",
            )
        with co2:
            cohort_tab = st.radio(
                "Status Prioritas:",
                ["Semua", "Perlu Tindakan", "Aman"],
                horizontal=True,
                key="cohort_tab_sel",
            )
        with co3:
            search_pid = st.text_input("Cari Patient ID / Indeks:", placeholder="misal 54385 atau 133")

        c_probs = prob_store[cohort_model]
        cohort_df = X_test.copy()
        cohort_df.insert(0, "Indeks_Uji", X_test.index)
        cohort_df.insert(1, "Patient_ID", df.loc[X_test.index, "id"].values)
        cohort_df["Probabilitas_%"] = np.round(c_probs * 100, 2)
        cohort_df["Status_Urgensi"] = [classify_urgency(float(p), default_threshold)[0] for p in c_probs]
        cohort_df["Prediksi"] = (c_probs >= default_threshold).astype(int)
        cohort_df["Aktual_Stroke"] = y_test.values
        cohort_df = cohort_df.sort_values("Probabilitas_%", ascending=False).reset_index(drop=True)

        c_act = int(cohort_df["Status_Urgensi"].isin(["KRITIS", "WASPADA"]).sum())
        c_crit = int((cohort_df["Status_Urgensi"] == "KRITIS").sum())
        c_safe = int((cohort_df["Status_Urgensi"] == "AMAN").sum())

        ck1, ck2, ck3 = st.columns(3)
        with ck1:
            render_kpi_card("Perlu Tindakan (KRITIS + WASPADA)", f"{c_act:,}", f"{c_crit:,} berstatus KRITIS (>= {default_threshold * 100:.0f}%)", "alert", "danger", "danger")
        with ck2:
            render_kpi_card("Total Cohort Dipantau", f"{len(cohort_df):,}", f"20% data uji ({int(y_test.sum())} aktual stroke)", "trending_up", "info", "muted")
        with ck3:
            render_kpi_card("Status Aman", f"{c_safe:,}", "Di bawah batas waspada", "check_circle", "brand", "brand")

        view_cohort = cohort_df.copy()
        if cohort_tab == "Perlu Tindakan":
            view_cohort = view_cohort[view_cohort["Status_Urgensi"].isin(["KRITIS", "WASPADA"])]
        elif cohort_tab == "Aman":
            view_cohort = view_cohort[view_cohort["Status_Urgensi"] == "AMAN"]

        if search_pid.strip():
            q = search_pid.strip()
            view_cohort = view_cohort[
                view_cohort["Patient_ID"].astype(str).str.contains(q)
                | view_cohort["Indeks_Uji"].astype(str).str.contains(q)
            ]

        dl_c1, dl_c2 = st.columns([2.2, 1])
        with dl_c1:
            st.caption(f"Menampilkan **{len(view_cohort):,}** pasien terurut dari probabilitas tertinggi.")
        with dl_c2:
            st.download_button(
                "Download Prioritas Cohort (.csv)",
                data=to_csv_bytes(view_cohort),
                file_name=f"prioritas_skrining_cohort_{cohort_model.lower().replace(' ', '_')}.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        st.dataframe(
            view_cohort,
            width="stretch",
            hide_index=True,
            height=420,
            column_config={
                "Probabilitas_%": st.column_config.ProgressColumn(
                    "Skor Risiko (%)",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=100.0,
                )
            },
        )


# ==================================================
# HALAMAN 3: KOMPARASI MODEL & KURVA ROC
# ==================================================
elif menu == "Komparasi Model & ROC":
    render_page_header(
        eyebrow="Benchmark Eksperimen ML",
        title="Perbandingan Performa Model & Kurva ROC",
        subtitle=f"Evaluasi objektif pada 1.022 data uji terstratifikasi (50 kasus stroke aktual) di {len(active_models)} skenario model.",
        badge_text="Baseline vs Class Weight vs SMOTE vs SMOTENC",
    )

    best_f1_row = active_metrics.loc[active_metrics["F1-Score"].idxmax()]
    best_auc_row = active_metrics.loc[active_metrics["ROC-AUC"].idxmax()]
    best_rec_row = active_metrics.loc[active_metrics["Recall"].idxmax()]
    min_fn_row = active_metrics.loc[active_metrics["FN"].idxmin()]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Recall Tertinggi", f"{best_rec_row['Recall']:.1%}", f"{best_rec_row['Model']} (TP={int(best_rec_row['TP'])}/50)", "target", "brand", "brand")
    with m2:
        render_kpi_card("F1-Score Tertinggi", f"{best_f1_row['F1-Score']:.4f}", best_f1_row["Model"], "award", "ai", "ai")
    with m3:
        render_kpi_card("ROC-AUC Tertinggi", f"{best_auc_row['ROC-AUC']:.4f}", best_auc_row["Model"], "trending_up", "info", "info")
    with m4:
        render_kpi_card("False Negative Terendah", f"{int(min_fn_row['FN'])} Kasus", f"{min_fn_row['Model']} (turun dari 49)", "shield_check", "brand", "brand")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    th1, th2 = st.columns([2.5, 1])
    with th1:
        st.markdown('<p class="ss-card-title">Leaderboard Metrik Evaluasi Lengkap</p><p class="ss-card-desc">Nilai terbaik pada Recall, F1-Score, dan ROC-AUC disorot hijau</p>', unsafe_allow_html=True)
    with th2:
        st.download_button(
            "Download Evaluasi Model (.csv)",
            data=to_csv_bytes(active_metrics),
            file_name=f"evaluasi_model_stroke_{len(active_models)}model.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.dataframe(
        active_metrics.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ).highlight_max(subset=["Recall", "F1-Score", "ROC-AUC"], color="#D9F5E5"),
        width="stretch",
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        melted = active_metrics.melt(
            id_vars=["Model"],
            value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_comp = px.bar(
            melted,
            x="Model",
            y="Skor",
            color="Metrik",
            barmode="group",
            color_discrete_map={
                "Precision": INFO,
                "Recall": BRAND,
                "F1-Score": AI_ACCENT,
                "ROC-AUC": WARNING,
            },
            title="Perbandingan Metrik Evaluasi Antar-Model",
        )
        fig_comp.update_layout(xaxis_tickangle=-35, xaxis_title="", yaxis_title="Skor (0-1)")
        fig_comp.update_yaxes(range=[0, 1.08])
        st.plotly_chart(style_plotly(fig_comp, height=420, legend_top=True), width="stretch")

    with col2:
        fig_roc = go.Figure()
        palette = [BRAND, INFO, AI_ACCENT, DANGER, WARNING, "#0EA5E9", "#10B981", "#F97316", "#64748B", "#EC4899"]
        for idx, m in enumerate(active_models):
            fpr, tpr = roc_store[m]
            auc_val = float(active_metrics.loc[active_metrics["Model"] == m, "ROC-AUC"].iloc[0])
            is_hero = m in ("LR - SMOTENC", "LR - SMOTE")
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{m} (AUC={auc_val:.4f})",
                    line=dict(color=palette[idx % len(palette)], width=3 if is_hero else 1.7),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier (0.50)",
                line=dict(color=SUBTLE, dash="dash", width=1.5),
            )
        )
        fig_roc.update_layout(
            title="Kurva ROC Interaktif pada Data Uji",
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (Recall)",
        )
        st.plotly_chart(style_plotly(fig_roc, height=420), width="stretch")


# ==================================================
# HALAMAN 4: CONFUSION MATRIX & THRESHOLD LIVE
# ==================================================
elif menu == "Confusion Matrix & Threshold":
    render_page_header(
        eyebrow="Kalibrasi Ambang Keputusan",
        title="Confusion Matrix & Simulasi Threshold Live",
        subtitle="Geser threshold probabilitas secara real-time untuk menyeimbangkan sensitivitas skrining (Recall) dan beban alarm palsu (FP).",
        badge_text="Interactive Threshold Sweep · 0.05 - 0.90",
    )

    c_sel, c_thr = st.columns([1.4, 1.8])
    with c_sel:
        selected_model = st.selectbox(
            "Pilih Model:",
            options=active_models,
            index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
        )
    with c_thr:
        threshold_val = st.slider(
            "Ambang Batas Probabilitas (Threshold):",
            min_value=0.05,
            max_value=0.90,
            value=float(default_threshold),
            step=0.05,
        )

    y_prob = prob_store[selected_model]
    y_pred_thr = (y_prob >= threshold_val).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thr).ravel()
    rec = recall_score(y_test, y_pred_thr, zero_division=0)
    prec = precision_score(y_test, y_pred_thr, zero_division=0)
    f1 = f1_score(y_test, y_pred_thr, zero_division=0)
    acc = accuracy_score(y_test, y_pred_thr)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("True Positive (TP)", f"{int(tp)}", f"Recall {rec:.1%} (dari 50 stroke)", "check_circle", "brand", "brand")
    with k2:
        render_kpi_card("False Negative (FN)", f"{int(fn)}", "Kasus stroke terlewat", "alert", "danger", "danger")
    with k3:
        render_kpi_card("False Positive (FP)", f"{int(fp)}", f"Precision {prec:.1%}", "sliders", "warning", "warning")
    with k4:
        render_kpi_card("F1-Score & Accuracy", f"{f1:.4f}", f"Accuracy {acc:.2%} | TN={int(tn)}", "target", "info", "muted")

    thr_grid = np.round(np.arange(0.05, 0.91, 0.05), 2)
    thr_rows = []
    for t in thr_grid:
        p_t = (y_prob >= t).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, p_t).ravel()
        thr_rows.append(
            {
                "Model": selected_model,
                "Threshold": t,
                "TP": int(tp_t),
                "FN": int(fn_t),
                "FP": int(fp_t),
                "TN": int(tn_t),
                "Recall": round(recall_score(y_test, p_t, zero_division=0), 4),
                "Precision": round(precision_score(y_test, p_t, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, p_t, zero_division=0), 4),
                "Biaya_10_1": int(fn_t * 10 + fp_t),
                "Biaya_20_1": int(fn_t * 20 + fp_t),
            }
        )
    thr_df = pd.DataFrame(thr_rows)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1.3])
    with col1:
        z_mat = [[int(tn), int(fp)], [int(fn), int(tp)]]
        text_mat = [
            [f"TN<br><b>{int(tn)}</b>", f"FP (Alarm Palsu)<br><b>{int(fp)}</b>"],
            [f"FN (Terlewat)<br><b>{int(fn)}</b>", f"TP (Terdeteksi)<br><b>{int(tp)}</b>"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=["Pred: Tidak Stroke (0)", "Pred: Stroke (1)"],
                y=["Aktual: Tidak Stroke (0)", "Aktual: Stroke (1)"],
                text=text_mat,
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale=[[0, BRAND_LIGHT], [0.5, "#6CC39B"], [1, BRAND_DARK]],
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix — {selected_model} (Cutoff {threshold_val:.2f})",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(style_plotly(fig_cm, height=390), width="stretch")

    with col2:
        fig_thr = go.Figure()
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["Recall"], mode="lines+markers", name="Recall", line=dict(color=BRAND, width=2.6)))
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["Precision"], mode="lines+markers", name="Precision", line=dict(color=INFO, width=2.4)))
        fig_thr.add_trace(go.Scatter(x=thr_df["Threshold"], y=thr_df["F1-Score"], mode="lines+markers", name="F1-Score", line=dict(color=AI_ACCENT, width=2.4)))
        fig_thr.add_vline(
            x=threshold_val,
            line_dash="dash",
            line_color=DANGER,
            annotation_text=f"Aktif ({threshold_val:.2f})",
            annotation_position="top right",
        )
        fig_thr.update_layout(
            title=f"Kurva Trade-off Threshold — {selected_model}",
            xaxis_title="Threshold Probabilitas",
            yaxis_title="Skor Metrik",
        )
        fig_thr.update_yaxes(range=[0, 1.06])
        st.plotly_chart(style_plotly(fig_thr, height=390, legend_top=True), width="stretch")

    st.markdown(
        f"""
        <div class="ss-banner ss-banner-warning">
            Pada cutoff <b>{threshold_val:.2f}</b>, model <b>{selected_model}</b> menangkap <b>{int(tp)} dari 50</b>
            kasus stroke aktual (Recall <b>{rec:.1%}</b>), melewatkan <b>{int(fn)}</b> pasien (FN), dan memicu
            <b>{int(fp)}</b> pemeriksaan lanjutan tambahan (FP).
        </div>
        """,
        unsafe_allow_html=True,
    )

    dt1, dt2 = st.columns([2.4, 1])
    with dt1:
        st.markdown('<p class="ss-card-title">Tabel Sweep Threshold (0.05 - 0.90)</p>', unsafe_allow_html=True)
    with dt2:
        st.download_button(
            "Download Sweep Threshold (.csv)",
            data=to_csv_bytes(thr_df),
            file_name=f"threshold_sweep_{selected_model.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    st.dataframe(thr_df, width="stretch", hide_index=True)


# ==================================================
# HALAMAN 5: SIMULASI BIAYA RISIKO (FN VS FP)
# ==================================================
elif menu == "Simulasi Biaya Risiko":
    render_page_header(
        eyebrow="Cost-Sensitive Decision Support",
        title="Simulasi Analisis Biaya Risiko (FN vs FP)",
        subtitle="Dalam skrining medis, biaya melewatkan pasien stroke (False Negative) jauh lebih besar daripada biaya pemeriksaan lanjutan (False Positive).",
        badge_text="Asymmetric Cost Optimizer",
    )

    c1, c2 = st.columns([1.1, 2])
    with c1:
        preset = st.radio(
            "Preset Rasio Biaya FN : FP",
            [1, 5, 10, 20],
            index=2,
            horizontal=True,
            format_func=lambda x: f"{x} : 1",
        )
    with c2:
        rasio_fn = st.slider(
            "Atau atur rasio biaya FN relatif terhadap 1 unit biaya FP:",
            min_value=1,
            max_value=40,
            value=preset,
        )

    cost_df = active_cm.copy()
    cost_df["Rasio_FN_FP"] = f"{rasio_fn}:1"
    cost_df["Biaya_FN"] = cost_df["FN"] * rasio_fn
    cost_df["Biaya_FP"] = cost_df["FP"] * 1
    cost_df["Total_Biaya_Relatif"] = cost_df["Biaya_FN"] + cost_df["Biaya_FP"]
    cost_df_sorted = cost_df.sort_values("Total_Biaya_Relatif").reset_index(drop=True)
    best_row = cost_df_sorted.iloc[0]
    worst_row = cost_df_sorted.iloc[-1]

    smotenc_probs = prob_store["LR - SMOTENC"]
    best_opt_thr, best_opt_cost, best_opt_fn, best_opt_fp = 0.50, 10**9, 0, 0
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        p_t = (smotenc_probs >= t).astype(int)
        _, fp_t, fn_t, _ = confusion_matrix(y_test, p_t).ravel()
        tot_t = int(fn_t * rasio_fn + fp_t)
        if tot_t < best_opt_cost:
            best_opt_thr, best_opt_cost, best_opt_fn, best_opt_fp = float(t), tot_t, int(fn_t), int(fp_t)

    ck1, ck2, ck3, ck4 = st.columns(4)
    with ck1:
        render_kpi_card("Model Paling Efisien (0.50)", best_row["Model"], f"Total biaya {int(best_row['Total_Biaya_Relatif'])} unit", "award", "brand", "brand")
    with ck2:
        render_kpi_card("Penghematan vs Terburuk", f"-{int(worst_row['Total_Biaya_Relatif'] - best_row['Total_Biaya_Relatif'])} unit", f"vs {worst_row['Model']} ({int(worst_row['Total_Biaya_Relatif'])})", "wallet", "info", "info")
    with ck3:
        render_kpi_card("Cutoff Optimal LR-SMOTENC", f"{best_opt_thr:.2f}", f"Total biaya turun ke {best_opt_cost} unit", "zap", "ai", "ai")
    with ck4:
        render_kpi_card("FN / FP di Cutoff Optimal", f"FN={best_opt_fn} | FP={best_opt_fp}", f"Rasio FN:FP = {rasio_fn}:1", "target", "warning", "muted")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    col1, col2 = st.columns([1.15, 1.35])
    with col1:
        ch1, ch2 = st.columns([1.5, 1])
        with ch1:
            st.markdown('<p class="ss-card-title">Tabel Peringkat Biaya Risiko</p>', unsafe_allow_html=True)
        with ch2:
            st.download_button(
                "Download Biaya (.csv)",
                data=to_csv_bytes(cost_df_sorted),
                file_name=f"analisis_biaya_risiko_fn{rasio_fn}x.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        st.dataframe(
            cost_df_sorted[["Model", "FN", "FP", "Biaya_FN", "Biaya_FP", "Total_Biaya_Relatif"]],
            width="stretch",
            hide_index=True,
        )

    with col2:
        fig_cost = go.Figure(
            data=[
                go.Bar(
                    name="Biaya FN (Kasus Terlewat)",
                    y=cost_df_sorted["Model"],
                    x=cost_df_sorted["Biaya_FN"],
                    orientation="h",
                    marker_color=DANGER,
                ),
                go.Bar(
                    name="Biaya FP (Alarm Palsu)",
                    y=cost_df_sorted["Model"],
                    x=cost_df_sorted["Biaya_FP"],
                    orientation="h",
                    marker_color=INFO,
                ),
            ]
        )
        fig_cost.update_layout(
            barmode="stack",
            title=f"Komposisi Total Biaya Risiko (Rasio FN:FP = {rasio_fn}:1)",
            xaxis_title="Total Unit Biaya Relatif (Lebih Kecil Lebih Baik)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(style_plotly(fig_cost, height=420, legend_top=True), width="stretch")


# ==================================================
# HALAMAN 6: ERROR ANALYSIS EXPLORER (M2)
# ==================================================
elif menu == "Error Analysis (M2)":
    render_page_header(
        eyebrow="Audit Kesalahan Model · Tugas M2",
        title="Error Analysis Explorer",
        subtitle="Bedah mendalam kasus False Negative & False Positive lengkap dengan fitur asli pasien, probabilitas multi-model, dan kontribusi faktor.",
        badge_text="Studi Kasus #133 (Arjuna) & #94 (Bayu)",
    )

    h1, h2 = st.columns(2)
    with h1:
        st.markdown(
            f"""
            <div class="ss-card" style="border-left:4px solid {INFO};">
                <div style="margin-bottom:6px;">{render_pill_html("Studi Kasus M2 · Arjuna (41525010139)", "info")}</div>
                <p class="ss-card-title">Indeks Uji #133 — False Negative (LR - SMOTE)</p>
                <p class="ss-card-desc" style="margin-top:6px;line-height:1.55;">
                    <b>Probabilitas:</b> <code>0,1364</code> (Aktual <code>1</code>, Prediksi <code>0</code>)<br>
                    <b>Profil:</b> Female, usia 38 thn, hipertensi <code>0</code>, jantung <code>0</code>, glukosa <code>101,45</code>, BMI kosong (imputasi median), <code>formerly smoked</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            f"""
            <div class="ss-card" style="border-left:4px solid {WARNING};">
                <div style="margin-bottom:6px;">{render_pill_html("Studi Kasus M2 · Bayu (41525010020)", "warning")}</div>
                <p class="ss-card-title">Indeks Uji #94 (ID 54385) — False Negative (SMOTENC)</p>
                <p class="ss-card-desc" style="margin-top:6px;line-height:1.55;">
                    <b>Probabilitas:</b> <code>0,1857</code> (LR-SMOTENC) &amp; <code>0,0550</code> (RF-SMOTENC)<br>
                    <b>Profil:</b> Male, usia 45 thn, hipertensi <code>0</code>, jantung <code>0</code>, glukosa <code>64,14</code>, BMI <code>29,4</code> (lengkap), <code>never smoked</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3 = st.columns([1.3, 1.5, 1])
    with c1:
        err_model = st.selectbox(
            "Pilih Model:",
            options=active_models,
            index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
        )
    with c2:
        err_type_filter = st.radio(
            "Filter Jenis Kesalahan:",
            ["False Negative (FN)", "False Positive (FP)", "Semua Kesalahan"],
            horizontal=True,
        )

    y_prob = prob_store[err_model]
    y_pred = (y_prob >= 0.5).astype(int)

    err_df = X_test.copy()
    err_df.insert(0, "index_data", X_test.index)
    err_df.insert(1, "patient_id", df.loc[X_test.index, "id"].values)
    err_df["aktual"] = y_test.values
    err_df["prediksi"] = y_pred
    err_df["prob_stroke"] = np.round(y_prob, 4)
    err_df["tipe_error"] = np.where(
        (err_df["aktual"] == 1) & (err_df["prediksi"] == 0),
        "False Negative (FN)",
        np.where(
            (err_df["aktual"] == 0) & (err_df["prediksi"] == 1),
            "False Positive (FP)",
            "Benar",
        ),
    )

    if err_type_filter == "Semua Kesalahan":
        view_df = err_df[err_df["tipe_error"] != "Benar"].sort_values("prob_stroke", ascending=False)
    else:
        view_df = err_df[err_df["tipe_error"] == err_type_filter].sort_values("prob_stroke", ascending=False)

    with c3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.download_button(
            "Download Kasus Error (.csv)",
            data=to_csv_bytes(view_df),
            file_name=f"error_analysis_{err_model.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.caption(f"Ditemukan **{len(view_df)}** kasus `{err_type_filter}` pada model **{err_model}** (threshold 0.50).")
    st.dataframe(view_df.reset_index(drop=True), width="stretch", height=300, hide_index=True)

    if len(view_df) > 0:
        st.divider()
        st.markdown('<p class="ss-card-title">Bedah Detail 1 Kasus Pasien & Kontribusi Fitur</p>', unsafe_allow_html=True)
        chosen_idx = st.selectbox(
            "Pilih Indeks Data Uji untuk Dibedah:",
            options=view_df["index_data"].tolist(),
        )
        row = view_df[view_df["index_data"] == chosen_idx].iloc[0]

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            render_kpi_card("Indeks / Patient ID", f"#{int(row['index_data'])}", f"Patient ID: {int(row['patient_id'])}", "id_card", "info", "muted")
        with d2:
            render_kpi_card("Aktual vs Prediksi", f"{int(row['aktual'])} vs {int(row['prediksi'])}", row["tipe_error"], "alert", "danger", "danger")
        with d3:
            render_kpi_card("Probabilitas Model", f"{row['prob_stroke'] * 100:.2f}%", f"Model: {err_model}", "bar_chart", "warning", "muted")
        with d4:
            render_kpi_card("Profil Usia & Glukosa", f"{row['age']:.0f} thn", f"Glukosa {row['avg_glucose_level']:.1f} | BMI {'NaN' if pd.isna(row['bmi']) else row['bmi']}", "activity", "ai", "muted")

        case_input = X_test.loc[[chosen_idx]]
        contrib_case, _ = compute_local_feature_contributions(err_model, case_input, bundle)
        fig_case = go.Figure(
            data=[
                go.Bar(
                    y=contrib_case["Fitur"],
                    x=contrib_case["Kontribusi"],
                    orientation="h",
                    marker_color=[DANGER if v >= 0 else BRAND for v in contrib_case["Kontribusi"]],
                    text=[f"{v:+.3f}" for v in contrib_case["Kontribusi"]],
                    textposition="outside",
                )
            ]
        )
        fig_case.update_layout(
            title=f"Kenapa Model {err_model} Memprediksi {row['prob_stroke'] * 100:.2f}% pada Indeks #{int(chosen_idx)}?",
            xaxis_title="Mendorong ke Tidak Stroke  |  Mendorong ke Stroke",
            showlegend=False,
        )
        st.plotly_chart(style_plotly(fig_case, height=340), width="stretch")


# ==================================================
# HALAMAN 7: LAPORAN, EKSPOR CSV & TIM KELOMPOK 5
# ==================================================
else:
    render_page_header(
        eyebrow="Dokumentasi & Pusat Unduh Data",
        title="Kesimpulan, Ekspor CSV & Tim Kelompok 5",
        subtitle="Ringkasan temuan ilmiah, pusat unduh seluruh artefak CSV (siap buka di Excel), dan pembagian peran resmi Kelompok 5.",
        badge_text="Universitas Mercu Buana · Teknik Informatika",
    )

    st.markdown(
        '<div class="ss-card"><p class="ss-card-title">Pusat Unduh Data & Laporan CSV (Excel-Ready UTF-8 BOM)</p>'
        '<p class="ss-card-desc">Unduh seluruh hasil eksperimen, cohort prediksi, dan dataset dengan 1 klik</p></div>',
        unsafe_allow_html=True,
    )
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.download_button(
            "Dataset Asli (5.110 Baris)",
            data=to_csv_bytes(df),
            file_name="healthcare_dataset_stroke_data.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with e2:
        st.download_button(
            "Evaluasi Lengkap 10 Model",
            data=to_csv_bytes(metrics_df),
            file_name="evaluasi_10_model_kelompok5.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with e3:
        full_cohort_export = X_test.copy()
        full_cohort_export.insert(0, "index_uji", X_test.index)
        full_cohort_export.insert(1, "patient_id", df.loc[X_test.index, "id"].values)
        full_cohort_export["aktual_stroke"] = y_test.values
        full_cohort_export["prob_LR_SMOTENC"] = np.round(prob_store["LR - SMOTENC"], 4)
        full_cohort_export["prob_LR_SMOTE"] = np.round(prob_store["LR - SMOTE"], 4)
        full_cohort_export["prob_RF_SMOTENC"] = np.round(prob_store["RF - SMOTENC"], 4)
        st.download_button(
            "Prediksi 1.022 Data Uji",
            data=to_csv_bytes(full_cohort_export),
            file_name="hasil_prediksi_1022_data_uji.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with e4:
        cost_10_20 = cm_df.copy()
        cost_10_20["Biaya_FN10_FP1"] = cost_10_20["FN"] * 10 + cost_10_20["FP"]
        cost_10_20["Biaya_FN20_FP1"] = cost_10_20["FN"] * 20 + cost_10_20["FP"]
        st.download_button(
            "Analisis Biaya FN:FP (10:1 & 20:1)",
            data=to_csv_bytes(cost_10_20),
            file_name="analisis_biaya_risiko_kelompok5.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            f"""
            <div class="ss-card">
                <p class="ss-card-title">Temuan Utama Penelitian</p>
                <ul style="font-size:13px;color:{INK};line-height:1.7;padding-left:18px;margin-top:10px;">
                    <li><b>Imbalance Ekstrem:</b> Dari 5.110 pasien, hanya <b>249 (4,87%)</b> mengalami stroke (rasio 19,5:1).</li>
                    <li><b>Accuracy Trap:</b> <code>LR - Baseline</code> meraih Accuracy 95,21% tetapi Recall hanya <b>2%</b> (49/50 stroke terlewat).</li>
                    <li><b>Dampak SMOTENC:</b> <code>LR - SMOTENC</code> menaikkan Recall menjadi <b>80%</b> (40/50 terdeteksi; FN turun 49 menjadi 10) dengan F1 tertinggi (<b>0,2410</b>).</li>
                    <li><b>Pembanding Decision Tree:</b> <code>DT - Baseline</code> (Recall 18%) &amp; <code>DT - Class Weight</code> (Recall 10%) memperlihatkan kecenderungan overfitting pohon tunggal dibanding model linier terregularisasi.</li>
                    <li><b>Efisiensi Biaya Risiko:</b> Pada rasio biaya <code>FN:FP = 10:1</code> dan <code>20:1</code>, <code>LR - SMOTENC</code> mencetak total biaya risiko terendah.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div class="ss-card">
                <p class="ss-card-title">Rekomendasi Skrining Klinis</p>
                <ul style="font-size:13px;color:{INK};line-height:1.7;padding-left:18px;margin-top:10px;">
                    <li>Gunakan <b><code>LR - SMOTENC</code></b> sebagai kandidat utama alat bantu skrining awal (Recall 80%, F1 tertinggi, FP paling rendah di kelasnya).</li>
                    <li>Terapkan stratifikasi 3 tingkat (<b>KRITIS</b>, <b>WASPADA</b>, <b>AMAN</b>) agar kapasitas pemeriksaan medis fokus pada pasien berisiko tinggi.</li>
                    <li>Sesuaikan threshold probabilitas secara dinamis sesuai rasio biaya <code>FN:FP</code> klinik (cutoff optimal <b>0,70</b> di 10:1 dan <b>0,55</b> di 20:1).</li>
                    <li>Perlakukan seluruh skor prediksi sebagai <b>sinyal prioritas rujukan</b>, bukan diagnosis medis final.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    team_df = pd.DataFrame(
        [
            {
                "No": 1,
                "Nama Anggota": "Arjuna Putra Raspati Pinayungan",
                "NIM": "41525010139",
                "Peran": "Project Lead & Data Governance",
                "Tanggung Jawab Utama": "Koordinasi proyek, perumusan masalah, integrasi hasil, manajemen GitHub, & tata kelola pengerjaan",
            },
            {
                "No": 2,
                "Nama Anggota": "Bayu Samudra B",
                "NIM": "41525010020",
                "Peran": "Machine Learning Modeler & Full-Stack Developer",
                "Tanggung Jawab Utama": "Pembangunan, pelatihan, & evaluasi Logistic Regression, Decision Tree, dan Random Forest (Class Weight, SMOTE, SMOTENC), Error Analysis, serta pengembangan aplikasi web dashboard",
            },
            {
                "No": 3,
                "Nama Anggota": "Valiant Tegar Pratomo",
                "NIM": "41525010168",
                "Peran": "Data Analyst",
                "Tanggung Jawab Utama": "Eksplorasi data (EDA), statistik deskriptif, analisis distribusi kelas, & interpretasi temuan",
            },
            {
                "No": 4,
                "Nama Anggota": "Muhammad Hafiz Azvi",
                "NIM": "41525010108",
                "Peran": "Dashboard & Report",
                "Tanggung Jawab Utama": "Visualisasi hasil, penyusunan & revisi laporan artikel ilmiah, ringkasan rekomendasi, & materi presentasi",
            },
            {
                "No": 5,
                "Nama Anggota": "Pandu Pratama",
                "NIM": "41525010045",
                "Peran": "Data Preprocessing",
                "Tanggung Jawab Utama": "Pemeriksaan kualitas data, imputasi missing value, encoding, scaling, & pembagian data",
            },
        ]
    )

    st.markdown('<p class="ss-card-title" style="margin-bottom:8px;">Struktur Tim & Pembagian Peran — Kelompok 5 (UMB)</p>', unsafe_allow_html=True)
    st.dataframe(team_df, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="ss-banner ss-banner-brand">
            <b>Tautan Resmi Proyek Kelompok 5:</b><br>
            &bull; GitHub Hosting: <a href="https://github.com/lyeiz/sains-data-mini-project-kelompok-5" target="_blank">https://github.com/lyeiz/sains-data-mini-project-kelompok-5</a><br>
            &bull; Google Colab Kelompok 5: <a href="https://colab.research.google.com/drive/16uJXoVjCXrD39-8kt4rw2AEJ8s-AEKsj" target="_blank">https://colab.research.google.com/drive/16uJXoVjCXrD39-8kt4rw2AEJ8s-AEKsj</a>
        </div>
        <div class="ss-banner ss-banner-warning">
            <b>Disclaimer Akademik:</b> Aplikasi ini merupakan karya akademik Mini Project Sains Data (Universitas Mercu Buana)
            dan <b>bukan</b> alat diagnosis medis maupun pengganti pemeriksaan dokter.
        </div>
        """,
        unsafe_allow_html=True,
    )
