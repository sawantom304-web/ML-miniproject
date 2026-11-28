from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
MODEL_NAME_PATH = BASE_DIR / "models" / "best_model_name.txt"
COMPARISON_PATH = BASE_DIR / "models" / "model_comparison.csv"
DATA_PATH = BASE_DIR / "insurance.csv"

DEFAULT_USD_TO_INR = 92.90

FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC_COLUMNS = ["age", "bmi", "children"]
CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]

SEX_OPTIONS = ["female", "male"]
SMOKER_OPTIONS = ["no", "yes"]
REGION_OPTIONS = ["northeast", "northwest", "southeast", "southwest"]


# ============================================================
# BULLETPROOF FULL-WIDTH UI THEME (OVERRIDES DARK MODE)
# ============================================================

def apply_premium_theme() -> None:
    """Force a rich background, large readable fonts, and crisp light controls."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@600;700;800&display=swap');

:root {
    color-scheme: light !important;
}

/* 1. RICH VISIBLE MESH + DOT BACKGROUND */
html, body, .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: #0f172a !important;
    background-color: #dbeafe !important;
    background-image:
        radial-gradient(circle at 8% 10%, rgba(16, 185, 129, 0.28) 0%, transparent 38%),
        radial-gradient(circle at 92% 8%, rgba(56, 189, 248, 0.30) 0%, transparent 40%),
        radial-gradient(circle at 85% 90%, rgba(129, 140, 248, 0.22) 0%, transparent 42%),
        radial-gradient(circle at 12% 88%, rgba(20, 184, 166, 0.22) 0%, transparent 38%),
        linear-gradient(135deg, #eef6ff 0%, #e0eef9 50%, #e8f5f0 100%) !important;
    background-attachment: fixed !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
    background: transparent !important;
}

[data-testid="stHeader"] {
    background: rgba(238, 246, 255, 0.75) !important;
    backdrop-filter: blur(12px) !important;
    border-bottom: 1px solid rgba(148, 163, 184, 0.3) !important;
}

/* 2. KILL SIDE GAPS & TIGHTEN VERTICAL SPACING */
.block-container,
[data-testid="stMainBlockContainer"],
[data-testid="stAppViewBlockContainer"] {
    max-width: 100% !important;
    width: 100% !important;
    padding: 1rem 2rem 2rem 2rem !important;
    margin: 0 !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0.75rem !important;
}

/* 3. BIGGER, CRISP TYPOGRAPHY */
h1, h2, h3, h4, h5 {
    color: #0f172a !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    margin-bottom: 0.2rem !important;
}

h3 { font-size: 1.55rem !important; }
h4 { font-size: 1.38rem !important; }
h5 { font-size: 1.18rem !important; }

p, li, span, label {
    font-size: 15px;
}

[data-testid="stCaptionContainer"] p,
.stCaption {
    color: #334155 !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    margin-bottom: 0.4rem !important;
}

/* 4. HERO BANNER */
.hero-banner {
    position: relative;
    overflow: hidden;
    padding: 28px 36px;
    border-radius: 22px;
    margin-bottom: 12px;
    background:
        radial-gradient(circle at 82% 18%, rgba(45, 212, 191, 0.32) 0%, transparent 45%),
        radial-gradient(circle at 14% 92%, rgba(16, 185, 129, 0.26) 0%, transparent 45%),
        linear-gradient(122deg, #071120 0%, #0f2942 52%, #065f5b 100%);
    border: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 20px 45px -12px rgba(6, 20, 38, 0.32);
}

.hero-grid {
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    align-items: center;
    gap: 28px;
}

.hero-badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.22);
    border: 1px solid rgba(94, 234, 212, 0.48);
    color: #99f6e4 !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.hero-title {
    color: #ffffff !important;
    font-size: 42px !important;
    font-weight: 800 !important;
    line-height: 1.1 !important;
    margin: 10px 0 8px !important;
}

.hero-subtitle {
    color: #e2e8f0 !important;
    font-size: 16px !important;
    line-height: 1.55 !important;
    margin: 0 !important;
}

.hero-kpis {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
}

.hero-kpi-card {
    padding: 14px 16px;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(12px);
}

.hero-kpi-value {
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 23px !important;
    font-weight: 800 !important;
    color: #ffffff !important;
}

.hero-kpi-label {
    display: block;
    margin-top: 2px;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #a5f3fc !important;
}

/* 5. TELEMETRY CHIPS */
.telemetry-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
}

.telemetry-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid #cbd5e1;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #334155 !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
}

.telemetry-chip strong {
    color: #0f172a !important;
    font-weight: 800 !important;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28);
}

/* 6. TABS — GUARANTEED VISIBLE TEXT IN ANY THEME */
div[data-testid="stTabs"] div[role="tablist"] {
    background: #ffffff !important;
    padding: 6px !important;
    border-radius: 14px !important;
    border: 1px solid #cbd5e1 !important;
    gap: 8px !important;
    width: fit-content !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06) !important;
}

div[data-testid="stTabs"] button[role="tab"] {
    background-color: #f1f5f9 !important;
    color: #0f172a !important;
    border-radius: 10px !important;
    padding: 10px 20px !important;
    border: 1px solid #e2e8f0 !important;
}

div[data-testid="stTabs"] button[role="tab"] * {
    color: #0f172a !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}

div[data-testid="stTabs"] button[role="tab"]:hover {
    background-color: #e2e8f0 !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #0f172a 0%, #065f5b 100%) !important;
    border-color: #0f172a !important;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.22) !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] * {
    color: #ffffff !important;
}

div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {
    display: none !important;
}

/* 7. WHITE CARDS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.96) !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 20px !important;
    padding: 20px 22px !important;
    box-shadow: 0 10px 28px -6px rgba(15, 23, 42, 0.08) !important;
}

/* 8. METRIC CARDS */
[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06) !important;
}

[data-testid="stMetricLabel"] p {
    color: #475569 !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
}

[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 26px !important;
    font-weight: 800 !important;
}

[data-testid="stMetricDelta"] {
    font-size: 13.5px !important;
    font-weight: 700 !important;
}

/* 9. INPUTS & DROPDOWNS — FORCE WHITE BG + BIG DARK TEXT */
[data-testid="stWidgetLabel"] p {
    color: #0f172a !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    margin-bottom: 4px !important;
}

div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div,
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="base-input"] > div {
    background-color: #ffffff !important;
    color: #0f172a !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="base-input"] {
    border: 1.5px solid #94a3b8 !important;
    border-radius: 11px !important;
    min-height: 44px !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input,
div[data-baseweb="base-input"] input,
input {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    font-size: 15.5px !important;
    font-weight: 700 !important;
}

div[data-baseweb="select"] svg {
    fill: #0f172a !important;
}

ul[role="listbox"],
div[data-baseweb="popover"] > div {
    background-color: #ffffff !important;
    border: 1px solid #94a3b8 !important;
}

ul[role="listbox"] li {
    background-color: #ffffff !important;
    color: #0f172a !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

ul[role="listbox"] li:hover,
ul[role="listbox"] li[aria-selected="true"] {
    background-color: #d1fae5 !important;
    color: #064e3b !important;
}

[data-testid="stNumberInput"] button {
    background-color: #e2e8f0 !important;
    color: #0f172a !important;
    border-left: 1px solid #94a3b8 !important;
}

[data-testid="stRadio"] label * {
    color: #0f172a !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}

[data-testid="stSlider"] [role="slider"] {
    background-color: #059669 !important;
    border: 2px solid #ffffff !important;
}

/* 10. CUSTOM IMPACT CALLOUT BANNER (ZERO DARK-MODE BUGS) */
.impact-banner {
    padding: 16px 20px;
    border-radius: 14px;
    font-size: 15px !important;
    font-weight: 600 !important;
    line-height: 1.55 !important;
    margin: 4px 0 8px 0;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
}

.impact-warning {
    background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
    border: 1.5px solid #f59e0b;
    color: #78350f !important;
}

.impact-success {
    background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
    border: 1.5px solid #10b981;
    color: #064e3b !important;
}

.impact-banner strong {
    font-weight: 800 !important;
    color: inherit !important;
}

/* 11. SIDEBAR & BUTTONS */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #eff6ff 100%) !important;
    border-right: 1px solid #cbd5e1 !important;
}

[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    font-size: 22px !important;
}

.stButton button,
.stDownloadButton button {
    background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 20px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(13, 148, 136, 0.3) !important;
}

.stButton button *,
.stDownloadButton button * {
    color: #ffffff !important;
}

[data-testid="stExpander"],
[data-testid="stExpander"] summary {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary * {
    color: #0f172a !important;
    font-size: 14.5px !important;
    font-weight: 700 !important;
}

.bmi-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 13.5px !important;
    font-weight: 800 !important;
    margin: 2px 0 8px 0;
}

@media (max-width: 1024px) {
    .hero-grid { grid-template-columns: 1fr; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CURRENCY AND DISPLAY HELPERS
# ============================================================

def format_indian_number(value: float, decimals: int = 0) -> str:
    """Format a number using Indian digit grouping (lakhs/crores)."""
    rounded = round(abs(float(value)), decimals)

    if decimals > 0:
        int_part, frac_part = f"{rounded:.{decimals}f}".split(".")
    else:
        int_part, frac_part = f"{int(round(rounded))}", ""

    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []

        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]

        if rest:
            groups.append(rest)

        grouped = ",".join(reversed(groups)) + "," + last3
    else:
        grouped = int_part

    return f"{grouped}.{frac_part}" if decimals > 0 else grouped


def format_inr(value: float, decimals: int = 0, signed: bool = False) -> str:
    """Format a currency amount in Indian Rupees."""
    rounded = round(float(value), decimals)
    num_str = format_indian_number(rounded, decimals=decimals)

    if rounded < 0:
        return f"-₹{num_str}"
    if signed and rounded > 0:
        return f"+₹{num_str}"
    return f"₹{num_str}"


def format_ordinal(n: int) -> str:
    """Format an integer as an English ordinal."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def style_inr_axis(ax, axis: str = "y") -> None:
    """Apply Indian Rupee tick formatting to a Matplotlib axis."""
    formatter = mticker.FuncFormatter(
        lambda x, _pos: format_inr(x, decimals=0)
    )

    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(formatter)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(formatter)


def style_chart(fig, ax) -> None:
    """Apply crisp editorial styling to Matplotlib figures."""
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4, color="#cbd5e1")
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")

    ax.tick_params(colors="#1e293b", labelsize=10.5)
    ax.xaxis.label.set_color("#0f172a")
    ax.yaxis.label.set_color("#0f172a")
    ax.xaxis.label.set_fontsize(11)
    ax.yaxis.label.set_fontsize(11)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    ax.title.set_color("#0f172a")
    ax.title.set_fontsize(12.5)
    ax.title.set_fontweight("bold")


# ============================================================
# MODEL AND DATA LOADING
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_best_model_name() -> str:
    if MODEL_NAME_PATH.exists():
        return MODEL_NAME_PATH.read_text(encoding="utf-8").strip()
    return "Polynomial Degree 2"


@st.cache_data
def load_comparison_df() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_insurance_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df.dropna(subset=["charges"]).drop_duplicates().reset_index(drop=True)


@st.cache_data
def compute_test_diagnostics(_model, df: pd.DataFrame):
    X = df.drop("charges", axis=1)
    y = df["charges"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    y_pred = np.asarray(_model.predict(X_test), dtype=float)
    return y_test.to_numpy(dtype=float), y_pred


# ============================================================
# FEATURE PREPARATION AND PREDICTION
# ============================================================

def classify_bmi(bmi: float) -> tuple[str, str, str]:
    if bmi < 18.5:
        return "Underweight", "#e0f2fe", "#0369a1"
    if bmi < 25.0:
        return "Normal Weight", "#dcfce7", "#15803d"
    if bmi < 30.0:
        return "Overweight", "#fef3c7", "#b45309"
    return "Obese", "#fee2e2", "#b91c1c"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    features = df[FEATURE_COLUMNS].copy()
    for col in NUMERIC_COLUMNS:
        features[col] = pd.to_numeric(features[col], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        features[col] = features[col].astype("string").str.strip().str.lower()

    if features.isnull().any().any():
        raise ValueError("Some required feature values are missing or invalid.")
    return features


def predict_charges_usd(model, df: pd.DataFrame) -> np.ndarray:
    features = prepare_features(df)
    preds = np.asarray(model.predict(features), dtype=float)
    return np.maximum(preds, 0.0)


def build_age_curve_inr(
    model, sex: str, bmi: float, children: int, region: str, usd_to_inr: float
) -> pd.DataFrame:
    ages = np.arange(18, 65)
    rows = [
        {
            "age": int(age_val),
            "sex": sex,
            "bmi": float(bmi),
            "children": int(children),
            "smoker": smoker_val,
            "region": region,
        }
        for smoker_val in SMOKER_OPTIONS
        for age_val in ages
    ]
    grid_df = pd.DataFrame(rows)
    grid_df["predicted_inr"] = predict_charges_usd(model, grid_df) * usd_to_inr
    return grid_df.pivot(index="age", columns="smoker", values="predicted_inr")


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar(
    model_name: str, comparison_df: pd.DataFrame, df: pd.DataFrame
) -> float:
    with st.sidebar:
        st.markdown(
            """
<div style="display:flex;align-items:center;gap:12px;padding:4px 0 8px;">
<div style="width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,#059669,#0f172a);display:flex;align-items:center;justify-content:center;color:white;font-weight:800;font-size:20px;">✦</div>
<div>
<div style="font-size:21px;font-weight:800;color:#0f172a;line-height:1.1;">InsureWise</div>
<div style="font-size:13px;color:#475569;font-weight:600;">Healthcare Intelligence</div>
</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("##### Currency & Model")
        usd_to_inr = st.number_input(
            "USD to INR Rate (₹)",
            min_value=1.0,
            max_value=500.0,
            value=DEFAULT_USD_TO_INR,
            step=0.1,
            format="%.2f",
        )

        st.markdown(
            f"<div style='font-size:14px;color:#334155;margin:6px 0 10px;font-weight:600;'>"
            f"Active Engine: <strong style='color:#059669;'>{model_name}</strong></div>",
            unsafe_allow_html=True,
        )

        best_row = comparison_df[comparison_df["Model"] == model_name]
        if not best_row.empty:
            row = best_row.iloc[0]
            st.metric("Test R² Score", f"{row['Test R2']:.3f}")
            st.metric("Test RMSE", format_inr(row["Test RMSE"] * usd_to_inr))
            st.metric("Test MAE", format_inr(row["Test MAE"] * usd_to_inr))

        st.divider()
        st.markdown("##### BMI Calculator")

        with st.expander("Compute from Height & Weight"):
            height_cm = st.number_input("Height (cm)", 100.0, 230.0, 175.0, 1.0)
            weight_kg = st.number_input("Weight (kg)", 30.0, 220.0, 75.0, 0.5)
            calc_bmi = weight_kg / ((height_cm / 100.0) ** 2)
            bmi_label, bmi_bg, bmi_fg = classify_bmi(calc_bmi)
            st.markdown(
                f'<div class="impact-banner" style="background:{bmi_bg};color:{bmi_fg};border:1px solid {bmi_fg};">'
                f'Calculated BMI: <strong>{calc_bmi:.1f}</strong> ({bmi_label})</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        mean_inr = float(df["charges"].mean()) * usd_to_inr
        st.caption(
            f"Trained on **{len(df):,}** unique records. Benchmark mean: "
            f"**{format_inr(mean_inr)}** (1 USD = ₹{usd_to_inr:.2f})."
        )

    return float(usd_to_inr)


# ============================================================
# SINGLE PREDICTION TAB
# ============================================================

def render_prediction_tab(model, df: pd.DataFrame, usd_to_inr: float) -> None:
    input_col, output_col = st.columns([0.9, 1.5], gap="medium")

    with input_col:
        with st.container(border=True):
            st.markdown("#### 👤 Customer Profile")
            st.caption("Adjust parameters to simulate annual medical charges.")

            age = st.slider("Age (Years)", 18, 100, 35, 1)

            c_sex, c_child = st.columns(2)
            with c_sex:
                sex = st.selectbox("Sex", SEX_OPTIONS, index=1, format_func=str.title)
            with c_child:
                children = st.number_input("Dependents", 0, 10, 2, 1)

            bmi = st.number_input(
                "Body Mass Index (BMI)", 10.0, 65.0, 28.5, 0.1, format="%.1f"
            )

            bmi_cat, bmi_bg, bmi_fg = classify_bmi(bmi)
            st.markdown(
                f'<span class="bmi-badge" style="background:{bmi_bg};color:{bmi_fg};">'
                f'● Clinical Category: {bmi_cat}</span>',
                unsafe_allow_html=True,
            )

            smoker = st.radio(
                "Smoker Status",
                SMOKER_OPTIONS,
                index=1,
                horizontal=True,
                format_func={"no": "Non-Smoker", "yes": "Smoker"}.get,
            )

            region = st.selectbox(
                "Geographic Region", REGION_OPTIONS, index=2, format_func=str.title
            )

    customer_df = pd.DataFrame(
        [{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}]
    )

    predicted_usd = float(predict_charges_usd(model, customer_df)[0])
    predicted_annual_inr = predicted_usd * usd_to_inr
    predicted_monthly_inr = predicted_annual_inr / 12.0

    dataset_mean_inr = float(df["charges"].mean()) * usd_to_inr
    diff_vs_mean_inr = predicted_annual_inr - dataset_mean_inr
    percentile = float((df["charges"] <= predicted_usd).mean() * 100.0)

    alt_df = customer_df.copy()
    alt_df["smoker"] = "no" if smoker == "yes" else "yes"
    alt_annual_inr = float(predict_charges_usd(model, alt_df)[0]) * usd_to_inr
    smoking_impact_inr = abs(predicted_annual_inr - alt_annual_inr)

    with output_col:
        st.markdown("#### 💰 Insurance Cost Estimation")
        st.caption("Real-time actuarial estimate converted to Indian Rupees.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Annual Estimate",
            format_inr(predicted_annual_inr),
            delta=f"{format_inr(diff_vs_mean_inr, signed=True)} vs avg",
            delta_color="inverse",
        )
        m2.metric("Monthly Equivalent", format_inr(predicted_monthly_inr))
        m3.metric("Percentile Rank", format_ordinal(int(round(percentile))))
        m4.metric("Base USD Output", f"${predicted_usd:,.2f}")

        if smoker == "yes":
            st.markdown(
                f'<div class="impact-banner impact-warning">'
                f'⚠️ <strong>Smoking Surcharge Impact:</strong> Tobacco usage increases this profile\'s '
                f'annual estimate by <strong>+{format_inr(smoking_impact_inr)}/yr</strong> '
                f'(Non-smoker baseline: <strong>{format_inr(alt_annual_inr)}/yr</strong>).'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="impact-banner impact-success">'
                f'✅ <strong>Non-Smoker Advantage:</strong> Avoiding tobacco saves this profile '
                f'<strong>{format_inr(smoking_impact_inr)}/yr</strong> compared to a smoker '
                f'with identical metrics (<strong>{format_inr(alt_annual_inr)}/yr</strong>).'
                f'</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("##### 📈 Age-Wise Trajectory: Smoker vs. Non-Smoker")
            st.caption("Projected annual charges across ages 18–64 holding current BMI, dependents, and region constant.")

            curve_df = build_age_curve_inr(model, sex, bmi, children, region, usd_to_inr)
            fig, ax = plt.subplots(figsize=(8.0, 3.1), constrained_layout=True)
            style_chart(fig, ax)

            ax.plot(curve_df.index, curve_df["no"], label="Non-Smoker", linewidth=2.6, color="#0284c7")
            ax.fill_between(curve_df.index, curve_df["no"], alpha=0.09, color="#0284c7")

            ax.plot(curve_df.index, curve_df["yes"], label="Smoker", linewidth=2.6, color="#dc2626")
            ax.fill_between(curve_df.index, curve_df["yes"], alpha=0.09, color="#dc2626")

            if 18 <= age <= 64:
                ax.axvline(age, color="#64748b", linestyle="--", linewidth=1.3, alpha=0.85)
                ax.scatter(
                    [age], [predicted_annual_inr], color="#0f172a",
                    edgecolors="#ffffff", linewidths=2.2, zorder=6, s=90, label="Current Profile"
                )

            ax.set_xlabel("Age (Years)")
            ax.set_ylabel("Predicted Annual Charges (₹)")
            style_inr_axis(ax, axis="y")
            ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=10, loc="upper left")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)


# ============================================================
# BATCH PREDICTION TAB
# ============================================================

def render_batch_tab(model, usd_to_inr: float) -> None:
    with st.container(border=True):
        st.markdown("#### 📂 Batch Customer Scoring")
        st.caption("Upload a CSV with columns: `age`, `sex`, `bmi`, `children`, `smoker`, `region`.")

        sample_df = pd.DataFrame([
            {"age": 35, "sex": "male", "bmi": 28.5, "children": 2, "smoker": "yes", "region": "southeast"},
            {"age": 29, "sex": "female", "bmi": 24.1, "children": 0, "smoker": "no", "region": "northeast"},
            {"age": 52, "sex": "male", "bmi": 33.4, "children": 3, "smoker": "no", "region": "northwest"},
        ])

        st.download_button(
            "⬇ Download Sample CSV Template",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_customers.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])

    if uploaded is None:
        return

    try:
        batch_df = pd.read_csv(uploaded)
        preds_usd = predict_charges_usd(model, batch_df)
    except Exception as exc:
        st.error(f"Could not score uploaded CSV: {exc}")
        return

    result_df = batch_df.copy()
    result_df["predicted_charges_inr"] = np.round(preds_usd * usd_to_inr, 2)

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers Scored", f"{len(result_df):,}")
    c2.metric("Average Annual Charge", format_inr(result_df["predicted_charges_inr"].mean()))
    c3.metric("Total Cohort Exposure", format_inr(result_df["predicted_charges_inr"].sum()))

    display_df = result_df.copy()
    display_df["predicted_charges_inr"] = display_df["predicted_charges_inr"].map(
        lambda v: format_inr(v, decimals=2)
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇ Download Scored Predictions (CSV)",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="predicted_insurance_charges_inr.csv",
        mime="text/csv",
    )


# ============================================================
# MODEL PERFORMANCE TAB
# ============================================================

def render_performance_tab(
    model, model_name: str, comparison_df: pd.DataFrame, df: pd.DataFrame, usd_to_inr: float
) -> None:
    st.markdown(
        f"#### 📊 Model Evaluation & Diagnostics "
        f"<span style='background:#d1fae5;color:#065f46;padding:4px 12px;"
        f"border-radius:999px;font-size:14px;font-weight:700;margin-left:8px;'>"
        f"Active: {model_name}</span>",
        unsafe_allow_html=True,
    )

    inr_comp = pd.DataFrame({
        "Model": comparison_df["Model"],
        "Train MAE (₹)": (comparison_df["Train MAE"] * usd_to_inr).map(format_inr),
        "Test MAE (₹)": (comparison_df["Test MAE"] * usd_to_inr).map(format_inr),
        "Train RMSE (₹)": (comparison_df["Train RMSE"] * usd_to_inr).map(format_inr),
        "Test RMSE (₹)": (comparison_df["Test RMSE"] * usd_to_inr).map(format_inr),
        "Train R²": comparison_df["Train R2"].map(lambda v: f"{v:.4f}"),
        "Test R²": comparison_df["Test R2"].map(lambda v: f"{v:.4f}"),
    })
    st.dataframe(inr_comp, use_container_width=True, hide_index=True)

    y_test_usd, y_pred_usd = compute_test_diagnostics(model, df)
    y_test_inr, y_pred_inr = y_test_usd * usd_to_inr, y_pred_usd * usd_to_inr
    residuals_inr = y_test_inr - y_pred_inr

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            fig1, ax1 = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
            style_chart(fig1, ax1)
            x_idx = np.arange(len(comparison_df))
            ax1.bar(x_idx - 0.17, comparison_df["Train RMSE"] * usd_to_inr, 0.34, label="Train RMSE", color="#0284c7")
            ax1.bar(x_idx + 0.17, comparison_df["Test RMSE"] * usd_to_inr, 0.34, label="Test RMSE", color="#10b981")
            ax1.set_xticks(x_idx, comparison_df["Model"], rotation=12)
            ax1.set_ylabel("RMSE (₹)")
            ax1.set_title("Training vs. Testing RMSE")
            style_inr_axis(ax1, axis="y")
            ax1.legend(frameon=False)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

    with col2:
        with st.container(border=True):
            fig2, ax2 = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
            style_chart(fig2, ax2)
            ax2.scatter(y_test_inr, y_pred_inr, alpha=0.68, color="#0284c7", edgecolors="#ffffff", linewidths=0.5)
            low, high = min(y_test_inr.min(), y_pred_inr.min()), max(y_test_inr.max(), y_pred_inr.max())
            ax2.plot([low, high], [low, high], color="#dc2626", linestyle="--", linewidth=1.6, label="Ideal Fit")
            ax2.set_xlabel("Actual Charges (₹)")
            ax2.set_ylabel("Predicted Charges (₹)")
            ax2.set_title("Actual vs. Predicted Charges")
            style_inr_axis(ax2, axis="both")
            ax2.tick_params(axis="x", labelrotation=15)
            ax2.legend(frameon=False)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

    with st.container(border=True):
        fig3, ax3 = plt.subplots(figsize=(9.5, 3.2), constrained_layout=True)
        style_chart(fig3, ax3)
        ax3.scatter(y_pred_inr, residuals_inr, alpha=0.68, color="#6366f1", edgecolors="#ffffff", linewidths=0.5)
        ax3.axhline(0, color="#dc2626", linestyle="--", linewidth=1.5)
        ax3.set_xlabel("Predicted Charges (₹)")
        ax3.set_ylabel("Residual Error (₹)")
        ax3.set_title("Holdout Residual Distribution")
        style_inr_axis(ax3, axis="both")
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)


# ============================================================
# EXPLORATORY DATA ANALYSIS TAB
# ============================================================

def render_eda_chart(df: pd.DataFrame, kind: str, x: str, title: str, xlabel: str, hue: str | None = None) -> None:
    with st.container(border=True):
        fig, ax = plt.subplots(figsize=(5.8, 3.6), constrained_layout=True)
        style_chart(fig, ax)
        if kind == "box":
            sns.boxplot(data=df, x=x, y="charges_inr", ax=ax, palette=["#a7f3d0", "#6ee7b7", "#34d399", "#10b981"], hue=x, legend=False, width=0.48)
        else:
            sns.scatterplot(data=df, x=x, y="charges_inr", hue=hue, palette={"no": "#0284c7", "yes": "#dc2626"}, ax=ax, alpha=0.72, edgecolor="#ffffff", linewidth=0.4)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Insurance Charges (₹)")
        style_inr_axis(ax, axis="y")
        if hue:
            ax.legend(title=hue.title(), frameon=False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def render_eda_tab(df: pd.DataFrame, usd_to_inr: float) -> None:
    with st.container(border=True):
        st.markdown("#### 🔎 Interactive Cohort Explorer")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            smoker_filter = st.multiselect("Smoker", SMOKER_OPTIONS, default=SMOKER_OPTIONS)
        with f2:
            region_filter = st.multiselect("Region", REGION_OPTIONS, default=REGION_OPTIONS)
        with f3:
            sex_filter = st.multiselect("Sex", SEX_OPTIONS, default=SEX_OPTIONS)
        with f4:
            age_range = st.slider("Age Range", int(df["age"].min()), int(df["age"].max()), (int(df["age"].min()), int(df["age"].max())))

    filtered = df[
        df["smoker"].isin(smoker_filter)
        & df["region"].isin(region_filter)
        & df["sex"].isin(sex_filter)
        & df["age"].between(age_range[0], age_range[1])
    ].copy()
    filtered["charges_inr"] = filtered["charges"] * usd_to_inr

    s1, s2, s3 = st.columns(3)
    s1.metric("Matching Records", f"{len(filtered):,}")
    if filtered.empty:
        s2.metric("Mean Charges", "N/A")
        s3.metric("Median Charges", "N/A")
    else:
        s2.metric("Mean Charges", format_inr(filtered["charges_inr"].mean()))
        s3.metric("Median Charges", format_inr(filtered["charges_inr"].median()))

    table_df = filtered.drop(columns=["charges"]).copy()
    table_df["charges_inr"] = table_df["charges_inr"].map(lambda v: format_inr(v, decimals=2))
    st.dataframe(table_df.rename(columns={"charges_inr": "charges (₹)"}), use_container_width=True, height=280, hide_index=True)

    if filtered.empty:
        return

    eda_specs = [
        ("box", "smoker", "Smoking Status vs. Charges", "Smoker", None),
        ("scatter", "bmi", "BMI vs. Charges", "BMI", "smoker"),
        ("scatter", "age", "Age vs. Charges", "Age", "smoker"),
        ("box", "region", "Region vs. Charges", "Region", None),
    ]
    for idx in range(0, len(eda_specs), 2):
        cols = st.columns(2)
        for col, spec in zip(cols, eda_specs[idx: idx + 2]):
            with col:
                render_eda_chart(filtered, *spec)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main() -> None:
    st.set_page_config(
        page_title="InsureWise | Medical Insurance Intelligence",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_premium_theme()

    required_files = [MODEL_PATH, MODEL_NAME_PATH, COMPARISON_PATH, DATA_PATH]
    missing_files = [str(p) for p in required_files if not p.exists()]
    if missing_files:
        st.error("Missing files:\n" + "\n".join(f"- `{p}`" for p in missing_files))
        st.stop()

    try:
        model = load_model()
        model_name = load_best_model_name()
        comparison_df = load_comparison_df()
        df = load_insurance_data()
    except Exception as exc:
        st.error(f"Could not load project files: {exc}")
        st.stop()

    st.markdown(
        f"""
<section class="hero-banner">
<div class="hero-grid">
<div>
<span class="hero-badge">✦ AI-Powered Healthcare Analytics</span>
<h1 class="hero-title">InsureWise<span style="color:#5eead4;">.</span></h1>
<p class="hero-subtitle">
Intelligent medical cost estimation. Simulate policyholder risk profiles,
benchmark actuarial models, and explore cohort patterns in real time.
</p>
</div>
<div class="hero-kpis">
<div class="hero-kpi-card">
<span class="hero-kpi-value">{len(df):,}</span>
<span class="hero-kpi-label">Records Trained</span>
</div>
<div class="hero-kpi-card">
<span class="hero-kpi-value">06</span>
<span class="hero-kpi-label">Risk Features</span>
</div>
<div class="hero-kpi-card">
<span class="hero-kpi-value">ML / AI</span>
<span class="hero-kpi-label">Predictive Core</span>
</div>
<div class="hero-kpi-card">
<span class="hero-kpi-value">₹ INR</span>
<span class="hero-kpi-label">Live Conversion</span>
</div>
</div>
</div>
</section>
<div class="telemetry-bar">
<span class="telemetry-chip"><i class="pulse-dot"></i> <strong>SYSTEM ONLINE</strong></span>
<span class="telemetry-chip">ACTIVE ENGINE: <strong>{model_name}</strong></span>
<span class="telemetry-chip">DATASET: <strong>{len(df):,} UNIQUE RECORDS</strong></span>
<span class="telemetry-chip">CURRENCY: <strong>INR (₹)</strong></span>
</div>
        """,
        unsafe_allow_html=True,
    )

    usd_to_inr = render_sidebar(model_name, comparison_df, df)

    tab_predict, tab_batch, tab_perf, tab_eda = st.tabs(
        ["🏥  Prediction", "📂  Batch Analysis", "📊  Model Performance", "🔎  Data Explorer"]
    )

    with tab_predict:
        render_prediction_tab(model, df, usd_to_inr)
    with tab_batch:
        render_batch_tab(model, usd_to_inr)
    with tab_perf:
        render_performance_tab(model, model_name, comparison_df, df, usd_to_inr)
    with tab_eda:
        render_eda_tab(df, usd_to_inr)

    st.markdown("---")
    st.caption("InsureWise · Medical Insurance Cost Prediction · Machine Learning Dashboard")


if __name__ == "__main__":
    main()