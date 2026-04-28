"""
SoilSense: A Data-Driven IoT Advisory System for Phased Sustainable Farming
============================================================================
A professional Streamlit dashboard for soil health analysis, ML-based fertilizer
recommendations, and phased transition planning from chemical to organic farming.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import io

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SoilSense Dashboard",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS – professional green/earth palette
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #f4f7f2; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
    }
    section[data-testid="stSidebar"] * { color: #d8f3dc !important; }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label { color: #b7e4c7 !important; font-weight: 600; }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #d8f3dc;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(27,67,50,0.08);
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #1b4332, #40916c);
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        font-size: 18px;
        font-weight: 700;
        margin: 20px 0 12px 0;
        letter-spacing: 0.5px;
    }

    /* Roadmap cards */
    .roadmap-card {
        background: white;
        border-left: 5px solid;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
        font-size: 14px;
    }

    /* Info banner */
    .info-banner {
        background: #d8f3dc;
        border-radius: 10px;
        padding: 14px 20px;
        color: #1b4332;
        font-weight: 600;
        margin-bottom: 10px;
    }

    /* Result box */
    .result-box {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
        color: white;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        margin: 8px 0;
        box-shadow: 0 4px 12px rgba(27,67,50,0.25);
    }
    .result-box .val { font-size: 32px; font-weight: 800; }
    .result-box .lbl { font-size: 13px; opacity: 0.85; margin-top: 4px; }

    /* Score pill */
    .score-pill {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
    }

    h1, h2, h3 { color: #1b4332; }
    .stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_soil_health_score(n, p, k, moisture, ph):
    """
    Calculate Soil Health Score (0–100) based on five parameters.
    Each parameter contributes up to 20 points when within its ideal range.
    Partial credit is given for near-range values.
    """
    def score_param(val, lo, hi):
        if lo <= val <= hi:
            return 20.0
        elif val < lo:
            return max(0.0, 20.0 * (1 - (lo - val) / lo))
        else:
            return max(0.0, 20.0 * (1 - (val - hi) / hi))

    return round(
        score_param(n,       40, 100) +
        score_param(p,       20,  60) +
        score_param(k,       20,  60) +
        score_param(moisture,40,  80) +
        score_param(ph,       6, 7.5),
        1
    )


def score_label(score):
    if score >= 80:   return "🟢 Excellent",  "#40916c"
    elif score >= 60: return "🟡 Good",        "#f4a261"
    elif score >= 40: return "🟠 Fair",        "#e76f51"
    else:             return "🔴 Poor",        "#d62828"


@st.cache_data(show_spinner=False)
def load_data(file_bytes):
    """Load and lightly validate the uploaded Excel file."""
    df = pd.read_excel(io.BytesIO(file_bytes))
    required = [
        "Date","Field_ID","Crop_Type","Soil_Type","Nitrogen","Phosphorus",
        "Potassium","Moisture","Temperature","Humidity","Rainfall_mm","pH",
        "Growth_Stage","Yield_Target_ton_per_hectare",
        "Recommended_Chemical_kg","Recommended_Organic_kg"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def encode_features(df):
    """Label-encode categorical columns and return encoded df + encoders."""
    encoders = {}
    df_enc = df.copy()
    for col in ["Crop_Type","Soil_Type","Growth_Stage"]:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    return df_enc, encoders


FEATURE_COLS = [
    "Crop_Type","Soil_Type","Nitrogen","Phosphorus","Potassium",
    "Moisture","Temperature","Humidity","Rainfall_mm","pH","Growth_Stage"
]

@st.cache_resource(show_spinner=False)
def train_models(file_bytes):
    """Train three Random Forest regressors; return models, encoders, R² scores."""
    df = pd.read_excel(io.BytesIO(file_bytes))
    df_enc, encoders = encode_features(df)

    X = df_enc[FEATURE_COLS]
    targets = {
        "Chemical (kg)":  "Recommended_Chemical_kg",
        "Organic (kg)":   "Recommended_Organic_kg",
        "Yield (t/ha)":   "Yield_Target_ton_per_hectare",
    }

    models, scores = {}, {}
    for name, col in targets.items():
        y = df_enc[col]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        rf = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        scores[name] = round(r2_score(y_te, rf.predict(X_te)), 4)
        models[name] = rf

    return models, encoders, scores


def predict_for_input(models, encoders, user_input: dict):
    """Run all three models on the user-supplied feature dict."""
    row = user_input.copy()
    for col, le in encoders.items():
        if col in row:
            try:
                row[col] = le.transform([row[col]])[0]
            except ValueError:
                row[col] = 0  # unseen label → default

    X_pred = pd.DataFrame([row])[FEATURE_COLS]
    return {
        "Chemical (kg)":  round(models["Chemical (kg)"].predict(X_pred)[0], 2),
        "Organic (kg)":   round(models["Organic (kg)"].predict(X_pred)[0], 2),
        "Yield (t/ha)":   round(models["Yield (t/ha)"].predict(X_pred)[0], 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "dark_green": "#1b4332",
    "mid_green":  "#40916c",
    "light_green":"#95d5b2",
    "amber":      "#f4a261",
    "sky":        "#48cae4",
    "bg":         "#f4f7f2",
}

def chart_nitrogen_trend(df):
    """Daily average Nitrogen trend line chart."""
    df_t = df.dropna(subset=["Date"]).copy()
    daily = df_t.groupby("Date")["Nitrogen"].mean().reset_index()
    fig = px.line(
        daily, x="Date", y="Nitrogen",
        title="Nitrogen Trend Over Time",
        labels={"Nitrogen": "Avg Nitrogen (mg/kg)", "Date": "Date"},
        color_discrete_sequence=[COLORS["mid_green"]],
    )
    fig.update_traces(line_width=2.5)
    fig.update_layout(
        plot_bgcolor=COLORS["bg"], paper_bgcolor="white",
        title_font_color=COLORS["dark_green"], title_font_size=16,
        hovermode="x unified",
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor="#e0e0e0"),
    )
    return fig


def chart_chem_vs_organic(df):
    """Grouped bar: mean Chemical vs Organic fertilizer by Crop Type."""
    grp = df.groupby("Crop_Type")[["Recommended_Chemical_kg","Recommended_Organic_kg"]].mean().reset_index()
    fig = go.Figure()
    fig.add_bar(
        x=grp["Crop_Type"], y=grp["Recommended_Chemical_kg"],
        name="Chemical (kg)", marker_color=COLORS["amber"],
    )
    fig.add_bar(
        x=grp["Crop_Type"], y=grp["Recommended_Organic_kg"],
        name="Organic (kg)",  marker_color=COLORS["mid_green"],
    )
    fig.update_layout(
        barmode="group",
        title="Chemical vs Organic Fertilizer by Crop Type",
        plot_bgcolor=COLORS["bg"], paper_bgcolor="white",
        title_font_color=COLORS["dark_green"], title_font_size=16,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        yaxis=dict(gridcolor="#e0e0e0"),
        xaxis=dict(showgrid=False),
    )
    return fig


def chart_moisture_vs_yield(df):
    """Scatter: Moisture vs Yield coloured by Crop Type."""
    fig = px.scatter(
        df, x="Moisture", y="Yield_Target_ton_per_hectare",
        color="Crop_Type",
        title="Moisture vs Yield (by Crop Type)",
        labels={
            "Moisture": "Soil Moisture (%)",
            "Yield_Target_ton_per_hectare": "Yield (t/ha)",
        },
        opacity=0.65,
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig.update_layout(
        plot_bgcolor=COLORS["bg"], paper_bgcolor="white",
        title_font_color=COLORS["dark_green"], title_font_size=16,
    )
    return fig


def chart_soil_gauge(score):
    """Gauge chart for Soil Health Score."""
    label, color = score_label(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Soil Health Score", "font": {"size": 18, "color": COLORS["dark_green"]}},
        delta={"reference": 60, "increasing": {"color": COLORS["mid_green"]}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#555"},
            "bar":  {"color": color},
            "steps": [
                {"range": [0,  40], "color": "#ffe0e0"},
                {"range": [40, 60], "color": "#fff3cd"},
                {"range": [60, 80], "color": "#d8f3dc"},
                {"range": [80,100], "color": "#b7e4c7"},
            ],
            "threshold": {
                "line": {"color": COLORS["dark_green"], "width": 3},
                "thickness": 0.80, "value": 60,
            },
        }
    ))
    fig.update_layout(
        height=280, margin=dict(t=40, b=10, l=20, r=20),
        paper_bgcolor="white",
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar(df=None):
    """Render sidebar navigation and user input panel."""
    with st.sidebar:
        st.image(
            "https://img.icons8.com/color/96/plant-under-sun.png",
            width=64,
        )
        st.markdown("## 🌱 SoilSense")
        st.caption("IoT Advisory System for Sustainable Farming")
        st.divider()

        st.markdown("### 📍 Navigation")
        page = st.radio(
            "Go to",
            ["🏠 Overview", "📊 Visualizations", "🤖 ML Models",
             "🔮 Recommendation", "🗓 Roadmap"],
            label_visibility="collapsed",
        )
        st.divider()

        # ── User Input Panel ──────────────────────────────────
        st.markdown("### ⚙️ Farm Input Panel")

        crop_options = (
            sorted(df["Crop_Type"].unique().tolist()) if df is not None
            else ["Wheat","Rice","Maize","Potato","Sugarcane"]
        )
        crop = st.selectbox("Crop Type", crop_options)

        col_a, col_b = st.columns(2)
        n_val  = col_a.slider("Nitrogen",    10, 120, 55)
        p_val  = col_b.slider("Phosphorus",   5,  60, 30)
        k_val  = col_a.slider("Potassium",   20,  70, 40)
        mo_val = col_b.slider("Moisture",    25,  80, 55)

        temp   = st.slider("Temperature (°C)", 10, 45, 26)
        hum    = st.slider("Humidity (%)",     30, 95, 65)
        rain   = st.slider("Rainfall (mm)",     0,200, 80)
        ph_val = st.slider("pH",              5.0,8.5, 6.8, step=0.1)

        soil_options = (
            sorted(df["Soil_Type"].unique().tolist()) if df is not None
            else ["Clay","Loamy","Sandy"]
        )
        soil = st.selectbox("Soil Type", soil_options)

        stage_options = (
            sorted(df["Growth_Stage"].unique().tolist()) if df is not None
            else ["Seedling","Vegetative","Flowering","Harvest"]
        )
        stage = st.selectbox("Growth Stage", stage_options)

        gen_btn = st.button("🔮 Generate Recommendation", use_container_width=True)

        user_input = {
            "Crop_Type":   crop,
            "Soil_Type":   soil,
            "Nitrogen":    n_val,
            "Phosphorus":  p_val,
            "Potassium":   k_val,
            "Moisture":    mo_val,
            "Temperature": temp,
            "Humidity":    hum,
            "Rainfall_mm": rain,
            "pH":          ph_val,
            "Growth_Stage":stage,
        }

    return page, user_input, gen_btn


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE RENDERERS
# ═══════════════════════════════════════════════════════════════════════════════

def page_overview(df):
    st.markdown('<div class="section-header">📋 Dataset Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",   f"{len(df):,}")
    c2.metric("Fields Monitored", df["Field_ID"].nunique())
    c3.metric("Crop Types",      df["Crop_Type"].nunique())
    c4.metric("Date Range",      f"{df['Date'].min().date()} → {df['Date'].max().date()}")

    st.markdown('<div class="section-header">🔍 Data Preview (First 10 Rows)</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True, height=320)

    st.markdown('<div class="section-header">📈 Dataset Statistics</div>', unsafe_allow_html=True)
    num_cols = ["Nitrogen","Phosphorus","Potassium","Moisture","Temperature",
                "Humidity","Rainfall_mm","pH","Recommended_Chemical_kg",
                "Recommended_Organic_kg","Yield_Target_ton_per_hectare"]
    st.dataframe(df[num_cols].describe().round(2), use_container_width=True)

    st.markdown('<div class="section-header">🌾 Crop & Soil Distribution</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        fig_crop = px.pie(
            df, names="Crop_Type", title="Crop Type Distribution",
            color_discrete_sequence=px.colors.sequential.Greens_r,
        )
        fig_crop.update_layout(paper_bgcolor="white", title_font_color=COLORS["dark_green"])
        st.plotly_chart(fig_crop, use_container_width=True)
    with col2:
        fig_soil = px.pie(
            df, names="Soil_Type", title="Soil Type Distribution",
            color_discrete_sequence=px.colors.sequential.YlOrBr_r,
        )
        fig_soil.update_layout(paper_bgcolor="white", title_font_color=COLORS["dark_green"])
        st.plotly_chart(fig_soil, use_container_width=True)


def page_visualizations(df):
    st.markdown('<div class="section-header">📊 Data Visualizations</div>', unsafe_allow_html=True)

    # Nitrogen trend
    st.plotly_chart(chart_nitrogen_trend(df), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_chem_vs_organic(df), use_container_width=True)
    with col2:
        st.plotly_chart(chart_moisture_vs_yield(df), use_container_width=True)

    # Correlation heatmap
    st.markdown('<div class="section-header">🔗 Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    num_cols = ["Nitrogen","Phosphorus","Potassium","Moisture","Temperature",
                "Humidity","Rainfall_mm","pH",
                "Recommended_Chemical_kg","Recommended_Organic_kg",
                "Yield_Target_ton_per_hectare"]
    corr = df[num_cols].corr().round(2)
    fig_corr = px.imshow(
        corr, text_auto=True, aspect="auto",
        color_continuous_scale="RdYlGn",
        title="Correlation Matrix",
    )
    fig_corr.update_layout(
        paper_bgcolor="white", title_font_color=COLORS["dark_green"],
        height=500,
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Boxplots – Yield by Crop
    st.markdown('<div class="section-header">📦 Yield Distribution by Crop Type</div>', unsafe_allow_html=True)
    fig_box = px.box(
        df, x="Crop_Type", y="Yield_Target_ton_per_hectare",
        color="Crop_Type",
        title="Yield Distribution by Crop Type",
        labels={"Yield_Target_ton_per_hectare": "Yield (t/ha)"},
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    fig_box.update_layout(
        paper_bgcolor="white", plot_bgcolor=COLORS["bg"],
        title_font_color=COLORS["dark_green"], showlegend=False,
    )
    st.plotly_chart(fig_box, use_container_width=True)


def page_ml_models(df, file_bytes):
    st.markdown('<div class="section-header">🤖 Machine Learning Models – Random Forest Regressor</div>', unsafe_allow_html=True)

    with st.spinner("Training models (80/20 split) …"):
        models, encoders, scores = train_models(file_bytes)

    st.success("✅ Models trained successfully!")

    c1, c2, c3 = st.columns(3)
    c1.metric("R² – Chemical Fertilizer", f"{scores['Chemical (kg)']:.4f}", help="Predict Recommended_Chemical_kg")
    c2.metric("R² – Organic Fertilizer",  f"{scores['Organic (kg)']:.4f}",  help="Predict Recommended_Organic_kg")
    c3.metric("R² – Yield",               f"{scores['Yield (t/ha)']:.4f}",  help="Predict Yield_Target_ton_per_hectare")

    # R² bar chart
    fig_r2 = go.Figure(go.Bar(
        x=list(scores.keys()),
        y=list(scores.values()),
        marker_color=[COLORS["amber"], COLORS["mid_green"], COLORS["sky"]],
        text=[f"{v:.4f}" for v in scores.values()],
        textposition="outside",
    ))
    fig_r2.update_layout(
        title="Model R² Scores",
        yaxis=dict(range=[0, 1.05], title="R² Score", gridcolor="#e0e0e0"),
        plot_bgcolor=COLORS["bg"], paper_bgcolor="white",
        title_font_color=COLORS["dark_green"],
    )
    st.plotly_chart(fig_r2, use_container_width=True)

    # Feature importances – Chemical model
    st.markdown('<div class="section-header">🔎 Feature Importances (Chemical Fertilizer Model)</div>', unsafe_allow_html=True)
    importances = models["Chemical (kg)"].feature_importances_
    fi_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=True)
    fig_fi = px.bar(
        fi_df, x="Importance", y="Feature", orientation="h",
        title="Feature Importances – Recommended Chemical (kg)",
        color="Importance", color_continuous_scale="Greens",
    )
    fig_fi.update_layout(
        paper_bgcolor="white", plot_bgcolor=COLORS["bg"],
        title_font_color=COLORS["dark_green"], coloraxis_showscale=False,
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.info(
        "📌 **Model specs:** RandomForestRegressor · 120 estimators · "
        "80% train / 20% test · random_state = 42"
    )


def page_recommendation(df, file_bytes, user_input, gen_btn):
    st.markdown('<div class="section-header">🔮 AI Farm Recommendation</div>', unsafe_allow_html=True)

    # Soil Health Score (always live)
    shs = compute_soil_health_score(
        user_input["Nitrogen"], user_input["Phosphorus"],
        user_input["Potassium"], user_input["Moisture"], user_input["pH"]
    )
    label, color = score_label(shs)

    col_g, col_i = st.columns([1, 1])
    with col_g:
        st.plotly_chart(chart_soil_gauge(shs), use_container_width=True)
    with col_i:
        st.markdown("#### 🌡️ Input Summary")
        for k, v in user_input.items():
            st.write(f"**{k.replace('_',' ')}:** {v}")

    st.markdown(f"**Soil Health Status:** {label}")

    if gen_btn:
        with st.spinner("Running ML models …"):
            models, encoders, _ = train_models(file_bytes)
            preds = predict_for_input(models, encoders, user_input)

        # ── Prediction result cards ────────────────────────
        st.markdown('<div class="section-header">📦 Prediction Results</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown(f"""
            <div class="result-box">
                <div class="val">{preds['Chemical (kg)']}</div>
                <div class="lbl">⚗️ Chemical Fertilizer (kg)</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="result-box" style="background:linear-gradient(135deg,#2d6a4f,#52b788);">
                <div class="val">{preds['Organic (kg)']}</div>
                <div class="lbl">🌿 Organic Fertilizer (kg)</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="result-box" style="background:linear-gradient(135deg,#1d3557,#457b9d);">
                <div class="val">{preds['Yield (t/ha)']}</div>
                <div class="lbl">🌾 Predicted Yield (t/ha)</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="result-box" style="background:linear-gradient(135deg,#6a3d2d,#a06040);">
                <div class="val">{shs}</div>
                <div class="lbl">🧪 Soil Health Score / 100</div>
            </div>""", unsafe_allow_html=True)

        # ── Download predictions ───────────────────────────
        result_df = pd.DataFrame([{**user_input, **preds, "Soil_Health_Score": shs}])
        csv_bytes  = result_df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download Prediction as CSV",
            data=csv_bytes,
            file_name="soilsense_prediction.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Store in session state
        st.session_state["last_prediction"] = {**preds, "Soil_Health_Score": shs}

    elif "last_prediction" in st.session_state:
        st.info("💡 Showing last prediction. Adjust inputs and click **Generate Recommendation** to refresh.")


def page_roadmap(user_input, gen_btn):
    st.markdown('<div class="section-header">🗓 Weekly Transition Roadmap – Chemical → Organic</div>', unsafe_allow_html=True)

    chem_base   = st.session_state.get("last_prediction", {}).get("Chemical (kg)", 90)
    organic_base = st.session_state.get("last_prediction", {}).get("Organic (kg)", 35)

    weeks = [
        (1, 1.00, 0.00, "#d62828"),
        (2, 0.80, 0.20, "#e85d04"),
        (3, 0.60, 0.40, "#f4a261"),
        (4, 0.40, 0.60, "#90be6d"),
        (5, 0.20, 0.80, "#43aa8b"),
        (6, 0.00, 1.00, "#1b4332"),
    ]

    # Stacked bar data
    chem_vals    = [round(chem_base * c, 1)    for _, c, _, _ in weeks]
    organic_vals = [round(organic_base * o, 1) for _, _, o, _ in weeks]
    week_labels  = [f"Week {w}" for w, _, _, _ in weeks]

    fig = go.Figure()
    fig.add_bar(x=week_labels, y=chem_vals,    name="Chemical",
                marker_color=COLORS["amber"], text=chem_vals, textposition="inside")
    fig.add_bar(x=week_labels, y=organic_vals, name="Organic",
                marker_color=COLORS["mid_green"], text=organic_vals, textposition="inside")
    fig.update_layout(
        barmode="stack",
        title="Weekly Chemical-to-Organic Transition (kg)",
        yaxis=dict(title="Fertilizer (kg)", gridcolor="#e0e0e0"),
        plot_bgcolor=COLORS["bg"], paper_bgcolor="white",
        title_font_color=COLORS["dark_green"],
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Detail cards
    descriptions = [
        "Full chemical application – baseline phase.",
        "Begin organic introduction. Monitor soil response.",
        "Equal reduction in chemical; organic building up.",
        "Organic becomes primary. Chemical as supplement.",
        "Near-complete organic. Minimal chemical residual.",
        "Full organic farming achieved. 🎉 Zero chemical.",
    ]

    for (w, c_ratio, o_ratio, color), desc in zip(weeks, descriptions):
        chem_kg    = round(chem_base * c_ratio, 1)
        organic_kg = round(organic_base * o_ratio, 1)
        pct_c = int(c_ratio * 100)
        pct_o = int(o_ratio * 100)
        st.markdown(f"""
        <div class="roadmap-card" style="border-left-color:{color};">
            <strong style="color:{color};">Week {w}</strong> &nbsp;|&nbsp;
            ⚗️ Chemical: <strong>{pct_c}%</strong> ({chem_kg} kg) &nbsp;&nbsp;
            🌿 Organic: <strong>{pct_o}%</strong> ({organic_kg} kg)
            <br/><span style="color:#666; font-size:12px;">{desc}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <br/>
    <div class="info-banner">
    ℹ️ The roadmap is personalised based on your ML prediction results.
    Generate a recommendation first to see crop-specific values.
    Default values are shown otherwise.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Header ───────────────────────────────────────────────
    st.markdown("""
    <div style='text-align:center; padding: 18px 0 8px 0;'>
        <h1 style='color:#1b4332; font-size:2.4rem; margin-bottom:4px;'>
            🌱 SoilSense Dashboard
        </h1>
        <p style='color:#40916c; font-size:1.05rem;'>
            A Data-Driven IoT Advisory System for Phased Sustainable Farming
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── File upload ───────────────────────────────────────────
    st.markdown('<div class="section-header">📂 Upload Dataset</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload your SoilSense Excel file (.xlsx)",
        type=["xlsx"],
        help="Expected columns: Date, Field_ID, Crop_Type, Soil_Type, Nitrogen, Phosphorus, Potassium, Moisture, Temperature, Humidity, Rainfall_mm, pH, Growth_Stage, Yield_Target_ton_per_hectare, Recommended_Chemical_kg, Recommended_Organic_kg",
    )

    if uploaded is None:
        st.markdown("""
        <div class="info-banner">
        👆 Please upload your <strong>SoilSense dataset (.xlsx)</strong> to begin.
        The sample dataset contains 5,000 IoT sensor records across multiple fields and crop types.
        </div>
        """, unsafe_allow_html=True)
        # Still render sidebar so inputs are visible
        page, user_input, gen_btn = render_sidebar()
        return

    # ── Load data ─────────────────────────────────────────────
    file_bytes = uploaded.read()
    try:
        df = load_data(file_bytes)
    except Exception as e:
        st.error(f"❌ Error loading file: {e}")
        return

    # ── Sidebar ───────────────────────────────────────────────
    page, user_input, gen_btn = render_sidebar(df)

    # ── Route to page ─────────────────────────────────────────
    clean_page = page.split(" ", 1)[1]   # strip emoji prefix

    if clean_page == "Overview":
        page_overview(df)
    elif clean_page == "Visualizations":
        page_visualizations(df)
    elif clean_page == "ML Models":
        page_ml_models(df, file_bytes)
    elif clean_page == "Recommendation":
        page_recommendation(df, file_bytes, user_input, gen_btn)
    elif clean_page == "Roadmap":
        page_roadmap(user_input, gen_btn)

    # ── Footer ────────────────────────────────────────────────
    st.divider()
    st.markdown("""
    <div style='text-align:center; color:#888; font-size:12px; padding:8px 0;'>
        🌱 SoilSense · Built with Streamlit, scikit-learn & Plotly ·
        Phased Sustainable Farming Advisory System
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
