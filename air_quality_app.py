import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Air Quality Predictor",
    page_icon="🌫️",
    layout="wide",
)

# ── AQI category helper ──────────────────────────────────────────────────────────
def aqi_category(val):
    if val <= 50:
        return "Good", "#22c55e"
    elif val <= 100:
        return "Moderate", "#f59e0b"
    elif val <= 150:
        return "Unhealthy for Sensitive", "#f97316"
    elif val <= 200:
        return "Unhealthy", "#ef4444"
    elif val <= 300:
        return "Very Unhealthy", "#a855f7"
    else:
        return "Hazardous", "#7f1d1d"

AQI_BANDS = [
    (50,  "Good",                     "#22c55e"),
    (100, "Moderate",                 "#f59e0b"),
    (150, "Unhealthy for Sensitive",  "#f97316"),
    (200, "Unhealthy",                "#ef4444"),
    (300, "Very Unhealthy",           "#a855f7"),
    (500, "Hazardous",                "#7f1d1d"),
]

# ── Load & cache data ────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), "16_air_quality_prediction.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["month"]      = df["date"].dt.month
    df["day_of_year"]= df["date"].dt.dayofyear
    df["month_name"] = df["date"].dt.strftime("%b")
    return df

# ── Train / cache model ──────────────────────────────────────────────────────────
MODEL_OPTIONS = {
    "Random Forest":       RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, random_state=42),
    "Ridge Regression":    Ridge(alpha=1.0),
}
FEATURE_COLS = ["pm2.5", "pm10", "temperature", "month", "day_of_year"]

@st.cache_resource
def train_model(city: str, model_name: str, _df: pd.DataFrame):
    city_df = _df[_df["location"] == city].copy()
    X = city_df[FEATURE_COLS]
    y = city_df["predicted_aqi"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = MODEL_OPTIONS[model_name].__class__(**MODEL_OPTIONS[model_name].get_params())
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "mae":  mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2":   r2_score(y_test, y_pred),
        "y_test": y_test.values,
        "y_pred": y_pred,
    }
    return model, metrics

# ── Load data ────────────────────────────────────────────────────────────────────
df = load_data()
all_cities = sorted(df["location"].unique().tolist())

# ── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌫️ Air Quality Predictor")
    st.markdown("Predict AQI for any city using environmental sensor data.")
    st.markdown("---")

    st.subheader("🏙️ City & Model")
    selected_city = st.selectbox("Select City", all_cities, index=0)
    selected_model = st.selectbox("ML Model", list(MODEL_OPTIONS.keys()), index=0)

    st.markdown("---")
    st.subheader("🔬 Sensor Inputs")

    city_df = df[df["location"] == selected_city]
    pm25_min,  pm25_max  = float(city_df["pm2.5"].min()),  float(city_df["pm2.5"].max())
    pm10_min,  pm10_max  = float(city_df["pm10"].min()),   float(city_df["pm10"].max())
    temp_min,  temp_max  = float(city_df["temperature"].min()), float(city_df["temperature"].max())

    input_pm25  = st.slider("PM2.5 (µg/m³)",  min_value=round(pm25_min, 1),
                            max_value=round(pm25_max, 1),
                            value=round(city_df["pm2.5"].mean(), 1), step=0.1)
    input_pm10  = st.slider("PM10 (µg/m³)",   min_value=round(pm10_min, 1),
                            max_value=round(pm10_max, 1),
                            value=round(city_df["pm10"].mean(), 1), step=0.1)
    input_temp  = st.slider("Temperature (°C)", min_value=round(temp_min, 1),
                            max_value=round(temp_max, 1),
                            value=round(city_df["temperature"].mean(), 1), step=0.1)
    input_month = st.slider("Month", min_value=1, max_value=12, value=6)
    input_doy   = st.slider("Day of Year", min_value=1, max_value=365, value=180)

    st.markdown("---")
    predict_btn = st.button("🔮 Predict AQI", use_container_width=True, type="primary")

# ── Train model ──────────────────────────────────────────────────────────────────
model, metrics = train_model(selected_city, selected_model, df)

# ── Main layout ──────────────────────────────────────────────────────────────────
st.title("🌫️ Air Quality Index (AQI) Prediction Dashboard")
st.markdown(
    f"**{selected_model}** trained on **{selected_city}** · "
    f"{len(city_df)} daily records · 2023"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 City Overview",
    "🤖 Model Performance",
    "🔮 Prediction",
    "🏙️ City Comparison",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — City Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader(f"📍 {selected_city} — Historical AQI Overview")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Avg AQI",      f"{city_df['predicted_aqi'].mean():.1f}")
    k2.metric("Min AQI",      f"{city_df['predicted_aqi'].min():.1f}")
    k3.metric("Max AQI",      f"{city_df['predicted_aqi'].max():.1f}")
    k4.metric("Avg PM2.5",    f"{city_df['pm2.5'].mean():.1f} µg/m³")
    k5.metric("Avg Temp",     f"{city_df['temperature'].mean():.1f} °C")

    st.markdown("---")

    # AQI category breakdown
    city_df = city_df.copy()
    city_df["aqi_cat"] = city_df["predicted_aqi"].apply(lambda v: aqi_category(v)[0])
    cat_counts = city_df["aqi_cat"].value_counts()

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("**Daily AQI Time Series — 2023**")
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.fill_between(city_df["date"], city_df["predicted_aqi"],
                        alpha=0.25, color="#3b82d4")
        ax.plot(city_df["date"], city_df["predicted_aqi"],
                color="#3b82d4", linewidth=1.2)
        # AQI band lines
        band_vals = [50, 100, 150, 200]
        band_cols = ["#22c55e", "#f59e0b", "#f97316", "#ef4444"]
        band_lbls = ["Good (50)", "Moderate (100)", "USG (150)", "Unhealthy (200)"]
        for bv, bc, bl in zip(band_vals, band_cols, band_lbls):
            ax.axhline(bv, color=bc, linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_xlabel("Date"); ax.set_ylabel("AQI")
        ax.set_title(f"{selected_city} — Daily AQI 2023")
        plt.xticks(rotation=30, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with c2:
        st.markdown("**AQI Category Breakdown**")
        cat_order = ["Good", "Moderate", "Unhealthy for Sensitive",
                     "Unhealthy", "Very Unhealthy", "Hazardous"]
        cat_colors_map = {c: col for _, c, col in AQI_BANDS}
        present = [c for c in cat_order if c in cat_counts.index]
        fig, ax = plt.subplots(figsize=(4, 3.5))
        bars = ax.barh(present,
                       [cat_counts.get(c, 0) for c in present],
                       color=[cat_colors_map[c] for c in present])
        ax.set_xlabel("Days")
        ax.set_title("AQI Categories")
        for bar in bars:
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    str(int(bar.get_width())), va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Monthly Average AQI**")
        monthly = city_df.groupby("month")["predicted_aqi"].mean()
        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bar_colors = [aqi_category(v)[1] for v in monthly.values]
        ax.bar([month_names[m-1] for m in monthly.index], monthly.values,
               color=bar_colors, edgecolor="white")
        ax.set_ylabel("Avg AQI"); ax.set_xlabel("Month")
        ax.set_title(f"{selected_city} — Monthly Avg AQI")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with c4:
        st.markdown("**PM2.5 vs PM10 Scatter**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sc = ax.scatter(city_df["pm2.5"], city_df["pm10"],
                        c=city_df["predicted_aqi"], cmap="RdYlGn_r",
                        alpha=0.7, s=20)
        plt.colorbar(sc, ax=ax, label="AQI")
        ax.set_xlabel("PM2.5 (µg/m³)"); ax.set_ylabel("PM10 (µg/m³)")
        ax.set_title("PM2.5 vs PM10 (colour = AQI)")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    st.markdown("**Raw Data Preview**")
    show_df = city_df[["date","location","pm2.5","pm10","temperature","predicted_aqi"]].copy()
    show_df.columns = ["Date","City","PM2.5","PM10","Temp (°C)","AQI"]
    st.dataframe(show_df, use_container_width=True, height=280)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader(f"🤖 {selected_model} — Performance on {selected_city}")

    m1, m2, m3 = st.columns(3)
    m1.metric("📉 MAE",  f"{metrics['mae']:.3f} pts")
    m2.metric("📐 RMSE", f"{metrics['rmse']:.3f} pts")
    m3.metric("📈 R²",   f"{metrics['r2']:.4f}")

    st.progress(min(metrics["r2"], 1.0),
                text=f"Model explains {metrics['r2']*100:.1f}% of AQI variance")

    st.markdown("---")
    p1, p2 = st.columns(2)

    with p1:
        st.markdown("**Actual vs Predicted AQI**")
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(metrics["y_test"], metrics["y_pred"],
                   alpha=0.55, s=22, color="#3b82d4")
        mn = min(metrics["y_test"].min(), metrics["y_pred"].min()) - 2
        mx = max(metrics["y_test"].max(), metrics["y_pred"].max()) + 2
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.2, label="Perfect")
        ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
        ax.set_title("Actual vs Predicted")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with p2:
        st.markdown("**Residuals Distribution**")
        residuals = metrics["y_test"] - metrics["y_pred"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(residuals, bins=25, color="#7c5cd8", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="red", linestyle="--", linewidth=1.2)
        ax.set_xlabel("Residual (Actual − Predicted)")
        ax.set_ylabel("Count")
        ax.set_title("Residuals Distribution")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    st.markdown("---")

    # Feature importance (only for tree-based models)
    if hasattr(model, "feature_importances_"):
        st.markdown("**Feature Importance**")
        fi = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3))
        bar_c = ["#3b82d4" if f in ["pm2.5","pm10","temperature"]
                 else "#7c5cd8" for f in fi.index]
        ax.barh(fi.index, fi.values, color=bar_c)
        ax.set_xlabel("Importance Score")
        ax.set_title(f"Feature Importance — {selected_model}")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)
    else:
        st.markdown("**Feature Coefficients (Ridge)**")
        coefs = pd.Series(np.abs(model.coef_), index=FEATURE_COLS).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(coefs.index, coefs.values, color="#3b82d4")
        ax.set_xlabel("|Coefficient|")
        ax.set_title("Ridge — Feature Coefficients (absolute)")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    st.markdown("**Model Comparison Across All Cities**")
    comp_rows = []
    for city in all_cities:
        for mname in MODEL_OPTIONS:
            m, met = train_model(city, mname, df)
            comp_rows.append({
                "City": city, "Model": mname,
                "MAE": round(met["mae"], 3),
                "RMSE": round(met["rmse"], 3),
                "R²": round(met["r2"], 4),
            })
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(
        comp_df.style.background_gradient(subset=["R²"], cmap="Blues")
                     .background_gradient(subset=["MAE","RMSE"], cmap="Reds_r"),
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Live Prediction
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("🔮 Live AQI Prediction")
    st.markdown("Adjust the sensor sliders in the **sidebar** and click **Predict AQI**.")

    # Input summary
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("City",          selected_city)
    s2.metric("PM2.5 (µg/m³)", input_pm25)
    s3.metric("PM10 (µg/m³)",  input_pm10)
    s4.metric("Temp (°C)",     input_temp)
    s5.metric("Month",         input_month)

    st.markdown("---")

    if predict_btn:
        X_in = pd.DataFrame([[input_pm25, input_pm10, input_temp,
                               input_month, input_doy]],
                            columns=FEATURE_COLS)
        pred_aqi = model.predict(X_in)[0]
        cat_label, cat_color = aqi_category(pred_aqi)

        # Result banner
        result_col = st.columns([1, 2, 1])[1]
        with result_col:
            st.markdown(
                f"<div style='background:{cat_color};padding:22px;border-radius:12px;"
                f"text-align:center;'>"
                f"<span style='font-size:2.2rem;font-weight:800;color:white;'>"
                f"AQI: {pred_aqi:.1f}</span><br>"
                f"<span style='font-size:1.2rem;color:white;font-weight:600;'>"
                f"{cat_label}</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        r1, r2 = st.columns(2)

        with r1:
            st.markdown("**AQI Gauge**")
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.set_xlim(0, 500); ax.set_ylim(-0.5, 1)
            ax.axis("off")
            # Draw colour bands
            prev = 0
            for lim, lbl, col in AQI_BANDS:
                ax.barh(0, min(lim, 500) - prev, left=prev,
                        height=0.5, color=col, alpha=0.85)
                ax.text(prev + (min(lim, 500) - prev) / 2, 0.4,
                        lbl.split(" ")[0], ha="center", fontsize=7, color="white",
                        fontweight="bold")
                prev = min(lim, 500)
            # Needle
            ax.axvline(pred_aqi, color="black", linewidth=3, ymin=0, ymax=0.8)
            ax.scatter([pred_aqi], [0.25], color="black", s=120, zorder=5)
            ax.text(pred_aqi, 0.65, f"{pred_aqi:.1f}", ha="center",
                    fontsize=11, fontweight="bold", color="black")
            ax.set_title(f"{selected_city} — Predicted AQI", fontsize=12, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        with r2:
            st.markdown("**How This Compares to Historical Data**")
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.hist(city_df["predicted_aqi"], bins=25, color="#e5e7eb",
                    edgecolor="white", label="Historical AQI")
            ax.axvline(pred_aqi, color=cat_color, linewidth=2.5,
                       linestyle="--", label=f"Prediction: {pred_aqi:.1f}")
            ax.set_xlabel("AQI"); ax.set_ylabel("Days")
            ax.set_title("Prediction vs Historical Distribution")
            ax.legend(fontsize=9)
            plt.tight_layout()
            st.pyplot(fig); plt.close(fig)

        pct = (city_df["predicted_aqi"] < pred_aqi).mean() * 100
        st.info(
            f"📊 This AQI of **{pred_aqi:.1f}** is higher than "
            f"**{pct:.1f}%** of all historical readings in {selected_city}."
        )

        # AQI Scale reference
        st.markdown("---")
        st.markdown("#### 📋 AQI Reference Scale")
        cols = st.columns(len(AQI_BANDS))
        for col, (lim, lbl, col_hex) in zip(cols, AQI_BANDS):
            prev_lim = 0 if lim == 50 else [b[0] for b in AQI_BANDS if b[0] < lim][-1]
            col.markdown(
                f"<div style='background:{col_hex};padding:10px;border-radius:8px;"
                f"text-align:center;'>"
                f"<span style='color:white;font-weight:700;font-size:0.85rem;'>{lbl}</span><br>"
                f"<span style='color:white;font-size:0.75rem;'>{prev_lim+1}–{lim}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Recommendations
        st.markdown("---")
        st.markdown("#### 💡 Health Recommendations")
        recs = {
            "Good": [
                "✅ Air quality is satisfactory — outdoor activities are safe for everyone.",
                "🌿 Great day for outdoor exercise, sports, or a walk in the park.",
            ],
            "Moderate": [
                "⚠️ Air quality is acceptable — unusually sensitive people should consider limiting prolonged outdoor exertion.",
                "😷 People with respiratory conditions should monitor symptoms.",
            ],
            "Unhealthy for Sensitive": [
                "🚨 Sensitive groups (children, elderly, asthma patients) should reduce outdoor activities.",
                "🏠 Consider keeping windows closed and using air purifiers indoors.",
            ],
            "Unhealthy": [
                "🔴 Everyone should reduce prolonged outdoor exertion.",
                "😷 Wear N95/KN95 masks if going outdoors.",
                "🏠 Stay indoors with air purifiers running.",
            ],
            "Very Unhealthy": [
                "🚨 Health alert! Avoid all outdoor activities.",
                "🏥 Sensitive groups should stay indoors completely.",
                "😷 High-quality masks mandatory if outdoor exposure is unavoidable.",
            ],
            "Hazardous": [
                "☠️ Emergency conditions — everyone should avoid any outdoor exposure.",
                "🏥 Seek medical attention if experiencing breathing difficulty.",
                "🚪 Seal doors/windows; use HEPA air purifiers indoors.",
            ],
        }
        for rec in recs.get(cat_label, []):
            st.markdown(f"- {rec}")

    else:
        st.info("👈 Adjust sensor inputs in the sidebar and click **🔮 Predict AQI**.")

        st.markdown("#### AQI Scale Reference")
        cols = st.columns(len(AQI_BANDS))
        for col, (lim, lbl, col_hex) in zip(cols, AQI_BANDS):
            prev_lim = 0 if lim == 50 else [b[0] for b in AQI_BANDS if b[0] < lim][-1]
            col.markdown(
                f"<div style='background:{col_hex};padding:10px;border-radius:8px;"
                f"text-align:center;'>"
                f"<span style='color:white;font-weight:700;font-size:0.85rem;'>{lbl}</span><br>"
                f"<span style='color:white;font-size:0.75rem;'>{prev_lim+1}–{lim}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — City Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🏙️ City-by-City Comparison")

    # KPI comparison table
    comp_city_rows = []
    for city in all_cities:
        cdf = df[df["location"] == city]
        comp_city_rows.append({
            "City":        city,
            "Avg AQI":     round(cdf["predicted_aqi"].mean(), 2),
            "Min AQI":     round(cdf["predicted_aqi"].min(), 2),
            "Max AQI":     round(cdf["predicted_aqi"].max(), 2),
            "Avg PM2.5":   round(cdf["pm2.5"].mean(), 2),
            "Avg PM10":    round(cdf["pm10"].mean(), 2),
            "Avg Temp °C": round(cdf["temperature"].mean(), 2),
        })
    kpi_df = pd.DataFrame(comp_city_rows).set_index("City")
    st.dataframe(
        kpi_df.style.background_gradient(subset=["Avg AQI"], cmap="RdYlGn_r")
                    .background_gradient(subset=["Avg PM2.5","Avg PM10"], cmap="Reds"),
        use_container_width=True,
    )

    st.markdown("---")
    cc1, cc2 = st.columns(2)

    with cc1:
        st.markdown("**All Cities — AQI Time Series**")
        fig, ax = plt.subplots(figsize=(7, 4))
        palette = ["#3b82d4", "#ef4444", "#22c55e", "#f59e0b"]
        for city, color in zip(all_cities, palette):
            cdf = df[df["location"] == city]
            cdf_smooth = cdf.set_index("date")["predicted_aqi"].rolling(14).mean()
            ax.plot(cdf_smooth.index, cdf_smooth.values,
                    label=city, color=color, linewidth=1.5)
        ax.set_xlabel("Date"); ax.set_ylabel("AQI (14-day rolling avg)")
        ax.set_title("AQI Trend — All Cities 2023")
        ax.legend(fontsize=9)
        plt.xticks(rotation=30, fontsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with cc2:
        st.markdown("**Monthly Avg AQI — All Cities**")
        fig, ax = plt.subplots(figsize=(7, 4))
        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        x = np.arange(12)
        width = 0.2
        palette = ["#3b82d4", "#ef4444", "#22c55e", "#f59e0b"]
        for i, (city, color) in enumerate(zip(all_cities, palette)):
            monthly = df[df["location"]==city].groupby("month")["predicted_aqi"].mean()
            ax.bar(x + i * width, monthly.values, width, label=city, color=color, alpha=0.85)
        ax.set_xticks(x + width * 1.5); ax.set_xticklabels(month_names, fontsize=8)
        ax.set_ylabel("Avg AQI"); ax.set_title("Monthly AQI per City")
        ax.legend(fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    cc3, cc4 = st.columns(2)

    with cc3:
        st.markdown("**Average PM2.5 by City**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        avg_pm25 = df.groupby("location")["pm2.5"].mean().reindex(all_cities)
        bars = ax.bar(avg_pm25.index, avg_pm25.values,
                      color=["#3b82d4","#ef4444","#22c55e","#f59e0b"])
        ax.set_ylabel("Avg PM2.5 (µg/m³)"); ax.set_title("Average PM2.5")
        ax.axhline(12, color="gray", linestyle="--", linewidth=1,
                   label="WHO Guideline (12)")
        ax.legend(fontsize=8)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f"{bar.get_height():.1f}", ha="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    with cc4:
        st.markdown("**AQI Box Plot by City**")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        data_by_city = [df[df["location"]==c]["predicted_aqi"].values for c in all_cities]
        bp = ax.boxplot(data_by_city, tick_labels=all_cities, patch_artist=True,
                        medianprops={"color":"black","linewidth":2})
        for patch, color in zip(bp["boxes"],
                                ["#3b82d4","#ef4444","#22c55e","#f59e0b"]):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        ax.set_ylabel("AQI"); ax.set_title("AQI Distribution by City")
        plt.tight_layout()
        st.pyplot(fig); plt.close(fig)

    st.markdown("---")
    st.markdown("**Correlation Heatmap — All Cities Combined**")
    fig, ax = plt.subplots(figsize=(6, 4))
    corr = df[["pm2.5","pm10","temperature","predicted_aqi","month","day_of_year"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, annot_kws={"size": 9})
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    st.pyplot(fig); plt.close(fig)
