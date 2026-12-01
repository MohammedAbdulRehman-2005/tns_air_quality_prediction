"""
=============================================================================
Project: AirQuality Intelligence — Streamlit Web Demonstration
TNS Training Program Project
Author: Mohammed Abdul Rehman
=============================================================================
This interactive web app allows judges to:
  1. View high-level dataset & model performance KPIs (Dashboard)
  2. Simply select a Date and City to estimate AQI (AQI Prediction)
  3. Compare all 5 Scikit-Learn regression models with charts (Model Comparison)
  4. Browse the 6 Exploratory Data Analysis (EDA) visualizations (Data Analysis)
=============================================================================
"""

import os
import json
import datetime
import pandas as pd
import streamlit as st
import joblib

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AirQuality Intelligence",
    page_icon="🌍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load Model & Dataset
# ---------------------------------------------------------------------------
@st.cache_resource
def load_trained_model():
    """Loads the best trained regression pipeline and metadata."""
    model_file = "models/best_aqi_pipeline.joblib"
    meta_file = "models/model_metadata.json"
    if os.path.exists(model_file) and os.path.exists(meta_file):
        pipeline = joblib.load(model_file)
        with open(meta_file, "r") as f:
            meta = json.load(f)
        return pipeline, meta
    return None, None


@st.cache_data
def load_data_and_summary():
    """Loads dataset and prepares smart defaults for each city."""
    csv_path = "aqi.csv" if os.path.exists("aqi.csv") else "data/aqi.csv"
    if not os.path.exists(csv_path):
        return None, None, None, None

    df = pd.read_csv(csv_path)

    # Clean states and areas
    df["state"] = df["state"].astype(str).str.strip().str.title()
    df["area"] = df["area"].astype(str).str.strip().str.title()

    states = sorted(df["state"].unique())

    # Map each state to its cities
    state_cities = {}
    for s in states:
        cities = sorted(df[df["state"] == s]["area"].unique())
        state_cities[s] = cities

    # Calculate smart defaults for each city (typical station count & top pollutant)
    city_defaults = {}
    for area_name, group in df.groupby("area"):
        avg_stations = round(group["number_of_monitoring_stations"].median(), 0)
        top_pollutant = group["prominent_pollutants"].mode()
        top_poll = top_pollutant.iloc[0] if len(top_pollutant) > 0 else "PM2.5,PM10"
        state_name = group["state"].iloc[0]
        city_defaults[area_name] = {
            "state": state_name,
            "stations": int(max(1, avg_stations)),
            "pollutant": top_poll.upper(),
        }

    summary = {
        "total_rows": len(df),
        "total_cities": df["area"].nunique(),
        "mean_aqi": round(df["aqi_value"].mean(), 1),
        "max_aqi": int(df["aqi_value"].max()),
    }
    return summary, states, state_cities, city_defaults


pipeline, metadata = load_trained_model()
summary, states_list, state_to_cities, city_defaults = load_data_and_summary()

# Standard AQI category lookup
def get_aqi_category_info(aqi):
    val = max(0.0, min(500.0, float(aqi)))
    if val <= 50:
        return "Good", "#28a745", "Air quality is satisfactory and poses little or no risk."
    elif val <= 100:
        return "Satisfactory", "#7cb342", "Acceptable air quality; minor breathing discomfort for sensitive individuals."
    elif val <= 200:
        return "Moderate", "#fbc02d", "Breathing discomfort to people with lungs, asthma, and heart diseases."
    elif val <= 300:
        return "Poor", "#f57c00", "Breathing discomfort to most people on prolonged exposure."
    elif val <= 400:
        return "Very Poor", "#d32f2f", "Respiratory illness on prolonged exposure; significant health hazard."
    else:
        return "Severe", "#880e4f", "Serious health impacts even on healthy individuals. Wear masks and stay indoors."


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🌿 Navigation")
menu = st.sidebar.radio(
    "Select View:",
    ["📊 Dashboard", "🎯 Simple AQI Prediction", "📈 Model Comparison", "🔍 Data Analysis (EDA)"],
    index=1,
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Project**: AirQuality Intelligence\n\n"
    "**TNS Training Program**\n\n"
    "**Trained on**: 235,785 historical records\n\n"
    "**Winning Model**: Gradient Boosting Regressor"
)


# ===========================================================================
# 1. DASHBOARD VIEW
# ===========================================================================
if menu == "📊 Dashboard":
    st.title("🌍 AirQuality Intelligence — Overview Dashboard")
    st.markdown("Machine learning system for estimating Air Quality Index (AQI) from historical environmental records.")

    if summary and metadata:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Observations", f"{summary['total_rows']:,}")
        c2.metric("Monitored Cities/Areas", f"{summary['total_cities']}")
        c3.metric("National Average AQI", f"{summary['mean_aqi']}")
        c4.metric("Best Model (Lowest MAE)", f"{metadata['best_model_name']}")

        st.markdown("---")

        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("📌 Project & Methodology Summary")
            st.markdown(
                f"""
                - **Target Variable**: `aqi_value` (Continuous numeric scale 0–500).
                - **Leakage Prevention**: Categorical target labels (`air_quality_status`) were strictly excluded.
                - **Chronological Split**: Earliest 80% used for training, latest 20% holdout for testing.
                - **Winning Algorithm**: **{metadata['best_model_name']}** achieved the lowest test error.
                - **Test MAE**: `{metadata['metrics']['MAE']:.2f}` (average points error).
                - **Test RMSE**: `{metadata['metrics']['RMSE']:.2f}`.
                - **Test R²**: `{metadata['metrics']['R2']:.4f}`.
                """
            )
            st.info(
                "💡 **Notice for Evaluators**: This model estimates AQI using calendar seasonality, location markers, "
                "and prominent pollutants. It is formulated as an estimation model, without assuming unrecorded microgram concentrations."
            )

        with col_right:
            st.subheader("🏷️ Official AQI Scale Reference")
            st.markdown(
                """
                - 🟢 **Good (0 - 50)**: Minimal impact.
                - 🍏 **Satisfactory (51 - 100)**: Minor breathing discomfort to sensitive people.
                - 🟡 **Moderate (101 - 200)**: Breathing discomfort with lung/heart diseases.
                - 🟠 **Poor (201 - 300)**: Breathing discomfort on prolonged exposure.
                - 🔴 **Very Poor (301 - 400)**: Respiratory illness on prolonged exposure.
                - 🟣 **Severe (401 - 500)**: Severe impact even on healthy people.
                """
            )
    else:
        st.warning("Model artifacts not found. Please run `python model.py` first.")


# ===========================================================================
# 2. SIMPLE AQI PREDICTION VIEW (REAL-TIME REACTIVE)
# ===========================================================================
elif menu == "🎯 Simple AQI Prediction":
    st.title("🎯 Instant AQI Prediction")
    st.markdown("Select any **City** or **Date** to instantly see the estimated Air Quality Index update in real time.")

    if pipeline is None:
        st.error("Trained model pipeline not found. Please run `python model.py` to train and save the model.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            all_cities = sorted(list(city_defaults.keys())) if city_defaults else ["Hyderabad"]
            default_city_idx = all_cities.index("Hyderabad") if "Hyderabad" in all_cities else 0
            selected_city = st.selectbox(
                "🏙️ Select City / Area:",
                options=all_cities,
                index=default_city_idx,
                key="pred_city"
            )

        # Retrieve automatic smart defaults for the selected city
        city_info = city_defaults.get(selected_city, {"state": "Telangana", "stations": 6, "pollutant": "PM2.5,PM10"})
        auto_state = city_info["state"]
        auto_stations = city_info["stations"]
        auto_pollutant = city_info["pollutant"]

        with col2:
            input_date = st.date_input(
                "📅 Observation Date:",
                value=datetime.date(2025, 5, 1),
                key="pred_date"
            )

        # Optional Advanced Parameters expander
        with st.expander("⚙️ Advanced Parameters (Auto-configured from Historical Sensor Data)", expanded=False):
            adv_c1, adv_c2, adv_c3 = st.columns(3)
            with adv_c1:
                selected_state = st.text_input("State:", value=auto_state, key=f"state_{selected_city}")
            with adv_c2:
                selected_stations = st.number_input(
                    "Active Monitoring Stations:",
                    min_value=1,
                    max_value=30,
                    value=auto_stations,
                    key=f"stations_{selected_city}"
                )
            with adv_c3:
                pollutants_list = ["PM2.5,PM10", "PM10", "PM2.5", "O3", "NO2", "SO2", "CO"]
                poll_idx = pollutants_list.index(auto_pollutant) if auto_pollutant in pollutants_list else 0
                selected_pollutant = st.selectbox(
                    "Dominant Pollutant Marker:",
                    options=pollutants_list,
                    index=poll_idx,
                    key=f"pollutant_{selected_city}"
                )

        # Live parameters indicator
        st.markdown(
            f"<div style='background-color:#1e293b; padding:10px 16px; border-radius:8px; font-size:13px; color:#94a3b8; margin: 12px 0;'>"
            f"📍 Location: <b style='color:#f8fafc;'>{selected_city}, {selected_state}</b> | "
            f"📡 Active Stations: <b style='color:#f8fafc;'>{selected_stations}</b> | "
            f"🧪 Main Pollutant: <b style='color:#f8fafc;'>{selected_pollutant}</b> | "
            f"📅 Date: <b style='color:#f8fafc;'>{input_date.strftime('%d-%b-%Y')}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Build feature DataFrame matching pipeline schema
        dt = pd.to_datetime(input_date)
        input_df = pd.DataFrame([{
            "year": dt.year,
            "month": dt.month,
            "day": dt.day,
            "day_of_week": dt.day_of_week,
            "day_of_year": dt.day_of_year,
            "number_of_monitoring_stations": float(selected_stations),
            "state": str(selected_state).strip().title(),
            "area": str(selected_city).strip().title(),
            "prominent_pollutants": str(selected_pollutant).strip().upper(),
        }])

        # Generate Real-Time Prediction instantly upon any change
        predicted_value = round(max(0.0, min(500.0, float(pipeline.predict(input_df)[0]))), 1)
        cat_name, cat_color, cat_advice = get_aqi_category_info(predicted_value)

        st.subheader("📋 Prediction Result")

        out_col1, out_col2 = st.columns([1, 2])

        with out_col1:
            st.markdown(
                f"""
                <div style='background-color:{cat_color}; padding:25px; border-radius:12px; text-align:center; color:white; box-shadow: 0 4px 6px rgba(0,0,0,0.1);'>
                    <h4 style='margin:0; text-transform:uppercase; letter-spacing:1px;'>Estimated AQI</h4>
                    <h1 style='font-size:55px; margin:10px 0; font-weight:800;'>{predicted_value}</h1>
                    <h3 style='margin:0; background:rgba(0,0,0,0.25); padding:6px 12px; border-radius:16px; display:inline-block;'>{cat_name}</h3>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with out_col2:
            st.markdown("### Health Advisory & Precautions")
            st.write(f"**Condition Assessment**: {cat_advice}")

            if predicted_value <= 50:
                st.success("Air quality is ideal. Safe for all outdoor activities!")
            elif predicted_value <= 100:
                st.info("Air quality is satisfactory. Sensitive individuals should monitor respiratory symptoms.")
            elif predicted_value <= 200:
                st.warning("Moderate air quality. People with asthma or lung conditions should limit intense exertion.")
            elif predicted_value <= 300:
                st.error("Poor air quality. Sensitive groups should stay indoors; public should wear masks outdoors.")
            else:
                st.error("Severe air alert. Use air purifiers and avoid outdoor exposure.")

            st.caption(
                f"Generated in real-time by: **{metadata.get('best_model_name', 'Gradient Boosting Regressor')}** | "
                f"Evaluation Benchmark MAE: ±{metadata['metrics']['MAE']:.2f} AQI points."
            )


# ===========================================================================
# 3. MODEL COMPARISON VIEW
# ===========================================================================
elif menu == "📈 Model Comparison":
    st.title("📈 Model Benchmarking & Performance Comparison")
    st.markdown("Comparison of all 5 Scikit-Learn regression models evaluated on the chronological test holdout.")

    comparison_path = "reports/model_comparison.csv"
    if os.path.exists(comparison_path):
        comp_df = pd.read_csv(comparison_path)

        st.subheader("🏆 Model Evaluation Table (Chronological Test Holdout)")
        st.dataframe(comp_df, use_container_width=True)

        st.markdown(
            f"**Evaluation Decision**: **{metadata.get('best_model_name', comp_df.iloc[0]['Model'])}** "
            f"was chosen as the winning model because it achieved the lowest **MAE (Mean Absolute Error)**."
        )

        st.markdown("---")
        chart1, chart2 = st.columns(2)

        with chart1:
            st.markdown("#### Mean Absolute Error (MAE) — Lower is Better")
            st.bar_chart(comp_df.set_index("Model")[["MAE"]], color="#E65100")

        with chart2:
            st.markdown("#### Root Mean Squared Error (RMSE) — Lower is Better")
            st.bar_chart(comp_df.set_index("Model")[["RMSE"]], color="#1565C0")

        st.markdown("#### R² Score (Variance Explained) — Higher is Better")
        st.bar_chart(comp_df.set_index("Model")[["R²"]], color="#2E7D32")

    else:
        st.warning("Comparison file `reports/model_comparison.csv` not found. Run `python model.py` to create it.")


# ===========================================================================
# 4. DATA ANALYSIS VIEW (EDA)
# ===========================================================================
elif menu == "🔍 Data Analysis (EDA)":
    st.title("🔍 Exploratory Data Analysis Gallery")
    st.markdown("Key patterns discovered in the 235,785 historical Indian air quality records.")

    charts = [
        ("reports/eda_1_aqi_distribution.png", "1. Overall AQI Distribution", "Histogram showing positive skew with a national median AQI of 92."),
        ("reports/eda_2_category_distribution.png", "2. AQI Category Counts", "Frequency of observations falling into Good, Satisfactory, Moderate, etc."),
        ("reports/eda_3_top10_cities_aqi.png", "3. Top 10 Cities by Average AQI", "Ranking of highest average AQI areas (minimum 30 observations)."),
        ("reports/eda_4_aqi_trend_over_time.png", "4. Monthly AQI Trend (2022-2025)", "Seasonal trajectory showing winter peaks and monsoon dips across India."),
        ("reports/eda_5_hyderabad_aqi_trend.png", "5. Hyderabad Specific AQI Trajectory", "Retrospective monthly average AQI specifically for Hyderabad monitoring stations."),
        ("reports/eda_6_aqi_by_pollutant.png", "6. AQI Distribution by Dominant Pollutant", "Boxplots showing particulate matter (PM2.5 and PM10) causing higher AQI spikes."),
    ]

    col_a, col_b = st.columns(2)

    for i, (path, title, desc) in enumerate(charts):
        target_col = col_a if i % 2 == 0 else col_b
        with target_col:
            st.subheader(title)
            if os.path.exists(path):
                st.image(path, caption=desc, use_container_width=True)
            else:
                st.info(f"Chart `{path}` not yet generated. Run `python model.py`.")
            st.markdown("---")
