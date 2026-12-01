# AirQuality Intelligence — AQI Prediction Using Environmental Data

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.1-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-red.svg)
![License](https://img.shields.io/badge/Status-Complete-green.svg)

## 📌 Project Overview
**AirQuality Intelligence** is an end-to-end Machine Learning project developed for the **TNS Training Program**. It predicts the Air Quality Index (**AQI**) across Indian states and cities (including detailed coverage of **Hyderabad**) using historical environmental and monitoring observation records.

The primary objective is to implement a scientifically honest, leak-free **AQI Estimation Model** using Scikit-Learn regression algorithms, paired with an interactive **Streamlit** dashboard for real-time predictions, model benchmarking, and exploratory data analysis.

---

## 🗂️ Dataset Description
The dataset is located at `data/aqi.csv` (and root `aqi.csv`) and contains **235,785** real-world historical records from April 2022 to April 2025 across 32 Indian states and 291 monitored urban areas.

### Dataset Columns
| Column | Type | Description | Handling in Pipeline |
|---|---|---|---|
| `date` | String | Observation date (`DD-MM-YYYY`) | Parsed; used for temporal feature extraction & chronological split |
| `state` | Categorical | Indian State / UT | One-hot encoded (with unseen category tolerance) |
| `area` | Categorical | City / Urban monitoring zone (e.g., Hyderabad) | One-hot encoded |
| `number_of_monitoring_stations`| Numeric | Count of active recording stations | Imputed & Standardized |
| `prominent_pollutants` | Categorical | Dominant pollutant markers (PM2.5, PM10, etc.) | Cleaned, standardized, and one-hot encoded |
| `aqi_value` | Numeric | Numerical Air Quality Index (0 - 500) | **Target Variable (`y`)** |
| `air_quality_status` | Categorical | CPCB Category (Good, Moderate, etc.) | **Excluded from features** to avoid 100% target leakage |
| `unit` | Constant | Descriptive unit metadata | Dropped (contains no predictive signal) |
| `note` | Numeric / Null | Entirely empty field (`235,785` nulls) | Dropped during data cleaning |

> **⚠️ ML Quality Safeguard**: This dataset records environmental observations and prominent pollutant markers, not raw continuous microgram concentration measurements ($µg/m^3$). We formulate this task as an **AQI Estimation Model** and do not fabricate synthetic concentration data.

---

## 🏗️ Architecture & Pipeline (`model.py`)
The pipeline in `model.py` follows a rigorous 9-stage ML lifecycle:

```
[aqi.csv] 
   │
   ▼
[Stage 1: Dataset Loading] ──────► Missing value analysis, date parsing
   │
   ▼
[Stage 2: Cleaning] ────────────► Drop empty/constant cols, validate 0-500 AQI range
   │
   ▼
[Stage 3: EDA Visualizations] ──► Generate 6 high-res plots in reports/
   │
   ▼
[Stage 4: Feature Engineering] ─► Extract year, month, day, day_of_week, day_of_year
   │
   ▼
[Stage 5: Chronological Split] ─► 80% Train (2022-04 to 2024-10) | 20% Test (2024-10 to 2025-04)
   │
   ▼
[Stage 6 & 7: Model Benchmarking]
   ├─ 1. Linear Regression
   ├─ 2. Decision Tree Regressor
   ├─ 3. Random Forest Regressor
   ├─ 4. Gradient Boosting Regressor  <-- Selected Best (Lowest MAE)
   └─ 5. Extra Trees Regressor
   │
   ▼
[Stage 8: Persistence] ─────────► models/best_aqi_pipeline.joblib & metadata.json
   │
   ▼
[Stage 9: Prediction Test] ─────► Inference function & standard AQI category mapping
```

### Preprocessing & Leakage Prevention
- **Chronological Split**: Time series data is split strictly chronologically (latest 20% reserved for testing) to evaluate real-world generalizability.
- **Scikit-Learn `ColumnTransformer`**: Scaling (`StandardScaler`) and encoding (`OneHotEncoder(handle_unknown='ignore')`) are fitted **only** on the training partition.
- **Target Leakage Prevention**: Derived labels (`air_quality_status`) and the target variable itself are strictly isolated from inputs.

---

## 📊 Model Evaluation & Benchmarking Results
All five models were trained and evaluated on the exact same unseen chronological test partition (47,157 records):

| Model | MAE (Mean Absolute Error) | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| **Gradient Boosting** 🏆 | **36.137** | **2282.164** | **47.772** | **0.4651** |
| Extra Trees | 36.783 | 2539.525 | 50.394 | 0.4048 |
| Random Forest | 38.002 | 2687.103 | 51.837 | 0.3702 |
| Decision Tree | 39.765 | 3003.422 | 54.803 | 0.2961 |
| Linear Regression | 42.505 | 3136.544 | 56.005 | 0.2649 |

*Winning Criterion: Lowest Mean Absolute Error (MAE) on the chronological test holdout.*

---

## 🏷️ AQI Category Mapping Table
Predicted numerical AQI is mapped post-inference to official CPCB health categories:

| Category | Range | Color Code | Health Implication |
|---|:---:|:---:|---|
| **Good** | 0 – 50 | `#28a745` (Green) | Minimal health impact; ideal air quality. |
| **Satisfactory** | 51 – 100 | `#7cb342` (Light Green) | Minor breathing discomfort to sensitive people. |
| **Moderate** | 101 – 200 | `#fbc02d` (Yellow) | Breathing discomfort for sensitive lungs, asthma, and heart patients. |
| **Poor** | 201 – 300 | `#f57c00` (Orange) | Breathing discomfort to most people on prolonged exposure. |
| **Very Poor** | 301 – 400 | `#d32f2f` (Red) | Respiratory illness on prolonged exposure. |
| **Severe** | 401 – 500 | `#880e4f` (Maroon) | Serious health impacts even on healthy populations. |

---

## 📈 Generated Visualizations (`reports/`)
1. **`eda_1_aqi_distribution.png`**: Overall distribution of AQI values with mean and median indicators.
2. **`eda_2_category_distribution.png`**: Frequency breakdown across official AQI categories.
3. **`eda_3_top10_cities_aqi.png`**: Top 10 cities with highest average AQI (min. 30 observations).
4. **`eda_4_aqi_trend_over_time.png`**: Monthly national mean & median AQI trajectory (2022 - 2025).
5. **`eda_5_hyderabad_aqi_trend.png`**: Dedicated retrospective time series for Hyderabad monitoring stations.
6. **`eda_6_aqi_by_pollutant.png`**: AQI distribution boxplots grouped by top prominent pollutants.

---

## 💻 Streamlit Web Application (`app.py`)
The web application provides an interactive interface with 4 dedicated views:
- **📊 Dashboard**: High-level KPIs, total records, winning model metrics, and AQI reference guide.
- **🎯 AQI Prediction**: Dynamic controls for Date, State, City/Area, Active Stations, and Prominent Pollutants with instantaneous categorical color gauge and health advisories.
- **📈 Model Comparison**: Full evaluation benchmark table and side-by-side MAE/RMSE/R² bar charts.
- **🔍 Data Analysis (EDA)**: Interactive gallery displaying all 6 high-resolution exploratory figures.

---

## 🚀 Execution Instructions (VS Code / Terminal)

### 1. Clone or Open Workspace
Open the project directory in VS Code or your terminal:
```bash
cd d:\tns_air_quality_prediction
```

### 2. Set Up Virtual Environment & Dependencies
Create and activate a virtual environment, then install requirements:

**On Windows (PowerShell / Command Prompt):**
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**On Linux / macOS / WSL:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Execution Instructions (Pure Windows Terminal)

You do **not** need Linux or WSL. You can run everything directly from the standard Windows terminal or Command Prompt.

### Option 1: Standard Python Commands
Open your terminal in `D:\tns_air_quality_prediction`:

1. **Activate the environment**:
   ```cmd
   .\.venv\Scripts\activate
   ```
2. **Run the ML pipeline**:
   ```cmd
   python model.py
   ```
3. **Run the Streamlit web demo**:
   ```cmd
   streamlit run app.py
   ```

---

### Option 2: 1-Click Batch Commands
From the project folder, simply type:
```cmd
.\run_model.bat
.\run_app.bat
```

---

## ⚠️ Limitations & Future Work
- **Feature Set Scope**: The dataset relies on categorical markers and station counts rather than continuous real-time weather readings (humidity, temperature, wind speed) or microgram concentrations.
- **Future Forecasting vs. Retrospective Estimation**: To forecast multi-day future AQI, exogenous weather forecasts and autoregressive lagged observations ($t-1, t-7$) can be introduced with strict temporal indexing.
