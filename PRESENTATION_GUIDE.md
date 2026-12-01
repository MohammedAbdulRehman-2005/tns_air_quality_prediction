# Presentation & Code Explanation Guide for Judges
**Project**: AirQuality Intelligence — AQI Prediction Using Environmental Data  
**Program**: TNS Training Program

---

## 1. Quick Project Summary (Elevator Pitch for Judges)
> "In this project, I developed an intermediate-level Machine Learning system that predicts the Air Quality Index (**AQI**) across Indian cities—including detailed coverage of **Hyderabad**—using historical environmental monitoring observations (235,785 records from 2022 to 2025).  
> 
> Key highlights of my implementation:
> 1. **Zero Data Leakage**: I strictly excluded `air_quality_status` because it is directly derived from AQI.
> 2. **Realistic Time-Based Evaluation**: Instead of a random split, I used a **chronological split** (past data for training, recent unseen data for testing).
> 3. **Algorithm Comparison**: I trained and compared **5 Scikit-Learn regressors** within automated preprocessing pipelines.
> 4. **Winning Model**: **Gradient Boosting Regressor** emerged as the winner with the lowest Mean Absolute Error (**MAE = 36.14**).
> 5. **Interactive Demonstration**: I built a streamlined **Streamlit web application** that lets users test any city, date, and pollutant condition in real time."

---

## 2. File Structure (Clean & Simplified)
```text
tns_air_quality_prediction/
│
├── aqi.csv                 # Dataset (235,785 records)
├── model.py                # Main ML script: 9 clearly commented steps
├── app.py                  # Streamlit web app with 4 simple views
├── requirements.txt        # Dependencies (pandas, scikit-learn, streamlit, etc.)
│
├── run_app.bat             # 1-Click launcher for Streamlit web app
├── run_model.bat           # 1-Click launcher to run the model training
│
├── models/                 # Saved best model (.joblib) & metadata (.json)
│   ├── best_aqi_pipeline.joblib
│   └── model_metadata.json
│
└── reports/                # Visual charts (EDA) & comparison table
    ├── eda_1_aqi_distribution.png
    ├── eda_2_category_distribution.png
    ├── eda_3_top10_cities_aqi.png
    ├── eda_4_aqi_trend_over_time.png
    ├── eda_5_hyderabad_aqi_trend.png
    ├── eda_6_aqi_by_pollutant.png
    └── model_comparison.csv
```

---

## 3. Step-by-Step Code Walkthrough (`model.py`)
When explaining `model.py` to the judges, follow these 9 steps:

| Step | Function | What to say to the judges |
|---|---|---|
| **Step 1: Load Data** | `load_data()` | *"I load `aqi.csv` using Pandas, check missing values and duplicates, and properly parse the `DD-MM-YYYY` date column."* |
| **Step 2: Clean Data** | `clean_data()` | *"I drop 100% empty columns (like `note`) and constant columns (like `unit`), and validate that AQI values lie within the realistic 0–500 range."* |
| **Step 3: EDA** | `create_eda_visualizations()` | *"I generate 6 Matplotlib/Seaborn charts saved directly into `reports/`, including seasonal trends and a specific time series for Hyderabad."* |
| **Step 4: Feature Engineering** | `engineer_features()` | *"I extract `year`, `month`, `day`, `day_of_week`, and `day_of_year` to capture temporal patterns. Crucially, I exclude `air_quality_status` to prevent target leakage."* |
| **Step 5: Train/Test Split** | `split_data()` | *"I use a chronological split (earlier 80% for train, latest 20% for test) to accurately reflect real-world forecasting where future data is unseen."* |
| **Step 6: Preprocessor** | `build_preprocessor()` | *"I wrap everything in a Scikit-Learn `ColumnTransformer` (StandardScaler for numbers, OneHotEncoder with `handle_unknown='ignore'` for text)."* |
| **Step 7: Train & Evaluate** | `train_and_evaluate()` | *"I train and compare 5 algorithms: Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and Extra Trees, evaluating MAE, MSE, RMSE, and R²."* |
| **Step 8: Save Artifacts** | `save_artifacts()` | *"I serialize the winning pipeline using `joblib` into `models/` and save the comparison table to `reports/`."* |
| **Step 9: Prediction Test** | `predict_aqi()` | *"I verify the pipeline with a sample input for Hyderabad and map the numerical output to official CPCB health categories (Good to Severe)."* |

---

## 4. Key Questions Judges May Ask & How to Answer

### Q1: "Why did you choose Gradient Boosting as your winning model?"
> **Answer**:  
> *"Because on our unseen chronological test holdout, Gradient Boosting achieved the lowest Mean Absolute Error (**MAE of 36.14**), lowest RMSE (**47.77**), and the highest variance explained (**R² of 0.4651**). Ensembles of shallow decision trees handle non-linear geographical and seasonal patterns much better than linear models without overfitting."*

### Q2: "What is target leakage and how did you prevent it?"
> **Answer**:  
> *"Target leakage occurs when an input feature contains direct knowledge of the target variable. In our dataset, `air_quality_status` (Good, Satisfactory, Moderate, etc.) is derived directly from `aqi_value`. If we included it as a feature, the model would cheat during training and fail in production. I explicitly excluded it from the training feature set."*

### Q3: "Why did you use a chronological split instead of `train_test_split(random_state=42)`?"
> **Answer**:  
> *"Air quality data is time-dependent. In a random split, future days are mixed into the training set, allowing the model to peek into future weather trends. A chronological split ensures the model is trained strictly on historical observations (2022 to late 2024) and tested on subsequent unseen months (late 2024 to 2025)."*

### Q4: "Does this model forecast future pollution or estimate current AQI?"
> **Answer**:  
> *"This dataset records active monitoring station counts and dominant pollutant markers rather than continuous microgram chemical concentrations ($µg/m^3$). Therefore, this model is scientifically designed as an **AQI Estimation Model** that estimates AQI based on environmental, geographic, and seasonal markers."*

---

## 5. How to Run for the Judges

Open PowerShell in the project directory:
```powershell
d:
cd \tns_air_quality_prediction
```

- **To run the full model pipeline**:
  ```powershell
  .\run_model.bat
  ```
- **To launch the Streamlit web demo**:
  ```powershell
  .\run_app.bat
  ```
  *(Then open `http://localhost:8501` in your browser)*
