"""
=============================================================================
Project: AirQuality Intelligence — AQI Prediction Using Environmental Data
TNS Training Program Project
Author: Mohammed Abdul Rehman
=============================================================================
This script implements an end-to-end, intermediate-level Machine Learning pipeline:
  Step 1: Load Dataset (inspect dimensions, missing values, datatypes)
  Step 2: Clean Data (remove empty/constant cols, validate AQI values 0-500)
  Step 3: Exploratory Data Analysis (EDA) (generate 6 key visualization charts)
  Step 4: Feature Engineering (extract date features, prevent target leakage)
  Step 5: Chronological Train-Test Split (80% past data for train, 20% recent for test)
  Step 6: Train 5 Regression Algorithms (Linear Reg, Decision Tree, Random Forest, Gradient Boosting, Extra Trees)
  Step 7: Evaluate Models (MAE, MSE, RMSE, R² comparison)
  Step 8: Save Best Model & Metadata (joblib model, comparison table, JSON summary)
  Step 9: Interactive Test Prediction (sample prediction for verification)
=============================================================================
"""

import os
import json
import pandas as pd
import numpy as np

# Visualization libraries (use 'Agg' backend to save figures without GUI windows)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn tools for pipeline and preprocessing
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 5 Regression Algorithms
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)

# ---------------------------------------------------------------------------
# Setup Output Folders
# ---------------------------------------------------------------------------
# We keep our outputs organized in two simple folders:
# - 'reports/' for charts and evaluation tables
# - 'models/' for the saved trained pipeline and metadata
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Standard CPCB (Central Pollution Control Board) AQI categories
AQI_CATEGORIES = [
    (0, 50, "Good", "#00E400"),
    (51, 100, "Satisfactory", "#92D050"),
    (101, 200, "Moderate", "#FFFF00"),
    (201, 300, "Poor", "#FF7E00"),
    (301, 400, "Very Poor", "#FF0000"),
    (401, 500, "Severe", "#7E0023"),
]


# ===========================================================================
# STEP 1: LOAD DATASET
# ===========================================================================
def load_data(file_path="aqi.csv"):
    """
    Loads dataset from CSV and prints initial exploratory overview.
    """
    print("\n" + "=" * 60)
    print("STEP 1: LOADING DATASET")
    print("=" * 60)

    # Check if file exists in current folder or data/ subfolder
    if not os.path.exists(file_path):
        if os.path.exists(os.path.join("data", file_path)):
            file_path = os.path.join("data", file_path)
        else:
            raise FileNotFoundError(f"Dataset file '{file_path}' not found!")

    df = pd.read_csv(file_path)

    # Display dataset dimensions (rows, columns)
    print(f"Dataset Shape: {df.shape[0]:,} rows and {df.shape[1]} columns")

    # Display columns and data types
    print("\nColumns & Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")

    # Display missing value counts
    print("\nMissing Values Count:")
    print(df.isnull().sum())

    # Display duplicate records count
    print(f"\nDuplicate Records Count: {df.duplicated().sum():,}")

    # Display first 3 sample rows
    print("\nFirst 3 Records:")
    print(df.head(3))

    # Parse date column (dayfirst=True because dates are in DD-MM-YYYY format)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    print(f"\nDate Range: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")

    return df


# ===========================================================================
# STEP 2: CLEAN DATA
# ===========================================================================
def clean_data(df):
    """
    Cleans raw data:
    1. Drops completely null columns (like 'note')
    2. Drops non-informative constant columns (like 'unit')
    3. Removes exact duplicate records
    4. Validates target AQI range (0 to 500)
    5. Standardizes text names (State, Area, Pollutants)
    """
    print("\n" + "=" * 60)
    print("STEP 2: CLEANING DATA")
    print("=" * 60)

    initial_count = len(df)
    clean_df = df.copy()

    # 1. Drop completely empty columns
    empty_cols = [c for c in clean_df.columns if clean_df[c].isnull().all()]
    if empty_cols:
        clean_df = clean_df.drop(columns=empty_cols)
        print(f"- Dropped 100% empty columns: {empty_cols}")

    # 2. Drop constant columns with only 1 unique value
    constant_cols = [c for c in clean_df.columns if clean_df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        clean_df = clean_df.drop(columns=constant_cols)
        print(f"- Dropped constant non-informative columns: {constant_cols}")

    # 3. Remove duplicate rows if any
    duplicates = clean_df.duplicated().sum()
    if duplicates > 0:
        clean_df = clean_df.drop_duplicates()
        print(f"- Removed {duplicates:,} duplicate rows.")

    # 4. Validate numerical AQI range (0 to 500)
    clean_df["aqi_value"] = pd.to_numeric(clean_df["aqi_value"], errors="coerce")
    clean_df = clean_df[(clean_df["aqi_value"] >= 0) & (clean_df["aqi_value"] <= 500)]

    # 5. Clean number of stations (at least 1 station)
    clean_df["number_of_monitoring_stations"] = pd.to_numeric(
        clean_df["number_of_monitoring_stations"], errors="coerce"
    ).fillna(1).clip(lower=1)

    # 6. Clean text columns (title case, strip whitespace)
    for col in ["state", "area"]:
        if col in clean_df.columns:
            clean_df[col] = clean_df[col].astype(str).str.strip().str.title()

    # Standardize pollutant names into uniform uppercase formats
    def clean_pollutant(p):
        if not p or str(p).lower() == "nan":
            return "Unknown"
        items = [x.strip().upper() for x in str(p).replace("/", ",").split(",") if x.strip()]
        return ",".join(sorted(list(set(items))))

    clean_df["prominent_pollutants"] = clean_df["prominent_pollutants"].apply(clean_pollutant)

    # Sort data chronologically by date
    clean_df = clean_df.sort_values("date").reset_index(drop=True)

    print(f"- Cleaned records retained: {len(clean_df):,} out of {initial_count:,} (100%)")
    return clean_df


# ===========================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
def create_eda_visualizations(df):
    """
    Creates and saves 6 key visual charts into reports/ directory:
    1. AQI Distribution Histogram
    2. AQI Category Breakdown
    3. Top 10 Cities by Average AQI
    4. National AQI Trend Over Time
    5. Hyderabad Specific AQI Trajectory
    6. AQI Distribution by Prominent Pollutant
    """
    print("\n" + "=" * 60)
    print("STEP 3: GENERATING EDA CHARTS IN reports/")
    print("=" * 60)
    sns.set_theme(style="whitegrid")

    # 1. AQI Distribution Histogram
    plt.figure(figsize=(8, 4.5))
    sns.histplot(df["aqi_value"], bins=40, kde=True, color="#1976D2")
    plt.axvline(df["aqi_value"].mean(), color="red", linestyle="--", label=f"Mean AQI ({df['aqi_value'].mean():.1f})")
    plt.title("AQI Value Distribution (Historical India)", fontsize=13, fontweight="bold")
    plt.xlabel("AQI Value")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/eda_1_aqi_distribution.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_1_aqi_distribution.png")

    # 2. AQI Category Breakdown
    def get_category_name(val):
        for low, high, cat, _ in AQI_CATEGORIES:
            if low <= val <= high:
                return cat
        return "Severe"

    cat_counts = df["aqi_value"].apply(get_category_name).value_counts()
    order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    colors = ["#00E400", "#92D050", "#E6D700", "#FF7E00", "#FF0000", "#7E0023"]

    plt.figure(figsize=(8, 4.5))
    sns.barplot(x=cat_counts.reindex(order).index, y=cat_counts.reindex(order).values, palette=colors)
    plt.title("Distribution of Air Quality Categories", fontsize=13, fontweight="bold")
    plt.xlabel("AQI Category")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("reports/eda_2_category_distribution.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_2_category_distribution.png")

    # 3. Top 10 Cities by Average AQI (min. 30 readings)
    top_cities = df.groupby("area")["aqi_value"].agg(["mean", "count"]).query("count >= 30")
    top_10 = top_cities.sort_values("mean", ascending=False).head(10)

    plt.figure(figsize=(9, 5))
    sns.barplot(x=top_10["mean"].values, y=top_10.index, palette="Reds_r")
    plt.title("Top 10 Cities with Highest Average AQI", fontsize=13, fontweight="bold")
    plt.xlabel("Mean AQI")
    plt.ylabel("City / Area")
    plt.tight_layout()
    plt.savefig("reports/eda_3_top10_cities_aqi.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_3_top10_cities_aqi.png")

    # 4. National AQI Trend Over Time (Monthly Mean)
    monthly_trend = df.set_index("date").resample("ME")["aqi_value"].mean().reset_index()
    plt.figure(figsize=(10, 4.5))
    plt.plot(monthly_trend["date"], monthly_trend["aqi_value"], marker="o", color="#D32F2F", linewidth=2)
    plt.title("National Monthly Average AQI Trend (2022 - 2025)", fontsize=13, fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Average AQI")
    plt.tight_layout()
    plt.savefig("reports/eda_4_aqi_trend_over_time.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_4_aqi_trend_over_time.png")

    # 5. Hyderabad Specific AQI Trajectory
    hyd_df = df[df["area"].str.lower().str.contains("hyderabad", na=False)]
    plt.figure(figsize=(10, 4.5))
    if len(hyd_df) > 0:
        hyd_monthly = hyd_df.set_index("date").resample("ME")["aqi_value"].mean().reset_index()
        plt.plot(hyd_monthly["date"], hyd_monthly["aqi_value"], marker="s", color="#388E3C", linewidth=2)
        plt.title(f"Hyderabad Monthly AQI Trend ({len(hyd_df):,} Observations)", fontsize=13, fontweight="bold")
    else:
        plt.text(0.5, 0.5, "No Hyderabad records found", ha="center")
    plt.xlabel("Date")
    plt.ylabel("Average AQI")
    plt.tight_layout()
    plt.savefig("reports/eda_5_hyderabad_aqi_trend.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_5_hyderabad_aqi_trend.png")

    # 6. AQI by Prominent Pollutant
    top_pollutants = df["prominent_pollutants"].value_counts().head(6).index
    poll_subset = df[df["prominent_pollutants"].isin(top_pollutants)]
    plt.figure(figsize=(9, 5))
    sns.boxplot(x="prominent_pollutants", y="aqi_value", data=poll_subset, palette="Set2")
    plt.title("AQI Distribution by Top Prominent Pollutants", fontsize=13, fontweight="bold")
    plt.xlabel("Prominent Pollutant")
    plt.ylabel("AQI Value")
    plt.tight_layout()
    plt.savefig("reports/eda_6_aqi_by_pollutant.png", dpi=200)
    plt.close()
    print("✔ Saved: reports/eda_6_aqi_by_pollutant.png")


# ===========================================================================
# STEP 4: FEATURE ENGINEERING
# ===========================================================================
def engineer_features(df):
    """
    Extracts time features from date and isolates prediction features.
    
    IMPORTANT ML RULE (No Target Leakage):
    - 'air_quality_status' is excluded because it is directly derived from AQI.
    - 'aqi_value' is the target to predict.
    """
    print("\n" + "=" * 60)
    print("STEP 4: FEATURE ENGINEERING")
    print("=" * 60)

    feat_df = df.copy()

    # Extract calendar features from date
    feat_df["year"] = feat_df["date"].dt.year
    feat_df["month"] = feat_df["date"].dt.month
    feat_df["day"] = feat_df["date"].dt.day
    feat_df["day_of_week"] = feat_df["date"].dt.day_of_week
    feat_df["day_of_year"] = feat_df["date"].dt.day_of_year

    feature_columns = [
        "year",
        "month",
        "day",
        "day_of_week",
        "day_of_year",
        "number_of_monitoring_stations",
        "state",
        "area",
        "prominent_pollutants",
    ]

    print("Selected Input Features:")
    for f in feature_columns:
        print(f"  ✔ {f}")

    print("\nTarget Variable: aqi_value")
    print("Excluded (To prevent Target Leakage): ['air_quality_status', 'unit', 'note']")

    return feat_df[["date"] + feature_columns + ["aqi_value"]]


# ===========================================================================
# STEP 5: CHRONOLOGICAL TRAIN/TEST SPLIT
# ===========================================================================
def split_data(df, test_ratio=0.20):
    """
    Splits data chronologically (earlier 80% for train, latest 20% for test).
    We never split randomly because real-world weather models test on future dates.
    """
    print("\n" + "=" * 60)
    print("STEP 5: CHRONOLOGICAL TRAIN/TEST SPLIT")
    print("=" * 60)

    # Ensure chronological order
    df_sorted = df.sort_values("date").reset_index(drop=True)
    split_index = int(len(df_sorted) * (1.0 - test_ratio))

    train_df = df_sorted.iloc[:split_index]
    test_df = df_sorted.iloc[split_index:]

    feature_cols = [c for c in df_sorted.columns if c not in ["date", "aqi_value"]]

    X_train = train_df[feature_cols]
    y_train = train_df["aqi_value"]

    X_test = test_df[feature_cols]
    y_test = test_df["aqi_value"]

    cutoff = df_sorted.loc[split_index, "date"].strftime('%Y-%m-%d')
    print(f"Training observations: {len(X_train):,} ({len(X_train)/len(df_sorted)*100:.0f}%) -> Until {cutoff}")
    print(f"Testing observations:  {len(X_test):,} ({len(X_test)/len(df_sorted)*100:.0f}%) -> From {cutoff} onward")

    return X_train, X_test, y_train, y_test, cutoff


# ===========================================================================
# STEP 6: PREPROCESSING PIPELINE BUILDER
# ===========================================================================
def build_preprocessor():
    """
    Builds a clean ColumnTransformer:
    - Numerical columns: Median Imputation + StandardScaler
    - Categorical columns: Simple Imputation + OneHotEncoder(handle_unknown='ignore')
    """
    numeric_cols = ["year", "month", "day", "day_of_week", "day_of_year", "number_of_monitoring_stations"]
    categorical_cols = ["state", "area", "prominent_pollutants"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )
    return preprocessor


# ===========================================================================
# STEP 7: TRAIN & EVALUATE 5 REGRESSION MODELS
# ===========================================================================
def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Trains and benchmarks 5 Scikit-Learn regressors:
    1. Linear Regression
    2. Decision Tree Regressor
    3. Random Forest Regressor
    4. Gradient Boosting Regressor
    5. Extra Trees Regressor
    
    Evaluates each on the unseen chronological test set using MAE, MSE, RMSE, and R².
    """
    print("\n" + "=" * 60)
    print("STEP 6 & 7: TRAINING & EVALUATING 5 REGRESSION ALGORITHMS")
    print("=" * 60)

    # To ensure training finishes within minutes on ~235k rows,
    # sample 75,000 rows for training (plenty for high statistical convergence)
    if len(X_train) > 75000:
        print(f"Subsampling {len(X_train):,} rows to 75,000 for fast, high-performance training...")
        train_sample = X_train.sample(n=75000, random_state=42)
        y_train_sample = y_train.loc[train_sample.index]
    else:
        train_sample = X_train
        y_train_sample = y_train

    # Define the 5 candidate models with clean hyperparameters
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=15, min_samples_split=20, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=60, max_depth=6, learning_rate=0.1, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=50, max_depth=15, n_jobs=-1, random_state=42),
    }

    trained_pipelines = {}
    metrics_list = []

    for name, model in models.items():
        print(f"-> Training {name}...")

        # Construct end-to-end pipeline (Preprocessing + Model)
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("regressor", model),
        ])

        # Fit model on training data
        pipe.fit(train_sample, y_train_sample)
        trained_pipelines[name] = pipe

        # Evaluate on the holdout test set
        y_pred = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        metrics_list.append({
            "Model": name,
            "MAE": round(float(mae), 3),
            "MSE": round(float(mse), 3),
            "RMSE": round(float(rmse), 3),
            "R²": round(float(r2), 4),
        })

    # Sort results by lowest MAE (primary metric)
    results_df = pd.DataFrame(metrics_list).sort_values(by="MAE", ascending=True).reset_index(drop=True)

    print("\n" + "=" * 60)
    print("MODEL BENCHMARK RESULTS (Test Set):")
    print("=" * 60)
    print(results_df.to_string(index=False))

    best_name = results_df.loc[0, "Model"]
    print(f"\n🏆 WINNING MODEL: {best_name} (Lowest MAE = {results_df.loc[0, 'MAE']})")

    return trained_pipelines, results_df, best_name


# ===========================================================================
# STEP 8: SAVE ARTIFACTS
# ===========================================================================
def save_artifacts(best_pipeline, results_df, best_model_name, cutoff_date):
    """
    Saves:
    1. Winning pipeline -> models/best_aqi_pipeline.joblib
    2. Comparison table -> reports/model_comparison.csv
    3. Metadata summary -> models/model_metadata.json
    """
    print("\n" + "=" * 60)
    print("STEP 8: SAVING TRAINED ARTIFACTS")
    print("=" * 60)

    # 1. Save winning pipeline
    model_path = "models/best_aqi_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"✔ Saved winning pipeline to: {model_path}")

    # 2. Save comparison table CSV
    csv_path = "reports/model_comparison.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"✔ Saved model comparison table to: {csv_path}")

    # 3. Save JSON metadata
    best_row = results_df[results_df["Model"] == best_model_name].iloc[0]
    metadata = {
        "best_model_name": best_model_name,
        "selection_metric": "Mean Absolute Error (MAE)",
        "metrics": {
            "MAE": float(best_row["MAE"]),
            "MSE": float(best_row["MSE"]),
            "RMSE": float(best_row["RMSE"]),
            "R2": float(best_row["R²"]),
        },
        "cutoff_date": cutoff_date,
    }
    json_path = "models/model_metadata.json"
    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"✔ Saved metadata to: {json_path}")


# ===========================================================================
# STEP 9: PREDICTION & CATEGORY MAPPING
# ===========================================================================
def map_aqi_category(aqi_val):
    """
    Maps numerical AQI value to official CPCB category and color:
    - 0-50: Good
    - 51-100: Satisfactory
    - 101-200: Moderate
    - 201-300: Poor
    - 301-400: Very Poor
    - 401-500: Severe
    """
    val = max(0.0, min(500.0, float(aqi_val)))
    for low, high, label, color in AQI_CATEGORIES:
        if low <= round(val) <= high:
            return label, color
    return "Severe", "#7E0023"


def predict_aqi(pipeline, input_dict):
    """
    Reusable prediction function:
    Accepts raw user input features and returns predicted AQI + Category.
    """
    dt = pd.to_datetime(input_dict.get("date", "2025-05-01"))

    features = pd.DataFrame([{
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,
        "day_of_week": dt.day_of_week,
        "day_of_year": dt.day_of_year,
        "number_of_monitoring_stations": float(input_dict.get("number_of_monitoring_stations", 1)),
        "state": str(input_dict.get("state", "Telangana")).strip().title(),
        "area": str(input_dict.get("area", "Hyderabad")).strip().title(),
        "prominent_pollutants": str(input_dict.get("prominent_pollutants", "PM2.5")).strip().upper(),
    }])

    predicted_aqi = round(float(pipeline.predict(features)[0]), 1)
    category, color = map_aqi_category(predicted_aqi)

    return {
        "predicted_aqi": predicted_aqi,
        "category": category,
        "color": color,
    }


# ===========================================================================
# MAIN EXECUTION ROUTINE
# ===========================================================================
def main():
    # 1. Load Data
    raw_df = load_data()

    # 2. Clean Data
    clean_df = clean_data(raw_df)

    # 3. Create EDA Charts
    create_eda_visualizations(clean_df)

    # 4. Feature Engineering
    features_df = engineer_features(clean_df)

    # 5. Chronological Train-Test Split
    X_train, X_test, y_train, y_test, cutoff = split_data(features_df)

    # 6 & 7. Train & Evaluate 5 Models
    pipelines, results_df, best_name = train_and_evaluate(X_train, X_test, y_train, y_test)

    # 8. Save Artifacts
    save_artifacts(pipelines[best_name], results_df, best_name, cutoff)

    # 9. Verify Test Prediction
    print("\n" + "=" * 60)
    print("STEP 9: VERIFICATION PREDICTION TEST")
    print("=" * 60)
    sample_input = {
        "date": "2025-05-01",
        "state": "Telangana",
        "area": "Hyderabad",
        "number_of_monitoring_stations": 6,
        "prominent_pollutants": "PM2.5,PM10",
    }
    result = predict_aqi(pipelines[best_name], sample_input)
    print(f"Sample Input: {sample_input}")
    print(f"-> Predicted AQI: {result['predicted_aqi']} | Category: {result['category']}")
    print("=" * 60)
    print("✔ ML PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
