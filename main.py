import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="Traffic Demand Prediction",
    layout="wide"
)

# ==========================
# LOAD SAVED FILES
# ==========================

model = joblib.load("model.pkl")
encoder = joblib.load("encoders.pkl")
feature_maps = joblib.load("feature_maps.pkl")
r2_score_saved = joblib.load("r2_score.pkl")

# ==========================
# HEADER
# ==========================

st.title("Traffic Demand Prediction System")

st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Model R² Score",
        f"{r2_score_saved*100:.2f}%"
    )

with col2:
    st.metric(
        "Model Status",
        "Ready"
    )

st.markdown("---")

uploaded_file = st.file_uploader(
    "Upload Test CSV File",
    type=["csv"]
)

# ==========================
# PREDICTION
# ==========================

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        # ==========================
        # HANDLE MISSING VALUES
        # ==========================

        df["Temperature"] = df["Temperature"].fillna(
            df["Temperature"].median()
        )

        for col in ["RoadType", "Weather"]:
            df[col] = df[col].fillna(
                df[col].mode()[0]
            )

        # ==========================
        # TIME FEATURES
        # ==========================

        df[["hour", "minute"]] = (
            df["timestamp"]
            .str.split(":", expand=True)
        )

        df["hour"] = df["hour"].astype(int)
        df["minute"] = df["minute"].astype(int)

        df["hour_sin"] = np.sin(
            2 * np.pi * df["hour"] / 24
        )

        df["hour_cos"] = np.cos(
            2 * np.pi * df["hour"] / 24
        )

        df["is_peak"] = (
            df["hour"]
            .isin([7, 8, 9, 17, 18, 19])
            .astype(int)
        )

        # ==========================
        # WEEKEND FEATURE
        # ==========================

        df["is_weekend"] = (
            df["day"]
            .isin(["Saturday", "Sunday"])
            .astype(int)
        )

        # ==========================
        # GEOHASH FEATURES
        # ==========================

        df["geo_freq"] = (
            df["geohash"]
            .map(feature_maps["geo_freq"])
        )

        df["geo_target"] = (
            df["geohash"]
            .map(feature_maps["geo_target"])
        )

        df["geo_freq"] = df["geo_freq"].fillna(0)

        df["geo_target"] = df["geo_target"].fillna(
            feature_maps["geo_target"].mean()
        )

        # ==========================
        # CATBOOST ENCODING
        # ==========================

        cat_cols = [
            "RoadType",
            "LargeVehicles",
            "Landmarks",
            "Weather"
        ]
        day_map={
            "Monday":1,
            "Tuesday":2,
            "Wednesday":3,
            "Thursday":4,
            "Friday":5,
            "Saturday":6,
            "Sunday":7
        }
        df["day"] = df["day"].map(day_map)

        df[cat_cols] = encoder.transform(
            df[cat_cols]
        )

        # ==========================
        # EXTRA FEATURES
        # ==========================

        df["temp_x_peak"] = (
            df["Temperature"]
            * df["is_peak"]
        )

        df["lanes_x_peak"] = (
            df["NumberofLanes"]
            * df["is_peak"]
        )

        # ==========================
        # EXACT FEATURE ORDER
        # ==========================

        feature_order = [
            "day",
            "RoadType",
            "NumberofLanes",
            "LargeVehicles",
            "Landmarks",
            "Temperature",
            "Weather",
            "hour",
            "minute",
            "hour_sin",
            "hour_cos",
            "is_peak",
            "is_weekend",
            "temp_x_peak",
            "lanes_x_peak",
            "geo_freq",
            "geo_target"
        ]

        X = df[feature_order].copy()

        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.fillna(0)

        # ==========================
        # DEBUG
        # ==========================

        st.subheader("Feature Validation")

        st.write("Model expects:")
        st.write(list(model.feature_names_in_))

        st.write("Input features:")
        st.write(list(X.columns))

        # ==========================
        # PREDICTION
        # ==========================

        predictions = model.predict(X)

        results = pd.DataFrame({
            "Index": df["Index"],
            "Predicted_Demand": predictions
        })

        # ==========================
        # SUMMARY
        # ==========================

        st.subheader("Prediction Summary")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Average Demand",
                f"{predictions.mean():.2f}"
            )

        with c2:
            st.metric(
                "Maximum Demand",
                f"{predictions.max():.2f}"
            )

        with c3:
            st.metric(
                "Minimum Demand",
                f"{predictions.min():.2f}"
            )

        # ==========================
        # DISTRIBUTION CHART
        # ==========================

        st.subheader("Demand Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(predictions, bins=30)

        ax.set_xlabel("Predicted Demand")
        ax.set_ylabel("Frequency")

        st.pyplot(fig)

        # ==========================
        # RESULTS TABLE
        # ==========================

        st.subheader("Predictions")

        st.dataframe(results)

    except Exception as e:
        st.error(str(e))