
from pathlib import Path

import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="WeatherGuard AI",
    page_icon="🌦️",
    layout="wide"
)

# Load predictions
DATA_PATH = Path(__file__).resolve().parent / "data" / "weatherguard_predictions.csv"
df = pd.read_csv(DATA_PATH)
df["valid"] = pd.to_datetime(df["valid"])

# Sidebar
st.sidebar.title("🌦️ WeatherGuard AI")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Anomaly Records", "About Project"]
)

# Date filter
min_date = df["valid"].min().date()
max_date = df["valid"].max().date()

# Dashboard page
if page == "Dashboard":

    st.title("🌦️ WeatherGuard AI")
    st.subheader("Intelligent Weather Anomaly Detection")

    st.write(
        "AI/ML-based system to identify unusual weather observations."
    )

    st.write("### Filter by Date")

    date_range = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(date_range) == 2:
        start_date, end_date = date_range

        filtered_df = df[
            (df["valid"].dt.date >= start_date) &
            (df["valid"].dt.date <= end_date)
        ]
    else:
        filtered_df = df

    total_observations = len(filtered_df)

    total_anomalies = (
        filtered_df["prediction"] == "Anomaly"
    ).sum()

    total_normal = (
        filtered_df["prediction"] == "Normal"
    ).sum()

    anomaly_percentage = (
        total_anomalies / total_observations * 100
        if total_observations > 0 else 0
    )

    st.write("### Weather Data Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Observations", total_observations)
    col2.metric("Normal Observations", total_normal)
    col3.metric("Total Anomalies", total_anomalies)
    col4.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

    st.write("### Normal vs Anomaly Distribution")

    chart_data = filtered_df["prediction"].value_counts().reset_index()
    chart_data.columns = ["Prediction", "Count"]

    st.bar_chart(
        chart_data,
        x="Prediction",
        y="Count"
    )

    anomalies = filtered_df[
        filtered_df["prediction"] == "Anomaly"
    ]

    st.write("### Recent Detected Anomalies")
    st.dataframe(
        anomalies.head(20),
        use_container_width=True
    )

    csv_data = anomalies.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Anomaly Report",
        data=csv_data,
        file_name="weatherguard_anomalies.csv",
        mime="text/csv"
    )


# Anomaly Records page
elif page == "Anomaly Records":

    st.title("🚨 Anomaly Records")

    anomalies = df[
        df["prediction"] == "Anomaly"
    ]

    st.write("Total detected anomalies:", len(anomalies))

    st.dataframe(
        anomalies,
        use_container_width=True
    )

    csv_data = anomalies.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download All Anomaly Records",
        data=csv_data,
        file_name="weatherguard_all_anomalies.csv",
        mime="text/csv"
    )


# About Project page
elif page == "About Project":

    st.title("ℹ️ About WeatherGuard AI")

    st.write("""
    WeatherGuard AI is an AI/ML-based weather anomaly
    detection project.

    **Project Objective:**
    Identify unusual weather observations using
    Machine Learning.

    **Machine Learning Algorithm:**
    Isolation Forest

    **Feature Engineering:**
    - Temperature change
    - Relative humidity change
    - Wind speed change

    **Technologies Used:**
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit

    **Dataset:**
    Historical weather observations from station VABO.
    """)

# Theme-adaptive dashboard styling
st.markdown("""
<style>
    /* Main headings */
    h1 {
        font-weight: 750;
        letter-spacing: -0.5px;
    }

    h2, h3 {
        font-weight: 650;
    }

    /* Metric cards - adapt to active theme */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid var(--border-color);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--border-color);
    }

    /* Buttons */
    .stDownloadButton button {
        border-radius: 8px;
        font-weight: 600;
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)
