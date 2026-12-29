# WeatherGuard AI – Intelligent Weather Anomaly Detection

WeatherGuard AI is an academic machine learning project that detects unusual weather observations in historical station data using unsupervised learning (**Isolation Forest**) and presents the saved predictions through an interactive **Streamlit** dashboard.

> **Project Status:** Academic / portfolio project built with saved historical observations (2022–2025). It does **not** perform real-time weather monitoring and is **not** intended as a production-ready forecasting or alerting system.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Technologies Used](#technologies-used)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Data Preprocessing](#data-preprocessing)
- [Feature Engineering](#feature-engineering)
- [Why Isolation Forest?](#why-isolation-forest)
- [Model Configuration](#model-configuration)
- [Model Evaluation](#model-evaluation)
- [Limitations](#limitations)
- [Dashboard Features](#dashboard-features)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run the Dashboard](#how-to-run-the-dashboard)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Weather datasets collected from observation stations often contain missing values, sudden spikes, recording glitches, or unusual atmospheric conditions. Manually checking tens of thousands of rows is slow and error-prone.

In this project, historical ASOS-style weather observations from station **VABO** (2022–2025) are cleaned, analyzed, transformed with simple change-based features, and scored with an **Isolation Forest** model. A Streamlit web app loads the saved predictions (`data/weatherguard_predictions.csv`) so users can filter by date, inspect flagged observations, and download anomaly reports as CSV files.

---

## Problem Statement

Historical weather station logs do not come with ground-truth labels marking which readings are sensor errors, extreme events, or normal variations. The goal is to build an unsupervised machine learning workflow that can automatically flag unusual observations for closer review without requiring labeled training data.

---

## Project Objectives

1. Collect, explore, and clean historical weather observations from station `VABO`.
2. Engineer simple rate-of-change features to help capture sudden shifts between consecutive observations.
3. Train an unsupervised **Isolation Forest** model to flag unusual records.
4. Evaluate the model's sensitivity using a controlled synthetic anomaly injection test.
5. Build a clear, theme-adaptive Streamlit dashboard to explore and export flagged records.

---

## Dataset Description

| Property | Value |
|---|---|
| Weather Station | `VABO` (Vadodara / Baroda — lat `22.3333`, lon `73.2667`, elevation `44.7 m`) |
| Time Period | `2022-01-01 00:00:00` to `2025-12-31 23:00:00` |
| Total Observations | `48,097` |
| Raw Columns | `33` (including `metar`, sky layers, wind gusts, and metadata) |
| Cleaned Numerical Features | `8` base measurements + `3` engineered change features (`11` total) |
| Source Style | Historical ASOS-style weather observations |

### Core Weather Measurements

| Column | Description |
|---|---|
| `tmpf` | Air temperature (°F) |
| `dwpf` | Dew point temperature (°F) |
| `relh` | Relative humidity (%) |
| `drct` | Wind direction (degrees) |
| `sknt` | Wind speed (knots) |
| `alti` | Altimeter / pressure setting (inHg) |
| `vsby` | Visibility (miles) |
| `feel` | Feels-like temperature (°F) |

> **Note:** Exploratory analysis (`notebooks/01_Data_Collection_and_EDA.ipynb`) showed that most consecutive reports are 30 minutes apart (`42,787` intervals), but there are `1,650` time gaps longer than 60 minutes (including regular overnight gaps of roughly 7–8 hours) and `13` days with zero observations. A small number of suspicious raw sensor readings (such as `alti = 50.00` inHg and `sknt = 155.51` knots) were also observed during EDA.

---

## Technologies Used

- **Language:** Python 3
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`IsolationForest`, `StandardScaler`), Joblib
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Development Environment:** Jupyter Notebook

---

## Machine Learning Workflow

```text
Raw Weather Data (48,097 rows × 33 cols)
        │
        ▼
Exploratory Data Analysis (Notebooks 01 & 02)
        │
        ▼
Data Cleaning & Median Imputation (Notebook 03)
        │
        ▼
Chronological 80:20 Train-Test Split (38,477 train / 9,620 test)
        │
        ▼
Feature Engineering (+ tmpf_change, relh_change, sknt_change)
        │
        ▼
StandardScaler (fit on training data only)
        │
        ▼
Isolation Forest (contamination=0.05, random_state=42)
        │
        ▼
Synthetic Anomaly Evaluation (Notebook 04)
        │
        ▼
Saved Model, Scaler & Full-Dataset Predictions (Notebook 06)
        │
        ▼
Interactive Streamlit Dashboard (app.py)
```

---

## Data Preprocessing

- Dropped `8` completely empty columns (`mslp`, `ice_accretion_1hr`, `ice_accretion_3hr`, `ice_accretion_6hr`, `peak_wind_gust`, `peak_wind_drct`, `peak_wind_time`, `snowdepth`).
- Dropped `5` constant columns (`station`, `lon`, `lat`, `elevation`, `p01i`).
- Removed sparse cloud-layer and gust columns (`gust`, `skyl1`–`skyl4`, `skyc2`–`skyc4`).
- Selected the `8` core numerical weather columns and handled missing values using **median imputation**.
- Sorted records chronologically by `valid` timestamp.
- Split the data chronologically **80:20** (`shuffle=False`):
  - Training set: `38,477` observations
  - Test set: `9,620` observations
- Scaled features with `StandardScaler` fit on the training split and applied to the test split.

*(During EDA in `03_Data_Cleaning.ipynb`, linear/time interpolation was also explored for short missing gaps, and median filling was applied to ensure zero missing values in the final cleaned dataset.)*

---

## Feature Engineering

Three consecutive-row difference features were added to capture sudden shifts in weather measurements:

1. `tmpf_change` — change in temperature relative to the previous observation
2. `relh_change` — change in relative humidity relative to the previous observation
3. `sknt_change` — change in wind speed relative to the previous observation

The first row's `NaN` differences were filled with `0`. In total, the model uses **11 numerical features**:

`tmpf`, `dwpf`, `relh`, `drct`, `sknt`, `alti`, `vsby`, `feel`, `tmpf_change`, `relh_change`, `sknt_change`

---

## Why Isolation Forest?

Because the dataset has no ground-truth anomaly labels, an **unsupervised** algorithm is appropriate. **Isolation Forest** isolates observations by randomly partitioning features across an ensemble of decision trees. Unusual points are typically isolated in fewer splits (shorter average path length) than normal points, so the model assigns them a negative decision score and predicts `-1` (Anomaly) instead of `1` (Normal).

Adding the three change features noticeably improved detection on the synthetic temperature-spike test compared to the earlier 8-feature baseline (at `contamination=0.05`, synthetic spike recall increased from `0.12` to `0.86`).

---

## Model Configuration

| Parameter / Artifact | Value |
|---|---|
| Algorithm | `IsolationForest` |
| `n_estimators` | `100` (default) |
| `contamination` | `0.05` |
| `random_state` | `42` |
| Scaler | `StandardScaler` (`11` features) |
| Saved Model | `models/weatherguard_model.pkl` |
| Saved Scaler | `models/weatherguard_scaler.pkl` |

### Contamination Parameter Comparison (11 Features, Synthetic Test)

From `notebooks/04_Anomaly_Detection.ipynb`, testing three contamination values on the same synthetic injection setup:

| Contamination | Precision (Anomaly) | Recall (Anomaly) | F1-score (Anomaly) | False Positives | False Negatives | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| `0.02` | `0.23` | `0.39` | `0.29` | `131` | `61` | `0.98` |
| **`0.05` (selected)** | **`0.14`** | **`0.86`** | **`0.25`** | **`514`** | **`14`** | **`0.95`** |
| `0.10` | `0.08` | `1.00` | `0.15` | `1,096` | `0` | `0.89` |

`0.05` was selected as a practical balance that caught most injected spikes (`86/100`) without flagging as many normal points as `0.10` (`1,096` false positives).

---

## Model Evaluation

Because no labeled real-world anomalies exist in the dataset, the model was evaluated using **synthetic anomaly testing**:

- A **`+50°F`** temperature shift was injected into **`100`** randomly selected test observations (`np.random.seed(42)`).
- `tmpf_change` was recomputed after injection so the sudden jump was reflected in the difference feature.
- Test set breakdown: `9,620` total observations (`100` synthetic anomalies, `9,520` normal).

### Results (`contamination=0.05`, `11` features)

| Metric | Result |
|---|---:|
| Precision (Anomaly) | `0.14` |
| Recall (Anomaly) | `0.86` |
| F1-score (Anomaly) | `0.25` |
| Accuracy | `0.95` |

### Confusion Matrix

| | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| **Actual Normal (`9,520`)** | `9,006` (TN) | `514` (FP) |
| **Actual Synthetic Anomaly (`100`)** | `14` (FN) | `86` (TP) |

> **Important Interpretation:**
> These metrics come **only from synthetic `+50°F` temperature-spike testing**, **not** from labeled real-world weather anomalies. The `0.95` accuracy is heavily influenced by class imbalance (`9,520` normal vs. `100` synthetic anomalies) and **should not** be interpreted as 95% real-world accuracy. False positives remain high (`514` false alarms, precision `0.14`), and real-world validation against confirmed weather events or sensor maintenance logs is still required.

### Full-Dataset Dashboard Results

When the saved model and scaler are applied to all `48,097` observations (`notebooks/06_Prediction_Pipeline.ipynb`):

| Category | Count | Share |
|---|---:|---:|
| Total Observations | `48,097` | `100.00%` |
| Normal Observations | `45,704` | `95.02%` |
| Flagged Anomalies | `2,393` | `4.98%` |

These `2,393` records are **model-flagged unusual observations**, not confirmed weather errors or sensor faults.

---

## Limitations

- **No real-world ground truth:** Evaluation relies solely on `+50°F` synthetic temperature spikes; performance on subtle faults, drift, humidity errors, pressure anomalies, or wind glitches has not been formally measured.
- **High false-positive rate:** Precision on the synthetic test is `0.14` (`514` false positives vs. `86` true positives), meaning many flagged rows require human review.
- **Irregular time intervals affect `.diff()` features:** The station has `1,650` reporting gaps over 60 minutes (including regular 7–8 hour overnight gaps). Because `tmpf_change`, `relh_change`, and `sknt_change` compute row-to-row differences without dividing by elapsed time, the first report after a gap naturally looks like a larger jump and can be flagged.
- **Evaluation side effect on neighbor rows:** Recomputing `tmpf.diff()` after injecting `+50°F` into a row also alters the following row's `tmpf_change` (creating a large negative drop), which contributes to some non-injected rows being flagged in the synthetic test.
- **Static historical predictions:** The dashboard reads precomputed CSV predictions rather than running live ingestion or real-time inference.
- **Single-station data:** The model was trained only on station `VABO` and may not generalize to other stations or climates without retraining.
- **Median imputation and uncleaned extremes:** Missing values were filled globally with the median, and extreme raw values (e.g., `alti = 50.00`, `sknt = 155.51`) remain in the cleaned dataset so the model can see them—meaning some training points themselves were noisy.
- **Not production-ready:** This is an academic learning project without automated monitoring, alerting, or retraining pipelines.

---

## Dashboard Features

Built with Streamlit (`app.py`), featuring light and dark theme-compatible styling:

- **Sidebar Navigation:** `Dashboard`, `Anomaly Records`, and `About Project`
- **KPI Summary Cards:** Total observations, normal observations, flagged anomalies, and anomaly percentage
- **Date Range Filter:** Filter dashboard metrics, chart, and anomaly table by observation date
- **Distribution Chart:** Normal vs. Anomaly bar chart
- **Anomaly Records Table:** View recent flagged anomalies (`head(20)`) on the main dashboard or browse all `2,393` flagged records on the Anomaly Records page
- **CSV Export:** Download filtered or full anomaly records as CSV files

---

## Dashboard Screenshots

### Main Dashboard
![WeatherGuard AI Main Dashboard](screenshots/dashboard.png)

### Anomaly Records Page
![WeatherGuard AI Anomaly Records](screenshots/anomaly_records.png)

### About Project Page
![WeatherGuard AI About Project](screenshots/about_project.png)

---

## Project Structure

```text
WeatherGuard_AI/
│
├── app.py                          # Streamlit dashboard application
├── README.md                       # Project documentation
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
│
├── models/
│   ├── weatherguard_model.pkl      # Saved Isolation Forest model (11 features)
│   └── weatherguard_scaler.pkl     # Saved StandardScaler
│
├── data/
│   ├── weatherguard_predictions.csv # Saved predictions used by app.py (48,097 rows)
│   ├── weather_cleaned.csv         # Cleaned intermediate dataset (48,097 rows)
│   ├── weather_anomalies.csv       # Earlier 8-feature baseline anomalies (962 rows)
│   └── raw/
│       └── baroda_weather_raw.csv  # Raw historical station VABO dataset (48,097 rows)
│
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb
│   ├── 02_EDA_Visualization.ipynb
│   ├── 03_Data_Cleaning.ipynb
│   ├── 04_Anomaly_Detection.ipynb
│   ├── 05_Model_Testing.ipynb
│   └── 06_Prediction_Pipeline.ipynb
│
└── screenshots/
    ├── dashboard.png
    ├── anomaly_records.png
    └── about_project.png
```

> **Note on running notebooks:** The original notebooks are preserved as developed. Some cells reference relative filenames from before the folder reorganization (e.g. `baroda_weather_raw.csv`, `weather_cleaned.csv`, `weatherguard_model.pkl`), and notebooks `03` and `04` contain two hardcoded `D:\ML\WeatherGuard_AI` save paths. If you re-run the notebooks, update those input/output paths to point to `../data/` and `../models/`. The dashboard (`app.py`) already uses paths relative to its own file location and runs directly from the repository root.

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/Arpittiwari26/WeatherGuard_AI.git
   cd WeatherGuard_AI
   ```

2. **Create and activate a virtual environment (recommended)**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run the Dashboard

From the project root directory:

```bash
streamlit run app.py
```

Streamlit will start a local web server and open the dashboard in your browser (typically at `http://localhost:8501`).

---

## Future Improvements

- **Time-normalized change features:** Compute rate of change per hour (e.g., `delta / elapsed_hours`) and mask or handle overnight reporting gaps so normal gaps do not trigger false alarms.
- **Better evaluation:** Test with multiple anomaly types (gradual drift, humidity/pressure/wind spikes, stuck sensors) and collect real-world labeled examples where available.
- **Model comparison:** Benchmark Isolation Forest against alternatives such as Local Outlier Factor (LOF), One-Class SVM, or rolling statistical baselines.
- **Anomaly explanations:** Display per-feature contribution scores or isolation decision scores in the dashboard to help users understand why a row was flagged.
- **Data quality checks:** Clean or flag extreme raw values using domain-informed physical bounds before training, and compare against raw-data detection.
- **Clean end-to-end scripts:** Refactor notebook preprocessing and inference into reusable Python modules with consistent relative paths.
- **Live data ingestion:** Optionally add scheduled fetching of recent station observations with real-time scoring.

---

## Author

- **Name:** Arpit Tiwari
- **Program:** B.Tech in Artificial Intelligence & Machine Learning
- **GitHub:** [Arpittiwari26](https://github.com/Arpittiwari26)
