# Traffic Demand Prediction

## Overview

Traffic Demand Prediction is a Machine Learning project that predicts traffic demand using geographical, road, weather, and temporal features.

The project includes:

* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature Engineering
* Geohash Encoding
* CatBoost Encoding
* XGBoost Regression Model
* Streamlit Web Application

---

## Project Structure

```text
Traffic-demand-prediction/

│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── notebooks/
│   ├── traffic_demand_training.ipynb
│   └── traffic_demand_prediction.ipynb
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset

Place the dataset files inside the `data` folder:

```text
data/
├── train.csv
├── test.csv
└── sample_submission.csv
```

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Traffic-demand-prediction
```

Create a virtual environment:

```bash
python -m venv tfenv
```

Activate the environment:

### Windows

```bash
tfenv\Scripts\activate
```

### Linux / macOS

```bash
source tfenv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Generate Model Files

The trained model files are intentionally excluded from the repository.

Run the training notebook:

```text
notebooks/traffic_demand_training.ipynb
```

This notebook will generate:

```text
model.pkl
encoders.pkl
feature_maps.pkl
r2_score.pkl
```

These files are required before running the Streamlit application.

---

## Generate Submission File

Run:

```text
notebooks/traffic_demand_prediction.ipynb
```

This will generate:

```text
submission.csv
```

for evaluation or competition submission.

---

## Run Streamlit Application

After generating the model files:

```bash
streamlit run main.py
```

The application will open in your browser.

Features:

* Upload test CSV file
* View prediction summary
* View demand distribution
* View predicted traffic demand

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Category Encoders
* XGBoost
* Streamlit
* Joblib

---

## Feature Engineering

The project uses:

* Missing Value Handling
* Time-Based Features

  * Hour
  * Minute
  * Peak Hour Indicator
  * Weekend Indicator
  * Cyclical Time Encoding
* Geohash Frequency Encoding
* Geohash Target Encoding
* Feature Interaction Engineering

---

## Model

XGBoost Regressor is used for traffic demand prediction.

Evaluation Metric:

```text
R² Score
```

---

## Author

Nilmoni Pangas
