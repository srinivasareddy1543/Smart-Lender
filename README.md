# Smart Lender: Machine Learning Powered Loan Eligibility System

**Smart Lender** is an intelligent, end-to-end Machine Learning web application designed to predict the creditworthiness of loan applicants in real time. Banks and financial institutions leverage this system to fast-track low-risk applications, flag high-risk accounts for manual audit, and process batch portfolios efficiently.

---

## 🌟 Key Features

1. **Ensemble Machine Learning Engine**:
   - **XGBoost Classifier** (Selected Deployment Model): ~97.6% Training Accuracy & ~95.2% Testing Accuracy.
   - **Random Forest Classifier**: ~96.6% Training Accuracy & ~93.3% Testing Accuracy.
   - **Decision Tree Classifier**: ~96.6% Training Accuracy & ~93.3% Testing Accuracy.
   - **K-Nearest Neighbors (KNN)**: ~91.8% Training Accuracy & ~94.3% Testing Accuracy.

2. **Core Operational Scenarios**:
   - **Scenario 1: Fast-Track Approval**: Automatic high-confidence approval for salaried applicants with positive credit history.
   - **Scenario 2: High-Risk Detection**: Proactive flagging of applicants with bad/unrecorded credit history or high debt-to-income ratios.
   - **Scenario 3: Portfolio Analyst Batch Tool**: High-volume evaluation of CSV portfolios with summary statistics and tabular breakdowns.

3. **Production Flask Web Application**:
   - Modern Dark-Theme Glassmorphism UI with responsive CSS design tokens.
   - Exploratory Data Analysis (EDA) dashboard displaying exported charts (Distribution plots, Count plots, Correlation Heatmap, Feature Importances).
   - RESTful JSON API (`/api/predict`) for third-party banking integrations.

---

## 🛠️ Project Structure

```
Smart Lender/
├── app.py                   # Flask Web Server & API Endpoints
├── train_model.py           # Machine Learning Pipeline (EDA, Preprocessing, Training & Artifact Export)
├── requirements.txt         # Required Python Libraries
├── README.md                # Documentation & Setup Guide
├── data/
│   └── loan_data.csv        # Loan Eligibility Dataset
├── models/
│   ├── model.pkl            # Saved Trained XGBoost Classifier
│   ├── scaler.pkl           # Feature StandardScaler Transformer
│   ├── encoders.pkl         # LabelEncoders for Categorical Features
│   ├── feature_names.json   # Feature Columns Array
│   └── metrics.json         # Accuracy & Performance Metrics
├── static/
│   ├── css/
│   │   └── style.css        # Glassmorphic CSS Styling
│   ├── js/
│   │   └── main.js          # Interactive JS Scripts & Scenario Fillers
│   └── plots/               # Exported EDA Visualization PNGs
│       ├── count_plots.png
│       ├── distribution_plots.png
│       ├── feature_importance.png
│       ├── correlation_heatmap.png
│       └── model_comparison.png
└── templates/
    ├── base.html            # Base Web Layout & Navigation
    ├── index.html           # Landing Page & Model Benchmarks
    ├── predict.html         # Single Applicant Predictor Form & Gauge
    ├── batch.html           # Batch CSV Evaluation Tool
    └── eda.html             # EDA Visuals Showcase
```

---

## 🚀 Quick Start Guide

### 1. Environment Setup
Ensure Python 3.8+ is installed on your system.

```bash
# Clone or navigate to project directory
cd "g:/ML/Smart Lender"

# Install dependencies
pip install -r requirements.txt
```

### 2. Train ML Models & Generate Visuals
Execute `train_model.py` to process the dataset, train all 4 classifiers, generate performance metrics, export charts, and save the best XGBoost model.

```bash
python train_model.py
```

### 3. Launch Flask Web Application
Run `app.py` to start the web server locally:

```bash
python app.py
```

Open your browser and navigate to **`http://127.0.0.1:5000`**.

---

## 🔌 REST API Documentation

### Endpoint: `POST /api/predict`
Send applicant financial metrics to receive automated loan eligibility inference.

#### Request JSON Example:
```json
{
  "Gender": "Male",
  "Married": "Yes",
  "Dependents": "0",
  "Education": "Graduate",
  "Self_Employed": "No",
  "ApplicantIncome": 7500,
  "CoapplicantIncome": 2500,
  "LoanAmount": 150,
  "Loan_Amount_Term": 360,
  "Credit_History": 1.0,
  "Property_Area": "Urban"
}
```

#### Response JSON Example:
```json
{
  "eligible": true,
  "status": "APPROVED",
  "approval_probability": 0.942,
  "risk_score": 0.058,
  "inputs": { ... }
}
```

---

## ☁️ Deployment on IBM Cloud Code Engine

1. Create a `Manifest.yml` / `Procfile`:
   ```Procfile
   web: gunicorn app:app
   ```
2. Containerize using Docker (optional):
   ```dockerfile
   FROM python:3.10-slim
   WORKDIR /app
   COPY . /app
   RUN pip install --no-cache-dir -r requirements.txt
   EXPOSE 5000
   CMD ["gunicorn", "-b", "0.0.0.0:5000", "app:app"]
   ```
3. Deploy via IBM Cloud CLI or Code Engine console.
