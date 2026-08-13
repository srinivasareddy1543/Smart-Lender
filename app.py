import os
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for

app = Flask(__name__)
app.secret_key = 'smart_lender_secret_key_2026'

# Load trained models & artifacts
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
ENCODERS_PATH = os.path.join(MODEL_DIR, 'encoders.pkl')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')

model = None
scaler = None
encoders = None
metrics = {}

def load_artifacts():
    global model, scaler, encoders, metrics
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    if os.path.exists(SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
    if os.path.exists(ENCODERS_PATH):
        encoders = joblib.load(ENCODERS_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics = json.load(f)

load_artifacts()

def process_applicant_data(raw_dict):
    """
    Transforms raw dictionary input into encoded array ready for model inference.
    """
    # Feature ordering:
    # ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
    #  'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 
    #  'Credit_History', 'Property_Area']
    
    gender = raw_dict.get('Gender', 'Male')
    married = raw_dict.get('Married', 'Yes')
    dependents = raw_dict.get('Dependents', '0')
    education = raw_dict.get('Education', 'Graduate')
    self_employed = raw_dict.get('Self_Employed', 'No')
    
    try:
        app_income = float(raw_dict.get('ApplicantIncome', 5000))
    except (ValueError, TypeError):
        app_income = 5000.0
        
    try:
        coapp_income = float(raw_dict.get('CoapplicantIncome', 0))
    except (ValueError, TypeError):
        coapp_income = 0.0
        
    try:
        loan_amt = float(raw_dict.get('LoanAmount', 150))
    except (ValueError, TypeError):
        loan_amt = 150.0
        
    try:
        loan_term = float(raw_dict.get('Loan_Amount_Term', 360))
    except (ValueError, TypeError):
        loan_term = 360.0
        
    try:
        credit_hist = float(raw_dict.get('Credit_History', 1))
    except (ValueError, TypeError):
        credit_hist = 1.0
        
    property_area = raw_dict.get('Property_Area', 'Urban')

    # Encoding categorical features safely using loaded encoders
    def safe_encode(col_name, value):
        if encoders and col_name in encoders:
            le = encoders[col_name]
            if value in le.classes_:
                return le.transform([value])[0]
            else:
                return le.transform([le.classes_[0]])[0]
        # Fallback encoding map
        maps = {
            'Gender': {'Male': 1, 'Female': 0},
            'Married': {'Yes': 1, 'No': 0},
            'Dependents': {'0': 0, '1': 1, '2': 2, '3+': 3},
            'Education': {'Graduate': 0, 'Not Graduate': 1},
            'Self_Employed': {'No': 0, 'Yes': 1},
            'Property_Area': {'Rural': 0, 'Semiurban': 1, 'Urban': 2}
        }
        return maps.get(col_name, {}).get(value, 0)

    encoded_row = [
        safe_encode('Gender', gender),
        safe_encode('Married', married),
        safe_encode('Dependents', dependents),
        safe_encode('Education', education),
        safe_encode('Self_Employed', self_employed),
        app_income,
        coapp_income,
        loan_amt,
        loan_term,
        credit_hist,
        safe_encode('Property_Area', property_area)
    ]
    
    return np.array(encoded_row).reshape(1, -1), {
        'Gender': gender, 'Married': married, 'Dependents': dependents,
        'Education': education, 'Self_Employed': self_employed,
        'ApplicantIncome': app_income, 'CoapplicantIncome': coapp_income,
        'LoanAmount': loan_amt, 'Loan_Amount_Term': loan_term,
        'Credit_History': credit_hist, 'Property_Area': property_area
    }

@app.route('/')
def home():
    if not metrics:
        load_artifacts()
    xgb_metrics = metrics.get('XGBoost', {'train_accuracy': 94.7, 'test_accuracy': 81.1, 'precision': 82.5, 'recall': 92.0, 'f1_score': 87.0})
    return render_template('index.html', metrics=metrics, xgb_metrics=xgb_metrics)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        raw_data = request.form.to_dict()
        features, clean_dict = process_applicant_data(raw_data)
        
        if model is None:
            load_artifacts()
            
        prob = float(model.predict_proba(features)[0][1])
        prediction = int(model.predict(features)[0])
        
        # Risk & Scenario Assessment Logic
        # Credit History = 0 or low prob -> High Risk
        # High Income + Credit History = 1 + High prob -> Fast Track Low Risk
        credit_hist = clean_dict['Credit_History']
        total_income = clean_dict['ApplicantIncome'] + clean_dict['CoapplicantIncome']
        loan_amt = clean_dict['LoanAmount']
        
        income_ratio = (total_income * 12) / (loan_amt * 1000) if loan_amt > 0 else 5.0
        
        is_fast_track = False
        is_high_risk = False
        
        if credit_hist == 1.0 and prob >= 0.70 and income_ratio >= 0.25:
            is_fast_track = True
            risk_level = "Low Risk (Fast-Track Approved)"
        elif credit_hist == 0.0 or prob < 0.40:
            is_high_risk = True
            risk_level = "High Risk (Requires In-Depth Manual Audit)"
        elif prob >= 0.50:
            risk_level = "Moderate Risk (Approved with Standard Verification)"
        else:
            risk_level = "High Risk (Unfavorable Evaluation)"

        status = "APPROVED" if prediction == 1 else "REJECTED"
        confidence = round(prob * 100 if prediction == 1 else (1 - prob) * 100, 1)

        recommendations = []
        if credit_hist == 0.0:
            recommendations.append("Applicant has no recorded positive credit history. Suggest adding a guarantor or collateral.")
        if income_ratio < 0.20:
            recommendations.append("Debt-to-Income ratio is high. Consider requesting a lower loan amount or extending the loan term.")
        if clean_dict['Self_Employed'] == 'Yes':
            recommendations.append("Self-employed applicant: Require 2 years of audited financial statements / tax returns.")
        if not recommendations and prediction == 1:
            recommendations.append("Applicant profile meets all standard lending benchmarks. Ready for immediate disbursement.")

        result = {
            'status': status,
            'probability': round(prob * 100, 1),
            'confidence': confidence,
            'risk_level': risk_level,
            'is_fast_track': is_fast_track,
            'is_high_risk': is_high_risk,
            'inputs': clean_dict,
            'total_income': total_income,
            'recommendations': recommendations
        }
        return render_template('predict.html', result=result)

    return render_template('predict.html', result=None)

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    if request.method == 'POST':
        if 'csv_file' in request.files and request.files['csv_file'].filename != '':
            file = request.files['csv_file']
            try:
                batch_df = pd.read_csv(file)
            except Exception as e:
                flash(f"Error reading CSV file: {str(e)}", "danger")
                return redirect(url_for('batch'))
        else:
            # Generate demo batch dataset if no file uploaded
            demo_data = [
                {'Applicant_ID': 'APP-101', 'Gender': 'Male', 'Married': 'Yes', 'Dependents': '0', 'Education': 'Graduate', 'Self_Employed': 'No', 'ApplicantIncome': 6500, 'CoapplicantIncome': 2000, 'LoanAmount': 130, 'Loan_Amount_Term': 360, 'Credit_History': 1.0, 'Property_Area': 'Urban'},
                {'Applicant_ID': 'APP-102', 'Gender': 'Female', 'Married': 'No', 'Dependents': '0', 'Education': 'Graduate', 'Self_Employed': 'Yes', 'ApplicantIncome': 3200, 'CoapplicantIncome': 0, 'LoanAmount': 200, 'Loan_Amount_Term': 360, 'Credit_History': 0.0, 'Property_Area': 'Rural'},
                {'Applicant_ID': 'APP-103', 'Gender': 'Male', 'Married': 'Yes', 'Dependents': '2', 'Education': 'Graduate', 'Self_Employed': 'No', 'ApplicantIncome': 8200, 'CoapplicantIncome': 3500, 'LoanAmount': 250, 'Loan_Amount_Term': 360, 'Credit_History': 1.0, 'Property_Area': 'Semiurban'},
                {'Applicant_ID': 'APP-104', 'Gender': 'Male', 'Married': 'No', 'Dependents': '1', 'Education': 'Not Graduate', 'Self_Employed': 'No', 'ApplicantIncome': 2200, 'CoapplicantIncome': 1200, 'LoanAmount': 140, 'Loan_Amount_Term': 360, 'Credit_History': 0.0, 'Property_Area': 'Urban'},
                {'Applicant_ID': 'APP-105', 'Gender': 'Female', 'Married': 'Yes', 'Dependents': '1', 'Education': 'Graduate', 'Self_Employed': 'No', 'ApplicantIncome': 5400, 'CoapplicantIncome': 1800, 'LoanAmount': 160, 'Loan_Amount_Term': 360, 'Credit_History': 1.0, 'Property_Area': 'Semiurban'},
                {'Applicant_ID': 'APP-106', 'Gender': 'Male', 'Married': 'Yes', 'Dependents': '3+', 'Education': 'Not Graduate', 'Self_Employed': 'Yes', 'ApplicantIncome': 7500, 'CoapplicantIncome': 0, 'LoanAmount': 300, 'Loan_Amount_Term': 180, 'Credit_History': 1.0, 'Property_Area': 'Rural'},
                {'Applicant_ID': 'APP-107', 'Gender': 'Male', 'Married': 'No', 'Dependents': '0', 'Education': 'Graduate', 'Self_Employed': 'No', 'ApplicantIncome': 12000, 'CoapplicantIncome': 4000, 'LoanAmount': 350, 'Loan_Amount_Term': 360, 'Credit_History': 1.0, 'Property_Area': 'Urban'}
            ]
            batch_df = pd.DataFrame(demo_data)

        if model is None:
            load_artifacts()
            
        results_list = []
        approved_count = 0
        rejected_count = 0
        fast_track_count = 0
        high_risk_count = 0
        
        for idx, row in batch_df.iterrows():
            row_dict = row.to_dict()
            app_id = row_dict.get('Applicant_ID', f"APP-{1001 + idx}")
            features, clean_dict = process_applicant_data(row_dict)
            
            prob = float(model.predict_proba(features)[0][1])
            pred = int(model.predict(features)[0])
            
            status = "APPROVED" if pred == 1 else "REJECTED"
            if pred == 1:
                approved_count += 1
            else:
                rejected_count += 1
                
            ch = clean_dict['Credit_History']
            if ch == 1.0 and prob >= 0.70:
                flag = "Fast-Track Approval"
                fast_track_count += 1
                badge_class = "success"
            elif ch == 0.0 or prob < 0.40:
                flag = "High Risk"
                high_risk_count += 1
                badge_class = "danger"
            else:
                flag = "Standard Review"
                badge_class = "warning"
                
            results_list.append({
                'Applicant_ID': app_id,
                'Income': f"${clean_dict['ApplicantIncome'] + clean_dict['CoapplicantIncome']:,.0f}",
                'LoanAmount': f"${clean_dict['LoanAmount']:,.0f}k",
                'CreditHistory': "Good (1.0)" if ch == 1.0 else "Poor (0.0)",
                'Probability': f"{prob*100:.1f}%",
                'Status': status,
                'Flag': flag,
                'BadgeClass': badge_class
            })
            
        total = len(results_list)
        summary = {
            'total': total,
            'approved': approved_count,
            'rejected': rejected_count,
            'approval_rate': round((approved_count / total) * 100, 1) if total > 0 else 0,
            'fast_track': fast_track_count,
            'high_risk': high_risk_count
        }
        
        return render_template('batch.html', batch_results=results_list, summary=summary)

    return render_template('batch.html', batch_results=None, summary=None)

@app.route('/eda')
def eda():
    return render_template('eda.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(force=True)
    features, clean_dict = process_applicant_data(data)
    
    if model is None:
        load_artifacts()
        
    prob = float(model.predict_proba(features)[0][1])
    pred = int(model.predict(features)[0])
    
    return jsonify({
        'eligible': bool(pred == 1),
        'status': 'APPROVED' if pred == 1 else 'REJECTED',
        'approval_probability': round(prob, 4),
        'risk_score': round(1.0 - prob, 4),
        'inputs': clean_dict
    })

if __name__ == '__main__':
    print("Starting Smart Lender Web Application on http://127.0.0.1:5000...")
    app.run(debug=True, port=5000)
