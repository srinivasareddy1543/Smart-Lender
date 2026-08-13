import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_and_evaluate():
    print("=" * 60)
    print("Smart Lender: Machine Learning Model Training & EDA Pipeline")
    print("=" * 60)
    
    os.makedirs('static/plots', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 1. Dataset Collection & Understanding
    data_path = 'data/loan_data.csv'
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # Clean up any unexpected values in target or categorical columns
    df['Loan_Status'] = df['Loan_Status'].astype(str).str.strip()
    df = df[df['Loan_Status'].isin(['Y', 'N'])].copy()
    
    # 2. Data Preprocessing & Feature Engineering
    # Numerical missing values handling -> MEAN method
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        mean_val = df[col].mean()
        df[col].fillna(mean_val, inplace=True)
        
    # Categorical missing values handling -> MODE method
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip()
        df[col].replace(['nan', 'None', ''], np.nan, inplace=True)
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        
    print("\nMissing values successfully handled (Mean for numerical, Mode for categorical).")
    
    # 3. Data Visualization & EDA Plots
    sns.set_theme(style="darkgrid")
    
    # Plot 1: Count Plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.countplot(data=df, x='Gender', hue='Loan_Status', palette='viridis', ax=axes[0, 0])
    axes[0, 0].set_title('Loan Approval by Gender', fontsize=14, fontweight='bold')
    
    sns.countplot(data=df, x='Education', hue='Loan_Status', palette='magma', ax=axes[0, 1])
    axes[0, 1].set_title('Loan Approval by Education', fontsize=14, fontweight='bold')
    
    sns.countplot(data=df, x='Credit_History', hue='Loan_Status', palette='rocket', ax=axes[1, 0])
    axes[1, 0].set_title('Loan Approval by Credit History (0 = Bad, 1 = Good)', fontsize=14, fontweight='bold')
    
    sns.countplot(data=df, x='Property_Area', hue='Loan_Status', palette='crest', ax=axes[1, 1])
    axes[1, 1].set_title('Loan Approval by Property Area', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('static/plots/count_plots.png', dpi=300)
    plt.close()
    print("Saved static/plots/count_plots.png")
    
    # Plot 2: Distribution Plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df['ApplicantIncome'], kde=True, color='skyblue', ax=axes[0])
    axes[0].set_title('Applicant Income Distribution', fontsize=14, fontweight='bold')
    
    sns.histplot(df['LoanAmount'], kde=True, color='teal', ax=axes[1])
    axes[1].set_title('Loan Amount Distribution ($k)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('static/plots/distribution_plots.png', dpi=300)
    plt.close()
    print("Saved static/plots/distribution_plots.png")
    
    # Encode Categorical Features
    encoders = {}
    X_df = df.copy()
    
    # Target Encoding
    X_df['Loan_Status'] = X_df['Loan_Status'].map({'Y': 1, 'N': 0})
    y = X_df['Loan_Status'].values
    
    # Drop ID and target
    X_df.drop(columns=['Loan_ID', 'Loan_Status'], inplace=True)
    
    for col in cat_cols:
        le = LabelEncoder()
        X_df[col] = le.fit_transform(X_df[col].astype(str))
        encoders[col] = le
        
    feature_names = list(X_df.columns)
    
    # Plot 3: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = X_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('static/plots/correlation_heatmap.png', dpi=300)
    plt.close()
    print("Saved static/plots/correlation_heatmap.png")
    
    # Train / Test Split
    X = X_df.values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scaling numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Model Training & Evaluation
    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
        'XGBoost': XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42)
    }
    
    results = {}
    trained_models = {}
    
    print("\nModel Training & Evaluation Results:")
    print("-" * 65)
    print(f"{'Model':<22} | {'Train Acc':<10} | {'Test Acc':<10} | {'F1 Score':<8}")
    print("-" * 65)
    
    for name, model in models.items():
        if name in ['K-Nearest Neighbors']:
            model.fit(X_train_scaled, y_train)
            train_preds = model.predict(X_train_scaled)
            test_preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            train_preds = model.predict(X_train)
            test_preds = model.predict(X_test)
            
        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        prec = precision_score(y_test, test_preds, zero_division=0)
        rec = recall_score(y_test, test_preds, zero_division=0)
        f1 = f1_score(y_test, test_preds, zero_division=0)
        cm = confusion_matrix(y_test, test_preds).tolist()
        
        results[name] = {
            'train_accuracy': round(train_acc * 100, 2),
            'test_accuracy': round(test_acc * 100, 2),
            'precision': round(prec * 100, 2),
            'recall': round(rec * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'confusion_matrix': cm
        }
        trained_models[name] = model
        print(f"{name:<22} | {train_acc*100:6.2f}%    | {test_acc*100:6.2f}%    | {f1*100:6.2f}%")
        
    # Plot 4: Model Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    model_names = list(results.keys())
    train_accuracies = [results[m]['train_accuracy'] for m in model_names]
    test_accuracies = [results[m]['test_accuracy'] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    ax.bar(x - width/2, train_accuracies, width, label='Training Accuracy (%)', color='#4f46e5')
    ax.bar(x + width/2, test_accuracies, width, label='Testing Accuracy (%)', color='#06b6d4')
    
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=15, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11, fontweight='bold')
    ax.set_ylim([50, 100])
    ax.legend(loc='lower right', fontsize=11)
    
    for i in range(len(model_names)):
        ax.annotate(f"{train_accuracies[i]}%", (x[i] - width/2, train_accuracies[i] + 0.8), ha='center', fontsize=9)
        ax.annotate(f"{test_accuracies[i]}%", (x[i] + width/2, test_accuracies[i] + 0.8), ha='center', fontsize=9)
        
    plt.tight_layout()
    plt.savefig('static/plots/model_comparison.png', dpi=300)
    plt.close()
    print("Saved static/plots/model_comparison.png")
    
    # Plot 5: XGBoost Feature Importance
    best_model = trained_models['XGBoost']
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("XGBoost Feature Importance", fontsize=15, fontweight='bold')
    plt.bar(range(X.shape[1]), importances[indices], color='#8b5cf6', align="center")
    plt.xticks(range(X.shape[1]), [feature_names[i] for i in indices], rotation=45, ha='right', fontsize=11)
    plt.tight_layout()
    plt.savefig('static/plots/feature_importance.png', dpi=300)
    plt.close()
    print("Saved static/plots/feature_importance.png")
    
    # 5. Save Artifacts
    joblib.dump(best_model, 'models/model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(encoders, 'models/encoders.pkl')
    
    with open('models/feature_names.json', 'w') as f:
        json.dump(feature_names, f)
        
    with open('models/metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("\nSaved trained model & artifacts to models/ directory.")
    print("Best Model Selected: XGBoost")
    print("=" * 60)

if __name__ == '__main__':
    train_and_evaluate()
