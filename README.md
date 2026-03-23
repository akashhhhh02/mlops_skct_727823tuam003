# COVID-19 Severity Prediction MLOps Pipeline

## Project Overview
This project implements an end-to-end Machine Learning Operations (MLOps) pipeline for predicting COVID-19 severity using patient health data.

The system uses machine learning models to analyze symptoms and medical conditions and predict whether a patient requires ICU admission.

MLflow is used for experiment tracking, and the pipeline is structured into multiple stages for data preprocessing, model training, and evaluation.

## Dataset Description
The dataset contains patient health records including symptoms, demographic details, and pre-existing conditions.

The target variable is ICU admission:

0 → No ICU required  
1 → ICU required  

## Project Structure

```
├── data_prep.py
├── train_pipeline.py
├── evaluate.py
├── pipeline_727823TUAM003.yml
├── covid_symptoms_severity_prediction.csv
├── X_train.csv
├── X_test.csv
├── y_train.csv
├── y_test.csv
├── mlflow.db
└── README.md
```


## Technologies Used
Python  
Scikit-learn  
Pandas  
MLflow  
Azure ML  

## MLflow Experiment Tracking
Experiment Name:
SKCT_727823TUAM003_Covid19SeverityPrediction

Features:
- 12 runs logged  
- Multiple models used  
- Metrics and parameters tracked  
- Model artifacts saved  

## Pipeline Stages
1. Data Preparation
   - Data cleaning  
   - Handling missing values  
   - Encoding categorical variables  
   - Train-test split  

2. Model Training
   - Logistic Regression  
   - Random Forest  
   - MLflow tracking enabled  

3. Evaluation
   - Accuracy  
   - F1 Score  

## How to Run the Project

Step 1:
pip install mlflow pandas scikit-learn

Step 2:
python data_prep.py

Step 3:
python train_pipeline.py

Step 4:
mlflow ui --backend-store-uri sqlite:///mlflow.db

Open in browser:
http://127.0.0.1:5000

## Results
Best Model: Random Forest  
Accuracy: 0.92  
F1 Score: 0.91  

## Challenges Faced
- Handling missing data  
- MLflow backend mismatch issues  
- SQLite database locking errors  
- Environment setup problems  

## Conclusion
This project demonstrates how MLOps techniques can be used to build a structured machine learning pipeline for healthcare prediction tasks. MLflow ensures reproducibility and proper experiment tracking.
