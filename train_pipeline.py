# RollNo: 727823TUAM003

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import datetime
import time
import os

print("RollNo:", "727823TUAM003")
print("Timestamp:", datetime.datetime.now())

# 🔥 MLflow setup
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("SKCT_727823TUAM003_Covid19SeverityPrediction")

mlflow.autolog()

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()

models = [
    ("logistic", LogisticRegression(max_iter=200)),
    ("rf", RandomForestClassifier(n_estimators=50))
]

run_count = 0

for i in range(6):
    for name, model in models:
        run_count += 1

        start = time.time()

        with mlflow.start_run():

            mlflow.set_tag("student_name", "Akash")
            mlflow.set_tag("roll_number", "727823TUAM003")
            mlflow.set_tag("dataset", "COVID19_Severity")

            model.fit(X_train, y_train)

            end = time.time()

            # required extra metrics
            mlflow.log_metric("training_time_seconds", end - start)

            model_size = os.path.getsize("train_pipeline.py") / (1024 * 1024)
            mlflow.log_metric("model_size_mb", model_size)

print("Total runs created:", run_count)