# RollNo: 727823TUAM003

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import datetime

print("RollNo:", "727823TUAM003")
print("Timestamp:", datetime.datetime.now())

df = pd.read_csv("covid_symptoms_severity_prediction.csv")

df = df.dropna()

le = LabelEncoder()
for col in ["gender", "vaccination_status"]:
    if col in df.columns:
        df[col] = le.fit_transform(df[col])

target = "icu_admission"

X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Data prep completed")