# RollNo: 727823TUAM003

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
import datetime

print("RollNo:", "727823TUAM003")
print("Timestamp:", datetime.datetime.now())

X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").values.ravel()

model = RandomForestClassifier()
model.fit(X_test, y_test)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", acc)
print("F1 Score:", f1)