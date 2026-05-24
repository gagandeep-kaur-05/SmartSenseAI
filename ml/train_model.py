import pandas as pd
import pickle

from preprocess import preprocess

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier


# Load dataset
df = pd.read_csv(r"D:\TEKWORKS\student stress detection system\data\StressLevelDataset.csv")

# Preprocessing
X, y = preprocess(df)

import json

#selected features list
feature_list = X.columns.tolist()

with open("../models/features.json", "w") as f:
    json.dump(feature_list, f)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "SVM": SVC(),

    "XGBoost": XGBClassifier(
        random_state=42
    )
}


best_accuracy = 0
best_model = None
best_model_name = ""


for name, model in models.items():

    print("\n", "="*40)
    print(name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("Accuracy:", acc)

    print(classification_report(
        y_test,
        y_pred
    ))

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name


print("\nBest Model:", best_model_name)
print("Best Accuracy:", best_accuracy)


pickle.dump(
    best_model,
    open("../models/stress_model.pkl","wb")
)

print("Best model saved")