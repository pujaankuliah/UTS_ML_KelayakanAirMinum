"""Latih ulang model di lingkungan lokal (VS Code) agar file .pkl cocok dengan versi pustaka
yang dipakai aplikasi Flask. Pipeline sama dengan notebook Colab.

Contoh:  python train_model.py --data water_potability.csv
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

p = argparse.ArgumentParser()
p.add_argument("--data", default="water_potability.csv")
p.add_argument("--n-iter", type=int, default=12, help="jumlah kandidat RandomizedSearchCV")
p.add_argument("--out", default=".", help="folder keluaran untuk .pkl dan ranges.json")
a = p.parse_args()

RS = 42
df = pd.read_csv(a.data)
X, y = df.drop(columns="Potability"), df["Potability"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)

grid = {
    "rf__n_estimators": [100, 200],
    "rf__max_depth": [None, 10, 15, 20, 30],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 4],
    "rf__max_features": ["sqrt", "log2", 0.5],
    "rf__class_weight": [None, "balanced"],
}
pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                 ("rf", RandomForestClassifier(random_state=RS))])
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
search = RandomizedSearchCV(pipe, grid, n_iter=a.n_iter, scoring="f1", cv=cv,
                            random_state=RS, n_jobs=-1).fit(Xtr, ytr)
best = search.best_estimator_

pred, proba = best.predict(Xte), best.predict_proba(Xte)[:, 1]
print("Python       :", sys.version.split()[0])
print("scikit-learn :", sklearn.__version__, "| numpy:", np.__version__, "| pandas:", pd.__version__)
print("Parameter    :", search.best_params_)
print("Akurasi %.4f | Presisi %.4f | Recall %.4f | F1 %.4f | AUC %.4f" % (
    accuracy_score(yte, pred), precision_score(yte, pred), recall_score(yte, pred),
    f1_score(yte, pred), roc_auc_score(yte, proba)))
print("Confusion matrix:\n", confusion_matrix(yte, pred))

joblib.dump(best, f"{a.out}/model_rf_potability.pkl")
with open(f"{a.out}/ranges.json", "w") as f:
    json.dump({c: [float(X[c].min()), float(X[c].median()), float(X[c].max())] for c in X.columns}, f)
print("Tersimpan: model_rf_potability.pkl dan ranges.json di", a.out)
