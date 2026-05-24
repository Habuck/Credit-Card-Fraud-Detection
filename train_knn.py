"""
train_knn.py – Train KNN fraud-detection model on creditcard.csv
Saves: knn_model.pkl  (pipeline: StandardScaler + KNeighborsClassifier)
       knn_meta.json  (accuracy, best_k, confusion_matrix, classification_report)
"""

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
import joblib

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("[*] Loading creditcard.csv …")
df = pd.read_csv("creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"    Fraud rate train: {y_train.mean()*100:.3f}%")

# ── 2. Build pipeline ─────────────────────────────────────────────────────────
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn",    KNeighborsClassifier(metric="euclidean", n_jobs=-1)),
])

# ── 3. Tune k with cross-validation ──────────────────────────────────────────
# Use a small grid – full CV on 200 k-candidates would be very slow
param_grid = {"knn__n_neighbors": [3, 5, 7, 9, 11, 15, 21]}

print("[*] Running GridSearchCV (k in {3,5,7,9,11,15,21}) …")
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
gs = GridSearchCV(
    pipe,
    param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1,
)
gs.fit(X_train, y_train)

best_k  = gs.best_params_["knn__n_neighbors"]
best_cv = gs.best_score_
print(f"    Best k={best_k}  |  CV ROC-AUC={best_cv:.4f}")

# ── 4. Evaluate on hold-out set ───────────────────────────────────────────────
model = gs.best_estimator_
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc       = accuracy_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_proba)
f1        = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
cm        = confusion_matrix(y_test, y_pred).tolist()
report    = classification_report(y_test, y_pred, output_dict=True)

print("\n[+] Test-set metrics:")
print(f"    Accuracy  : {acc*100:.4f}%")
print(f"    ROC-AUC   : {roc_auc:.4f}")
print(f"    F1-Score  : {f1:.4f}")
print(f"    Precision : {precision:.4f}")
print(f"    Recall    : {recall:.4f}")
print(f"\n    Confusion matrix:\n{np.array(cm)}")

# ── 5. Save model + metadata ──────────────────────────────────────────────────
joblib.dump(model, "knn_model.pkl")
print("\n[+] knn_model.pkl saved.")

meta = {
    "model": "KNeighborsClassifier",
    "best_k": best_k,
    "cv_roc_auc": round(best_cv, 6),
    "test_accuracy": round(acc, 6),
    "test_roc_auc": round(roc_auc, 6),
    "test_f1": round(f1, 6),
    "test_precision": round(precision, 6),
    "test_recall": round(recall, 6),
    "confusion_matrix": cm,
    "classification_report": report,
    "features": list(X.columns),
    "n_features": len(X.columns),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
}
with open("knn_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("[+] knn_meta.json saved.")
print("\n[OK] Done! Run app.py to serve the KNN endpoint.")
