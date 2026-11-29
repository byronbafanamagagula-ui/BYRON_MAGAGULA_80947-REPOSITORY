"""
PaySim fraud detection: Logistic Regression vs Random Forest
------------------------------------------------------------
Matches the method in the paper:
  - time-based split (train on earlier steps, test on later steps)
  - balance columns, account names and isFlaggedFraud are NOT used
  - predictors: transaction type and amount only
  - same features and same split for both models
  - different preprocessing per model (log + scale amount for Logistic
    Regression, raw amount for Random Forest)
  - class weighting for training, test set left untouched

Usage (in a terminal, from the folder that holds the CSV):
    python paysim_experiment.py PS_20174392719_1491204439457_log.csv

Install the libraries first if needed:
    pip install pandas scikit-learn matplotlib
"""

import platform
import sys

import numpy as np
import pandas as pd
import sklearn
import matplotlib

matplotlib.use("Agg")  # lets the script save the figure without opening a window
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------
# Settings (record these in the paper)
# ----------------------------------------------------------------------
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "PS_20174392719_1491204439457_log.csv"
RANDOM_SEED = 42
TRAIN_TIME_FRACTION = 0.80   # earliest 80% of time steps are used for training
THRESHOLD = 0.5              # probability above which a transaction is flagged
FEATURES = ["type", "amount"]  # no balance columns, no names, no isFlaggedFraud

# ----------------------------------------------------------------------
# 1. Load the data and describe it
# ----------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)

needed = {"step", "type", "amount", "isFraud"}
missing = needed - set(df.columns)
if missing:
    sys.exit(f"The file is missing these columns: {missing}")

print("=== DATASET ===")
print(f"File: {CSV_PATH}")
print(f"Rows: {len(df):,}")
print(f"Fraudulent transactions: {int(df['isFraud'].sum()):,}")
print(f"Fraud rate: {df['isFraud'].mean() * 100:.4f}%")
print("Fraud count by transaction type:")
print(df.groupby("type")["isFraud"].sum().to_string())
print(f"Missing values in used columns: "
      f"{int(df[FEATURES + ['step', 'isFraud']].isna().sum().sum())}")

# ----------------------------------------------------------------------
# 2. Time-based split
# ----------------------------------------------------------------------
split_step = int(df["step"].quantile(TRAIN_TIME_FRACTION))
train = df[df["step"] <= split_step]
test = df[df["step"] > split_step]

X_train, y_train = train[FEATURES], train["isFraud"]
X_test, y_test = test[FEATURES], test["isFraud"]

print("\n=== TIME-BASED SPLIT ===")
print(f"Train: steps 1 to {split_step}  ({len(train):,} rows, "
      f"{int(y_train.sum()):,} fraud)")
print(f"Test:  steps {split_step + 1} to {int(df['step'].max())}  "
      f"({len(test):,} rows, {int(y_test.sum()):,} fraud)")

if y_test.sum() == 0:
    sys.exit("The test period contains no fraud, so change TRAIN_TIME_FRACTION.")

# ----------------------------------------------------------------------
# 3. Preprocessing (different for each model)
# ----------------------------------------------------------------------
# Logistic Regression: one-hot type, log-transform then scale amount.
# The scaler is fitted on the training data only (inside the pipeline).
prep_logreg = ColumnTransformer([
    ("type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
    ("amount", Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ]), ["amount"]),
])

# Random Forest: one-hot type, amount left as it is (trees do not need scaling).
prep_forest = ColumnTransformer([
    ("type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
    ("amount", "passthrough", ["amount"]),
])

models = {
    "Logistic Regression": Pipeline([
        ("prep", prep_logreg),
        ("model", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
    ]),
    "Random Forest": Pipeline([
        ("prep", prep_forest),
        ("model", RandomForestClassifier(
            n_estimators=100, min_samples_leaf=10, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1)),
    ]),
}

# ----------------------------------------------------------------------
# 4. Train, predict, evaluate
# ----------------------------------------------------------------------
rows = []
curves = {}

for name, pipeline in models.items():
    print(f"\nTraining {name} ... (Random Forest can take a few minutes)")
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    predicted = (proba >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted),
        "F1": f1_score(y_test, predicted, zero_division=0),
        "PR-AUC": average_precision_score(y_test, proba),
        "False-positive rate": fp / (fp + tn),
        "Accuracy": accuracy_score(y_test, predicted),
        "True positives": tp,
        "False positives": fp,
        "False negatives": fn,
        "True negatives": tn,
    })
    curves[name] = precision_recall_curve(y_test, proba)

results = pd.DataFrame(rows).set_index("Model")

# Real version of the "model that never flags fraud" figure
always_legit_accuracy = 1 - y_test.mean()

print("\n=== RESULTS (threshold = {:.2f}) ===".format(THRESHOLD))
print(results.round(4).T.to_string())
print(f"\nNo-skill PR-AUC baseline (= fraud rate in test set): {y_test.mean():.6f}")
print(f"Accuracy of a model that always predicts legitimate: "
      f"{always_legit_accuracy * 100:.4f}%  (recall would be 0%)")

results.to_csv("results.csv")

# ----------------------------------------------------------------------
# 5. Real precision-recall curves
# ----------------------------------------------------------------------
plt.figure(figsize=(6.5, 4.5))
for name, (precision, recall, _) in curves.items():
    plt.plot(recall, precision, label=f"{name} (PR-AUC = {results.loc[name, 'PR-AUC']:.3f})")
plt.axhline(y_test.mean(), linestyle="--", color="grey", label="No-skill baseline")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall curves on the later (test) period")
plt.ylim(0, 1.02)
plt.xlim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig("precision_recall_curves.png", dpi=200)

# ----------------------------------------------------------------------
# 6. Record these in the paper so the experiment can be repeated
# ----------------------------------------------------------------------
print("\n=== SOFTWARE AND SETTINGS TO RECORD ===")
print(f"Python {platform.python_version()}, pandas {pd.__version__}, "
      f"scikit-learn {sklearn.__version__}, numpy {np.__version__}")
print(f"Random seed: {RANDOM_SEED}; threshold: {THRESHOLD}; "
      f"split after step {split_step}")
print("Random Forest: 100 trees, min_samples_leaf = 10, class_weight = balanced")
print("Logistic Regression: class_weight = balanced, max_iter = 1000")
print("\nSaved: results.csv and precision_recall_curves.png")
