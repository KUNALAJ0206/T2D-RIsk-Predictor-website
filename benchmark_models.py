import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load & clean dataset (matches train_model.py)
df = pd.read_csv("Dataset of Diabetes .csv")
df["CLASS"] = df["CLASS"].astype(str).str.strip()
df["Target"] = df["CLASS"].map({"N": 0, "P": 1, "Y": 2})

# Drop any unmapped target rows just in case
df = df.dropna(subset=["Target"]).copy()
df["Target"] = df["Target"].astype(int)

# 2. Feature engineering (guarding against HDL == 0)
df["TG_HDL_Ratio"] = np.where(df["HDL"] != 0, df["TG"] / df["HDL"], 0.0)
df["Non_HDL"] = df["Chol"] - df["HDL"]

base_features = ["HDL", "LDL", "TG", "Chol", "VLDL", "AGE", "BMI"]
engineered_features = [
    "HDL",
    "LDL",
    "TG",
    "Chol",
    "VLDL",
    "TG_HDL_Ratio",
    "Non_HDL",
    "AGE",
    "BMI",
]
y = df["Target"]

# 3. Stratified 80:20 train-test split
X_base_train, X_base_test, y_train, y_test = train_test_split(
    df[base_features], y, test_size=0.2, random_state=42, stratify=y
)
X_eng_train, X_eng_test, _, _ = train_test_split(
    df[engineered_features], y, test_size=0.2, random_state=42, stratify=y
)

PRE_DIABETIC_TARGET = "1"  # 'P' is mapped to 1 in train_model.py


def evaluate_model(name, estimator, X_tr, X_te):
  estimator.fit(X_tr, y_train)
  y_pred = estimator.predict(X_te)

  acc = accuracy_score(y_test, y_pred) * 100
  macro_prec = precision_score(
      y_test, y_pred, average="macro", zero_division=0
  )
  macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
  macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

  report = classification_report(
      y_test, y_pred, output_dict=True, zero_division=0
  )
  p_rec = (
      report[PRE_DIABETIC_TARGET]["recall"]
      if PRE_DIABETIC_TARGET in report
      else float("nan")
  )

  print(f"\n--- {name} ---")
  print(
      classification_report(
          y_test,
          y_pred,
          target_names=["Non-Diabetic (0)", "Pre-Diabetic (1)", "Diabetic (2)"],
          zero_division=0,
      )
  )

  return {
      "Configuration": name,
      "Accuracy (%)": round(acc, 2),
      "Macro Precision": round(macro_prec, 4),
      "Macro Recall": round(macro_rec, 4),
      "Macro F1-Score": round(macro_f1, 4),
      "Pre-Diabetic (P) Recall": round(p_rec, 4),
  }


results = [
    evaluate_model(
        "1. Baseline RF (Raw Lipid & Demographic Inputs Only)",
        RandomForestClassifier(n_estimators=100, random_state=42),
        X_base_train,
        X_base_test,
    ),
    evaluate_model(
        "2. RF + StandardScaler (No Engineered Lipid Ratios)",
        make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=100, random_state=42),
        ),
        X_base_train,
        X_base_test,
    ),
    evaluate_model(
        "3. Proposed RF + StandardScaler + TG_HDL_Ratio & Non_HDL",
        make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=100, random_state=42),
        ),
        X_eng_train,
        X_eng_test,
    ),
    evaluate_model(
        "4a. Logistic Regression (Scaled + Engineered Features)",
        make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        X_eng_train,
        X_eng_test,
    ),
    evaluate_model(
        "4b. Decision Tree (Engineered Features)",
        DecisionTreeClassifier(random_state=42),
        X_eng_train,
        X_eng_test,
    ),
]

results_df = pd.DataFrame(results)
print("\n=== Benchmark Summary Table ===")
print(results_df.to_string(index=False))
