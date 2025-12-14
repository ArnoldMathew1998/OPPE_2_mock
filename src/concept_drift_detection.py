import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score
import mlflow
import mlflow.sklearn

SEED = 42
ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)
mlflow.set_tracking_uri("http://127.0.0.1:8100")

# ------------------------------------------------------
# 1) Load datasets (v0 and v1)
# ------------------------------------------------------
v0_path = "data/v0/transactions_2022.csv"
v1_path = "data/v1/transactions_2023.csv"

df_v0 = pd.read_csv(v0_path)
df_v1 = pd.read_csv(v1_path)

TARGET_COL = "Class"

# ------------------------------------------------------
# 2) Prepare v0 (train/validation split)
# ------------------------------------------------------
X_v0 = df_v0.drop(columns=["Time", TARGET_COL]).copy()
y_v0 = df_v0[TARGET_COL].copy()

X_train, X_val, y_train, y_val = train_test_split(
    X_v0, y_v0, test_size=0.2, random_state=SEED, stratify=y_v0
)

# ------------------------------------------------------
# 3) Prepare v1 full dataset for drift evaluation
# ------------------------------------------------------
X_v1 = df_v1.drop(columns=["Time", TARGET_COL]).copy()
y_v1 = df_v1[TARGET_COL].copy()

# ------------------------------------------------------
# 4) Load model from MLflow Model Registry
# ------------------------------------------------------
model_name = "fraud-detection-feast-dt"
model_version = 1

print(f"🔄 Fetching model '{model_name}' version {model_version} from MLflow...")

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.sklearn.load_model(model_uri)

print("✅ Model loaded successfully!")

# ------------------------------------------------------
# 5) Predict on v0 validation
# ------------------------------------------------------
y_v0_pred = model.predict(X_val)

f1_v0 = f1_score(y_val, y_v0_pred)
precision_v0 = precision_score(y_val, y_v0_pred, zero_division=0)
recall_v0 = recall_score(y_val, y_v0_pred, zero_division=0)

# ------------------------------------------------------
# 6) Predict on full v1 dataset
# ------------------------------------------------------
y_v1_pred = model.predict(X_v1)

f1_v1 = f1_score(y_v1, y_v1_pred)
precision_v1 = precision_score(y_v1, y_v1_pred, zero_division=0)
recall_v1 = recall_score(y_v1, y_v1_pred, zero_division=0)

# ------------------------------------------------------
# 7) Create drift comparison plot
# ------------------------------------------------------
drift_plot_path = os.path.join(ARTIFACT_DIR, "drift_comparison.png")

plt.figure(figsize=(7, 5))
plt.bar(["v0_validation", "v1_full"], [f1_v0, f1_v1])
plt.title("Concept Drift: F1 Score Comparison")
plt.ylabel("F1 Score")
plt.savefig(drift_plot_path, bbox_inches="tight", dpi=300)
plt.close()

print("📊 Drift comparison plot saved at:", drift_plot_path)

# ------------------------------------------------------
# 8) Log metrics and artifacts to MLflow
# ------------------------------------------------------
mlflow.set_experiment("fraud_detection_concept_drift")

with mlflow.start_run(run_name="concept_drift_analysis"):

    mlflow.log_param("model_name", model_name)
    mlflow.log_param("model_version", model_version)

    # v0 metrics
    mlflow.log_metric("f1_v0_val", float(f1_v0))
    mlflow.log_metric("precision_v0_val", float(precision_v0))
    mlflow.log_metric("recall_v0_val", float(recall_v0))

    # v1 drift metrics
    mlflow.log_metric("f1_v1", float(f1_v1))
    mlflow.log_metric("precision_v1", float(precision_v1))
    mlflow.log_metric("recall_v1", float(recall_v1))

    # artifact: drift comparison plot
    mlflow.log_artifact(drift_plot_path, artifact_path="drift")

print("\nConcept Drift Detection Completed!")
print(f"F1 v0: {f1_v0:.4f}")
print(f"F1 v1: {f1_v1:.4f}")
print("Drift plot logged to MLflow.")